#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-stdlib hardware telemetry, fingerprint, path sanitization, and metrics helpers.

Strict leaf module for `software/llm/common/`:
  * Uses ONLY Python standard library at import time (ZERO imports of `numpy`,
    `onnx`, `onnxruntime`, `onnxruntime_genai`, `cv2`, `fastapi`, `uvicorn`).
  * Keeps `import ctypes` at module level so unit tests can mock `telemetry.ctypes`.
  * Preserves frozen public C ABI struct layouts (`litenpu_hw_info_t`,
    `litenpu_monitor_snapshot_t`, `litenpu_device_info_t`, `litenpu_device_stats_t`)
    and portable zero-absolute-path JSON schemas.
"""

from __future__ import annotations

import csv
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence
import zlib


# --------------------------------------------------------------------------- #
# Repository Root, Canonical URI & Plugin Path Resolution                     #
# --------------------------------------------------------------------------- #

_LITENPU_REPO_ROOT = Path(__file__).resolve().parents[3]
_LITENPU_CUSTOM_OP_NAME = "LiteNPUSubgraph"

CANONICAL_URI_SCHEMES: tuple[str, ...] = ("npu://", "baremetal://", "mock://")

_HW_INFO_ABI_VERSION = 1
_HW_INFO_SIZE = 176
_HW_INFO_FLAG_CLOCKS_VALID = 1 << 0
_HW_INFO_FLAG_MONOTONIC_TELEMETRY = 1 << 1
_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC = 1 << 2
_HW_INFO_FLAG_CONFIG_ID_VALID = 1 << 3

_MONITOR_MAX_CORES = 8
_MONITOR_CORE_SIZE = 56
_MONITOR_SNAPSHOT_SIZE = 544

_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CORE_TILE_M_RE = re.compile(r"^litenpu(\d*)_tile_m$")


def _get_build_dir_stdlib(*parts: str) -> Path:
    """Resolve `$LITENPU_BUILD_DIR` (default `build`) without importing `litenpu.common`."""
    raw = os.environ.get("LITENPU_BUILD_DIR", "").strip()
    base = Path(raw) if raw else (_LITENPU_REPO_ROOT / "build")
    return base.joinpath(*parts) if parts else base


def is_mock_uri(uri: str | None) -> bool:
    """Return True when `uri` targets the test-only `mock://` backend."""
    return bool(uri and str(uri).strip().startswith("mock://"))


def validate_device_uri(uri: str, *, allow_mock: bool = True) -> str:
    """Validate that `uri` uses a canonical LiteNPU scheme (`npu://`, `baremetal://`, `mock://`)."""
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("LiteNPU device URI must be a non-empty string.")
    text = uri.strip()
    if not any(text.startswith(scheme) for scheme in CANONICAL_URI_SCHEMES):
        raise ValueError(
            f"Unsupported LiteNPU device URI {uri!r}; expected one of {CANONICAL_URI_SCHEMES}."
        )
    if not allow_mock and text.startswith("mock://"):
        raise ValueError(
            "Test-only 'mock://' device URI is disabled; pass allow_mock=True / --allow-mock explicitly."
        )
    return text


def validate_relative_pkg_path(rel_path: str) -> str:
    """Validate that a `.pkg.bin` path attribute/manifest entry is strictly relative."""
    if not isinstance(rel_path, str):
        raise ValueError(f"Package path must be str, got {type(rel_path).__name__}.")
    text = rel_path.strip()
    if not text:
        raise ValueError("Package path must not be empty.")
    if text.startswith("/") or "\\" in text or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"Package path must be relative (zero absolute paths): {rel_path!r}")
    if any(part == ".." for part in Path(text).parts):
        raise ValueError(f"Package path must not contain '..' traversal: {rel_path!r}")
    return text


def resolve_liblitenpu_path(
    plugin_so: Path | str | None = None,
    *,
    ep_plugin_so: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> Path | None:
    """Locate `liblitenpu.so` adjacent to an ORT plugin or in standard build dirs."""
    cands: list[Path] = []
    for p_raw in (ep_plugin_so, plugin_so):
        if p_raw is not None:
            p = Path(p_raw)
            if p.name == "liblitenpu.so":
                cands.append(p)
            else:
                cands.append(p.parent / "liblitenpu.so")
    for d in search_dirs:
        if d is not None:
            cands.append(Path(d) / "liblitenpu.so")
    cands.extend(
        (
            _get_build_dir_stdlib("stage3b_drv_x86", "liblitenpu.so"),
            _get_build_dir_stdlib("driver", "liblitenpu.so"),
            _get_build_dir_stdlib("ort_adapter", "liblitenpu.so"),
            _get_build_dir_stdlib("demo_pcie_linux", "liblitenpu.so"),
            _get_build_dir_stdlib("stage3b_mock", "liblitenpu.so"),
        )
    )
    for cand in cands:
        if cand.is_file():
            return cand
    if plugin_so is not None:
        return Path(plugin_so).parent / "liblitenpu.so"
    if ep_plugin_so is not None:
        return Path(ep_plugin_so).parent / "liblitenpu.so"
    return None


def resolve_custom_op_plugin_path(
    plugin_so: Path | str | None = None,
    *,
    search_dirs: Sequence[Path | str] = (),
) -> Path:
    """Resolve `liblitenpu_ort.so` explicitly or from search/build directories."""
    if plugin_so is not None:
        p = Path(plugin_so)
        if not p.is_file():
            raise FileNotFoundError(f"ORT CustomOp plugin library not found: {p}")
        return p
    cands: list[Path] = [Path(d) / "liblitenpu_ort.so" for d in search_dirs if d is not None]
    cands.extend(
        (
            _get_build_dir_stdlib("stage3b_drv_x86", "liblitenpu_ort.so"),
            _get_build_dir_stdlib("driver", "liblitenpu_ort.so"),
            _get_build_dir_stdlib("ort_adapter", "liblitenpu_ort.so"),
            _get_build_dir_stdlib("demo_pcie_linux", "liblitenpu_ort.so"),
            _get_build_dir_stdlib("stage3b_mock", "liblitenpu_ort.so"),
        )
    )
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort.so not found; pass --plugin or build with `make -C driver ort_adapter`."
    )


def resolve_ep_plugin_path(
    ep_plugin_so: Path | str | None = None,
    *,
    plugin_path: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> Path:
    """Resolve `liblitenpu_ort_ep.so` explicitly or from sibling/bundle/build dirs."""
    if ep_plugin_so is not None:
        p = Path(ep_plugin_so)
        if not p.is_file():
            raise FileNotFoundError(f"ORT Plugin EP library not found: {p}")
        return p
    cands: list[Path] = []
    if plugin_path is not None:
        pp = Path(plugin_path)
        if pp.name == "liblitenpu_ort_ep.so":
            cands.append(pp)
        cands.append(pp.parent / "liblitenpu_ort_ep.so")
    for d in search_dirs:
        if d is not None:
            cands.append(Path(d) / "liblitenpu_ort_ep.so")
    cands.extend(
        (
            _get_build_dir_stdlib("stage3b_drv_x86", "liblitenpu_ort_ep.so"),
            _get_build_dir_stdlib("driver", "liblitenpu_ort_ep.so"),
            _get_build_dir_stdlib("ort_adapter", "liblitenpu_ort_ep.so"),
            _get_build_dir_stdlib("demo_pcie_linux", "liblitenpu_ort_ep.so"),
            _get_build_dir_stdlib("stage3b_mock", "liblitenpu_ort_ep.so"),
        )
    )
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort_ep.so not found; pass --ep-plugin or build with `make -C driver ort_plugin_ep`."
    )


def check_plugin_overlay_path(plugin_so: Path | str, bundle_dir: Path | str) -> Path:
    """Validate `liblitenpu_ort.so` lies inside onnxruntime-genai's allowed overlay dirs."""
    plugin = Path(plugin_so).resolve()
    if not plugin.is_file():
        raise FileNotFoundError(f"custom ops plugin not found: {plugin}")
    cwd = Path.cwd().resolve()
    model_dir = Path(bundle_dir).resolve()
    if not (plugin.is_relative_to(cwd) or plugin.is_relative_to(model_dir)):
        raise ValueError(
            "custom ops library path is not within an onnxruntime-genai allowed directory "
            f"(model folder or current working directory): {plugin}. Run from the repository "
            "root (cwd containing build/) or place the plugin inside the bundle directory."
        )
    return plugin


# --------------------------------------------------------------------------- #
# Frozen Public C ABI Structures (`driver/include/litenpu_*.h`)               #
# --------------------------------------------------------------------------- #


class _LitenpuHwInfo(ctypes.Structure):
    """Frozen public 176-byte `litenpu_hw_info_t` from `driver/include/litenpu_hw_info.h`."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("info_flags", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("hw_abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("cmdq_fifo_depth", ctypes.c_uint32),
        ("max_ring_order", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint32),
        ("phys_addr_bits", ctypes.c_uint32),
        ("hw_config_id", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32 * 2),
        ("sys_clk_hz", ctypes.c_uint64),
        ("npu_clk_hz", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("onchip_per_core_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("mem_total_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 5),
    ]


class _LitenpuDeviceInfo(ctypes.Structure):
    """Public `litenpu_device_info_t` from `driver/include/litenpu.h`."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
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
        ("mem_is_device_local", ctypes.c_uint8),
        ("address_bits", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char * 32),
    ]


class _LitenpuDeviceStats(ctypes.Structure):
    """Public `litenpu_device_stats_t` from `driver/include/litenpu.h`."""

    _fields_ = [
        ("num_cores", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("total_hw_cycles", ctypes.c_uint64),
        ("total_stall_cycles", ctypes.c_uint64),
        ("per_core_completed", ctypes.c_uint64 * 8),
    ]


class _LitenpuMonitorCore(ctypes.Structure):
    """Frozen public 56-byte `litenpu_monitor_core_t` from `driver/include/litenpu_monitor.h`."""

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


class _LitenpuMonitorSnapshot(ctypes.Structure):
    """Frozen public 544-byte `litenpu_monitor_snapshot_t` from `driver/include/litenpu_monitor.h`."""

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
        ("cores", _LitenpuMonitorCore * _MONITOR_MAX_CORES),
    ]


# --------------------------------------------------------------------------- #
# Path Sanitization & Internal Parsing Helpers                                #
# --------------------------------------------------------------------------- #


def sanitize_telemetry_path(
    path: Path | str | None,
    *,
    base_dir: Path | str | None = None,
) -> str | None:
    """Return a portable relative path or basename, never an absolute filesystem path."""
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return ""
    p = Path(raw)
    if not p.is_absolute():
        norm = os.path.normpath(raw).replace("\\", "/")
        return norm.lstrip("/") if norm.startswith("/") else norm

    try:
        p_res = p.resolve()
    except OSError:
        p_res = p

    anchors: list[Path] = []
    if base_dir is not None:
        try:
            anchors.append(Path(base_dir).expanduser().resolve())
        except OSError:
            pass
    anchors.append(_LITENPU_REPO_ROOT)
    try:
        anchors.append(Path.cwd().resolve())
    except OSError:
        pass

    for anchor in anchors:
        try:
            if p_res.is_relative_to(anchor):
                rel = p_res.relative_to(anchor).as_posix()
                return rel if rel else "."
        except (OSError, ValueError):
            continue

    name = p.name
    return name if name else "."


def scrub_paths_in_text(text: str, paths: Sequence[Path | str | None] = ()) -> str:
    """Replace absolute path strings in diagnostic/error text with sanitized forms."""
    out = str(text)
    replacements: list[tuple[str, str]] = []
    for item in paths:
        if item is None:
            continue
        p = Path(item)
        sanitized = sanitize_telemetry_path(p) or ""
        for cand in (str(p),):
            if cand and Path(cand).is_absolute():
                replacements.append((cand, sanitized))
        try:
            res = str(p.resolve())
            if res and Path(res).is_absolute():
                replacements.append((res, sanitized))
        except OSError:
            pass
    for raw_s, rep_s in sorted(set(replacements), key=lambda kv: len(kv[0]), reverse=True):
        out = out.replace(raw_s, rep_s)

    def _scrub_abs(match: re.Match[str]) -> str:
        tok = match.group(0)
        return sanitize_telemetry_path(tok) or "."

    out = re.sub(r"(?<![A-Za-z0-9_.:/])(?:/[A-Za-z0-9._+-]+){2,}", _scrub_abs, out)
    return out


_scrub_paths_in_text = scrub_paths_in_text


def _format_feature_mask_expr(mask: int | None) -> str | None:
    if mask is None:
        return None
    m = int(mask) & 0x0F
    presets = {
        0x00: "CORE_BASE",
        0x03: "CNN",
        0x05: "SEQ_TF",
        0x07: "VIT",
        0x0F: "FULL",
    }
    if m in presets:
        return presets[m]
    names: list[str] = []
    for bit, label in (
        (1 << 0, "POINTWISE"),
        (1 << 1, "SPATIAL2D"),
        (1 << 2, "TRANSFORMER"),
        (1 << 3, "LOWBIT"),
    ):
        if m & bit:
            names.append(label)
    return "+".join(names) if names else "CORE_BASE"


def _parse_optional_u32(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val) & 0xFFFFFFFF if 0 <= val <= 0xFFFFFFFF else None
    if isinstance(val, str):
        text = val.strip().strip('"').strip("'")
        if not text:
            return None
        try:
            iv = int(text, 0)
        except ValueError:
            return None
        return iv & 0xFFFFFFFF if 0 <= iv <= 0xFFFFFFFF else None
    return None


def _parse_optional_positive_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val) if val > 0 else None
    if isinstance(val, float):
        if math.isfinite(val) and val > 0.0:
            return int(round(val))
        return None
    if isinstance(val, str):
        text = val.strip().strip('"').strip("'")
        if not text:
            return None
        try:
            iv = int(text, 0)
        except ValueError:
            try:
                fv = float(text)
            except ValueError:
                return None
            return int(round(fv)) if math.isfinite(fv) and fv > 0.0 else None
        return iv if iv > 0 else None
    return None


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Live Runtime ctypes Probes                                                  #
# --------------------------------------------------------------------------- #


def query_device_hw_info(
    lib_so: Path | str | None,
    uri: str | None,
) -> dict[str, Any] | None:
    """Query frozen public `litenpu_get_hw_info()` via `liblitenpu.so` with graceful fallback.

    Returns a normalized dict on success or `None` when `liblitenpu.so`, the
    symbol, or the target device is unavailable (never raises).
    """
    if lib_so is None or not uri:
        return None
    if ctypes.sizeof(_LitenpuHwInfo) != _HW_INFO_SIZE:
        return None
    lib_path = Path(lib_so)
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        open_fn = lib.litenpu_open_uri
        get_fn = lib.litenpu_get_hw_info
        close_fn = lib.litenpu_close
    except (OSError, AttributeError):
        return None

    open_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    open_fn.restype = ctypes.c_int
    get_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuHwInfo)]
    get_fn.restype = ctypes.c_int
    close_fn.argtypes = [ctypes.c_void_p]
    close_fn.restype = None

    dev = ctypes.c_void_p()
    try:
        rc = int(open_fn(str(uri).encode("utf-8"), None, ctypes.byref(dev)))
    except Exception:
        return None
    if rc != 0 or not dev.value:
        if dev.value:
            try:
                close_fn(dev)
            except Exception:
                pass
        return None

    try:
        hw = _LitenpuHwInfo()
        rc = int(get_fn(dev, ctypes.byref(hw)))
        if rc != 0:
            return None
        if int(hw.abi_version) != _HW_INFO_ABI_VERSION or int(hw.struct_size) != _HW_INFO_SIZE:
            return None
        flags = int(hw.info_flags)
        clocks_valid = bool(flags & _HW_INFO_FLAG_CLOCKS_VALID)
        config_id_valid = bool(flags & _HW_INFO_FLAG_CONFIG_ID_VALID)
        clock_domain_async = bool(flags & _HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC) if flags != 0 else None
        monotonic_telemetry = bool(flags & _HW_INFO_FLAG_MONOTONIC_TELEMETRY)
        npu_clk_hz = int(hw.npu_clk_hz) if (clocks_valid and int(hw.npu_clk_hz) > 0) else None
        sys_clk_hz = int(hw.sys_clk_hz) if (clocks_valid and int(hw.sys_clk_hz) > 0) else None
        hw_config_id_u32 = int(hw.hw_config_id) if config_id_valid else None
        dma_bytes = int(hw.dma_bytes)
        return {
            "abi_version": int(hw.abi_version),
            "struct_size": int(hw.struct_size),
            "info_flags": flags,
            "clocks_valid": clocks_valid,
            "config_id_valid": config_id_valid,
            "clock_domain_async": clock_domain_async,
            "monotonic_telemetry": monotonic_telemetry,
            "num_cores": int(hw.num_cores) if int(hw.num_cores) > 0 else None,
            "hw_abi_version": int(hw.hw_abi_version),
            "drv_version": int(hw.drv_version),
            "tile_m": int(hw.tile_m) if int(hw.tile_m) > 0 else None,
            "tile_n": int(hw.tile_n) if int(hw.tile_n) > 0 else None,
            "tile_k": int(hw.tile_k) if int(hw.tile_k) > 0 else None,
            "simd_k": int(hw.simd_k) if int(hw.simd_k) > 0 else None,
            "lanes_n": int(hw.lanes_n) if int(hw.lanes_n) > 0 else None,
            "dma_bytes": dma_bytes if dma_bytes > 0 else None,
            "dma_bus_width": (dma_bytes * 8) if dma_bytes > 0 else None,
            "feature_mask": int(hw.feature_mask),
            "feature_mask_any": int(hw.feature_mask_any),
            "dtype_mask": int(hw.dtype_mask) if int(hw.dtype_mask) > 0 else None,
            "cmdq_fifo_depth": int(hw.cmdq_fifo_depth),
            "max_ring_order": int(hw.max_ring_order),
            "mem_is_device_local": bool(hw.mem_is_device_local),
            "phys_addr_bits": int(hw.phys_addr_bits),
            "hw_config_id_u32": hw_config_id_u32,
            "hw_config_id": (f"0x{hw_config_id_u32:08x}" if hw_config_id_u32 is not None else None),
            "sys_clk_hz": sys_clk_hz,
            "npu_clk_hz": npu_clk_hz,
            "vram_bytes": int(hw.vram_bytes) if int(hw.vram_bytes) > 0 else None,
            "onchip_per_core_bytes": int(hw.onchip_per_core_bytes),
            "onchip_total_bytes": int(hw.onchip_total_bytes),
            "mem_total_bytes": int(hw.mem_total_bytes) if int(hw.mem_total_bytes) > 0 else None,
        }
    except Exception:
        return None
    finally:
        try:
            close_fn(dev)
        except Exception:
            pass


def query_monitor_telemetry(
    lib_so: Path | str | None,
    uri: str | None,
) -> dict[str, Any] | None:
    """Query live PCIe H2C/C2H and per-core monitor telemetry via public `liblitenpu.so`."""
    if lib_so is None or not uri or str(uri).startswith("mock://"):
        return None
    if (
        ctypes.sizeof(_LitenpuMonitorCore) != _MONITOR_CORE_SIZE
        or ctypes.sizeof(_LitenpuMonitorSnapshot) != _MONITOR_SNAPSHOT_SIZE
    ):
        return None
    lib_path = Path(lib_so)
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        open_fn = lib.litenpu_monitor_open
        query_fn = lib.litenpu_monitor_query
        close_fn = lib.litenpu_monitor_close
    except (OSError, AttributeError):
        return None

    open_fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    open_fn.restype = ctypes.c_int
    query_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuMonitorSnapshot)]
    query_fn.restype = ctypes.c_int
    close_fn.argtypes = [ctypes.c_void_p]
    close_fn.restype = None

    mon = ctypes.c_void_p()
    try:
        rc = int(open_fn(str(uri).encode("utf-8"), ctypes.byref(mon)))
    except Exception:
        return None
    if rc != 0 or not mon.value:
        if mon.value:
            try:
                close_fn(mon)
            except Exception:
                pass
        return None
    try:
        snap = _LitenpuMonitorSnapshot()
        if int(query_fn(mon, ctypes.byref(snap))) != 0:
            return None
        ncores = min(int(snap.num_cores), _MONITOR_MAX_CORES)
        return {
            "timestamp_ns": int(snap.timestamp_ns),
            "num_cores": ncores,
            "bus_type": int(snap.bus_type),
            "mem_total_bytes": int(snap.mem_total_bytes),
            "mem_free_bytes": int(snap.mem_free_bytes),
            "mem_used_bytes": int(snap.mem_used_bytes),
            "h2c_bytes": int(snap.h2c_bytes),
            "c2h_bytes": int(snap.c2h_bytes),
            "submitted_jobs": int(snap.submitted_jobs),
            "completed_jobs": int(snap.completed_jobs),
            "failed_jobs": int(snap.failed_jobs),
            "active_jobs": int(snap.active_jobs),
            "peak_qdepth": int(snap.peak_qdepth),
            "watchdog_resets": int(snap.watchdog_resets),
            "per_core_busy_cycles": [int(snap.cores[c].busy_cycles) for c in range(ncores)],
            "per_core_stall_cycles": [int(snap.cores[c].stall_cycles) for c in range(ncores)],
            "per_core_completed": [int(snap.cores[c].completed_jobs) for c in range(ncores)],
        }
    except Exception:
        return None
    finally:
        try:
            close_fn(mon)
        except Exception:
            pass


def query_device_telemetry(
    lib_so: Path | str | None,
    uri: str | None,
) -> dict[str, Any] | None:
    """Query live VRAM, per-core job, and optional monitor H2C/C2H telemetry via `liblitenpu.so`."""
    if lib_so is None or not uri:
        return None
    lib_path = Path(lib_so)
    if not lib_path.is_file() or str(uri).startswith("mock://"):
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.litenpu_open_uri.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.litenpu_open_uri.restype = ctypes.c_int
        lib.litenpu_close.argtypes = [ctypes.c_void_p]
        lib.litenpu_get_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceInfo)]
        lib.litenpu_get_device_info.restype = ctypes.c_int
        lib.litenpu_get_device_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceStats)]
        lib.litenpu_get_device_stats.restype = ctypes.c_int

        dev = ctypes.c_void_p()
        if lib.litenpu_open_uri(str(uri).encode("utf-8"), None, ctypes.byref(dev)) != 0 or not dev:
            return None
        try:
            info = _LitenpuDeviceInfo()
            stats = _LitenpuDeviceStats()
            lib.litenpu_get_device_info(dev, ctypes.byref(info))
            lib.litenpu_get_device_stats(dev, ctypes.byref(stats))
            ncores = min(int(info.num_cores), _MONITOR_MAX_CORES)
            tele: dict[str, Any] = {
                "name": info.name.decode("utf-8", errors="replace"),
                "num_cores": ncores,
                "mem_total_bytes": int(info.mem_total_bytes),
                "mem_free_bytes": int(info.mem_free_bytes),
                "mem_used_bytes": int(info.mem_total_bytes - info.mem_free_bytes),
                "completed_jobs": int(stats.completed_jobs),
                "failed_jobs": int(stats.failed_jobs),
                "total_hw_cycles": int(stats.total_hw_cycles),
                "total_stall_cycles": int(stats.total_stall_cycles),
                "per_core_completed": [int(stats.per_core_completed[c]) for c in range(ncores)],
            }
        finally:
            lib.litenpu_close(dev)

        mon = query_monitor_telemetry(lib_path, uri)
        if mon is not None:
            tele["h2c_bytes"] = int(mon["h2c_bytes"])
            tele["c2h_bytes"] = int(mon["c2h_bytes"])
            tele["per_core_busy_cycles"] = list(mon["per_core_busy_cycles"])
            tele["per_core_stall_cycles"] = list(mon["per_core_stall_cycles"])
            if mon["per_core_stall_cycles"]:
                tele["total_stall_cycles"] = int(sum(mon["per_core_stall_cycles"]))
        return tele
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Hardware / Config Fingerprint Collection                                    #
# --------------------------------------------------------------------------- #


def _find_bitstream_in_hw_dir(base_dir: Path, manifest_obj: dict[str, Any]) -> Path | None:
    """Discover a `.bit` bitstream file inside `base_dir` (deterministic search order)."""
    candidates: list[Path] = []
    artifacts = manifest_obj.get("artifacts")
    if isinstance(artifacts, dict):
        raw_bit = artifacts.get("bitstream")
        if isinstance(raw_bit, str) and raw_bit.strip():
            p = Path(raw_bit.strip())
            candidates.append(p if p.is_absolute() else base_dir / p)
    for key in ("bitstream", "fpga_bit"):
        raw_bit = manifest_obj.get(key)
        if isinstance(raw_bit, str) and raw_bit.strip():
            p = Path(raw_bit.strip())
            candidates.append(p if p.is_absolute() else base_dir / p)
    candidates.append(base_dir / "fpga.bit")
    for sub in (base_dir / "gateware", base_dir, base_dir / "soc" / "gateware"):
        if sub.is_dir():
            try:
                candidates.extend(sorted(p for p in sub.glob("*.bit") if p.is_file()))
            except OSError:
                pass
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _compute_offline_hw_config_id(
    hw_cfg: Any,
    *,
    sys_clk_hz: int | None,
    npu_clk_hz: int | None,
    clock_domain_async: bool,
) -> int | None:
    """Compute canonical 32-bit CRC32 matching `core/csr_defs.py::compute_hw_config_id`."""
    try:
        from litenpu.common import serialize_hw_config_manifest

        payload = {
            "clock_domain_async": bool(clock_domain_async),
            "hw_config": serialize_hw_config_manifest(hw_cfg),
            "npu_clk_hz": int(npu_clk_hz or 0) & 0xFFFFFFFF,
            "sys_clk_hz": int(sys_clk_hz or 0) & 0xFFFFFFFF,
        }
        blob = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
        return zlib.crc32(blob) & 0xFFFFFFFF
    except Exception:
        return None


def _read_hw_dir_metadata(hw_dir: Path | str) -> dict[str, Any] | None:
    """Read hardware config, clocks, core count, and bitstream SHA-256 from `hw_dir`."""
    target = Path(hw_dir).expanduser()
    try:
        if not target.exists():
            return None
    except OSError:
        return None

    base_dir = target.parent if target.is_file() else target
    manifest_obj: dict[str, Any] = {}
    csr_path: Path | None = None

    if target.is_file():
        if target.suffix.lower() == ".json":
            try:
                raw_m = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict):
                    manifest_obj = raw_m
            except Exception:
                manifest_obj = {}
        elif target.name.lower().endswith(".csv"):
            csr_path = target
    else:
        for mname in ("hw_manifest.json", "bundle_manifest.json"):
            cand = base_dir / mname
            if cand.is_file():
                try:
                    raw_m = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw_m, dict):
                        manifest_obj = raw_m
                        break
                except Exception:
                    continue
        for ccand in (base_dir / "csr.csv", base_dir / "soc" / "csr.csv"):
            if ccand.is_file():
                csr_path = ccand
                break

    constants: dict[str, str] = {}
    if csr_path is not None and csr_path.is_file():
        try:
            with csr_path.open("r", encoding="utf-8") as f:
                reader = csv.reader(
                    line for line in f if line.strip() and not line.startswith("#")
                )
                for row in reader:
                    if len(row) >= 3 and row[0].strip() == "constant":
                        constants[row[1].strip().lower()] = row[2].strip()
        except Exception:
            constants = {}

    hw_cfg = None
    try:
        from litenpu.common import load_hw_config_from_dir

        hw_cfg = load_hw_config_from_dir(target)
    except Exception:
        hw_cfg = None

    bit_path = _find_bitstream_in_hw_dir(base_dir, manifest_obj)
    bit_sha256: str | None = _sha256_file(bit_path) if bit_path is not None else None
    bit_file = (
        sanitize_telemetry_path(bit_path, base_dir=base_dir)
        if bit_path is not None
        else None
    )
    if bit_sha256 is None:
        raw_sha = manifest_obj.get("bitstream_sha256")
        if isinstance(raw_sha, str) and _HEX_SHA256_RE.match(raw_sha.strip()):
            bit_sha256 = raw_sha.strip().lower()

    if hw_cfg is None and not manifest_obj and not constants and bit_sha256 is None:
        return None

    m_cfg = manifest_obj.get("hw_config")
    if not isinstance(m_cfg, dict):
        m_cfg = manifest_obj if "tile_m" in manifest_obj else {}

    sys_clk_hz = (
        _parse_optional_positive_int(manifest_obj.get("sys_clk_hz"))
        or _parse_optional_positive_int(manifest_obj.get("sys_clk_freq"))
        or _parse_optional_positive_int(constants.get("litenpu_sys_clk_freq"))
        or _parse_optional_positive_int(constants.get("config_clock_frequency"))
    )
    raw_clock_domain = manifest_obj.get("clock_domain") or constants.get("litenpu_clock_domain")
    clock_domain = (
        str(raw_clock_domain).strip().strip('"').strip("'").lower()
        if raw_clock_domain not in (None, "")
        else None
    )
    npu_clk_hz = (
        _parse_optional_positive_int(manifest_obj.get("npu_clk_hz"))
        or _parse_optional_positive_int(manifest_obj.get("npu_clk_freq"))
        or _parse_optional_positive_int(constants.get("litenpu_npu_clk_freq"))
    )
    if npu_clk_hz is None and sys_clk_hz is not None and (clock_domain in (None, "sys")):
        npu_clk_hz = sys_clk_hz

    if clock_domain is not None:
        clock_domain_async: bool | None = clock_domain != "sys"
    elif sys_clk_hz is not None and npu_clk_hz is not None:
        clock_domain_async = int(npu_clk_hz) != int(sys_clk_hz)
    else:
        clock_domain_async = None

    num_cores = (
        _parse_optional_positive_int(manifest_obj.get("num_cores"))
        or _parse_optional_positive_int(constants.get("litenpu_num_cores"))
    )
    if num_cores is None:
        core_matches = [k for k in constants if _CORE_TILE_M_RE.match(k)]
        if len(core_matches) > 1:
            num_cores = len(core_matches)
    if num_cores is None and hw_cfg is not None and int(hw_cfg.num_engines) > 0:
        num_cores = int(hw_cfg.num_engines)

    out: dict[str, Any] = {
        "hw_dir": sanitize_telemetry_path(target),
        "sys_clk_hz": sys_clk_hz,
        "npu_clk_hz": npu_clk_hz,
        "clock_domain_async": clock_domain_async,
        "num_cores": num_cores,
        "bitstream_sha256": bit_sha256,
        "bitstream_file": bit_file,
    }

    if hw_cfg is not None:
        dma_bw = int(hw_cfg.dma_bus_width)
        onchip_per_core = int(hw_cfg.onchip_arena_bytes)
        out.update(
            {
                "tile_m": int(hw_cfg.tile_m),
                "tile_n": int(hw_cfg.tile_n),
                "tile_k": int(hw_cfg.tile_k),
                "simd_k": int(hw_cfg.simd_k),
                "lanes_n": int(hw_cfg.lanes_n),
                "dma_bus_width": dma_bw,
                "dma_bytes": dma_bw // 8,
                "feature_mask": int(hw_cfg.feature_mask),
                "dtype_mask": int(hw_cfg.dtype_mask),
                "onchip_arena_bytes": onchip_per_core,
                "onchip_total_bytes": (
                    onchip_per_core * int(num_cores) if num_cores is not None else onchip_per_core
                ),
                "vram_bytes": int(hw_cfg.vram_bytes) if int(hw_cfg.vram_bytes) > 0 else None,
            }
        )
    else:
        for dst_k, m_k, c_k in (
            ("tile_m", "tile_m", "litenpu_tile_m"),
            ("tile_n", "tile_n", "litenpu_tile_n"),
            ("tile_k", "tile_k", "litenpu_tile_k"),
            ("simd_k", "simd_k", "litenpu_simd_k"),
            ("lanes_n", "lanes_n", "litenpu_lanes_n"),
            ("dma_bus_width", "dma_bus_width", "litenpu_dma_bus_width"),
        ):
            val = _parse_optional_positive_int(m_cfg.get(m_k)) or _parse_optional_positive_int(
                constants.get(c_k)
            )
            if val is not None:
                out[dst_k] = val
        if "dma_bus_width" in out:
            out["dma_bytes"] = int(out["dma_bus_width"]) // 8
        fm = _parse_optional_u32(m_cfg.get("feature_mask"))
        if fm is None:
            fm = _parse_optional_u32(constants.get("litenpu_feature_mask"))
        if fm is not None:
            out["feature_mask"] = fm
        dm = _parse_optional_u32(m_cfg.get("dtype_mask"))
        if dm is None:
            dm = _parse_optional_u32(constants.get("litenpu_dtype_mask"))
        if dm is not None:
            out["dtype_mask"] = dm
        onchip_b = _parse_optional_u32(m_cfg.get("onchip_arena_bytes"))
        if onchip_b is None:
            onchip_b = _parse_optional_u32(constants.get("litenpu_onchip_arena_bytes"))
        if onchip_b is None:
            onchip_kb = _parse_optional_u32(m_cfg.get("onchip_arena_kb"))
            if onchip_kb is None:
                onchip_kb = _parse_optional_u32(constants.get("litenpu_onchip_arena_kb"))
            if onchip_kb is not None:
                onchip_b = int(onchip_kb) * 1024
        if onchip_b is not None:
            out["onchip_arena_bytes"] = int(onchip_b)
            out["onchip_total_bytes"] = (
                int(onchip_b) * int(num_cores) if num_cores is not None else int(onchip_b)
            )

    explicit_cfg_id = _parse_optional_u32(manifest_obj.get("hw_config_id"))
    if explicit_cfg_id is None:
        explicit_cfg_id = _parse_optional_u32(constants.get("litenpu_hw_config_id"))
    if explicit_cfg_id is not None:
        out["hw_config_id_u32"] = explicit_cfg_id
        out["hw_config_id"] = f"0x{explicit_cfg_id:08x}"
        out["hw_config_id_source"] = "hw_dir_manifest"
    elif hw_cfg is not None:
        computed = _compute_offline_hw_config_id(
            hw_cfg,
            sys_clk_hz=sys_clk_hz,
            npu_clk_hz=npu_clk_hz,
            clock_domain_async=bool(clock_domain_async),
        )
        if computed is not None:
            out["hw_config_id_u32"] = computed
            out["hw_config_id"] = f"0x{computed:08x}"
            out["hw_config_id_source"] = "hw_dir_computed"

    return out


def collect_hw_fingerprint(
    *,
    lib_so: Path | str | None = None,
    uri: str | None = None,
    hw_dir: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    manifest: dict[str, Any] | None = None,
    hw_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect hardware/config fingerprint telemetry with graceful multi-source fallback.

    Source priority:
      1. Live runtime `litenpu_get_hw_info()` (via `hw_info` override or `lib_so` + `uri`).
      2. Offline `hw_dir` (`hw_manifest.json` / `bundle_manifest.json` / `csr.csv` + bitstream SHA-256).
      3. Bundle `llm_manifest.json` (`hw_geometry`, `target_cores`).

    Never raises on missing/legacy `hw_info`, missing/corrupt `hw_dir`, or missing
    manifest fields; never emits absolute filesystem paths.
    """
    live_info = hw_info if isinstance(hw_info, dict) else query_device_hw_info(lib_so, uri)
    hw_dir_meta = _read_hw_dir_metadata(hw_dir) if hw_dir is not None else None

    man_dict: dict[str, Any] = {}
    if isinstance(manifest, dict):
        man_dict = manifest
    elif bundle_dir is not None:
        mp = Path(bundle_dir) / "llm_manifest.json"
        if mp.is_file():
            try:
                raw_m = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict):
                    man_dict = raw_m
            except Exception:
                man_dict = {}

    man_geom = man_dict.get("hw_geometry")
    if not isinstance(man_geom, dict):
        man_geom = {}

    sources: list[str] = []
    if live_info:
        sources.append("hw_info")
    if hw_dir_meta:
        sources.append("hw_dir")
    if man_geom or man_dict.get("target_cores") is not None:
        sources.append("manifest")

    def _pick(*candidates: Any) -> Any:
        for val in candidates:
            if val is not None:
                return val
        return None

    live_flags = live_info.get("info_flags") if live_info else None
    live_clocks_valid = (
        bool(live_info.get("clocks_valid"))
        if (live_info and "clocks_valid" in live_info)
        else (bool(int(live_flags) & _HW_INFO_FLAG_CLOCKS_VALID) if live_flags is not None else False)
    )
    live_cfg_id_valid = (
        bool(live_info.get("config_id_valid"))
        if (live_info and "config_id_valid" in live_info)
        else (bool(int(live_flags) & _HW_INFO_FLAG_CONFIG_ID_VALID) if live_flags is not None else False)
    )

    live_npu_clk = (
        _parse_optional_positive_int(live_info.get("npu_clk_hz"))
        if (live_info and live_clocks_valid)
        else None
    )
    live_sys_clk = (
        _parse_optional_positive_int(live_info.get("sys_clk_hz"))
        if (live_info and live_clocks_valid)
        else None
    )
    live_cfg_id_u32 = (
        _parse_optional_u32(live_info.get("hw_config_id_u32", live_info.get("hw_config_id")))
        if (live_info and live_cfg_id_valid)
        else None
    )

    if live_cfg_id_u32 is not None:
        hw_config_id_u32: int | None = live_cfg_id_u32
        hw_config_id_source: str | None = "hw_info"
    elif hw_dir_meta and hw_dir_meta.get("hw_config_id_u32") is not None:
        hw_config_id_u32 = int(hw_dir_meta["hw_config_id_u32"])
        hw_config_id_source = str(hw_dir_meta.get("hw_config_id_source") or "hw_dir")
    else:
        hw_config_id_u32 = None
        hw_config_id_source = None

    hw_config_id = f"0x{hw_config_id_u32:08x}" if hw_config_id_u32 is not None else None

    if live_npu_clk is not None or live_sys_clk is not None:
        npu_clk_hz = live_npu_clk if live_npu_clk is not None else (
            hw_dir_meta.get("npu_clk_hz") if hw_dir_meta else None
        )
        sys_clk_hz = live_sys_clk if live_sys_clk is not None else (
            hw_dir_meta.get("sys_clk_hz") if hw_dir_meta else None
        )
        clk_source: str | None = "hw_info"
    elif hw_dir_meta and (
        hw_dir_meta.get("npu_clk_hz") is not None or hw_dir_meta.get("sys_clk_hz") is not None
    ):
        npu_clk_hz = hw_dir_meta.get("npu_clk_hz")
        sys_clk_hz = hw_dir_meta.get("sys_clk_hz")
        clk_source = "hw_dir"
    else:
        npu_clk_hz = None
        sys_clk_hz = None
        clk_source = None

    clock_domain_async = _pick(
        live_info.get("clock_domain_async") if live_info else None,
        hw_dir_meta.get("clock_domain_async") if hw_dir_meta else None,
    )

    def _geom_int(key: str) -> int | None:
        return _pick(
            _parse_optional_positive_int(live_info.get(key)) if live_info else None,
            _parse_optional_positive_int(hw_dir_meta.get(key)) if hw_dir_meta else None,
            _parse_optional_positive_int(man_geom.get(key)),
        )

    tile_m = _geom_int("tile_m")
    tile_n = _geom_int("tile_n")
    tile_k = _geom_int("tile_k")
    simd_k = _geom_int("simd_k")
    lanes_n = _geom_int("lanes_n")
    dma_bytes = _geom_int("dma_bytes")
    dma_bus_width = _geom_int("dma_bus_width")
    if dma_bus_width is None and dma_bytes is not None:
        dma_bus_width = dma_bytes * 8
    if dma_bytes is None and dma_bus_width is not None:
        dma_bytes = dma_bus_width // 8

    feature_mask = _pick(
        _parse_optional_u32(live_info.get("feature_mask")) if live_info else None,
        _parse_optional_u32(hw_dir_meta.get("feature_mask")) if hw_dir_meta else None,
        _parse_optional_u32(man_geom.get("feature_mask")),
    )
    dtype_mask = _pick(
        _parse_optional_u32(live_info.get("dtype_mask")) if live_info else None,
        _parse_optional_u32(hw_dir_meta.get("dtype_mask")) if hw_dir_meta else None,
    )
    num_cores = _pick(
        _parse_optional_positive_int(live_info.get("num_cores")) if live_info else None,
        _parse_optional_positive_int(hw_dir_meta.get("num_cores")) if hw_dir_meta else None,
        _parse_optional_positive_int(man_dict.get("target_cores")),
    )

    live_onchip = (
        live_info.get("onchip_per_core_bytes")
        if (live_info and live_info.get("onchip_per_core_bytes") is not None)
        else (
            live_info.get("onchip_arena_bytes")
            if (live_info and live_info.get("onchip_arena_bytes") is not None)
            else None
        )
    )
    onchip_arena_bytes = _pick(
        _parse_optional_u32(live_onchip),
        _parse_optional_u32(hw_dir_meta.get("onchip_arena_bytes")) if hw_dir_meta else None,
        _parse_optional_u32(man_geom.get("onchip_arena_bytes")),
    )
    onchip_total_bytes = _pick(
        _parse_optional_u32(live_info.get("onchip_total_bytes")) if live_info else None,
        _parse_optional_u32(hw_dir_meta.get("onchip_total_bytes")) if hw_dir_meta else None,
        (
            int(onchip_arena_bytes) * int(num_cores)
            if (onchip_arena_bytes is not None and num_cores is not None)
            else None
        ),
    )
    vram_bytes = _pick(
        _parse_optional_positive_int(live_info.get("vram_bytes")) if live_info else None,
        _parse_optional_positive_int(hw_dir_meta.get("vram_bytes")) if hw_dir_meta else None,
    )

    bitstream_sha256 = hw_dir_meta.get("bitstream_sha256") if hw_dir_meta else None
    bitstream_file = hw_dir_meta.get("bitstream_file") if hw_dir_meta else None
    sanitized_hw_dir = (
        hw_dir_meta.get("hw_dir")
        if hw_dir_meta
        else (sanitize_telemetry_path(hw_dir) if hw_dir is not None else None)
    )

    return {
        "schema_version": 1,
        "source": sources[0] if sources else "unavailable",
        "sources": sources,
        "hw_config_id": hw_config_id,
        "hw_config_id_u32": hw_config_id_u32,
        "hw_config_id_source": hw_config_id_source,
        "feature_mask": feature_mask,
        "features": _format_feature_mask_expr(feature_mask),
        "dtype_mask": dtype_mask,
        "num_cores": num_cores,
        "geometry": {
            "tile_m": tile_m,
            "tile_n": tile_n,
            "tile_k": tile_k,
            "simd_k": simd_k,
            "lanes_n": lanes_n,
            "dma_bus_width": dma_bus_width,
            "dma_bytes": dma_bytes,
        },
        "npu_clk_hz": npu_clk_hz,
        "sys_clk_hz": sys_clk_hz,
        "clk_source": clk_source,
        "clock_domain_async": clock_domain_async,
        "onchip_arena_bytes": onchip_arena_bytes,
        "onchip_total_bytes": onchip_total_bytes,
        "vram_bytes": vram_bytes,
        "info_flags": int(live_flags) if live_flags is not None else None,
        "bitstream_sha256": bitstream_sha256,
        "bitstream_file": bitstream_file,
        "hw_dir": sanitized_hw_dir,
    }


query_hw_fingerprint = collect_hw_fingerprint


# --------------------------------------------------------------------------- #
# Structured Snapshots, Deltas, ORT Profile & Metrics Summaries               #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HardwareTelemetrySnapshot:
    """Typed snapshot of live LiteNPU device + monitor counters."""

    name: str
    num_cores: int
    mem_total_bytes: int
    mem_free_bytes: int
    mem_used_bytes: int
    completed_jobs: int
    failed_jobs: int
    total_hw_cycles: int
    total_stall_cycles: int
    per_core_completed: tuple[int, ...]
    h2c_bytes: int | None = None
    c2h_bytes: int | None = None
    per_core_busy_cycles: tuple[int, ...] | None = None
    per_core_stall_cycles: tuple[int, ...] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareTelemetrySnapshot:
        return cls(
            name=str(data.get("name", "")),
            num_cores=int(data.get("num_cores", 0)),
            mem_total_bytes=int(data.get("mem_total_bytes", 0)),
            mem_free_bytes=int(data.get("mem_free_bytes", 0)),
            mem_used_bytes=int(data.get("mem_used_bytes", 0)),
            completed_jobs=int(data.get("completed_jobs", 0)),
            failed_jobs=int(data.get("failed_jobs", 0)),
            total_hw_cycles=int(data.get("total_hw_cycles", 0)),
            total_stall_cycles=int(data.get("total_stall_cycles", 0)),
            per_core_completed=tuple(int(x) for x in data.get("per_core_completed", ())),
            h2c_bytes=(int(data["h2c_bytes"]) if data.get("h2c_bytes") is not None else None),
            c2h_bytes=(int(data["c2h_bytes"]) if data.get("c2h_bytes") is not None else None),
            per_core_busy_cycles=(
                tuple(int(x) for x in data["per_core_busy_cycles"])
                if data.get("per_core_busy_cycles") is not None
                else None
            ),
            per_core_stall_cycles=(
                tuple(int(x) for x in data["per_core_stall_cycles"])
                if data.get("per_core_stall_cycles") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "num_cores": int(self.num_cores),
            "mem_total_bytes": int(self.mem_total_bytes),
            "mem_free_bytes": int(self.mem_free_bytes),
            "mem_used_bytes": int(self.mem_used_bytes),
            "completed_jobs": int(self.completed_jobs),
            "failed_jobs": int(self.failed_jobs),
            "total_hw_cycles": int(self.total_hw_cycles),
            "total_stall_cycles": int(self.total_stall_cycles),
            "per_core_completed": list(self.per_core_completed),
        }
        if self.h2c_bytes is not None:
            out["h2c_bytes"] = int(self.h2c_bytes)
        if self.c2h_bytes is not None:
            out["c2h_bytes"] = int(self.c2h_bytes)
        if self.per_core_busy_cycles is not None:
            out["per_core_busy_cycles"] = list(self.per_core_busy_cycles)
        if self.per_core_stall_cycles is not None:
            out["per_core_stall_cycles"] = list(self.per_core_stall_cycles)
        return out


@dataclass(frozen=True)
class TelemetryDelta:
    """Per-run or per-turn hardware telemetry counter delta."""

    device: str | None
    vram_allocated_mib: float | None
    vram_total_mib: float | None
    jobs_completed: int
    per_core_jobs: tuple[int, ...]
    hw_cycles: int
    failed_jobs: int
    h2c_bytes: int | None = None
    c2h_bytes: int | None = None
    stall_cycles: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetryDelta:
        return cls(
            device=(str(data["device"]) if data.get("device") is not None else None),
            vram_allocated_mib=(
                float(data["vram_allocated_mib"])
                if data.get("vram_allocated_mib") is not None
                else None
            ),
            vram_total_mib=(
                float(data["vram_total_mib"])
                if data.get("vram_total_mib") is not None
                else None
            ),
            jobs_completed=int(data.get("jobs_completed", 0)),
            per_core_jobs=tuple(int(x) for x in data.get("per_core_jobs", ())),
            hw_cycles=int(data.get("hw_cycles", 0)),
            failed_jobs=int(data.get("failed_jobs", 0)),
            h2c_bytes=(int(data["h2c_bytes"]) if data.get("h2c_bytes") is not None else None),
            c2h_bytes=(int(data["c2h_bytes"]) if data.get("c2h_bytes") is not None else None),
            stall_cycles=(
                int(data["stall_cycles"]) if data.get("stall_cycles") is not None else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "device": self.device,
            "vram_allocated_mib": self.vram_allocated_mib,
            "vram_total_mib": self.vram_total_mib,
            "jobs_completed": int(self.jobs_completed),
            "per_core_jobs": list(self.per_core_jobs),
            "hw_cycles": int(self.hw_cycles),
            "failed_jobs": int(self.failed_jobs),
        }
        if self.h2c_bytes is not None:
            out["h2c_bytes"] = int(self.h2c_bytes)
        if self.c2h_bytes is not None:
            out["c2h_bytes"] = int(self.c2h_bytes)
        if self.stall_cycles is not None:
            out["stall_cycles"] = int(self.stall_cycles)
        return out


def _as_telemetry_mapping(
    snap: Mapping[str, Any] | HardwareTelemetrySnapshot | None,
) -> Mapping[str, Any] | None:
    if snap is None:
        return None
    if isinstance(snap, HardwareTelemetrySnapshot):
        return snap.to_dict()
    return snap


def summarize_hw_telemetry_delta(
    tele_start: Mapping[str, Any] | HardwareTelemetrySnapshot | None,
    tele_end: Mapping[str, Any] | HardwareTelemetrySnapshot | None,
    *,
    device_name: str | None = None,
    vram_allocated_mib: float | None = None,
    vram_total_mib: float | None = None,
) -> dict[str, Any] | None:
    """Compute a per-run hardware telemetry delta (preserving legacy keys + optional H2C/C2H)."""
    t0 = _as_telemetry_mapping(tele_start)
    t1 = _as_telemetry_mapping(tele_end)
    if not t0 or not t1:
        return None
    ncores = min(
        int(t1.get("num_cores", 0)),
        len(t0.get("per_core_completed", ())),
        len(t1.get("per_core_completed", ())),
    )
    out: dict[str, Any] = {
        "device": device_name or t1.get("name"),
        "vram_allocated_mib": vram_allocated_mib,
        "vram_total_mib": vram_total_mib,
        "jobs_completed": int(t1["completed_jobs"] - t0["completed_jobs"]),
        "per_core_jobs": [
            int(t1["per_core_completed"][c] - t0["per_core_completed"][c])
            for c in range(ncores)
        ],
        "hw_cycles": int(t1["total_hw_cycles"] - t0["total_hw_cycles"]),
        "failed_jobs": int(t1["failed_jobs"] - t0["failed_jobs"]),
    }
    if t0.get("h2c_bytes") is not None and t1.get("h2c_bytes") is not None:
        out["h2c_bytes"] = max(0, int(t1["h2c_bytes"]) - int(t0["h2c_bytes"]))
    if t0.get("c2h_bytes") is not None and t1.get("c2h_bytes") is not None:
        out["c2h_bytes"] = max(0, int(t1["c2h_bytes"]) - int(t0["c2h_bytes"]))
    if (
        t0.get("total_stall_cycles") is not None
        and t1.get("total_stall_cycles") is not None
    ):
        out["stall_cycles"] = max(
            0, int(t1["total_stall_cycles"]) - int(t0["total_stall_cycles"])
        )
    return out


def compute_telemetry_delta(
    tele_start: Mapping[str, Any] | HardwareTelemetrySnapshot | None,
    tele_end: Mapping[str, Any] | HardwareTelemetrySnapshot | None,
    *,
    device_name: str | None = None,
    vram_allocated_mib: float | None = None,
    vram_total_mib: float | None = None,
) -> TelemetryDelta | None:
    """Compute a typed `TelemetryDelta` from two telemetry snapshots."""
    raw = summarize_hw_telemetry_delta(
        tele_start,
        tele_end,
        device_name=device_name,
        vram_allocated_mib=vram_allocated_mib,
        vram_total_mib=vram_total_mib,
    )
    return TelemetryDelta.from_dict(raw) if raw is not None else None


def format_telemetry_summary(
    delta: TelemetryDelta | Mapping[str, Any],
    *,
    estimated_vram_1x_mib: float | None = None,
) -> str:
    """Format a compact `[hw] ...` telemetry summary line for CLI runners."""
    d = delta.to_dict() if isinstance(delta, TelemetryDelta) else dict(delta)
    est_part = (
        f" (est_1x={estimated_vram_1x_mib} MiB)"
        if estimated_vram_1x_mib is not None
        else ""
    )
    return (
        f"[hw] device={d.get('device')} vram_alloc={d.get('vram_allocated_mib')} MiB"
        f"{est_part} jobs={d.get('jobs_completed')} "
        f"per_core={d.get('per_core_jobs')} cycles={d.get('hw_cycles')} "
        f"failed={d.get('failed_jobs')}"
    )


def summarize_ort_profile_json(
    profile_path: Path | str,
    *,
    base_dir: Path | str | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Parse an ONNX Runtime Chrome-trace profile JSON into a portable summary dict.

    Never emits absolute filesystem paths and raises on malformed files so callers
    can wrap it in non-fatal error handling.
    """
    p = Path(profile_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"ORT profile JSON root must be a list, got {type(raw).__name__}.")

    by_op: dict[str, dict[str, int]] = {}
    total_node_events = 0
    total_node_us = 0
    custom_op_count = 0
    custom_op_us = 0
    host_op_count = 0
    host_op_us = 0

    for ev in raw:
        if not isinstance(ev, dict):
            continue
        if str(ev.get("cat", "")) != "Node":
            continue
        dur = ev.get("dur")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool):
            continue
        dur_us = max(0, int(round(float(dur))))
        args = ev.get("args")
        op_name = (
            str(args.get("op_name", ""))
            if isinstance(args, dict) and args.get("op_name")
            else str(ev.get("name", "unknown"))
        )
        total_node_events += 1
        total_node_us += dur_us
        if op_name == _LITENPU_CUSTOM_OP_NAME:
            custom_op_count += 1
            custom_op_us += dur_us
        else:
            host_op_count += 1
            host_op_us += dur_us
        rec = by_op.get(op_name)
        if rec is None:
            by_op[op_name] = {"count": 1, "total_us": dur_us, "max_us": dur_us}
        else:
            rec["count"] += 1
            rec["total_us"] += dur_us
            if dur_us > rec["max_us"]:
                rec["max_us"] = dur_us

    ranked = sorted(
        (
            {
                "op_name": op_name,
                "count": int(st["count"]),
                "total_us": int(st["total_us"]),
                "max_us": int(st["max_us"]),
            }
            for op_name, st in by_op.items()
        ),
        key=lambda item: (-item["total_us"], item["op_name"]),
    )
    cap = max(1, int(top_k))
    return {
        "enabled": True,
        "status": "ok",
        "profile_file": sanitize_telemetry_path(p, base_dir=base_dir),
        "total_events": len(raw),
        "total_node_events": int(total_node_events),
        "total_node_us": int(total_node_us),
        "litenpu_custom_op_count": int(custom_op_count),
        "litenpu_custom_op_us": int(custom_op_us),
        "host_op_count": int(host_op_count),
        "host_op_us": int(host_op_us),
        "top_ops": ranked[:cap],
    }


def build_metrics_summary(
    manifest: Mapping[str, Any],
    runs: Sequence[Mapping[str, Any]],
    *,
    vram_allocated_mib: float | None = None,
    vram_total_mib: float | None = None,
    ort_profile_enabled: bool = False,
) -> dict[str, Any]:
    """Aggregate per-model prefill/decode/VRAM/telemetry metrics across CLI runs (pure stdlib)."""
    ttft_vals = [float(r["ttft_ms"]) for r in runs if r.get("ttft_ms") is not None]
    pre_tps = [float(r["prefill_tok_s"]) for r in runs if r.get("prefill_tok_s") is not None]
    dec_ms = [
        float(r["decode_ms_per_tok"])
        for r in runs
        if int(r.get("decode_steps", 0)) > 0 and r.get("decode_ms_per_tok") is not None
    ]
    dec_tps = [
        float(r["decode_tok_s"])
        for r in runs
        if int(r.get("decode_steps", 0)) > 0 and r.get("decode_tok_s") is not None
    ]
    hw_runs = [r["hw_telemetry"] for r in runs if isinstance(r.get("hw_telemetry"), Mapping)]
    h2c_vals = [int(t["h2c_bytes"]) for t in hw_runs if t.get("h2c_bytes") is not None]
    c2h_vals = [int(t["c2h_bytes"]) for t in hw_runs if t.get("c2h_bytes") is not None]
    jobs_vals = [int(t["jobs_completed"]) for t in hw_runs if t.get("jobs_completed") is not None]
    cyc_vals = [int(t["hw_cycles"]) for t in hw_runs if t.get("hw_cycles") is not None]
    fail_vals = [int(t["failed_jobs"]) for t in hw_runs if t.get("failed_jobs") is not None]

    return {
        "model": manifest.get("repo_id"),
        "architecture": manifest.get("architecture"),
        "parallel_profile": manifest.get("parallel_profile"),
        "prefill_m": manifest.get("prefill_m"),
        "runs_count": len(runs),
        "session_load_s": runs[0].get("session_load_s") if runs else None,
        "ttft_ms_mean": round(float(statistics.fmean(ttft_vals)), 2) if ttft_vals else None,
        "ttft_ms_median": round(float(statistics.median(ttft_vals)), 2) if ttft_vals else None,
        "prefill_tok_s_mean": round(float(statistics.fmean(pre_tps)), 2) if pre_tps else None,
        "decode_ms_per_tok_mean": round(float(statistics.fmean(dec_ms)), 2) if dec_ms else None,
        "decode_tok_s_mean": round(float(statistics.fmean(dec_tps)), 2) if dec_tps else None,
        "estimated_vram_1x_mib": round(
            manifest.get("estimated_vram_1x_bytes", 0) / (1024 * 1024), 2
        ),
        "vram_allocated_mib": vram_allocated_mib,
        "vram_total_mib": vram_total_mib,
        "h2c_bytes_total": int(sum(h2c_vals)) if h2c_vals else None,
        "c2h_bytes_total": int(sum(c2h_vals)) if c2h_vals else None,
        "jobs_completed_total": int(sum(jobs_vals)) if jobs_vals else None,
        "hw_cycles_total": int(sum(cyc_vals)) if cyc_vals else None,
        "failed_jobs_total": int(sum(fail_vals)) if fail_vals else None,
        "ort_profile_enabled": bool(ort_profile_enabled),
    }


__all__ = [
    "CANONICAL_URI_SCHEMES",
    "HardwareTelemetrySnapshot",
    "TelemetryDelta",
    "_HW_INFO_ABI_VERSION",
    "_HW_INFO_FLAG_CLOCKS_VALID",
    "_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC",
    "_HW_INFO_FLAG_CONFIG_ID_VALID",
    "_HW_INFO_FLAG_MONOTONIC_TELEMETRY",
    "_HW_INFO_SIZE",
    "_LitenpuDeviceInfo",
    "_LitenpuDeviceStats",
    "_LitenpuHwInfo",
    "_LitenpuMonitorCore",
    "_LitenpuMonitorSnapshot",
    "_MONITOR_CORE_SIZE",
    "_MONITOR_MAX_CORES",
    "_MONITOR_SNAPSHOT_SIZE",
    "_scrub_paths_in_text",
    "build_metrics_summary",
    "check_plugin_overlay_path",
    "collect_hw_fingerprint",
    "compute_telemetry_delta",
    "format_telemetry_summary",
    "is_mock_uri",
    "query_device_hw_info",
    "query_device_telemetry",
    "query_hw_fingerprint",
    "query_monitor_telemetry",
    "resolve_custom_op_plugin_path",
    "resolve_ep_plugin_path",
    "resolve_liblitenpu_path",
    "sanitize_telemetry_path",
    "scrub_paths_in_text",
    "summarize_hw_telemetry_delta",
    "summarize_ort_profile_json",
    "validate_device_uri",
    "validate_relative_pkg_path",
]
