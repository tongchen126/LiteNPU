#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Engine-neutral multi-turn chat protocol, context management, and REPL helpers.

Pure Python leaf module shared by the two completely independent chat demos:
  * `demo/app_common/llm/chat_ort_litenpu.py` (pure `onnxruntime`)
  * `demo/app_common/llm/chat_genai_litenpu.py` (`onnxruntime-genai`)

Contains ZERO `onnxruntime` and ZERO `onnxruntime_genai` imports.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any, Callable, Sequence
import zlib


# --------------------------------------------------------------------------- #
# Path Sanitization & Hardware/Config Fingerprint Telemetry (Pure-Python)     #
# --------------------------------------------------------------------------- #

_LITENPU_REPO_ROOT = Path(__file__).resolve().parents[3]

_HW_INFO_ABI_VERSION = 1
_HW_INFO_SIZE = 176
_HW_INFO_FLAG_CLOCKS_VALID = 1 << 0
_HW_INFO_FLAG_MONOTONIC_TELEMETRY = 1 << 1
_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC = 1 << 2
_HW_INFO_FLAG_CONFIG_ID_VALID = 1 << 3

_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CORE_TILE_M_RE = re.compile(r"^litenpu(\d*)_tile_m$")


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


def _scrub_paths_in_text(text: str, paths: Sequence[Path | str | None] = ()) -> str:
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
    # Also scrub any remaining leading-slash absolute paths from OS error messages.
    def _scrub_abs(match: re.Match[str]) -> str:
        tok = match.group(0)
        return sanitize_telemetry_path(tok) or "."

    out = re.sub(r"(?<![A-Za-z0-9_.:/])(?:/[A-Za-z0-9._+-]+){2,}", _scrub_abs, out)
    return out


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

    # Live hw_info fields (strictly honoring CLOCKS_VALID / CONFIG_ID_VALID gates).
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


# --------------------------------------------------------------------------- #
# Multi-Turn Chat Template Protocol                                           #
# --------------------------------------------------------------------------- #

# Assistant generation-prefix polarity modes for thinking-capable chatml
# templates (detected from the template's `enable_thinking` branch):
#   * `open_on_true`:   Qwen3.5 convention — `thinking=True` appends `<think>\n`,
#                       `thinking=False` appends an explicit closed empty block
#                       `<think>\n\n</think>\n\n`.
#   * `closed_on_false`: Qwen3 convention — `thinking=False` appends the explicit
#                       closed empty block, `thinking=True` keeps the plain
#                       `<|im_start|>assistant\n` prefix (the model emits its own
#                       `<think>` tag).
THINKING_PREFIX_MODE_OPEN_ON_TRUE = "open_on_true"
THINKING_PREFIX_MODE_CLOSED_ON_FALSE = "closed_on_false"

# The Jinja-free manual formatter cannot render a template's native
# `reasoning_effort` variable placement/semantics. Keep this False until a
# genuine template-native renderer exists; template scans only report
# `template_mentions_reasoning_effort` and never synthesize directives.
NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED = False

_EMPTY_CLOSED_THINK_BLOCK = "<think>\n\n</think>\n\n"

# Per-image content placeholder emitted by Qwen3.5's chat template
# (`chat_template.jinja`: one `<|image_pad|>` later expanded by the vision module
# to `(t*h*w)/merge_size**2` visual tokens). Engine-neutral string constant only.
IMAGE_CONTENT_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def _validate_num_images(num_images: int) -> int:
    n_img = int(num_images)
    if n_img < 0:
        raise ValueError(f"num_images must be >= 0, got {num_images}.")
    return n_img


def _image_content_prefix(num_images: int, user: str) -> str:
    n_img = _validate_num_images(num_images)
    return (IMAGE_CONTENT_PLACEHOLDER * n_img) + user if n_img > 0 else user


def prefix_opens_thinking(prefix: str) -> bool:
    """Return True if an assistant generation prefix leaves `<think>` open."""
    return prefix.rfind("<think>") > prefix.rfind("</think>")


@dataclass(frozen=True)
class ChatTemplateSpec:
    family: str
    turn_end_token: str | None
    stop_strings: tuple[str, ...]
    # Capabilities are detected conservatively from `tokenizer_config.json`'s
    # inline `chat_template` Jinja source. Defaults keep manual positional
    # construction and legacy callers backward-compatible.
    supports_thinking: bool = False
    # Reserved for backward compatibility. `detect_chat_template()` always
    # reports False because the manual renderer does not implement native
    # template rendering of `reasoning_effort` and never injects a synthetic
    # directive.
    supports_reasoning_effort: bool = False
    # Raw template-scan metadata, kept separate from actual supported behavior:
    # True when a Jinja expression/statement references `reasoning_effort`/`effort`.
    template_mentions_reasoning_effort: bool = False
    # Chatml thinking prefix polarity derived from the template; defaults to the
    # Qwen3.5 (`open_on_true`) convention for legacy/manual specs.
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE
    # True when the manual formatter emits a complete template-native prompt
    # including every special token (e.g. DeepSeek `<｜begin▁of▁sentence｜>` /
    # role markers, or Gemma `<bos>` / `<start_of_turn>` / `<end_of_turn>`).
    # Callers then encode with `add_special_tokens=False` so a tokenizer
    # post-processor (which may auto-prepend BOS) never duplicates special
    # tokens on first-turn, delta, or history replay prompts.
    template_owns_special_tokens: bool = False

    def format_assistant_prefix(
        self,
        *,
        thinking: bool = False,
        effort: str | None = None,
    ) -> str:
        """Return the assistant generation prefix for the template family.

        Thinking-capable chatml templates follow the polarity detected from
        their Jinja source (`thinking_prefix_mode`): Qwen3.5 opens `<think>\n`
        when thinking is enabled and emits an explicit empty closed block when
        disabled; Qwen3 keeps the plain assistant prefix when thinking is
        enabled and emits the closed block when disabled. Plain chatml templates
        keep the historical `<|im_start|>assistant\n` prefix. `effort` is
        validated for API consistency but never rendered (no native template
        effort rendering is implemented and no synthetic directive is injected).
        """
        if effort is not None:
            normalize_reasoning_effort(effort)
        if self.family == "chatml":
            prefix = "<|im_start|>assistant\n"
            if not self.supports_thinking:
                return prefix
            if self.thinking_prefix_mode == THINKING_PREFIX_MODE_CLOSED_ON_FALSE:
                return prefix if thinking else prefix + _EMPTY_CLOSED_THINK_BLOCK
            return prefix + ("<think>\n" if thinking else _EMPTY_CLOSED_THINK_BLOCK)
        if self.family == "llama3":
            return "<|start_header_id|>assistant<|end_header_id|>\n\n"
        if self.family == "zephyr":
            return "<|assistant|>\n"
        if self.family == "deepseek":
            return "<｜Assistant｜>"
        if self.family == "gemma":
            return "<start_of_turn>model\n"
        return "Assistant: "

    def format_first_turn(
        self,
        system: str,
        user: str,
        *,
        thinking: bool = False,
        effort: str | None = None,
        num_images: int = 0,
    ) -> str:
        if effort is not None:
            normalize_reasoning_effort(effort)
        n_img = _validate_num_images(num_images)
        if n_img > 0 and self.family != "chatml":
            raise ValueError(
                f"Image content placeholders require a chatml chat template; "
                f"got family '{self.family}'."
            )
        if self.family == "chatml":
            user_content = _image_content_prefix(n_img, user)
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                + self.format_assistant_prefix(thinking=thinking)
            )
        if self.family == "llama3":
            return (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if self.family == "zephyr":
            return f"<|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n"
        if self.family == "deepseek":
            return f"<｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜>"
        if self.family == "gemma":
            # Official Gemma template emits BOS explicitly and folds any system
            # prompt into the first user turn as `<system>\n\n`, with message
            # contents trimmed. The manual formatter owns the special tokens, so
            # callers encode with `add_special_tokens=False` (no duplicate BOS).
            first_user_prefix = f"{system}\n\n" if system else ""
            return (
                f"<bos><start_of_turn>user\n{first_user_prefix}{user.strip()}"
                "<end_of_turn>\n<start_of_turn>model\n"
            )
        return f"System: {system}\n\nUser: {user}\nAssistant: "

    def format_next_turn(
        self,
        user: str,
        *,
        prev_closed: bool,
        thinking: bool = False,
        effort: str | None = None,
        num_images: int = 0,
    ) -> str:
        if effort is not None:
            normalize_reasoning_effort(effort)
        n_img = _validate_num_images(num_images)
        if n_img > 0 and self.family != "chatml":
            raise ValueError(
                f"Image content placeholders require a chatml chat template; "
                f"got family '{self.family}'."
            )
        if self.family == "chatml":
            user_content = _image_content_prefix(n_img, user)
            prefix = "\n" if prev_closed else "<|im_end|>\n"
            return (
                f"{prefix}<|im_start|>user\n{user_content}<|im_end|>\n"
                + self.format_assistant_prefix(thinking=thinking)
            )
        if self.family == "llama3":
            prefix = "" if prev_closed else "<|eot_id|>"
            return (
                f"{prefix}<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if self.family == "zephyr":
            prefix = "\n" if prev_closed else "</s>\n"
            return f"{prefix}<|user|>\n{user}</s>\n<|assistant|>\n"
        if self.family == "deepseek":
            prefix = "" if prev_closed else "<｜end▁of▁sentence｜>"
            return f"{prefix}<｜User｜>{user}<｜Assistant｜>"
        if self.family == "gemma":
            prefix = "\n" if prev_closed else "<end_of_turn>\n"
            return (
                f"{prefix}<start_of_turn>user\n{user.strip()}"
                "<end_of_turn>\n<start_of_turn>model\n"
            )
        return f"\nUser: {user}\nAssistant: "

    def render_full_history(
        self,
        system: str,
        completed_turns: list[tuple[str, str]],
        next_user: str | None = None,
        *,
        thinking: bool = False,
        effort: str | None = None,
        turn_thinking: list[bool] | tuple[bool, ...] | None = None,
        next_thinking: bool | None = None,
        turn_image_counts: list[int] | tuple[int, ...] | None = None,
        next_image_count: int = 0,
    ) -> str:
        """Render `[system + completed_turns (+ optional next_user)]` from position 0.

        `turn_thinking` supplies each completed turn's recorded thinking setting
        (so history replay reproduces per-turn prefixes after mid-chat toggles);
        when omitted all completed turns use `thinking`. `next_thinking` controls
        the trailing generation prompt (defaults to `thinking`). `turn_image_counts`
        / `next_image_count` emit one image content placeholder per attached image
        before each user text (chatml only; text-only output is byte-identical).
        """
        if effort is not None:
            normalize_reasoning_effort(effort)
        if turn_thinking is not None and len(turn_thinking) != len(completed_turns):
            raise ValueError("turn_thinking must match completed_turns length")
        if turn_image_counts is not None and len(turn_image_counts) != len(completed_turns):
            raise ValueError("turn_image_counts must match completed_turns length")
        nxt_thinking = bool(thinking if next_thinking is None else next_thinking)
        nxt_images = _validate_num_images(next_image_count)

        def _turn_thinking(idx: int) -> bool:
            if turn_thinking is None:
                return bool(thinking)
            return bool(turn_thinking[idx])

        def _turn_images(idx: int) -> int:
            if turn_image_counts is None:
                return 0
            return _validate_num_images(turn_image_counts[idx])

        def _assistant_content(text: str) -> str:
            # Official Gemma template applies Jinja `| trim` to every message
            # content, including assistant turns replayed in full history.
            return text.strip() if self.family == "gemma" else text

        if not completed_turns:
            if next_user is None:
                return ""
            return self.format_first_turn(
                system, next_user, thinking=nxt_thinking, num_images=nxt_images
            )
        u0, a0 = completed_turns[0]
        parts = [
            self.format_first_turn(
                system,
                u0,
                thinking=_turn_thinking(0),
                num_images=_turn_images(0),
            ),
            _assistant_content(a0),
        ]
        for idx, (u, a) in enumerate(completed_turns[1:], start=1):
            parts.append(
                self.format_next_turn(
                    u,
                    prev_closed=False,
                    thinking=_turn_thinking(idx),
                    num_images=_turn_images(idx),
                )
            )
            parts.append(_assistant_content(a))
        if next_user is not None:
            parts.append(
                self.format_next_turn(
                    next_user,
                    prev_closed=False,
                    thinking=nxt_thinking,
                    num_images=nxt_images,
                )
            )
        return "".join(parts)


_JINJA_BLOCK_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_JINJA_STRING_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
_JINJA_EFFORT_IDENT_RE = re.compile(r"\b(?:reasoning_)?effort\b")
_JINJA_IF_RE = re.compile(r"\{%-?\s*if\b(?P<cond>.*?)-?%\}", re.DOTALL)


def _chat_template_text(tc: dict[str, Any]) -> str:
    raw = tc.get("chat_template", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, dict):
                parts.append(str(item.get("template", item.get("chat_template", ""))))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(raw, dict):
        return str(raw.get("template", raw.get("chat_template", "")))
    return str(raw or "")


def _template_supports_thinking(tpl: str) -> bool:
    return bool(re.search(r"\benable_thinking\b", tpl) or "<think>" in tpl)


def _template_thinking_prefix_mode(tpl: str) -> str:
    """Detect thinking assistant-prefix polarity from `enable_thinking` branches.

    Qwen3-style templates gate the empty closed block on
    `enable_thinking is false` (closed_on_false); Qwen3.5-style templates gate
    the open `<think>\n` on `enable_thinking is true` with an `else` closed
    block (open_on_true).
    """
    for match in _JINJA_IF_RE.finditer(tpl):
        cond = match.group("cond")
        if not re.search(r"\benable_thinking\b", cond):
            continue
        if (
            re.search(
                r"\benable_thinking\b\s*(?:is\s+false|==\s*false|!=\s*true|is\s+not\s+true)\b",
                cond,
            )
            or re.search(r"\bnot\s+enable_thinking\b", cond)
        ):
            return THINKING_PREFIX_MODE_CLOSED_ON_FALSE
        if re.search(
            r"\benable_thinking\b\s*(?:is\s+true|==\s*true|!=\s*false|is\s+not\s+false)\b",
            cond,
        ):
            return THINKING_PREFIX_MODE_OPEN_ON_TRUE
        # Bare truthiness check: `{% if enable_thinking %}` (ignore `is defined`).
        cleaned = re.sub(r"\benable_thinking\s+is\s+(?:defined|undefined)\b", " ", cond)
        if re.search(r"\benable_thinking\b", cleaned):
            return THINKING_PREFIX_MODE_OPEN_ON_TRUE
    return THINKING_PREFIX_MODE_OPEN_ON_TRUE


def _template_mentions_reasoning_effort(tpl: str) -> bool:
    """Detect a Jinja `reasoning_effort`/`effort` variable conservatively.

    This is raw template-scan metadata only (`template_mentions_reasoning_effort`),
    not a claim that the manual formatter can render it natively. Only Jinja
    expression/statement blocks (`{{ ... }}` / `{% ... %}`) are inspected, and
    quoted string literals are removed first so prose such as `"make an effort"`
    never triggers a false positive.
    """
    for block in _JINJA_BLOCK_RE.findall(tpl):
        cleaned = _JINJA_STRING_RE.sub(" ", block)
        if _JINJA_EFFORT_IDENT_RE.search(cleaned):
            return True
    return False


def detect_chat_template(bundle_dir: Path) -> ChatTemplateSpec:
    tc_path = Path(bundle_dir) / "tokenizer_config.json"
    tpl = ""
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(tc, dict):
            tpl = _chat_template_text(tc)
    thinking_detected = _template_supports_thinking(tpl)
    mentions_effort = _template_mentions_reasoning_effort(tpl)
    prefix_mode = _template_thinking_prefix_mode(tpl) if thinking_detected else THINKING_PREFIX_MODE_OPEN_ON_TRUE
    if "<|start_header_id|>" in tpl:
        return ChatTemplateSpec(
            family="llama3",
            turn_end_token="<|eot_id|>",
            stop_strings=("<|eot_id|>", "<|start_header_id|>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
        )
    if "<|im_start|>" in tpl:
        return ChatTemplateSpec(
            family="chatml",
            turn_end_token="<|im_end|>",
            stop_strings=("<|im_end|>", "<|im_start|>"),
            supports_thinking=thinking_detected,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            thinking_prefix_mode=prefix_mode,
        )
    if "<｜User｜>" in tpl and "<｜Assistant｜>" in tpl:
        return ChatTemplateSpec(
            family="deepseek",
            turn_end_token="<｜end▁of▁sentence｜>",
            stop_strings=("<｜end▁of▁sentence｜>", "<｜Assistant｜>", "<｜User｜>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            template_owns_special_tokens=True,
        )
    if "<start_of_turn>" in tpl and "<end_of_turn>" in tpl:
        # Gemma2/Gemma3 text templates: BOS + `<start_of_turn>{user|model|...}`
        # ... `<end_of_turn>\n` turns and a trailing `<start_of_turn>model\n`
        # generation prompt. These templates have no `enable_thinking` /
        # reasoning-effort controls; supports_thinking stays False because the
        # manual formatter does not implement any native thinking branch.
        return ChatTemplateSpec(
            family="gemma",
            turn_end_token="<end_of_turn>",
            stop_strings=("<end_of_turn>", "<start_of_turn>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            template_owns_special_tokens=True,
        )
    if "<|user|>" in tpl:
        return ChatTemplateSpec(
            family="zephyr",
            turn_end_token="</s>",
            stop_strings=("</s>", "<|user|>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
        )
    return ChatTemplateSpec(
        family="plain",
        turn_end_token="</s>",
        stop_strings=("\nUser:",),
        supports_thinking=False,
        supports_reasoning_effort=False,
        template_mentions_reasoning_effort=mentions_effort,
    )


# --------------------------------------------------------------------------- #
# Sampling Configuration & Streaming Stop-String Helpers                      #
# --------------------------------------------------------------------------- #


def parse_ort_spin_flag(value: Any) -> bool:
    """Parse an explicit ORT thread-pool spinning toggle (`on|off|true|false|1|0`)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in ("1", "true", "on", "yes"):
            return True
        if tok in ("0", "false", "off", "no"):
            return False
    raise ValueError(
        f"ort allow_spinning must be one of on, off, true, false, 1, 0 (got {value!r})."
    )


def _argparse_ort_spin_flag(value: str) -> bool:
    try:
        return parse_ort_spin_flag(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_cpu_affinity_spec(
    spec: str | Sequence[int] | None,
) -> tuple[int, ...] | None:
    """Parse a Linux-style 0-based CPU list/range spec (e.g. '0-3,6') into sorted CPU IDs.

    Returns `None` when omitted/empty (preserving the default process/ORT affinity).
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return None
        cpus: set[int] = set()
        for raw_part in text.split(","):
            part = raw_part.strip()
            if not part:
                raise ValueError(f"Empty token in cpu_affinity spec {spec!r}.")
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                    raise ValueError(f"Invalid CPU range {part!r} in cpu_affinity spec {spec!r}.")
                try:
                    start = int(bounds[0].strip(), 10)
                    end = int(bounds[1].strip(), 10)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid CPU range {part!r} in cpu_affinity spec {spec!r}."
                    ) from exc
                if start < 0 or end < start:
                    raise ValueError(
                        f"CPU range must satisfy 0 <= start <= end; got {part!r}."
                    )
                cpus.update(range(start, end + 1))
            else:
                try:
                    cid = int(part, 10)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid CPU id {part!r} in cpu_affinity spec {spec!r}."
                    ) from exc
                if cid < 0:
                    raise ValueError(f"CPU id must be >= 0; got {cid}.")
                cpus.add(cid)
        if not cpus:
            raise ValueError(f"cpu_affinity spec {spec!r} selected no CPUs.")
        return tuple(sorted(cpus))

    cpus_seq: set[int] = set()
    for item in spec:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"CPU id must be a non-negative int; got {item!r}.")
        if item < 0:
            raise ValueError(f"CPU id must be >= 0; got {item}.")
        cpus_seq.add(int(item))
    if not cpus_seq:
        return None
    return tuple(sorted(cpus_seq))


@dataclass(frozen=True)
class OrtExecutionOptions:
    """Optional ORT host execution tuning knobs (all None = preserve exact legacy defaults)."""

    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None
    allow_spinning: bool | None = None
    cpu_affinity: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.intra_op_num_threads is not None:
            if isinstance(self.intra_op_num_threads, bool) or int(self.intra_op_num_threads) <= 0:
                raise ValueError(
                    f"intra_op_num_threads must be a positive int, got {self.intra_op_num_threads!r}."
                )
            object.__setattr__(self, "intra_op_num_threads", int(self.intra_op_num_threads))
        if self.inter_op_num_threads is not None:
            if isinstance(self.inter_op_num_threads, bool) or int(self.inter_op_num_threads) <= 0:
                raise ValueError(
                    f"inter_op_num_threads must be a positive int, got {self.inter_op_num_threads!r}."
                )
            object.__setattr__(self, "inter_op_num_threads", int(self.inter_op_num_threads))
        if self.allow_spinning is not None:
            object.__setattr__(self, "allow_spinning", parse_ort_spin_flag(self.allow_spinning))
        if self.cpu_affinity is not None:
            object.__setattr__(self, "cpu_affinity", parse_cpu_affinity_spec(self.cpu_affinity))

    @property
    def is_default(self) -> bool:
        return (
            self.intra_op_num_threads is None
            and self.inter_op_num_threads is None
            and self.allow_spinning is None
            and self.cpu_affinity is None
        )

    @property
    def has_session_overrides(self) -> bool:
        return (
            self.inter_op_num_threads is not None
            or self.allow_spinning is not None
            or self.cpu_affinity is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "allow_spinning": self.allow_spinning,
            "cpu_affinity": (
                list(self.cpu_affinity) if self.cpu_affinity is not None else None
            ),
        }


@dataclass
class ChatConfig:
    system_prompt: str = "You are a helpful, concise assistant."
    max_new_tokens: int = 256
    max_context_len: int = 2048
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    stop_strings: tuple[str, ...] = ()
    seed: int = 42
    thinking: bool = False
    reasoning_effort: str | None = None
    image_max_pixels: int | None = None
    merge_pending_token: bool = True

    def __post_init__(self) -> None:
        self.thinking = bool(self.thinking)
        self.merge_pending_token = bool(self.merge_pending_token)
        # Single normalization/validation path shared by CLI, REPL, stats, and
        # formatters; invalid values raise ValueError consistently.
        self.reasoning_effort = normalize_reasoning_effort(self.reasoning_effort)
        if self.image_max_pixels is not None:
            cap = int(self.image_max_pixels)
            if cap <= 0:
                raise ValueError(
                    f"image_max_pixels must be positive, got {self.image_max_pixels}."
                )
            self.image_max_pixels = cap


@dataclass(frozen=True)
class ChatImageRecord:
    """Engine-neutral metadata for one prepared image attached to a turn.

    The backend owns image decoding/encoding and attaches an opaque `feature_key`
    so rebuild/rollback/retry can reuse cached visual embeddings without
    re-running the vision encoder. `grid_thw` is `(temporal, patch_h, patch_w)`.
    """

    path: str
    orig_height: int = 0
    orig_width: int = 0
    resized_height: int = 0
    resized_width: int = 0
    grid_h: int = 0
    grid_w: int = 0
    grid_thw: tuple[int, int, int] = (1, 0, 0)
    visual_tokens: int = 0
    max_pixels_used: int = 0
    feature_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "orig_height": int(self.orig_height),
            "orig_width": int(self.orig_width),
            "resized_height": int(self.resized_height),
            "resized_width": int(self.resized_width),
            "grid_h": int(self.grid_h),
            "grid_w": int(self.grid_w),
            "grid_thw": [int(x) for x in self.grid_thw],
            "visual_tokens": int(self.visual_tokens),
            "max_pixels_used": int(self.max_pixels_used),
        }


@dataclass
class ChatTurnRecord:
    user: str
    assistant: str
    backend_snapshot: Any
    reasoning: str = ""
    # Full generated assistant text (including any `<think>...</think>` block)
    # preserved for exact KV-cache history reconstruction.
    raw_assistant: str = ""
    # Per-turn settings in effect when this turn was generated, so KV-cache
    # rebuild/compaction reproduces each historical prompt with its own assistant
    # prefix after mid-chat `/thinking` or `/effort` toggles. Defaults keep
    # manually constructed legacy records backward-compatible.
    thinking: bool = False
    reasoning_effort: str | None = None
    # Exact assistant generation prefix used for this turn (empty on legacy
    # records; callers derive it from `ChatTemplateSpec` + `thinking`).
    assistant_prefix: str = ""
    # Prepared image metadata attached to this user turn (empty for text turns;
    # default keeps legacy records backward-compatible).
    images: tuple[ChatImageRecord, ...] = ()
    # Backend `rope_delta` after this turn (None on legacy/text-only records).
    rope_delta: int | None = None

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def image_tokens(self) -> int:
        return int(sum(int(img.visual_tokens) for img in self.images))

    @property
    def context_assistant(self) -> str:
        """Assistant text to embed when rebuilding KV-cache from conversation turns."""
        return self.raw_assistant if self.raw_assistant else self.assistant

    @property
    def prefix_open(self) -> bool:
        """True when `assistant_prefix` leaves a `<think>` section open."""
        return prefix_opens_thinking(self.assistant_prefix)


def split_thinking_content(
    text: str,
    *,
    prefix_open: bool = False,
) -> tuple[str, str, bool]:
    """Split `<think>...</think>` reasoning from final assistant answer text.

    Returns `(reasoning, answer, had_think)`. Plain text without think markers
    is returned unchanged as `answer` (`reasoning == ""`, `had_think == False`),
    preserving legacy behavior. Handles complete `<think>...</think>` blocks,
    closing-only output (`reasoning</think>answer`, produced when the assistant
    prompt already emitted `<think>\n`), and unclosed `<think>` tags (including
    truncated streaming output when `prefix_open=True`). Partial tag text never
    raises and is treated as plain content.
    """
    if not text:
        return "", text, False
    open_pos = text.find("<think>")
    close_pos = text.find("</think>")
    if open_pos >= 0:
        if close_pos > open_pos:
            reasoning = text[open_pos + len("<think>") : close_pos]
            answer = text[close_pos + len("</think>") :]
            return reasoning.strip(), answer.strip(), True
        reasoning = text[open_pos + len("<think>") :]
        return reasoning.strip(), "", True
    if close_pos >= 0:
        reasoning = text[:close_pos]
        answer = text[close_pos + len("</think>") :]
        return reasoning.strip(), answer.strip(), True
    if prefix_open:
        return text.strip(), "", True
    return "", text, False


_VALID_REASONING_EFFORTS = ("low", "medium", "high", "off")

THINKING_UNSUPPORTED_HINT = (
    "[chat] 当前模型不支持 thinking 控制 (unsupported): "
    "tokenizer chat_template 未检测到 enable_thinking/<think>。"
)
EFFORT_UNSUPPORTED_HINT = (
    "[chat] 当前模型不支持 effort 控制 (unsupported): "
    "tokenizer chat_template 未检测到 reasoning_effort 变量。"
)
EFFORT_TEMPLATE_UNSUPPORTED_HINT = (
    "[chat] chat_template 声明了 reasoning_effort 变量，但手动模板渲染器未实现"
    "该变量的原生模板渲染 (unsupported: native template reasoning_effort rendering "
    "not implemented); reasoning_effort 状态保持不变。"
)


def image_unsupported_hint(reason: str | None = None) -> str:
    """Return a truthful `/image` hint for backends/bundles without image input."""
    detail = f": {reason}" if reason else ""
    return (
        "[chat] 当前模型不支持图像输入 (unsupported)"
        f"{detail}。图像输入需要带 vision_encoder_model 的 Qwen3.5 vision bundle、"
        "chatml 模板和 pure-ORT 后端；pending images 未改变。"
    )


def normalize_reasoning_effort(value: str | None) -> str | None:
    """Normalize `/effort` values to `low|medium|high` or `None` (off/unset)."""
    if value is None:
        return None
    val = str(value).strip().lower()
    if val in ("", "off"):
        return None
    if val not in ("low", "medium", "high"):
        raise ValueError(
            f"reasoning_effort must be one of low, medium, high, off (got {value!r})"
        )
    return val


def supports_reasoning_effort_control(template: ChatTemplateSpec) -> bool:
    """Return whether the manual renderer can actually apply reasoning effort.

    Always False today: the manual Jinja-free formatter does not render the
    template's native `reasoning_effort` variable, and synthetic directives are
    intentionally not injected. `template.template_mentions_reasoning_effort`
    records only that the template source references the variable.
    """
    return bool(
        template.supports_reasoning_effort
        and NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED
    )


def effort_unsupported_hint(template: ChatTemplateSpec) -> str:
    """Return the truthful `/effort` hint for the given template capabilities."""
    if template.template_mentions_reasoning_effort:
        return EFFORT_TEMPLATE_UNSUPPORTED_HINT
    return EFFORT_UNSUPPORTED_HINT


def resolve_capability_settings(
    template: ChatTemplateSpec,
    *,
    thinking: bool | None = None,
    effort: str | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Resolve requested thinking/effort flags against template capabilities.

    Unsupported requests are never faked: the effective setting falls back to
    disabled/`None` and a user-facing hint is returned for printing. Templates
    that mention `reasoning_effort` get an explicit hint that native template
    rendering is not implemented by the manual formatter.
    """
    hints: list[str] = []
    eff_thinking = False
    if thinking is not None:
        if bool(thinking):
            if template.supports_thinking:
                eff_thinking = True
            else:
                hints.append(THINKING_UNSUPPORTED_HINT)
    eff_effort: str | None = None
    if effort is not None:
        norm = normalize_reasoning_effort(effort)
        if norm is not None:
            if supports_reasoning_effort_control(template):
                eff_effort = norm
            else:
                hints.append(effort_unsupported_hint(template))
    return eff_thinking, eff_effort, hints


def trim_stop_strings(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    for st in stops:
        if not st:
            continue
        pos = text.find(st)
        if pos >= 0:
            return text[:pos], True
    return text, False


def clean_prefix_token_count(decode_fn: Any, generated_ids: list[int], trimmed_text: str) -> int:
    """Return the largest prefix length `k` whose decoded text is a prefix of `trimmed_text`."""
    for k in range(len(generated_ids), 0, -1):
        if trimmed_text.startswith(decode_fn(generated_ids[:k])):
            return k
    return 0


def stream_holdback_chars(stops: tuple[str, ...]) -> int:
    return max((len(s) for s in stops if s), default=1) - 1


class _ThinkingStreamFilter:
    """Suppress raw `<think>...</think>` reasoning from streamed stdout.

    The chat backends print decoded token chunks directly to stdout during
    `prefill_and_decode(stream=True)`. When the assistant prefix already opens
    `<think>` (`prefix_open=True`, e.g. Qwen3.5 with thinking enabled) or the
    model emits `<think>` tags itself, this thin stdout wrapper hides both the
    tag literals and the reasoning body so live output matches the split final
    answer (`res["response"]`). Partial tag text is held back across chunks and
    flushed as plain text at close.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, sink: Any, *, prefix_open: bool = False) -> None:
        self._sink = sink
        self._in_think = bool(prefix_open)
        self._pending = ""
        self._wrote = False
        self._closed = False

    @staticmethod
    def _suffix_prefix(text: str, tags: tuple[str, ...]) -> str:
        max_len = min(len(text), max(len(t) for t in tags) - 1)
        for n in range(max_len, 0, -1):
            suffix = text[-n:]
            if any(t.startswith(suffix) for t in tags):
                return suffix
        return ""

    def _emit(self, text: str) -> None:
        if text:
            self._wrote = True
            self._sink.write(text)

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._pending += text
        while self._pending:
            if self._in_think:
                close_idx = self._pending.find(self._CLOSE)
                if close_idx >= 0:
                    self._pending = self._pending[close_idx + len(self._CLOSE) :]
                    self._in_think = False
                    continue
                self._pending = self._suffix_prefix(self._pending, (self._CLOSE,))
                break
            open_idx = self._pending.find(self._OPEN)
            close_idx = self._pending.find(self._CLOSE)
            candidates = [
                (pos, tag)
                for pos, tag in ((open_idx, self._OPEN), (close_idx, self._CLOSE))
                if pos >= 0
            ]
            if candidates:
                pos, tag = min(candidates, key=lambda item: item[0])
                self._emit(self._pending[:pos])
                if tag == self._OPEN:
                    self._in_think = True
                self._pending = self._pending[pos + len(tag) :]
                continue
            suffix = self._suffix_prefix(self._pending, (self._OPEN, self._CLOSE))
            emit_len = len(self._pending) - len(suffix)
            if emit_len > 0:
                self._emit(self._pending[:emit_len])
            self._pending = suffix
            break
        try:
            self._sink.flush()
        except Exception:
            pass
        return len(text)

    def flush(self) -> None:
        try:
            self._sink.flush()
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._in_think:
            # Drop incomplete reasoning text; terminate the assistant prompt line
            # (the backend's trailing newline was suppressed with the reasoning).
            self._pending = ""
            self._sink.write("\n")
        else:
            if self._pending:
                self._emit(self._pending)
                self._pending = ""
        self.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sink, name)


# --------------------------------------------------------------------------- #
# Engine-Neutral Multi-Turn Chat Session Base                                 #
# --------------------------------------------------------------------------- #

class BaseChatSession:
    """Engine-neutral multi-turn chat manager with incremental KV-cache & context eviction."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        *,
        engine: str,
        backend: Any,
        config: ChatConfig | None = None,
        hw_dir: Path | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so = Path(plugin_so)
        self.uri = uri
        self.engine = engine
        self.hw_dir: Path | None = Path(hw_dir) if hw_dir is not None else None
        self.cfg = config if config is not None else ChatConfig()
        self.template = detect_chat_template(self.bundle_dir)
        # Never keep/fake unsupported capability state on direct API construction.
        if not self.template.supports_thinking:
            self.cfg.thinking = False
        if not supports_reasoning_effort_control(self.template):
            self.cfg.reasoning_effort = None
        self.backend = backend
        set_template_spec = getattr(self.backend, "set_template_spec", None)
        if callable(set_template_spec):
            set_template_spec(self.template)
        self.turns: list[ChatTurnRecord] = []
        self.turn_end_tok_id: int | None = None
        self.total_evicted_turns: int = 0
        self._tele_open: dict[str, Any] | None = None
        self._hw_fingerprint: dict[str, Any] | None = None
        self.pending_images: list[ChatImageRecord] = []
        self._prefill_images: list[ChatImageRecord] = []

    def _clamp_max_context_len(self) -> None:
        """Clamp `cfg.max_context_len` to bundle/model limits BEFORE backend initialization."""
        manifest_path = self.bundle_dir / "llm_manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lcfg = manifest.get("llm_config", {})
        if manifest.get("max_seq_len") is not None:
            max_pos = int(manifest["max_seq_len"])
        else:
            max_pos = int(lcfg.get("max_position_embeddings", 2048))
            if manifest.get("architecture") == "per_token_dynamic_w4a8_4island":
                max_pos = min(max_pos, 2048)
        genai_path = self.bundle_dir / "genai_config.json"
        if genai_path.is_file():
            gcfg = json.loads(genai_path.read_text(encoding="utf-8"))
            g_ctx = gcfg.get("model", {}).get("context_length")
            if g_ctx is not None and int(g_ctx) > 0:
                max_pos = min(max_pos, int(g_ctx))
        if max_pos > 0 and self.cfg.max_context_len > max_pos:
            self.cfg.max_context_len = max_pos

    def get_hw_fingerprint(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return hardware/config fingerprint telemetry with graceful fallback."""
        if not refresh and self._hw_fingerprint is not None:
            return self._hw_fingerprint
        backend_fn = getattr(self.backend, "query_hw_fingerprint", None)
        if callable(backend_fn):
            try:
                fp = backend_fn()
                if isinstance(fp, dict):
                    self._hw_fingerprint = fp
                    return fp
            except Exception:
                pass
        runner = getattr(self.backend, "runner", None)
        runner_fp = getattr(runner, "hw_fingerprint", None) if runner is not None else None
        if isinstance(runner_fp, dict) and (
            self.hw_dir is None or runner_fp.get("hw_dir") is not None
        ):
            self._hw_fingerprint = runner_fp
            return runner_fp
        manifest = getattr(self.backend, "manifest", None)
        self._hw_fingerprint = collect_hw_fingerprint(
            lib_so=self.plugin_so.parent / "liblitenpu.so",
            uri=self.uri,
            hw_dir=self.hw_dir,
            bundle_dir=self.bundle_dir,
            manifest=manifest if isinstance(manifest, dict) else None,
        )
        return self._hw_fingerprint

    def __enter__(self) -> BaseChatSession:
        self._clamp_max_context_len()
        self.backend.__enter__()
        if self.template.turn_end_token:
            self.turn_end_tok_id = self.backend.token_to_id(self.template.turn_end_token)
        self._tele_open = self.backend.query_hw_telemetry()
        self.get_hw_fingerprint(refresh=True)
        return self

    def close(self) -> None:
        self.backend.close()

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def kv_token_count(self) -> int:
        """Return the current number of cached KV tokens managed by this session."""
        return self.backend.kv_token_count()

    # ------------------------------------------------------------------ #
    # Engine-Neutral Image Input Capability & Pending Queue              #
    # ------------------------------------------------------------------ #
    def _backend_image_support(self) -> dict[str, Any]:
        fn = getattr(self.backend, "image_support", None)
        if not callable(fn):
            return {
                "supported": False,
                "reason": f"chat backend '{self.engine}' does not implement image input",
            }
        try:
            info = fn()
        except Exception as exc:
            return {"supported": False, "reason": f"image capability probe failed: {exc}"}
        if isinstance(info, dict):
            supported = bool(info.get("supported"))
            reason = info.get("reason")
            out = dict(info)
            out["supported"] = supported
            out["reason"] = None if reason is None else str(reason)
            return out
        if isinstance(info, (tuple, list)) and info:
            supported = bool(info[0])
            reason = str(info[1]) if len(info) > 1 and info[1] is not None else None
            return {"supported": supported, "reason": reason}
        return {"supported": bool(info), "reason": None}

    def image_capability(self) -> dict[str, Any]:
        """Return engine-neutral image input capability/status for this session."""
        info = self._backend_image_support()
        supported = bool(info.get("supported"))
        reason = info.get("reason")
        if supported and self.template.family != "chatml":
            supported = False
            reason = (
                f"image input requires a chatml chat template; bundle template "
                f"family is '{self.template.family}'"
            )
        max_pixels = info.get("max_pixels")
        if max_pixels is None:
            max_pixels = self.cfg.image_max_pixels
        vision_model = info.get("vision_model")
        out: dict[str, Any] = {
            "supported": bool(supported),
            "reason": None if supported else (reason or "unsupported"),
            "template_family": self.template.family,
        }
        if max_pixels is not None:
            out["max_pixels"] = int(max_pixels)
        if vision_model is not None:
            out["vision_model"] = str(vision_model)
        return out

    def _normalize_image_items(self, images: Any) -> list[Any]:
        if images is None:
            return []
        if isinstance(images, (str, Path, ChatImageRecord)):
            return [images]
        return list(images)

    def prepare_images(self, images: Any) -> list[ChatImageRecord]:
        """Validate/prepare images via the backend (preprocess + vision encode cache).

        Accepts paths or already-prepared `ChatImageRecord`s (retry/rebuild reuse).
        Raises a truthful `ValueError` on unsupported backends/models.
        """
        items = self._normalize_image_items(images)
        if not items:
            return []
        cap = self.image_capability()
        if not cap["supported"]:
            raise ValueError(image_unsupported_hint(cap.get("reason")))
        prepare = getattr(self.backend, "prepare_images", None)
        if not callable(prepare):
            raise ValueError(
                image_unsupported_hint(f"chat backend '{self.engine}' cannot prepare images")
            )
        records = prepare(items, max_pixels=self.cfg.image_max_pixels)
        out: list[ChatImageRecord] = []
        for rec in records:
            if not isinstance(rec, ChatImageRecord):
                raise TypeError(
                    f"Backend prepare_images returned {type(rec).__name__}, expected ChatImageRecord."
                )
            out.append(rec)
        return out

    def queue_images(self, images: Any) -> list[ChatImageRecord]:
        """Prepare and append image(s) to the pending queue for the next user turn."""
        records = self.prepare_images(images)
        if records:
            self.pending_images.extend(records)
        return records

    def clear_pending_images(self) -> int:
        n = len(self.pending_images)
        self.pending_images.clear()
        return n

    def _expanded_token_count(
        self, base_ids: list[int], images: list[ChatImageRecord]
    ) -> int:
        if not images:
            return len(base_ids)
        fn = getattr(self.backend, "expanded_token_count", None)
        if not callable(fn):
            raise ValueError(
                image_unsupported_hint(f"chat backend '{self.engine}' cannot expand image tokens")
            )
        return int(fn(base_ids, images))

    def _backend_image_stats(self) -> dict[str, Any]:
        fn = getattr(self.backend, "image_stats", None)
        if not callable(fn):
            return {}
        try:
            st = fn()
        except Exception:
            return {}
        return dict(st) if isinstance(st, dict) else {}

    def _active_stop_strings(self) -> tuple[str, ...]:
        return self.template.stop_strings + self.cfg.stop_strings

    def _current_assistant_prefix(self, *, thinking: bool | None = None) -> str:
        th = bool(self.cfg.thinking) if thinking is None else bool(thinking)
        return self.template.format_assistant_prefix(thinking=th)

    def _format_first_turn(
        self, user_text: str, *, images: list[ChatImageRecord] | None = None
    ) -> str:
        return self.template.format_first_turn(
            self.cfg.system_prompt,
            user_text,
            thinking=bool(self.cfg.thinking),
            effort=None,
            num_images=len(images or ()),
        )

    def _format_next_turn(
        self,
        user_text: str,
        *,
        prev_closed: bool,
        images: list[ChatImageRecord] | None = None,
    ) -> str:
        return self.template.format_next_turn(
            user_text,
            prev_closed=prev_closed,
            thinking=bool(self.cfg.thinking),
            effort=None,
            num_images=len(images or ()),
        )

    def _render_full_history(
        self,
        completed_turns: list[tuple[str, str]],
        next_user: str | None = None,
        *,
        turn_thinking: list[bool] | tuple[bool, ...] | None = None,
        turn_image_counts: list[int] | tuple[int, ...] | None = None,
        next_image_count: int = 0,
    ) -> str:
        return self.template.render_full_history(
            self.cfg.system_prompt,
            completed_turns,
            next_user,
            thinking=bool(self.cfg.thinking),
            turn_thinking=turn_thinking,
            next_thinking=bool(self.cfg.thinking),
            turn_image_counts=turn_image_counts,
            next_image_count=next_image_count,
        )

    def _render_records_history(
        self,
        records: list[ChatTurnRecord],
        next_user: str | None = None,
        *,
        next_images: list[ChatImageRecord] | None = None,
    ) -> str:
        """Render full history from records using each turn's original settings."""
        pairs = [(r.user, r.context_assistant) for r in records]
        return self._render_full_history(
            pairs,
            next_user,
            turn_thinking=[bool(r.thinking) for r in records],
            turn_image_counts=[len(r.images) for r in records],
            next_image_count=len(next_images or ()),
        )

    def _flatten_turn_images(
        self,
        records: list[ChatTurnRecord],
        next_images: list[ChatImageRecord] | None = None,
    ) -> list[ChatImageRecord]:
        flat: list[ChatImageRecord] = []
        for rec in records:
            flat.extend(rec.images)
        if next_images:
            flat.extend(next_images)
        return flat

    def _fit_first_turn_ids(
        self,
        user_text: str,
        max_prompt: int,
        *,
        images: list[ChatImageRecord] | None = None,
    ) -> list[int]:
        """Fit a Turn-1 prompt into `max_prompt` tokens while preserving BOS + system prompt.

        With images, only user text tokens are truncated; image placeholder blocks
        (`<|vision_start|>...<|vision_end|>`) are never split. If the image blocks +
        template overhead alone exceed the budget, a clear error is raised.
        """
        turn_images = list(images or ())
        if not turn_images:
            text = self._format_first_turn(user_text)
            ids = self.backend.encode(text)
            if len(ids) <= max_prompt:
                return ids
            overhead = len(self.backend.encode(self._format_first_turn("")))
            user_budget = max_prompt - overhead
            if user_budget > 0:
                user_ids = self.backend.encode(user_text)
                if len(user_ids) > user_budget:
                    trunc_user = self.backend.decode(user_ids[:user_budget])
                    ids = self.backend.encode(self._format_first_turn(trunc_user))
                    while user_budget > 1 and len(ids) > max_prompt:
                        user_budget = max(1, user_budget - max(1, len(ids) - max_prompt))
                        trunc_user = self.backend.decode(user_ids[:user_budget])
                        ids = self.backend.encode(self._format_first_turn(trunc_user))
                    if len(ids) <= max_prompt:
                        return ids
            return ids[:max_prompt]

        text = self._format_first_turn(user_text, images=turn_images)
        ids = self.backend.encode(text)
        expanded_len = self._expanded_token_count(ids, turn_images)
        if expanded_len <= max_prompt:
            return ids
        overhead_ids = self.backend.encode(self._format_first_turn("", images=turn_images))
        overhead_expanded = self._expanded_token_count(overhead_ids, turn_images)
        if overhead_expanded >= max_prompt:
            raise RuntimeError(
                f"Image turn overhead expands to {overhead_expanded} prompt tokens but the "
                f"available first-turn budget is {max_prompt} tokens "
                f"(max_context_len={self.cfg.max_context_len}); reduce image pixel cap/count "
                f"or raise --max-context-len."
            )
        user_ids = self.backend.encode(user_text)
        user_budget = max(0, max_prompt - overhead_expanded)
        trunc_user = self.backend.decode(user_ids[:user_budget]) if user_budget > 0 else ""
        ids = self.backend.encode(self._format_first_turn(trunc_user, images=turn_images))
        expanded_len = self._expanded_token_count(ids, turn_images)
        while user_budget > 0 and expanded_len > max_prompt:
            user_budget = max(0, user_budget - max(1, expanded_len - max_prompt))
            trunc_user = self.backend.decode(user_ids[:user_budget]) if user_budget > 0 else ""
            ids = self.backend.encode(self._format_first_turn(trunc_user, images=turn_images))
            expanded_len = self._expanded_token_count(ids, turn_images)
        if expanded_len <= max_prompt:
            return ids
        raise RuntimeError(
            f"Image turn cannot fit into {max_prompt} prompt tokens without splitting the "
            f"image block (expanded={expanded_len}); reduce image size/count or raise "
            f"--max-context-len."
        )

    def _ensure_context_capacity(
        self,
        user_text: str,
        *,
        images: list[ChatImageRecord] | None = None,
    ) -> tuple[list[int], int]:
        """Return `(delta_ids_to_prefill, evicted_turns_count)`, compacting KV if near budget.

        For a turn with images (or a rebuild containing historical image turns),
        expanded visual-token counts are budgeted and eviction always drops whole
        turns so an image token block is never split. The images belonging to the
        returned prefill ids are stored in `self._prefill_images`.
        """
        turn_images = list(images or ())
        self._prefill_images = []
        if not self.turns:
            max_prompt = max(
                1,
                self.cfg.max_context_len - min(self.cfg.max_new_tokens, self.cfg.max_context_len // 2) - 4,
            )
            ids = self._fit_first_turn_ids(user_text, max_prompt, images=turn_images)
            self._prefill_images = list(turn_images)
            return ids, 0

        prev_closed = self.backend.prev_turn_closed(self.turn_end_tok_id)
        delta_text = self._format_next_turn(
            user_text, prev_closed=prev_closed, images=turn_images
        )
        delta_ids = self.backend.encode(delta_text)
        delta_expanded = self._expanded_token_count(delta_ids, turn_images)
        cur_kv = self.backend.kv_token_count()
        reserve = min(int(self.cfg.max_new_tokens), max(16, int(self.cfg.max_context_len) // 2))
        if cur_kv + delta_expanded + reserve + 4 <= self.cfg.max_context_len:
            self._prefill_images = list(turn_images)
            return delta_ids, 0

        # RoPE-safe sliding-window eviction: drop oldest turns and rebuild KV from position 0.
        target_prompt_budget = max(
            16,
            min(
                self.cfg.max_context_len - reserve - 4,
                int(self.cfg.max_context_len * 0.75),
            ),
        )
        max_evict_prompt = max(1, self.cfg.max_context_len - 8)
        kept_records = list(self.turns)
        evicted = 0

        def _render_keep() -> tuple[list[int], int, list[ChatImageRecord]]:
            flat = self._flatten_turn_images(kept_records, turn_images)
            base_ids = self.backend.encode(
                self._render_records_history(kept_records, user_text, next_images=turn_images)
            )
            expanded = self._expanded_token_count(base_ids, flat)
            return base_ids, expanded, flat

        full_ids, full_expanded, flat_images = _render_keep()
        budget = min(target_prompt_budget, max_evict_prompt)
        while kept_records and full_expanded > budget:
            kept_records.pop(0)
            evicted += 1
            full_ids, full_expanded, flat_images = _render_keep()

        if evicted == 0 and kept_records:
            kept_records.pop(0)
            evicted = 1
            full_ids, full_expanded, flat_images = _render_keep()

        self.backend.reset()
        self.turns = [
            ChatTurnRecord(
                user=rec.user,
                assistant=rec.assistant,
                backend_snapshot=self.backend.snapshot(),
                reasoning=rec.reasoning,
                raw_assistant=rec.raw_assistant,
                thinking=rec.thinking,
                reasoning_effort=rec.reasoning_effort,
                assistant_prefix=rec.assistant_prefix,
                images=tuple(rec.images),
                rope_delta=rec.rope_delta,
            )
            for rec in kept_records
        ]
        self.total_evicted_turns += evicted
        if full_expanded > max_evict_prompt:
            if not kept_records:
                full_ids = self._fit_first_turn_ids(
                    user_text, max_evict_prompt, images=turn_images
                )
                flat_images = list(turn_images)
                full_expanded = self._expanded_token_count(full_ids, flat_images)
            else:
                raise RuntimeError(
                    f"Context compaction could not fit history into "
                    f"{max_evict_prompt} tokens without splitting an image block."
                )
        if not kept_records and not turn_images:
            # Preserve the historical text-only Turn-1 truncation edge case.
            full_ids = full_ids[:max_evict_prompt] if len(full_ids) > max_evict_prompt else full_ids
        self._prefill_images = flat_images
        return full_ids, evicted

    def send(
        self,
        user_text: str,
        *,
        stream: bool = True,
        images: Any = None,
    ) -> dict[str, Any]:
        """Send one user turn, reusing live KV-cache incrementally and returning full metrics.

        `images` may be paths or prepared `ChatImageRecord`s; when omitted, any
        images queued via `/image`/`queue_images()` are consumed for this turn.
        """
        if images is None:
            turn_images = list(self.pending_images)
        else:
            turn_images = self.prepare_images(images)
        if turn_images:
            cap = self.image_capability()
            if not cap["supported"]:
                raise ValueError(image_unsupported_hint(cap.get("reason")))
        if images is None and turn_images:
            self.pending_images.clear()

        tele_start = self.backend.query_hw_telemetry()
        kv_before = self.backend.kv_token_count()
        try:
            delta_ids, evicted = self._ensure_context_capacity(
                user_text, images=turn_images
            )
        except Exception:
            if images is None and turn_images:
                # Keep queue semantics atomic on capacity/prepare failure.
                self.pending_images = turn_images + list(self.pending_images)
            raise
        prefill_images = list(self._prefill_images)
        self._prefill_images = []
        if evicted > 0 and stream:
            print(
                f"[kv-cache] context compaction: evicted {evicted} oldest turn(s) "
                f"(prev_kv={kv_before} -> rebuilding {len(delta_ids)} toks)",
                flush=True,
            )

        turn_snap = self.backend.snapshot()
        turn_thinking = bool(self.cfg.thinking)
        turn_effort = self.cfg.reasoning_effort
        assistant_prefix = self._current_assistant_prefix(thinking=turn_thinking)
        prefix_open = prefix_opens_thinking(assistant_prefix)
        prefill_kwargs: dict[str, Any] = {
            "stop_strings": self._active_stop_strings(),
            "stream": bool(stream),
        }
        if prefill_images:
            prefill_kwargs["images"] = prefill_images
        try:
            if stream:
                real_stdout = sys.stdout
                stream_filter = _ThinkingStreamFilter(real_stdout, prefix_open=prefix_open)
                sys.stdout = stream_filter
                try:
                    raw = self.backend.prefill_and_decode(delta_ids, **prefill_kwargs)
                finally:
                    sys.stdout = real_stdout
                    stream_filter.close()
            else:
                raw = self.backend.prefill_and_decode(delta_ids, **prefill_kwargs)
        except Exception:
            if images is None and turn_images:
                self.pending_images = turn_images + list(self.pending_images)
            raise
        raw_response = str(raw["response"])
        # With an open `<think>` assistant prefix, a truncated/unclosed response
        # has no tag of its own but is still reasoning (not final answer).
        reasoning, answer, had_think = split_thinking_content(
            raw_response, prefix_open=prefix_open
        )
        img_st = self._backend_image_stats()
        turn_rope_delta = raw.get("rope_delta", img_st.get("rope_delta"))
        self.turns.append(
            ChatTurnRecord(
                user=user_text,
                assistant=answer,
                backend_snapshot=turn_snap,
                reasoning=reasoning,
                raw_assistant=raw_response,
                thinking=turn_thinking,
                reasoning_effort=turn_effort,
                assistant_prefix=assistant_prefix,
                images=tuple(turn_images),
                rope_delta=None if turn_rope_delta is None else int(turn_rope_delta),
            )
        )

        tele_end = self.backend.query_hw_telemetry()
        kv_st = self.backend.kv_stats()
        ttft_s = float(raw["ttft_s"])
        dec_s = float(raw["decode_s"])
        dec_steps = int(raw["decode_steps"])

        res: dict[str, Any] = {
            "turn_index": len(self.turns),
            "engine": self.engine,
            "user": user_text,
            "response": answer,
            "reasoning": reasoning,
            "had_thinking": had_think,
            "generated_ids": raw["generated_ids"],
            "generated_tokens": len(raw["generated_ids"]),
            "kv_reused_tokens": int(raw["kv_reused_tokens"]),
            "prefill_new_tokens": int(raw["prefill_new_tokens"]),
            "kv_total_tokens": int(kv_st["kv_tokens"]),
            "max_context_len": int(self.cfg.max_context_len),
            "kv_ram_mib": kv_st["kv_ram_mib"],
            "kv_dtype": kv_st["kv_dtype"],
            "evicted_turns": evicted,
            "interrupted": bool(raw["interrupted"]),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(int(raw["prefill_new_tokens"]) / max(ttft_s, 1e-6), 2),
            "decode_steps": dec_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(dec_steps, 1), 2),
            "decode_tok_s": round(dec_steps / max(dec_s, 1e-6), 2) if dec_steps > 0 else 0.0,
        }
        if "merged_pending_tokens" in raw:
            res["merged_pending_tokens"] = int(raw["merged_pending_tokens"])
        if turn_images:
            res.update(
                {
                    "images": [img.to_dict() for img in turn_images],
                    "image_count": len(turn_images),
                    "image_tokens": int(sum(img.visual_tokens for img in turn_images)),
                    "image_grids": [[int(x) for x in img.grid_thw] for img in turn_images],
                    "rope_delta": int(turn_rope_delta if turn_rope_delta is not None else 0),
                }
            )
            for key in (
                "text_prompt_tokens",
                "image_token_spans",
                "vision_preprocess_s",
                "vision_encode_s",
                "vision_model",
            ):
                if key in raw:
                    res[key] = raw[key]
        elif turn_rope_delta is not None and (
            img_st.get("has_images") or int(img_st.get("rope_delta", 0)) != 0
        ):
            res["rope_delta"] = int(turn_rope_delta)
        if tele_start and tele_end:
            hw_tele: dict[str, Any] = {
                "device": self.backend.device_name or tele_end["name"],
                "vram_allocated_mib": self.backend.vram_allocated_mib,
                "jobs_completed": int(tele_end["completed_jobs"] - tele_start["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_end["per_core_completed"][c] - tele_start["per_core_completed"][c])
                    for c in range(tele_end["num_cores"])
                ],
                "hw_cycles": int(tele_end["total_hw_cycles"] - tele_start["total_hw_cycles"]),
                "failed_jobs": int(tele_end["failed_jobs"] - tele_start["failed_jobs"]),
            }
            if tele_start.get("h2c_bytes") is not None and tele_end.get("h2c_bytes") is not None:
                hw_tele["h2c_bytes"] = max(0, int(tele_end["h2c_bytes"]) - int(tele_start["h2c_bytes"]))
            if tele_start.get("c2h_bytes") is not None and tele_end.get("c2h_bytes") is not None:
                hw_tele["c2h_bytes"] = max(0, int(tele_end["c2h_bytes"]) - int(tele_start["c2h_bytes"]))
            if (
                tele_start.get("total_stall_cycles") is not None
                and tele_end.get("total_stall_cycles") is not None
            ):
                hw_tele["stall_cycles"] = max(
                    0, int(tele_end["total_stall_cycles"]) - int(tele_start["total_stall_cycles"])
                )
            res["hw_telemetry"] = hw_tele
        return res

    def undo(self) -> ChatTurnRecord | None:
        """Pop the last turn and roll back the KV-cache in O(1)."""
        if not self.turns:
            return None
        popped = self.turns.pop()
        if self.turns and not self.backend.can_rollback(popped.backend_snapshot):
            self._rebuild_kv_from_turns()
        else:
            self.backend.rollback(popped.backend_snapshot)
        return popped

    def _rebuild_kv_from_turns(self) -> None:
        self.backend.reset()
        if not self.turns:
            return
        full_text = self._render_records_history(self.turns, next_user=None)
        full_ids = self.backend.encode(full_text)
        flat_images = self._flatten_turn_images(self.turns)
        if flat_images:
            self.backend.rebuild_from_ids(full_ids, images=flat_images)
        elif full_ids:
            self.backend.rebuild_from_ids(full_ids)

    def clear(self) -> None:
        """Clear dialogue history, pending images and reset KV-cache (FPGA VRAM stays resident)."""
        self.turns.clear()
        self.pending_images.clear()
        self._prefill_images.clear()
        self.backend.reset()

    def set_system_prompt(self, new_system: str) -> None:
        self.cfg.system_prompt = new_system
        self.clear()

    def stats(self) -> dict[str, Any]:
        kv_st = self.backend.kv_stats()
        supports_effort = supports_reasoning_effort_control(self.template)
        image_cap = self.image_capability()
        image_st = self._backend_image_stats()
        image_turns = [t for t in self.turns if t.images]
        total_images = int(sum(t.image_count for t in self.turns))
        total_image_tokens = int(sum(t.image_tokens for t in self.turns))
        info: dict[str, Any] = {
            "engine": self.engine,
            "template": self.template.family,
            "thinking": bool(self.cfg.thinking),
            "reasoning_effort": self.cfg.reasoning_effort,
            "supports_thinking": self.template.supports_thinking,
            "supports_reasoning_effort": supports_effort,
            "supports_images": bool(image_cap["supported"]),
            "image_capability": image_cap,
            "image_max_pixels": self.cfg.image_max_pixels,
            "pending_images": [img.to_dict() for img in self.pending_images],
            "pending_image_count": len(self.pending_images),
            "image_turn_count": len(image_turns),
            "total_images": total_images,
            "total_image_tokens": total_image_tokens,
            "rope_delta": int(image_st.get("rope_delta", 0)),
            "images_in_kv": int(image_st.get("images_in_kv", 0)),
            "image_tokens_in_kv": int(image_st.get("image_tokens_in_kv", 0)),
            "template_mentions_reasoning_effort": self.template.template_mentions_reasoning_effort,
            "thinking_prefix_mode": self.template.thinking_prefix_mode,
            "template_capabilities": {
                "family": self.template.family,
                "supports_thinking": self.template.supports_thinking,
                "supports_reasoning_effort": supports_effort,
                "template_mentions_reasoning_effort": self.template.template_mentions_reasoning_effort,
                "thinking_prefix_mode": self.template.thinking_prefix_mode,
            },
            "turns": len(self.turns),
            "evicted_turns_total": self.total_evicted_turns,
            "max_context_len": self.cfg.max_context_len,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "repetition_penalty": self.cfg.repetition_penalty,
            "max_new_tokens": self.cfg.max_new_tokens,
            "merge_pending_token": bool(
                getattr(self.backend, "merge_pending_token", self.cfg.merge_pending_token)
            ),
            "session_load_s": round(self.backend.load_s, 3),
            **kv_st,
        }
        exec_info_fn = getattr(self.backend, "execution_options_info", None)
        if callable(exec_info_fn):
            try:
                exec_info = exec_info_fn()
            except Exception:
                exec_info = None
            if isinstance(exec_info, dict):
                info["ort_execution"] = exec_info
        if image_st.get("vision_model"):
            info["vision_model"] = image_st["vision_model"]
        if image_st.get("cached_image_grids"):
            info["kv_image_grids"] = image_st["cached_image_grids"]
        info["hw_fingerprint"] = self.get_hw_fingerprint()
        tele_now = self.backend.query_hw_telemetry()
        if tele_now and self._tele_open:
            hw_sess: dict[str, Any] = {
                "device": self.backend.device_name or tele_now["name"],
                "vram_allocated_mib": self.backend.vram_allocated_mib,
                "estimated_vram_1x_mib": round(
                    self.backend.manifest["estimated_vram_1x_bytes"] / (1024 * 1024), 2
                ),
                "total_jobs": int(tele_now["completed_jobs"] - self._tele_open["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_now["per_core_completed"][c] - self._tele_open["per_core_completed"][c])
                    for c in range(tele_now["num_cores"])
                ],
                "total_hw_cycles": int(tele_now["total_hw_cycles"] - self._tele_open["total_hw_cycles"]),
                "failed_jobs": int(tele_now["failed_jobs"] - self._tele_open["failed_jobs"]),
            }
            if (
                self._tele_open.get("h2c_bytes") is not None
                and tele_now.get("h2c_bytes") is not None
            ):
                hw_sess["h2c_bytes"] = max(
                    0, int(tele_now["h2c_bytes"]) - int(self._tele_open["h2c_bytes"])
                )
            if (
                self._tele_open.get("c2h_bytes") is not None
                and tele_now.get("c2h_bytes") is not None
            ):
                hw_sess["c2h_bytes"] = max(
                    0, int(tele_now["c2h_bytes"]) - int(self._tele_open["c2h_bytes"])
                )
            info["hw_session"] = hw_sess
        return info


# --------------------------------------------------------------------------- #
# Shared Interactive REPL & Scripted Multi-Turn CLI                           #
# --------------------------------------------------------------------------- #

HELP_TEXT = """Commands:
  /help               Show this command summary
  /stats              Show KV-cache occupancy, sampling config & live FPGA telemetry
  /history            Show active multi-turn conversation history
  /undo               Pop last turn and roll back KV-cache in O(1)
  /retry              Roll back last turn and regenerate assistant response
  /clear              Clear conversation history & reset KV-cache (keeps FPGA weights loaded)
  /system <text>      Set a new system prompt and reset KV-cache
  /temp <float>       Set sampling temperature (0 = greedy)
  /top_p <float>      Set nucleus sampling top_p
  /top_k <int>        Set top_k cap
  /rep <float>        Set repetition penalty (>= 1.0)
  /max_tokens <int>   Set max generated tokens per turn
  /thinking on|off|status  Toggle/query model thinking mode (chat_template support; default off)
  /effort low|medium|high|off|status  Query reasoning effort (currently unsupported: native template reasoning_effort rendering not implemented)
  /image [PATH...]|clear|status  Queue image(s) for the next user turn (Qwen3.5 vision bundle; /image clear empties pending, /image status shows pending)
  /exit | /quit       Exit chat"""


def print_turn_metrics(res: dict[str, Any]) -> None:
    hw_part = ""
    if "hw_telemetry" in res:
        t = res["hw_telemetry"]
        hw_part = f" | jobs={t['jobs_completed']} {t['per_core_jobs']} failed={t['failed_jobs']}"
    img_part = ""
    if "image_count" in res:
        img_part = (
            f" | images={res['image_count']} visual_tokens={res.get('image_tokens', 0)} "
            f"rope_delta={res.get('rope_delta', 0)}"
        )
    elif "rope_delta" in res:
        img_part = f" | rope_delta={res['rope_delta']}"
    print(
        f"[kv] reused={res['kv_reused_tokens']} + new_prefill={res['prefill_new_tokens']} "
        f"-> {res['kv_total_tokens']}/{res['max_context_len']} toks ({res['kv_ram_mib']} MiB {res['kv_dtype']}) | "
        f"TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) | "
        f"decode={res['decode_tok_s']} tok/s ({res['decode_ms_per_tok']}ms/tok){img_part}{hw_part}",
        flush=True,
    )


def handle_chat_command(
    line: str,
    session: BaseChatSession,
    *,
    stream: bool,
    quiet_metrics: bool,
    events: list[dict[str, Any]],
) -> bool:
    """Handle one `/command`. Returns False to exit REPL, True to continue."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(HELP_TEXT, flush=True)
        return True
    if cmd == "/stats":
        st = session.stats()
        print(json.dumps(st, indent=2, ensure_ascii=False), flush=True)
        events.append({"command": "/stats", "stats": st})
        return True
    if cmd == "/history":
        if not session.turns:
            print("(empty history)", flush=True)
        else:
            for idx, t in enumerate(session.turns, 1):
                img_line = ""
                if t.images:
                    desc = ", ".join(
                        f"{img.path} [grid={tuple(img.grid_thw)}, visual_tokens={img.visual_tokens}]"
                        for img in t.images
                    )
                    img_line = f"Images: {desc}\n"
                if t.reasoning:
                    print(
                        f"--- Turn {idx} ---\n{img_line}User: {t.user}\n"
                        f"Reasoning: {t.reasoning}\nAssistant: {t.assistant}",
                        flush=True,
                    )
                else:
                    print(
                        f"--- Turn {idx} ---\n{img_line}User: {t.user}\nAssistant: {t.assistant}",
                        flush=True,
                    )
        return True
    if cmd == "/image":
        raw_arg = arg.strip()
        cap = session.image_capability()
        if not raw_arg or raw_arg.lower() == "status":
            pending = [img.to_dict() for img in session.pending_images]
            if cap["supported"]:
                print(
                    f"[chat] image input = supported (template={cap.get('template_family')}"
                    f"{', max_pixels=' + str(cap['max_pixels']) if cap.get('max_pixels') is not None else ''})"
                    f"; pending_images={len(pending)}",
                    flush=True,
                )
                for idx, img in enumerate(session.pending_images, 1):
                    print(
                        f"  pending[{idx}]: {img.path} resized={img.resized_width}x{img.resized_height} "
                        f"grid={tuple(img.grid_thw)} visual_tokens={img.visual_tokens}",
                        flush=True,
                    )
            else:
                print(
                    f"[chat] image input = unsupported ({cap.get('reason')}); "
                    f"pending_images={len(pending)}",
                    flush=True,
                )
            events.append({
                "command": "/image",
                "action": "status",
                "supported": bool(cap["supported"]),
                "reason": cap.get("reason"),
                "pending_images": pending,
                "pending_image_count": len(pending),
            })
            return True
        if raw_arg.lower() == "clear":
            cleared = session.clear_pending_images()
            print(f"[chat] Cleared {cleared} pending image(s).", flush=True)
            events.append({
                "command": "/image",
                "action": "clear",
                "supported": bool(cap["supported"]),
                "cleared": cleared,
                "pending_image_count": 0,
            })
            return True
        if not cap["supported"]:
            print(image_unsupported_hint(cap.get("reason")), flush=True)
            events.append({
                "command": "/image",
                "action": "queue",
                "supported": False,
                "requested": raw_arg,
                "reason": cap.get("reason"),
                "pending_image_count": len(session.pending_images),
            })
            return True
        try:
            image_paths = shlex.split(raw_arg)
        except ValueError as exc:
            print(f"[chat] Invalid /image arguments: {exc}", flush=True)
            return True
        if not image_paths:
            print("[chat] Usage: /image PATH [PATH...] | /image clear | /image status", flush=True)
            return True
        try:
            added = session.queue_images(image_paths)
        except Exception as exc:
            print(f"[chat] Failed to queue image(s): {exc}", flush=True)
            events.append({
                "command": "/image",
                "action": "queue",
                "supported": True,
                "requested": raw_arg,
                "error": str(exc),
                "pending_image_count": len(session.pending_images),
            })
            return True
        for idx, img in enumerate(added, start=1):
            print(
                f"[chat] Queued image {idx}/{len(added)} for next user turn: {img.path} "
                f"resized={img.resized_width}x{img.resized_height} grid={tuple(img.grid_thw)} "
                f"visual_tokens={img.visual_tokens}",
                flush=True,
            )
        all_pending = [img.to_dict() for img in session.pending_images]
        events.append({
            "command": "/image",
            "action": "queue",
            "supported": True,
            "images": [img.to_dict() for img in added],
            "pending_images": all_pending,
            "pending_image_count": len(all_pending),
        })
        return True
    if cmd == "/clear":
        session.clear()
        print("[chat] History cleared and KV-cache reset to 0 tokens.", flush=True)
        events.append({"command": "/clear", "kv_tokens": session.backend.kv_token_count()})
        return True
    if cmd == "/undo":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to undo.", flush=True)
        else:
            kv_now = session.backend.kv_token_count()
            print(f"[chat] Undid turn ({popped.user[:40]}...); KV-cache rolled back to {kv_now} tokens.", flush=True)
            events.append({"command": "/undo", "kv_tokens": kv_now, "remaining_turns": len(session.turns)})
        return True
    if cmd == "/retry":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to retry.", flush=True)
            return True
        print("Assistant > ", end="", flush=True)
        res = session.send(
            popped.user,
            stream=stream,
            images=list(popped.images) if popped.images else None,
        )
        events.append(res)
        if not quiet_metrics:
            print_turn_metrics(res)
        return True
    if cmd == "/system":
        if not arg:
            print(f"[chat] Current system prompt: {session.cfg.system_prompt}", flush=True)
        else:
            session.set_system_prompt(arg)
            print("[chat] System prompt updated and KV-cache reset.", flush=True)
            events.append({"command": "/system", "system_prompt": arg})
        return True
    if cmd == "/thinking":
        raw_arg = arg.strip().lower()
        supported = bool(session.template.supports_thinking)
        if not raw_arg or raw_arg == "status":
            state = "on" if session.cfg.thinking else "off"
            cap = "supported" if supported else "unsupported"
            extra = (
                f"; prefix_mode={session.template.thinking_prefix_mode}"
                if supported
                else ""
            )
            print(
                f"[chat] thinking = {state} ({cap}; chat_template "
                f"{'has' if supported else 'lacks'} enable_thinking/<think>{extra})",
                flush=True,
            )
            return True
        if raw_arg not in ("on", "off"):
            print("[chat] Usage: /thinking on|off|status", flush=True)
            return True
        if not supported:
            print(THINKING_UNSUPPORTED_HINT, flush=True)
            events.append({
                "command": "/thinking",
                "supported": False,
                "requested": raw_arg,
                "thinking": bool(session.cfg.thinking),
            })
            return True
        session.cfg.thinking = raw_arg == "on"
        print(
            f"[chat] thinking = {'on' if session.cfg.thinking else 'off'} "
            "(applies to next assistant turn; per-turn settings recorded; KV-cache kept)",
            flush=True,
        )
        events.append({
            "command": "/thinking",
            "supported": True,
            "thinking": bool(session.cfg.thinking),
            "prefix_mode": session.template.thinking_prefix_mode,
        })
        return True
    if cmd == "/effort":
        raw_arg = arg.strip().lower()
        supported = supports_reasoning_effort_control(session.template)
        mentions_effort = bool(session.template.template_mentions_reasoning_effort)
        if not raw_arg or raw_arg == "status":
            cur = session.cfg.reasoning_effort or "off"
            if supported:
                cap = "supported"
                detail = "chat_template has native reasoning_effort rendering"
            elif mentions_effort:
                cap = "unsupported"
                detail = (
                    "chat_template mentions reasoning_effort but native template "
                    "rendering is not implemented"
                )
            else:
                cap = "unsupported"
                detail = "chat_template lacks reasoning_effort"
            print(
                f"[chat] reasoning_effort = {cur} ({cap}; {detail})",
                flush=True,
            )
            return True
        if raw_arg not in _VALID_REASONING_EFFORTS:
            print("[chat] Usage: /effort low|medium|high|off|status", flush=True)
            return True
        norm_requested = normalize_reasoning_effort(raw_arg)
        if not supported:
            if norm_requested is None:
                # `off` is the only effective state without native rendering.
                print("[chat] reasoning_effort = off (unsupported; state unchanged)", flush=True)
                events.append({
                    "command": "/effort",
                    "supported": False,
                    "requested": raw_arg,
                    "reasoning_effort": session.cfg.reasoning_effort,
                    "template_mentions_reasoning_effort": mentions_effort,
                })
            else:
                print(effort_unsupported_hint(session.template), flush=True)
                events.append({
                    "command": "/effort",
                    "supported": False,
                    "requested": raw_arg,
                    "reasoning_effort": session.cfg.reasoning_effort,
                    "template_mentions_reasoning_effort": mentions_effort,
                    "reason": (
                        "native_template_rendering_not_implemented"
                        if mentions_effort
                        else "template_lacks_reasoning_effort"
                    ),
                })
            return True
        session.cfg.reasoning_effort = norm_requested
        print(
            f"[chat] reasoning_effort = {session.cfg.reasoning_effort or 'off'} "
            "(applies to next assistant turn)",
            flush=True,
        )
        events.append({
            "command": "/effort",
            "supported": True,
            "reasoning_effort": session.cfg.reasoning_effort,
            "template_mentions_reasoning_effort": mentions_effort,
        })
        return True
    try:
        if cmd == "/temp" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("temperature must be finite and >= 0")
            session.cfg.temperature = val
            session.backend.on_sampling_updated()
            print(f"[chat] temperature = {session.cfg.temperature}", flush=True)
            return True
        if cmd == "/top_p" and arg:
            val = float(arg)
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError("top_p must be finite and in (0, 1]")
            session.cfg.top_p = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_p = {session.cfg.top_p}", flush=True)
            return True
        if cmd == "/top_k" and arg:
            val = int(arg)
            if val < 0:
                raise ValueError("top_k must be >= 0")
            session.cfg.top_k = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_k = {session.cfg.top_k}", flush=True)
            return True
        if cmd == "/rep" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 1.0:
                raise ValueError("repetition_penalty must be finite and >= 1.0")
            session.cfg.repetition_penalty = val
            session.backend.on_sampling_updated()
            print(f"[chat] repetition_penalty = {session.cfg.repetition_penalty}", flush=True)
            return True
        if cmd == "/max_tokens" and arg:
            val = int(arg)
            if val < 1:
                raise ValueError("max_tokens must be >= 1")
            session.cfg.max_new_tokens = val
            print(f"[chat] max_new_tokens = {session.cfg.max_new_tokens}", flush=True)
            return True
    except ValueError as exc:
        print(f"[chat] Invalid numeric argument for {cmd}: {exc}", flush=True)
        return True

    print(f"[chat] Unknown or malformed command '{line}'. Type /help for usage.", flush=True)
    return True


def add_ort_execution_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach optional pure-ORT execution-tuning CLI knobs (all default None = unchanged)."""
    p.add_argument(
        "--ort-intra-threads",
        "--intra-threads",
        dest="ort_intra_threads",
        type=int,
        default=None,
        help="ORT intra-op CPU thread cap (default: unset -> min(4, cpu_count)).",
    )
    p.add_argument(
        "--ort-inter-threads",
        dest="ort_inter_threads",
        type=int,
        default=None,
        help="ORT inter-op CPU thread cap (default: unset -> 1).",
    )
    p.add_argument(
        "--ort-spin",
        dest="ort_spin",
        type=_argparse_ort_spin_flag,
        default=None,
        metavar="{on,off,1,0}",
        help="Optional ORT intra/inter thread-pool allow_spinning toggle (default: unset / ORT default).",
    )
    p.add_argument(
        "--cpu-affinity",
        dest="cpu_affinity",
        type=str,
        default=None,
        help="Optional 0-based CPU core list/ranges (e.g. '0-3' or '0,2,4'; default: unset).",
    )
    return p


def build_chat_arg_parser(engine_label: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--bundle-dir", type=Path, required=True, help="Exported/rewritten LiteNPU LLM bundle directory.")
    p.add_argument("--plugin", type=Path, required=True, help="Path to liblitenpu_ort.so.")
    p.add_argument("--uri", type=str, default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument("--system", type=str, default="You are a helpful, concise assistant.", help="System prompt.")
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens generated per turn (default: 256).")
    p.add_argument("--max-context-len", type=int, default=2048, help="KV-cache context window cap (default: 2048).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy, default: 0.0).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p (default: 0.9).")
    p.add_argument("--top-k", type=int, default=50, help="Top-k sampling cap (default: 50).")
    p.add_argument("--repetition-penalty", type=float, default=1.05, help="Repetition penalty (default: 1.05).")
    p.add_argument("--stop", type=str, action="append", default=[], help="Extra stop string (repeatable).")
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument(
        "--thinking",
        dest="thinking",
        action="store_true",
        default=None,
        help="Enable model thinking mode in the chat template (if supported; default off).",
    )
    think_group.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        default=None,
        help="Disable model thinking mode in the chat template (default).",
    )
    p.add_argument(
        "--effort",
        type=str.lower,
        default=None,
        choices=_VALID_REASONING_EFFORTS,
        help="Reasoning effort (currently unsupported: native template reasoning_effort rendering is not implemented; prints a hint when non-off is requested).",
    )
    p.set_defaults(thinking=None)
    p.add_argument(
        "--turn",
        type=str,
        action="append",
        default=None,
        help="Scripted user message or /command (repeatable; runs non-interactively when set).",
    )
    p.add_argument(
        "--image",
        type=str,
        action="append",
        default=None,
        help="Image file attached to the first user turn (repeatable; requires a Qwen3.5 vision bundle + chatml template).",
    )
    p.add_argument(
        "--image-max-pixels",
        type=int,
        default=None,
        help="Max pixels per image for smart_resize (default: vision processor cap / 262144).",
    )
    merge_group = p.add_mutually_exclusive_group()
    merge_group.add_argument(
        "--merge-pending-token",
        dest="merge_pending_token",
        action="store_true",
        help="Fold the prior turn's trailing pending token into the next turn's prefill (default: on).",
    )
    merge_group.add_argument(
        "--no-merge-pending-token",
        dest="merge_pending_token",
        action="store_false",
        help="Disable pending-token merge and keep the legacy standalone pending-token forward between turns.",
    )
    p.set_defaults(merge_pending_token=True)
    if engine_label == "ort":
        add_ort_execution_args(p)
    p.add_argument("--hw-dir", type=Path, default=None, help="Optional HW build directory for hardware fingerprint telemetry.")
    p.add_argument("--quiet-metrics", action="store_true", help="Hide per-turn KV-cache and FPGA metric lines.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to save multi-turn session JSON report.")
    p.set_defaults(_engine_label=engine_label)
    return p


def run_chat_cli(
    session_factory: Callable[[argparse.Namespace, ChatConfig], BaseChatSession],
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> int:
    args = parser.parse_args(argv)
    engine_label = str(getattr(args, "_engine_label", "unknown"))
    bundle_dir = getattr(args, "bundle_dir", None)
    template_spec = (
        detect_chat_template(Path(bundle_dir))
        if bundle_dir is not None
        else ChatTemplateSpec("plain", None, ())
    )
    try:
        eff_thinking, eff_effort, cap_hints = resolve_capability_settings(
            template_spec,
            thinking=getattr(args, "thinking", None),
            effort=getattr(args, "effort", None),
        )
    except ValueError as exc:
        parser.error(f"invalid --effort: {exc}")
    for hint in cap_hints:
        print(hint, flush=True)
    if getattr(args, "image_max_pixels", None) is not None and int(args.image_max_pixels) <= 0:
        parser.error("--image-max-pixels must be positive")
    if getattr(args, "ort_intra_threads", None) is not None and int(args.ort_intra_threads) <= 0:
        parser.error("--ort-intra-threads must be positive")
    if getattr(args, "ort_inter_threads", None) is not None and int(args.ort_inter_threads) <= 0:
        parser.error("--ort-inter-threads must be positive")
    if getattr(args, "cpu_affinity", None) is not None:
        try:
            parse_cpu_affinity_spec(args.cpu_affinity)
        except ValueError as exc:
            parser.error(f"invalid --cpu-affinity: {exc}")
    try:
        cfg = ChatConfig(
            system_prompt=args.system,
            max_new_tokens=args.max_new_tokens,
            max_context_len=args.max_context_len,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            stop_strings=tuple(args.stop or ()),
            thinking=eff_thinking,
            reasoning_effort=eff_effort,
            image_max_pixels=getattr(args, "image_max_pixels", None),
            merge_pending_token=bool(getattr(args, "merge_pending_token", True)),
        )
    except ValueError as exc:
        parser.error(str(exc))

    events: list[dict[str, Any]] = []
    exit_code = 0
    session_obj = session_factory(args, cfg)
    if getattr(args, "hw_dir", None) is not None and getattr(session_obj, "hw_dir", None) is None:
        session_obj.hw_dir = Path(args.hw_dir)
    with session_obj as session:
        st0 = session.stats()
        vram_s = ""
        if "hw_session" in st0 and st0["hw_session"].get("vram_allocated_mib") is not None:
            vram_s = (
                f" | vram={st0['hw_session']['vram_allocated_mib']} MiB "
                f"(est_1x={st0['hw_session']['estimated_vram_1x_mib']} MiB)"
            )
        thinking_state = "on" if st0.get("thinking") else "off"
        thinking_cap = "supported" if st0.get("supports_thinking") else "unsupported"
        effort_val = st0.get("reasoning_effort") or "unset"
        if st0.get("supports_reasoning_effort"):
            effort_cap = "supported"
        elif st0.get("template_mentions_reasoning_effort"):
            effort_cap = "unsupported: template mentions reasoning_effort, native rendering unavailable"
        else:
            effort_cap = "unsupported"
        image_cap_label = "supported" if st0.get("supports_images") else "unsupported"
        print(
            f"[LiteNPU Chat] model={session.backend.manifest.get('repo_id', args.bundle_dir.name)} "
            f"| engine={engine_label} | template={st0['template']} | max_ctx={cfg.max_context_len} "
            f"| thinking={thinking_state} ({thinking_cap}) "
            f"| effort={effort_val} ({effort_cap}) "
            f"| images={image_cap_label} "
            f"| kv_dtype={st0['kv_dtype']} | load={st0['session_load_s']}s{vram_s}",
            flush=True,
        )

        initial_images = list(getattr(args, "image", None) or ())
        if initial_images:
            image_cap = session.image_capability()
            if not image_cap["supported"]:
                print(image_unsupported_hint(image_cap.get("reason")), flush=True)
                events.append({
                    "command": "--image",
                    "supported": False,
                    "reason": image_cap.get("reason"),
                    "requested": initial_images,
                })
                exit_code = 2
            else:
                try:
                    queued = session.queue_images(initial_images)
                except Exception as exc:
                    print(f"[chat] Failed to queue --image: {exc}", flush=True)
                    events.append({
                        "command": "--image",
                        "supported": True,
                        "requested": initial_images,
                        "error": str(exc),
                    })
                    exit_code = 2
                else:
                    for idx, img in enumerate(queued, start=1):
                        print(
                            f"[chat] Queued --image {idx}/{len(queued)} for first user turn: "
                            f"{img.path} grid={tuple(img.grid_thw)} "
                            f"visual_tokens={img.visual_tokens}",
                            flush=True,
                        )
                    events.append({
                        "command": "--image",
                        "supported": True,
                        "images": [img.to_dict() for img in queued],
                        "pending_image_count": len(session.pending_images),
                    })

        if exit_code == 0 and args.turn is not None:
            for item in args.turn:
                msg = item.strip()
                if not msg:
                    continue
                if msg.startswith("/"):
                    print(f"\nCommand > {msg}", flush=True)
                    if not handle_chat_command(
                        msg, session, stream=True, quiet_metrics=args.quiet_metrics, events=events
                    ):
                        break
                else:
                    print(f"\nYou > {msg}", flush=True)
                    print("Assistant > ", end="", flush=True)
                    res = session.send(msg, stream=True)
                    events.append(res)
                    if not args.quiet_metrics:
                        print_turn_metrics(res)
        elif exit_code == 0:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
            print("Type your message and press Enter. Type /help for commands, /exit or Ctrl+D to quit.\n", flush=True)
            while True:
                try:
                    line = input("You > ")
                except EOFError:
                    print("\nBye!", flush=True)
                    break
                except KeyboardInterrupt:
                    print("\n(Press /exit or Ctrl+D to quit)", flush=True)
                    continue
                text = line.strip()
                if not text:
                    continue
                if text.startswith("/"):
                    if not handle_chat_command(
                        text, session, stream=True, quiet_metrics=args.quiet_metrics, events=events
                    ):
                        print("Bye!", flush=True)
                        break
                    continue
                print("Assistant > ", end="", flush=True)
                res = session.send(text, stream=True)
                events.append(res)
                if not args.quiet_metrics:
                    print_turn_metrics(res)

        final_stats = session.stats()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "engine": engine_label,
            "bundle_dir": sanitize_telemetry_path(args.bundle_dir),
            "uri": args.uri,
            "hw_fingerprint": final_stats.get("hw_fingerprint"),
            "final_stats": final_stats,
            "events": events,
        }
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return exit_code
