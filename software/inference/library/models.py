#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""v6 ``.pkg.bin`` compilation/caching helpers for the direct library demo.

Each source ONNX QDQ graph is compiled through
:func:`litenpu.compiler.packer.compile_onnx_to_package` with the resolved
target :class:`litenpu.common.HardwareConfig` and cached atomically under
``<work_dir>/lib_models/<name>.pkg.bin`` with a ``.stamp.json`` sidecar keyed
by source model path/mtime/size, ``serialize_hw_config_manifest(hw_config)``,
and fallback policy. Compiler/ONNX imports stay lazy so importing this module
remains fast.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any
import zlib

from ..common.paths import default_work_dir, ensure_litenpu_importable
from ..common.vision import VISION_TASKS

LIB_CACHE_SCHEMA_VERSION = 1
LIB_MODELS_DIRNAME = "lib_models"

_FALLBACK_POLICY_NAMES: dict[str, str] = {
    "auto": "auto_cpu",
    "auto_cpu": "auto_cpu",
    "disabled": "disabled",
    "force_cpu": "force_cpu",
}


def _normalize_policy(fallback_policy: str) -> str:
    key = str(fallback_policy).strip().lower()
    if key not in _FALLBACK_POLICY_NAMES:
        raise ValueError(
            f"Unsupported fallback_policy {fallback_policy!r}; expected one of "
            "'auto_cpu', 'disabled', 'force_cpu'."
        )
    return _FALLBACK_POLICY_NAMES[key]


def _validate_package_name(name: str) -> str:
    text = str(name).strip()
    if not text or text in (".", "..") or "/" in text or "\\" in text:
        raise ValueError(f"Invalid package cache name {name!r}.")
    return text


def _pkg_v6_constants() -> tuple[int, int, int]:
    ensure_litenpu_importable()
    from litenpu.compiler.plan_schema import (
        PKG_V6_ABI_VERSION,
        PKG_V6_HEADER_BYTES,
        PKG_V6_MAGIC,
    )

    return int(PKG_V6_MAGIC), int(PKG_V6_ABI_VERSION), int(PKG_V6_HEADER_BYTES)


def validate_package_bytes(pkg_bytes: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Validate a v6 ``PKG_V6`` package header and return its metadata."""
    magic_const, abi_const, header_bytes = _pkg_v6_constants()
    data = bytes(pkg_bytes)
    if len(data) < header_bytes:
        raise ValueError(
            f"v6 package too short ({len(data)} < {header_bytes} header bytes)."
        )
    (
        magic,
        abi_version,
        header_size,
        total_size,
        section_count,
        flags,
        required_features,
        payload_crc32,
    ) = struct.unpack_from("<8I", data, 0)
    if magic != magic_const:
        raise ValueError(
            f"Invalid v6 package magic 0x{magic:08x}; expected 0x{magic_const:08x}."
        )
    if abi_version != abi_const:
        raise ValueError(
            f"Unsupported v6 package ABI version {abi_version}; expected {abi_const}."
        )
    if header_size != header_bytes:
        raise ValueError(
            f"Invalid v6 package header_size {header_size}; expected {header_bytes}."
        )
    if total_size < header_bytes or total_size != len(data):
        raise ValueError(
            f"v6 package size mismatch: header declares {total_size} bytes, "
            f"file has {len(data)} bytes."
        )
    actual_crc32 = zlib.crc32(data[header_bytes:]) & 0xFFFFFFFF
    if actual_crc32 != payload_crc32:
        raise ValueError(
            f"v6 package payload CRC32 mismatch: header declares "
            f"0x{payload_crc32:08x}, payload has 0x{actual_crc32:08x}."
        )
    return {
        "magic": int(magic),
        "magic_name": "PKG_V6",
        "abi_version": int(abi_version),
        "header_size": int(header_size),
        "total_size": int(total_size),
        "section_count": int(section_count),
        "flags": int(flags),
        "required_features": int(required_features),
        "payload_crc32": int(payload_crc32),
        "package_bytes": int(len(data)),
    }


def package_info(pkg_path: str | Path) -> dict[str, Any]:
    """Validate a cached v6 package file and return its header metadata."""
    path = Path(pkg_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"LiteNPU v6 package not found: {path}")
    resolved = path.resolve()
    info = validate_package_bytes(resolved.read_bytes())
    info["path"] = str(resolved)
    info["name"] = resolved.name
    return info


def _cache_fingerprint(
    onnx_path: Path,
    hw_config: Any,
    fallback_policy: str,
) -> str:
    ensure_litenpu_importable()
    from litenpu.common import serialize_hw_config_manifest

    stat = onnx_path.stat()
    payload = {
        "cache_schema": LIB_CACHE_SCHEMA_VERSION,
        "model_path": str(onnx_path.resolve()),
        "model_mtime_ns": int(stat.st_mtime_ns),
        "model_size": int(stat.st_size),
        "hw_config": serialize_hw_config_manifest(hw_config),
        "fallback_policy": fallback_policy,
        "package_format": "v6",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ensure_lib_package(
    onnx_path: str | Path,
    hw_config: Any,
    fallback_policy: str,
    work_dir: str | Path,
    name: str,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Compile/cache a v6 ``.pkg.bin`` package for ``onnx_path`` under ``work_dir``."""
    model_path = Path(onnx_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    model_path = model_path.resolve()

    ensure_litenpu_importable()
    from litenpu.common import HardwareConfig, serialize_hw_config_manifest

    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(
            f"hw_config must be litenpu.common.HardwareConfig, got {type(hw_config).__name__}"
        )
    policy = _normalize_policy(fallback_policy)
    package_name = _validate_package_name(name)

    wd = default_work_dir() if work_dir is None else Path(work_dir).expanduser()
    if not wd.is_absolute():
        wd = (Path.cwd() / wd).resolve()
    else:
        wd = wd.resolve()
    lib_dir = wd / LIB_MODELS_DIRNAME
    lib_dir.mkdir(parents=True, exist_ok=True)
    cache_path = lib_dir / f"{package_name}.pkg.bin"
    stamp_path = lib_dir / f"{package_name}.pkg.bin.stamp.json"

    digest = _cache_fingerprint(model_path, hw_config, policy)
    stamp_payload = {
        "cache_schema": LIB_CACHE_SCHEMA_VERSION,
        "fingerprint": digest,
        "model_path": str(model_path),
        "model_mtime_ns": int(model_path.stat().st_mtime_ns),
        "model_size": int(model_path.stat().st_size),
        "fallback_policy": policy,
        "hw_config": serialize_hw_config_manifest(hw_config),
        "package_format": "v6",
    }

    cache_valid = False
    if not force_rebuild and cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            stamp_obj = json.loads(stamp_path.read_text(encoding="utf-8"))
            if stamp_obj == stamp_payload:
                package_info(cache_path)
                cache_valid = True
        except (OSError, ValueError, json.JSONDecodeError, struct.error):
            cache_valid = False
    if cache_valid:
        return cache_path

    from litenpu.compiler.packer import compile_onnx_to_package

    compiled = compile_onnx_to_package(str(model_path), hw_config=hw_config)
    pkg_bytes = bytes(compiled.pkg_bytes)
    validate_package_bytes(pkg_bytes)

    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(pkg_bytes)
        os.replace(tmp_path, cache_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

    tmp_stamp = stamp_path.with_name(f".{stamp_path.name}.{os.getpid()}.tmp")
    try:
        tmp_stamp.write_text(
            json.dumps(stamp_payload, sort_keys=True, indent=2), encoding="utf-8"
        )
        os.replace(tmp_stamp, stamp_path)
    finally:
        try:
            if tmp_stamp.exists():
                tmp_stamp.unlink()
        except OSError:
            pass

    package_info(cache_path)
    return cache_path


__all__ = [
    "LIB_CACHE_SCHEMA_VERSION",
    "LIB_MODELS_DIRNAME",
    "VISION_TASKS",
    "ensure_lib_package",
    "package_info",
    "validate_package_bytes",
]
