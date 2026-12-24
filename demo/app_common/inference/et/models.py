#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ETLT delegate blob compilation/caching helpers for the ExecuTorch demos.

Each delegate payload is produced by
:func:`litenpu.adapters.executorch.aot_partitioner.compile_subgraph_to_delegate_blob`
(16-byte ``ETLT`` header + v6 ``litenpu_pkg.bin``) and cached under
``<work_dir>/et_models/<name>.etlt`` keyed by the source ONNX model
(path/mtime/size), hardware geometry/features manifest, and fallback policy.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any

from ..common.paths import default_work_dir, ensure_litenpu_importable
from ..common.vision import VISION_TASKS

ensure_litenpu_importable()

from litenpu.common import HardwareConfig, serialize_hw_config_manifest  # noqa: E402

ETLT_MAGIC = 0x544C5445  # little-endian "ETLT"
ETLT_VERSION = 1
ETLT_HEADER_FMT = "<IIII"
ETLT_HEADER_SIZE = 16
ETLT_MAGIC_BYTES = b"ETLT"

ET_CACHE_SCHEMA_VERSION = 1
ET_MODELS_DIRNAME = "et_models"


_FALLBACK_POLICY_NAMES: dict[str, str] = {
    "auto": "auto_cpu",
    "auto_cpu": "auto_cpu",
    "disabled": "disabled",
    "force_cpu": "force_cpu",
}
_FALLBACK_POLICY_BY_CODE: dict[int, str] = {
    0: "auto_cpu",
    1: "disabled",
    2: "force_cpu",
}


def _normalize_policy(fallback_policy: str) -> str:
    key = str(fallback_policy).strip().lower()
    if key not in _FALLBACK_POLICY_NAMES:
        raise ValueError(
            f"Unsupported fallback_policy {fallback_policy!r}; expected one of "
            "'auto_cpu', 'disabled', 'force_cpu'."
        )
    return _FALLBACK_POLICY_NAMES[key]


def _validate_blob_name(name: str) -> str:
    text = str(name).strip()
    if not text or text in (".", "..") or "/" in text or "\\" in text:
        raise ValueError(f"Invalid blob cache name {name!r}.")
    return text


def validate_delegate_blob_bytes(blob: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Validate an ``ETLT``-framed delegate payload and return its header metadata."""
    data = bytes(blob)
    if len(data) < ETLT_HEADER_SIZE:
        raise ValueError(
            f"ETLT delegate blob too short ({len(data)} < {ETLT_HEADER_SIZE})."
        )
    if data[:4] != ETLT_MAGIC_BYTES:
        raise ValueError(
            f"Invalid ETLT delegate magic {data[:4]!r}; expected b'ETLT'."
        )
    magic, version, payload_len, flags = struct.unpack(ETLT_HEADER_FMT, data[:ETLT_HEADER_SIZE])
    if magic != ETLT_MAGIC:
        raise ValueError(f"Invalid ETLT delegate magic: 0x{magic:08x}.")
    if version != ETLT_VERSION:
        raise ValueError(f"Unsupported ETLT delegate version: {version} (expected {ETLT_VERSION}).")
    if payload_len <= 0:
        raise ValueError(f"Invalid ETLT delegate payload length: {payload_len}.")
    expected_size = ETLT_HEADER_SIZE + payload_len
    if len(data) != expected_size:
        raise ValueError(
            f"ETLT delegate payload length mismatch: header declares {payload_len} payload "
            f"bytes ({expected_size} total), file has {len(data)} bytes."
        )
    policy_code = (int(flags) >> 16) & 0xFF
    return {
        "magic": "ETLT",
        "magic_value": int(magic),
        "version": int(version),
        "payload_len": int(payload_len),
        "blob_bytes": int(len(data)),
        "flags": int(flags),
        "required_features": int(flags) & 0xFFFF,
        "fallback_policy_code": int(policy_code),
        "fallback_policy": _FALLBACK_POLICY_BY_CODE.get(
            int(policy_code), f"code_{int(policy_code)}"
        ),
    }


def delegate_blob_info(blob_path: str | Path) -> dict[str, Any]:
    """Validate an ETLT delegate blob file and return its header metadata."""
    path = Path(blob_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ExecuTorch delegate blob not found: {path}")
    resolved = path.resolve()
    info = validate_delegate_blob_bytes(resolved.read_bytes())
    info["path"] = str(resolved)
    info["name"] = resolved.name
    return info


def _cache_fingerprint(
    onnx_path: Path,
    hw_config: HardwareConfig,
    fallback_policy: str,
) -> str:
    stat = onnx_path.stat()
    payload = {
        "cache_schema": ET_CACHE_SCHEMA_VERSION,
        "model_path": str(onnx_path.resolve()),
        "model_mtime_ns": int(stat.st_mtime_ns),
        "model_size": int(stat.st_size),
        "hw_config": serialize_hw_config_manifest(hw_config),
        "fallback_policy": fallback_policy,
        "etlt_version": ETLT_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ensure_et_blob(
    onnx_path: str | Path,
    hw_config: HardwareConfig,
    fallback_policy: str,
    work_dir: str | Path,
    name: str,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Compile/cache an ETLT delegate blob for ``onnx_path`` under ``work_dir``."""
    model_path = Path(onnx_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    model_path = model_path.resolve()
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(
            f"hw_config must be litenpu.common.HardwareConfig, got {type(hw_config).__name__}"
        )
    policy = _normalize_policy(fallback_policy)
    blob_name = _validate_blob_name(name)

    wd = default_work_dir() if work_dir is None else Path(work_dir).expanduser()
    if not wd.is_absolute():
        wd = (Path.cwd() / wd).resolve()
    else:
        wd = wd.resolve()
    et_dir = wd / ET_MODELS_DIRNAME
    et_dir.mkdir(parents=True, exist_ok=True)
    cache_path = et_dir / f"{blob_name}.etlt"
    stamp_path = et_dir / f"{blob_name}.etlt.stamp.json"

    digest = _cache_fingerprint(model_path, hw_config, policy)
    stamp_payload = {
        "cache_schema": ET_CACHE_SCHEMA_VERSION,
        "fingerprint": digest,
        "model_path": str(model_path),
        "model_mtime_ns": int(model_path.stat().st_mtime_ns),
        "model_size": int(model_path.stat().st_size),
        "fallback_policy": policy,
        "hw_config": serialize_hw_config_manifest(hw_config),
        "etlt_version": ETLT_VERSION,
    }

    cache_valid = False
    if not force_rebuild and cache_path.is_file() and cache_path.stat().st_size > 0:
        try:
            stamp_obj = json.loads(stamp_path.read_text(encoding="utf-8"))
            if stamp_obj == stamp_payload:
                delegate_blob_info(cache_path)
                cache_valid = True
        except (OSError, ValueError, json.JSONDecodeError):
            cache_valid = False
    if cache_valid:
        return cache_path

    ensure_litenpu_importable()
    from litenpu.adapters.executorch.aot_partitioner import (
        compile_subgraph_to_delegate_blob,
    )

    blob = compile_subgraph_to_delegate_blob(
        str(model_path),
        hw_config=hw_config,
        fallback_policy=policy,
    )
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"compile_subgraph_to_delegate_blob returned {type(blob).__name__}, expected bytes."
        )
    blob_bytes = bytes(blob)
    validate_delegate_blob_bytes(blob_bytes)

    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(blob_bytes)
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

    delegate_blob_info(cache_path)
    return cache_path


__all__ = [
    "ETLT_HEADER_FMT",
    "ETLT_HEADER_SIZE",
    "ETLT_MAGIC",
    "ETLT_MAGIC_BYTES",
    "ETLT_VERSION",
    "ET_MODELS_DIRNAME",
    "VISION_TASKS",
    "delegate_blob_info",
    "ensure_et_blob",
    "validate_delegate_blob_bytes",
]
