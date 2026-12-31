#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical LiteNPU Stage 3A `com.microsoft::EPContext` serializer, parser & validator.

Single Python serialization and validation authority shared by all three Stage 3A
entrypoints so the same ONNX model and compiled v6 package(s) yield byte-identical
`ep_cache_context` payloads and identical standard `com.microsoft::EPContext` node
attributes:

  1. Library API: `adapters/onnxruntime/ep_partitioner.py`
  2. CLI: `adapters/onnxruntime/run_ort_litenpu.py`
  3. LLM rewrite/export: `software/llm/export/onnx_exporter.py` &
     `software/llm/export/hf_exporter.py` (via `software/llm/export/base.py`)
  (Plus optional `software/inference/onnx/session.py` cache wiring.)

All EPContext wire constants, standard/forbidden attribute names, TLV tags/versions,
struct formats, enums, hard limits, and status codes are imported exclusively from
`adapters/onnxruntime/_ep_context_gen.py` (generated from `spec/ep_context.json`).

Frozen v1 Binary Envelope Layout (little-endian, zero JSON, zero host paths)
---------------------------------------------------------------------------
1. Fixed 96-byte envelope header (`EPC_ENVELOPE_HEADER_STRUCT_FMT`):
   - `magic` (`b"LNPU_EPC"`), `format_version=1`, `header_bytes=96`, `flags`,
     `total_bytes`, `body_bytes`, `payload_crc32`, `tlv_count`, `variant_count`,
     `io_count`, `blob_count`, `hw_config_id`, `required_features_lo/hi`,
     `payload_sha256[32]`, `reserved0=0`, `header_crc32` (IEEE 802.3 over `[0..92)`).
2. 8-byte-aligned TLV stream (`body_bytes`, zero-filled tail padding per TLV):
   - 16-byte TLV header (`EPC_TLV_HEADER_STRUCT_FMT`: `tag`, `flags`, `version`, `value_bytes`)
   - Value payload (`value_bytes` bytes) + `(8 - value_bytes % 8) % 8` zero pad bytes.
   - Canonical TLV emission order:
     a) `TLV_HW_FINGERPRINT` (`tag=1`, `REQUIRED`):
        `hw_fingerprint_header` (64B) + `hw_arch_str` (`hw_arch_str_bytes` UTF-8).
     b) `TLV_IO_DESC` (`tag=2`, `REQUIRED`):
        `io_desc_header` (8B) + `io_count` x (`io_desc_entry` (64B) + `name` UTF-8).
     c) `TLV_VARIANT_TABLE` (`tag=3`, `REQUIRED`):
        `variant_table_header` (24B) +
        `out_map_count` x `out_map_entry` (20B) +
        `shard_in_offset_count` x u32 +
        `shard_in_index_count` x u32 +
        `shard_out_offset_count` x u32 +
        `variant_count` x (`variant_entry` (80B) + `sidecar_path` UTF-8).
     d) `TLV_V6_PKG_BLOB` (`tag=4`, `REQUIRED`, `blob_count` records when `embed_mode=1`):
        `v6_pkg_blob_header` (48B) + `pkg_bytes` (`pkg_byte_length` bytes).
     e) `TLV_WRAPPER_FUSION` (`tag=5`, `REQUIRED` when active, optional TLV):
        `wrapper_fusion_header` (40B) +
        optional (`in_bias_name` + `in_bias_f32_bytes`) +
        optional (`num_outputs` x u32 f32 bits for `out_scales`) +
        optional (`num_outputs` x i16 for `out_casts`) +
        optional (`num_outputs` x u8 for `out_bias_order` +
                  `out_bias_count` x (`wrapper_out_bias_header` (16B) + `name` + `data`)).
     f) `TLV_PARTITION_META` (`tag=6`, `OPTIONAL`):
        `partition_meta_header` (24B) + `partition_name` + `onnx_model_filename` +
        `ep_sdk_version` + `notes` (UTF-8).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    compute_crc32,
)
from litenpu.compiler import packer as _packer

try:
    from litenpu.adapters import (
        LITENPU_CUSTOM_OP_DOMAIN,
        LITENPU_CUSTOM_OP_NAME,
    )
    from litenpu.adapters.onnxruntime import _ep_context_gen as epc
    from litenpu.adapters.parallel_policy import (
        OUT_MAP_SLICE_AXIS,
        OUT_MAP_TUPLE_LEN,
        OUT_MAP_WHOLE,
        PARALLEL_MODE_DAG_BRANCH,
        PARALLEL_MODE_NONE,
        PARALLEL_MODE_ROW_STRIP,
        PARALLEL_MODE_TENSOR_SHARD,
    )
except ImportError:
    from adapters import (
        LITENPU_CUSTOM_OP_DOMAIN,
        LITENPU_CUSTOM_OP_NAME,
    )
    from adapters.onnxruntime import _ep_context_gen as epc
    from adapters.parallel_policy import (
        OUT_MAP_SLICE_AXIS,
        OUT_MAP_TUPLE_LEN,
        OUT_MAP_WHOLE,
        PARALLEL_MODE_DAG_BRANCH,
        PARALLEL_MODE_NONE,
        PARALLEL_MODE_ROW_STRIP,
        PARALLEL_MODE_TENSOR_SHARD,
    )


# Public Format Constants --------------------------------------------------------------------------

OUTPUT_FORMATS: tuple[str, ...] = ("custom_op", "epcontext")
DEFAULT_OUTPUT_FORMAT: str = "custom_op"

_PARALLEL_MODE_STR_TO_CODE: dict[str, int] = {
    PARALLEL_MODE_NONE: epc.EPC_PARALLEL_MODE_NONE,
    PARALLEL_MODE_ROW_STRIP: epc.EPC_PARALLEL_MODE_ROW_STRIP,
    PARALLEL_MODE_DAG_BRANCH: epc.EPC_PARALLEL_MODE_DAG_BRANCH,
    PARALLEL_MODE_TENSOR_SHARD: epc.EPC_PARALLEL_MODE_TENSOR_SHARD,
}
_PARALLEL_MODE_CODE_TO_STR: dict[int, str] = {
    v: k for k, v in _PARALLEL_MODE_STR_TO_CODE.items()
}

_FALLBACK_POLICY_STR_TO_CODE: dict[str, int] = {
    "auto_cpu": epc.EPC_FALLBACK_POLICY_AUTO_CPU,
    "disabled": epc.EPC_FALLBACK_POLICY_DISABLED,
    "force_cpu": epc.EPC_FALLBACK_POLICY_FORCE_CPU,
}
_FALLBACK_POLICY_CODE_TO_STR: dict[int, str] = {
    v: k for k, v in _FALLBACK_POLICY_STR_TO_CODE.items()
}

_VALID_IO_DIRS = frozenset(epc.EPC_ENUM_IO_DIR.values())
_VALID_IO_LAYOUTS = frozenset(epc.EPC_ENUM_IO_LAYOUT.values())
_VALID_VARIANT_ROLES = frozenset(epc.EPC_ENUM_VARIANT_ROLE.values())
_VALID_PARALLEL_MODES = frozenset(epc.EPC_ENUM_PARALLEL_MODE.values())
_VALID_OUT_MAP_MODES = frozenset(epc.EPC_ENUM_OUT_MAP_MODE.values())
_VALID_FALLBACK_POLICIES = frozenset(epc.EPC_ENUM_FALLBACK_POLICY.values())
_VALID_WRAPPER_IN_NORMS = frozenset(epc.EPC_ENUM_WRAPPER_IN_NORM_MODE.values())
_VALID_WRAPPER_OUT_DENORMS = frozenset(epc.EPC_ENUM_WRAPPER_OUT_DENORM_MODE.values())
_VALID_WRAPPER_CASTS = frozenset(epc.EPC_ENUM_WRAPPER_CAST.values())
_VALID_WRAPPER_SINGLE_CASTS = frozenset({
    epc.EPC_WRAPPER_CAST_NONE,
    epc.EPC_WRAPPER_CAST_FLOAT16,
})
_VALID_WRAPPER_BIAS_ORDERS = frozenset(epc.EPC_ENUM_WRAPPER_OUT_BIAS_ORDER.values())
_VALID_DTYPE_CODES = frozenset(int(dt) for dt in DType)
_VALID_DMA_BUS_WIDTHS = frozenset({32, 64, 128, 256})

_ATTR_TYPE_NAME_TO_ONNX: dict[str, int] = {
    "STRING": int(onnx.AttributeProto.STRING),
    "INT": int(onnx.AttributeProto.INT),
}

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


# Deterministic Error Type -------------------------------------------------------------------------

class EpContextError(ValueError):
    """Deterministic Stage 3A EPContext validation / serialization error."""

    def __init__(self, code: int, message: str) -> None:
        self.code = int(code)
        self.code_name = str(epc.EPC_STATUS_NAMES.get(self.code, f"ERR_{self.code}"))
        text = str(message)
        if not text.startswith(self.code_name):
            text = f"{self.code_name}: {text}"
        self.message = text
        super().__init__(text)


def _fail(code: int, message: str) -> None:
    raise EpContextError(code, message)


# Normalization & Path Safety Helpers --------------------------------------------------------------

def normalize_output_format(output_format: str | None) -> str:
    """Validate & normalize `output_format` in `{'custom_op', 'epcontext'}`."""
    raw = DEFAULT_OUTPUT_FORMAT if output_format is None else str(output_format).strip().lower()
    if not raw:
        raw = DEFAULT_OUTPUT_FORMAT
    if raw not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format={output_format!r}; expected one of {OUTPUT_FORMATS}."
        )
    return raw


def validate_embed_mode(embed_mode: int) -> int:
    """Validate `embed_mode` in `{0, 1}`."""
    if isinstance(embed_mode, bool) or not isinstance(embed_mode, int):
        _fail(epc.EPC_ERR_BAD_ATTR, f"embed_mode must be int 0 or 1, got {embed_mode!r}.")
    if embed_mode not in (epc.EPC_EMBED_MODE_EXTERNAL, epc.EPC_EMBED_MODE_EMBEDDED):
        _fail(epc.EPC_ERR_BAD_ATTR, f"Unsupported embed_mode={embed_mode}; expected 0 or 1.")
    return int(embed_mode)


def validate_relative_sidecar_path(
    rel_path: str,
    *,
    base_dir: Path | str | None = None,
) -> str:
    """Validate a strictly relative POSIX path with zero traversal, drive prefix, or escape.

    Deterministically rejects:
      - non-str, empty, or NUL/control characters;
      - leading `/` (absolute POSIX), backslashes `\\`, Windows drive prefixes (`C:...`),
        URL schemes (`://`);
      - any `..` segment or empty/`.`-only path;
      - UTF-8 length > `EPC_MAX_REL_PATH_BYTES`;
      - when `base_dir` is provided, any resolved target (including symlinks) escaping `base_dir`.
    """
    if not isinstance(rel_path, str):
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path must be str, got {type(rel_path).__name__}.")
    if not rel_path or rel_path != rel_path.strip():
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path must be non-empty without outer whitespace: {rel_path!r}.")
    if "\x00" in rel_path:
        _fail(epc.EPC_ERR_INVALID_PATH, "Sidecar path must not contain NUL bytes.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel_path):
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path contains control characters: {rel_path!r}.")
    if "\\" in rel_path:
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path must use POSIX '/' separators only: {rel_path!r}.")
    if rel_path.startswith("/") or rel_path.startswith("~"):
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path must be strictly relative (no leading '/' or '~'): {rel_path!r}.")
    if _WIN_DRIVE_RE.match(rel_path) or ":" in rel_path:
        _fail(epc.EPC_ERR_INVALID_PATH, f"Sidecar path must not contain drive letters or colons: {rel_path!r}.")

    raw_bytes = rel_path.encode("utf-8")
    if len(raw_bytes) > epc.EPC_MAX_REL_PATH_BYTES:
        _fail(
            epc.EPC_ERR_INVALID_PATH,
            f"Sidecar path length {len(raw_bytes)} exceeds EPC_MAX_REL_PATH_BYTES ({epc.EPC_MAX_REL_PATH_BYTES}).",
        )

    parts = rel_path.split("/")
    if any(part == "" or part == "." or part == ".." for part in parts):
        _fail(
            epc.EPC_ERR_INVALID_PATH,
            f"Sidecar path must be normalized with no empty, '.', or '..' segments: {rel_path!r}.",
        )

    normalized = "/".join(parts)
    if base_dir is not None:
        base_resolved = Path(base_dir).resolve()
        # Walk each component so intermediate symlinks cannot escape base_dir.
        cur = base_resolved
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                target = cur.resolve()
                if not target.is_relative_to(base_resolved):
                    _fail(
                        epc.EPC_ERR_INVALID_PATH,
                        f"Sidecar path symlink escapes model directory: {rel_path!r}.",
                    )
        final_resolved = (base_resolved / normalized).resolve()
        if not final_resolved.is_relative_to(base_resolved) or final_resolved == base_resolved:
            _fail(
                epc.EPC_ERR_INVALID_PATH,
                f"Sidecar path escapes model directory: {rel_path!r}.",
            )

    return normalized


def _sanitize_sidecar_stem(name: str, fallback: str = "partition") -> str:
    stem = _SAFE_FILENAME_RE.sub("_", str(name or "").strip()).strip("._")
    if not stem:
        stem = fallback
    return stem[:96]


def format_hardware_architecture(hw_config: HardwareConfig) -> str:
    """Build a canonical, path-free `hardware_architecture` string from `HardwareConfig`."""
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(f"Expected HardwareConfig, got {type(hw_config).__name__}.")
    parts = [
        f"litenpu-v{int(hw_config.abi_version)}",
        f"t{int(hw_config.tile_m)}x{int(hw_config.tile_n)}x{int(hw_config.tile_k)}",
        f"s{int(hw_config.simd_k)}x{int(hw_config.lanes_n)}",
        f"dma{int(hw_config.dma_bus_width)}",
        f"e{int(hw_config.num_engines)}",
        str(hw_config.features_expr),
    ]
    if int(hw_config.onchip_arena_bytes) > 0:
        parts.append(f"oc{int(hw_config.onchip_arena_kb)}k")
    return "-".join(parts)


def _validate_utf8_field(
    value: str,
    *,
    field_name: str,
    max_bytes: int,
    err_code: int,
    reject_abs_path: bool = False,
) -> bytes:
    if not isinstance(value, str):
        _fail(err_code, f"{field_name} must be str, got {type(value).__name__}.")
    if "\x00" in value:
        _fail(err_code, f"{field_name} must not contain NUL bytes.")
    raw = value.encode("utf-8")
    if len(raw) > max_bytes:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"{field_name} byte length {len(raw)} exceeds limit {max_bytes}.")
    if reject_abs_path and value:
        validate_relative_sidecar_path(value)
    return raw


def _decode_utf8_slice(raw: bytes, *, field_name: str, err_code: int) -> str:
    if b"\x00" in raw:
        _fail(err_code, f"{field_name} contains embedded NUL byte.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail(err_code, f"{field_name} is not valid UTF-8: {exc}")
        raise AssertionError("unreachable")  # pragma: no cover


def _align8(n: int) -> int:
    return (n + epc.EPC_TLV_ALIGN_BYTES - 1) & ~(epc.EPC_TLV_ALIGN_BYTES - 1)


def _f32_to_bits(val: float, *, field_name: str, positive: bool = False) -> int:
    f = float(val)
    if not math.isfinite(f):
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"{field_name} must be finite, got {val!r}.")
    if positive and f <= 0.0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"{field_name} must be > 0, got {val!r}.")
    return int(struct.unpack("<I", struct.pack("<f", f))[0])


def _bits_to_f32(bits: int, *, field_name: str, positive: bool = False) -> float:
    val = float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])
    if not math.isfinite(val):
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"{field_name} decoded to non-finite float ({val!r}).")
    if positive and val <= 0.0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"{field_name} must be > 0, got {val!r}.")
    return val


def _check_v6_pkg_header_bytes(pkg_bytes: bytes, *, context: str, err_code: int) -> tuple[int, int]:
    """Validate minimal v6 `.pkg.bin` header (magic, ABI=6, header_size=128, total_size) -> `(total_size, req_features)`."""
    if len(pkg_bytes) < epc.EPC_MIN_V6_PKG_BYTES:
        _fail(
            err_code,
            f"{context}: v6 package length {len(pkg_bytes)} < minimum {epc.EPC_MIN_V6_PKG_BYTES}.",
        )
    magic, abi_ver, hdr_sz, total_sz, _sec_cnt, _flags, req_feats, _crc = struct.unpack_from(
        "<8I", pkg_bytes, 0
    )
    if magic != epc.EPC_V6_PKG_MAGIC:
        _fail(err_code, f"{context}: bad v6 package magic 0x{magic:08X} (expected 0x{epc.EPC_V6_PKG_MAGIC:08X}).")
    if abi_ver != epc.EPC_V6_PKG_ABI_VERSION:
        _fail(
            err_code,
            f"{context}: bad v6 package abi_version {abi_ver} (expected {epc.EPC_V6_PKG_ABI_VERSION}).",
        )
    if hdr_sz != epc.EPC_MIN_V6_PKG_BYTES:
        _fail(err_code, f"{context}: bad v6 package header_size {hdr_sz} (expected {epc.EPC_MIN_V6_PKG_BYTES}).")
    if total_sz != len(pkg_bytes):
        _fail(err_code, f"{context}: v6 package header total_size {total_sz} != actual length {len(pkg_bytes)}.")
    return int(total_sz), int(req_feats)


# Structured EPContext Dataclasses -----------------------------------------------------------------

@dataclass(frozen=True)
class EpHwFingerprint:
    hw_config_id: int
    hw_abi_version: int
    pkg_abi_version: int
    tile_m: int
    tile_n: int
    tile_k: int
    simd_k: int
    lanes_n: int
    dma_bus_width: int
    num_engines: int
    onchip_arena_bytes: int
    required_features: int
    dtype_mask: int
    hw_arch_str: str

    @classmethod
    def from_hw_config(
        cls,
        hw_config: HardwareConfig,
        *,
        required_features: int | None = None,
        hw_config_id: int = 0,
        hw_arch_str: str | None = None,
    ) -> EpHwFingerprint:
        hw_config.validate()
        req_f = int(hw_config.feature_mask) if required_features is None else int(required_features)
        if req_f < 0 or req_f > 0xFFFFFFFFFFFFFFFF:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, f"required_features out of u64 range: {req_f!r}.")
        cid = int(hw_config_id)
        if cid < 0 or cid > 0xFFFFFFFF:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, f"hw_config_id out of u32 range: {cid!r}.")
        arch = format_hardware_architecture(hw_config) if hw_arch_str is None else str(hw_arch_str)
        return cls(
            hw_config_id=cid,
            hw_abi_version=int(hw_config.abi_version),
            pkg_abi_version=int(epc.EPC_V6_PKG_ABI_VERSION),
            tile_m=int(hw_config.tile_m),
            tile_n=int(hw_config.tile_n),
            tile_k=int(hw_config.tile_k),
            simd_k=int(hw_config.simd_k),
            lanes_n=int(hw_config.lanes_n),
            dma_bus_width=int(hw_config.dma_bus_width),
            num_engines=int(hw_config.num_engines),
            onchip_arena_bytes=int(hw_config.onchip_arena_bytes),
            required_features=req_f,
            dtype_mask=int(hw_config.dtype_mask),
            hw_arch_str=arch,
        )

    def validate_self(self) -> None:
        if self.pkg_abi_version != epc.EPC_V6_PKG_ABI_VERSION:
            _fail(
                epc.EPC_ERR_BAD_HW_FINGERPRINT,
                f"pkg_abi_version={self.pkg_abi_version} != {epc.EPC_V6_PKG_ABI_VERSION}.",
            )
        if self.hw_abi_version <= 0:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, f"hw_abi_version must be >= 1, got {self.hw_abi_version}.")
        if self.tile_m <= 0 or self.tile_n <= 0 or self.tile_k <= 0:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "tile_m/tile_n/tile_k must be positive.")
        if self.simd_k <= 0 or self.lanes_n <= 0 or self.num_engines <= 0:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "simd_k/lanes_n/num_engines must be positive.")
        if (self.tile_k % self.simd_k) != 0 or (self.tile_n % self.lanes_n) != 0:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "tile_k must divide by simd_k and tile_n by lanes_n.")
        if self.dma_bus_width not in _VALID_DMA_BUS_WIDTHS or (self.simd_k * 8) > self.dma_bus_width:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, f"Invalid dma_bus_width={self.dma_bus_width}.")
        if self.onchip_arena_bytes < 0:
            _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "onchip_arena_bytes must be >= 0.")
        _validate_utf8_field(
            self.hw_arch_str,
            field_name="hw_arch_str",
            max_bytes=epc.EPC_MAX_STRING_BYTES,
            err_code=epc.EPC_ERR_BAD_HW_FINGERPRINT,
        )

    def validate_against(
        self,
        expected_hw_config: HardwareConfig,
        *,
        expected_hw_config_id: int = 0,
    ) -> None:
        mismatches: list[str] = []
        if self.hw_abi_version != int(expected_hw_config.abi_version):
            mismatches.append(f"hw_abi_version={self.hw_abi_version} != {int(expected_hw_config.abi_version)}")
        if self.pkg_abi_version != epc.EPC_V6_PKG_ABI_VERSION:
            mismatches.append(f"pkg_abi_version={self.pkg_abi_version} != {epc.EPC_V6_PKG_ABI_VERSION}")
        for attr in (
            "tile_m",
            "tile_n",
            "tile_k",
            "simd_k",
            "lanes_n",
            "dma_bus_width",
            "num_engines",
            "onchip_arena_bytes",
        ):
            got = int(getattr(self, attr))
            exp = int(getattr(expected_hw_config, attr))
            if got != exp:
                mismatches.append(f"{attr}={got} != {exp}")
        avail_features = int(expected_hw_config.feature_mask)
        missing_features = self.required_features & ~avail_features
        if missing_features != 0:
            mismatches.append(f"missing_features=0x{missing_features:x}")
        avail_dtypes = int(expected_hw_config.dtype_mask)
        missing_dtypes = self.dtype_mask & ~avail_dtypes
        if missing_dtypes != 0:
            mismatches.append(f"missing_dtypes=0x{missing_dtypes:x}")
        if self.hw_config_id != 0 and int(expected_hw_config_id) != 0 and self.hw_config_id != int(expected_hw_config_id):
            mismatches.append(f"hw_config_id=0x{self.hw_config_id:08x} != 0x{int(expected_hw_config_id):08x}")
        if mismatches:
            _fail(epc.EPC_ERR_HW_MISMATCH, "Hardware fingerprint mismatch: " + "; ".join(mismatches))


@dataclass(frozen=True)
class EpIoDesc:
    io_index: int
    paired_io_index: int
    direction: int
    litenpu_dtype: int
    onnx_elem_type: int
    rank: int
    layout: int
    flags: int
    dims: tuple[int, ...]
    name: str


@dataclass(frozen=True)
class EpOutMapEntry:
    out_idx: int
    mode: int
    axis: int
    slice_offset: int
    slice_length: int


@dataclass(frozen=True)
class EpVariantEntry:
    variant_index: int
    role: int
    shard_index: int
    shard_count: int
    m_val: int
    flags: int
    blob_index: int
    pkg_crc32: int
    pkg_byte_offset: int
    pkg_byte_length: int
    pkg_sha256: bytes
    required_features_lo: int
    sidecar_path: str
    pkg_bytes: bytes | None = None


@dataclass(frozen=True)
class EpVariantTable:
    num_shards: int
    num_m_tiers: int
    parallel_mode: int
    fallback_policy: int
    strip_batch_enable: int
    batch_split_max_chunk: int
    out_map: tuple[EpOutMapEntry, ...]
    shard_in_offsets: tuple[int, ...]
    shard_in_indices: tuple[int, ...]
    shard_out_offsets: tuple[int, ...]
    variants: tuple[EpVariantEntry, ...]


@dataclass(frozen=True)
class EpV6PkgBlob:
    blob_index: int
    pkg_crc32: int
    pkg_byte_length: int
    pkg_sha256: bytes
    pkg_bytes: bytes


@dataclass(frozen=True)
class EpWrapperOutBias:
    output_index: int
    bias_order: int
    elem_dtype: int
    elem_count: int
    data_bytes: bytes
    name: str


@dataclass(frozen=True)
class EpWrapperFusion:
    fusion_version: int
    num_outputs: int
    in_cast: int
    out_cast: int
    in_norm_mode: int
    out_denorm_mode: int
    flags: int
    in_norm_eps: float
    in_scale: float | None
    out_scale: float | None
    in_bias_name: str
    in_bias_data: bytes
    in_bias_elem_count: int
    out_scales: tuple[float, ...]
    out_casts: tuple[int, ...]
    out_bias_order: tuple[int, ...]
    out_biases: tuple[EpWrapperOutBias, ...]


@dataclass(frozen=True)
class EpPartitionMeta:
    max_size: int
    partition_name: str
    onnx_model_filename: str
    ep_sdk_version: str
    notes: str
    flags: int


@dataclass(frozen=True)
class EpContextPayload:
    format_version: int
    flags: int
    total_bytes: int
    body_bytes: int
    payload_crc32: int
    tlv_count: int
    variant_count: int
    io_count: int
    blob_count: int
    hw_config_id: int
    required_features: int
    payload_sha256: bytes
    header_crc32: int
    hw_fingerprint: EpHwFingerprint
    ios: tuple[EpIoDesc, ...]
    variant_table: EpVariantTable
    blobs: tuple[EpV6PkgBlob, ...]
    wrapper_fusion: EpWrapperFusion | None
    partition_meta: EpPartitionMeta | None


# TLV Packing Helpers ------------------------------------------------------------------------------

def _pack_tlv(tag: int, flags: int, version: int, value: bytes) -> bytes:
    if (flags & ~epc.EPC_TLV_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"Invalid TLV flags 0x{flags:x}.")
    val_len = len(value)
    pad_len = _align8(val_len) - val_len
    hdr = struct.pack(epc.EPC_TLV_HEADER_STRUCT_FMT, int(tag), int(flags), int(version), int(val_len))
    return hdr + value + (b"\x00" * pad_len)


def _pack_hw_fingerprint_tlv(fp: EpHwFingerprint) -> bytes:
    fp.validate_self()
    arch_raw = _validate_utf8_field(
        fp.hw_arch_str,
        field_name="hw_arch_str",
        max_bytes=epc.EPC_MAX_STRING_BYTES,
        err_code=epc.EPC_ERR_BAD_HW_FINGERPRINT,
    )
    req_lo = int(fp.required_features) & 0xFFFFFFFF
    req_hi = (int(fp.required_features) >> 32) & 0xFFFFFFFF
    hdr = struct.pack(
        epc.EPC_HW_FINGERPRINT_HEADER_STRUCT_FMT,
        int(fp.hw_config_id),
        int(fp.hw_abi_version),
        int(fp.pkg_abi_version),
        int(fp.tile_m),
        int(fp.tile_n),
        int(fp.tile_k),
        int(fp.simd_k),
        int(fp.lanes_n),
        int(fp.dma_bus_width),
        int(fp.num_engines),
        int(fp.onchip_arena_bytes),
        req_lo,
        req_hi,
        int(fp.dtype_mask),
        len(arch_raw),
        0,
    )
    return _pack_tlv(
        epc.EPC_TLV_TAG_HW_FINGERPRINT,
        epc.EPC_TLV_FLAG_REQUIRED,
        epc.EPC_TLV_VERSION_HW_FINGERPRINT,
        hdr + arch_raw,
    )


def _validate_io_descs(ios: Sequence[EpIoDesc]) -> bool:
    """Validate IO descriptors and return True when any `STATE_INOUT` entry is present."""
    io_count = len(ios)
    if io_count < 1:
        _fail(epc.EPC_ERR_BAD_IO_DESC, "At least one IO descriptor is required.")
    if io_count > epc.EPC_MAX_IOS:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"io_count={io_count} exceeds EPC_MAX_IOS ({epc.EPC_MAX_IOS}).")

    has_state = False
    for idx, io in enumerate(ios):
        if int(io.io_index) != idx:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO entry {idx} has mismatched io_index={io.io_index}.")
        if int(io.direction) not in _VALID_IO_DIRS:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid direction={io.direction}.")
        if int(io.litenpu_dtype) not in _VALID_DTYPE_CODES:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid litenpu_dtype={io.litenpu_dtype}.")
        if int(io.onnx_elem_type) < 0 or int(io.onnx_elem_type) > 0xFF:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid onnx_elem_type={io.onnx_elem_type}.")
        if int(io.layout) not in _VALID_IO_LAYOUTS:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid layout={io.layout}.")
        if (int(io.flags) & ~epc.EPC_IO_FLAG_ALL_MASK) != 0:
            _fail(epc.EPC_ERR_BAD_FLAGS, f"IO[{idx}] invalid flags=0x{int(io.flags):x}.")
        if (
            (int(io.flags) & epc.EPC_IO_FLAG_STATE_INPUT) != 0
            and (int(io.flags) & epc.EPC_IO_FLAG_STATE_OUTPUT) != 0
        ):
            _fail(
                epc.EPC_ERR_BAD_IO_DESC,
                f"IO[{idx}] must not set both STATE_INPUT and STATE_OUTPUT simultaneously.",
            )
        rank = int(io.rank)
        if rank < 0 or rank > epc.EPC_MAX_TENSOR_DIMS:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid rank={rank} (max {epc.EPC_MAX_TENSOR_DIMS}).")
        dims = tuple(int(d) for d in io.dims)
        if len(dims) > epc.EPC_MAX_TENSOR_DIMS:
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] has {len(dims)} dims > {epc.EPC_MAX_TENSOR_DIMS}.")
        padded_dims = dims + (0,) * (epc.EPC_MAX_TENSOR_DIMS - len(dims))
        for d in padded_dims[:rank]:
            if d < -1:
                _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] has invalid dim value {d} (< -1).")
        for d in padded_dims[rank:]:
            if d != 0:
                _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] has non-zero unused dim tail {d}.")
        _validate_utf8_field(
            io.name,
            field_name=f"io[{idx}].name",
            max_bytes=epc.EPC_MAX_NAME_BYTES,
            err_code=epc.EPC_ERR_BAD_IO_DESC,
        )
        paired = int(io.paired_io_index)
        if int(io.direction) == epc.EPC_IO_DIR_STATE_INOUT:
            has_state = True
            if paired != epc.EPC_INDEX_NONE_U16:
                if paired >= io_count or paired == idx:
                    _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] invalid paired_io_index={paired}.")
                other = ios[paired]
                if int(other.direction) != epc.EPC_IO_DIR_STATE_INOUT or int(other.paired_io_index) != idx:
                    _fail(epc.EPC_ERR_BAD_IO_DESC, f"IO[{idx}] STATE_INOUT pairing is not symmetric with IO[{paired}].")
                st_self = int(io.flags) & (epc.EPC_IO_FLAG_STATE_INPUT | epc.EPC_IO_FLAG_STATE_OUTPUT)
                st_other = int(other.flags) & (epc.EPC_IO_FLAG_STATE_INPUT | epc.EPC_IO_FLAG_STATE_OUTPUT)
                if {st_self, st_other} != {epc.EPC_IO_FLAG_STATE_INPUT, epc.EPC_IO_FLAG_STATE_OUTPUT}:
                    _fail(
                        epc.EPC_ERR_BAD_IO_DESC,
                        f"IO[{idx}] and IO[{paired}] paired STATE_INOUT flags must be STATE_INPUT/STATE_OUTPUT.",
                    )
        else:
            if paired != epc.EPC_INDEX_NONE_U16:
                _fail(epc.EPC_ERR_BAD_IO_DESC, f"Non-state IO[{idx}] must have paired_io_index=EPC_INDEX_NONE_U16.")
            if (int(io.flags) & (epc.EPC_IO_FLAG_STATE_INPUT | epc.EPC_IO_FLAG_STATE_OUTPUT)) != 0:
                _fail(epc.EPC_ERR_BAD_IO_DESC, f"Non-state IO[{idx}] must not set STATE_INPUT/STATE_OUTPUT flags.")
    return has_state


def _pack_io_desc_tlv(ios: Sequence[EpIoDesc]) -> bytes:
    _validate_io_descs(ios)
    buf = bytearray(struct.pack(epc.EPC_IO_DESC_HEADER_STRUCT_FMT, len(ios), 0, 0))
    for io in ios:
        name_raw = io.name.encode("utf-8")
        dims6 = tuple(int(d) for d in io.dims) + (0,) * (epc.EPC_MAX_TENSOR_DIMS - len(io.dims))
        buf.extend(
            struct.pack(
                epc.EPC_IO_DESC_ENTRY_STRUCT_FMT,
                int(io.io_index),
                int(io.paired_io_index),
                int(io.direction),
                int(io.litenpu_dtype),
                int(io.onnx_elem_type),
                int(io.rank),
                int(io.layout),
                int(io.flags),
                len(name_raw),
                0,
                *dims6,
            )
        )
        buf.extend(name_raw)
    return _pack_tlv(
        epc.EPC_TLV_TAG_IO_DESC,
        epc.EPC_TLV_FLAG_REQUIRED,
        epc.EPC_TLV_VERSION_IO_DESC,
        bytes(buf),
    )


def _validate_variant_table(
    vt: EpVariantTable,
    *,
    embed_blobs: bool,
    blob_count: int,
    blobs_by_index: Mapping[int, EpV6PkgBlob] | None = None,
) -> tuple[bool, bool]:
    """Validate variant table and return `(has_mtier, is_sharded)`."""
    vcnt = len(vt.variants)
    if vcnt < 1:
        _fail(epc.EPC_ERR_BAD_VARIANT, "Variant table must contain at least one variant.")
    if vcnt > epc.EPC_MAX_VARIANTS:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"variant_count={vcnt} exceeds EPC_MAX_VARIANTS ({epc.EPC_MAX_VARIANTS}).")
    if vt.num_shards < 1 or vt.num_shards > epc.EPC_MAX_SHARDS:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"num_shards={vt.num_shards} out of range [1, {epc.EPC_MAX_SHARDS}].")
    if vt.num_m_tiers < 0 or vt.num_m_tiers > epc.EPC_MAX_M_TIERS:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"num_m_tiers={vt.num_m_tiers} exceeds EPC_MAX_M_TIERS ({epc.EPC_MAX_M_TIERS}).")
    if len(vt.out_map) > epc.EPC_MAX_OUT_MAP_ENTRIES:
        _fail(
            epc.EPC_ERR_LIMIT_EXCEEDED,
            f"out_map_count={len(vt.out_map)} exceeds EPC_MAX_OUT_MAP_ENTRIES ({epc.EPC_MAX_OUT_MAP_ENTRIES}).",
        )
    if vt.parallel_mode not in _VALID_PARALLEL_MODES:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Invalid parallel_mode={vt.parallel_mode}.")
    if vt.fallback_policy not in _VALID_FALLBACK_POLICIES:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Invalid fallback_policy={vt.fallback_policy}.")
    if vt.strip_batch_enable not in (0, 1):
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Invalid strip_batch_enable={vt.strip_batch_enable}.")

    is_sharded = vt.num_shards > 1
    if is_sharded:
        if len(vt.shard_in_offsets) != vt.num_shards + 1 or len(vt.shard_out_offsets) != vt.num_shards + 1:
            _fail(epc.EPC_ERR_BAD_VARIANT, "Sharded variant table requires num_shards+1 in/out offset entries.")
        if vt.shard_in_offsets[0] != 0 or vt.shard_out_offsets[0] != 0:
            _fail(epc.EPC_ERR_BAD_VARIANT, "shard_in_offsets[0] and shard_out_offsets[0] must be 0.")
        if vt.shard_in_offsets[-1] != len(vt.shard_in_indices):
            _fail(epc.EPC_ERR_BAD_VARIANT, "shard_in_offsets[-1] != len(shard_in_indices).")
        if vt.shard_out_offsets[-1] != len(vt.out_map):
            _fail(epc.EPC_ERR_BAD_VARIANT, "shard_out_offsets[-1] != len(out_map).")
        for a, b in zip(vt.shard_in_offsets, vt.shard_in_offsets[1:]):
            if b < a:
                _fail(epc.EPC_ERR_BAD_VARIANT, "shard_in_offsets must be non-decreasing.")
        for a, b in zip(vt.shard_out_offsets, vt.shard_out_offsets[1:]):
            if b < a:
                _fail(epc.EPC_ERR_BAD_VARIANT, "shard_out_offsets must be non-decreasing.")
    else:
        if vt.out_map or vt.shard_in_offsets or vt.shard_in_indices or vt.shard_out_offsets:
            _fail(epc.EPC_ERR_BAD_VARIANT, "Non-sharded variant table must have empty shard maps.")

    for om_idx, om in enumerate(vt.out_map):
        if om.mode not in _VALID_OUT_MAP_MODES:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"out_map[{om_idx}] invalid mode={om.mode}.")
        if om.mode == epc.EPC_OUT_MAP_MODE_SLICE_AXIS:
            ax_u32 = int(om.axis) & 0xFFFFFFFF
            ax_i32 = ax_u32 - 0x100000000 if ax_u32 >= 0x80000000 else ax_u32
            if not (0 <= ax_i32 < epc.EPC_MAX_TENSOR_DIMS or -epc.EPC_MAX_TENSOR_DIMS <= ax_i32 < 0):
                _fail(epc.EPC_ERR_BAD_VARIANT, f"out_map[{om_idx}] invalid slice axis={ax_i32}.")
            if om.slice_length <= 0:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"out_map[{om_idx}] SLICE_AXIS requires slice_length > 0.")

    seen_shards: set[int] = set()
    tier_m_by_shard: dict[int, list[int]] = {}
    has_tier_role = False

    for idx, v in enumerate(vt.variants):
        if int(v.variant_index) != idx:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] has mismatched variant_index={v.variant_index}.")
        if int(v.role) not in _VALID_VARIANT_ROLES:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] invalid role={v.role}.")
        if int(v.shard_count) != vt.num_shards:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] shard_count={v.shard_count} != num_shards={vt.num_shards}.")
        if int(v.shard_index) < 0 or int(v.shard_index) >= vt.num_shards:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] shard_index={v.shard_index} out of range.")
        seen_shards.add(int(v.shard_index))
        if (int(v.flags) & ~epc.EPC_VARIANT_FLAG_ALL_MASK) != 0:
            _fail(epc.EPC_ERR_BAD_FLAGS, f"variant[{idx}] invalid flags=0x{int(v.flags):x}.")
        is_emb = bool(int(v.flags) & epc.EPC_VARIANT_FLAG_EMBEDDED)
        is_ext = bool(int(v.flags) & epc.EPC_VARIANT_FLAG_EXTERNAL)
        if is_emb == is_ext:
            _fail(epc.EPC_ERR_BAD_FLAGS, f"variant[{idx}] must set exactly one of EMBEDDED or EXTERNAL.")
        if is_emb != embed_blobs:
            _fail(epc.EPC_ERR_BAD_FLAGS, f"variant[{idx}] storage flag disagrees with envelope storage mode.")
        if int(v.pkg_byte_length) < epc.EPC_MIN_V6_PKG_BYTES:
            _fail(
                epc.EPC_ERR_BAD_VARIANT,
                f"variant[{idx}] pkg_byte_length={v.pkg_byte_length} < {epc.EPC_MIN_V6_PKG_BYTES}.",
            )
        if len(v.pkg_sha256) != epc.EPC_SHA256_BYTES:
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] pkg_sha256 length must be {epc.EPC_SHA256_BYTES}.")

        if embed_blobs:
            if v.sidecar_path:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"Embedded variant[{idx}] must not carry sidecar_path.")
            if int(v.blob_index) >= blob_count:
                _fail(
                    epc.EPC_ERR_BAD_VARIANT,
                    f"Embedded variant[{idx}] blob_index={v.blob_index} >= blob_count={blob_count}.",
                )
            if blobs_by_index is not None:
                blob = blobs_by_index.get(int(v.blob_index))
                if blob is None:
                    _fail(epc.EPC_ERR_BAD_BLOB, f"Missing V6_PKG_BLOB for blob_index={v.blob_index}.")
                if int(v.pkg_byte_offset) != 0:
                    _fail(epc.EPC_ERR_BAD_VARIANT, f"Embedded variant[{idx}] pkg_byte_offset must be 0.")
                if int(v.pkg_byte_length) != int(blob.pkg_byte_length):
                    _fail(
                        epc.EPC_ERR_BAD_BLOB,
                        f"variant[{idx}] pkg_byte_length={v.pkg_byte_length} != blob length={blob.pkg_byte_length}.",
                    )
                if int(v.pkg_crc32) != int(blob.pkg_crc32):
                    _fail(
                        epc.EPC_ERR_BAD_BLOB,
                        f"variant[{idx}] pkg_crc32=0x{v.pkg_crc32:08x} != blob crc32=0x{blob.pkg_crc32:08x}.",
                    )
                if v.pkg_sha256 != blob.pkg_sha256:
                    _fail(epc.EPC_ERR_BAD_BLOB, f"variant[{idx}] pkg_sha256 disagrees with blob[{v.blob_index}].")
        else:
            if int(v.blob_index) != epc.EPC_INDEX_NONE_U16:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"External variant[{idx}] must set blob_index=EPC_INDEX_NONE_U16.")
            if int(v.pkg_byte_offset) != 0:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"External variant[{idx}] pkg_byte_offset must be 0.")
            validate_relative_sidecar_path(v.sidecar_path)

        if int(v.role) == epc.EPC_VARIANT_ROLE_PREFILL_TIER:
            has_tier_role = True
            if int(v.m_val) < 2:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] PREFILL_TIER requires m_val >= 2, got {v.m_val}.")
            tier_m_by_shard.setdefault(int(v.shard_index), []).append(int(v.m_val))

    if len(seen_shards) != vt.num_shards:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Variants cover {len(seen_shards)} shards, expected {vt.num_shards}.")

    has_mtier = vt.num_m_tiers > 0 or has_tier_role
    if has_mtier:
        if vt.num_m_tiers < 2 or vt.num_m_tiers > epc.EPC_MAX_M_TIERS:
            _fail(
                epc.EPC_ERR_BAD_VARIANT,
                f"M-tier variant table requires num_m_tiers in [2, {epc.EPC_MAX_M_TIERS}], got {vt.num_m_tiers}.",
            )
        expected_tiers = vt.num_m_tiers - 1
        for s_idx in range(vt.num_shards):
            ms = tier_m_by_shard.get(s_idx, [])
            if len(ms) != expected_tiers:
                _fail(
                    epc.EPC_ERR_BAD_VARIANT,
                    f"Shard {s_idx} has {len(ms)} PREFILL_TIER variants, expected {expected_tiers}.",
                )
            for a, b in zip(ms, ms[1:]):
                if a >= b:
                    _fail(epc.EPC_ERR_BAD_VARIANT, f"Shard {s_idx} PREFILL_TIER m_vals must be strictly ascending: {ms}.")
    return has_mtier, is_sharded


def _pack_variant_table_tlv(vt: EpVariantTable, *, embed_blobs: bool, blob_count: int) -> bytes:
    _validate_variant_table(vt, embed_blobs=embed_blobs, blob_count=blob_count)
    buf = bytearray(
        struct.pack(
            epc.EPC_VARIANT_TABLE_HEADER_STRUCT_FMT,
            len(vt.variants),
            int(vt.num_shards),
            int(vt.num_m_tiers),
            len(vt.out_map),
            int(vt.parallel_mode),
            int(vt.fallback_policy),
            int(vt.strip_batch_enable),
            0,
            int(vt.batch_split_max_chunk),
            len(vt.shard_in_offsets),
            len(vt.shard_in_indices),
            len(vt.shard_out_offsets),
            0,
        )
    )
    for om in vt.out_map:
        buf.extend(
            struct.pack(
                epc.EPC_OUT_MAP_ENTRY_STRUCT_FMT,
                int(om.out_idx),
                int(om.mode),
                int(om.axis) & 0xFFFFFFFF,
                int(om.slice_offset),
                int(om.slice_length),
            )
        )
    for val in vt.shard_in_offsets:
        buf.extend(struct.pack("<I", int(val)))
    for val in vt.shard_in_indices:
        buf.extend(struct.pack("<I", int(val)))
    for val in vt.shard_out_offsets:
        buf.extend(struct.pack("<I", int(val)))
    for v in vt.variants:
        sp_raw = v.sidecar_path.encode("utf-8") if v.sidecar_path else b""
        buf.extend(
            struct.pack(
                epc.EPC_VARIANT_ENTRY_STRUCT_FMT,
                int(v.variant_index),
                int(v.role),
                int(v.shard_index),
                int(v.shard_count),
                int(v.m_val),
                int(v.flags),
                int(v.blob_index),
                len(sp_raw),
                int(v.pkg_crc32),
                int(v.pkg_byte_offset),
                int(v.pkg_byte_length),
                bytes(v.pkg_sha256),
                int(v.required_features_lo),
                0,
            )
        )
        buf.extend(sp_raw)
    return _pack_tlv(
        epc.EPC_TLV_TAG_VARIANT_TABLE,
        epc.EPC_TLV_FLAG_REQUIRED,
        epc.EPC_TLV_VERSION_VARIANT_TABLE,
        bytes(buf),
    )


def _pack_v6_pkg_blob_tlv(blob: EpV6PkgBlob) -> bytes:
    _check_v6_pkg_header_bytes(blob.pkg_bytes, context=f"blob[{blob.blob_index}]", err_code=epc.EPC_ERR_BAD_BLOB)
    if len(blob.pkg_bytes) != int(blob.pkg_byte_length):
        _fail(epc.EPC_ERR_BAD_BLOB, f"blob[{blob.blob_index}] length mismatch.")
    hdr = struct.pack(
        epc.EPC_V6_PKG_BLOB_HEADER_STRUCT_FMT,
        int(blob.blob_index),
        0,
        int(blob.pkg_crc32),
        int(blob.pkg_byte_length),
        bytes(blob.pkg_sha256),
    )
    return _pack_tlv(
        epc.EPC_TLV_TAG_V6_PKG_BLOB,
        epc.EPC_TLV_FLAG_REQUIRED,
        epc.EPC_TLV_VERSION_V6_PKG_BLOB,
        hdr + blob.pkg_bytes,
    )


def _validate_wrapper_fusion(wf: EpWrapperFusion) -> None:
    if int(wf.fusion_version) != epc.EPC_WRAPPER_FUSION_VERSION:
        _fail(
            epc.EPC_ERR_BAD_WRAPPER_FUSION,
            f"Unsupported wrapper_fusion_version={wf.fusion_version} (expected {epc.EPC_WRAPPER_FUSION_VERSION}).",
        )
    num_outs = int(wf.num_outputs)
    if num_outs < 1 or num_outs > epc.EPC_MAX_IOS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"wrapper_fusion num_outputs={num_outs} out of range.")
    if int(wf.in_cast) not in _VALID_WRAPPER_SINGLE_CASTS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Unsupported wrapper_in_cast={wf.in_cast}.")
    if int(wf.out_cast) not in _VALID_WRAPPER_CASTS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Unsupported wrapper_out_cast={wf.out_cast}.")
    if int(wf.in_norm_mode) not in _VALID_WRAPPER_IN_NORMS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Unsupported wrapper_in_norm_mode={wf.in_norm_mode}.")
    if int(wf.out_denorm_mode) not in _VALID_WRAPPER_OUT_DENORMS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Unsupported wrapper_out_denorm_mode={wf.out_denorm_mode}.")
    if int(wf.in_norm_mode) != int(wf.out_denorm_mode):
        _fail(
            epc.EPC_ERR_BAD_WRAPPER_FUSION,
            f"wrapper_out_denorm_mode={wf.out_denorm_mode} must equal wrapper_in_norm_mode={wf.in_norm_mode}.",
        )
    if (int(wf.flags) & ~epc.EPC_WRAPPER_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"Invalid wrapper_fusion flags=0x{int(wf.flags):x}.")
    if int(wf.in_norm_mode) == epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT:
        _f32_to_bits(wf.in_norm_eps, field_name="wrapper_in_norm_eps", positive=True)
    elif wf.in_norm_eps != 0.0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_in_norm_eps must be 0 when in_norm_mode==0.")

    has_in_scale = bool(int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE)
    if has_in_scale:
        if wf.in_scale is None:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "HAS_IN_SCALE set without in_scale.")
        _f32_to_bits(wf.in_scale, field_name="wrapper_in_scale")
    elif wf.in_scale is not None:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "in_scale set without HAS_IN_SCALE flag.")

    has_in_bias = bool(int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS)
    if has_in_bias:
        if wf.in_bias_elem_count < 1 or wf.in_bias_elem_count > epc.EPC_MAX_WRAPPER_BIAS_ELEMS:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Invalid in_bias_elem_count={wf.in_bias_elem_count}.")
        if len(wf.in_bias_data) != wf.in_bias_elem_count * 4:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "in_bias_data byte length != in_bias_elem_count * 4.")
        _validate_utf8_field(
            wf.in_bias_name,
            field_name="wrapper_in_bias_init",
            max_bytes=epc.EPC_MAX_NAME_BYTES,
            err_code=epc.EPC_ERR_BAD_WRAPPER_FUSION,
        )
        in_arr = np.frombuffer(wf.in_bias_data, dtype="<f4")
        if not bool(np.isfinite(in_arr).all()):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_in_bias_tensor contains non-finite values.")
    else:
        if wf.in_bias_elem_count != 0 or wf.in_bias_data or wf.in_bias_name:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "in_bias fields must be empty when HAS_IN_BIAS is unset.")

    has_out_scales = bool(int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES)
    if has_out_scales:
        if len(wf.out_scales) != num_outs:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"len(out_scales)={len(wf.out_scales)} != num_outputs={num_outs}.")
        for j, sc in enumerate(wf.out_scales):
            _f32_to_bits(sc, field_name=f"wrapper_out_scales[{j}]")
        if wf.out_scale is not None:
            _f32_to_bits(wf.out_scale, field_name="wrapper_out_scale")
    elif wf.out_scales:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_scales must be empty when HAS_OUT_SCALES is unset.")

    has_out_casts = bool(int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS)
    eff_out_casts: list[int]
    if has_out_casts:
        if len(wf.out_casts) != num_outs:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"len(out_casts)={len(wf.out_casts)} != num_outputs={num_outs}.")
        for j, oc in enumerate(wf.out_casts):
            if int(oc) not in _VALID_WRAPPER_SINGLE_CASTS:
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"wrapper_out_casts[{j}]={oc} invalid.")
        eff_out_casts = [int(c) for c in wf.out_casts]
        if int(wf.out_cast) == epc.EPC_WRAPPER_CAST_MIXED:
            if len(set(eff_out_casts)) <= 1:
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_out_cast=MIXED requires distinct per-output casts.")
        elif any(c != int(wf.out_cast) for c in eff_out_casts):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_out_cast disagrees with wrapper_out_casts.")
    else:
        if int(wf.out_cast) == epc.EPC_WRAPPER_CAST_MIXED:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_out_cast=MIXED requires HAS_OUT_CASTS.")
        if wf.out_casts:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_casts must be empty when HAS_OUT_CASTS is unset.")
        eff_out_casts = [int(wf.out_cast)] * num_outs

    has_out_bias = bool(int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS)
    if has_out_bias:
        if len(wf.out_bias_order) != num_outs:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "len(out_bias_order) != num_outputs.")
        expected_nonzero: list[int] = []
        for j, bo in enumerate(wf.out_bias_order):
            if int(bo) not in _VALID_WRAPPER_BIAS_ORDERS:
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"Invalid out_bias_order[{j}]={bo}.")
            if int(bo) == epc.EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE and eff_out_casts[j] == epc.EPC_WRAPPER_CAST_NONE:
                _fail(
                    epc.EPC_ERR_BAD_WRAPPER_FUSION,
                    f"out_bias_order[{j}]=AFTER_CAST_NATIVE is illegal when output {j} has no cast.",
                )
            if int(bo) != epc.EPC_WRAPPER_OUT_BIAS_ORDER_NONE:
                expected_nonzero.append(j)
        if not expected_nonzero or len(wf.out_biases) != len(expected_nonzero):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_biases count mismatches nonzero out_bias_order entries.")
        for exp_j, ob in zip(expected_nonzero, wf.out_biases):
            if int(ob.output_index) != exp_j:
                _fail(
                    epc.EPC_ERR_BAD_WRAPPER_FUSION,
                    f"out_biases output_index={ob.output_index} != expected {exp_j}.",
                )
            if int(ob.bias_order) != int(wf.out_bias_order[exp_j]):
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"out_biases[{exp_j}] bias_order mismatch.")
            if ob.elem_count < 1 or ob.elem_count > epc.EPC_MAX_WRAPPER_BIAS_ELEMS:
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"out_biases[{exp_j}] elem_count={ob.elem_count} out of range.")
            if int(ob.bias_order) == epc.EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32:
                exp_dt, elem_sz = epc.EPC_ONNX_DTYPE_FLOAT, 4
                np_dt = "<f4"
            else:
                exp_dt, elem_sz = epc.EPC_ONNX_DTYPE_FLOAT16, 2
                np_dt = "<f2"
            if int(ob.elem_dtype) != exp_dt:
                _fail(
                    epc.EPC_ERR_BAD_WRAPPER_FUSION,
                    f"out_biases[{exp_j}] elem_dtype={ob.elem_dtype} != expected {exp_dt}.",
                )
            if len(ob.data_bytes) != ob.elem_count * elem_sz:
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"out_biases[{exp_j}] data_bytes length mismatch.")
            _validate_utf8_field(
                ob.name,
                field_name=f"wrapper_out_bias_{exp_j}_init",
                max_bytes=epc.EPC_MAX_NAME_BYTES,
                err_code=epc.EPC_ERR_BAD_WRAPPER_FUSION,
            )
            arr = np.frombuffer(ob.data_bytes, dtype=np_dt).astype(np.float32)
            if not bool(np.isfinite(arr).all()):
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"out_biases[{exp_j}] contains non-finite values.")
    else:
        if wf.out_bias_order or wf.out_biases:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_bias fields must be empty when HAS_OUT_BIAS is unset.")


def _pack_wrapper_fusion_tlv(wf: EpWrapperFusion) -> bytes:
    _validate_wrapper_fusion(wf)
    eps_bits = (
        _f32_to_bits(wf.in_norm_eps, field_name="wrapper_in_norm_eps", positive=True)
        if int(wf.in_norm_mode) == epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT
        else 0
    )
    in_sc_bits = (
        _f32_to_bits(wf.in_scale, field_name="wrapper_in_scale")
        if (int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE) and wf.in_scale is not None
        else 0
    )
    out_sc_bits = (
        _f32_to_bits(wf.out_scale, field_name="wrapper_out_scale")
        if (int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES) and wf.out_scale is not None
        else 0
    )
    in_bias_name_raw = wf.in_bias_name.encode("utf-8") if (int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS) else b""
    buf = bytearray(
        struct.pack(
            epc.EPC_WRAPPER_FUSION_HEADER_STRUCT_FMT,
            int(wf.fusion_version),
            int(wf.num_outputs),
            int(wf.in_cast),
            int(wf.out_cast),
            int(wf.in_norm_mode),
            int(wf.out_denorm_mode),
            int(wf.flags),
            eps_bits,
            in_sc_bits,
            out_sc_bits,
            int(wf.in_bias_elem_count),
            len(in_bias_name_raw),
            len(wf.out_biases),
            0,
            0,
        )
    )
    if int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS:
        buf.extend(in_bias_name_raw)
        buf.extend(wf.in_bias_data)
    if int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES:
        for j, sc in enumerate(wf.out_scales):
            buf.extend(struct.pack("<I", _f32_to_bits(sc, field_name=f"wrapper_out_scales[{j}]")))
    if int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS:
        for oc in wf.out_casts:
            buf.extend(struct.pack("<h", int(oc)))
    if int(wf.flags) & epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS:
        for bo in wf.out_bias_order:
            buf.extend(struct.pack("<B", int(bo)))
        for ob in wf.out_biases:
            ob_name_raw = ob.name.encode("utf-8")
            buf.extend(
                struct.pack(
                    epc.EPC_WRAPPER_OUT_BIAS_HEADER_STRUCT_FMT,
                    int(ob.output_index),
                    int(ob.bias_order),
                    int(ob.elem_dtype),
                    int(ob.elem_count),
                    len(ob.data_bytes),
                    len(ob_name_raw),
                    0,
                )
            )
            buf.extend(ob_name_raw)
            buf.extend(ob.data_bytes)
    return _pack_tlv(
        epc.EPC_TLV_TAG_WRAPPER_FUSION,
        epc.EPC_TLV_FLAG_REQUIRED,
        epc.EPC_TLV_VERSION_WRAPPER_FUSION,
        bytes(buf),
    )


def _pack_partition_meta_tlv(pm: EpPartitionMeta) -> bytes:
    if (int(pm.flags) & ~epc.EPC_PART_META_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"Invalid partition_meta flags=0x{int(pm.flags):x}.")
    if int(pm.max_size) < 0:
        _fail(epc.EPC_ERR_BAD_ATTR, f"partition_meta max_size must be >= 0, got {pm.max_size}.")
    if not (int(pm.flags) & epc.EPC_PART_META_FLAG_HAS_MAX_SIZE) and int(pm.max_size) != 0:
        _fail(epc.EPC_ERR_BAD_ATTR, "partition_meta max_size must be 0 when HAS_MAX_SIZE is unset.")
    pname_raw = _validate_utf8_field(
        pm.partition_name,
        field_name="partition_name",
        max_bytes=epc.EPC_MAX_STRING_BYTES,
        err_code=epc.EPC_ERR_BAD_ATTR,
    )
    mfile_raw = _validate_utf8_field(
        pm.onnx_model_filename,
        field_name="onnx_model_filename",
        max_bytes=epc.EPC_MAX_REL_PATH_BYTES,
        err_code=epc.EPC_ERR_INVALID_PATH,
        reject_abs_path=True,
    )
    sdk_raw = _validate_utf8_field(
        pm.ep_sdk_version,
        field_name="ep_sdk_version",
        max_bytes=epc.EPC_MAX_STRING_BYTES,
        err_code=epc.EPC_ERR_BAD_ATTR,
    )
    notes_raw = _validate_utf8_field(
        pm.notes,
        field_name="notes",
        max_bytes=epc.EPC_MAX_NOTES_BYTES,
        err_code=epc.EPC_ERR_BAD_ATTR,
    )
    hdr = struct.pack(
        epc.EPC_PARTITION_META_HEADER_STRUCT_FMT,
        int(pm.max_size),
        len(pname_raw),
        len(mfile_raw),
        len(sdk_raw),
        len(notes_raw),
        int(pm.flags),
        0,
    )
    return _pack_tlv(
        epc.EPC_TLV_TAG_PARTITION_META,
        epc.EPC_TLV_FLAG_OPTIONAL,
        epc.EPC_TLV_VERSION_PARTITION_META,
        hdr + pname_raw + mfile_raw + sdk_raw + notes_raw,
    )


# Canonical Binary Serializer ----------------------------------------------------------------------

def serialize_ep_context_payload(
    *,
    hw_fingerprint: EpHwFingerprint,
    ios: Sequence[EpIoDesc],
    variant_table: EpVariantTable,
    blobs: Sequence[EpV6PkgBlob] = (),
    wrapper_fusion: EpWrapperFusion | None = None,
    partition_meta: EpPartitionMeta | None = None,
    embed_blobs: bool = True,
) -> bytes:
    """Serialize a canonical LiteNPU v1 EPContext binary payload envelope."""
    hw_fingerprint.validate_self()
    has_state = _validate_io_descs(ios)

    blob_list = list(blobs)
    if embed_blobs:
        if not blob_list:
            _fail(epc.EPC_ERR_BAD_BLOB, "Embedded mode requires at least one V6_PKG_BLOB.")
        if len(blob_list) > epc.EPC_MAX_BLOBS:
            _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"blob_count={len(blob_list)} exceeds EPC_MAX_BLOBS ({epc.EPC_MAX_BLOBS}).")
        blobs_by_idx: dict[int, EpV6PkgBlob] = {}
        for idx, b in enumerate(blob_list):
            if int(b.blob_index) != idx:
                _fail(epc.EPC_ERR_BAD_BLOB, f"Blob at position {idx} has mismatched blob_index={b.blob_index}.")
            blobs_by_idx[idx] = b
    else:
        if blob_list:
            _fail(epc.EPC_ERR_BAD_BLOB, "External sidecar mode must not embed V6_PKG_BLOB records.")
        blobs_by_idx = {}

    has_mtier, is_sharded = _validate_variant_table(
        variant_table,
        embed_blobs=embed_blobs,
        blob_count=len(blob_list),
        blobs_by_index=blobs_by_idx if embed_blobs else None,
    )

    tlvs: list[bytes] = [
        _pack_hw_fingerprint_tlv(hw_fingerprint),
        _pack_io_desc_tlv(ios),
        _pack_variant_table_tlv(variant_table, embed_blobs=embed_blobs, blob_count=len(blob_list)),
    ]
    for b in blob_list:
        tlvs.append(_pack_v6_pkg_blob_tlv(b))
    if wrapper_fusion is not None:
        tlvs.append(_pack_wrapper_fusion_tlv(wrapper_fusion))
    if partition_meta is not None:
        tlvs.append(_pack_partition_meta_tlv(partition_meta))

    if len(tlvs) > epc.EPC_MAX_TLV_COUNT:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"tlv_count={len(tlvs)} exceeds EPC_MAX_TLV_COUNT ({epc.EPC_MAX_TLV_COUNT}).")

    body = b"".join(tlvs)
    body_bytes = len(body)
    total_bytes = epc.EPC_HEADER_BYTES + body_bytes
    if total_bytes > epc.EPC_MAX_TOTAL_BYTES:
        _fail(
            epc.EPC_ERR_LIMIT_EXCEEDED,
            f"total_bytes={total_bytes} exceeds EPC_MAX_TOTAL_BYTES ({epc.EPC_MAX_TOTAL_BYTES}).",
        )

    env_flags = epc.EPC_FLAG_HAS_SHA256 | (
        epc.EPC_FLAG_EMBEDDED_BLOBS if embed_blobs else epc.EPC_FLAG_EXTERNAL_SIDECARS
    )
    if wrapper_fusion is not None:
        env_flags |= epc.EPC_FLAG_HAS_WRAPPER_FUSION
    if has_state:
        env_flags |= epc.EPC_FLAG_HAS_STATE_INOUT
    if has_mtier:
        env_flags |= epc.EPC_FLAG_HAS_MTIER
    if is_sharded:
        env_flags |= epc.EPC_FLAG_SHARDED

    payload_crc = int(compute_crc32(body))
    payload_sha = hashlib.sha256(body).digest()
    req_lo = int(hw_fingerprint.required_features) & 0xFFFFFFFF
    req_hi = (int(hw_fingerprint.required_features) >> 32) & 0xFFFFFFFF

    hdr_no_crc = struct.pack(
        epc.EPC_ENVELOPE_HEADER_STRUCT_FMT,
        epc.EPC_MAGIC_BYTES,
        epc.EPC_FORMAT_VERSION,
        epc.EPC_HEADER_BYTES,
        env_flags,
        total_bytes,
        body_bytes,
        payload_crc,
        len(tlvs),
        len(variant_table.variants),
        len(ios),
        len(blob_list),
        int(hw_fingerprint.hw_config_id),
        req_lo,
        req_hi,
        payload_sha,
        0,
        0,
    )[: epc.EPC_HEADER_CRC_COVERED_BYTES]
    hdr_crc = int(compute_crc32(hdr_no_crc))
    header = hdr_no_crc + struct.pack("<I", hdr_crc)
    assert len(header) == epc.EPC_HEADER_BYTES
    return header + body


# Canonical Binary Parser & Strict Validator -------------------------------------------------------

def _parse_hw_fingerprint_tlv(val: bytes) -> EpHwFingerprint:
    if len(val) < epc.EPC_HW_FINGERPRINT_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "TLV_HW_FINGERPRINT truncated.")
    (
        hw_config_id,
        hw_abi_version,
        pkg_abi_version,
        tile_m,
        tile_n,
        tile_k,
        simd_k,
        lanes_n,
        dma_bus_width,
        num_engines,
        onchip_arena_bytes,
        req_lo,
        req_hi,
        dtype_mask,
        arch_len,
        reserved0,
    ) = struct.unpack_from(epc.EPC_HW_FINGERPRINT_HEADER_STRUCT_FMT, val, 0)
    if reserved0 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, f"TLV_HW_FINGERPRINT reserved0={reserved0} != 0.")
    if arch_len > epc.EPC_MAX_STRING_BYTES:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"hw_arch_str_bytes={arch_len} exceeds limit.")
    if epc.EPC_HW_FINGERPRINT_HEADER_BYTES + arch_len != len(val):
        _fail(epc.EPC_ERR_BAD_HW_FINGERPRINT, "TLV_HW_FINGERPRINT exact byte length mismatch.")
    arch_str = _decode_utf8_slice(
        val[epc.EPC_HW_FINGERPRINT_HEADER_BYTES :],
        field_name="hw_arch_str",
        err_code=epc.EPC_ERR_BAD_HW_FINGERPRINT,
    )
    fp = EpHwFingerprint(
        hw_config_id=int(hw_config_id),
        hw_abi_version=int(hw_abi_version),
        pkg_abi_version=int(pkg_abi_version),
        tile_m=int(tile_m),
        tile_n=int(tile_n),
        tile_k=int(tile_k),
        simd_k=int(simd_k),
        lanes_n=int(lanes_n),
        dma_bus_width=int(dma_bus_width),
        num_engines=int(num_engines),
        onchip_arena_bytes=int(onchip_arena_bytes),
        required_features=(int(req_hi) << 32) | int(req_lo),
        dtype_mask=int(dtype_mask),
        hw_arch_str=arch_str,
    )
    fp.validate_self()
    return fp


def _parse_io_desc_tlv(val: bytes, expected_io_count: int) -> tuple[EpIoDesc, ...]:
    if len(val) < epc.EPC_IO_DESC_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_IO_DESC, "TLV_IO_DESC truncated header.")
    io_count, reserved0, reserved1 = struct.unpack_from(epc.EPC_IO_DESC_HEADER_STRUCT_FMT, val, 0)
    if reserved0 != 0 or reserved1 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, "TLV_IO_DESC header reserved fields must be zero.")
    if io_count != expected_io_count:
        _fail(
            epc.EPC_ERR_BAD_IO_DESC,
            f"TLV_IO_DESC io_count={io_count} != envelope header io_count={expected_io_count}.",
        )
    if io_count < 1 or io_count > epc.EPC_MAX_IOS:
        _fail(epc.EPC_ERR_BAD_IO_DESC, f"TLV_IO_DESC io_count={io_count} out of range.")

    off = epc.EPC_IO_DESC_HEADER_BYTES
    entries: list[EpIoDesc] = []
    for idx in range(io_count):
        if off + epc.EPC_IO_DESC_ENTRY_BYTES > len(val):
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"TLV_IO_DESC entry[{idx}] truncated.")
        unpacked = struct.unpack_from(epc.EPC_IO_DESC_ENTRY_STRUCT_FMT, val, off)
        off += epc.EPC_IO_DESC_ENTRY_BYTES
        (
            io_index,
            paired_io_index,
            direction,
            litenpu_dtype,
            onnx_elem_type,
            rank,
            layout,
            flags,
            name_bytes,
            e_reserved0,
            d0,
            d1,
            d2,
            d3,
            d4,
            d5,
        ) = unpacked
        if e_reserved0 != 0:
            _fail(epc.EPC_ERR_RESERVED_NONZERO, f"TLV_IO_DESC entry[{idx}] reserved0 != 0.")
        if name_bytes > epc.EPC_MAX_NAME_BYTES:
            _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"TLV_IO_DESC entry[{idx}] name_bytes={name_bytes} exceeds limit.")
        if off + name_bytes > len(val):
            _fail(epc.EPC_ERR_BAD_IO_DESC, f"TLV_IO_DESC entry[{idx}] name truncated.")
        name = _decode_utf8_slice(
            val[off : off + name_bytes],
            field_name=f"io[{idx}].name",
            err_code=epc.EPC_ERR_BAD_IO_DESC,
        )
        off += name_bytes
        entries.append(
            EpIoDesc(
                io_index=int(io_index),
                paired_io_index=int(paired_io_index),
                direction=int(direction),
                litenpu_dtype=int(litenpu_dtype),
                onnx_elem_type=int(onnx_elem_type),
                rank=int(rank),
                layout=int(layout),
                flags=int(flags),
                dims=(int(d0), int(d1), int(d2), int(d3), int(d4), int(d5)),
                name=name,
            )
        )
    if off != len(val):
        _fail(epc.EPC_ERR_BAD_IO_DESC, f"TLV_IO_DESC has {len(val) - off} trailing byte(s).")
    return tuple(entries)


def _parse_variant_table_tlv(val: bytes, expected_variant_count: int) -> EpVariantTable:
    if len(val) < epc.EPC_VARIANT_TABLE_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_VARIANT, "TLV_VARIANT_TABLE truncated header.")
    (
        variant_count,
        num_shards,
        num_m_tiers,
        out_map_count,
        parallel_mode,
        fallback_policy,
        strip_batch_enable,
        reserved0,
        batch_split_max_chunk,
        in_off_cnt,
        in_idx_cnt,
        out_off_cnt,
        reserved1,
    ) = struct.unpack_from(epc.EPC_VARIANT_TABLE_HEADER_STRUCT_FMT, val, 0)
    if reserved0 != 0 or reserved1 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, "TLV_VARIANT_TABLE reserved fields must be zero.")
    if variant_count != expected_variant_count:
        _fail(
            epc.EPC_ERR_BAD_VARIANT,
            f"TLV_VARIANT_TABLE variant_count={variant_count} != header variant_count={expected_variant_count}.",
        )
    if out_map_count > epc.EPC_MAX_OUT_MAP_ENTRIES:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"out_map_count={out_map_count} exceeds limit.")

    off = epc.EPC_VARIANT_TABLE_HEADER_BYTES
    need_om = out_map_count * epc.EPC_OUT_MAP_ENTRY_BYTES
    if off + need_om > len(val):
        _fail(epc.EPC_ERR_BAD_VARIANT, "TLV_VARIANT_TABLE out_map truncated.")
    out_map: list[EpOutMapEntry] = []
    for _ in range(out_map_count):
        oid, mode, axis, soff, slen = struct.unpack_from(epc.EPC_OUT_MAP_ENTRY_STRUCT_FMT, val, off)
        off += epc.EPC_OUT_MAP_ENTRY_BYTES
        out_map.append(EpOutMapEntry(int(oid), int(mode), int(axis), int(soff), int(slen)))

    def _read_u32_vec(count: int, label: str) -> tuple[int, ...]:
        nonlocal off
        need = count * 4
        if off + need > len(val):
            _fail(epc.EPC_ERR_BAD_VARIANT, f"TLV_VARIANT_TABLE {label} truncated.")
        res = struct.unpack_from(f"<{count}I", val, off) if count else ()
        off += need
        return tuple(int(x) for x in res)

    shard_in_offsets = _read_u32_vec(in_off_cnt, "shard_in_offsets")
    shard_in_indices = _read_u32_vec(in_idx_cnt, "shard_in_indices")
    shard_out_offsets = _read_u32_vec(out_off_cnt, "shard_out_offsets")

    variants: list[EpVariantEntry] = []
    for idx in range(variant_count):
        if off + epc.EPC_VARIANT_ENTRY_BYTES > len(val):
            _fail(epc.EPC_ERR_BAD_VARIANT, f"TLV_VARIANT_TABLE variant[{idx}] truncated.")
        (
            v_index,
            role,
            shard_index,
            shard_count,
            m_val,
            v_flags,
            blob_index,
            sp_bytes,
            pkg_crc32,
            pkg_byte_offset,
            pkg_byte_length,
            pkg_sha256,
            req_feats_lo,
            v_reserved0,
        ) = struct.unpack_from(epc.EPC_VARIANT_ENTRY_STRUCT_FMT, val, off)
        off += epc.EPC_VARIANT_ENTRY_BYTES
        if v_reserved0 != 0:
            _fail(epc.EPC_ERR_RESERVED_NONZERO, f"variant[{idx}] reserved0 != 0.")
        if sp_bytes > epc.EPC_MAX_REL_PATH_BYTES:
            _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"variant[{idx}] sidecar_path_bytes={sp_bytes} exceeds limit.")
        if off + sp_bytes > len(val):
            _fail(epc.EPC_ERR_BAD_VARIANT, f"variant[{idx}] sidecar_path truncated.")
        sidecar_path = ""
        if sp_bytes > 0:
            sidecar_path = _decode_utf8_slice(
                val[off : off + sp_bytes],
                field_name=f"variant[{idx}].sidecar_path",
                err_code=epc.EPC_ERR_INVALID_PATH,
            )
            off += sp_bytes
        variants.append(
            EpVariantEntry(
                variant_index=int(v_index),
                role=int(role),
                shard_index=int(shard_index),
                shard_count=int(shard_count),
                m_val=int(m_val),
                flags=int(v_flags),
                blob_index=int(blob_index),
                pkg_crc32=int(pkg_crc32),
                pkg_byte_offset=int(pkg_byte_offset),
                pkg_byte_length=int(pkg_byte_length),
                pkg_sha256=bytes(pkg_sha256),
                required_features_lo=int(req_feats_lo),
                sidecar_path=sidecar_path,
            )
        )
    if off != len(val):
        _fail(epc.EPC_ERR_BAD_VARIANT, f"TLV_VARIANT_TABLE has {len(val) - off} trailing byte(s).")
    return EpVariantTable(
        num_shards=int(num_shards),
        num_m_tiers=int(num_m_tiers),
        parallel_mode=int(parallel_mode),
        fallback_policy=int(fallback_policy),
        strip_batch_enable=int(strip_batch_enable),
        batch_split_max_chunk=int(batch_split_max_chunk),
        out_map=tuple(out_map),
        shard_in_offsets=shard_in_offsets,
        shard_in_indices=shard_in_indices,
        shard_out_offsets=shard_out_offsets,
        variants=tuple(variants),
    )


def _parse_v6_pkg_blob_tlv(val: bytes) -> EpV6PkgBlob:
    if len(val) < epc.EPC_V6_PKG_BLOB_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_BLOB, "TLV_V6_PKG_BLOB truncated header.")
    blob_index, reserved0, pkg_crc32, pkg_byte_length, pkg_sha256 = struct.unpack_from(
        epc.EPC_V6_PKG_BLOB_HEADER_STRUCT_FMT, val, 0
    )
    if reserved0 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, f"TLV_V6_PKG_BLOB[{blob_index}] reserved0 != 0.")
    if pkg_byte_length < epc.EPC_MIN_V6_PKG_BYTES:
        _fail(
            epc.EPC_ERR_BAD_BLOB,
            f"TLV_V6_PKG_BLOB[{blob_index}] pkg_byte_length={pkg_byte_length} < {epc.EPC_MIN_V6_PKG_BYTES}.",
        )
    if epc.EPC_V6_PKG_BLOB_HEADER_BYTES + pkg_byte_length != len(val):
        _fail(
            epc.EPC_ERR_BAD_BLOB,
            f"TLV_V6_PKG_BLOB[{blob_index}] length mismatch: header={pkg_byte_length}, actual={len(val) - epc.EPC_V6_PKG_BLOB_HEADER_BYTES}.",
        )
    pkg_bytes = val[epc.EPC_V6_PKG_BLOB_HEADER_BYTES :]
    _check_v6_pkg_header_bytes(pkg_bytes, context=f"TLV_V6_PKG_BLOB[{blob_index}]", err_code=epc.EPC_ERR_BAD_BLOB)
    actual_crc = int(compute_crc32(pkg_bytes))
    if actual_crc != int(pkg_crc32):
        _fail(
            epc.EPC_ERR_BAD_BLOB,
            f"TLV_V6_PKG_BLOB[{blob_index}] CRC32 mismatch: expected 0x{pkg_crc32:08x}, got 0x{actual_crc:08x}.",
        )
    actual_sha = hashlib.sha256(pkg_bytes).digest()
    if actual_sha != bytes(pkg_sha256):
        _fail(epc.EPC_ERR_BAD_BLOB, f"TLV_V6_PKG_BLOB[{blob_index}] SHA-256 mismatch.")
    return EpV6PkgBlob(
        blob_index=int(blob_index),
        pkg_crc32=int(pkg_crc32),
        pkg_byte_length=int(pkg_byte_length),
        pkg_sha256=bytes(pkg_sha256),
        pkg_bytes=bytes(pkg_bytes),
    )


def _parse_wrapper_fusion_tlv(val: bytes) -> EpWrapperFusion:
    if len(val) < epc.EPC_WRAPPER_FUSION_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "TLV_WRAPPER_FUSION truncated header.")
    (
        fusion_version,
        num_outputs,
        in_cast,
        out_cast,
        in_norm_mode,
        out_denorm_mode,
        flags,
        in_norm_eps_bits,
        in_scale_bits,
        out_scale_bits,
        in_bias_elem_count,
        in_bias_name_bytes,
        out_bias_count,
        reserved0,
        reserved1,
    ) = struct.unpack_from(epc.EPC_WRAPPER_FUSION_HEADER_STRUCT_FMT, val, 0)
    if reserved0 != 0 or reserved1 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, "TLV_WRAPPER_FUSION reserved fields must be zero.")
    if (flags & ~epc.EPC_WRAPPER_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"TLV_WRAPPER_FUSION invalid flags=0x{flags:x}.")
    if num_outputs < 1 or num_outputs > epc.EPC_MAX_IOS:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"TLV_WRAPPER_FUSION num_outputs={num_outputs} out of range.")

    in_norm_eps = (
        _bits_to_f32(in_norm_eps_bits, field_name="wrapper_in_norm_eps", positive=True)
        if in_norm_mode == epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT
        else (0.0 if in_norm_eps_bits == 0 else _bits_to_f32(in_norm_eps_bits, field_name="wrapper_in_norm_eps"))
    )
    in_scale = (
        _bits_to_f32(in_scale_bits, field_name="wrapper_in_scale")
        if (flags & epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE)
        else None
    )
    if not (flags & epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE) and in_scale_bits != 0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "in_scale_bits non-zero without HAS_IN_SCALE.")
    out_scale = (
        _bits_to_f32(out_scale_bits, field_name="wrapper_out_scale")
        if ((flags & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES) and out_scale_bits != 0)
        else None
    )
    if not (flags & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES) and out_scale_bits != 0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_scale_bits non-zero without HAS_OUT_SCALES.")

    off = epc.EPC_WRAPPER_FUSION_HEADER_BYTES
    in_bias_name = ""
    in_bias_data = b""
    if flags & epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS:
        if in_bias_elem_count < 1 or in_bias_elem_count > epc.EPC_MAX_WRAPPER_BIAS_ELEMS:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"in_bias_elem_count={in_bias_elem_count} out of range.")
        if in_bias_name_bytes > epc.EPC_MAX_NAME_BYTES:
            _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"in_bias_name_bytes={in_bias_name_bytes} exceeds limit.")
        need = in_bias_name_bytes + in_bias_elem_count * 4
        if off + need > len(val):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "TLV_WRAPPER_FUSION in_bias truncated.")
        in_bias_name = _decode_utf8_slice(
            val[off : off + in_bias_name_bytes],
            field_name="wrapper_in_bias_init",
            err_code=epc.EPC_ERR_BAD_WRAPPER_FUSION,
        )
        off += in_bias_name_bytes
        in_bias_data = val[off : off + in_bias_elem_count * 4]
        off += in_bias_elem_count * 4
    else:
        if in_bias_elem_count != 0 or in_bias_name_bytes != 0:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "in_bias header counts must be 0 without HAS_IN_BIAS.")

    out_scales: tuple[float, ...] = ()
    if flags & epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES:
        need = num_outputs * 4
        if off + need > len(val):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "TLV_WRAPPER_FUSION out_scales truncated.")
        bits_vec = struct.unpack_from(f"<{num_outputs}I", val, off)
        off += need
        out_scales = tuple(
            _bits_to_f32(b, field_name=f"wrapper_out_scales[{j}]") for j, b in enumerate(bits_vec)
        )

    out_casts: tuple[int, ...] = ()
    if flags & epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS:
        need = num_outputs * 2
        if off + need > len(val):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "TLV_WRAPPER_FUSION out_casts truncated.")
        out_casts = tuple(int(c) for c in struct.unpack_from(f"<{num_outputs}h", val, off))
        off += need

    out_bias_order: tuple[int, ...] = ()
    out_biases: list[EpWrapperOutBias] = []
    if flags & epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS:
        if off + num_outputs > len(val):
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "TLV_WRAPPER_FUSION out_bias_order truncated.")
        out_bias_order = tuple(int(b) for b in struct.unpack_from(f"<{num_outputs}B", val, off))
        off += num_outputs
        for b_i in range(out_bias_count):
            if off + epc.EPC_WRAPPER_OUT_BIAS_HEADER_BYTES > len(val):
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"TLV_WRAPPER_FUSION out_bias[{b_i}] header truncated.")
            (
                output_index,
                bias_order,
                elem_dtype,
                elem_count,
                data_bytes_len,
                name_bytes,
                b_reserved0,
            ) = struct.unpack_from(epc.EPC_WRAPPER_OUT_BIAS_HEADER_STRUCT_FMT, val, off)
            off += epc.EPC_WRAPPER_OUT_BIAS_HEADER_BYTES
            if b_reserved0 != 0:
                _fail(epc.EPC_ERR_RESERVED_NONZERO, f"out_bias[{b_i}] reserved0 != 0.")
            if name_bytes > epc.EPC_MAX_NAME_BYTES:
                _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"out_bias[{b_i}] name_bytes exceeds limit.")
            if off + name_bytes + data_bytes_len > len(val):
                _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"out_bias[{b_i}] payload truncated.")
            ob_name = _decode_utf8_slice(
                val[off : off + name_bytes],
                field_name=f"wrapper_out_bias_{output_index}_init",
                err_code=epc.EPC_ERR_BAD_WRAPPER_FUSION,
            )
            off += name_bytes
            ob_data = val[off : off + data_bytes_len]
            off += data_bytes_len
            out_biases.append(
                EpWrapperOutBias(
                    output_index=int(output_index),
                    bias_order=int(bias_order),
                    elem_dtype=int(elem_dtype),
                    elem_count=int(elem_count),
                    data_bytes=bytes(ob_data),
                    name=ob_name,
                )
            )
    elif out_bias_count != 0:
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "out_bias_count must be 0 without HAS_OUT_BIAS.")

    if off != len(val):
        _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"TLV_WRAPPER_FUSION has {len(val) - off} trailing byte(s).")

    wf = EpWrapperFusion(
        fusion_version=int(fusion_version),
        num_outputs=int(num_outputs),
        in_cast=int(in_cast),
        out_cast=int(out_cast),
        in_norm_mode=int(in_norm_mode),
        out_denorm_mode=int(out_denorm_mode),
        flags=int(flags),
        in_norm_eps=float(in_norm_eps),
        in_scale=in_scale,
        out_scale=out_scale,
        in_bias_name=in_bias_name,
        in_bias_data=bytes(in_bias_data),
        in_bias_elem_count=int(in_bias_elem_count),
        out_scales=out_scales,
        out_casts=out_casts,
        out_bias_order=out_bias_order,
        out_biases=tuple(out_biases),
    )
    _validate_wrapper_fusion(wf)
    return wf


def _parse_partition_meta_tlv(val: bytes) -> EpPartitionMeta:
    if len(val) < epc.EPC_PARTITION_META_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_ATTR, "TLV_PARTITION_META truncated header.")
    max_size, p_len, f_len, s_len, n_len, flags, reserved0 = struct.unpack_from(
        epc.EPC_PARTITION_META_HEADER_STRUCT_FMT, val, 0
    )
    if reserved0 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, "TLV_PARTITION_META reserved0 != 0.")
    if (flags & ~epc.EPC_PART_META_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"TLV_PARTITION_META invalid flags=0x{flags:x}.")
    if p_len > epc.EPC_MAX_STRING_BYTES or s_len > epc.EPC_MAX_STRING_BYTES:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, "TLV_PARTITION_META string exceeds EPC_MAX_STRING_BYTES.")
    if f_len > epc.EPC_MAX_REL_PATH_BYTES:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, "TLV_PARTITION_META onnx_model_filename exceeds limit.")
    if n_len > epc.EPC_MAX_NOTES_BYTES:
        _fail(epc.EPC_ERR_LIMIT_EXCEEDED, "TLV_PARTITION_META notes exceeds EPC_MAX_NOTES_BYTES.")
    total = epc.EPC_PARTITION_META_HEADER_BYTES + p_len + f_len + s_len + n_len
    if total != len(val):
        _fail(epc.EPC_ERR_BAD_ATTR, f"TLV_PARTITION_META exact byte length mismatch ({total} != {len(val)}).")
    off = epc.EPC_PARTITION_META_HEADER_BYTES
    pname = _decode_utf8_slice(val[off : off + p_len], field_name="partition_name", err_code=epc.EPC_ERR_BAD_ATTR)
    off += p_len
    mfile = _decode_utf8_slice(val[off : off + f_len], field_name="onnx_model_filename", err_code=epc.EPC_ERR_INVALID_PATH)
    off += f_len
    if mfile:
        validate_relative_sidecar_path(mfile)
    sdk_ver = _decode_utf8_slice(val[off : off + s_len], field_name="ep_sdk_version", err_code=epc.EPC_ERR_BAD_ATTR)
    off += s_len
    notes = _decode_utf8_slice(val[off : off + n_len], field_name="notes", err_code=epc.EPC_ERR_BAD_ATTR)
    if not (flags & epc.EPC_PART_META_FLAG_HAS_MAX_SIZE) and max_size != 0:
        _fail(epc.EPC_ERR_BAD_ATTR, "TLV_PARTITION_META max_size non-zero without HAS_MAX_SIZE.")
    return EpPartitionMeta(
        max_size=int(max_size),
        partition_name=pname,
        onnx_model_filename=mfile,
        ep_sdk_version=sdk_ver,
        notes=notes,
        flags=int(flags),
    )


def parse_and_validate_ep_context_payload(
    data: bytes | bytearray | memoryview | None,
    *,
    expected_hw_config: HardwareConfig | None = None,
    expected_hw_config_id: int = 0,
    model_dir: Path | str | None = None,
    verify_external_sidecars: bool = False,
) -> EpContextPayload:
    """Strictly parse and validate a LiteNPU v1 EPContext binary payload envelope."""
    if data is None:
        _fail(epc.EPC_ERR_NULL_PTR, "Payload buffer is None.")
    raw = bytes(data)
    if len(raw) < epc.EPC_HEADER_BYTES:
        _fail(epc.EPC_ERR_TRUNCATED, f"Payload truncated: {len(raw)} < {epc.EPC_HEADER_BYTES} bytes.")

    (
        magic,
        format_version,
        header_bytes,
        flags,
        total_bytes,
        body_bytes,
        payload_crc32,
        tlv_count,
        variant_count,
        io_count,
        blob_count,
        hw_config_id,
        req_lo,
        req_hi,
        payload_sha256,
        reserved0,
        header_crc32,
    ) = struct.unpack_from(epc.EPC_ENVELOPE_HEADER_STRUCT_FMT, raw, 0)

    if magic != epc.EPC_MAGIC_BYTES:
        _fail(epc.EPC_ERR_BAD_MAGIC, f"Invalid EPContext magic {magic!r}; expected {epc.EPC_MAGIC_BYTES!r}.")
    if format_version != epc.EPC_FORMAT_VERSION:
        _fail(
            epc.EPC_ERR_BAD_VERSION,
            f"Unsupported EPContext format_version={format_version}; expected {epc.EPC_FORMAT_VERSION}.",
        )
    if header_bytes != epc.EPC_HEADER_BYTES:
        _fail(epc.EPC_ERR_BAD_HEADER, f"Invalid header_bytes={header_bytes}; expected {epc.EPC_HEADER_BYTES}.")

    calc_hdr_crc = int(compute_crc32(raw[: epc.EPC_HEADER_CRC_COVERED_BYTES]))
    if calc_hdr_crc != int(header_crc32):
        _fail(
            epc.EPC_ERR_HEADER_CRC,
            f"Header CRC32 mismatch: expected 0x{header_crc32:08x}, computed 0x{calc_hdr_crc:08x}.",
        )
    if reserved0 != 0:
        _fail(epc.EPC_ERR_RESERVED_NONZERO, f"Envelope header reserved0={reserved0} != 0.")
    if (flags & ~epc.EPC_FLAG_ALL_MASK) != 0:
        _fail(epc.EPC_ERR_BAD_FLAGS, f"Unknown envelope header flags: 0x{flags:08x}.")

    if body_bytes > epc.EPC_MAX_TOTAL_BYTES - epc.EPC_HEADER_BYTES or total_bytes > epc.EPC_MAX_TOTAL_BYTES:
        _fail(
            epc.EPC_ERR_OVERFLOW,
            f"Envelope size overflow: total_bytes={total_bytes}, body_bytes={body_bytes}, max={epc.EPC_MAX_TOTAL_BYTES}.",
        )
    if total_bytes != epc.EPC_HEADER_BYTES + body_bytes:
        _fail(
            epc.EPC_ERR_BAD_HEADER,
            f"Envelope total_bytes={total_bytes} != header_bytes({epc.EPC_HEADER_BYTES}) + body_bytes({body_bytes}).",
        )
    if len(raw) < total_bytes:
        _fail(epc.EPC_ERR_TRUNCATED, f"Payload truncated: len={len(raw)} < total_bytes={total_bytes}.")
    if len(raw) != total_bytes:
        _fail(epc.EPC_ERR_BAD_HEADER, f"Payload has trailing bytes: len={len(raw)} != total_bytes={total_bytes}.")
    if (body_bytes % epc.EPC_TLV_ALIGN_BYTES) != 0:
        _fail(epc.EPC_ERR_TLV_BOUNDS, f"body_bytes={body_bytes} is not 8-byte aligned.")

    if (
        tlv_count > epc.EPC_MAX_TLV_COUNT
        or variant_count > epc.EPC_MAX_VARIANTS
        or io_count > epc.EPC_MAX_IOS
        or blob_count > epc.EPC_MAX_BLOBS
    ):
        _fail(
            epc.EPC_ERR_LIMIT_EXCEEDED,
            f"Header count limit exceeded (tlvs={tlv_count}, variants={variant_count}, ios={io_count}, blobs={blob_count}).",
        )

    is_emb = bool(flags & epc.EPC_FLAG_EMBEDDED_BLOBS)
    is_ext = bool(flags & epc.EPC_FLAG_EXTERNAL_SIDECARS)
    if is_emb == is_ext:
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope must set exactly one of EMBEDDED_BLOBS or EXTERNAL_SIDECARS.")
    if not (flags & epc.EPC_FLAG_HAS_SHA256):
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope must set EPC_FLAG_HAS_SHA256 in v1.")

    body = raw[epc.EPC_HEADER_BYTES : total_bytes]
    calc_body_crc = int(compute_crc32(body))
    if calc_body_crc != int(payload_crc32):
        _fail(
            epc.EPC_ERR_PAYLOAD_CRC,
            f"Payload CRC32 mismatch: expected 0x{payload_crc32:08x}, computed 0x{calc_body_crc:08x}.",
        )
    calc_body_sha = hashlib.sha256(body).digest()
    if calc_body_sha != bytes(payload_sha256):
        _fail(epc.EPC_ERR_PAYLOAD_SHA256, "Payload SHA-256 mismatch.")

    # Walk 8-byte-aligned TLVs.
    off = 0
    seen_tlvs = 0
    hw_fp: EpHwFingerprint | None = None
    ios: tuple[EpIoDesc, ...] | None = None
    variant_table: EpVariantTable | None = None
    blobs_by_idx: dict[int, EpV6PkgBlob] = {}
    wrapper_fusion: EpWrapperFusion | None = None
    partition_meta: EpPartitionMeta | None = None

    known_versions = {
        epc.EPC_TLV_TAG_HW_FINGERPRINT: epc.EPC_TLV_VERSION_HW_FINGERPRINT,
        epc.EPC_TLV_TAG_IO_DESC: epc.EPC_TLV_VERSION_IO_DESC,
        epc.EPC_TLV_TAG_VARIANT_TABLE: epc.EPC_TLV_VERSION_VARIANT_TABLE,
        epc.EPC_TLV_TAG_V6_PKG_BLOB: epc.EPC_TLV_VERSION_V6_PKG_BLOB,
        epc.EPC_TLV_TAG_WRAPPER_FUSION: epc.EPC_TLV_VERSION_WRAPPER_FUSION,
        epc.EPC_TLV_TAG_PARTITION_META: epc.EPC_TLV_VERSION_PARTITION_META,
    }

    while off < body_bytes:
        if off + epc.EPC_TLV_HEADER_BYTES > body_bytes:
            _fail(epc.EPC_ERR_TLV_BOUNDS, f"TLV header at offset {off} overflows body_bytes={body_bytes}.")
        t_tag, t_flags, t_ver, t_val_bytes = struct.unpack_from(epc.EPC_TLV_HEADER_STRUCT_FMT, body, off)
        off += epc.EPC_TLV_HEADER_BYTES
        if (t_flags & ~epc.EPC_TLV_FLAG_ALL_MASK) != 0:
            _fail(epc.EPC_ERR_BAD_FLAGS, f"TLV tag={t_tag} invalid flags=0x{t_flags:x}.")
        if t_val_bytes > body_bytes - off:
            _fail(epc.EPC_ERR_TLV_BOUNDS, f"TLV tag={t_tag} value_bytes={t_val_bytes} overflows body.")
        padded_len = _align8(t_val_bytes)
        if padded_len > body_bytes - off:
            _fail(epc.EPC_ERR_TLV_BOUNDS, f"TLV tag={t_tag} padded length {padded_len} overflows body.")
        val_slice = body[off : off + t_val_bytes]
        pad_slice = body[off + t_val_bytes : off + padded_len]
        if any(b != 0 for b in pad_slice):
            _fail(epc.EPC_ERR_TLV_PADDING_NONZERO, f"TLV tag={t_tag} has non-zero alignment padding bytes.")
        off += padded_len
        seen_tlvs += 1
        if seen_tlvs > tlv_count:
            _fail(epc.EPC_ERR_TLV_BOUNDS, f"Actual TLV count exceeds header tlv_count={tlv_count}.")

        if t_tag in known_versions:
            if t_ver != known_versions[t_tag]:
                _fail(
                    epc.EPC_ERR_BAD_VERSION,
                    f"TLV tag={t_tag} version={t_ver} != expected {known_versions[t_tag]}.",
                )
            if t_tag == epc.EPC_TLV_TAG_HW_FINGERPRINT:
                if hw_fp is not None:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, "Duplicate TLV_HW_FINGERPRINT.")
                hw_fp = _parse_hw_fingerprint_tlv(val_slice)
            elif t_tag == epc.EPC_TLV_TAG_IO_DESC:
                if ios is not None:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, "Duplicate TLV_IO_DESC.")
                ios = _parse_io_desc_tlv(val_slice, expected_io_count=int(io_count))
            elif t_tag == epc.EPC_TLV_TAG_VARIANT_TABLE:
                if variant_table is not None:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, "Duplicate TLV_VARIANT_TABLE.")
                variant_table = _parse_variant_table_tlv(val_slice, expected_variant_count=int(variant_count))
            elif t_tag == epc.EPC_TLV_TAG_V6_PKG_BLOB:
                blob = _parse_v6_pkg_blob_tlv(val_slice)
                if blob.blob_index in blobs_by_idx:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, f"Duplicate V6_PKG_BLOB blob_index={blob.blob_index}.")
                blobs_by_idx[blob.blob_index] = blob
            elif t_tag == epc.EPC_TLV_TAG_WRAPPER_FUSION:
                if wrapper_fusion is not None:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, "Duplicate TLV_WRAPPER_FUSION.")
                wrapper_fusion = _parse_wrapper_fusion_tlv(val_slice)
            elif t_tag == epc.EPC_TLV_TAG_PARTITION_META:
                if partition_meta is not None:
                    _fail(epc.EPC_ERR_TLV_DUPLICATE, "Duplicate TLV_PARTITION_META.")
                partition_meta = _parse_partition_meta_tlv(val_slice)
        else:
            if t_flags & epc.EPC_TLV_FLAG_REQUIRED:
                _fail(
                    epc.EPC_ERR_TLV_UNKNOWN_REQUIRED,
                    f"Unknown required TLV tag=0x{t_tag:04x} (version={t_ver}).",
                )
            # Unknown optional TLV is safely skipped for forward compatibility.

    if seen_tlvs != tlv_count:
        _fail(epc.EPC_ERR_TLV_BOUNDS, f"Parsed {seen_tlvs} TLVs != header tlv_count={tlv_count}.")

    if hw_fp is None or ios is None or variant_table is None:
        _fail(
            epc.EPC_ERR_TLV_MISSING_REQUIRED,
            "Envelope is missing one or more required TLVs (HW_FINGERPRINT, IO_DESC, VARIANT_TABLE).",
        )

    req_features_hdr = (int(req_hi) << 32) | int(req_lo)
    if hw_fp.hw_config_id != int(hw_config_id):
        _fail(
            epc.EPC_ERR_BAD_HW_FINGERPRINT,
            f"Header hw_config_id=0x{hw_config_id:08x} != TLV_HW_FINGERPRINT 0x{hw_fp.hw_config_id:08x}.",
        )
    if hw_fp.required_features != req_features_hdr:
        _fail(
            epc.EPC_ERR_BAD_HW_FINGERPRINT,
            f"Header required_features=0x{req_features_hdr:x} != TLV_HW_FINGERPRINT 0x{hw_fp.required_features:x}.",
        )

    has_state = _validate_io_descs(ios)
    if bool(flags & epc.EPC_FLAG_HAS_STATE_INOUT) != has_state:
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope HAS_STATE_INOUT flag disagrees with TLV_IO_DESC.")

    if len(blobs_by_idx) != int(blob_count):
        _fail(epc.EPC_ERR_BAD_BLOB, f"Parsed {len(blobs_by_idx)} V6_PKG_BLOB TLVs != header blob_count={blob_count}.")
    if is_emb and blob_count < 1:
        _fail(epc.EPC_ERR_TLV_MISSING_REQUIRED, "EMBEDDED_BLOBS set but blob_count == 0.")
    if is_ext and blob_count != 0:
        _fail(epc.EPC_ERR_BAD_BLOB, "EXTERNAL_SIDECARS set but blob_count != 0.")
    ordered_blobs: list[EpV6PkgBlob] = []
    for idx in range(blob_count):
        if idx not in blobs_by_idx:
            _fail(epc.EPC_ERR_BAD_BLOB, f"Missing contiguous V6_PKG_BLOB index {idx}.")
        ordered_blobs.append(blobs_by_idx[idx])

    has_mtier, is_sharded = _validate_variant_table(
        variant_table,
        embed_blobs=is_emb,
        blob_count=int(blob_count),
        blobs_by_index=blobs_by_idx,
    )
    if bool(flags & epc.EPC_FLAG_HAS_MTIER) != has_mtier:
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope HAS_MTIER flag disagrees with TLV_VARIANT_TABLE.")
    if bool(flags & epc.EPC_FLAG_SHARDED) != is_sharded:
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope SHARDED flag disagrees with TLV_VARIANT_TABLE.")
    if bool(flags & epc.EPC_FLAG_HAS_WRAPPER_FUSION) != (wrapper_fusion is not None):
        _fail(epc.EPC_ERR_BAD_FLAGS, "Envelope HAS_WRAPPER_FUSION flag disagrees with TLV_WRAPPER_FUSION.")

    parsed = EpContextPayload(
        format_version=int(format_version),
        flags=int(flags),
        total_bytes=int(total_bytes),
        body_bytes=int(body_bytes),
        payload_crc32=int(payload_crc32),
        tlv_count=int(tlv_count),
        variant_count=int(variant_count),
        io_count=int(io_count),
        blob_count=int(blob_count),
        hw_config_id=int(hw_config_id),
        required_features=req_features_hdr,
        payload_sha256=bytes(payload_sha256),
        header_crc32=int(header_crc32),
        hw_fingerprint=hw_fp,
        ios=ios,
        variant_table=variant_table,
        blobs=tuple(ordered_blobs),
        wrapper_fusion=wrapper_fusion,
        partition_meta=partition_meta,
    )

    if expected_hw_config is not None:
        hw_fp.validate_against(expected_hw_config, expected_hw_config_id=expected_hw_config_id)

    if verify_external_sidecars and is_ext:
        if model_dir is None:
            _fail(epc.EPC_ERR_INVALID_PATH, "verify_external_sidecars=True requires model_dir.")
        for v_i in range(len(variant_table.variants)):
            extract_variant_pkg_bytes(parsed, variant_index=v_i, model_dir=model_dir)

    return parsed


def extract_variant_pkg_bytes(
    parsed: EpContextPayload,
    variant_index: int = 0,
    *,
    model_dir: Path | str | None = None,
) -> bytes:
    """Return validated raw v6 `.pkg.bin` bytes for `variant_index` (embedded or relative sidecar)."""
    variants = parsed.variant_table.variants
    if variant_index < 0 or variant_index >= len(variants):
        _fail(epc.EPC_ERR_BAD_VARIANT, f"variant_index={variant_index} out of range [0, {len(variants)}).")
    v = variants[variant_index]
    if v.flags & epc.EPC_VARIANT_FLAG_EMBEDDED:
        if v.blob_index >= len(parsed.blobs):
            _fail(epc.EPC_ERR_BAD_BLOB, f"variant[{variant_index}] blob_index={v.blob_index} out of range.")
        blob = parsed.blobs[v.blob_index]
        pkg = blob.pkg_bytes
    else:
        if model_dir is None:
            _fail(
                epc.EPC_ERR_INVALID_PATH,
                f"External variant[{variant_index}] requires model_dir to resolve sidecar {v.sidecar_path!r}.",
            )
        rel = validate_relative_sidecar_path(v.sidecar_path, base_dir=model_dir)
        pkg_path = Path(model_dir).resolve() / rel
        if not pkg_path.is_file():
            _fail(epc.EPC_ERR_BAD_BLOB, f"External variant[{variant_index}] sidecar not found: {rel!r}.")
        pkg = pkg_path.read_bytes()

    if len(pkg) != int(v.pkg_byte_length):
        _fail(
            epc.EPC_ERR_BAD_BLOB,
            f"variant[{variant_index}] package length {len(pkg)} != expected {v.pkg_byte_length}.",
        )
    _check_v6_pkg_header_bytes(pkg, context=f"variant[{variant_index}]", err_code=epc.EPC_ERR_BAD_BLOB)
    if int(compute_crc32(pkg)) != int(v.pkg_crc32):
        _fail(epc.EPC_ERR_BAD_BLOB, f"variant[{variant_index}] package CRC32 mismatch.")
    if hashlib.sha256(pkg).digest() != v.pkg_sha256:
        _fail(epc.EPC_ERR_BAD_BLOB, f"variant[{variant_index}] package SHA-256 mismatch.")
    return pkg


# Standard `com.microsoft::EPContext` ONNX Node Helpers --------------------------------------------

def is_litenpu_ep_context_node(node: onnx.NodeProto) -> bool:
    """Return True if `node` is a `com.microsoft::EPContext` node targeting `LiteNPUExecutionProvider`."""
    if str(node.domain) != epc.EPC_ONNX_DOMAIN or str(node.op_type) != epc.EPC_ONNX_OP_TYPE:
        return False
    for attr in node.attribute:
        if attr.name == epc.EPC_ATTR_SOURCE and attr.type == onnx.AttributeProto.STRING:
            return bytes(attr.s) == epc.EPC_SOURCE_CANONICAL.encode("utf-8")
    return False


def validate_ep_context_node_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    """Validate standard `com.microsoft::EPContext` node attributes and return decoded dict."""
    if str(node.domain) != epc.EPC_ONNX_DOMAIN or str(node.op_type) != epc.EPC_ONNX_OP_TYPE:
        _fail(
            epc.EPC_ERR_BAD_ATTR,
            f"Expected {epc.EPC_ONNX_DOMAIN}::{epc.EPC_ONNX_OP_TYPE}, got {node.domain}::{node.op_type}.",
        )

    attrs: dict[str, Any] = {}
    for attr in node.attribute:
        name = str(attr.name)
        if name in epc.EPC_FORBIDDEN_ATTRIBUTE_SET:
            _fail(epc.EPC_ERR_BAD_ATTR, f"Forbidden non-standard EPContext attribute present: {name!r}.")
        if name not in epc.EPC_STANDARD_ATTRIBUTE_SET:
            _fail(epc.EPC_ERR_BAD_ATTR, f"Non-standard EPContext attribute present: {name!r}.")
        if name in attrs:
            _fail(epc.EPC_ERR_BAD_ATTR, f"Duplicate EPContext attribute: {name!r}.")
        exp_type = _ATTR_TYPE_NAME_TO_ONNX[epc.EPC_ATTRIBUTE_TYPES[name]]
        if int(attr.type) != exp_type:
            _fail(epc.EPC_ERR_BAD_ATTR, f"Attribute {name!r} has wrong ONNX type {attr.type} (expected {exp_type}).")
        if exp_type == int(onnx.AttributeProto.INT):
            attrs[name] = int(attr.i)
        elif name == epc.EPC_ATTR_EP_CACHE_CONTEXT:
            # Byte-preserving: keep raw bytes so embed_mode=1 binary payloads survive 0x00 / non-UTF-8.
            attrs[name] = bytes(attr.s)
        else:
            attrs[name] = _decode_utf8_slice(bytes(attr.s), field_name=name, err_code=epc.EPC_ERR_BAD_ATTR)

    for req in epc.EPC_REQUIRED_ATTRIBUTES:
        if req not in attrs:
            _fail(epc.EPC_ERR_BAD_ATTR, f"Missing required EPContext attribute: {req!r}.")

    if attrs[epc.EPC_ATTR_SOURCE] != epc.EPC_SOURCE_CANONICAL:
        _fail(
            epc.EPC_ERR_BAD_ATTR,
            f"Non-canonical EPContext source={attrs[epc.EPC_ATTR_SOURCE]!r}; expected {epc.EPC_SOURCE_CANONICAL!r}.",
        )
    if attrs[epc.EPC_ATTR_MAIN_CONTEXT] != epc.EPC_MAIN_CONTEXT_MAIN:
        _fail(
            epc.EPC_ERR_BAD_ATTR,
            f"Unsupported main_context={attrs[epc.EPC_ATTR_MAIN_CONTEXT]} (only main_context=1 supported in v1).",
        )
    embed_mode = validate_embed_mode(attrs[epc.EPC_ATTR_EMBED_MODE])
    raw_ctx: bytes = attrs[epc.EPC_ATTR_EP_CACHE_CONTEXT]
    if embed_mode == epc.EPC_EMBED_MODE_EXTERNAL:
        rel_str = _decode_utf8_slice(raw_ctx, field_name=epc.EPC_ATTR_EP_CACHE_CONTEXT, err_code=epc.EPC_ERR_INVALID_PATH)
        attrs[epc.EPC_ATTR_EP_CACHE_CONTEXT] = validate_relative_sidecar_path(rel_str)
    else:
        if not raw_ctx:
            _fail(epc.EPC_ERR_TRUNCATED, "Embedded ep_cache_context attribute is empty.")

    if epc.EPC_ATTR_ONNX_MODEL_FILENAME in attrs and attrs[epc.EPC_ATTR_ONNX_MODEL_FILENAME]:
        attrs[epc.EPC_ATTR_ONNX_MODEL_FILENAME] = validate_relative_sidecar_path(
            attrs[epc.EPC_ATTR_ONNX_MODEL_FILENAME]
        )
    if epc.EPC_ATTR_MAX_SIZE in attrs and int(attrs[epc.EPC_ATTR_MAX_SIZE]) < 0:
        _fail(epc.EPC_ERR_BAD_ATTR, f"max_size must be >= 0, got {attrs[epc.EPC_ATTR_MAX_SIZE]}.")
    return attrs


def build_ep_context_node(
    *,
    inputs: Sequence[str],
    outputs: Sequence[str],
    payload_bytes: bytes,
    embed_mode: int = epc.EPC_EMBED_MODE_EMBEDDED,
    node_name: str = "LiteNPUEPContext",
    hardware_architecture: str = "",
    partition_name: str = "",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    max_size: int | None = None,
    sidecar_rel_path: str | None = None,
    sidecar_dir: Path | str | None = None,
) -> onnx.NodeProto:
    """Create a standard `com.microsoft::EPContext` ONNX node with strictly validated attributes.

    - `embed_mode=1`: writes raw `payload_bytes` byte-preservingly into `ep_cache_context` `STRING` attr.
    - `embed_mode=0`: validates `sidecar_rel_path` as strictly relative POSIX, writes `payload_bytes` to
      `<sidecar_dir>/<sidecar_rel_path>`, and stores `sidecar_rel_path` in `ep_cache_context`.
    - Emits ONLY standard attributes in `EPC_STANDARD_ATTRIBUTES` (NEVER `ep_cache_context_content`).
    """
    mode = validate_embed_mode(embed_mode)
    raw_payload = bytes(payload_bytes)
    # Self-validate emitted payload before attaching to ONNX node.
    parse_and_validate_ep_context_payload(raw_payload)

    sdk_ver = epc.EPC_SDK_VERSION_DEFAULT if ep_sdk_version is None else str(ep_sdk_version)
    if onnx_model_filename:
        onnx_model_filename = validate_relative_sidecar_path(onnx_model_filename)
    if max_size is not None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < len(raw_payload):
            _fail(epc.EPC_ERR_BAD_ATTR, f"max_size={max_size!r} must be int >= payload bytes ({len(raw_payload)}).")

    if mode == epc.EPC_EMBED_MODE_EMBEDDED:
        cache_ctx_value: bytes | str = raw_payload
    else:
        if sidecar_dir is None:
            _fail(
                epc.EPC_ERR_INVALID_PATH,
                "embed_mode=0 requires sidecar_dir (output ONNX model directory) to write sidecar payload.",
            )
        rel_default = f"epctx/{_sanitize_sidecar_stem(partition_name or node_name)}.epctx.bin"
        rel_path = validate_relative_sidecar_path(
            rel_default if sidecar_rel_path is None else sidecar_rel_path,
            base_dir=sidecar_dir,
        )
        dst = Path(sidecar_dir).resolve() / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw_payload)
        cache_ctx_value = rel_path

    # Emit standard attributes in canonical fixed order from `EPC_STANDARD_ATTRIBUTES`.
    attr_protos: list[onnx.AttributeProto] = [
        helper.make_attribute(epc.EPC_ATTR_SOURCE, epc.EPC_SOURCE_CANONICAL),
        helper.make_attribute(epc.EPC_ATTR_MAIN_CONTEXT, int(epc.EPC_MAIN_CONTEXT_MAIN)),
        helper.make_attribute(epc.EPC_ATTR_EMBED_MODE, int(mode)),
        helper.make_attribute(epc.EPC_ATTR_EP_CACHE_CONTEXT, cache_ctx_value),
    ]
    if sdk_ver:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_EP_SDK_VERSION, sdk_ver))
    if onnx_model_filename:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_ONNX_MODEL_FILENAME, onnx_model_filename))
    if hardware_architecture:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_HARDWARE_ARCHITECTURE, str(hardware_architecture)))
    if partition_name:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_PARTITION_NAME, str(partition_name)))
    if notes:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_NOTES, str(notes)))
    if max_size is not None:
        attr_protos.append(helper.make_attribute(epc.EPC_ATTR_MAX_SIZE, int(max_size)))

    node = helper.make_node(
        epc.EPC_ONNX_OP_TYPE,
        inputs=list(inputs),
        outputs=list(outputs),
        name=str(node_name),
        domain=epc.EPC_ONNX_DOMAIN,
    )
    node.attribute.extend(attr_protos)
    return node


def build_ep_context_model(
    *,
    ep_node: onnx.NodeProto,
    graph_inputs: Sequence[onnx.ValueInfoProto],
    graph_outputs: Sequence[onnx.ValueInfoProto],
    graph_name: str = "litenpu_ep_context",
    opset_version: int = 17,
    ir_version: int = 8,
) -> onnx.ModelProto:
    """Wrap one `com.microsoft::EPContext` node into a standalone `onnx.ModelProto`."""
    validate_ep_context_node_attrs(ep_node)
    graph = helper.make_graph(
        nodes=[deepcopy(ep_node)],
        name=str(graph_name),
        inputs=[deepcopy(vi) for vi in graph_inputs],
        outputs=[deepcopy(vi) for vi in graph_outputs],
    )
    opsets = [
        helper.make_opsetid("", int(opset_version)),
        helper.make_opsetid(epc.EPC_ONNX_DOMAIN, 1),
    ]
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = int(ir_version)
    return model


def _count_expected_node_io(ios: Sequence[EpIoDesc]) -> tuple[int, int]:
    n_in = 0
    n_out = 0
    for io in ios:
        if io.direction == epc.EPC_IO_DIR_INPUT:
            n_in += 1
        elif io.direction == epc.EPC_IO_DIR_OUTPUT:
            n_out += 1
        elif io.direction == epc.EPC_IO_DIR_STATE_INOUT:
            st_in = bool(io.flags & epc.EPC_IO_FLAG_STATE_INPUT)
            st_out = bool(io.flags & epc.EPC_IO_FLAG_STATE_OUTPUT)
            if st_in and not st_out:
                n_in += 1
            elif st_out and not st_in:
                n_out += 1
            else:
                n_in += 1
                n_out += 1
    return n_in, n_out


def load_ep_context_from_node(
    node: onnx.NodeProto,
    *,
    expected_hw_config: HardwareConfig | None = None,
    expected_hw_config_id: int = 0,
    model_dir: Path | str | None = None,
    verify_external_sidecars: bool = False,
) -> EpContextPayload:
    """Validate `com.microsoft::EPContext` node attrs, load payload (embedded/sidecar), and verify."""
    attrs = validate_ep_context_node_attrs(node)
    embed_mode = int(attrs[epc.EPC_ATTR_EMBED_MODE])
    if embed_mode == epc.EPC_EMBED_MODE_EMBEDDED:
        raw_payload = bytes(attrs[epc.EPC_ATTR_EP_CACHE_CONTEXT])
    else:
        if model_dir is None:
            _fail(
                epc.EPC_ERR_INVALID_PATH,
                "embed_mode=0 EPContext node requires model_dir to load relative sidecar.",
            )
        rel_path = validate_relative_sidecar_path(
            str(attrs[epc.EPC_ATTR_EP_CACHE_CONTEXT]),
            base_dir=model_dir,
        )
        sidecar_path = Path(model_dir).resolve() / rel_path
        if not sidecar_path.is_file():
            _fail(epc.EPC_ERR_TRUNCATED, f"EPContext sidecar file not found: {rel_path!r}.")
        raw_payload = sidecar_path.read_bytes()

    parsed = parse_and_validate_ep_context_payload(
        raw_payload,
        expected_hw_config=expected_hw_config,
        expected_hw_config_id=expected_hw_config_id,
        model_dir=model_dir,
        verify_external_sidecars=verify_external_sidecars,
    )

    exp_in, exp_out = _count_expected_node_io(parsed.ios)
    if exp_in != len(node.input) or exp_out != len(node.output):
        _fail(
            epc.EPC_ERR_BAD_IO_DESC,
            f"EPContext node IO count ({len(node.input)} in, {len(node.output)} out) "
            f"!= envelope IO_DESC ({exp_in} in, {exp_out} out).",
        )
    if epc.EPC_ATTR_HARDWARE_ARCHITECTURE in attrs and parsed.hw_fingerprint.hw_arch_str:
        if attrs[epc.EPC_ATTR_HARDWARE_ARCHITECTURE] != parsed.hw_fingerprint.hw_arch_str:
            _fail(
                epc.EPC_ERR_BAD_HW_FINGERPRINT,
                "Node hardware_architecture attribute disagrees with TLV_HW_FINGERPRINT.",
            )
    if epc.EPC_ATTR_MAX_SIZE in attrs and int(attrs[epc.EPC_ATTR_MAX_SIZE]) < parsed.total_bytes:
        _fail(epc.EPC_ERR_BAD_ATTR, "Node max_size attribute is smaller than payload total_bytes.")
    return parsed


# High-Level Subgraph & `LiteNPUSubgraph` -> `EPContext` Converters --------------------------------

def _vi_shape_and_dtype(
    name: str,
    vi_map: Mapping[str, onnx.ValueInfoProto] | None,
) -> tuple[list[int] | None, int | None]:
    if not vi_map or name not in vi_map:
        return None, None
    vi = vi_map[name]
    if not vi.HasField("type") or not vi.type.HasField("tensor_type"):
        return None, None
    tt = vi.type.tensor_type
    elem_type = int(tt.elem_type) if tt.elem_type != TensorProto.UNDEFINED else None
    dims: list[int] | None = None
    if tt.HasField("shape") and len(tt.shape.dim) > 0:
        dims = []
        for d in tt.shape.dim:
            if d.dim_value > 0:
                dims.append(int(d.dim_value))
            else:
                dims.append(-1)
    return dims, elem_type


def _v6_io_records(pkg_bytes: bytes) -> tuple[Any, ...]:
    parsed = _packer.parse_package(pkg_bytes, validate=False)
    _hdr, io_records, _regions, _ops = _packer._parsed_constants_info(parsed)
    return tuple(io_records)


def _v6_pkg_required_features(pkg_bytes: bytes) -> int:
    _total, req_feats = _check_v6_pkg_header_bytes(
        pkg_bytes, context="v6_pkg", err_code=epc.EPC_ERR_BAD_BLOB
    )
    return req_feats


def _infer_pkg_m_val(pkg_bytes: bytes) -> int:
    """Infer M (rows) from a v6 package's first input IO record (0 if unavailable)."""
    recs = _v6_io_records(pkg_bytes)
    for rec in recs:
        if int(rec.direction) in (int(IO_DIR_INPUT), int(IO_DIR_STATE_INOUT)):
            ndim = max(1, min(4, int(rec.ndim)))
            shp = (int(rec.shape0), int(rec.shape1), int(rec.shape2), int(rec.shape3))[:ndim]
            if ndim == 2:
                return int(shp[0])
            if ndim == 3:
                return int(shp[0]) * int(shp[1])
            return int(shp[0])
    return 0


def _v6_pkg_weights_epilogue_digest(pkg_bytes: bytes) -> bytes | None:
    """Return a SHA-256 digest of a v6 package's WEIGHTS+EPILOGUE regions for shared-weight detection."""
    try:
        parsed = _packer.parse_package(pkg_bytes, validate=False)
        _hdr, _ios, regions, _ops = _packer._parsed_constants_info(parsed)
        h = hashlib.sha256()
        for rname in ("weights", "epilogue"):
            off, sz = regions.get(rname, (0, 0))
            h.update(struct.pack("<II", off, sz))
            h.update(parsed.constants[off : off + sz])
        return h.digest()
    except Exception:
        return None


def _make_ep_io_entry(
    *,
    io_index: int,
    direction: int,
    litenpu_dtype: int,
    onnx_elem_type: int,
    layout: int,
    dims_list: Sequence[int],
    name: str,
    paired_io_index: int = epc.EPC_INDEX_NONE_U16,
    extra_flags: int = 0,
) -> EpIoDesc:
    rank = min(len(dims_list), epc.EPC_MAX_TENSOR_DIMS)
    dims = tuple(int(d) for d in dims_list[:rank])
    flags = int(extra_flags)
    if any(d < 0 for d in dims):
        flags |= epc.EPC_IO_FLAG_DYNAMIC_DIM
    padded = dims + (0,) * (epc.EPC_MAX_TENSOR_DIMS - rank)
    return EpIoDesc(
        io_index=int(io_index),
        paired_io_index=int(paired_io_index),
        direction=int(direction),
        litenpu_dtype=int(litenpu_dtype),
        onnx_elem_type=int(onnx_elem_type),
        rank=rank,
        layout=int(layout),
        flags=flags,
        dims=padded,
        name=str(name),
    )


def extract_io_descs_from_v6_package(
    pkg_bytes: bytes,
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    vi_map: Mapping[str, onnx.ValueInfoProto] | None = None,
    wrapper_fusion: EpWrapperFusion | None = None,
) -> tuple[EpIoDesc, ...]:
    """Derive canonical ordered `EpIoDesc` entries from a v6 package + optional ONNX `ValueInfoProto`s."""
    io_records = _v6_io_records(pkg_bytes)
    in_names = list(input_names) if input_names is not None else []
    out_names = list(output_names) if output_names is not None else []

    entries: list[EpIoDesc] = []
    in_cursor = 0
    out_cursor = 0
    for rec in io_records:
        r_dir = int(rec.direction)
        r_ndim = max(1, min(4, int(rec.ndim)))
        r_dims = [int(rec.shape0), int(rec.shape1), int(rec.shape2), int(rec.shape3)][:r_ndim]
        r_dt = int(rec.dtype)
        r_layout = int(rec.layout) if int(rec.layout) in _VALID_IO_LAYOUTS else epc.EPC_IO_LAYOUT_RAW

        if r_dir == int(IO_DIR_INPUT):
            t_name = in_names[in_cursor] if in_cursor < len(in_names) else str(rec.name)
            vi_dims, vi_et = _vi_shape_and_dtype(t_name, vi_map)
            onnx_et = vi_et if vi_et is not None else int(TensorProto.FLOAT)
            if wrapper_fusion is not None and in_cursor == 0 and wrapper_fusion.in_cast != epc.EPC_WRAPPER_CAST_NONE:
                onnx_et = int(wrapper_fusion.in_cast)
            entries.append(
                _make_ep_io_entry(
                    io_index=len(entries),
                    direction=epc.EPC_IO_DIR_INPUT,
                    litenpu_dtype=r_dt,
                    onnx_elem_type=onnx_et,
                    layout=r_layout,
                    dims_list=vi_dims if vi_dims is not None else r_dims,
                    name=t_name,
                )
            )
            in_cursor += 1
        elif r_dir == int(IO_DIR_OUTPUT):
            t_name = out_names[out_cursor] if out_cursor < len(out_names) else str(rec.name)
            vi_dims, vi_et = _vi_shape_and_dtype(t_name, vi_map)
            onnx_et = vi_et if vi_et is not None else int(TensorProto.FLOAT)
            if wrapper_fusion is not None:
                if wrapper_fusion.out_casts and out_cursor < len(wrapper_fusion.out_casts):
                    if wrapper_fusion.out_casts[out_cursor] != epc.EPC_WRAPPER_CAST_NONE:
                        onnx_et = int(wrapper_fusion.out_casts[out_cursor])
                elif wrapper_fusion.out_cast > 0:
                    onnx_et = int(wrapper_fusion.out_cast)
            entries.append(
                _make_ep_io_entry(
                    io_index=len(entries),
                    direction=epc.EPC_IO_DIR_OUTPUT,
                    litenpu_dtype=r_dt,
                    onnx_elem_type=onnx_et,
                    layout=r_layout,
                    dims_list=vi_dims if vi_dims is not None else r_dims,
                    name=t_name,
                )
            )
            out_cursor += 1
        elif r_dir == int(IO_DIR_STATE_INOUT):
            t_in = in_names[in_cursor] if in_cursor < len(in_names) else str(rec.name)
            t_out = out_names[out_cursor] if out_cursor < len(out_names) else t_in
            vi_dims, vi_et = _vi_shape_and_dtype(t_in, vi_map)
            onnx_et = vi_et if vi_et is not None else int(TensorProto.FLOAT)
            if t_in != t_out and out_cursor < len(out_names):
                in_idx = len(entries)
                out_idx = in_idx + 1
                vi_out_dims, vi_out_et = _vi_shape_and_dtype(t_out, vi_map)
                entries.append(
                    _make_ep_io_entry(
                        io_index=in_idx,
                        direction=epc.EPC_IO_DIR_STATE_INOUT,
                        litenpu_dtype=r_dt,
                        onnx_elem_type=onnx_et,
                        layout=r_layout,
                        dims_list=vi_dims if vi_dims is not None else r_dims,
                        name=t_in,
                        paired_io_index=out_idx,
                        extra_flags=epc.EPC_IO_FLAG_STATE_INPUT,
                    )
                )
                entries.append(
                    _make_ep_io_entry(
                        io_index=out_idx,
                        direction=epc.EPC_IO_DIR_STATE_INOUT,
                        litenpu_dtype=r_dt,
                        onnx_elem_type=vi_out_et if vi_out_et is not None else onnx_et,
                        layout=r_layout,
                        dims_list=vi_out_dims if vi_out_dims is not None else (vi_dims if vi_dims is not None else r_dims),
                        name=t_out,
                        paired_io_index=in_idx,
                        extra_flags=epc.EPC_IO_FLAG_STATE_OUTPUT,
                    )
                )
            else:
                entries.append(
                    _make_ep_io_entry(
                        io_index=len(entries),
                        direction=epc.EPC_IO_DIR_STATE_INOUT,
                        litenpu_dtype=r_dt,
                        onnx_elem_type=onnx_et,
                        layout=r_layout,
                        dims_list=vi_dims if vi_dims is not None else r_dims,
                        name=t_in,
                        paired_io_index=epc.EPC_INDEX_NONE_U16,
                        extra_flags=0,
                    )
                )
            in_cursor += 1
            out_cursor += 1
    return tuple(entries)


def _extract_sharded_io_descs(
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    shard_base_pkgs: Sequence[bytes],
    shard_in_offsets: Sequence[int],
    shard_in_indices: Sequence[int],
    shard_out_offsets: Sequence[int],
    out_map: Sequence[EpOutMapEntry],
    vi_map: Mapping[str, onnx.ValueInfoProto] | None = None,
    wrapper_fusion: EpWrapperFusion | None = None,
) -> tuple[EpIoDesc, ...]:
    shard_ios = [_v6_io_records(pkg) for pkg in shard_base_pkgs]
    shard_in_recs = [
        [r for r in recs if int(r.direction) in (int(IO_DIR_INPUT), int(IO_DIR_STATE_INOUT))]
        for recs in shard_ios
    ]
    shard_out_recs = [
        [r for r in recs if int(r.direction) in (int(IO_DIR_OUTPUT), int(IO_DIR_STATE_INOUT))]
        for recs in shard_ios
    ]

    entries: list[EpIoDesc] = []
    for in_idx, name in enumerate(input_names):
        ref_rec = None
        for s_i in range(len(shard_base_pkgs)):
            i0, i1 = int(shard_in_offsets[s_i]), int(shard_in_offsets[s_i + 1])
            for local_i, global_i in enumerate(shard_in_indices[i0:i1]):
                if int(global_i) == in_idx and local_i < len(shard_in_recs[s_i]):
                    ref_rec = shard_in_recs[s_i][local_i]
                    break
            if ref_rec is not None:
                break
        vi_dims, vi_et = _vi_shape_and_dtype(name, vi_map)
        if ref_rec is not None:
            r_ndim = max(1, min(4, int(ref_rec.ndim)))
            r_dims = [int(ref_rec.shape0), int(ref_rec.shape1), int(ref_rec.shape2), int(ref_rec.shape3)][:r_ndim]
            r_dt = int(ref_rec.dtype)
            r_layout = int(ref_rec.layout) if int(ref_rec.layout) in _VALID_IO_LAYOUTS else epc.EPC_IO_LAYOUT_RAW
        else:
            r_dims, r_dt, r_layout = [1], int(DType.INT8), epc.EPC_IO_LAYOUT_RAW
        onnx_et = vi_et if vi_et is not None else int(TensorProto.FLOAT)
        if wrapper_fusion is not None and in_idx == 0 and wrapper_fusion.in_cast != epc.EPC_WRAPPER_CAST_NONE:
            onnx_et = int(wrapper_fusion.in_cast)
        entries.append(
            _make_ep_io_entry(
                io_index=len(entries),
                direction=epc.EPC_IO_DIR_INPUT,
                litenpu_dtype=r_dt,
                onnx_elem_type=onnx_et,
                layout=r_layout,
                dims_list=vi_dims if vi_dims is not None else r_dims,
                name=name,
            )
        )

    for out_idx, name in enumerate(output_names):
        ref_rec = None
        slice_total = 0
        slice_axis: int | None = None
        for s_i in range(len(shard_base_pkgs)):
            o0, o1 = int(shard_out_offsets[s_i]), int(shard_out_offsets[s_i + 1])
            for local_j, k in enumerate(range(o0, o1)):
                om = out_map[k]
                if int(om.out_idx) == out_idx:
                    if ref_rec is None and local_j < len(shard_out_recs[s_i]):
                        ref_rec = shard_out_recs[s_i][local_j]
                    if int(om.mode) == epc.EPC_OUT_MAP_MODE_SLICE_AXIS:
                        slice_total += int(om.slice_length)
                        slice_axis = int(om.axis)
        vi_dims, vi_et = _vi_shape_and_dtype(name, vi_map)
        if ref_rec is not None:
            r_ndim = max(1, min(4, int(ref_rec.ndim)))
            r_dims = [int(ref_rec.shape0), int(ref_rec.shape1), int(ref_rec.shape2), int(ref_rec.shape3)][:r_ndim]
            if slice_total > 0 and slice_axis is not None:
                ax = slice_axis - 0x100000000 if slice_axis >= 0x80000000 else slice_axis
                res_ax = ax if ax >= 0 else (r_ndim + ax)
                if 0 <= res_ax < r_ndim:
                    r_dims[res_ax] = slice_total
            r_dt = int(ref_rec.dtype)
            r_layout = int(ref_rec.layout) if int(ref_rec.layout) in _VALID_IO_LAYOUTS else epc.EPC_IO_LAYOUT_RAW
        else:
            r_dims, r_dt, r_layout = [1], int(DType.INT8), epc.EPC_IO_LAYOUT_RAW
        onnx_et = vi_et if vi_et is not None else int(TensorProto.FLOAT)
        if wrapper_fusion is not None:
            if wrapper_fusion.out_casts and out_idx < len(wrapper_fusion.out_casts):
                if wrapper_fusion.out_casts[out_idx] != epc.EPC_WRAPPER_CAST_NONE:
                    onnx_et = int(wrapper_fusion.out_casts[out_idx])
            elif wrapper_fusion.out_cast > 0:
                onnx_et = int(wrapper_fusion.out_cast)
        entries.append(
            _make_ep_io_entry(
                io_index=len(entries),
                direction=epc.EPC_IO_DIR_OUTPUT,
                litenpu_dtype=r_dt,
                onnx_elem_type=onnx_et,
                layout=r_layout,
                dims_list=vi_dims if vi_dims is not None else r_dims,
                name=name,
            )
        )
    return tuple(entries)


def _node_attr_map(node: onnx.NodeProto) -> dict[str, onnx.AttributeProto]:
    return {str(a.name): a for a in node.attribute}


def _attr_str_val(amap: Mapping[str, onnx.AttributeProto], name: str, default: str | None = None) -> str | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.STRING:
        return default
    return bytes(a.s).decode("utf-8")


def _attr_strings_val(amap: Mapping[str, onnx.AttributeProto], name: str) -> list[str] | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.STRINGS:
        return None
    return [bytes(s).decode("utf-8") for s in a.strings]


def _attr_int_val(amap: Mapping[str, onnx.AttributeProto], name: str, default: int | None = None) -> int | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.INT:
        return default
    return int(a.i)


def _attr_ints_val(amap: Mapping[str, onnx.AttributeProto], name: str) -> list[int] | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.INTS:
        return None
    return [int(v) for v in a.ints]


def _attr_float_val(amap: Mapping[str, onnx.AttributeProto], name: str, default: float | None = None) -> float | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.FLOAT:
        return default
    return float(a.f)


def _attr_floats_val(amap: Mapping[str, onnx.AttributeProto], name: str) -> list[float] | None:
    a = amap.get(name)
    if a is None or a.type != onnx.AttributeProto.FLOATS:
        return None
    return [float(v) for v in a.floats]


def _attr_raw_bytes_val(
    amap: Mapping[str, onnx.AttributeProto],
    tensor_name: str,
    blob_name: str | None = None,
) -> bytes | None:
    a = amap.get(tensor_name)
    if a is not None and a.type == onnx.AttributeProto.TENSOR:
        t = a.t
        if t.raw_data:
            return bytes(t.raw_data)
        return bytes(t.int32_data)
    if blob_name is not None:
        b = amap.get(blob_name)
        if b is not None and b.type == onnx.AttributeProto.STRING:
            return bytes(b.s)
    return None


def extract_wrapper_fusion_from_node(
    node: onnx.NodeProto,
    *,
    num_outputs: int | None = None,
) -> EpWrapperFusion | None:
    """Extract frozen G-04 wrapper-fusion metadata from a `LiteNPUSubgraph` node (or None)."""
    amap = _node_attr_map(node)
    if "wrapper_fusion_version" not in amap:
        return None
    ver = _attr_int_val(amap, "wrapper_fusion_version")
    if ver != epc.EPC_WRAPPER_FUSION_VERSION:
        _fail(
            epc.EPC_ERR_BAD_WRAPPER_FUSION,
            f"Unsupported wrapper_fusion_version={ver} (expected {epc.EPC_WRAPPER_FUSION_VERSION}).",
        )
    n_outs = len(node.output) if num_outputs is None else int(num_outputs)
    in_cast = _attr_int_val(amap, "wrapper_in_cast", epc.EPC_WRAPPER_CAST_NONE)
    out_cast = _attr_int_val(amap, "wrapper_out_cast", epc.EPC_WRAPPER_CAST_NONE)
    in_norm_mode = _attr_int_val(amap, "wrapper_in_norm_mode", epc.EPC_WRAPPER_IN_NORM_NONE)
    out_denorm_mode = _attr_int_val(amap, "wrapper_out_denorm_mode", epc.EPC_WRAPPER_OUT_DENORM_NONE)
    assert in_cast is not None and out_cast is not None and in_norm_mode is not None and out_denorm_mode is not None

    in_norm_eps = 0.0
    if in_norm_mode == epc.EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT:
        eps_val = _attr_float_val(amap, "wrapper_in_norm_eps")
        if eps_val is None:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_in_norm_mode=1 requires wrapper_in_norm_eps.")
        in_norm_eps = float(eps_val)

    flags = 0
    in_scale = _attr_float_val(amap, "wrapper_in_scale")
    if in_scale is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_IN_SCALE

    in_bias_name = ""
    in_bias_data = b""
    in_bias_count = 0
    if "wrapper_in_bias_init" in amap or "wrapper_in_bias_tensor" in amap:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_IN_BIAS
        in_bias_name = _attr_str_val(amap, "wrapper_in_bias_init", "") or ""
        t_attr = amap.get("wrapper_in_bias_tensor")
        if t_attr is None or t_attr.type != onnx.AttributeProto.TENSOR:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_in_bias_init requires wrapper_in_bias_tensor.")
        arr = np.ascontiguousarray(numpy_helper.to_array(t_attr.t).reshape(-1), dtype="<f4")
        if int(t_attr.t.data_type) != epc.EPC_ONNX_DTYPE_FLOAT:
            _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, "wrapper_in_bias_tensor must have FLOAT dtype.")
        in_bias_count = int(arr.size)
        in_bias_data = arr.tobytes()

    out_scales_raw = _attr_floats_val(amap, "wrapper_out_scales")
    out_scale_scalar = _attr_float_val(amap, "wrapper_out_scale")
    out_scales: tuple[float, ...] = ()
    if out_scales_raw is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES
        out_scales = tuple(float(v) for v in out_scales_raw)
    elif out_scale_scalar is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_SCALES
        out_scales = tuple(float(out_scale_scalar) for _ in range(n_outs))

    out_casts_raw = _attr_ints_val(amap, "wrapper_out_casts")
    out_casts: tuple[int, ...] = ()
    if out_casts_raw is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_CASTS
        out_casts = tuple(int(c) for c in out_casts_raw)

    out_bias_order_raw = _attr_ints_val(amap, "wrapper_out_bias_order")
    out_bias_order: tuple[int, ...] = ()
    out_biases: list[EpWrapperOutBias] = []
    if out_bias_order_raw is not None:
        flags |= epc.EPC_WRAPPER_FLAG_HAS_OUT_BIAS
        out_bias_order = tuple(int(b) for b in out_bias_order_raw)
        for j, bo in enumerate(out_bias_order):
            if bo == epc.EPC_WRAPPER_OUT_BIAS_ORDER_NONE:
                continue
            b_name = _attr_str_val(amap, f"wrapper_out_bias_{j}_init")
            t_attr = amap.get(f"wrapper_out_bias_{j}_tensor")
            if b_name is None or t_attr is None or t_attr.type != onnx.AttributeProto.TENSOR:
                _fail(
                    epc.EPC_ERR_BAD_WRAPPER_FUSION,
                    f"wrapper_out_bias_order[{j}]={bo} requires wrapper_out_bias_{j}_init and _tensor.",
                )
            dt = int(t_attr.t.data_type)
            raw_arr = numpy_helper.to_array(t_attr.t).reshape(-1)
            if bo == epc.EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32:
                if dt != epc.EPC_ONNX_DTYPE_FLOAT:
                    _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"wrapper_out_bias_{j}_tensor must be FLOAT.")
                le_arr = np.ascontiguousarray(raw_arr, dtype="<f4")
            else:
                if dt != epc.EPC_ONNX_DTYPE_FLOAT16:
                    _fail(epc.EPC_ERR_BAD_WRAPPER_FUSION, f"wrapper_out_bias_{j}_tensor must be FLOAT16.")
                le_arr = np.ascontiguousarray(raw_arr, dtype="<f2")
            out_biases.append(
                EpWrapperOutBias(
                    output_index=j,
                    bias_order=int(bo),
                    elem_dtype=dt,
                    elem_count=int(le_arr.size),
                    data_bytes=le_arr.tobytes(),
                    name=b_name,
                )
            )

    wf = EpWrapperFusion(
        fusion_version=int(ver),
        num_outputs=n_outs,
        in_cast=int(in_cast),
        out_cast=int(out_cast),
        in_norm_mode=int(in_norm_mode),
        out_denorm_mode=int(out_denorm_mode),
        flags=int(flags),
        in_norm_eps=in_norm_eps,
        in_scale=in_scale,
        out_scale=out_scale_scalar,
        in_bias_name=in_bias_name,
        in_bias_data=in_bias_data,
        in_bias_elem_count=in_bias_count,
        out_scales=out_scales,
        out_casts=out_casts,
        out_bias_order=out_bias_order,
        out_biases=tuple(out_biases),
    )
    _validate_wrapper_fusion(wf)
    return wf


@dataclass(frozen=True)
class SubgraphVariantSpec:
    """High-level variant specification consumed by `build_ep_context_node_from_subgraph`."""

    pkg_bytes: bytes
    role: int = epc.EPC_VARIANT_ROLE_DEFAULT
    shard_index: int = 0
    shard_count: int = 1
    m_val: int = 0
    sidecar_rel_path: str | None = None
    shared_weights: bool = False


def build_ep_context_node_from_subgraph(
    *,
    inputs: Sequence[str],
    outputs: Sequence[str],
    variants: Sequence[SubgraphVariantSpec],
    hw_config: HardwareConfig,
    vi_map: Mapping[str, onnx.ValueInfoProto] | None = None,
    embed_mode: int = epc.EPC_EMBED_MODE_EMBEDDED,
    node_name: str = "LiteNPUSubgraph_0",
    partition_name: str | None = None,
    fallback_policy: str = "disabled",
    parallel_mode: str = PARALLEL_MODE_NONE,
    num_shards: int = 1,
    num_m_tiers: int = 0,
    strip_batch_enable: bool = False,
    batch_split_max_chunk: int = 16,
    out_map: Sequence[EpOutMapEntry] = (),
    shard_in_offsets: Sequence[int] = (),
    shard_in_indices: Sequence[int] = (),
    shard_out_offsets: Sequence[int] = (),
    wrapper_fusion: EpWrapperFusion | None = None,
    sidecar_dir: Path | str | None = None,
    sidecar_subdir: str = "epctx",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    hw_config_id: int = 0,
    max_size: int | None = None,
) -> onnx.NodeProto:
    """Single canonical builder turning any compiled subgraph into a `com.microsoft::EPContext` node.

    All three Stage 3A entrypoints (`ep_partitioner.py`, `run_ort_litenpu.py`, and LLM
    `software/llm/export/onnx_exporter.py` / `software/llm/export/hf_exporter.py`) delegate to this function so
    the same ONNX subgraph + compiled v6 package(s) yield byte-identical payloads and attributes.
    """
    mode = validate_embed_mode(embed_mode)
    embed_blobs = mode == epc.EPC_EMBED_MODE_EMBEDDED
    if not variants:
        _fail(epc.EPC_ERR_BAD_VARIANT, "At least one compiled v6 package variant is required.")

    p_name = str(node_name) if partition_name is None else str(partition_name)
    safe_stem = _sanitize_sidecar_stem(p_name)
    sdk_ver = epc.EPC_SDK_VERSION_DEFAULT if ep_sdk_version is None else str(ep_sdk_version)
    if onnx_model_filename:
        onnx_model_filename = validate_relative_sidecar_path(onnx_model_filename)

    fb_key = str(fallback_policy).strip().lower()
    if fb_key not in _FALLBACK_POLICY_STR_TO_CODE:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Unsupported fallback_policy={fallback_policy!r}.")
    fb_code = _FALLBACK_POLICY_STR_TO_CODE[fb_key]

    pm_key = str(parallel_mode).strip().lower()
    if pm_key not in _PARALLEL_MODE_STR_TO_CODE:
        _fail(epc.EPC_ERR_BAD_VARIANT, f"Unsupported parallel_mode={parallel_mode!r}.")
    pm_code = _PARALLEL_MODE_STR_TO_CODE[pm_key]

    # Resolve/deduplicate blobs (embed_mode=1) or write/validate relative sidecars (embed_mode=0).
    blobs: list[EpV6PkgBlob] = []
    blob_dedup: dict[tuple[int, int, bytes], int] = {}
    variant_entries: list[EpVariantEntry] = []
    union_req_features = 0
    shard_base_pkgs: dict[int, bytes] = {}

    if not embed_blobs and sidecar_dir is None:
        _fail(
            epc.EPC_ERR_INVALID_PATH,
            "ep_embed_mode=0 requires sidecar_dir (output ONNX model directory) for relative sidecars.",
        )

    for v_idx, vs in enumerate(variants):
        pkg_raw = bytes(vs.pkg_bytes)
        _tot, req_feats = _check_v6_pkg_header_bytes(
            pkg_raw, context=f"variant[{v_idx}]", err_code=epc.EPC_ERR_BAD_BLOB
        )
        union_req_features |= req_feats
        if int(vs.shard_index) not in shard_base_pkgs:
            shard_base_pkgs[int(vs.shard_index)] = pkg_raw

        pkg_crc = int(compute_crc32(pkg_raw))
        pkg_sha = hashlib.sha256(pkg_raw).digest()
        pkg_len = len(pkg_raw)

        v_flags = epc.EPC_VARIANT_FLAG_EMBEDDED if embed_blobs else epc.EPC_VARIANT_FLAG_EXTERNAL
        if vs.shared_weights:
            v_flags |= epc.EPC_VARIANT_FLAG_SHARED_WEIGHTS

        if embed_blobs:
            dedup_key = (pkg_len, pkg_crc, pkg_sha)
            b_idx = blob_dedup.get(dedup_key)
            if b_idx is None:
                b_idx = len(blobs)
                blob_dedup[dedup_key] = b_idx
                blobs.append(
                    EpV6PkgBlob(
                        blob_index=b_idx,
                        pkg_crc32=pkg_crc,
                        pkg_byte_length=pkg_len,
                        pkg_sha256=pkg_sha,
                        pkg_bytes=pkg_raw,
                    )
                )
            sidecar_rel = ""
        else:
            b_idx = epc.EPC_INDEX_NONE_U16
            assert sidecar_dir is not None
            if vs.sidecar_rel_path:
                sidecar_rel = validate_relative_sidecar_path(vs.sidecar_rel_path, base_dir=sidecar_dir)
                pkg_dst = Path(sidecar_dir).resolve() / sidecar_rel
                if not pkg_dst.is_file():
                    pkg_dst.parent.mkdir(parents=True, exist_ok=True)
                    pkg_dst.write_bytes(pkg_raw)
            else:
                prefix = f"{sidecar_subdir.strip('/')}/" if sidecar_subdir.strip("/") else ""
                sidecar_rel = validate_relative_sidecar_path(
                    f"{prefix}{safe_stem}_v{v_idx}.pkg.bin",
                    base_dir=sidecar_dir,
                )
                pkg_dst = Path(sidecar_dir).resolve() / sidecar_rel
                pkg_dst.parent.mkdir(parents=True, exist_ok=True)
                pkg_dst.write_bytes(pkg_raw)

        variant_entries.append(
            EpVariantEntry(
                variant_index=v_idx,
                role=int(vs.role),
                shard_index=int(vs.shard_index),
                shard_count=int(vs.shard_count),
                m_val=int(vs.m_val),
                flags=v_flags,
                blob_index=b_idx,
                pkg_crc32=pkg_crc,
                pkg_byte_offset=0,
                pkg_byte_length=pkg_len,
                pkg_sha256=pkg_sha,
                required_features_lo=req_feats & 0xFFFFFFFF,
                sidecar_path=sidecar_rel,
            )
        )

    # Canonicalize negative slice axes against output rank when possible.
    resolved_out_map: list[EpOutMapEntry] = []
    for om in out_map:
        ax = int(om.axis)
        if int(om.mode) == epc.EPC_OUT_MAP_MODE_SLICE_AXIS and ax < 0 and int(om.out_idx) < len(outputs):
            vi_dims, _ = _vi_shape_and_dtype(outputs[int(om.out_idx)], vi_map)
            if vi_dims is not None and -len(vi_dims) <= ax < 0:
                ax = len(vi_dims) + ax
        resolved_out_map.append(
            EpOutMapEntry(
                out_idx=int(om.out_idx),
                mode=int(om.mode),
                axis=ax & 0xFFFFFFFF,
                slice_offset=int(om.slice_offset),
                slice_length=int(om.slice_length),
            )
        )

    if int(num_shards) > 1:
        ordered_shard_pkgs = [shard_base_pkgs[s] for s in range(int(num_shards))]
        ios = _extract_sharded_io_descs(
            input_names=inputs,
            output_names=outputs,
            shard_base_pkgs=ordered_shard_pkgs,
            shard_in_offsets=shard_in_offsets,
            shard_in_indices=shard_in_indices,
            shard_out_offsets=shard_out_offsets,
            out_map=resolved_out_map,
            vi_map=vi_map,
            wrapper_fusion=wrapper_fusion,
        )
    else:
        ios = extract_io_descs_from_v6_package(
            shard_base_pkgs[0],
            input_names=inputs,
            output_names=outputs,
            vi_map=vi_map,
            wrapper_fusion=wrapper_fusion,
        )

    hw_fp = EpHwFingerprint.from_hw_config(
        hw_config,
        required_features=union_req_features,
        hw_config_id=hw_config_id,
    )
    vt = EpVariantTable(
        num_shards=int(num_shards),
        num_m_tiers=int(num_m_tiers),
        parallel_mode=pm_code,
        fallback_policy=fb_code,
        strip_batch_enable=1 if strip_batch_enable else 0,
        batch_split_max_chunk=int(batch_split_max_chunk),
        out_map=tuple(resolved_out_map),
        shard_in_offsets=tuple(int(x) for x in shard_in_offsets),
        shard_in_indices=tuple(int(x) for x in shard_in_indices),
        shard_out_offsets=tuple(int(x) for x in shard_out_offsets),
        variants=tuple(variant_entries),
    )

    pm_flags = epc.EPC_PART_META_FLAG_MAIN_CONTEXT
    if max_size is not None:
        pm_flags |= epc.EPC_PART_META_FLAG_HAS_MAX_SIZE
    part_meta = EpPartitionMeta(
        max_size=0 if max_size is None else int(max_size),
        partition_name=p_name,
        onnx_model_filename=onnx_model_filename,
        ep_sdk_version=sdk_ver,
        notes=str(notes),
        flags=pm_flags,
    )

    payload_bytes = serialize_ep_context_payload(
        hw_fingerprint=hw_fp,
        ios=ios,
        variant_table=vt,
        blobs=blobs,
        wrapper_fusion=wrapper_fusion,
        partition_meta=part_meta,
        embed_blobs=embed_blobs,
    )

    env_sidecar_rel: str | None = None
    if not embed_blobs:
        prefix = f"{sidecar_subdir.strip('/')}/" if sidecar_subdir.strip("/") else ""
        env_sidecar_rel = f"{prefix}{safe_stem}.epctx.bin"

    return build_ep_context_node(
        inputs=inputs,
        outputs=outputs,
        payload_bytes=payload_bytes,
        embed_mode=mode,
        node_name=str(node_name),
        hardware_architecture=hw_fp.hw_arch_str,
        partition_name=p_name,
        onnx_model_filename=onnx_model_filename,
        ep_sdk_version=sdk_ver,
        notes=str(notes),
        max_size=max_size,
        sidecar_rel_path=env_sidecar_rel,
        sidecar_dir=sidecar_dir,
    )


def _resolve_external_pkg_for_conversion(
    rel_attr_path: str,
    *,
    pkgs_dir: Path | str | None,
    sidecar_dir: Path | str | None,
) -> tuple[bytes, str | None]:
    """Load an external `.pkg.bin` referenced by a `LiteNPUSubgraph` attribute and compute model-dir relative path."""
    rel_clean = validate_relative_sidecar_path(rel_attr_path)
    candidates: list[Path] = []
    if pkgs_dir is not None:
        candidates.append(Path(pkgs_dir).resolve() / rel_clean)
    if sidecar_dir is not None:
        candidates.append(Path(sidecar_dir).resolve() / rel_clean)
        candidates.append(Path(sidecar_dir).resolve() / "pkgs" / rel_clean)
    found: Path | None = None
    for cand in candidates:
        if cand.is_file():
            found = cand.resolve()
            break
    if found is None:
        _fail(epc.EPC_ERR_BAD_BLOB, f"Could not locate external v6 package {rel_clean!r} during EPContext conversion.")
    assert found is not None
    pkg_bytes = found.read_bytes()
    model_rel: str | None = None
    if sidecar_dir is not None:
        sd_res = Path(sidecar_dir).resolve()
        if found.is_relative_to(sd_res):
            model_rel = validate_relative_sidecar_path(found.relative_to(sd_res).as_posix(), base_dir=sd_res)
    return pkg_bytes, model_rel


def convert_litenpu_subgraph_node_to_ep_context(
    node: onnx.NodeProto,
    *,
    hw_config: HardwareConfig,
    vi_map: Mapping[str, onnx.ValueInfoProto] | None = None,
    embed_mode: int = epc.EPC_EMBED_MODE_EMBEDDED,
    sidecar_dir: Path | str | None = None,
    pkgs_dir: Path | str | None = None,
    sidecar_subdir: str = "epctx",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    hw_config_id: int = 0,
    max_size: int | None = None,
    partition_name: str | None = None,
) -> onnx.NodeProto:
    """Convert a `com.litenpu::LiteNPUSubgraph` node into a canonical `com.microsoft::EPContext` node."""
    if str(node.domain) != LITENPU_CUSTOM_OP_DOMAIN or str(node.op_type) != LITENPU_CUSTOM_OP_NAME:
        _fail(
            epc.EPC_ERR_BAD_ATTR,
            f"Expected {LITENPU_CUSTOM_OP_DOMAIN}::{LITENPU_CUSTOM_OP_NAME}, got {node.domain}::{node.op_type}.",
        )
    amap = _node_attr_map(node)
    fallback_policy = _attr_str_val(amap, "fallback_policy", "disabled") or "disabled"
    strip_batch_enable = bool(_attr_int_val(amap, "strip_batch_enable", 0))
    batch_split_max_chunk = int(_attr_int_val(amap, "batch_split_max_chunk", 16) or 16)
    num_shards = int(_attr_int_val(amap, "num_shards", 1) or 1)
    parallel_mode = _attr_str_val(amap, "parallel_mode", PARALLEL_MODE_NONE) or PARALLEL_MODE_NONE

    prefill_tiers = _attr_ints_val(amap, "prefill_m_tiers")
    num_m_tiers = 0
    if prefill_tiers is not None:
        if not prefill_tiers or any(m < 2 for m in prefill_tiers):
            _fail(epc.EPC_ERR_BAD_VARIANT, f"Invalid prefill_m_tiers={prefill_tiers!r}.")
        for a, b in zip(prefill_tiers, prefill_tiers[1:]):
            if a >= b:
                _fail(epc.EPC_ERR_BAD_VARIANT, f"prefill_m_tiers must be strictly ascending: {prefill_tiers!r}.")
        num_m_tiers = 1 + len(prefill_tiers)
        if num_m_tiers > epc.EPC_MAX_M_TIERS:
            _fail(epc.EPC_ERR_LIMIT_EXCEEDED, f"Total M-tiers {num_m_tiers} exceeds EPC_MAX_M_TIERS ({epc.EPC_MAX_M_TIERS}).")

    wrapper_fusion = extract_wrapper_fusion_from_node(node)

    out_map_entries: list[EpOutMapEntry] = []
    shard_in_offsets: list[int] = []
    shard_in_indices: list[int] = []
    shard_out_offsets: list[int] = []
    variants: list[SubgraphVariantSpec] = []

    if num_shards >= 2:
        shard_in_offsets = _attr_ints_val(amap, "shard_in_offsets") or []
        shard_in_indices = _attr_ints_val(amap, "shard_in_indices") or []
        shard_out_offsets = _attr_ints_val(amap, "shard_out_offsets") or []
        raw_out_map = _attr_ints_val(amap, "shard_out_map") or []
        if (len(raw_out_map) % OUT_MAP_TUPLE_LEN) != 0:
            _fail(epc.EPC_ERR_BAD_VARIANT, "shard_out_map length is not a multiple of 5.")
        for k in range(0, len(raw_out_map), OUT_MAP_TUPLE_LEN):
            out_map_entries.append(
                EpOutMapEntry(
                    out_idx=int(raw_out_map[k]),
                    mode=int(raw_out_map[k + 1]),
                    axis=int(raw_out_map[k + 2]),
                    slice_offset=int(raw_out_map[k + 3]),
                    slice_length=int(raw_out_map[k + 4]),
                )
            )
        for s_i in range(num_shards):
            s_bytes = _attr_raw_bytes_val(amap, f"shard_{s_i}_pkg_tensor")
            s_rel: str | None = None
            if s_bytes is None:
                s_path_attr = _attr_str_val(amap, f"shard_{s_i}_pkg_path")
                if s_path_attr is None:
                    _fail(epc.EPC_ERR_BAD_BLOB, f"Missing shard_{s_i} package tensor/path on {node.name!r}.")
                s_bytes, s_rel = _resolve_external_pkg_for_conversion(
                    s_path_attr, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir
                )
            base_digest = _v6_pkg_weights_epilogue_digest(s_bytes)

            if prefill_tiers is not None:
                t_paths = _attr_strings_val(amap, f"shard_{s_i}_tier_paths")
                if t_paths is None:
                    t_paths = []
                    for t_i in range(len(prefill_tiers)):
                        tp = _attr_str_val(amap, f"shard_{s_i}_tier_{t_i}_path")
                        if tp is None:
                            _fail(epc.EPC_ERR_BAD_VARIANT, f"Missing shard_{s_i}_tier_{t_i}_path.")
                        t_paths.append(tp)
                if len(t_paths) != len(prefill_tiers):
                    _fail(epc.EPC_ERR_BAD_VARIANT, f"shard_{s_i} tier path count mismatch.")
                variants.append(
                    SubgraphVariantSpec(
                        pkg_bytes=s_bytes,
                        role=epc.EPC_VARIANT_ROLE_DECODE,
                        shard_index=s_i,
                        shard_count=num_shards,
                        m_val=1,
                        sidecar_rel_path=s_rel,
                        shared_weights=True,
                    )
                )
                for m_val, tp in zip(prefill_tiers, t_paths):
                    tb, tr = _resolve_external_pkg_for_conversion(tp, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir)
                    same_w = base_digest is not None and base_digest == _v6_pkg_weights_epilogue_digest(tb)
                    variants.append(
                        SubgraphVariantSpec(
                            pkg_bytes=tb,
                            role=epc.EPC_VARIANT_ROLE_PREFILL_TIER,
                            shard_index=s_i,
                            shard_count=num_shards,
                            m_val=int(m_val),
                            sidecar_rel_path=tr,
                            shared_weights=same_w,
                        )
                    )
            else:
                pre_bytes = _attr_raw_bytes_val(amap, f"shard_{s_i}_prefill_tensor")
                pre_rel: str | None = None
                if pre_bytes is None:
                    pre_path = _attr_str_val(amap, f"shard_{s_i}_prefill_path")
                    if pre_path:
                        pre_bytes, pre_rel = _resolve_external_pkg_for_conversion(
                            pre_path, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir
                        )
                if pre_bytes is not None:
                    same_w = base_digest is not None and base_digest == _v6_pkg_weights_epilogue_digest(pre_bytes)
                    variants.append(
                        SubgraphVariantSpec(
                            pkg_bytes=s_bytes,
                            role=epc.EPC_VARIANT_ROLE_DECODE,
                            shard_index=s_i,
                            shard_count=num_shards,
                            m_val=max(1, _infer_pkg_m_val(s_bytes)),
                            sidecar_rel_path=s_rel,
                            shared_weights=same_w,
                        )
                    )
                    variants.append(
                        SubgraphVariantSpec(
                            pkg_bytes=pre_bytes,
                            role=epc.EPC_VARIANT_ROLE_PREFILL,
                            shard_index=s_i,
                            shard_count=num_shards,
                            m_val=max(1, _infer_pkg_m_val(pre_bytes)),
                            sidecar_rel_path=pre_rel,
                            shared_weights=same_w,
                        )
                    )
                else:
                    variants.append(
                        SubgraphVariantSpec(
                            pkg_bytes=s_bytes,
                            role=epc.EPC_VARIANT_ROLE_DEFAULT,
                            shard_index=s_i,
                            shard_count=num_shards,
                            m_val=0,
                            sidecar_rel_path=s_rel,
                            shared_weights=False,
                        )
                    )
    else:
        base_bytes = _attr_raw_bytes_val(amap, "litenpu_pkg_tensor", "litenpu_pkg_blob")
        base_rel: str | None = None
        if base_bytes is None:
            pkg_path_attr = _attr_str_val(amap, "litenpu_pkg_path")
            if pkg_path_attr is None:
                _fail(epc.EPC_ERR_BAD_BLOB, f"Missing litenpu_pkg_tensor/blob/path on {node.name!r}.")
            base_bytes, base_rel = _resolve_external_pkg_for_conversion(
                pkg_path_attr, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir
            )
        base_digest = _v6_pkg_weights_epilogue_digest(base_bytes)

        if prefill_tiers is not None:
            t_paths = _attr_strings_val(amap, "litenpu_pkg_tier_paths")
            if t_paths is None:
                t_paths = []
                for t_i in range(len(prefill_tiers)):
                    tp = _attr_str_val(amap, f"litenpu_pkg_tier_{t_i}_path")
                    if tp is None:
                        _fail(epc.EPC_ERR_BAD_VARIANT, f"Missing litenpu_pkg_tier_{t_i}_path.")
                    t_paths.append(tp)
            if len(t_paths) != len(prefill_tiers):
                _fail(epc.EPC_ERR_BAD_VARIANT, "litenpu_pkg_tier_paths count != len(prefill_m_tiers).")
            variants.append(
                SubgraphVariantSpec(
                    pkg_bytes=base_bytes,
                    role=epc.EPC_VARIANT_ROLE_DECODE,
                    shard_index=0,
                    shard_count=1,
                    m_val=1,
                    sidecar_rel_path=base_rel,
                    shared_weights=True,
                )
            )
            for m_val, tp in zip(prefill_tiers, t_paths):
                tb, tr = _resolve_external_pkg_for_conversion(tp, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir)
                same_w = base_digest is not None and base_digest == _v6_pkg_weights_epilogue_digest(tb)
                variants.append(
                    SubgraphVariantSpec(
                        pkg_bytes=tb,
                        role=epc.EPC_VARIANT_ROLE_PREFILL_TIER,
                        shard_index=0,
                        shard_count=1,
                        m_val=int(m_val),
                        sidecar_rel_path=tr,
                        shared_weights=same_w,
                    )
                )
        else:
            pre_bytes = _attr_raw_bytes_val(amap, "litenpu_pkg_prefill_tensor")
            pre_rel: str | None = None
            if pre_bytes is None:
                pre_path = _attr_str_val(amap, "litenpu_pkg_prefill_path")
                if pre_path:
                    pre_bytes, pre_rel = _resolve_external_pkg_for_conversion(
                        pre_path, pkgs_dir=pkgs_dir, sidecar_dir=sidecar_dir
                    )
            if pre_bytes is not None:
                same_w = base_digest is not None and base_digest == _v6_pkg_weights_epilogue_digest(pre_bytes)
                if parallel_mode == PARALLEL_MODE_NONE and strip_batch_enable:
                    parallel_mode = PARALLEL_MODE_ROW_STRIP
                variants.append(
                    SubgraphVariantSpec(
                        pkg_bytes=base_bytes,
                        role=epc.EPC_VARIANT_ROLE_DECODE,
                        shard_index=0,
                        shard_count=1,
                        m_val=max(1, _infer_pkg_m_val(base_bytes)),
                        sidecar_rel_path=base_rel,
                        shared_weights=same_w,
                    )
                )
                variants.append(
                    SubgraphVariantSpec(
                        pkg_bytes=pre_bytes,
                        role=epc.EPC_VARIANT_ROLE_PREFILL,
                        shard_index=0,
                        shard_count=1,
                        m_val=max(1, _infer_pkg_m_val(pre_bytes)),
                        sidecar_rel_path=pre_rel,
                        shared_weights=same_w,
                    )
                )
            else:
                variants.append(
                    SubgraphVariantSpec(
                        pkg_bytes=base_bytes,
                        role=epc.EPC_VARIANT_ROLE_DEFAULT,
                        shard_index=0,
                        shard_count=1,
                        m_val=0,
                        sidecar_rel_path=base_rel,
                        shared_weights=False,
                    )
                )

    return build_ep_context_node_from_subgraph(
        inputs=list(node.input),
        outputs=list(node.output),
        variants=variants,
        hw_config=hw_config,
        vi_map=vi_map,
        embed_mode=embed_mode,
        node_name=str(node.name or "LiteNPUSubgraph_0"),
        partition_name=partition_name if partition_name is not None else str(node.name or "LiteNPUSubgraph_0"),
        fallback_policy=fallback_policy,
        parallel_mode=parallel_mode,
        num_shards=num_shards,
        num_m_tiers=num_m_tiers,
        strip_batch_enable=strip_batch_enable,
        batch_split_max_chunk=batch_split_max_chunk,
        out_map=out_map_entries,
        shard_in_offsets=shard_in_offsets,
        shard_in_indices=shard_in_indices,
        shard_out_offsets=shard_out_offsets,
        wrapper_fusion=wrapper_fusion,
        sidecar_dir=sidecar_dir,
        sidecar_subdir=sidecar_subdir,
        onnx_model_filename=onnx_model_filename,
        ep_sdk_version=ep_sdk_version,
        notes=notes,
        hw_config_id=hw_config_id,
        max_size=max_size,
    )


def convert_litenpu_model_to_ep_context(
    model: onnx.ModelProto,
    *,
    hw_config: HardwareConfig,
    embed_mode: int = epc.EPC_EMBED_MODE_EMBEDDED,
    sidecar_dir: Path | str | None = None,
    pkgs_dir: Path | str | None = None,
    sidecar_subdir: str = "epctx",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    hw_config_id: int = 0,
    max_size: int | None = None,
) -> onnx.ModelProto:
    """Replace all `com.litenpu::LiteNPUSubgraph` nodes in `model` with standard `com.microsoft::EPContext` nodes."""
    out_model = deepcopy(model)
    vi_map: dict[str, onnx.ValueInfoProto] = {}
    for vi in (
        list(out_model.graph.input)
        + list(out_model.graph.value_info)
        + list(out_model.graph.output)
    ):
        if vi.name and vi.name not in vi_map:
            vi_map[vi.name] = vi

    converted_count = 0
    new_nodes: list[onnx.NodeProto] = []
    for nd in out_model.graph.node:
        if str(nd.domain) == LITENPU_CUSTOM_OP_DOMAIN and str(nd.op_type) == LITENPU_CUSTOM_OP_NAME:
            fallback_name = str(nd.name) if nd.name else f"LiteNPUSubgraph_{converted_count}"
            ep_nd = convert_litenpu_subgraph_node_to_ep_context(
                nd,
                hw_config=hw_config,
                vi_map=vi_map,
                embed_mode=embed_mode,
                sidecar_dir=sidecar_dir,
                pkgs_dir=pkgs_dir,
                sidecar_subdir=sidecar_subdir,
                onnx_model_filename=onnx_model_filename,
                ep_sdk_version=ep_sdk_version,
                notes=notes,
                hw_config_id=hw_config_id,
                max_size=max_size,
                partition_name=fallback_name,
            )
            new_nodes.append(ep_nd)
            converted_count += 1
        else:
            new_nodes.append(nd)

    if converted_count > 0:
        out_model.graph.ClearField("node")
        out_model.graph.node.extend(new_nodes)
        kept_opsets = [op for op in out_model.opset_import if str(op.domain) != LITENPU_CUSTOM_OP_DOMAIN]
        if not any(str(op.domain) == epc.EPC_ONNX_DOMAIN for op in kept_opsets):
            kept_opsets.append(helper.make_opsetid(epc.EPC_ONNX_DOMAIN, 1))
        out_model.ClearField("opset_import")
        out_model.opset_import.extend(kept_opsets)
    return out_model


__all__ = [
    "DEFAULT_OUTPUT_FORMAT",
    "EpContextError",
    "EpContextPayload",
    "EpHwFingerprint",
    "EpIoDesc",
    "EpOutMapEntry",
    "EpPartitionMeta",
    "EpV6PkgBlob",
    "EpVariantEntry",
    "EpVariantTable",
    "EpWrapperFusion",
    "EpWrapperOutBias",
    "OUTPUT_FORMATS",
    "SubgraphVariantSpec",
    "build_ep_context_model",
    "build_ep_context_node",
    "build_ep_context_node_from_subgraph",
    "convert_litenpu_model_to_ep_context",
    "convert_litenpu_subgraph_node_to_ep_context",
    "extract_io_descs_from_v6_package",
    "extract_variant_pkg_bytes",
    "extract_wrapper_fusion_from_node",
    "format_hardware_architecture",
    "is_litenpu_ep_context_node",
    "load_ep_context_from_node",
    "normalize_output_format",
    "parse_and_validate_ep_context_payload",
    "serialize_ep_context_payload",
    "validate_embed_mode",
    "validate_ep_context_node_attrs",
    "validate_relative_sidecar_path",
]
