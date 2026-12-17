#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A pure layout primitive algebra tests (C primitives vs independent Python reference).

Scope / parity contract
-----------------------
These tests compile ``driver/common/litenpu_layout.c`` together with its approved
primitive helper module ``driver/common/litenpu_layout_f32.c`` and
helper module ``driver/common/litenpu_layout_view.c`` into a small shared library under
``build/refactor/P3A/contract_tests_2`` and exercise every exported primitive through
``ctypes``.  Expected results are computed by an *independent* pure-Python reference in
this test file (no compiler emulator/layout module reuse).

Parity scope (matching the documented semantics in
``driver/include/internal/litenpu_layout.h``, declaration-only
``driver/include/internal/litenpu_layout_view.h``, ``driver/common/litenpu_layout.c``,
``driver/common/litenpu_layout_f32.c`` and ``driver/common/litenpu_layout_view.c``):

* canonical ``lp_tensor_desc_t`` / ``lp_quant_desc_t`` wire layout (sizes/offsets checked
  against ``spec/plan_contract.json`` and the generated C contract header);
* closed dtype set (INT8/UINT8/INT16/INT32 packed INT4/UINT4 FP16/BF16/FP32),
  row-major dense, explicit byte strides, element strides, ``row_stride_bytes`` and
  ``offset_bytes``; layout kinds RAW / PADDED_ROW / ONCHIP are supported and
  TILED_BLOCKED transforms deterministically return UNSUPPORTED_OP;
* integer element conversions use saturating clamp to the destination dtype range
  (same ranges/two's-complement packing as the compiler/emulator contract); matching
  dtypes copy raw element bits (including float raw copies);
* quantize/dequantize are unit-scale integer primitives with zero-point offset
  (``LP_QUANT_NONE`` uses zero point 0; saturation to closed destination integer dtype;
  packed 4-bit little nibble order);
* row padding and tail fills use deterministic little-endian byte patterns; row padding
  for explicit custom byte/element strides is only defined where the descriptor can
  express canonical row padding;
* im2col covers 3-D HWC / 4-D NHWC inputs into 2-D ``[M,K]`` (symmetric / asymmetric
  geometry selection and padded-M rows), 3-D ``[OH,OW,K]`` and 4-D ``[N,OH,OW,K]``
  outputs, zero-filling out-of-window/padded/K-tail positions;
* pad covers rank-2 ``[H,W]``, rank-3 ``[H,W,C]`` and rank-4 ``[N,H,W,C]`` spatial
  padding with saturating ``pad_value`` and larger-than-required destinations.

Not in parity scope: non-unit quantization scales (live in CONSTANTS and are applied by
callers), TILED_BLOCKED tile geometry (not present in the frozen descriptor), custom
strides on packed 4-bit descriptors (rejected UNSUPPORTED_OP), and atomic/overlapping
in-place buffers other than the documented square rank-2 transpose.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu import common  # noqa: E402
from litenpu.common import get_build_dir, get_tool_env  # noqa: E402


# Contract Error Codes (from the single spec source, cross-checked against C return values) -------------

_SPEC = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
_ERR = _SPEC["errors"]
LP_OK = int(_ERR["OK"])
LP_ERR_NULL_PTR = int(_ERR["NULL_PTR"])
LP_ERR_UNSUPPORTED_OP = int(_ERR["UNSUPPORTED_OP"])
LP_ERR_UNSUPPORTED_DTYPE = int(_ERR["UNSUPPORTED_DTYPE"])
LP_ERR_BOUNDS = int(_ERR["BOUNDS"])
LP_ERR_INVALID_ARG = int(_ERR["INVALID_ARG"])
LP_ERR_BAD_PLAN = int(_ERR["BAD_PLAN"])

# Local closed dtype table (numeric codes frozen in litenpu_package.h; independent of DType helpers).
# code: (bits, elem_bytes, packed4, is_signed, is_int, is_float, (qmin, qmax))
_DTYPE_INFO: dict[int, tuple[int, int, bool, bool, bool, bool, tuple[int, int] | None]] = {
    0x01: (8, 1, False, True, True, False, (-128, 127)),
    0x02: (8, 1, False, False, True, False, (0, 255)),
    0x03: (16, 2, False, True, True, False, (-32768, 32767)),
    0x04: (32, 4, False, True, True, False, (-2147483648, 2147483647)),
    0x05: (4, 0, True, True, True, False, (-8, 7)),
    0x06: (4, 0, True, False, True, False, (0, 15)),
    0x07: (16, 2, False, False, False, True, None),
    0x08: (16, 2, False, False, False, True, None),
    0x09: (32, 4, False, False, False, True, None),
}
_DTYPE_INT8 = 0x01
_DTYPE_UINT8 = 0x02
_DTYPE_INT16 = 0x03
_DTYPE_INT32 = 0x04
_DTYPE_INT4 = 0x05
_DTYPE_UINT4 = 0x06
_DTYPE_FP16 = 0x07
_DTYPE_BF16 = 0x08
_DTYPE_FP32 = 0x09

_LAYOUT_RAW = 0
_LAYOUT_PADDED_ROW = 1
_LAYOUT_TILED_BLOCKED = 2
_LAYOUT_ONCHIP = 3

_QUANT_NONE = 0
_QUANT_PER_TENSOR_AFFINE = 1
_QUANT_PER_TENSOR_SYM = 2
_QUANT_PER_CHANNEL_SYM = 3
_QUANT_GROUP_SYM = 4
_VALID_GROUP_SIZES = (16, 32, 64, 128)

_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF


# C Wire Structures (must match generated C/Python snapshot) -------------------------------------------

class CQuantDesc(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint16),
        ("zero_point", ctypes.c_int32),
        ("scale_ref", ctypes.c_uint32),
        ("scale_count", ctypes.c_uint32),
        ("channel_offset", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("group_scale_ref", ctypes.c_uint32),
        ("zp_ref", ctypes.c_uint32),
    ]


class CMemorySpan(ctypes.Structure):
    _fields_ = [
        ("buffer_slot", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("byte_offset", ctypes.c_uint32),
        ("byte_len", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class CTensorDesc(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint64),
        ("offset_bytes", ctypes.c_uint32),
        ("row_stride_bytes", ctypes.c_uint32),
        ("valid_m", ctypes.c_uint32),
        ("valid_n", ctypes.c_uint32),
        ("valid_k", ctypes.c_uint32),
        ("dtype", ctypes.c_uint8),
        ("layout_kind", ctypes.c_uint8),
        ("ndim", ctypes.c_uint8),
        ("span_count", ctypes.c_uint8),
        ("quant", CQuantDesc),
        ("flags", ctypes.c_uint32),
        ("source_op_index", ctypes.c_uint16),
        ("name_ref", ctypes.c_uint16),
        ("dims", ctypes.c_uint32 * 6),
        ("elem_strides", ctypes.c_uint32 * 6),
        ("byte_strides", ctypes.c_uint32 * 6),
        ("spans", CMemorySpan * 4),
    ]


def make_desc(
    *,
    dtype: int = _DTYPE_INT8,
    layout: int = _LAYOUT_RAW,
    ndim: int | None = None,
    dims: tuple[int, ...] = (2, 3),
    valid_m: int = 0,
    valid_n: int = 0,
    valid_k: int = 0,
    offset_bytes: int = 0,
    row_stride_bytes: int = 0,
    byte_strides: tuple[int, ...] = (),
    elem_strides: tuple[int, ...] = (),
    quant_mode: int = _QUANT_NONE,
    quant_flags: int = 0,
    quant_reserved0: int = 0,
    zero_point: int = 0,
    scale_ref: int = 0,
    scale_count: int = 0,
    channel_offset: int = 0,
    group_size: int = 0,
    group_scale_ref: int = 0,
    zp_ref: int = 0,
    spans: tuple[tuple[int, int, int, int, int], ...] = (),
    span_count: int | None = None,
    flags: int = 0,
) -> CTensorDesc:
    desc = CTensorDesc()
    desc.dtype = dtype
    desc.layout_kind = layout
    if ndim is None:
        ndim = len(dims)
    desc.ndim = ndim
    desc.offset_bytes = offset_bytes
    desc.row_stride_bytes = row_stride_bytes
    desc.valid_m = valid_m
    desc.valid_n = valid_n
    desc.valid_k = valid_k
    desc.flags = flags
    desc.name_ref = 0xFFFF
    desc.source_op_index = 0xFFFF
    for idx, value in enumerate(dims):
        desc.dims[idx] = value
    for idx, value in enumerate(byte_strides):
        desc.byte_strides[idx] = value
    for idx, value in enumerate(elem_strides):
        desc.elem_strides[idx] = value
    desc.quant.mode = quant_mode
    desc.quant.flags = quant_flags
    desc.quant.reserved0 = quant_reserved0
    desc.quant.zero_point = zero_point
    desc.quant.scale_ref = scale_ref
    desc.quant.scale_count = scale_count
    desc.quant.channel_offset = channel_offset
    desc.quant.group_size = group_size
    desc.quant.group_scale_ref = group_scale_ref
    desc.quant.zp_ref = zp_ref
    actual_spans = len(spans) if span_count is None else span_count
    desc.span_count = actual_spans
    for idx, (slot, sflags, off, length, reserved) in enumerate(spans):
        if idx >= 4:
            break
        desc.spans[idx].buffer_slot = slot
        desc.spans[idx].flags = sflags
        desc.spans[idx].byte_offset = off
        desc.spans[idx].byte_len = length
        desc.spans[idx].reserved = reserved
    return desc


def make_quant(
    *,
    mode: int = _QUANT_NONE,
    zero_point: int = 0,
    group_size: int = 0,
    reserved0: int = 0,
    flags: int = 0,
) -> CQuantDesc:
    quant = CQuantDesc()
    quant.mode = mode
    quant.flags = flags
    quant.reserved0 = reserved0
    quant.zero_point = zero_point
    quant.group_size = group_size
    return quant


# Independent Python Reference Model --------------------------------------------------------------------

class RefFail(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"reference failure code {code}")
        self.code = int(code)


def _dtype_info(dtype: int):
    if dtype not in _DTYPE_INFO:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    return _DTYPE_INFO[dtype]


def _c_sat(value: int, dtype: int) -> int:
    info = _dtype_info(dtype)
    qrange = info[6]
    assert qrange is not None
    lo, hi = qrange
    if value < lo:
        return lo
    if value > hi:
        return hi
    return int(value)


def _prod_u64(values: list[int]) -> int:
    product = 1
    for value in values:
        if value != 0 and product > _U64_MAX // value:
            raise RefFail(LP_ERR_BOUNDS)
        product *= value
    return product


def _resolve_dims(desc: CTensorDesc) -> tuple[int, list[int]]:
    raw_dims = [int(desc.dims[i]) for i in range(6)]
    ndim = int(desc.ndim)
    if ndim > 0:
        return ndim, raw_dims[:ndim]
    if any(raw_dims):
        n = 0
        out: list[int] = []
        while n < 6 and raw_dims[n] != 0:
            out.append(raw_dims[n])
            n += 1
        if n == 0:
            return 1, [raw_dims[0]]
        return n, out
    vm, vn, vk = int(desc.valid_m), int(desc.valid_n), int(desc.valid_k)
    if vm != 0 or vn != 0 or vk != 0:
        if vk != 0:
            return 3, [vm if vm != 0 else 1, vn if vn != 0 else 1, vk]
        if vn != 0:
            return 2, [vm if vm != 0 else 1, vn]
        return 1, [vm]
    return 0, []


def _resolve_valid(ndim: int, dims: list[int], desc: CTensorDesc) -> list[int]:
    valid = list(dims)
    vm, vn, vk = int(desc.valid_m), int(desc.valid_n), int(desc.valid_k)
    if vm != 0:
        if vm > dims[0]:
            raise RefFail(LP_ERR_BOUNDS)
        valid[0] = vm
    if ndim >= 2:
        if vn != 0:
            if vn > dims[1]:
                raise RefFail(LP_ERR_BOUNDS)
            valid[1] = vn
        elif ndim == 2 and vk != 0:
            if vk > dims[1]:
                raise RefFail(LP_ERR_BOUNDS)
            valid[1] = vk
    if ndim >= 3 and vk != 0:
        if vk > dims[2]:
            raise RefFail(LP_ERR_BOUNDS)
        valid[2] = vk
    return valid


def ref_validate(desc: CTensorDesc | None, constants_bytes: int) -> int:
    if desc is None:
        return LP_ERR_NULL_PTR
    if int(desc.dtype) not in _DTYPE_INFO:
        return LP_ERR_UNSUPPORTED_DTYPE
    if int(desc.layout_kind) > _LAYOUT_ONCHIP:
        return LP_ERR_BAD_PLAN
    if int(desc.ndim) > 6:
        return LP_ERR_BAD_PLAN
    if int(desc.span_count) > 4:
        return LP_ERR_BAD_PLAN
    for idx in range(min(int(desc.span_count), 4)):
        if int(desc.spans[idx].reserved) != 0:
            return LP_ERR_BAD_PLAN
    q = desc.quant
    if int(q.reserved0) != 0:
        return LP_ERR_BAD_PLAN
    if int(q.mode) > _QUANT_GROUP_SYM:
        return LP_ERR_BAD_PLAN
    gs = int(q.group_size)
    if gs != 0 and gs not in _VALID_GROUP_SIZES:
        return LP_ERR_BAD_PLAN
    if int(q.mode) == _QUANT_GROUP_SYM and gs == 0:
        return LP_ERR_BAD_PLAN
    sc = int(q.scale_count)
    if sc > 0:
        if int(q.scale_ref) + sc * 4 > constants_bytes:
            return LP_ERR_BAD_PLAN
    elif int(q.scale_ref) > constants_bytes:
        return LP_ERR_BAD_PLAN
    if int(q.group_scale_ref) > constants_bytes or int(q.zp_ref) > constants_bytes:
        return LP_ERR_BAD_PLAN
    try:
        ndim, dims = _resolve_dims(desc)
        if ndim > 6:
            return LP_ERR_BAD_PLAN
        if ndim == 0:
            return LP_OK
        _, elem_bytes, packed4, _, _, _, _ = _dtype_info(int(desc.dtype))
        _prod_u64(dims)
        _resolve_valid(ndim, dims, desc)
        if packed4:
            if ndim >= 2:
                trailing = _prod_u64(dims[1:])
                row_logical = (trailing + 1) // 2
                if row_logical > _U32_MAX:
                    return LP_ERR_BOUNDS
                if int(desc.row_stride_bytes) != 0 and int(desc.row_stride_bytes) < row_logical:
                    return LP_ERR_BOUNDS
            return LP_OK
        dense = [0] * ndim
        dense[ndim - 1] = elem_bytes
        for i in range(ndim - 1, 0, -1):
            prev = dense[i]
            if dims[i] != 0 and prev > _U64_MAX // dims[i]:
                return LP_ERR_BOUNDS
            val = prev * dims[i]
            if val > _U32_MAX:
                return LP_ERR_BOUNDS
            dense[i - 1] = val
        row_logical = dense[0] if ndim >= 2 else elem_bytes
        if ndim >= 2:
            if row_logical > _U32_MAX:
                return LP_ERR_BOUNDS
            if int(desc.row_stride_bytes) != 0 and int(desc.row_stride_bytes) < row_logical:
                return LP_ERR_BOUNDS
        # Element-stride byte products are bounded to u32 when populated.
        if not any(int(desc.byte_strides[i]) != 0 for i in range(ndim)):
            for i in range(ndim):
                if int(desc.elem_strides[i]) != 0:
                    if int(desc.elem_strides[i]) * elem_bytes > _U32_MAX:
                        return LP_ERR_BOUNDS
    except RefFail as exc:
        return exc.code
    return LP_OK


def _coords_from_linear(shape: list[int], linear: int) -> list[int]:
    coords = [0] * len(shape)
    rem = linear
    for idx in range(len(shape) - 1, -1, -1):
        d = shape[idx]
        if d == 0:
            raise RefFail(LP_ERR_INVALID_ARG)
        coords[idx] = rem % d
        rem //= d
    if rem != 0:
        raise RefFail(LP_ERR_BOUNDS)
    return coords


class RefView:
    def __init__(self, desc: CTensorDesc) -> None:
        self.desc = desc
        self.dtype = int(desc.dtype)
        (
            self.bits,
            self.elem_bytes,
            self.packed4,
            self.is_signed,
            self.is_int,
            self.is_float,
            self.qrange,
        ) = _dtype_info(self.dtype)
        self.layout_kind = int(desc.layout_kind)
        self.offset_bytes = int(desc.offset_bytes)
        self.row_stride = int(desc.row_stride_bytes)
        self.ndim, self.dims = _resolve_dims(desc)
        self.valid = _resolve_valid(self.ndim, self.dims, desc) if self.ndim > 0 else []
        if self.ndim == 0:
            self.count = 0
            self.byte_strides: list[int] = []
            self.row_logical_bytes = 0
            self.has_row_padding = False
            self.custom_strides = False
            return
        self.count = _prod_u64(self.dims)
        self.byte_strides = [0] * self.ndim
        self.row_logical_bytes = 0
        self.has_row_padding = False
        self.custom_strides = False
        if self.packed4:
            if self.ndim >= 2:
                trailing = _prod_u64(self.dims[1:])
                self.row_logical_bytes = (trailing + 1) // 2
                if self.row_stride != 0 and self.row_stride < self.row_logical_bytes:
                    raise RefFail(LP_ERR_BOUNDS)
                if self.row_stride != 0:
                    self.byte_strides[0] = self.row_stride
                    self.has_row_padding = self.row_stride > self.row_logical_bytes
            if any(int(desc.byte_strides[i]) != 0 or int(desc.elem_strides[i]) != 0 for i in range(self.ndim)):
                self.custom_strides = True
            return
        dense = [0] * self.ndim
        dense[self.ndim - 1] = self.elem_bytes
        for i in range(self.ndim - 1, 0, -1):
            dense[i - 1] = dense[i] * self.dims[i]
        self.row_logical_bytes = dense[0] if self.ndim >= 2 else self.elem_bytes
        if self.ndim >= 2 and self.row_stride != 0 and self.row_stride < self.row_logical_bytes:
            raise RefFail(LP_ERR_BOUNDS)
        any_byte = any(int(desc.byte_strides[i]) != 0 for i in range(self.ndim))
        any_elem = any(int(desc.elem_strides[i]) != 0 for i in range(self.ndim))
        if any_byte:
            for i in range(self.ndim):
                if int(desc.byte_strides[i]) != 0:
                    self.byte_strides[i] = int(desc.byte_strides[i])
                elif i == 0 and self.ndim >= 2 and self.row_stride != 0:
                    self.byte_strides[i] = self.row_stride
                else:
                    self.byte_strides[i] = dense[i]
            self.custom_strides = any(self.byte_strides[i] != dense[i] for i in range(self.ndim))
        elif any_elem:
            for i in range(self.ndim):
                if int(desc.elem_strides[i]) != 0:
                    cs = int(desc.elem_strides[i]) * self.elem_bytes
                    if cs > _U32_MAX:
                        raise RefFail(LP_ERR_BOUNDS)
                    self.byte_strides[i] = cs
                elif i == 0 and self.ndim >= 2 and self.row_stride != 0:
                    self.byte_strides[i] = self.row_stride
                else:
                    self.byte_strides[i] = dense[i]
            self.custom_strides = any(self.byte_strides[i] != dense[i] for i in range(self.ndim))
        else:
            self.byte_strides = list(dense)
            if self.ndim >= 2 and self.row_stride != 0:
                self.byte_strides[0] = self.row_stride
                self.custom_strides = self.byte_strides[0] != dense[0]
        if (
            self.ndim >= 2
            and self.row_stride != 0
            and self.row_stride > self.row_logical_bytes
            and all(self.byte_strides[i] == dense[i] for i in range(1, self.ndim))
            and int(desc.byte_strides[0]) == 0
            and int(desc.elem_strides[0]) == 0
        ):
            self.has_row_padding = True

    def require_layout(self) -> None:
        if self.layout_kind == _LAYOUT_TILED_BLOCKED:
            raise RefFail(LP_ERR_UNSUPPORTED_OP)
        if self.layout_kind not in (_LAYOUT_RAW, _LAYOUT_PADDED_ROW, _LAYOUT_ONCHIP):
            raise RefFail(LP_ERR_BAD_PLAN)

    def _offset_and_nibble(self, coords: list[int]) -> tuple[int, int]:
        if self.packed4:
            if self.custom_strides:
                raise RefFail(LP_ERR_UNSUPPORTED_OP)
            if self.ndim >= 2 and self.row_stride != 0:
                inner = 0
                stride = 1
                for i in range(self.ndim - 1, 0, -1):
                    inner += coords[i] * stride
                    stride *= self.dims[i]
                off = self.offset_bytes + coords[0] * self.row_stride + inner // 2
                return off, inner & 1
            linear = 0
            stride = 1
            for i in range(self.ndim - 1, -1, -1):
                linear += coords[i] * stride
                stride *= self.dims[i]
            return self.offset_bytes + linear // 2, linear & 1
        off = self.offset_bytes
        for i in range(self.ndim):
            off += coords[i] * self.byte_strides[i]
        return off, 0

    def read_int(self, buf: bytearray, coords: list[int]) -> int:
        if not self.is_int:
            raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
        off, nib = self._offset_and_nibble(coords)
        if self.packed4:
            byte = buf[off]
            raw = (byte >> 4) & 0x0F if nib else byte & 0x0F
            if self.dtype == _DTYPE_INT4 and raw >= 8:
                return raw - 16
            return raw
        if self.dtype == _DTYPE_INT8:
            return struct.unpack_from("<b", buf, off)[0]
        if self.dtype == _DTYPE_UINT8:
            return buf[off]
        if self.dtype == _DTYPE_INT16:
            return struct.unpack_from("<h", buf, off)[0]
        if self.dtype == _DTYPE_INT32:
            return struct.unpack_from("<i", buf, off)[0]
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)

    def write_int(self, buf: bytearray, coords: list[int], value: int) -> None:
        if not self.is_int:
            raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
        off, nib = self._offset_and_nibble(coords)
        val = _c_sat(value, self.dtype)
        if self.packed4:
            raw = val & 0x0F
            if nib:
                buf[off] = (buf[off] & 0x0F) | (raw << 4)
            else:
                buf[off] = (buf[off] & 0xF0) | raw
            return
        if self.dtype == _DTYPE_INT8 or self.dtype == _DTYPE_UINT8:
            buf[off] = val & 0xFF
        elif self.dtype == _DTYPE_INT16:
            struct.pack_into("<h", buf, off, val)
        elif self.dtype == _DTYPE_INT32:
            struct.pack_into("<i", buf, off, val)
        else:
            raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)

    def raw_nibble(self, buf: bytearray, coords: list[int]) -> int:
        off, nib = self._offset_and_nibble(coords)
        byte = buf[off]
        return (byte >> 4) & 0x0F if nib else byte & 0x0F

    def write_raw_nibble(self, buf: bytearray, coords: list[int], raw: int) -> None:
        off, nib = self._offset_and_nibble(coords)
        raw &= 0x0F
        if nib:
            buf[off] = (buf[off] & 0x0F) | (raw << 4)
        else:
            buf[off] = (buf[off] & 0xF0) | raw

    def write_zero(self, buf: bytearray, coords: list[int]) -> None:
        off, nib = self._offset_and_nibble(coords)
        if self.packed4:
            if nib:
                buf[off] &= 0x0F
            else:
                buf[off] &= 0xF0
            return
        for i in range(self.elem_bytes):
            buf[off + i] = 0

    def clear_packed(self, buf: bytearray) -> None:
        if not self.packed4:
            return
        if self.custom_strides:
            raise RefFail(LP_ERR_UNSUPPORTED_OP)
        if self.ndim >= 2 and self.row_stride != 0:
            row_bytes = self.row_logical_bytes
            for row in range(self.dims[0]):
                row_off = self.offset_bytes + row * self.row_stride
                for i in range(row_bytes):
                    buf[row_off + i] = 0
        else:
            nbytes = (self.count + 1) // 2
            for i in range(nbytes):
                buf[self.offset_bytes + i] = 0


def _copy_elem(sv: RefView, src: bytearray, sc: list[int], dv: RefView, dst: bytearray, dc: list[int]) -> None:
    if sv.dtype == dv.dtype:
        if sv.packed4:
            dv.write_raw_nibble(dst, dc, sv.raw_nibble(src, sc))
            return
        soff, _ = sv._offset_and_nibble(sc)
        doff, _ = dv._offset_and_nibble(dc)
        dst[doff:doff + sv.elem_bytes] = src[soff:soff + sv.elem_bytes]
        return
    if sv.is_int and dv.is_int:
        dv.write_int(dst, dc, sv.read_int(src, sc))
        return
    raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)


def _require_shapes_equal(sv: RefView, dv: RefView) -> None:
    if sv.ndim != dv.ndim or any(sv.dims[i] != dv.dims[i] for i in range(sv.ndim)):
        raise RefFail(LP_ERR_INVALID_ARG)


def _encode_pad_pattern(view: RefView, pad_value: int) -> bytes:
    if not view.is_int:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    if view.packed4:
        nib = _c_sat(pad_value, view.dtype) & 0x0F
        return bytes([nib | (nib << 4)])
    return _c_sat(pad_value, view.dtype).to_bytes(view.elem_bytes, "little", signed=view.is_signed)


def _fill_row_padding(view: RefView, buf: bytearray, pad_value: int) -> None:
    if not view.has_row_padding:
        return
    if view.layout_kind == _LAYOUT_TILED_BLOCKED:
        raise RefFail(LP_ERR_UNSUPPORTED_OP)
    pat = _encode_pad_pattern(view, pad_value)
    if view.packed4:
        stride = view.row_stride
        logical = view.row_logical_bytes
        for row in range(view.dims[0]):
            row_off = view.offset_bytes + row * stride
            for b in range(logical, stride):
                buf[row_off + b] = pat[0]
        return
    stride = view.byte_strides[0]
    logical = view.row_logical_bytes
    if stride <= logical:
        return
    for row in range(view.dims[0]):
        row_off = view.offset_bytes + row * stride
        for pos in range(logical, stride):
            buf[row_off + pos] = pat[(pos - logical) % len(pat)]


def ref_copy_strided(src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> bytes:
    if sd is None or dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    sv, dv = RefView(sd), RefView(dd)
    sv.require_layout()
    dv.require_layout()
    _require_shapes_equal(sv, dv)
    out = bytearray(dst)
    if sv.count == 0:
        return bytes(out)
    if len(src) != len(dst):
        pass
    s_buf = bytearray(src)
    if sv.dtype == dv.dtype and src is dst and sd is dd:
        return bytes(out)
    if dv.packed4:
        dv.clear_packed(out)
    for linear in range(sv.count):
        coords = _coords_from_linear(sv.dims, linear)
        _copy_elem(sv, s_buf, coords, dv, out, coords)
    return bytes(out)


def ref_pad_tail(dd: CTensorDesc, dst: bytes, pad_value: int) -> bytes:
    if dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    dv = RefView(dd)
    dv.require_layout()
    if not dv.is_int:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    out = bytearray(dst)
    if dv.count == 0:
        return bytes(out)
    for linear in range(dv.count):
        coords = _coords_from_linear(dv.dims, linear)
        if any(coords[i] >= dv.valid[i] for i in range(dv.ndim)):
            dv.write_int(out, coords, pad_value)
    _fill_row_padding(dv, out, pad_value)
    return bytes(out)


def ref_transpose(src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> bytes:
    if sd is None or dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    sv, dv = RefView(sd), RefView(dd)
    sv.require_layout()
    dv.require_layout()
    if sv.ndim != dv.ndim:
        raise RefFail(LP_ERR_INVALID_ARG)
    for d in range(sv.ndim):
        if dv.dims[d] != sv.dims[sv.ndim - 1 - d]:
            raise RefFail(LP_ERR_INVALID_ARG)
    out = bytearray(dst)
    if sv.count == 0:
        return bytes(out)
    s_buf = bytearray(src)
    if dv.packed4:
        dv.clear_packed(out)
    for linear in range(sv.count):
        sc = _coords_from_linear(sv.dims, linear)
        dc = list(reversed(sc))
        _copy_elem(sv, s_buf, sc, dv, out, dc)
    return bytes(out)


def ref_compact_rows(src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> bytes:
    if sd is None or dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    sv, dv = RefView(sd), RefView(dd)
    sv.require_layout()
    dv.require_layout()
    if sv.ndim != dv.ndim:
        raise RefFail(LP_ERR_INVALID_ARG)
    shape = list(sv.dims)
    if any(sv.dims[i] != dv.dims[i] for i in range(sv.ndim)):
        valid_matches = all(dv.dims[i] == sv.valid[i] for i in range(sv.ndim))
        valid_differs = any(sv.valid[i] != sv.dims[i] for i in range(sv.ndim))
        if valid_matches and valid_differs:
            shape = list(sv.valid)
        else:
            raise RefFail(LP_ERR_INVALID_ARG)
    total = _prod_u64(shape)
    out = bytearray(dst)
    if total == 0:
        return bytes(out)
    s_buf = bytearray(src)
    if dv.packed4:
        dv.clear_packed(out)
    for linear in range(total):
        coords = _coords_from_linear(shape, linear)
        _copy_elem(sv, s_buf, coords, dv, out, coords)
    return bytes(out)


def ref_quantize(src_vals: list[int], dd: CTensorDesc, dst: bytes, quant: CQuantDesc) -> bytes:
    if dd is None or quant is None:
        raise RefFail(LP_ERR_NULL_PTR)
    if int(quant.reserved0) != 0 or int(quant.mode) > _QUANT_GROUP_SYM:
        raise RefFail(LP_ERR_BAD_PLAN)
    if int(quant.group_size) != 0 and int(quant.group_size) not in _VALID_GROUP_SIZES:
        raise RefFail(LP_ERR_BAD_PLAN)
    if int(quant.mode) == _QUANT_GROUP_SYM and int(quant.group_size) == 0:
        raise RefFail(LP_ERR_BAD_PLAN)
    dv = RefView(dd)
    dv.require_layout()
    if not dv.is_int:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    out = bytearray(dst)
    if dv.count == 0:
        return bytes(out)
    zp = 0 if int(quant.mode) == _QUANT_NONE else int(quant.zero_point)
    if dv.packed4:
        dv.clear_packed(out)
    for linear in range(dv.count):
        coords = _coords_from_linear(dv.dims, linear)
        dv.write_int(out, coords, int(src_vals[linear]) + zp)
    return bytes(out)


def ref_dequantize(src: bytes, sd: CTensorDesc, dst_vals: list[int], quant: CQuantDesc) -> list[int]:
    if sd is None or quant is None:
        raise RefFail(LP_ERR_NULL_PTR)
    if int(quant.reserved0) != 0 or int(quant.mode) > _QUANT_GROUP_SYM:
        raise RefFail(LP_ERR_BAD_PLAN)
    if int(quant.group_size) != 0 and int(quant.group_size) not in _VALID_GROUP_SIZES:
        raise RefFail(LP_ERR_BAD_PLAN)
    if int(quant.mode) == _QUANT_GROUP_SYM and int(quant.group_size) == 0:
        raise RefFail(LP_ERR_BAD_PLAN)
    sv = RefView(sd)
    sv.require_layout()
    if not sv.is_int:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    out = list(dst_vals)
    if sv.count == 0:
        return out
    s_buf = bytearray(src)
    zp = 0 if int(quant.mode) == _QUANT_NONE else int(quant.zero_point)
    for linear in range(sv.count):
        coords = _coords_from_linear(sv.dims, linear)
        val = sv.read_int(s_buf, coords) - zp
        if val < -2147483648:
            val = -2147483648
        elif val > 2147483647:
            val = 2147483647
        out[linear] = val
    return out


def _im2col_geometry(
    sv: RefView, dv: RefView, kh: int, kw: int, stride_h: int, stride_w: int,
    pad_t: int, pad_l: int, dil_h: int, dil_w: int,
) -> tuple[int, int, int, int, int, int, int]:
    if sv.ndim == 3:
        n_batch, in_h, in_w, in_c = 1, sv.dims[0], sv.dims[1], sv.dims[2]
    elif sv.ndim == 4:
        n_batch, in_h, in_w, in_c = sv.dims[0], sv.dims[1], sv.dims[2], sv.dims[3]
    else:
        raise RefFail(LP_ERR_INVALID_ARG)
    if in_h == 0 or in_w == 0 or in_c == 0 or n_batch == 0:
        raise RefFail(LP_ERR_INVALID_ARG)
    span_h = (kh - 1) * dil_h + 1
    span_w = (kw - 1) * dil_w + 1
    if kh * kw > _U32_MAX // in_c:
        raise RefFail(LP_ERR_BOUNDS)
    k_expected = kh * kw * in_c
    dst_mode = dv.ndim
    if dst_mode == 2:
        sym_num_h = in_h + 2 * pad_t
        sym_num_w = in_w + 2 * pad_l
        asym_num_h = in_h + pad_t
        asym_num_w = in_w + pad_l
        sym_oh = (sym_num_h - span_h) // stride_h + 1 if sym_num_h >= span_h else 0
        sym_ow = (sym_num_w - span_w) // stride_w + 1 if sym_num_w >= span_w else 0
        asym_oh = (asym_num_h - span_h) // stride_h + 1 if asym_num_h >= span_h else 0
        asym_ow = (asym_num_w - span_w) // stride_w + 1 if asym_num_w >= span_w else 0
        sym_rows = n_batch * sym_oh * sym_ow
        asym_rows = n_batch * asym_oh * asym_ow
        rows = dv.dims[0]
        if rows == sym_rows:
            out_h, out_w = sym_oh, sym_ow
        elif rows == asym_rows:
            out_h, out_w = asym_oh, asym_ow
        elif rows >= sym_rows:
            out_h, out_w = sym_oh, sym_ow
        elif rows >= asym_rows:
            out_h, out_w = asym_oh, asym_ow
        else:
            raise RefFail(LP_ERR_BOUNDS)
        k_cols = dv.dims[1]
    elif dst_mode == 3:
        if n_batch != 1:
            raise RefFail(LP_ERR_INVALID_ARG)
        out_h, out_w, k_cols = dv.dims[0], dv.dims[1], dv.dims[2]
    elif dst_mode == 4:
        out_h, out_w, k_cols = dv.dims[1], dv.dims[2], dv.dims[3]
        if dv.dims[0] < n_batch:
            raise RefFail(LP_ERR_BOUNDS)
    else:
        raise RefFail(LP_ERR_INVALID_ARG)
    if k_cols < k_expected:
        raise RefFail(LP_ERR_BOUNDS)
    return n_batch, in_h, in_w, in_c, out_h, out_w, k_cols


def ref_im2col(
    src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc,
    kh: int, kw: int, stride_h: int, stride_w: int,
    pad_t: int, pad_l: int, dil_h: int, dil_w: int,
) -> bytes:
    if sd is None or dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    if kh == 0 or kw == 0 or stride_h == 0 or stride_w == 0 or dil_h == 0 or dil_w == 0:
        raise RefFail(LP_ERR_INVALID_ARG)
    sv, dv = RefView(sd), RefView(dd)
    sv.require_layout()
    dv.require_layout()
    n_batch, in_h, in_w, in_c, out_h, out_w, k_cols = _im2col_geometry(
        sv, dv, kh, kw, stride_h, stride_w, pad_t, pad_l, dil_h, dil_w
    )
    out = bytearray(dst)
    if sv.count == 0 or dv.count == 0:
        return bytes(out)
    s_buf = bytearray(src)
    if dv.packed4:
        dv.clear_packed(out)
    else:
        for linear in range(dv.count):
            dv.write_zero(out, _coords_from_linear(dv.dims, linear))
    k_expected = kh * kw * in_c
    dst_mode = dv.ndim
    for oh in range(out_h):
        for ow in range(out_w):
            for n in range(n_batch):
                for r in range(kh):
                    ih = oh * stride_h - pad_t + r * dil_h
                    if ih < 0 or ih >= in_h:
                        continue
                    for s in range(kw):
                        iw = ow * stride_w - pad_l + s * dil_w
                        if iw < 0 or iw >= in_w:
                            continue
                        for c in range(in_c):
                            k_idx = (r * kw + s) * in_c + c
                            if k_idx >= k_cols:
                                continue
                            sc = [n, ih, iw, c] if sv.ndim == 4 else [ih, iw, c]
                            if dst_mode == 2:
                                row = n * out_h * out_w + oh * out_w + ow
                                dc = [row, k_idx]
                            elif dst_mode == 3:
                                dc = [oh, ow, k_idx]
                            else:
                                dc = [n, oh, ow, k_idx]
                            _copy_elem(sv, s_buf, sc, dv, out, dc)
    return bytes(out)


def ref_pad(
    src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc,
    pad_t: int, pad_l: int, pad_b: int, pad_r: int, pad_value: int,
) -> bytes:
    if sd is None or dd is None:
        raise RefFail(LP_ERR_NULL_PTR)
    sv, dv = RefView(sd), RefView(dd)
    sv.require_layout()
    dv.require_layout()
    if not sv.is_int or not dv.is_int:
        raise RefFail(LP_ERR_UNSUPPORTED_DTYPE)
    if sv.ndim != dv.ndim:
        raise RefFail(LP_ERR_INVALID_ARG)
    rank = sv.ndim
    if rank == 2:
        h_idx, w_idx = 0, 1
    elif rank == 3:
        h_idx, w_idx = 0, 1
    elif rank == 4:
        h_idx, w_idx = 1, 2
    else:
        raise RefFail(LP_ERR_INVALID_ARG)
    in_h, in_w = sv.dims[h_idx], sv.dims[w_idx]
    out_h = in_h + pad_t + pad_b
    out_w = in_w + pad_l + pad_r
    if out_h > _U32_MAX or out_w > _U32_MAX:
        raise RefFail(LP_ERR_BOUNDS)
    if dv.dims[h_idx] < out_h or dv.dims[w_idx] < out_w:
        raise RefFail(LP_ERR_BOUNDS)
    if rank == 4 and (dv.dims[0] < sv.dims[0] or dv.dims[3] < sv.dims[3]):
        raise RefFail(LP_ERR_BOUNDS)
    if rank == 3 and dv.dims[2] < sv.dims[2]:
        raise RefFail(LP_ERR_BOUNDS)
    out = bytearray(dst)
    if sv.count == 0 or dv.count == 0:
        return bytes(out)
    s_buf = bytearray(src)
    if dv.packed4:
        dv.clear_packed(out)
    for linear in range(dv.count):
        dc = _coords_from_linear(dv.dims, linear)
        dv.write_int(out, dc, pad_value)
    _fill_row_padding(dv, out, pad_value)
    for linear in range(sv.count):
        sc = _coords_from_linear(sv.dims, linear)
        dc = list(sc)
        dc[h_idx] = sc[h_idx] + pad_t
        dc[w_idx] = sc[w_idx] + pad_l
        _copy_elem(sv, s_buf, sc, dv, out, dc)
    return bytes(out)


# C ctypes Binding --------------------------------------------------------------------------------------

class LayoutCLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        lib = self.lib
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        tdp = ctypes.POINTER(CTensorDesc)
        qdp = ctypes.POINTER(CQuantDesc)
        u32 = ctypes.c_uint32
        lib.lp_layout_validate_desc.argtypes = [tdp, u32]
        lib.lp_layout_validate_desc.restype = ctypes.c_int
        lib.lp_layout_copy_strided.argtypes = [u8p, tdp, u8p, tdp]
        lib.lp_layout_copy_strided.restype = ctypes.c_int
        lib.lp_layout_pad_tail.argtypes = [tdp, u8p, ctypes.c_int32]
        lib.lp_layout_pad_tail.restype = ctypes.c_int
        lib.lp_layout_transpose.argtypes = [u8p, tdp, u8p, tdp]
        lib.lp_layout_transpose.restype = ctypes.c_int
        lib.lp_layout_compact_rows.argtypes = [u8p, tdp, u8p, tdp]
        lib.lp_layout_compact_rows.restype = ctypes.c_int
        lib.lp_layout_quantize.argtypes = [i32p, tdp, u8p, qdp]
        lib.lp_layout_quantize.restype = ctypes.c_int
        lib.lp_layout_dequantize.argtypes = [u8p, tdp, i32p, qdp]
        lib.lp_layout_dequantize.restype = ctypes.c_int
        lib.lp_layout_im2col.argtypes = [u8p, tdp, u8p, tdp, u32, u32, u32, u32, u32, u32, u32, u32]
        lib.lp_layout_im2col.restype = ctypes.c_int
        lib.lp_layout_pad.argtypes = [u8p, tdp, u8p, tdp, u32, u32, u32, u32, ctypes.c_int32]
        lib.lp_layout_pad.restype = ctypes.c_int
        lib.lp_layout_reshape_copy_2d.argtypes = [
            u8p, u32, u8p, u32, u32, u32, u32, u32, u32,
        ]
        lib.lp_layout_reshape_copy_2d.restype = ctypes.c_int


_U8P = ctypes.POINTER(ctypes.c_uint8)
_I32P = ctypes.POINTER(ctypes.c_int32)
_TDP = ctypes.POINTER(CTensorDesc)
_QDP = ctypes.POINTER(CQuantDesc)


def _u8_array(data: bytes):
    arr = (ctypes.c_uint8 * max(1, len(data)))()
    if data:
        ctypes.memmove(arr, data, len(data))
    return arr


def _u8_ptr(arr):
    return ctypes.cast(arr, _U8P)


def _i32_array(values: list[int]):
    arr = (ctypes.c_int32 * max(1, len(values)))()
    for idx, value in enumerate(values):
        arr[idx] = value
    return arr


def _i32_ptr(arr):
    return ctypes.cast(arr, _I32P)


def _bytes_from(buf, length: int) -> bytes:
    return bytes(buf)[:length]


class _LayoutTestBase(unittest.TestCase):
    lib: LayoutCLib = None  # type: ignore[assignment]

    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P3A", "contract_tests_2")
        cls.work.mkdir(parents=True, exist_ok=True)
        cc = os.environ.get("CC", "").strip()
        resolved = shutil.which(cc) if cc else None
        if resolved is None:
            for candidate in ("gcc", "cc", "clang"):
                resolved = shutil.which(candidate)
                if resolved:
                    break
        if not resolved:
            raise unittest.SkipTest("host C compiler unavailable")
        cls.cc = resolved
        src = _REPO_ROOT / "driver" / "common" / "litenpu_layout.c"
        f32_src = _REPO_ROOT / "driver" / "common" / "litenpu_layout_f32.c"
        helper_src = _REPO_ROOT / "driver" / "common" / "litenpu_layout_view.c"
        inc_public = _REPO_ROOT / "driver" / "include"
        inc_internal = inc_public / "internal"
        for required in (src, f32_src, helper_src, inc_internal / "litenpu_layout.h",
                         inc_internal / "litenpu_layout_view.h", inc_internal / "litenpu_plan.h",
                         inc_internal / "litenpu_plan_contract_gen.h"):
            if not required.is_file():
                raise AssertionError(f"required C layout source/header missing: {required.relative_to(_REPO_ROOT)}")
        lib_path = cls.work / "liblitenpu_layout_p3a.so"
        cmd = [
            cls.cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-fPIC", "-shared",
            f"-I{inc_public}", f"-I{inc_internal}",
            str(src), str(f32_src), str(helper_src), "-o", str(lib_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"failed to compile litenpu_layout.c probe:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        if not lib_path.is_file():
            raise AssertionError("shared layout probe library was not created")
        cls.lib_path = lib_path
        cls.lib = LayoutCLib(lib_path)

    # ctypes wrappers ---------------------------------------------------------------------------------

    def c_validate(self, desc: CTensorDesc | None, constants_bytes: int = 0) -> int:
        return int(self.lib.lib.lp_layout_validate_desc(desc, constants_bytes))

    def c_copy(self, src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> tuple[int, bytes]:
        in_arr, out_arr = _u8_array(src), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_copy_strided(
            _u8_ptr(in_arr), ctypes.byref(sd), _u8_ptr(out_arr), ctypes.byref(dd)
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def c_pad_tail(self, dd: CTensorDesc, dst: bytes, pad_value: int) -> tuple[int, bytes]:
        out_arr = _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_pad_tail(ctypes.byref(dd), _u8_ptr(out_arr), pad_value))
        return rc, _bytes_from(out_arr, len(dst))

    def c_transpose(self, src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> tuple[int, bytes]:
        in_arr, out_arr = _u8_array(src), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_transpose(
            _u8_ptr(in_arr), ctypes.byref(sd), _u8_ptr(out_arr), ctypes.byref(dd)
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def c_compact(self, src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc) -> tuple[int, bytes]:
        in_arr, out_arr = _u8_array(src), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_compact_rows(
            _u8_ptr(in_arr), ctypes.byref(sd), _u8_ptr(out_arr), ctypes.byref(dd)
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def c_quantize(
        self, src_vals: list[int], dd: CTensorDesc, dst: bytes, quant: CQuantDesc
    ) -> tuple[int, bytes]:
        in_arr, out_arr = _i32_array(src_vals), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_quantize(
            _i32_ptr(in_arr), ctypes.byref(dd), _u8_ptr(out_arr), ctypes.byref(quant)
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def c_dequantize(
        self, src: bytes, sd: CTensorDesc, dst_vals: list[int], quant: CQuantDesc
    ) -> tuple[int, list[int]]:
        in_arr, out_arr = _u8_array(src), _i32_array(dst_vals)
        rc = int(self.lib.lib.lp_layout_dequantize(
            _u8_ptr(in_arr), ctypes.byref(sd), _i32_ptr(out_arr), ctypes.byref(quant)
        ))
        return rc, list(out_arr)[:len(dst_vals)]

    def c_im2col(
        self, src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc,
        kh: int, kw: int, stride_h: int, stride_w: int,
        pad_t: int, pad_l: int, dil_h: int, dil_w: int,
    ) -> tuple[int, bytes]:
        in_arr, out_arr = _u8_array(src), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_im2col(
            _u8_ptr(in_arr), ctypes.byref(sd), _u8_ptr(out_arr), ctypes.byref(dd),
            kh, kw, stride_h, stride_w, pad_t, pad_l, dil_h, dil_w,
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def c_pad(
        self, src: bytes, sd: CTensorDesc, dst: bytes, dd: CTensorDesc,
        pad_t: int, pad_l: int, pad_b: int, pad_r: int, pad_value: int,
    ) -> tuple[int, bytes]:
        in_arr, out_arr = _u8_array(src), _u8_array(dst)
        rc = int(self.lib.lib.lp_layout_pad(
            _u8_ptr(in_arr), ctypes.byref(sd), _u8_ptr(out_arr), ctypes.byref(dd),
            pad_t, pad_l, pad_b, pad_r, pad_value,
        ))
        return rc, _bytes_from(out_arr, len(dst))

    def assert_ref_op(self, rc: int, got, ref_fn, *args) -> None:
        try:
            expected = ref_fn(*args)
            exp_rc = LP_OK
        except RefFail as exc:
            expected = None
            exp_rc = exc.code
        self.assertEqual(rc, exp_rc)
        if exp_rc == LP_OK:
            self.assertEqual(got, expected)

    @staticmethod
    def sentinel(length: int, seed: int = 0x5A) -> bytes:
        return bytes(((idx * 37 + seed + (idx >> 2) * 11) & 0xFF) for idx in range(length))

    @staticmethod
    def random_bytes(rng: random.Random, length: int) -> bytes:
        return bytes(rng.randrange(256) for _ in range(length))


class TestLayoutContractLayout(_LayoutTestBase):
    def test_00_struct_layout_matches_spec_and_common(self) -> None:
        spec = _SPEC["structs"]
        self.assertEqual(ctypes.sizeof(CQuantDesc), spec["lp_quant_desc_t"]["size"])
        self.assertEqual(ctypes.sizeof(CMemorySpan), spec["lp_memory_span_t"]["size"])
        self.assertEqual(ctypes.sizeof(CTensorDesc), spec["lp_tensor_desc_t"]["size"])
        self.assertEqual(ctypes.sizeof(CTensorDesc), 208)
        # Field offsets must agree with the machine-readable spec and the C static asserts
        # compiled into the shared library.
        for struct_name, cls in (
            ("lp_quant_desc_t", CQuantDesc),
            ("lp_memory_span_t", CMemorySpan),
            ("lp_tensor_desc_t", CTensorDesc),
        ):
            for field in spec[struct_name]["fields"]:
                with self.subTest(struct=struct_name, field=field["name"]):
                    self.assertEqual(getattr(cls, field["name"]).offset, field["offset"])
        # Closed dtype codes used by the reference table match common.DType.
        for code, (_, _, _, _, _, _, qrange) in _DTYPE_INFO.items():
            dt = common.DType(code)
            if qrange is not None:
                self.assertEqual(dt.qmin_qmax, qrange)
                self.assertEqual(dt.bitwidth, _DTYPE_INFO[code][0])
        self.assertIsInstance(self.lib_path, Path)
        self.assertTrue(self.lib_path.is_file())
        # Probe library must live under the mandated relative build directory.
        self.assertEqual(self.lib_path.parent, self.work)

    def test_01_descriptor_validation_valid_and_error_codes(self) -> None:
        valid_cases = [
            ("raw_int8_2d", make_desc(dtype=_DTYPE_INT8, dims=(3, 4))),
            ("padded_row_uint8", make_desc(
                dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, dims=(4, 5),
                offset_bytes=3, row_stride_bytes=8, valid_m=3, valid_n=4,
            )),
            ("onchip_bytes", make_desc(
                dtype=_DTYPE_INT16, layout=_LAYOUT_ONCHIP, ndim=3, dims=(2, 3, 4),
                byte_strides=(24, 8, 2), valid_m=2, valid_n=3, valid_k=4,
            )),
            ("tiled_blocked_valid_desc", make_desc(
                dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, dims=(4, 4),
            )),
            ("packed4_dense", make_desc(dtype=_DTYPE_INT4, dims=(2, 8), row_stride_bytes=4)),
            ("packed4_padded_row", make_desc(
                dtype=_DTYPE_UINT4, layout=_LAYOUT_PADDED_ROW, dims=(3, 5), row_stride_bytes=4,
            )),
            ("quant_refs_ok", make_desc(
                dtype=_DTYPE_INT8, dims=(4, 4), quant_mode=_QUANT_PER_TENSOR_AFFINE,
                scale_ref=4, scale_count=2, group_scale_ref=12, zp_ref=12,
            )),
            ("group_sym_ok", make_desc(
                dtype=_DTYPE_INT4, dims=(4, 64), quant_mode=_QUANT_GROUP_SYM,
                group_size=32, scale_ref=0, scale_count=1,
            )),
            ("zero_shape_noop", make_desc(
                dtype=_DTYPE_INT8, ndim=0, dims=(0, 0, 0, 0, 0, 0),
            )),
            ("valid_k_2d_alias", make_desc(
                dtype=_DTYPE_UINT8, dims=(3, 5), valid_m=2, valid_k=4,
            )),
            ("span_ok", make_desc(
                dtype=_DTYPE_INT8, dims=(2, 2), spans=((0, 0, 0, 4, 0), (1, 3, 4, 4, 0)),
            )),
            ("float_raw_desc", make_desc(dtype=_DTYPE_FP32, dims=(2, 2))),
        ]
        for name, desc in valid_cases:
            const_bytes = 16 if name == "quant_refs_ok" or name == "group_sym_ok" else 0
            with self.subTest(case=name):
                self.assertEqual(ref_validate(desc, const_bytes), LP_OK)
                self.assertEqual(self.c_validate(desc, const_bytes), LP_OK)

        invalid_cases = [
            ("null_desc", None, 0, LP_ERR_NULL_PTR),
            ("unknown_dtype_zero", make_desc(dtype=0), 0, LP_ERR_UNSUPPORTED_DTYPE),
            ("unknown_dtype_10", make_desc(dtype=10), 0, LP_ERR_UNSUPPORTED_DTYPE),
            ("unknown_dtype_255", make_desc(dtype=255), 0, LP_ERR_UNSUPPORTED_DTYPE),
            ("unknown_layout_4", make_desc(layout=4), 0, LP_ERR_BAD_PLAN),
            ("unknown_layout_255", make_desc(layout=255), 0, LP_ERR_BAD_PLAN),
            ("ndim_7", make_desc(ndim=7, dims=(1, 1, 1, 1, 1, 1)), 0, LP_ERR_BAD_PLAN),
            ("span_count_5", make_desc(dims=(2, 2), span_count=5), 0, LP_ERR_BAD_PLAN),
            ("span_reserved_nonzero", make_desc(dims=(2, 2), spans=((0, 0, 0, 4, 1),)), 0, LP_ERR_BAD_PLAN),
            ("quant_reserved0_nonzero", make_desc(dims=(2, 2), quant_reserved0=1), 0, LP_ERR_BAD_PLAN),
            ("quant_mode_5", make_desc(dims=(2, 2), quant_mode=5), 0, LP_ERR_BAD_PLAN),
            ("quant_mode_255", make_desc(dims=(2, 2), quant_mode=255), 0, LP_ERR_BAD_PLAN),
            ("quant_group_invalid_8", make_desc(dims=(2, 2), group_size=8), 0, LP_ERR_BAD_PLAN),
            ("quant_group_invalid_24", make_desc(dims=(2, 2), group_size=24), 0, LP_ERR_BAD_PLAN),
            ("quant_group_invalid_256", make_desc(dims=(2, 2), group_size=256), 0, LP_ERR_BAD_PLAN),
            ("group_sym_missing_group", make_desc(dims=(2, 2), quant_mode=_QUANT_GROUP_SYM), 0, LP_ERR_BAD_PLAN),
            ("scale_range_overflow", make_desc(dims=(2, 2), scale_ref=8, scale_count=2), 15, LP_ERR_BAD_PLAN),
            ("scale_ref_beyond", make_desc(dims=(2, 2), scale_ref=9, scale_count=0), 8, LP_ERR_BAD_PLAN),
            ("group_scale_ref_beyond", make_desc(dims=(2, 2), group_scale_ref=9), 8, LP_ERR_BAD_PLAN),
            ("zp_ref_beyond", make_desc(dims=(2, 2), zp_ref=9), 8, LP_ERR_BAD_PLAN),
            ("scale_ref_overflow_u64", make_desc(
                dtype=_DTYPE_INT8, dims=(2, 2), quant_mode=_QUANT_PER_TENSOR_SYM,
                scale_ref=0xFFFFFFFF, scale_count=2,
            ), 0, LP_ERR_BAD_PLAN),
            ("shape_product_overflow", make_desc(
                ndim=3, dims=(1 << 22, 1 << 22, 1 << 22),
            ), 0, LP_ERR_BOUNDS),
            ("stride_byte_span_overflow", make_desc(
                ndim=3, dims=(2, 1 << 31, 2), dtype=_DTYPE_UINT8,
            ), 0, LP_ERR_BOUNDS),
            ("valid_m_exceeds_dim", make_desc(dims=(2, 4), valid_m=3), 0, LP_ERR_BOUNDS),
            ("valid_n_exceeds_dim", make_desc(dims=(2, 4), valid_n=5), 0, LP_ERR_BOUNDS),
            ("valid_k_2d_exceeds_dim", make_desc(dims=(2, 4), valid_k=5), 0, LP_ERR_BOUNDS),
            ("valid_k_3d_exceeds_dim", make_desc(ndim=3, dims=(2, 3, 4), valid_k=5), 0, LP_ERR_BOUNDS),
            ("row_stride_too_small", make_desc(
                dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, dims=(3, 4), row_stride_bytes=3,
            ), 0, LP_ERR_BOUNDS),
            ("packed4_row_stride_too_small", make_desc(
                dtype=_DTYPE_INT4, layout=_LAYOUT_PADDED_ROW, dims=(3, 5), row_stride_bytes=2,
            ), 0, LP_ERR_BOUNDS),
            ("elem_stride_byte_overflow", make_desc(
                dtype=_DTYPE_INT16, dims=(2, 2), elem_strides=(0x80000000, 1),
            ), 0, LP_ERR_BOUNDS),
        ]
        for name, desc, const_bytes, expected in invalid_cases:
            with self.subTest(case=name):
                self.assertEqual(ref_validate(desc, const_bytes), expected)
                self.assertEqual(self.c_validate(desc, const_bytes), expected)

        # Boundary acceptance cases for the same checks.
        # A zero logical dimension is a deterministic zero-element descriptor (no-op), and
        # negative dims are not representable in canonical u32 fields (overflow tests above).
        zero_dim = make_desc(dtype=_DTYPE_INT8, ndim=2, dims=(2, 0))
        self.assertEqual(ref_validate(zero_dim, 0), LP_OK)
        self.assertEqual(self.c_validate(zero_dim, 0), LP_OK)
        self.assertEqual(self.c_validate(make_desc(
            dims=(2, 2), scale_ref=8, scale_count=2,
        ), 16), LP_OK)
        self.assertEqual(self.c_validate(make_desc(
            dtype=_DTYPE_INT4, layout=_LAYOUT_PADDED_ROW, dims=(3, 5), row_stride_bytes=3,
        ), 0), LP_OK)
        # Packed 4-bit descriptors with custom strides validate but reject transforms when addressed.
        packed_custom = make_desc(
            dtype=_DTYPE_INT4, dims=(2, 4), byte_strides=(2, 1),
        )
        self.assertEqual(self.c_validate(packed_custom, 0), LP_OK)
        rc, _ = self.c_copy(self.sentinel(16), packed_custom, self.sentinel(16), make_desc(dtype=_DTYPE_INT4, dims=(2, 4)))
        self.assertEqual(rc, LP_ERR_UNSUPPORTED_OP)


class TestLayoutCopyPadTransposeCompact(_LayoutTestBase):
    def test_02_copy_strided_layouts_strides_and_conversions(self) -> None:
        # Dense RAW copy with distinct src/dst offsets; sentinels outside spans stay untouched.
        sd = make_desc(dtype=_DTYPE_INT8, dims=(3, 5), offset_bytes=2)
        dd = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_ONCHIP, dims=(3, 5), offset_bytes=5)
        src = self.sentinel(40, 0x11)
        dst = self.sentinel(48, 0x77)
        rc, got = self.c_copy(src, sd, dst, dd)
        self.assert_ref_op(rc, got, ref_copy_strided, src, sd, dst, dd)
        self.assertEqual(got[:5], dst[:5])
        self.assertEqual(got[5 + 15:], dst[5 + 15:])

        # PADDED_ROW source + destination (row_stride, offset); row padding is ignored on read and
        # left untouched on write.
        sd_pad = make_desc(
            dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, dims=(3, 4),
            offset_bytes=3, row_stride_bytes=8,
        )
        dd_pad = make_desc(
            dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, dims=(3, 4),
            offset_bytes=1, row_stride_bytes=7,
        )
        src = self.sentinel(40, 0x21)
        dst = self.sentinel(36, 0x91)
        rc, got = self.c_copy(src, sd_pad, dst, dd_pad)
        self.assert_ref_op(rc, got, ref_copy_strided, src, sd_pad, dst, dd_pad)
        # Explicitly check padding bytes in destination remained the original sentinel.
        for row in range(3):
            pad_start = 1 + row * 7 + 4
            self.assertEqual(got[pad_start:1 + row * 7 + 7], dst[pad_start:1 + row * 7 + 7])

        # Custom byte strides on source (sparse columns) into dense destination.
        sd_str = make_desc(
            dtype=_DTYPE_INT16, dims=(2, 3), byte_strides=(16, 4), offset_bytes=2,
        )
        dd_dense = make_desc(dtype=_DTYPE_INT16, dims=(2, 3))
        src = self.sentinel(48, 0x33)
        dst = self.sentinel(20, 0x44)
        rc, got = self.c_copy(src, sd_str, dst, dd_dense)
        self.assert_ref_op(rc, got, ref_copy_strided, src, sd_str, dst, dd_dense)

        # Element strides are scaled by element byte size.
        sd_elem = make_desc(
            dtype=_DTYPE_INT16, dims=(2, 3), elem_strides=(8, 2), offset_bytes=4,
        )
        rc, got = self.c_copy(src, sd_elem, self.sentinel(20, 0x44), dd_dense)
        self.assert_ref_op(
            rc, got, ref_copy_strided, src, sd_elem, self.sentinel(20, 0x44), dd_dense
        )

        # Partial byte stride array: zero entries fall back to dense/row_stride.
        sd_partial = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(2, 4),
            row_stride_bytes=6, byte_strides=(0, 2), offset_bytes=1,
        )
        src = self.sentinel(24, 0x55)
        dst = self.sentinel(16, 0x66)
        dd_plain = make_desc(dtype=_DTYPE_INT8, dims=(2, 4))
        rc, got = self.c_copy(src, sd_partial, dst, dd_plain)
        self.assert_ref_op(rc, got, ref_copy_strided, src, sd_partial, dst, dd_plain)

        # Same-shape copies across int dtypes saturate; same float dtype copies raw bits.
        conversions = [
            (_DTYPE_INT8, _DTYPE_UINT8, (-128, -1, 0, 127), 16),
            (_DTYPE_UINT8, _DTYPE_INT8, (0, 127, 128, 255), 16),
            (_DTYPE_INT16, _DTYPE_INT8, (-400, -128, 126, 400), 16),
            (_DTYPE_INT32, _DTYPE_INT16, (-70000, -32768, 32767, 70000), 32),
            (_DTYPE_UINT8, _DTYPE_INT4, (0, 7, 8, 15), 8),
            (_DTYPE_INT8, _DTYPE_UINT4, (-100, -1, 0, 100), 8),
        ]
        for idx, (src_dt, dst_dt, values, src_len) in enumerate(conversions):
            with self.subTest(conv=idx, src=src_dt, dst=dst_dt):
                dims = (4,) if len(values) == 4 else (len(values),)
                sd_c = make_desc(dtype=src_dt, ndim=len(dims), dims=dims)
                dd_c = make_desc(dtype=dst_dt, ndim=len(dims), dims=dims)
                src_buf = bytearray(self.sentinel(src_len, 0x70 + idx))
                for i, val in enumerate(values):
                    # Write the source value through the reference view.
                    refv = RefView(sd_c)
                    refv.write_int(src_buf, _coords_from_linear(list(dims), i), val)
                src_bytes = bytes(src_buf)
                dst_bytes = self.sentinel(src_len + 4, 0x80 + idx)
                rc, got = self.c_copy(src_bytes, sd_c, dst_bytes, dd_c)
                self.assert_ref_op(rc, got, ref_copy_strided, src_bytes, sd_c, dst_bytes, dd_c)

        # Matching FP32 copies raw bits; mixed float/int is rejected.
        fp_src = make_desc(dtype=_DTYPE_FP32, dims=(1, 2))
        fp_dst = make_desc(dtype=_DTYPE_FP32, dims=(1, 2))
        raw = bytes.fromhex("0000803f00000040")
        rc, got = self.c_copy(raw, fp_src, self.sentinel(8), fp_dst)
        self.assert_ref_op(rc, got, ref_copy_strided, raw, fp_src, self.sentinel(8), fp_dst)
        self.assertEqual(got[:8], raw)
        int_dst = make_desc(dtype=_DTYPE_INT32, dims=(1, 2))
        self.assertEqual(self.c_copy(raw, fp_src, self.sentinel(8), int_dst)[0], LP_ERR_UNSUPPORTED_DTYPE)
        self.assertEqual(self.c_copy(raw, make_desc(dtype=_DTYPE_FP16, dims=(1, 2)),
                                     self.sentinel(4), fp_dst)[0], LP_ERR_UNSUPPORTED_DTYPE)

        # Packed 4-bit same-dtype copy (even count) and dense roundtrip through dequantize.
        p4_sd = make_desc(dtype=_DTYPE_INT4, dims=(2, 4), offset_bytes=1)
        p4_dd = make_desc(dtype=_DTYPE_INT4, dims=(2, 4), row_stride_bytes=3)
        src = self.sentinel(12, 0x17)
        dst = self.sentinel(12, 0x29)
        rc, got = self.c_copy(src, p4_sd, dst, p4_dd)
        self.assert_ref_op(rc, got, ref_copy_strided, src, p4_sd, dst, p4_dd)

        # Shape mismatch, nulls, TILED_BLOCKED, zero-count no-op.
        mismatch = make_desc(dtype=_DTYPE_INT8, dims=(2, 4))
        self.assertEqual(self.c_copy(self.sentinel(8), sd, self.sentinel(8), mismatch)[0], LP_ERR_INVALID_ARG)
        self.assertEqual(self.c_copy(self.sentinel(8), make_desc(layout=_LAYOUT_TILED_BLOCKED, dims=(3, 5)),
                                     self.sentinel(8), dd)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(self.c_copy(self.sentinel(8), sd,
                                     self.sentinel(8), make_desc(layout=_LAYOUT_TILED_BLOCKED, dims=(3, 5)))[0],
                         LP_ERR_UNSUPPORTED_OP)
        empty_desc = make_desc(dtype=_DTYPE_INT8, ndim=0, dims=(0, 0, 0, 0, 0, 0))
        rc = int(self.lib.lib.lp_layout_copy_strided(None, ctypes.byref(empty_desc), None, ctypes.byref(empty_desc)))
        self.assertEqual(rc, LP_OK)
        zero_dim = make_desc(dtype=_DTYPE_INT8, ndim=2, dims=(2, 0))
        rc = int(self.lib.lib.lp_layout_copy_strided(
            None, ctypes.byref(zero_dim), None, ctypes.byref(zero_dim)
        ))
        self.assertEqual(rc, LP_OK)
        self.assertEqual(int(self.lib.lib.lp_layout_copy_strided(None, None, None, None)), LP_ERR_NULL_PTR)
        rc = int(self.lib.lib.lp_layout_copy_strided(None, ctypes.byref(sd), None, ctypes.byref(dd)))
        self.assertEqual(rc, LP_ERR_NULL_PTR)

        # Fixed-seed randomized property loop across RAW/PADDED_ROW/ONCHIP.
        rng = random.Random(0x1A7017)
        for case in range(18):
            with self.subTest(property_case=case):
                ndim = rng.choice((1, 2, 2, 3))
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16))
                dims = tuple(rng.randint(1, 4) for _ in range(ndim))
                elem_bytes = _DTYPE_INFO[dtype][1]
                dense_row = elem_bytes
                for d in dims[1:]:
                    dense_row *= d
                layout = rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW, _LAYOUT_ONCHIP))
                row_stride = 0
                if ndim >= 2 and rng.random() < 0.6:
                    row_stride = dense_row + rng.randint(0, 3)
                offset = rng.randint(0, 4)
                total = 1
                for d in dims:
                    total *= d
                eff_src_stride = (row_stride or dense_row) if ndim >= 2 else dense_row
                span = offset + eff_src_stride * (dims[0] if ndim >= 2 else total) + 8
                sd_r = make_desc(
                    dtype=dtype, layout=layout, ndim=ndim, dims=dims,
                    offset_bytes=offset, row_stride_bytes=row_stride,
                )
                dst_offset = rng.randint(0, 4)
                dst_row_stride = 0
                dst_layout = rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW, _LAYOUT_ONCHIP))
                if ndim >= 2 and rng.random() < 0.6:
                    dst_row_stride = dense_row + rng.randint(0, 3)
                dd_r = make_desc(
                    dtype=dtype, layout=dst_layout, ndim=ndim, dims=dims,
                    offset_bytes=dst_offset, row_stride_bytes=dst_row_stride,
                )
                eff_dst_stride = (dst_row_stride or dense_row) if ndim >= 2 else dense_row
                dst_span = dst_offset + eff_dst_stride * (dims[0] if ndim >= 2 else total) + 8
                buf_len = max(span, dst_span) + 8
                src_r = self.random_bytes(rng, buf_len)
                dst_r = self.sentinel(buf_len, 0x90 + case)
                rc, got = self.c_copy(src_r, sd_r, dst_r, dd_r)
                self.assert_ref_op(rc, got, ref_copy_strided, src_r, sd_r, dst_r, dd_r)

    def test_03_pad_tail_m_n_k_and_row_padding(self) -> None:
        # 2D PADDED_ROW with M/N tails + row padding; sentinel region outside descriptor preserved.
        dd = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(4, 6),
            valid_m=3, valid_n=4, offset_bytes=2, row_stride_bytes=8,
        )
        dst = self.sentinel(40, 0x31)
        for pad_value in (-7, 0, 127, 300, -500):
            rc, got = self.c_pad_tail(dd, dst, pad_value)
            self.assert_ref_op(rc, got, ref_pad_tail, dd, dst, pad_value)
            # Valid interior must remain untouched sentinel.
            self.assertEqual(got[2], dst[2])
        # Explicit spot checks for pad saturation/row-padding pattern.
        rc, got = self.c_pad_tail(dd, dst, 300)
        self.assertEqual(rc, LP_OK)
        for row in range(4):
            row_off = 2 + row * 8
            self.assertEqual(got[row_off + 6:row_off + 8], bytes([127, 127]))
        self.assertEqual(got[2 + 3 * 8 + 0:2 + 3 * 8 + 6], bytes([127] * 6))
        self.assertEqual(got[2 + 0 * 8 + 4:2 + 0 * 8 + 6], bytes([127, 127]))

        # 3D INT16 M/N/K tails with little-endian pad pattern.
        dd3 = make_desc(
            dtype=_DTYPE_INT16, dims=(3, 4, 5), valid_m=2, valid_n=3, valid_k=4,
            offset_bytes=2,
        )
        dst3 = self.sentinel(160, 0x41)
        rc, got = self.c_pad_tail(dd3, dst3, 0x1234)
        self.assert_ref_op(rc, got, ref_pad_tail, dd3, dst3, 0x1234)
        # A tail element at coord (2,0,0) has offset 2 + (2*4*5)*2 = 82.
        self.assertEqual(got[82:84], bytes([0x34, 0x12]))
        # Valid region element (0,0,0) unchanged.
        self.assertEqual(got[2:4], dst3[2:4])

        # 2D valid_k alias when valid_n == 0: valid dims become (2,3).
        dd2k = make_desc(dtype=_DTYPE_UINT8, dims=(3, 5), valid_m=2, valid_k=3)
        dst2k = self.sentinel(24, 0x51)
        rc, got = self.c_pad_tail(dd2k, dst2k, 255)
        self.assert_ref_op(rc, got, ref_pad_tail, dd2k, dst2k, 255)
        self.assertEqual(got[2 * 5: 2 * 5 + 5], bytes([255] * 5))
        self.assertEqual(got[0 * 5 + 3: 0 * 5 + 5], bytes([255, 255]))

        # No valid tails: only row padding bytes change.
        dd_np = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(3, 4),
            offset_bytes=1, row_stride_bytes=7,
        )
        dst_np = self.sentinel(32, 0x61)
        for pad_value in (-1, 123):
            rc, got = self.c_pad_tail(dd_np, dst_np, pad_value)
            self.assert_ref_op(rc, got, ref_pad_tail, dd_np, dst_np, pad_value)
            for row in range(3):
                ro = 1 + row * 7
                self.assertEqual(got[ro:ro + 4], dst_np[ro:ro + 4])
                self.assertEqual(got[ro + 4:ro + 7], bytes([pad_value & 0xFF] * 3))

        # 4-bit packed row-padding bytes repeat the saturated nibble pattern.
        dd4 = make_desc(
            dtype=_DTYPE_INT4, layout=_LAYOUT_PADDED_ROW, dims=(2, 5),
            row_stride_bytes=4, offset_bytes=0, valid_m=1, valid_n=4,
        )
        dst4 = self.sentinel(12, 0x71)
        rc, got = self.c_pad_tail(dd4, dst4, 20)
        self.assert_ref_op(rc, got, ref_pad_tail, dd4, dst4, 20)
        # INT4 saturates 20 -> 7; padding bytes at logical byte 3..4 per row are 0x77.
        self.assertEqual(got[3], 0x77)
        self.assertEqual(got[4 + 3], 0x77)
        # UINT4 saturation (e.g., 20 -> 15 => 0xFF) and negative clamp to 0.
        ddu4 = make_desc(
            dtype=_DTYPE_UINT4, layout=_LAYOUT_PADDED_ROW, dims=(2, 5),
            row_stride_bytes=4,
        )
        rc, got = self.c_pad_tail(ddu4, self.sentinel(12, 0x72), 20)
        self.assert_ref_op(rc, got, ref_pad_tail, ddu4, self.sentinel(12, 0x72), 20)
        self.assertEqual(got[3], 0xFF)
        rc, got = self.c_pad_tail(ddu4, self.sentinel(12, 0x73), -5)
        self.assert_ref_op(rc, got, ref_pad_tail, ddu4, self.sentinel(12, 0x73), -5)
        self.assertEqual(got[3], 0x00)

        # Errors: TILED_BLOCKED, float dtype, null descriptor/data, zero-count no-op.
        tiled = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, dims=(2, 2))
        self.assertEqual(self.c_pad_tail(tiled, self.sentinel(8), 0)[0], LP_ERR_UNSUPPORTED_OP)
        fp = make_desc(dtype=_DTYPE_FP32, dims=(2, 2))
        self.assertEqual(self.c_pad_tail(fp, self.sentinel(16), 0)[0], LP_ERR_UNSUPPORTED_DTYPE)
        self.assertEqual(int(self.lib.lib.lp_layout_pad_tail(None, None, 0)), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_pad_tail(ctypes.byref(dd), None, 0)), LP_ERR_NULL_PTR)
        empty = make_desc(dtype=_DTYPE_INT8, ndim=0, dims=(0, 0, 0, 0, 0, 0))
        self.assertEqual(int(self.lib.lib.lp_layout_pad_tail(ctypes.byref(empty), None, 7)), LP_OK)

        # Fixed-seed property loop over 2D/3D tail/padding combinations.
        rng = random.Random(0x7A11)
        for case in range(12):
            with self.subTest(property_case=case):
                ndim = rng.choice((2, 2, 3))
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16, _DTYPE_INT32))
                elem_bytes = _DTYPE_INFO[dtype][1]
                dims = tuple(rng.randint(2, 5) for _ in range(ndim))
                row_bytes = elem_bytes
                for d in dims[1:]:
                    row_bytes *= d
                row_stride = row_bytes + (rng.randint(0, 4) if rng.random() < 0.7 else 0)
                layout = _LAYOUT_PADDED_ROW if row_stride > row_bytes else _LAYOUT_RAW
                valid_m = rng.randint(1, dims[0])
                valid_n = rng.randint(1, dims[1])
                valid_k = rng.randint(1, dims[2]) if ndim == 3 else 0
                offset = rng.randint(0, 3)
                dd_p = make_desc(
                    dtype=dtype, layout=layout, ndim=ndim, dims=dims,
                    valid_m=valid_m, valid_n=valid_n, valid_k=valid_k,
                    offset_bytes=offset, row_stride_bytes=row_stride if ndim >= 2 else 0,
                )
                span = offset + row_stride * dims[0] + 8
                dst_p = self.sentinel(span, 0xA0 + case)
                pad_value = rng.choice((-30000, -129, -7, 0, 7, 129, 300, 40000))
                rc, got = self.c_pad_tail(dd_p, dst_p, pad_value)
                self.assert_ref_op(rc, got, ref_pad_tail, dd_p, dst_p, pad_value)

    def test_04_transpose_and_compact_rows(self) -> None:
        # Rectangular 2D transpose with PADDED_ROW source and destination + offsets.
        sd = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(2, 5),
            offset_bytes=2, row_stride_bytes=8,
        )
        dd = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(5, 2),
            offset_bytes=1, row_stride_bytes=5,
        )
        src = self.sentinel(32, 0x13)
        dst = self.sentinel(32, 0x27)
        rc, got = self.c_transpose(src, sd, dst, dd)
        self.assert_ref_op(rc, got, ref_transpose, src, sd, dst, dd)
        # Padding bytes in destination remain untouched sentinel.
        for row in range(5):
            ro = 1 + row * 5
            self.assertEqual(got[ro + 2:ro + 5], dst[ro + 2:ro + 5])

        # Rank-3 reversal transpose with narrow dtype conversion.
        sd3 = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(2, 3, 4))
        dd3 = make_desc(dtype=_DTYPE_INT16, ndim=3, dims=(4, 3, 2))
        src3 = self.random_bytes(random.Random(0x4242), 24)
        dst3 = self.sentinel(48, 0x91)
        rc, got = self.c_transpose(src3, sd3, dst3, dd3)
        self.assert_ref_op(rc, got, ref_transpose, src3, sd3, dst3, dd3)

        # In-place square 2D transpose through symmetric coordinate swaps.
        sq = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_RAW, dims=(4, 4), offset_bytes=2)
        buf = bytearray(self.sentinel(20, 0x67))
        orig = bytes(buf)
        ref_t = bytearray(orig)
        sv_sq = RefView(sq)
        for r in range(4):
            for c in range(4):
                if r < c:
                    o1, _ = sv_sq._offset_and_nibble([r, c])
                    o2, _ = sv_sq._offset_and_nibble([c, r])
                    ref_t[o1], ref_t[o2] = ref_t[o2], ref_t[o1]
        arr = _u8_array(bytes(buf))
        rc = int(self.lib.lib.lp_layout_transpose(
            _u8_ptr(arr), ctypes.byref(sq), _u8_ptr(arr), ctypes.byref(sq)
        ))
        self.assertEqual(rc, LP_OK)
        self.assertEqual(_bytes_from(arr, len(buf)), bytes(ref_t))
        # Padding/sentinel outside descriptor unchanged by in-place transpose.
        self.assertEqual(bytes(ref_t[:2]), orig[:2])

        # In-place reshape copy: forward compaction, backward expansion, identity and
        # deterministically rejected bidirectional-overlap cases.
        def _reshape_in_place(
            buf_init: bytes,
            src_stride: int,
            in_rows: int,
            in_cols: int,
            dst_stride: int,
            out_rows: int,
            out_cols: int,
            eb: int,
        ) -> tuple[int, bytes]:
            arr = _u8_array(bytes(buf_init))
            rc_r = int(self.lib.lib.lp_layout_reshape_copy_2d(
                _u8_ptr(arr), src_stride, _u8_ptr(arr), dst_stride,
                in_rows, in_cols, out_rows, out_cols, eb,
            ))
            return rc_r, _bytes_from(arr, len(buf_init))

        def _reshape_ref(
            buf_init: bytes,
            src_stride: int,
            in_rows: int,
            in_cols: int,
            dst_stride: int,
            out_rows: int,
            out_cols: int,
            eb: int,
        ) -> bytes:
            src = bytes(buf_init)
            out = bytearray(buf_init)
            total = in_rows * in_cols
            for k in range(total):
                sr = (k // in_cols) * src_stride + (k % in_cols) * eb
                dr = (k // out_cols) * dst_stride + (k % out_cols) * eb
                out[dr:dr + eb] = src[sr:sr + eb]
            return bytes(out)

        # Padded-row compaction (2x24 stride 32 -> 1x48 stride 48) overwrites in place
        # safely in forward order.
        comp_init = bytes(((i * 13 + 7) & 0xFF) for i in range(96))
        rc_c, got_c = _reshape_in_place(comp_init, 32, 2, 24, 48, 1, 48, 1)
        self.assertEqual(rc_c, LP_OK)
        self.assertEqual(
            got_c, _reshape_ref(comp_init, 32, 2, 24, 48, 1, 48, 1),
        )
        # Dense -> padded expansion (1x48 -> 2x24 stride 32) copies safely in reverse.
        exp_init = bytes(((i * 17 + 3) & 0xFF) for i in range(96))
        rc_e, got_e = _reshape_in_place(exp_init, 48, 1, 48, 32, 2, 24, 1)
        self.assertEqual(rc_e, LP_OK)
        self.assertEqual(
            got_e, _reshape_ref(exp_init, 48, 1, 48, 32, 2, 24, 1),
        )
        # Same shape + same stride is an identity no-op.
        ident_init = bytes(range(64))
        rc_i, got_i = _reshape_in_place(ident_init, 8, 2, 4, 8, 2, 4, 1)
        self.assertEqual(rc_i, LP_OK)
        self.assertEqual(got_i, ident_init)
        # 4-byte elements compact forward as well.
        comp4_init = bytes(((i * 29 + 11) & 0xFF) for i in range(96))
        rc_c4, got_c4 = _reshape_in_place(comp4_init, 16, 2, 3, 24, 1, 6, 4)
        self.assertEqual(rc_c4, LP_OK)
        self.assertEqual(
            got_c4, _reshape_ref(comp4_init, 16, 2, 3, 24, 1, 6, 4),
        )
        # Mixed-sign overlap (source 2x4 stride 7 -> dest 4x2 stride 3) has no safe
        # single direction; reject before writes keeping the buffer intact.
        mix_init = bytes(((i * 5 + 1) & 0xFF) for i in range(32))
        rc_m, got_m = _reshape_in_place(mix_init, 7, 2, 4, 3, 4, 2, 1)
        self.assertEqual(rc_m, LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(got_m, mix_init)

        # In-place non-square is rejected; mismatched shape/ndim rejected; TILED rejected.
        nonsq = make_desc(dims=(2, 3))
        arr_ns = _u8_array(self.sentinel(8))
        self.assertEqual(int(self.lib.lib.lp_layout_transpose(
            _u8_ptr(arr_ns), ctypes.byref(nonsq), _u8_ptr(arr_ns), ctypes.byref(nonsq)
        )), LP_ERR_INVALID_ARG)
        wrong_shape = make_desc(dims=(4, 5), dtype=_DTYPE_INT8)
        self.assertEqual(self.c_transpose(src, sd, self.sentinel(32), wrong_shape)[0], LP_ERR_INVALID_ARG)
        wrong_rank = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(5, 2, 1))
        self.assertEqual(self.c_transpose(src, sd, self.sentinel(32), wrong_rank)[0], LP_ERR_INVALID_ARG)
        tiled = make_desc(layout=_LAYOUT_TILED_BLOCKED, dims=(5, 2))
        self.assertEqual(self.c_transpose(src, sd, self.sentinel(32), tiled)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(self.c_transpose(src, make_desc(layout=_LAYOUT_TILED_BLOCKED, dims=(2, 5)),
                                         self.sentinel(32), dd)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(int(self.lib.lib.lp_layout_transpose(None, None, None, None)), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_transpose(None, ctypes.byref(sd), None, ctypes.byref(dd))),
                         LP_ERR_NULL_PTR)

        # Compact rows: full shape compaction from PADDED_ROW/custom-stride to dense RAW.
        sd_c = make_desc(
            dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, dims=(3, 5),
            offset_bytes=2, row_stride_bytes=8,
        )
        dd_c = make_desc(dtype=_DTYPE_UINT8, dims=(3, 5))
        src_c = self.sentinel(40, 0x45)
        dst_c = self.sentinel(16, 0x46)
        rc, got = self.c_compact(src_c, sd_c, dst_c, dd_c)
        self.assert_ref_op(rc, got, ref_compact_rows, src_c, sd_c, dst_c, dd_c)

        # Valid-extent compaction into a smaller destination shape.
        sd_v = make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_PADDED_ROW, dims=(4, 6),
            valid_m=3, valid_n=4, offset_bytes=1, row_stride_bytes=8,
        )
        dd_v = make_desc(dtype=_DTYPE_INT8, dims=(3, 4))
        src_v = self.sentinel(48, 0x47)
        dst_v = self.sentinel(12, 0x48)
        rc, got = self.c_compact(src_v, sd_v, dst_v, dd_v)
        self.assert_ref_op(rc, got, ref_compact_rows, src_v, sd_v, dst_v, dd_v)

        # Custom byte strides compaction and dtype conversion.
        sd_s = make_desc(dtype=_DTYPE_INT16, dims=(2, 3), byte_strides=(12, 4), offset_bytes=2)
        dd_s = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_ONCHIP, dims=(2, 3), offset_bytes=1)
        src_s = self.sentinel(40, 0x49)
        dst_s = self.sentinel(16, 0x4A)
        rc, got = self.c_compact(src_s, sd_s, dst_s, dd_s)
        self.assert_ref_op(rc, got, ref_compact_rows, src_s, sd_s, dst_s, dd_s)

        # Compact packed 4-bit valid region into dense packed output (even trailing elements).
        sd_p = make_desc(
            dtype=_DTYPE_INT4, layout=_LAYOUT_PADDED_ROW, dims=(2, 5),
            valid_m=1, valid_n=4, row_stride_bytes=4, offset_bytes=0,
        )
        dd_p = make_desc(dtype=_DTYPE_INT4, dims=(1, 4))
        src_p = self.sentinel(12, 0x4B)
        dst_p = self.sentinel(8, 0x4C)
        rc, got = self.c_compact(src_p, sd_p, dst_p, dd_p)
        self.assert_ref_op(rc, got, ref_compact_rows, src_p, sd_p, dst_p, dd_p)

        # Invalid compact shapes / TILED / nulls.
        bad_dst = make_desc(dtype=_DTYPE_INT8, dims=(2, 5))
        self.assertEqual(self.c_compact(src_v, sd_v, self.sentinel(12), bad_dst)[0], LP_ERR_INVALID_ARG)
        bad_rank = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(3, 4, 1))
        self.assertEqual(self.c_compact(src_v, sd_v, self.sentinel(12), bad_rank)[0], LP_ERR_INVALID_ARG)
        # Destination shape differs, source has no valid tails => invalid arg.
        self.assertEqual(self.c_compact(src_c, sd_c, self.sentinel(12), make_desc(dims=(2, 5)))[0],
                         LP_ERR_INVALID_ARG)
        self.assertEqual(self.c_compact(src_c, sd_c, self.sentinel(16),
                                        make_desc(layout=_LAYOUT_TILED_BLOCKED, dims=(3, 5)))[0],
                         LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(int(self.lib.lib.lp_layout_compact_rows(None, None, None, None)), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_compact_rows(None, ctypes.byref(sd_c), None,
                                                                 ctypes.byref(dd_c))), LP_ERR_NULL_PTR)

        # Fixed-seed property loop for transpose and compact.
        rng = random.Random(0xC0DE)
        for case in range(10):
            with self.subTest(property_case=case):
                ndim = rng.choice((2, 2, 3))
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16))
                elem_bytes = _DTYPE_INFO[dtype][1]
                dims = tuple(rng.randint(1, 4) for _ in range(ndim))
                row_bytes = elem_bytes
                for d in dims[1:]:
                    row_bytes *= d
                row_stride = row_bytes + rng.randint(0, 3)
                sd_t = make_desc(
                    dtype=dtype, layout=rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW)),
                    ndim=ndim, dims=dims, offset_bytes=rng.randint(0, 2),
                    row_stride_bytes=row_stride if rng.random() < 0.7 else 0,
                )
                rev_dims = tuple(reversed(dims))
                rev_row_bytes = elem_bytes
                for d in rev_dims[1:]:
                    rev_row_bytes *= d
                dd_t = make_desc(
                    dtype=dtype, layout=rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW)),
                    ndim=ndim, dims=rev_dims, offset_bytes=rng.randint(0, 2),
                    row_stride_bytes=rev_row_bytes + rng.randint(0, 3),
                )
                total_span = max(2, row_bytes * dims[0] + 8)
                src_t = self.random_bytes(rng, total_span + 16)
                dst_t = self.sentinel(total_span + 16, 0xB0 + case)
                rc, got = self.c_transpose(src_t, sd_t, dst_t, dd_t)
                self.assert_ref_op(rc, got, ref_transpose, src_t, sd_t, dst_t, dd_t)

                valid_m = rng.randint(1, dims[0])
                valid_n = rng.randint(1, dims[1])
                valid_k = rng.randint(1, dims[2]) if ndim == 3 else 0
                sd_vp = make_desc(
                    dtype=dtype, layout=_LAYOUT_PADDED_ROW, ndim=ndim, dims=dims,
                    valid_m=valid_m, valid_n=valid_n, valid_k=valid_k,
                    offset_bytes=1, row_stride_bytes=row_bytes + 3,
                )
                valid_dims = (valid_m, valid_n) if ndim == 2 else (valid_m, valid_n, valid_k)
                dd_vp = make_desc(dtype=dtype, ndim=ndim, dims=valid_dims, offset_bytes=1)
                src_vp = self.random_bytes(rng, total_span + 16)
                dst_vp = self.sentinel(total_span + 16, 0xC0 + case)
                rc, got = self.c_compact(src_vp, sd_vp, dst_vp, dd_vp)
                self.assert_ref_op(rc, got, ref_compact_rows, src_vp, sd_vp, dst_vp, dd_vp)


class TestLayoutQuantIm2colPad(_LayoutTestBase):
    def test_05_quantize_dequantize_unit_scale_zp_and_roundtrip(self) -> None:
        src_values = [-100000, -70000, -40000, -1000, -129, -128, -7, -1, 0, 1, 7, 127, 255, 32767, 80000]
        quant_cases = [
            ("int8_none", _DTYPE_INT8, _QUANT_NONE, 9, 0),
            ("uint8_affine_zp10", _DTYPE_UINT8, _QUANT_PER_TENSOR_AFFINE, -10, 0),
            ("int8_affine_zp_neg", _DTYPE_INT8, _QUANT_PER_TENSOR_AFFINE, -5, 0),
            ("int16_sym", _DTYPE_INT16, _QUANT_PER_TENSOR_SYM, 0, 0),
            ("int32_per_channel", _DTYPE_INT32, _QUANT_PER_CHANNEL_SYM, 100, 0),
            ("int4_group", _DTYPE_INT4, _QUANT_GROUP_SYM, 0, 16),
            ("uint4_affine", _DTYPE_UINT4, _QUANT_PER_TENSOR_AFFINE, 3, 0),
        ]
        rng = random.Random(0x0A0B)
        for idx, (name, dtype, mode, zp, group) in enumerate(quant_cases):
            with self.subTest(case=name):
                vals = [src_values[(i + idx) % len(src_values)] for i in range(15)]
                # Use a destination shape that maps all 15 values deterministically.
                if dtype in (_DTYPE_INT4, _DTYPE_UINT4):
                    # Packed 4-bit types use a dense 1-D shape of 15 elements.
                    dd = make_desc(dtype=dtype, ndim=1, dims=(15,), offset_bytes=1)
                    buf_len = 16
                else:
                    elem_bytes = _DTYPE_INFO[dtype][1]
                    row_stride = 5 * elem_bytes + 2
                    dd = make_desc(
                        dtype=dtype, layout=_LAYOUT_PADDED_ROW, ndim=2, dims=(3, 5),
                        offset_bytes=2, row_stride_bytes=row_stride,
                    )
                    buf_len = 2 + row_stride * 3 + 4
                quant = make_quant(mode=mode, zero_point=zp, group_size=group)
                dst_init = self.sentinel(buf_len, 0x20 + idx)
                rc, got = self.c_quantize(vals, dd, dst_init, quant)
                self.assert_ref_op(rc, got, ref_quantize, vals, dd, dst_init, quant)
                # Destination region outside logical span must be untouched.
                self.assertEqual(got[:dd.offset_bytes], dst_init[:dd.offset_bytes])

                # Dequantize back from the same descriptor/layout (compact int32 output).
                dd_count = RefView(dd).count
                out_init = [-777] * dd_count if dd_count > 0 else [0]
                rc2, got_vals = self.c_dequantize(got, dd, out_init, quant)
                self.assert_ref_op(rc2, got_vals, ref_dequantize, got, dd, out_init, quant)

                # Roundtrip when values survive destination range + zp.
                if dtype in (_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16, _DTYPE_INT32, _DTYPE_INT4, _DTYPE_UINT4):
                    lo, hi = _DTYPE_INFO[dtype][6]
                    zp_eff = 0 if mode == _QUANT_NONE else zp
                    in_range = [max(-2147483648, min(2147483647, v)) for v in vals]
                    expected_rt = []
                    for v in in_range:
                        q = max(lo, min(hi, v + zp_eff))
                        expected_rt.append(q - zp_eff)
                    self.assertEqual(got_vals[:len(vals)], expected_rt)

        # Mode NONE ignores quant.zero_point entirely; affine applies it; saturation clamps.
        dd8 = make_desc(dtype=_DTYPE_UINT8, dims=(1, 4), offset_bytes=1)
        q_none = make_quant(mode=_QUANT_NONE, zero_point=99)
        rc, got_none = self.c_quantize([-3, 0, 3, 300], dd8, self.sentinel(8, 0xAA), q_none)
        self.assert_ref_op(rc, got_none, ref_quantize, [-3, 0, 3, 300], dd8, self.sentinel(8, 0xAA), q_none)
        self.assertEqual(got_none[1:5], bytes([0, 0, 3, 255]))
        q_aff = make_quant(mode=_QUANT_PER_TENSOR_AFFINE, zero_point=5)
        rc, got_aff = self.c_quantize([-3, 0, 3, 300], dd8, self.sentinel(8, 0xAA), q_aff)
        self.assert_ref_op(rc, got_aff, ref_quantize, [-3, 0, 3, 300], dd8, self.sentinel(8, 0xAA), q_aff)
        self.assertEqual(got_aff[1:5], bytes([2, 5, 8, 255]))

        # INT4/UINT4 nibble order and saturation (low nibble = even logical index).
        for dtype, vals, expected in (
            (_DTYPE_INT4, [0, 1, 2, 3, 4, 5, 6, 7], bytes([0x10, 0x32, 0x54, 0x76])),
            (_DTYPE_INT4, [-8, -1, -9, 8], bytes([0xF8, 0x78])),
            (_DTYPE_UINT4, [0, 15, -2, 20], bytes([0xF0, 0xF0])),
        ):
            with self.subTest(packed_dtype=dtype):
                dd4 = make_desc(dtype=dtype, ndim=1, dims=(len(vals),))
                q0 = make_quant(mode=_QUANT_NONE)
                rc, got = self.c_quantize(vals, dd4, self.sentinel(len(expected) + 2, 0xBB), q0)
                self.assert_ref_op(rc, got, ref_quantize, vals, dd4, self.sentinel(len(expected) + 2, 0xBB), q0)
                self.assertEqual(got[:len(expected)], expected)
                self.assertEqual(got[len(expected):], self.sentinel(len(expected) + 2, 0xBB)[len(expected):])

        # Dequantize reads strided/byte-strided descriptors in logical linear order.
        sd_str = make_desc(
            dtype=_DTYPE_INT16, dims=(2, 3), byte_strides=(16, 4), offset_bytes=2,
        )
        raw = bytearray(self.sentinel(32, 0xCC))
        vals_int16 = [-32768, -1, 0, 1, 100, 32767]
        for idx, val in enumerate(vals_int16):
            off = 2 + (idx // 3) * 16 + (idx % 3) * 4
            struct.pack_into("<h", raw, off, val)
        raw_bytes = bytes(raw)
        q_aff2 = make_quant(mode=_QUANT_PER_TENSOR_AFFINE, zero_point=-7)
        rc, got_dq = self.c_dequantize(raw_bytes, sd_str, [0] * 6, q_aff2)
        self.assert_ref_op(rc, got_dq, ref_dequantize, raw_bytes, sd_str, [0] * 6, q_aff2)
        self.assertEqual(got_dq, [v + 7 for v in vals_int16])

        # Invalid arguments / layouts / quant descriptors.
        q_ok = make_quant(mode=_QUANT_NONE)
        dd_ok = make_desc(dtype=_DTYPE_INT8, dims=(2, 2))
        src_arr = _i32_array([0] * 4)
        out_arr = _u8_array(self.sentinel(8))
        self.assertEqual(int(self.lib.lib.lp_layout_quantize(
            None, ctypes.byref(dd_ok), _u8_ptr(out_arr), ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_quantize(
            _i32_ptr(src_arr), None, _u8_ptr(out_arr), ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_quantize(
            _i32_ptr(src_arr), ctypes.byref(dd_ok), None, ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_quantize(
            _i32_ptr(src_arr), ctypes.byref(dd_ok), _u8_ptr(out_arr), None
        )), LP_ERR_NULL_PTR)
        self.assertEqual(self.c_quantize([0] * 4, make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, dims=(2, 2),
        ), self.sentinel(8), q_ok)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(self.c_quantize([0] * 4, make_desc(
            dtype=_DTYPE_FP32, dims=(2, 2),
        ), self.sentinel(16), q_ok)[0], LP_ERR_UNSUPPORTED_DTYPE)
        for bad_quant, code in (
            (make_quant(mode=5), LP_ERR_BAD_PLAN),
            (make_quant(mode=_QUANT_NONE, reserved0=1), LP_ERR_BAD_PLAN),
            (make_quant(mode=_QUANT_NONE, group_size=8), LP_ERR_BAD_PLAN),
            (make_quant(mode=_QUANT_GROUP_SYM, group_size=0), LP_ERR_BAD_PLAN),
        ):
            with self.subTest(bad_quant_mode=bad_quant.mode, bad_quant_rsv=bad_quant.reserved0,
                              bad_quant_group=bad_quant.group_size):
                self.assertEqual(self.c_quantize([0] * 4, dd_ok, self.sentinel(8), bad_quant)[0], code)
                try:
                    ref_quantize([0] * 4, dd_ok, self.sentinel(8), bad_quant)
                    self.fail("reference should reject invalid quant descriptor")
                except RefFail as exc:
                    self.assertEqual(exc.code, code)
        # packed 4-bit custom strides reject when addressed.
        p4_custom = make_desc(dtype=_DTYPE_INT4, dims=(1, 4), byte_strides=(2, 1))
        self.assertEqual(self.c_quantize([0] * 4, p4_custom, self.sentinel(8), q_ok)[0],
                         LP_ERR_UNSUPPORTED_OP)
        p4_in = make_desc(dtype=_DTYPE_INT4, dims=(4,), byte_strides=(1,))
        self.assertEqual(self.c_dequantize(self.sentinel(4), p4_in, [0] * 4, q_ok)[0],
                         LP_ERR_UNSUPPORTED_OP)
        # Null / TILED / float dequantize errors.
        self.assertEqual(int(self.lib.lib.lp_layout_dequantize(None, None, None, None)), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_dequantize(
            _u8_ptr(out_arr), None, _i32_ptr(src_arr), ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_dequantize(
            None, ctypes.byref(dd_ok), _i32_ptr(src_arr), ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_dequantize(
            _u8_ptr(out_arr), ctypes.byref(dd_ok), None, ctypes.byref(q_ok)
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_dequantize(
            _u8_ptr(out_arr), ctypes.byref(dd_ok), _i32_ptr(src_arr), None
        )), LP_ERR_NULL_PTR)
        self.assertEqual(self.c_dequantize(self.sentinel(4), make_desc(
            dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, dims=(2, 2),
        ), [0] * 4, q_ok)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(self.c_dequantize(self.sentinel(16), make_desc(
            dtype=_DTYPE_FP32, dims=(2, 2),
        ), [0] * 4, q_ok)[0], LP_ERR_UNSUPPORTED_DTYPE)

        # Fixed-seed quantize/dequantize property loop over dtypes, shapes and strides.
        rng = random.Random(0x5071)
        for case in range(12):
            with self.subTest(property_case=case):
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16, _DTYPE_INT32))
                elem_bytes = _DTYPE_INFO[dtype][1]
                ndim = rng.choice((1, 2))
                if ndim == 1:
                    dims = (rng.randint(1, 6),)
                    start = 0
                else:
                    dims = (rng.randint(1, 3), rng.randint(1, 4))
                    start = rng.randint(0, 3)
                total = 1
                for d in dims:
                    total *= d
                row_bytes = elem_bytes
                for d in dims[1:]:
                    row_bytes *= d
                row_stride = row_bytes + (rng.randint(0, 3) if ndim == 2 and rng.random() < 0.6 else 0)
                offset = 0 if ndim == 1 else rng.randint(0, 3)
                layout = _LAYOUT_PADDED_ROW if row_stride > row_bytes else _LAYOUT_RAW
                dd_q = make_desc(
                    dtype=dtype, layout=layout, ndim=ndim, dims=dims,
                    offset_bytes=offset, row_stride_bytes=row_stride,
                )
                eff_stride = (row_stride or row_bytes) if ndim == 2 else row_bytes
                span = offset + eff_stride * (dims[0] if ndim == 2 else total) + 8
                vals = [rng.randint(-100000, 100000) for _ in range(total)]
                mode = rng.choice((_QUANT_NONE, _QUANT_PER_TENSOR_AFFINE, _QUANT_PER_TENSOR_SYM))
                zp = 0 if mode != _QUANT_PER_TENSOR_AFFINE else rng.randint(-50, 50)
                q = make_quant(mode=mode, zero_point=zp)
                dst_init = self.sentinel(span, 0xD0 + case)
                rc, got = self.c_quantize(vals, dd_q, dst_init, q)
                self.assert_ref_op(rc, got, ref_quantize, vals, dd_q, dst_init, q)
                out_init = [rng.randint(-1000, 1000) for _ in range(total)]
                rc2, got_dq = self.c_dequantize(got, dd_q, out_init, q)
                self.assert_ref_op(rc2, got_dq, ref_dequantize, got, dd_q, out_init, q)

    def test_06_im2col_geometry_padding_dilation_and_tails(self) -> None:
        rng = random.Random(0x121C01)

        # 3-D HWC source -> 2-D [M_rows, K_cols] symmetric geometry with K tail.
        sd = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(3, 4, 2))
        # H=3,W=4,C=2; kh=2,kw=3,stride=(1,2),pad=(1,1),dil=1 -> OH=(3+2-2)/1+1=4,
        # OW=(4+2-3)/2+1=2 -> rows=8, K_expected=12, K_cols=14.
        dd = make_desc(dtype=_DTYPE_INT8, dims=(8, 14), offset_bytes=1)
        src = self.sentinel(24, 0x11)
        dst = self.sentinel(1 + 8 * 14 + 8, 0x22)
        rc, got = self.c_im2col(src, sd, dst, dd, 2, 3, 1, 2, 1, 1, 1, 1)
        self.assert_ref_op(rc, got, ref_im2col, src, sd, dst, dd, 2, 3, 1, 2, 1, 1, 1, 1)
        # K tail columns 12..13 of every row are zero-filled.
        for row in range(8):
            base = 1 + row * 14
            self.assertEqual(got[base + 12:base + 14], b"\x00\x00")

        # 2-D asym vs sym output geometry selection using same parameters (pad_t=pad_l=1).
        sd_a = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(3, 3, 1))
        # sym: num=5, span=2, stride=1 -> OH=4,OW=4 -> sym_rows=16; asym: num=4 -> 3x3=9.
        src_a = self.sentinel(9, 0x33)
        for rows, expected_mode in ((9, "asym"), (10, "asym"), (16, "sym"), (20, "sym_padded")):
            with self.subTest(rows=rows, geometry=expected_mode):
                dd_a = make_desc(dtype=_DTYPE_UINT8, ndim=2, dims=(rows, 4), offset_bytes=2)
                dst_a = self.sentinel(2 + rows * 4 + 4, 0x44)
                rc, got = self.c_im2col(src_a, sd_a, dst_a, dd_a, 2, 2, 1, 1, 1, 1, 1, 1)
                self.assert_ref_op(rc, got, ref_im2col, src_a, sd_a, dst_a, dd_a, 2, 2, 1, 1, 1, 1, 1, 1)
                if expected_mode in ("sym_padded",):
                    # Rows beyond sym_rows (16) are fully zero.
                    for row in range(16, rows):
                        base = 2 + row * 4
                        self.assertEqual(got[base:base + 4], b"\x00" * 4)
        # Too few M rows (< asym_rows=9) rejects BOUNDS.
        dd_small = make_desc(dtype=_DTYPE_UINT8, dims=(8, 4))
        self.assertEqual(self.c_im2col(src_a, sd_a, self.sentinel(40), dd_small,
                                       2, 2, 1, 1, 1, 1, 1, 1)[0], LP_ERR_BOUNDS)
        # K_cols smaller than kh*kw*C rejects BOUNDS.
        dd_k = make_desc(dtype=_DTYPE_UINT8, dims=(9, 3))
        self.assertEqual(self.c_im2col(src_a, sd_a, self.sentinel(40), dd_k,
                                       2, 2, 1, 1, 1, 1, 1, 1)[0], LP_ERR_BOUNDS)

        # 4-D NHWC source -> 4-D dst with extra destination batch zero-filled; dilation=2.
        sd4 = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(2, 3, 4, 2))
        # kh=2,kw=2,stride=1,pad=(1,1),dil=(2,2): span_h=3, span_w=3, OH=3,OW=4.
        dd4 = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(3, 3, 4, 8), offset_bytes=3)
        src4 = self.sentinel(2 * 3 * 4 * 2, 0x55)
        dst4 = self.sentinel(3 + 3 * 3 * 4 * 8 + 6, 0x66)
        rc, got = self.c_im2col(src4, sd4, dst4, dd4, 2, 2, 1, 1, 1, 1, 2, 2)
        self.assert_ref_op(rc, got, ref_im2col, src4, sd4, dst4, dd4, 2, 2, 1, 1, 1, 1, 2, 2)
        # Batch slice 2 (extra) must be all zeros.
        batch_stride = 3 * 4 * 8
        self.assertEqual(got[3 + 2 * batch_stride:3 + 3 * batch_stride], b"\x00" * batch_stride)
        # dst batch smaller than src batch -> BOUNDS.
        dd4_small = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(1, 3, 4, 8))
        self.assertEqual(self.c_im2col(src4, sd4, self.sentinel(3 * 3 * 4 * 8), dd4_small,
                                       2, 2, 1, 1, 1, 1, 2, 2)[0], LP_ERR_BOUNDS)

        # 3-D dst [OH,OW,K_cols] requires n_batch == 1.
        sd3b1 = make_desc(dtype=_DTYPE_UINT8, ndim=3, dims=(2, 3, 2))
        dd3d = make_desc(dtype=_DTYPE_UINT8, layout=_LAYOUT_PADDED_ROW, ndim=3,
                         dims=(2, 2, 4), offset_bytes=1, row_stride_bytes=10)
        src3 = self.sentinel(12, 0x77)
        dst3 = self.sentinel(48, 0x88)
        rc, got = self.c_im2col(src3, sd3b1, dst3, dd3d, 2, 1, 1, 1, 1, 0, 1, 1)
        self.assert_ref_op(rc, got, ref_im2col, src3, sd3b1, dst3, dd3d, 2, 1, 1, 1, 1, 0, 1, 1)
        dd3b2 = make_desc(dtype=_DTYPE_UINT8, ndim=3, dims=(2, 2, 4))
        self.assertEqual(self.c_im2col(src4, sd4, self.sentinel(3 * 2 * 2 * 4), dd3b2,
                                       2, 2, 1, 1, 1, 1, 1, 1)[0], LP_ERR_INVALID_ARG)

        # dtype conversion clamps out-of-range source values.
        sd_u8 = make_desc(dtype=_DTYPE_UINT8, ndim=3, dims=(1, 2, 2))
        src_u8 = bytes([0, 200, 100, 255])
        dd_i8 = make_desc(dtype=_DTYPE_INT8, ndim=3, dims=(1, 2, 4))
        rc, got = self.c_im2col(src_u8, sd_u8, self.sentinel(8), dd_i8, 1, 1, 1, 1, 0, 0, 1, 1)
        self.assert_ref_op(rc, got, ref_im2col, src_u8, sd_u8, self.sentinel(8), dd_i8,
                           1, 1, 1, 1, 0, 0, 1, 1)

        # Invalid parameters, ranks, TILED, nulls.
        for bad_args, expected in (
            ((0, 1, 1, 1, 0, 0, 1, 1), LP_ERR_INVALID_ARG),
            ((1, 0, 1, 1, 0, 0, 1, 1), LP_ERR_INVALID_ARG),
            ((1, 1, 0, 1, 0, 0, 1, 1), LP_ERR_INVALID_ARG),
            ((1, 1, 1, 0, 0, 0, 1, 1), LP_ERR_INVALID_ARG),
            ((1, 1, 1, 1, 0, 0, 0, 1), LP_ERR_INVALID_ARG),
            ((1, 1, 1, 1, 0, 0, 1, 0), LP_ERR_INVALID_ARG),
        ):
            self.assertEqual(self.c_im2col(src3, sd3b1, self.sentinel(16), dd3d, *bad_args)[0], expected)
        sd2 = make_desc(dtype=_DTYPE_UINT8, dims=(2, 2))
        dd_ok = make_desc(dtype=_DTYPE_UINT8, dims=(1, 4))
        self.assertEqual(self.c_im2col(self.sentinel(4), sd2, self.sentinel(4), dd_ok,
                                       1, 1, 1, 1, 0, 0, 1, 1)[0], LP_ERR_INVALID_ARG)
        sd_tiled = make_desc(dtype=_DTYPE_UINT8, layout=_LAYOUT_TILED_BLOCKED, ndim=3, dims=(1, 2, 2))
        self.assertEqual(self.c_im2col(self.sentinel(4), sd_tiled, self.sentinel(4), dd_ok,
                                       1, 1, 1, 1, 0, 0, 1, 1)[0], LP_ERR_UNSUPPORTED_OP)
        dd_tiled = make_desc(dtype=_DTYPE_UINT8, layout=_LAYOUT_TILED_BLOCKED, ndim=2, dims=(4, 4))
        self.assertEqual(self.c_im2col(self.sentinel(4), sd_u8, self.sentinel(16), dd_tiled,
                                       1, 1, 1, 1, 0, 0, 1, 1)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(int(self.lib.lib.lp_layout_im2col(
            None, None, None, None, 1, 1, 1, 1, 0, 0, 1, 1
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_im2col(
            None, ctypes.byref(sd3b1), None, ctypes.byref(dd3d), 1, 1, 1, 1, 0, 0, 1, 1
        )), LP_ERR_NULL_PTR)
        rc_src_null = int(self.lib.lib.lp_layout_im2col(
            None, ctypes.byref(sd3b1), _u8_ptr(_u8_array(self.sentinel(48))), ctypes.byref(dd3d),
            1, 1, 1, 1, 0, 0, 1, 1,
        ))
        self.assertEqual(rc_src_null, LP_ERR_NULL_PTR)
        rc_dst_null = int(self.lib.lib.lp_layout_im2col(
            _u8_ptr(_u8_array(src3)), ctypes.byref(sd3b1), None, ctypes.byref(dd3d),
            1, 1, 1, 1, 0, 0, 1, 1,
        ))
        self.assertEqual(rc_dst_null, LP_ERR_NULL_PTR)

        # Fixed-seed randomized property loop (2D sym/asym, 3D dst, 4D dst).
        for case in range(12):
            with self.subTest(property_case=case):
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8))
                h = rng.randint(2, 4)
                w = rng.randint(2, 4)
                c = rng.randint(1, 3)
                kh = rng.randint(1, 3)
                kw = rng.randint(1, 3)
                sh = rng.randint(1, 2)
                sw = rng.randint(1, 2)
                pt = rng.randint(0, 1)
                pl = rng.randint(0, 1)
                dh = rng.randint(1, 2)
                dw = rng.randint(1, 2)
                batch = rng.choice((1, 2))
                src_shape = (h, w, c) if batch == 1 and rng.random() < 0.4 else (batch, h, w, c)
                dense_src_row = 1
                for d in src_shape[1:]:
                    dense_src_row *= d
                src_row_stride = 0
                if rng.random() < 0.6:
                    src_row_stride = dense_src_row + rng.randint(0, 2)
                sd_r = make_desc(
                    dtype=dtype, layout=rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW)),
                    ndim=len(src_shape), dims=src_shape,
                    offset_bytes=rng.randint(0, 2),
                    row_stride_bytes=src_row_stride,
                )
                total_src = 1
                for d in src_shape:
                    total_src *= d
                src_span = sd_r.offset_bytes + (src_row_stride or dense_src_row) * src_shape[0] + 8
                src_r = self.random_bytes(rng, max(total_src + 16, src_span))
                span_h = (kh - 1) * dh + 1
                span_w = (kw - 1) * dw + 1
                sym_oh = (h + 2 * pt - span_h) // sh + 1 if h + 2 * pt >= span_h else 0
                sym_ow = (w + 2 * pl - span_w) // sw + 1 if w + 2 * pl >= span_w else 0
                asym_oh = (h + pt - span_h) // sh + 1 if h + pt >= span_h else 0
                asym_ow = (w + pl - span_w) // sw + 1 if w + pl >= span_w else 0
                k_exp = kh * kw * c
                if len(src_shape) == 4:
                    dst_mode = rng.choice((2, 4)) if batch == 2 else rng.choice((2, 3, 4))
                else:
                    dst_mode = 2
                if dst_mode == 2:
                    rows = batch * sym_oh * sym_ow
                    if rng.random() < 0.4 and batch * asym_oh * asym_ow != rows:
                        rows = batch * asym_oh * asym_ow
                    if rng.random() < 0.3:
                        rows += rng.randint(1, 3)
                    if rows == 0:
                        rows = max(1, batch * asym_oh * asym_ow)
                    dst_shape = (rows, k_exp + rng.randint(0, 2))
                    dd_r = make_desc(
                        dtype=dtype, ndim=2, dims=dst_shape, offset_bytes=rng.randint(0, 2),
                        layout=rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW)),
                        row_stride_bytes=dst_shape[1] + rng.randint(0, 2),
                    )
                    dst_span = dd_r.offset_bytes + dd_r.row_stride_bytes * dst_shape[0] + 8
                elif dst_mode == 3:
                    dst_shape = (max(1, sym_oh), max(1, sym_ow), k_exp + rng.randint(0, 1))
                    dd_r = make_desc(dtype=dtype, ndim=3, dims=dst_shape, offset_bytes=1)
                    dst_span = 1 + dst_shape[0] * dst_shape[1] * dst_shape[2] + 8
                else:
                    out_n = batch + rng.randint(0, 1)
                    dst_shape = (out_n, max(1, sym_oh), max(1, sym_ow), k_exp)
                    dd_r = make_desc(dtype=dtype, ndim=4, dims=dst_shape, offset_bytes=1)
                    dst_span = 1 + out_n * dst_shape[1] * dst_shape[2] * k_exp + 8
                total_dst = 1
                for d in dst_shape:
                    total_dst *= d
                dst_r = self.sentinel(max(total_dst + 24, dst_span), 0xE0 + case)
                rc, got = self.c_im2col(
                    src_r, sd_r, dst_r, dd_r, kh, kw, sh, sw, pt, pl, dh, dw
                )
                self.assert_ref_op(
                    rc, got, ref_im2col, src_r, sd_r, dst_r, dd_r,
                    kh, kw, sh, sw, pt, pl, dh, dw,
                )

    def test_07_pad_spatial_channel_and_destination_extents(self) -> None:
        rng = random.Random(0x9AD)
        # Rank-4 NHWC pad with exact destination shape.
        sd = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(2, 2, 3, 2))
        dd = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(2, 4, 6, 2))
        src = self.sentinel(2 * 2 * 3 * 2, 0x11)
        dst = self.sentinel(2 * 4 * 6 * 2 + 8, 0x22)
        rc, got = self.c_pad(src, sd, dst, dd, 1, 2, 1, 1, -3)
        self.assert_ref_op(rc, got, ref_pad, src, sd, dst, dd, 1, 2, 1, 1, -3)
        # Spot check: corner pad filled with -3, source element copied at shifted coords.
        self.assertEqual(got[0], (-3) & 0xFF)
        # source (0,0,0,0) -> dst (0,1,2,0): linear offset ((1*6)+2)*2 = 16.
        src0_off = 0
        self.assertEqual(got[16], src[src0_off])

        # Destination larger than out extents: entire dst is pad-filled then source copied.
        dd_big = make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(3, 5, 8, 3), offset_bytes=2)
        dst_big = self.sentinel(2 + 3 * 5 * 8 * 3 + 6, 0x33)
        rc, got = self.c_pad(src, sd, dst_big, dd_big, 1, 1, 1, 1, 7)
        self.assert_ref_op(rc, got, ref_pad, src, sd, dst_big, dd_big, 1, 1, 1, 1, 7)
        # Extra batch/channel values remain pad_value.
        # dst batch 2, channel 2 must be pad 7 (dims 3x5x8x3, offset 2).
        extra_batch = 2 * (5 * 8 * 3)
        self.assertEqual(got[2 + extra_batch], 7)
        self.assertEqual(got[2 + 2], 7)

        # Rank-3 HWC and rank-2 HW padding, dtype saturation, row-padded dst.
        sd3 = make_desc(dtype=_DTYPE_UINT8, ndim=3, dims=(2, 3, 2))
        dd3 = make_desc(dtype=_DTYPE_UINT8, ndim=3, layout=_LAYOUT_PADDED_ROW,
                        dims=(4, 5, 2), offset_bytes=1, row_stride_bytes=12)
        src3 = self.sentinel(12, 0x44)
        dst3 = self.sentinel(1 + 4 * 12 + 8, 0x55)
        rc, got = self.c_pad(src3, sd3, dst3, dd3, 1, 1, 1, 1, 300)
        self.assert_ref_op(rc, got, ref_pad, src3, sd3, dst3, dd3, 1, 1, 1, 1, 300)
        # UINT8 saturates 300 -> 255 in padding bytes.
        self.assertEqual(got[1], 255)

        sd2 = make_desc(dtype=_DTYPE_INT16, ndim=2, dims=(2, 2), offset_bytes=2)
        dd2 = make_desc(dtype=_DTYPE_INT16, ndim=2, dims=(3, 5))
        src2 = self.sentinel(16, 0x66)
        dst2 = self.sentinel(36, 0x77)
        rc, got = self.c_pad(src2, sd2, dst2, dd2, 1, 2, 0, 1, -1234)
        self.assert_ref_op(rc, got, ref_pad, src2, sd2, dst2, dd2, 1, 2, 0, 1, -1234)
        # A pad element decodes to -1234 little-endian.
        val0 = struct.unpack_from("<h", got, 0)[0]
        self.assertEqual(val0, -1234)

        # Cross-dtype integer copy saturates; zero-pad border only.
        sd_u = make_desc(dtype=_DTYPE_UINT8, ndim=2, dims=(2, 2))
        dd_i = make_desc(dtype=_DTYPE_INT8, ndim=2, dims=(3, 4))
        src_u = bytes([0, 127, 200, 255])
        dst_i = self.sentinel(12, 0x88)
        rc, got = self.c_pad(src_u, sd_u, dst_i, dd_i, 1, 1, 0, 0, 0)
        self.assert_ref_op(rc, got, ref_pad, src_u, sd_u, dst_i, dd_i, 1, 1, 0, 0, 0)
        # uint8 200/255 clamp to 127 copies.
        self.assertEqual(got[1 * 4 + 2], 127)

        # Invalid arguments: ndim mismatch, rank 1/5, dst too small, channel/batch mismatch,
        # float dtype, TILED, nulls.
        self.assertEqual(self.c_pad(src2, sd2, self.sentinel(36),
                                    make_desc(dtype=_DTYPE_INT16, ndim=3, dims=(3, 5, 1)),
                                    0, 0, 0, 0, 0)[0], LP_ERR_INVALID_ARG)
        for bad_sd, bad_dd in (
            (make_desc(dtype=_DTYPE_INT8, ndim=1, dims=(4,)),
             make_desc(dtype=_DTYPE_INT8, ndim=1, dims=(6,))),
            (make_desc(dtype=_DTYPE_INT8, ndim=5, dims=(1, 2, 2, 2, 1)),
             make_desc(dtype=_DTYPE_INT8, ndim=5, dims=(1, 3, 3, 2, 1))),
        ):
            self.assertEqual(self.c_pad(self.sentinel(8), bad_sd, self.sentinel(8), bad_dd,
                                        0, 0, 0, 0, 0)[0], LP_ERR_INVALID_ARG)
        self.assertEqual(self.c_pad(src, sd, self.sentinel(64),
                                    make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(2, 3, 5, 2)),
                                    1, 1, 1, 1, 0)[0], LP_ERR_BOUNDS)
        self.assertEqual(self.c_pad(src, sd, self.sentinel(128),
                                    make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(1, 4, 6, 2)),
                                    1, 1, 1, 1, 0)[0], LP_ERR_BOUNDS)
        self.assertEqual(self.c_pad(src, sd, self.sentinel(128),
                                    make_desc(dtype=_DTYPE_INT8, ndim=4, dims=(2, 4, 6, 1)),
                                    1, 1, 1, 1, 0)[0], LP_ERR_BOUNDS)
        self.assertEqual(self.c_pad(src3, sd3, self.sentinel(64),
                                    make_desc(dtype=_DTYPE_UINT8, ndim=3, dims=(4, 5, 1)),
                                    1, 1, 1, 1, 0)[0], LP_ERR_BOUNDS)
        fp = make_desc(dtype=_DTYPE_FP32, ndim=4, dims=(2, 2, 3, 2))
        self.assertEqual(self.c_pad(self.sentinel(96), fp, self.sentinel(96), fp,
                                    0, 0, 0, 0, 0)[0], LP_ERR_UNSUPPORTED_DTYPE)
        tiled = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, ndim=4, dims=(2, 2, 3, 2))
        self.assertEqual(self.c_pad(src, tiled, dst, dd, 1, 2, 1, 1, -3)[0], LP_ERR_UNSUPPORTED_OP)
        tiled_dst = make_desc(dtype=_DTYPE_INT8, layout=_LAYOUT_TILED_BLOCKED, ndim=4, dims=(2, 4, 6, 2))
        self.assertEqual(self.c_pad(src, sd, dst, tiled_dst, 1, 2, 1, 1, -3)[0], LP_ERR_UNSUPPORTED_OP)
        self.assertEqual(int(self.lib.lib.lp_layout_pad(
            None, None, None, None, 0, 0, 0, 0, 0
        )), LP_ERR_NULL_PTR)
        self.assertEqual(int(self.lib.lib.lp_layout_pad(
            None, ctypes.byref(sd), None, ctypes.byref(dd), 1, 2, 1, 1, -3
        )), LP_ERR_NULL_PTR)
        rc_src_null = int(self.lib.lib.lp_layout_pad(
            None, ctypes.byref(sd), _u8_ptr(_u8_array(self.sentinel(100))), ctypes.byref(dd),
            1, 2, 1, 1, -3,
        ))
        self.assertEqual(rc_src_null, LP_ERR_NULL_PTR)
        rc_dst_null = int(self.lib.lib.lp_layout_pad(
            _u8_ptr(_u8_array(src)), ctypes.byref(sd), None, ctypes.byref(dd),
            1, 2, 1, 1, -3,
        ))
        self.assertEqual(rc_dst_null, LP_ERR_NULL_PTR)

        # Fixed-seed randomized property loop for rank 2/3/4 pad with variable pads/extents.
        for case in range(12):
            with self.subTest(property_case=case):
                rank = rng.choice((2, 3, 4))
                dtype = rng.choice((_DTYPE_INT8, _DTYPE_UINT8, _DTYPE_INT16))
                elem_bytes = _DTYPE_INFO[dtype][1]
                if rank == 2:
                    src_shape = (rng.randint(1, 4), rng.randint(1, 4))
                elif rank == 3:
                    src_shape = (rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 3))
                else:
                    src_shape = (rng.randint(1, 2), rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 3))
                pt, pl, pb, pr = (rng.randint(0, 2) for _ in range(4))
                if rank == 2:
                    h_idx, w_idx = 0, 1
                elif rank == 3:
                    h_idx, w_idx = 0, 1
                else:
                    h_idx, w_idx = 1, 2
                out_shape = list(src_shape)
                out_shape[h_idx] += pt + pb
                out_shape[w_idx] += pl + pr
                if rng.random() < 0.4:
                    out_shape[h_idx] += rng.randint(1, 2)
                    out_shape[w_idx] += rng.randint(1, 2)
                total_src = 1
                for d in src_shape:
                    total_src *= d
                total_dst = 1
                for d in out_shape:
                    total_dst *= d
                src_p = self.random_bytes(rng, total_src * elem_bytes + 16)
                dst_p = self.sentinel(total_dst * elem_bytes + 32, 0xF0 + case)
                sd_p = make_desc(
                    dtype=dtype, ndim=rank, dims=src_shape, offset_bytes=rng.randint(0, 2),
                )
                dd_p = make_desc(
                    dtype=dtype, layout=rng.choice((_LAYOUT_RAW, _LAYOUT_PADDED_ROW)),
                    ndim=rank, dims=tuple(out_shape), offset_bytes=rng.randint(0, 2),
                    row_stride_bytes=0,
                )
                pad_value = rng.choice((-70000, -300, -3, 0, 5, 300, 70000))
                rc, got = self.c_pad(src_p, sd_p, dst_p, dd_p, pt, pl, pb, pr, pad_value)
                self.assert_ref_op(rc, got, ref_pad, src_p, sd_p, dst_p, dd_p,
                                   pt, pl, pb, pr, pad_value)


if __name__ == "__main__":
    unittest.main()
