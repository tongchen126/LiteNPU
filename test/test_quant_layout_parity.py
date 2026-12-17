#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P6 quant/layout single-source parity tests.

Verifies the shared scalar FP32 quantization/dequantization semantics used by
`litenpu_cpu_quantize_f32` / `litenpu_cpu_dequantize_f32`
(`driver/common/litenpu_cpu_fallback.c`) and the fused strided/layout
primitives `lp_layout_quantize_f32_strided` / `lp_layout_dequantize_f32_strided`
(`driver/common/litenpu_layout_f32.c`).

The C sources under test are compiled from the repository tree with strict C99
warnings into a temporary shared library under the mandated relative `build/`
directory and exercised through `ctypes`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402

_SPEC = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
_ERR = _SPEC["errors"]
LP_OK = int(_ERR["OK"])
LP_ERR_NULL_PTR = int(_ERR["NULL_PTR"])
LP_ERR_UNSUPPORTED_DTYPE = int(_ERR["UNSUPPORTED_DTYPE"])
LP_ERR_BOUNDS = int(_ERR["BOUNDS"])
LP_ERR_INVALID_ARG = int(_ERR["INVALID_ARG"])

_DTYPE_INT8 = 0x01
_DTYPE_UINT8 = 0x02
_DTYPE_INT16 = 0x03
_DTYPE_INT32 = 0x04
_DTYPE_INT4 = 0x05
_DTYPE_FP32 = 0x09

_XFORM_NONE = 0
_XFORM_NCHW_NHWC = 1
_XFORM_NCL_NLC = 2

_STUB_C = r"""
#include "litenpu_cpu_fallback_ops.h"

int litenpu_cpu_exec_prepare_layout(
    const litenpu_cpu_op_desc_t *op,
    litenpu_cpu_exec_layout_t   *lay)
{
    (void)op;
    (void)lay;
    return LITENPU_ERR_UNSUPPORTED_OP;
}
"""


def _f32_bytes(value: float) -> bytes:
    return struct.pack("<f", float(np.float32(value)))


def _f32_value_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _ref_quant_one(x: float, scale: float, zp: int, dtype: int) -> int:
    with np.errstate(all="ignore"):
        q = np.float32(x) / np.float32(scale)
    if math.isnan(float(q)):
        t = 0
    elif q >= np.float32(2147483520.0):
        t = 2147483647
    elif q <= np.float32(-2147483648.0):
        t = -2147483648
    else:
        t = int(np.rint(q))
    v = t + int(zp)
    if dtype == _DTYPE_UINT8:
        if v < 0:
            v = 0
        elif v > 255:
            v = 255
    else:
        if v < -128:
            v = -128
        elif v > 127:
            v = 127
    return v & 0xFF


def _ref_dequant_one(q_byte: int, dtype: int, scale: float, zp: int) -> float:
    if dtype == _DTYPE_UINT8:
        v = int(q_byte)
    else:
        v = int(q_byte) - 256 if q_byte >= 128 else int(q_byte)
    with np.errstate(all="ignore"):
        return float(np.float32(v - int(zp)) * np.float32(scale))


class QuantLayoutCLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        lib = self.lib
        vp = ctypes.c_void_p
        u8 = ctypes.c_uint8
        u32 = ctypes.c_uint32
        u64 = ctypes.c_uint64
        i32 = ctypes.c_int32
        f32 = ctypes.c_float
        sz = ctypes.c_size_t
        cint = ctypes.c_int

        lib.litenpu_cpu_quantize_f32.argtypes = [vp, vp, sz, f32, i32, cint]
        lib.litenpu_cpu_quantize_f32.restype = cint
        lib.litenpu_cpu_dequantize_f32.argtypes = [vp, vp, sz, f32, i32, cint]
        lib.litenpu_cpu_dequantize_f32.restype = cint

        lib.lp_layout_f32_scale_valid.argtypes = [f32]
        lib.lp_layout_f32_scale_valid.restype = cint
        lib.lp_layout_quantize_f32_scalar.argtypes = [f32, f32, i32, u8]
        lib.lp_layout_quantize_f32_scalar.restype = u8
        lib.lp_layout_dequantize_f32_scalar.argtypes = [u8, u8, f32, i32]
        lib.lp_layout_dequantize_f32_scalar.restype = f32

        lib.lp_layout_quantize_f32_strided.argtypes = [
            vp, u32, ctypes.POINTER(u32), ctypes.POINTER(u64), cint,
            vp, u64, u8, f32, i32,
        ]
        lib.lp_layout_quantize_f32_strided.restype = cint
        lib.lp_layout_dequantize_f32_strided.argtypes = [
            vp, u64, u32, ctypes.POINTER(u32), ctypes.POINTER(u64), cint,
            vp, u64, u8, f32, i32,
        ]
        lib.lp_layout_dequantize_f32_strided.restype = cint


def _u32_array(values: list[int]):
    arr = (ctypes.c_uint32 * max(1, len(values)))()
    for idx, value in enumerate(values):
        arr[idx] = value
    return arr


def _u64_array(values: list[int]):
    arr = (ctypes.c_uint64 * max(1, len(values)))()
    for idx, value in enumerate(values):
        arr[idx] = value
    return arr


def _void(buf) -> ctypes.c_void_p:
    return ctypes.cast(buf, ctypes.c_void_p)


class TestQuantLayoutParity(unittest.TestCase):
    lib: QuantLayoutCLib = None  # type: ignore[assignment]

    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P6", "QUANT_CONSOLIDATE", "test_build")
        cls.work.mkdir(parents=True, exist_ok=True)
        cc = os.environ.get("CC", "").strip()
        resolved = shutil.which(cc) if cc else None
        if resolved is None:
            for candidate in ("gcc", "cc", "clang"):
                resolved = shutil.which(candidate)
                if resolved:
                    break
        if not resolved:
            raise AssertionError("host C compiler unavailable (required for quant/layout parity test)")
        cls.cc = resolved

        common = _REPO_ROOT / "driver" / "common"
        inc_public = _REPO_ROOT / "driver" / "include"
        inc_internal = inc_public / "internal"
        stub = cls.work / "quant_prepare_layout_stub.c"
        stub.write_text(_STUB_C, encoding="utf-8")
        srcs = [
            *sorted(common.glob("litenpu_layout*.c")),
            *sorted(common.glob("litenpu_cpu_fallback*.c")),
            stub,
        ]
        lib_path = cls.work / "liblitenpu_quant_layout_parity.so"
        cmd = [
            cls.cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
            "-fPIC",
            "-shared",
            f"-I{inc_public}",
            f"-I{inc_internal}",
            *[str(src) for src in srcs],
            "-o",
            str(lib_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                "failed to compile quant/layout parity library:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        cls.lib_path = lib_path
        cls.lib = QuantLayoutCLib(lib_path)

    # C call wrappers -----------------------------------------------------------------------

    def cpu_quantize(self, values: list[float], scale: float, zp: int, dtype: int):
        n = len(values)
        src = (ctypes.c_float * max(1, n))()
        for idx, value in enumerate(values):
            src[idx] = value
        dst = ctypes.create_string_buffer(max(1, n))
        rc = int(self.lib.lib.litenpu_cpu_quantize_f32(
            _void(src), _void(dst), n, scale, zp, dtype))
        return rc, dst.raw[:n]

    def cpu_dequantize(self, src_bytes: bytes, scale: float, zp: int, dtype: int):
        n = len(src_bytes)
        src = ctypes.create_string_buffer(src_bytes, max(1, n))
        dst = (ctypes.c_float * max(1, n))()
        rc = int(self.lib.lib.litenpu_cpu_dequantize_f32(
            _void(src), _void(dst), n, scale, zp, dtype))
        raw = ctypes.string_at(ctypes.addressof(dst), n * 4) if n else b""
        return rc, raw

    def fused_quantize(
        self,
        src_bytes: bytes,
        dims: list[int],
        strides: list[int],
        xform: int,
        dtype: int,
        scale: float,
        zp: int,
        dst_cap: int | None = None,
        guard: int = 0,
    ):
        dims_a = _u32_array(dims)
        strides_a = _u64_array(strides)
        count = 1
        for dim in dims:
            count *= dim
        cap = count if dst_cap is None else dst_cap
        src = ctypes.create_string_buffer(src_bytes, max(1, len(src_bytes)))
        dst = ctypes.create_string_buffer(max(1, cap + guard))
        ctypes.memset(dst, 0xA5, max(1, cap + guard))
        rc = int(self.lib.lib.lp_layout_quantize_f32_strided(
            _void(src), len(dims), dims_a, strides_a, xform,
            _void(dst), cap, dtype, scale, zp))
        raw = dst.raw[:cap]
        guard_ok = guard == 0 or dst.raw[cap:cap + guard] == b"\xA5" * guard
        return rc, raw, guard_ok

    def fused_dequantize(
        self,
        src_bytes: bytes,
        dims: list[int],
        strides: list[int],
        xform: int,
        dtype: int,
        scale: float,
        zp: int,
        dst_cap: int | None = None,
        guard: int = 0,
    ):
        dims_a = _u32_array(dims)
        strides_a = _u64_array(strides)
        n = len(src_bytes)
        count = 1
        for dim in dims:
            count *= dim
        if dst_cap is None:
            if any(s != 0 for s in strides):
                max_off = sum((d - 1) * s for d, s in zip(dims, strides))
                dst_cap = max_off + 4
            else:
                dst_cap = count * 4
        src = ctypes.create_string_buffer(src_bytes, max(1, n))
        dst = ctypes.create_string_buffer(max(1, dst_cap + guard))
        ctypes.memset(dst, 0xA5, max(1, dst_cap + guard))
        rc = int(self.lib.lib.lp_layout_dequantize_f32_strided(
            _void(src), n, len(dims), dims_a, strides_a, xform,
            _void(dst), dst_cap, dtype, scale, zp))
        raw = dst.raw[:dst_cap]
        guard_ok = guard == 0 or dst.raw[dst_cap:dst_cap + guard] == b"\xA5" * guard
        return rc, raw, guard_ok

    # Tests ---------------------------------------------------------------------------------

    def test_01_scalar_quantize_matches_cpu_fused_and_reference(self) -> None:
        rng = random.Random(0x5101)
        scale = 0.125
        vals = [
            0.0, -0.0, 1.0, -1.0,
            0.5 * scale, 1.5 * scale, 2.5 * scale, 3.5 * scale,
            -0.5 * scale, -1.5 * scale, -2.5 * scale, -3.5 * scale,
            1.0e30, -1.0e30, 3.0e9, -3.0e9,
            _f32_value_from_bits(0x7FC00001), float("inf"), float("-inf"),
        ]
        vals.extend(rng.uniform(-4.0, 4.0) for _ in range(37))
        # Keep quantizable values as exact float32 values before comparing.
        vals = [float(np.float32(v)) for v in vals]
        raw_src = b"".join(_f32_bytes(v) for v in vals)
        dims = [len(vals)]
        strides = [0]
        for dtype in (_DTYPE_INT8, _DTYPE_UINT8):
            for zp in (-128, -5, 0, 7, 127, 255):
                rc_cpu, got_cpu = self.cpu_quantize(vals, scale, zp, dtype)
                self.assertEqual(rc_cpu, LP_OK)
                rc_fused, got_fused, guard_ok = self.fused_quantize(
                    raw_src, dims, strides, _XFORM_NONE, dtype, scale, zp, guard=17)
                self.assertEqual(rc_fused, LP_OK)
                self.assertEqual(got_fused, got_cpu)
                self.assertTrue(guard_ok)
                expected = bytes(_ref_quant_one(v, scale, zp, dtype) for v in vals)
                self.assertEqual(got_cpu, expected)

    def test_02_scalar_quantize_non_power_scales_and_subnormal(self) -> None:
        rng = random.Random(0x5102)
        vals = [float(np.float32(rng.uniform(-100.0, 100.0))) for _ in range(64)]
        scales = [
            float(np.float32(0.03125)),
            float(np.float32(0.1)),
            float(np.float32(0.333333343)),
            _f32_value_from_bits(0x00000001),
            _f32_value_from_bits(0x7F7FFFFF),
        ]
        for scale in scales:
            for dtype in (_DTYPE_INT8, _DTYPE_UINT8):
                for zp in (-3, 0, 124):
                    rc_cpu, got_cpu = self.cpu_quantize(vals, scale, zp, dtype)
                    self.assertEqual(rc_cpu, LP_OK)
                    rc_fused, got_fused, guard_ok = self.fused_quantize(
                        b"".join(_f32_bytes(v) for v in vals),
                        [len(vals)], [0], _XFORM_NONE, dtype, scale, zp, guard=8)
                    self.assertEqual(rc_fused, LP_OK)
                    self.assertTrue(guard_ok)
                    self.assertEqual(got_fused, got_cpu)
                    expected = bytes(_ref_quant_one(v, scale, zp, dtype) for v in vals)
                    self.assertEqual(got_cpu, expected)

    def test_03_scalar_dequantize_matches_cpu_fused_and_reference(self) -> None:
        src = bytes(range(256))
        dims = [256]
        strides = [0]
        scales = [
            float(np.float32(0.03125)),
            float(np.float32(0.1)),
            float(np.float32(0.333333343)),
            _f32_value_from_bits(0x00000001),
            _f32_value_from_bits(0x7F7FFFFF),
            float(np.float32(1.0)),
        ]
        zps = (-128, -9, 0, 124, 127, 255, 1000, -1000)
        for dtype in (_DTYPE_INT8, _DTYPE_UINT8):
            for scale in scales:
                for zp in zps:
                    rc_cpu, got_cpu = self.cpu_dequantize(src, scale, zp, dtype)
                    self.assertEqual(rc_cpu, LP_OK)
                    rc_fused, got_fused, guard_ok = self.fused_dequantize(
                        src, dims, strides, _XFORM_NONE, dtype, scale, zp, guard=19)
                    self.assertEqual(rc_fused, LP_OK)
                    self.assertEqual(got_fused, got_cpu)
                    self.assertTrue(guard_ok)
                    expected = b"".join(
                        _f32_bytes(_ref_dequant_one(b, dtype, scale, zp)) for b in src
                    )
                    self.assertEqual(got_cpu, expected)

    def test_04_fused_layout_transforms_match_reference_and_cpu(self) -> None:
        rng = random.Random(0x5104)
        # Rank-4 NCHW -> NHWC quantize (INT8/UINT8).
        shape4 = (1, 3, 5, 7)
        n4 = math.prod(shape4)
        vals4 = [float(np.float32(rng.uniform(-0.9, 0.9))) for _ in range(n4)]
        raw4 = b"".join(_f32_bytes(v) for v in vals4)
        for dtype, scale, zp in (
            (_DTYPE_INT8, 0.03125, -5),
            (_DTYPE_UINT8, 0.015625, 124),
        ):
            rc_cpu, cpu_q = self.cpu_quantize(vals4, scale, zp, dtype)
            self.assertEqual(rc_cpu, LP_OK)
            rc, got, guard_ok = self.fused_quantize(
                raw4, list(shape4), [0, 0, 0, 0], _XFORM_NCHW_NHWC,
                dtype, scale, zp, guard=11)
            self.assertEqual(rc, LP_OK)
            self.assertTrue(guard_ok)
            expected = bytearray()
            for n in range(shape4[0]):
                for h in range(shape4[2]):
                    for w in range(shape4[3]):
                        for c in range(shape4[1]):
                            idx = ((n * shape4[1] + c) * shape4[2] + h) * shape4[3] + w
                            expected.append(_ref_quant_one(vals4[idx], scale, zp, dtype))
            self.assertEqual(got, bytes(expected))
            # Dequantize NHWC stream back to NCHW dense/strided view.
            rc_dq_cpu, cpu_fp = self.cpu_dequantize(bytes(expected), scale, zp, dtype)
            self.assertEqual(rc_dq_cpu, LP_OK)
            rc_dq, got_fp, guard_dq = self.fused_dequantize(
                bytes(expected), list(shape4), [0, 0, 0, 0],
                _XFORM_NCHW_NHWC, dtype, scale, zp, guard=13)
            self.assertEqual(rc_dq, LP_OK)
            self.assertTrue(guard_dq)
            dense_fp = bytearray(n4 * 4)
            stream_idx = 0
            for n in range(shape4[0]):
                for h in range(shape4[2]):
                    for w in range(shape4[3]):
                        for c in range(shape4[1]):
                            idx = ((n * shape4[1] + c) * shape4[2] + h) * shape4[3] + w
                            dense_fp[idx * 4:idx * 4 + 4] = cpu_fp[stream_idx * 4:stream_idx * 4 + 4]
                            stream_idx += 1
            self.assertEqual(got_fp, bytes(dense_fp))
            strides4 = [668, 216, 40, 4]
            rc_dq_s, got_dq_s, guard_dq_s = self.fused_dequantize(
                bytes(expected), list(shape4), strides4,
                _XFORM_NCHW_NHWC, dtype, scale, zp, guard=13)
            self.assertEqual(rc_dq_s, LP_OK)
            self.assertTrue(guard_dq_s)
            expected_strided = bytearray(b"\xA5" * (sum((d - 1) * s for d, s in zip(shape4, strides4)) + 4))
            for idx in range(n4):
                n = idx // (shape4[1] * shape4[2] * shape4[3])
                rem = idx % (shape4[1] * shape4[2] * shape4[3])
                c = rem // (shape4[2] * shape4[3])
                rem %= shape4[2] * shape4[3]
                h = rem // shape4[3]
                w = rem % shape4[3]
                off = n * strides4[0] + c * strides4[1] + h * strides4[2] + w * strides4[3]
                expected_strided[off:off + 4] = dense_fp[idx * 4:idx * 4 + 4]
            self.assertEqual(got_dq_s, bytes(expected_strided))

        # Rank-3 NCL -> NLC quantize and dequantize (INT8).
        shape3 = (1, 3, 7)
        n3 = math.prod(shape3)
        vals3 = [float(np.float32(rng.uniform(-0.8, 0.8))) for _ in range(n3)]
        raw3 = b"".join(_f32_bytes(v) for v in vals3)
        rc, got3, guard3 = self.fused_quantize(
            raw3, list(shape3), [0, 0, 0], _XFORM_NCL_NLC,
            _DTYPE_INT8, 0.0625, -3, guard=9)
        self.assertEqual(rc, LP_OK)
        self.assertTrue(guard3)
        expected3 = bytearray()
        for n in range(shape3[0]):
            for l in range(shape3[2]):
                for c in range(shape3[1]):
                    idx = (n * shape3[1] + c) * shape3[2] + l
                    expected3.append(_ref_quant_one(vals3[idx], 0.0625, -3, _DTYPE_INT8))
        self.assertEqual(got3, bytes(expected3))
        rc_dq_cpu, cpu_fp3 = self.cpu_dequantize(bytes(expected3), 0.0625, -3, _DTYPE_INT8)
        self.assertEqual(rc_dq_cpu, LP_OK)
        dense_fp3 = bytearray(n3 * 4)
        stream_idx = 0
        for n in range(shape3[0]):
            for l in range(shape3[2]):
                for c in range(shape3[1]):
                    idx = (n * shape3[1] + c) * shape3[2] + l
                    dense_fp3[idx * 4:idx * 4 + 4] = cpu_fp3[stream_idx * 4:stream_idx * 4 + 4]
                    stream_idx += 1
        rc_dq, got_fp3, guard_dq3 = self.fused_dequantize(
            bytes(expected3), list(shape3), [0, 0, 0], _XFORM_NCL_NLC,
            _DTYPE_INT8, 0.0625, -3, guard=9)
        self.assertEqual(rc_dq, LP_OK)
        self.assertTrue(guard_dq3)
        self.assertEqual(got_fp3, bytes(dense_fp3))

        # Generic strided NONE quantize and dequantize with untouched gaps.
        dims = [2, 3, 4]
        strides = [68, 20, 4]
        span = sum((d - 1) * s for d, s in zip(dims, strides)) + 4
        vals = [float(np.float32(rng.uniform(-0.7, 0.7))) for _ in range(24)]
        padded = bytearray(b"\x5A" * span)
        for i0 in range(dims[0]):
            for i1 in range(dims[1]):
                for i2 in range(dims[2]):
                    idx = (i0 * dims[1] + i1) * dims[2] + i2
                    off = i0 * strides[0] + i1 * strides[1] + i2 * strides[2]
                    padded[off:off + 4] = _f32_bytes(vals[idx])
        rc, got_str, guard_str = self.fused_quantize(
            bytes(padded), dims, strides, _XFORM_NONE,
            _DTYPE_INT8, 0.0625, -9, guard=7)
        self.assertEqual(rc, LP_OK)
        self.assertTrue(guard_str)
        expected_str = bytes(_ref_quant_one(v, 0.0625, -9, _DTYPE_INT8) for v in vals)
        self.assertEqual(got_str, expected_str)
        rc_dq_cpu, cpu_fp_str = self.cpu_dequantize(expected_str, 0.0625, -9, _DTYPE_INT8)
        self.assertEqual(rc_dq_cpu, LP_OK)
        expected_padded = bytearray(b"\xA5" * span)
        for i0 in range(dims[0]):
            for i1 in range(dims[1]):
                for i2 in range(dims[2]):
                    idx = (i0 * dims[1] + i1) * dims[2] + i2
                    off = i0 * strides[0] + i1 * strides[1] + i2 * strides[2]
                    expected_padded[off:off + 4] = cpu_fp_str[idx * 4:idx * 4 + 4]
        rc_dq, got_dq, guard_dq = self.fused_dequantize(
            expected_str, dims, strides, _XFORM_NONE,
            _DTYPE_INT8, 0.0625, -9, guard=7)
        self.assertEqual(rc_dq, LP_OK)
        self.assertTrue(guard_dq)
        self.assertEqual(got_dq, bytes(expected_padded))

    def test_05_validation_and_scale_semantics_preserved(self) -> None:
        lib = self.lib.lib
        dummy = ctypes.create_string_buffer(16)
        src_f = (ctypes.c_float * 1)(0.0)
        dst_f = (ctypes.c_float * 1)()
        self.assertEqual(int(lib.litenpu_cpu_quantize_f32(
            None, _void(dummy), 1, 0.0, 0, _DTYPE_INT8)), LP_ERR_NULL_PTR)
        self.assertEqual(int(lib.litenpu_cpu_quantize_f32(
            _void(src_f), None, 1, 0.0, 0, _DTYPE_INT8)), LP_ERR_NULL_PTR)
        self.assertEqual(int(lib.litenpu_cpu_dequantize_f32(
            None, _void(dst_f), 1, 0.0, 0, _DTYPE_INT8)), LP_ERR_NULL_PTR)
        self.assertEqual(int(lib.litenpu_cpu_dequantize_f32(
            _void(dummy), None, 1, 0.0, 0, _DTYPE_INT8)), LP_ERR_NULL_PTR)

        bad_scales = [0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf")]
        for scale in bad_scales:
            for bad in (_DTYPE_INT32, _DTYPE_FP32):
                self.assertEqual(int(lib.litenpu_cpu_quantize_f32(
                    _void(src_f), _void(dummy), 1, scale, 0, bad)), LP_ERR_INVALID_ARG)
                self.assertEqual(int(lib.litenpu_cpu_dequantize_f32(
                    _void(dummy), _void(dst_f), 1, scale, 0, bad)), LP_ERR_INVALID_ARG)
        for bad in (_DTYPE_INT16, _DTYPE_INT32, _DTYPE_INT4, _DTYPE_FP32):
            self.assertEqual(int(lib.litenpu_cpu_quantize_f32(
                _void(src_f), _void(dummy), 1, 0.5, 0, bad)), LP_ERR_UNSUPPORTED_DTYPE)
            self.assertEqual(int(lib.litenpu_cpu_dequantize_f32(
                _void(dummy), _void(dst_f), 1, 0.5, 0, bad)), LP_ERR_UNSUPPORTED_DTYPE)
        # Zero-element calls with valid arguments are deterministic OK no-ops.
        self.assertEqual(int(lib.litenpu_cpu_quantize_f32(
            _void(src_f), _void(dummy), 0, 0.5, 0, _DTYPE_INT8)), LP_OK)
        self.assertEqual(int(lib.litenpu_cpu_dequantize_f32(
            _void(dummy), _void(dst_f), 0, 0.5, 0, _DTYPE_UINT8)), LP_OK)

        self.assertNotEqual(int(lib.lp_layout_f32_scale_valid(1.0)), 0)
        self.assertNotEqual(int(lib.lp_layout_f32_scale_valid(_f32_value_from_bits(0x00000001))), 0)
        self.assertNotEqual(int(lib.lp_layout_f32_scale_valid(_f32_value_from_bits(0x7F7FFFFF))), 0)
        for bad in bad_scales:
            self.assertEqual(int(lib.lp_layout_f32_scale_valid(bad)), 0)

        dims = _u32_array([2])
        strides = _u64_array([0])
        src = ctypes.create_string_buffer(b"\x00" * 8, 8)
        dst = ctypes.create_string_buffer(8)
        self.assertEqual(int(lib.lp_layout_quantize_f32_strided(
            _void(src), 1, dims, strides, _XFORM_NONE, _void(dst), 2,
            _DTYPE_INT8, float("nan"), 0)), LP_ERR_INVALID_ARG)
        self.assertEqual(int(lib.lp_layout_quantize_f32_strided(
            _void(src), 1, dims, strides, _XFORM_NONE, _void(dst), 2,
            _DTYPE_INT32, 0.0, 0)), LP_ERR_INVALID_ARG)
        self.assertEqual(int(lib.lp_layout_dequantize_f32_strided(
            _void(src), 2, 1, dims, strides, _XFORM_NONE, _void(dst), 8,
            _DTYPE_INT32, 0.0, 0)), LP_ERR_INVALID_ARG)
        self.assertEqual(int(lib.lp_layout_quantize_f32_strided(
            _void(src), 1, dims, strides, _XFORM_NONE, _void(dst), 1,
            _DTYPE_INT8, 0.5, 0)), LP_ERR_BOUNDS)

    def test_06_cpu_public_helpers_delegate_to_shared_scalar_primitives(self) -> None:
        cpu_text = (_REPO_ROOT / "driver" / "common" / "litenpu_cpu_fallback.c").read_text(
            encoding="utf-8")
        f32_text = (_REPO_ROOT / "driver" / "common" / "litenpu_layout_f32.c").read_text(
            encoding="utf-8")
        self.assertIn("lp_layout_f32_scale_valid(scale)", cpu_text)
        self.assertIn("lp_layout_quantize_f32_scalar(", cpu_text)
        self.assertIn("lp_layout_dequantize_f32_scalar(", cpu_text)
        self.assertNotIn("cf_round_f32_to_i32", cpu_text)
        self.assertNotIn("2147483520.0f", cpu_text)
        self.assertEqual(cpu_text.count("frac == 0.5f"), 0)
        self.assertIn("int lp_layout_f32_scale_valid(float scale)", f32_text)
        self.assertIn("uint8_t lp_layout_quantize_f32_scalar(", f32_text)
        self.assertIn("float lp_layout_dequantize_f32_scalar(", f32_text)
        # Rounding implementation exists once in the approved layout scalar module.
        self.assertEqual(f32_text.count("LP_F32_ROUND_POS_LIMIT"), 2)


if __name__ == "__main__":
    unittest.main()
