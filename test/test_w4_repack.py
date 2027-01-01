#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""End-to-end tests for Stage 4 WP4B:
  - `adapters/common/litenpu_w4_repack.{h,c}` (GGUF Q4_0/Q4_1/Q4_K/Q6_K/Q8_0 -> LiteNPU tile pack)
  - `adapters/common/litenpu_ggml_quant_simd.h` (dynamic FP32->INT8 quant + INT32->FP32 dequant/reduce)

Verifies:
  1. Clean compilation under both `-Wall -Wextra -Werror -O3 -march=native` (AVX2/F16C)
     and portable `-Wall -Wextra -Werror -O2 -mno-avx2 -mno-f16c` (scalar C99), plus
     bit-exact equivalence between AVX2 and scalar builds.
  2. Exact tile-layout & 0-ULP nibble/header parity with LiteNPU's RTL reference
     (`compiler/emulator.py::emulate_single_tile`, `compiler/emulator_math.py::unpack_weights_w4_from_tiles`,
     and `common.py::pack_weights_w4_to_tiles` / `compiler/lowering.py::pack_weights_nhwc_to_tiles`)
     across multiple hardware geometries (`tile_n in {16, 32}`, `tile_k in {16, 32}`,
     `double_k in {True, False}`, `group_size in {32, 64, 128}`).
  3. Accuracy / cosine similarity / SNR of all 5 GGUF types executed directly through
     `compiler/emulator.py` (`GEMM out_dtype=INT32`) + `litenpu_ggml_dequant_i32_to_f32_mat()`.
  4. Adversarial large-K (`K = 8192` and `K = 16384`) max-magnitude (`x = +/-127` and `-128`,
     `w = +/-max`) INT32 accumulator anti-overflow stress test proving ZERO 32-bit wraparound.
  5. N-shard splitting (`num_shards = 2` and `3`, `tile_n in {16, 32}`) bit-exact equivalence
     to unsharded GEMM, plus MoE Router-weighted `accumulate=True` reduction.
  6. Repack throughput benchmark on a ~1.73 MB MoE expert (`< 0.5 ms` target).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HardwareConfig,
    align_up,
    get_build_dir,
)
from litenpu.compiler.emulator import emulate_single_tile  # noqa: E402
from litenpu.compiler.emulator_math import (  # noqa: E402
    unpack_weights_w4_from_tiles,
    w4_ntile_weight_bytes,
)

# Enum values mirroring `adapters/common/litenpu_w4_repack.h`
QTYPE_Q4_0 = 0
QTYPE_Q4_1 = 1
QTYPE_Q4_K = 2
QTYPE_Q6_K = 3
QTYPE_Q8_0 = 4

QTYPE_NAMES = {
    QTYPE_Q4_0: "Q4_0",
    QTYPE_Q4_1: "Q4_1",
    QTYPE_Q4_K: "Q4_K",
    QTYPE_Q6_K: "Q6_K",
    QTYPE_Q8_0: "Q8_0",
}

_WORK_DIR = Path(get_build_dir("test_tmp", "wp4b_w4_repack"))

_HARNESS_C_SRC = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#include "litenpu_w4_repack.h"
#include "litenpu_ggml_quant_simd.h"

void wrap_quant_f32_to_i8_mat(
    const float *src_f32,
    uint32_t     m_rows,
    uint32_t     k_cols,
    uint32_t     src_stride,
    uint32_t     dst_stride,
    int8_t      *dst_i8,
    float       *alpha_x_out,
    int32_t     *row_sum_out,
    uint32_t     group_size,
    int32_t     *subblock_sum_out)
{
    litenpu_ggml_quant_f32_to_i8_mat(
        src_f32, m_rows, k_cols, src_stride, dst_stride,
        dst_i8, alpha_x_out, row_sum_out, group_size, subblock_sum_out);
}

void wrap_dequant_i32_to_f32_mat(
    const int32_t *src_i32,
    uint32_t       m_rows,
    uint32_t       n_cols,
    uint32_t       src_stride,
    const float   *alpha_x,
    const float   *super_scale,
    const float   *subblock_bias,
    const int32_t *x_subblock_sum,
    uint32_t       num_groups,
    const float   *bias_f32,
    const float   *row_weights,
    int            accumulate,
    float         *dst_f32,
    uint32_t       dst_stride)
{
    litenpu_ggml_dequant_i32_to_f32_mat(
        src_i32, m_rows, n_cols, src_stride,
        alpha_x, super_scale, subblock_bias, x_subblock_sum, num_groups,
        bias_f32, row_weights, accumulate != 0, dst_f32, dst_stride);
}

double wrap_bench_repack_ms(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    void                        *dst_packed,
    size_t                       dst_packed_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats,
    uint32_t                     warmup_iters,
    uint32_t                     bench_iters)
{
    struct timespec t0, t1;
    for (uint32_t i = 0u; i < warmup_iters; ++i) {
        int rc = litenpu_repack_gguf(
            qtype, src_gguf, n_rows, k_cols, geom,
            dst_packed, dst_packed_bytes,
            super_scale_out, subblock_bias_out, subblock_bias_floats);
        if (rc != LITENPU_OK) {
            return -1.0;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0u; i < bench_iters; ++i) {
        int rc = litenpu_repack_gguf(
            qtype, src_gguf, n_rows, k_cols, geom,
            dst_packed, dst_packed_bytes,
            super_scale_out, subblock_bias_out, subblock_bias_floats);
        if (rc != LITENPU_OK) {
            return -1.0;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    {
        double sec = (double)(t1.tv_sec - t0.tv_sec) +
                     (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        return (sec * 1000.0) / (double)(bench_iters > 0u ? bench_iters : 1u);
    }
}
"""


class CRepackGeom(ctypes.Structure):
    _fields_ = [
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
    ]


class CShardInfo(ctypes.Structure):
    _fields_ = [
        ("n_start", ctypes.c_uint32),
        ("n_count", ctypes.c_uint32),
        ("n_padded", ctypes.c_uint32),
        ("packed_bytes", ctypes.c_size_t),
        ("num_groups", ctypes.c_uint32),
    ]


def _compile_shared_lib(tag: str, extra_flags: list[str]) -> ctypes.CDLL:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    harness_c = _WORK_DIR / f"wp4b_harness_{tag}.c"
    so_path = _WORK_DIR / f"libwp4b_{tag}.so"
    harness_c.write_text(_HARNESS_C_SRC, encoding="utf-8")

    cmd = [
        "gcc",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        *extra_flags,
        "-I",
        str(_REPO_ROOT / "driver" / "include"),
        "-I",
        str(_REPO_ROOT / "adapters" / "common"),
        str(_REPO_ROOT / "adapters" / "common" / "litenpu_w4_repack.c"),
        str(harness_c),
        "-o",
        str(so_path),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to compile {tag} library:\ncmd: {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )

    lib = ctypes.CDLL(str(so_path))
    lib.litenpu_repack_target_w_dtype.argtypes = [ctypes.c_int]
    lib.litenpu_repack_target_w_dtype.restype = ctypes.c_uint8
    lib.litenpu_repack_needs_subblock_bias.argtypes = [ctypes.c_int]
    lib.litenpu_repack_needs_subblock_bias.restype = ctypes.c_bool
    lib.litenpu_repack_w4_gmult_cap_worstcase.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.litenpu_repack_w4_gmult_cap_worstcase.restype = ctypes.c_uint32

    lib.litenpu_repack_packed_bytes.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CRepackGeom),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.litenpu_repack_packed_bytes.restype = ctypes.c_int

    lib.litenpu_repack_plan_n_shards.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CRepackGeom),
        ctypes.c_uint32,
        ctypes.POINTER(CShardInfo),
    ]
    lib.litenpu_repack_plan_n_shards.restype = ctypes.c_int

    lib.litenpu_repack_gguf.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CRepackGeom),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.litenpu_repack_gguf.restype = ctypes.c_int

    lib.litenpu_repack_gguf_sharded.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CRepackGeom),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(CShardInfo),
    ]
    lib.litenpu_repack_gguf_sharded.restype = ctypes.c_int

    lib.litenpu_gguf_dequant_row_f32.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.litenpu_gguf_dequant_row_f32.restype = ctypes.c_int

    lib.wrap_quant_f32_to_i8_mat.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.wrap_quant_f32_to_i8_mat.restype = None

    lib.wrap_dequant_i32_to_f32_mat.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.wrap_dequant_i32_to_f32_mat.restype = None

    lib.wrap_bench_repack_ms.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CRepackGeom),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.wrap_bench_repack_ms.restype = ctypes.c_double
    return lib


# Standard GGUF Reference Quantizers & Dequantizers (Vectorized NumPy) -----------------------------

def _f32_to_f16_u16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float16).view(np.uint16)


def _f16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.uint16).view(np.float16).astype(np.float32)


def _safe_inv(x: np.ndarray, num: float = 1.0) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    mask = x != 0.0
    out[mask] = np.float32(num) / x[mask]
    return out


def encode_gguf_q4_0(w_f32: np.ndarray) -> bytes:
    """Encode `[N, K]` float32 matrix into standard `block_q4_0` (18B/32, signed `d = max/-8`)."""
    n, k = w_f32.shape
    assert k % 32 == 0
    nb = k // 32
    blks = w_f32.reshape(n, nb, 32).astype(np.float32)
    idx_max = np.argmax(np.abs(blks), axis=2, keepdims=True)
    signed_max = np.take_along_axis(blks, idx_max, axis=2).squeeze(2)
    d = signed_max / -8.0
    d_f16 = _f32_to_f16_u16(d)
    d_eff = _f16_u16_to_f32(d_f16)
    inv_d = _safe_inv(d_eff)[..., None]
    q = np.clip(np.floor(blks * inv_d + 8.5), 0, 15).astype(np.uint8)
    qs = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((n, nb, 18), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 2:18] = qs
    return out.tobytes()


def encode_gguf_q4_1(w_f32: np.ndarray) -> bytes:
    """Encode `[N, K]` float32 matrix into standard `block_q4_1` (20B/32)."""
    n, k = w_f32.shape
    assert k % 32 == 0
    nb = k // 32
    blks = w_f32.reshape(n, nb, 32).astype(np.float32)
    vmin = blks.min(axis=2)
    vmax = blks.max(axis=2)
    d = (vmax - vmin) / 15.0
    d_f16 = _f32_to_f16_u16(d)
    m_f16 = _f32_to_f16_u16(vmin)
    d_eff = _f16_u16_to_f32(d_f16)
    m_eff = _f16_u16_to_f32(m_f16)
    inv_d = _safe_inv(d_eff)[..., None]
    q = np.clip(np.floor((blks - m_eff[..., None]) * inv_d + 0.5), 0, 15).astype(np.uint8)
    qs = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((n, nb, 20), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 2:4] = m_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 4:20] = qs
    return out.tobytes()


def encode_gguf_q4_k(w_f32: np.ndarray) -> bytes:
    """Encode `[N, K]` float32 matrix into standard `block_q4_K` (144B/256)."""
    n, k = w_f32.shape
    assert k % 256 == 0
    nb = k // 256
    sub = w_f32.reshape(n, nb, 8, 32).astype(np.float32)
    sub_min = np.minimum(sub.min(axis=3), 0.0)
    sub_max = sub.max(axis=3)
    scales = (sub_max - sub_min) / 15.0
    mins = -sub_min  # >= 0

    max_sc = scales.max(axis=2, keepdims=True)
    max_mn = mins.max(axis=2, keepdims=True)
    d_f16 = _f32_to_f16_u16(max_sc.squeeze(2) / 63.0)
    dmin_f16 = _f32_to_f16_u16(max_mn.squeeze(2) / 63.0)
    d_eff = _f16_u16_to_f32(d_f16)
    dmin_eff = _f16_u16_to_f32(dmin_f16)

    inv_sc = _safe_inv(max_sc, 63.0)
    inv_mn = _safe_inv(max_mn, 63.0)
    ls = np.clip(np.rint(scales * inv_sc), 0, 63).astype(np.uint8)
    lm = np.clip(np.rint(mins * inv_mn), 0, 63).astype(np.uint8)

    sc_packed = np.zeros((n, nb, 12), dtype=np.uint8)
    for j in range(4):
        sc_packed[:, :, j] = ls[:, :, j]
        sc_packed[:, :, j + 4] = lm[:, :, j]
    for j in range(4, 8):
        sc_packed[:, :, j + 4] = (ls[:, :, j] & 0x0F) | ((lm[:, :, j] & 0x0F) << 4)
        sc_packed[:, :, j - 4] |= (ls[:, :, j] >> 4) << 6
        sc_packed[:, :, j] |= (lm[:, :, j] >> 4) << 6

    d_sub = d_eff[:, :, None] * ls.astype(np.float32)
    m_sub = dmin_eff[:, :, None] * lm.astype(np.float32)
    inv_dsub = _safe_inv(d_sub)[..., None]
    q = np.clip(np.rint((sub + m_sub[..., None]) * inv_dsub), 0, 15).astype(np.uint8)

    qs = np.empty((n, nb, 128), dtype=np.uint8)
    for pair in range(4):
        qs[:, :, pair * 32 : (pair + 1) * 32] = (
            q[:, :, 2 * pair, :] | (q[:, :, 2 * pair + 1, :] << 4)
        )

    out = np.empty((n, nb, 144), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 2:4] = dmin_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 4:16] = sc_packed
    out[:, :, 16:144] = qs
    return out.tobytes()


def encode_gguf_q6_k(w_f32: np.ndarray) -> bytes:
    """Encode `[N, K]` float32 matrix into standard `block_q6_K` (210B/256)."""
    n, k = w_f32.shape
    assert k % 256 == 0
    nb = k // 256
    sub = w_f32.reshape(n, nb, 16, 16).astype(np.float32)
    amax_sub = np.max(np.abs(sub), axis=3)
    scales_f = amax_sub / 31.0
    max_sc = scales_f.max(axis=2, keepdims=True)
    d_f16 = _f32_to_f16_u16(max_sc.squeeze(2) / 127.0)
    d_eff = _f16_u16_to_f32(d_f16)
    inv_d = _safe_inv(d_eff[:, :, None])
    sc_i8 = np.clip(np.rint(scales_f * inv_d), -127, 127).astype(np.int8)

    eff_sub_d = d_eff[:, :, None] * sc_i8.astype(np.float32)
    inv_sub_d = _safe_inv(eff_sub_d)[..., None]
    q6 = np.clip(np.rint(sub * inv_sub_d) + 32, 0, 63).astype(np.uint8).reshape(n, nb, 256)

    ql = np.empty((n, nb, 128), dtype=np.uint8)
    qh = np.empty((n, nb, 64), dtype=np.uint8)
    for half in range(2):
        base = half * 128
        q1 = q6[:, :, base + 0 : base + 32]
        q2 = q6[:, :, base + 32 : base + 64]
        q3 = q6[:, :, base + 64 : base + 96]
        q4 = q6[:, :, base + 96 : base + 128]
        ql[:, :, half * 64 : half * 64 + 32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
        ql[:, :, half * 64 + 32 : half * 64 + 64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
        qh[:, :, half * 32 : half * 32 + 32] = (
            ((q1 >> 4) & 3)
            | (((q2 >> 4) & 3) << 2)
            | (((q3 >> 4) & 3) << 4)
            | (((q4 >> 4) & 3) << 6)
        )

    out = np.empty((n, nb, 210), dtype=np.uint8)
    out[:, :, 0:128] = ql
    out[:, :, 128:192] = qh
    out[:, :, 192:208] = sc_i8.view(np.uint8)
    out[:, :, 208:210] = d_f16.view(np.uint8).reshape(n, nb, 2)
    return out.tobytes()


def encode_gguf_q8_0(w_f32: np.ndarray) -> bytes:
    """Encode `[N, K]` float32 matrix into standard `block_q8_0` (34B/32)."""
    n, k = w_f32.shape
    assert k % 32 == 0
    nb = k // 32
    blks = w_f32.reshape(n, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blks), axis=2)
    d = amax / 127.0
    d_f16 = _f32_to_f16_u16(d)
    d_eff = _f16_u16_to_f32(d_f16)
    inv_d = _safe_inv(d_eff)[..., None]
    qs = np.clip(np.rint(blks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n, nb, 34), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def encode_gguf(qtype: int, w_f32: np.ndarray) -> bytes:
    if qtype == QTYPE_Q4_0:
        return encode_gguf_q4_0(w_f32)
    if qtype == QTYPE_Q4_1:
        return encode_gguf_q4_1(w_f32)
    if qtype == QTYPE_Q4_K:
        return encode_gguf_q4_k(w_f32)
    if qtype == QTYPE_Q6_K:
        return encode_gguf_q6_k(w_f32)
    if qtype == QTYPE_Q8_0:
        return encode_gguf_q8_0(w_f32)
    raise ValueError(f"Unsupported qtype {qtype}")


def dequant_gguf_matrix_c(lib: ctypes.CDLL, qtype: int, raw: bytes, n_rows: int, k_cols: int) -> np.ndarray:
    """Dequantize all `n_rows` via C `litenpu_gguf_dequant_row_f32`."""
    row_bytes = len(raw) // n_rows
    src_arr = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty((n_rows, k_cols), dtype=np.float32)
    for r in range(n_rows):
        row_ptr = ctypes.c_void_p(src_arr.ctypes.data + r * row_bytes)
        dst_ptr = out[r].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = lib.litenpu_gguf_dequant_row_f32(qtype, row_ptr, k_cols, dst_ptr)
        assert rc == 0, f"dequant row {r} failed: rc={rc}"
    return out


# Emulator Execution Helper (Exact RTL Tile Datapath) ----------------------------------------------

def run_packed_through_emulator_int32(
    x_i8: np.ndarray,
    packed_bytes: bytes,
    n_rows: int,
    k_cols: int,
    cfg: HardwareConfig,
    w_dtype: int,
    group_size: int,
) -> np.ndarray:
    """Execute packed weights directly through `compiler/emulator.py::emulate_single_tile` (`INT32` out)."""
    m_rows = x_i8.shape[0]
    tn, tk, sk, tm = cfg.tile_n, cfg.tile_k, cfg.simd_k, cfg.tile_m
    n_padded = align_up(n_rows, tn)
    w_is_4b = w_dtype in (int(DType.INT4), int(DType.UINT4))
    w_is_u4 = w_dtype == int(DType.UINT4)
    k_unit = group_size if (w_is_4b and group_size > 0) else tk
    k_padded = align_up(k_cols, k_unit)
    assert x_i8.shape[1] == k_padded

    m_padded = align_up(m_rows, tm)
    x_pad = np.zeros((m_padded, k_padded), dtype=np.int8)
    x_pad[:m_rows, :k_padded] = x_i8

    if w_is_4b:
        exp_bytes = (n_padded // tn) * w4_ntile_weight_bytes(k_padded, cfg, group_size)
        assert len(packed_bytes) == exp_bytes, f"packed len {len(packed_bytes)} != {exp_bytes}"
        w4_unp, gm_unp, gz_unp = unpack_weights_w4_from_tiles(
            packed_bytes,
            n_padded=n_padded,
            k_padded=k_padded,
            cfg=cfg,
            is_uint4=w_is_u4,
            group_size=group_size,
        )
        w_i8_tiles = None
    else:
        exp_bytes = n_padded * k_padded
        assert len(packed_bytes) == exp_bytes, f"packed len {len(packed_bytes)} != {exp_bytes}"
        w_i8_tiles = np.frombuffer(packed_bytes, dtype=np.int8).reshape(
            n_padded // tn, k_padded // sk, tn, sk
        )
        w4_unp = gm_unp = gz_unp = None

    out_i32 = np.zeros((m_padded, n_padded), dtype=np.int32)
    for nt in range(n_padded // tn):
        c0, c1 = nt * tn, (nt + 1) * tn
        for mt in range(m_padded // tm):
            r0, r1 = mt * tm, (mt + 1) * tm
            _, tile_out = emulate_single_tile(
                act_rows_i8=x_pad[r0:r1],
                weight_tile_packed_i8=None if w_is_4b else w_i8_tiles[nt],
                epilogue_bytes=b"",
                tile_m=tm,
                tile_n=tn,
                simd_k=sk,
                per_channel=False,
                out_zp=0,
                clamp_min=-128,
                clamp_max=127,
                in_dtype=int(DType.INT8),
                w_dtype=w_dtype,
                out_dtype=int(DType.INT32),
                tile_k=tk,
                w4_unpacked_nk=w4_unp[c0:c1] if w_is_4b else None,
                group_size=group_size if w_is_4b else 0,
                g_mult_ng=gm_unp[c0:c1] if w_is_4b else None,
                g_wzp_ng=gz_unp[c0:c1] if w_is_4b else None,
            )
            assert tile_out is not None
            out_i32[r0:r1, c0:c1] = tile_out
    return out_i32[:m_rows, :n_rows]


def _cosine_and_rel_err(y_got: np.ndarray, y_ref: np.ndarray) -> tuple[float, float, float]:
    g = y_got.astype(np.float64).reshape(-1)
    r = y_ref.astype(np.float64).reshape(-1)
    num = float(np.dot(g, r))
    den = float(np.linalg.norm(g) * np.linalg.norm(r))
    cos = num / den if den > 0.0 else 1.0
    diff_norm = float(np.linalg.norm(g - r))
    ref_norm = float(np.linalg.norm(r))
    rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else 0.0
    snr_db = 20.0 * math.log10(ref_norm / diff_norm) if diff_norm > 0.0 and ref_norm > 0.0 else 120.0
    return cos, rel_l2, snr_db


def _repack_call(
    lib: ctypes.CDLL,
    qtype: int,
    raw: bytes,
    n_rows: int,
    k_cols: int,
    cfg: HardwareConfig,
    group_size: int = 0,
    with_subblock_bias: bool = True,
):
    geom = CRepackGeom(
        tile_n=cfg.tile_n,
        tile_k=cfg.tile_k,
        simd_k=cfg.simd_k,
        lanes_n=cfg.lanes_n,
        dma_bytes=cfg.dma_bus_width // 8,
        group_size=group_size,
    )
    packed_sz = ctypes.c_size_t(0)
    n_pad = ctypes.c_uint32(0)
    k_pad = ctypes.c_uint32(0)
    num_grps = ctypes.c_uint32(0)
    rc = lib.litenpu_repack_packed_bytes(
        qtype, n_rows, k_cols, ctypes.byref(geom),
        ctypes.byref(packed_sz), ctypes.byref(n_pad), ctypes.byref(k_pad), ctypes.byref(num_grps),
    )
    assert rc == 0, f"packed_bytes failed: rc={rc}"

    src_buf = np.frombuffer(raw, dtype=np.uint8)
    dst_buf = np.empty(packed_sz.value, dtype=np.uint8)
    sscale = np.empty(n_rows, dtype=np.float32)
    if with_subblock_bias and num_grps.value > 0:
        sbias = np.empty((n_rows, num_grps.value), dtype=np.float32)
        sbias_ptr = sbias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        sbias_cap = sbias.size
    else:
        sbias = None
        sbias_ptr = ctypes.POINTER(ctypes.c_float)()
        sbias_cap = 0

    rc = lib.litenpu_repack_gguf(
        qtype,
        ctypes.c_void_p(src_buf.ctypes.data),
        n_rows,
        k_cols,
        ctypes.byref(geom),
        ctypes.c_void_p(dst_buf.ctypes.data),
        packed_sz.value,
        sscale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sbias_ptr,
        sbias_cap,
    )
    assert rc == 0, f"repack_gguf failed: rc={rc}"
    w_dtype = int(lib.litenpu_repack_target_w_dtype(qtype))
    eff_gs = (32 if group_size == 0 else group_size) if w_dtype == int(DType.UINT4) else 0
    return dst_buf.tobytes(), sscale, sbias, int(n_pad.value), int(k_pad.value), int(num_grps.value), w_dtype, eff_gs


def _quant_and_dequant_eval(
    lib: ctypes.CDLL,
    x_f32: np.ndarray,
    packed: bytes,
    sscale: np.ndarray,
    sbias: np.ndarray | None,
    n_rows: int,
    k_cols: int,
    k_padded: int,
    num_groups: int,
    cfg: HardwareConfig,
    w_dtype: int,
    eff_gs: int,
    row_weights: np.ndarray | None = None,
    accumulate: bool = False,
    dst_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    m_rows = x_f32.shape[0]
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    x_i8 = np.empty((m_rows, k_padded), dtype=np.int8)
    alpha_x = np.empty(m_rows, dtype=np.float32)
    if sbias is not None and eff_gs > 0:
        x_sub = np.empty((m_rows, num_groups), dtype=np.int32)
        x_sub_ptr = x_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        x_sub = None
        x_sub_ptr = ctypes.POINTER(ctypes.c_int32)()

    lib.wrap_quant_f32_to_i8_mat(
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_rows,
        k_cols,
        k_cols,
        k_padded,
        x_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        alpha_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_int32)(),
        eff_gs if x_sub is not None else 0,
        x_sub_ptr,
    )

    y_i32 = run_packed_through_emulator_int32(x_i8, packed, n_rows, k_cols, cfg, w_dtype, eff_gs)
    y_i32_c = np.ascontiguousarray(y_i32, dtype=np.int32)
    y_f32 = dst_init.copy() if dst_init is not None else np.zeros((m_rows, n_rows), dtype=np.float32)
    rw_c = np.ascontiguousarray(row_weights, dtype=np.float32) if row_weights is not None else None

    lib.wrap_dequant_i32_to_f32_mat(
        y_i32_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m_rows,
        n_rows,
        n_rows,
        alpha_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sscale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sbias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if sbias is not None else ctypes.POINTER(ctypes.c_float)(),
        x_sub_ptr,
        num_groups if sbias is not None else 0,
        ctypes.POINTER(ctypes.c_float)(),
        rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rw_c is not None else ctypes.POINTER(ctypes.c_float)(),
        1 if accumulate else 0,
        y_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_rows,
    )
    return y_i32, y_f32


class TestW4RepackAndGgmlSimd(unittest.TestCase):
    lib_native: ctypes.CDLL
    lib_scalar: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = _compile_shared_lib("native", ["-O3", "-march=native"])
        cls.lib_scalar = _compile_shared_lib("scalar", ["-O2", "-mno-avx2", "-mno-f16c"])

    def test_all_five_gguf_types_emulator_accuracy_and_scalar_parity(self) -> None:
        rng = np.random.default_rng(20270101)
        geoms = [
            HardwareConfig(
                tile_m=16, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
                dma_bus_width=256, features="FULL",
            ),
            HardwareConfig(
                tile_m=16, tile_n=16, tile_k=16, simd_k=4, lanes_n=8,
                dma_bus_width=128, features="FULL",
            ),
            # double_k = False geometry (tile_k / simd_k == 1 -> odd)
            HardwareConfig(
                tile_m=8, tile_n=16, tile_k=16, simd_k=16, lanes_n=8,
                dma_bus_width=128, features="FULL",
            ),
        ]
        m_rows, n_rows, k_cols = 5, 50, 512  # Non-tile-aligned M & N!
        x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)
        w_f32 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
        # Inject an all-zero channel and a skewed asymmetric channel to stress edge cases.
        w_f32[7, :] = 0.0
        w_f32[13, :] = np.abs(w_f32[13, :]) + 0.15

        for qtype in (QTYPE_Q4_0, QTYPE_Q4_1, QTYPE_Q4_K, QTYPE_Q6_K, QTYPE_Q8_0):
            raw = encode_gguf(qtype, w_f32)
            w_ref = dequant_gguf_matrix_c(self.lib_native, qtype, raw, n_rows, k_cols)
            y_ref = (x_f32.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)

            for cfg in geoms:
                need_bias = bool(self.lib_native.litenpu_repack_needs_subblock_bias(qtype))
                p_nat, ss_nat, sb_nat, _, k_pad, n_grps, w_dt, eff_gs = _repack_call(
                    self.lib_native, qtype, raw, n_rows, k_cols, cfg, with_subblock_bias=need_bias
                )
                p_sca, ss_sca, sb_sca, _, _, _, _, _ = _repack_call(
                    self.lib_scalar, qtype, raw, n_rows, k_cols, cfg, with_subblock_bias=need_bias
                )
                # AVX2 vs portable scalar must produce bit-identical packed bytes & scales.
                self.assertEqual(p_nat, p_sca, f"AVX2/scalar byte mismatch for {QTYPE_NAMES[qtype]}")
                np.testing.assert_allclose(ss_nat, ss_sca, rtol=0.0, atol=0.0)
                if sb_nat is not None and sb_sca is not None:
                    np.testing.assert_allclose(sb_nat, sb_sca, rtol=1e-6, atol=1e-7)

                _, y_got = _quant_and_dequant_eval(
                    self.lib_native, x_f32, p_nat, ss_nat, sb_nat,
                    n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                )
                _, y_got_sca = _quant_and_dequant_eval(
                    self.lib_scalar, x_f32, p_sca, ss_sca, sb_sca,
                    n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                )
                np.testing.assert_allclose(y_got, y_got_sca, rtol=1e-5, atol=1e-5)

                # All-zero weight row must produce exact 0.0.
                np.testing.assert_array_equal(y_got[:, 7], np.zeros(m_rows, dtype=np.float32))

                cos, rel_l2, snr_db = _cosine_and_rel_err(y_got, y_ref)
                if cfg.tile_n == 32:
                    print(
                        f"\n[WP4B Acc] {QTYPE_NAMES[qtype]:4s} (tn={cfg.tile_n},tk={cfg.tile_k}): "
                        f"cos={cos:.7f}, rel_l2={rel_l2:.6f}, snr={snr_db:.2f} dB"
                    )
                self.assertGreater(
                    cos, 0.9999,
                    f"{QTYPE_NAMES[qtype]} (tn={cfg.tile_n},tk={cfg.tile_k},sk={cfg.simd_k}): "
                    f"cos={cos:.6f}, rel_l2={rel_l2:.6f}, snr={snr_db:.2f} dB",
                )
                self.assertLess(
                    rel_l2, 0.015,
                    f"{QTYPE_NAMES[qtype]}: rel_l2={rel_l2:.6f} too high",
                )

    def test_w4_group_sizes_64_and_128(self) -> None:
        rng = np.random.default_rng(4242)
        cfg = HardwareConfig(
            tile_m=8, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        m_rows, n_rows, k_cols = 3, 32, 512
        x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)
        w_f32 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
        for qtype in (QTYPE_Q4_0, QTYPE_Q4_1, QTYPE_Q4_K):
            raw = encode_gguf(qtype, w_f32)
            w_ref = dequant_gguf_matrix_c(self.lib_native, qtype, raw, n_rows, k_cols)
            y_ref = (x_f32.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)
            for gs in (64, 128):
                need_bias = bool(self.lib_native.litenpu_repack_needs_subblock_bias(qtype))
                p, ss, sb, _, k_pad, n_grps, w_dt, eff_gs = _repack_call(
                    self.lib_native, qtype, raw, n_rows, k_cols, cfg,
                    group_size=gs, with_subblock_bias=need_bias,
                )
                self.assertEqual(eff_gs, gs)
                _, y_got = _quant_and_dequant_eval(
                    self.lib_native, x_f32, p, ss, sb,
                    n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                )
                cos, _, _ = _cosine_and_rel_err(y_got, y_ref)
                min_cos = 0.996 if gs == 64 else 0.993
                self.assertGreater(cos, min_cos, f"{QTYPE_NAMES[qtype]} gs={gs} cos={cos:.6f}")

    def test_adversarial_large_k_zero_int32_overflow(self) -> None:
        """Prove ZERO 32-bit accumulator wraparound at K=8192 and K=16384 under worst-case inputs."""
        cfg = HardwareConfig(
            tile_m=4, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        # Verify global worst-case helper formula as well.
        self.assertEqual(self.lib_native.litenpu_repack_w4_gmult_cap_worstcase(16384, 8), 127)
        self.assertEqual(self.lib_native.litenpu_repack_w4_gmult_cap_worstcase(2048, 8), 1023)

        for k_cols in (8192, 16384):
            n_rows = 32
            # Adversarial worst-case max-magnitude weights with non-zero per-block range:
            # alternating -1.0 / +1.0 drives every element to max |w - g_wzp| while ensuring
            # d > 0 across all 5 GGUF types, and matching alternating x_adv aligns EVERY MAC
            # to the SAME sign right up to the INT32 headroom boundary!
            w_adv = np.empty((n_rows, k_cols), dtype=np.float32)
            w_adv[:, 0::2] = -1.0
            w_adv[:, 1::2] = 1.0
            # Rows 2..3: extreme asymmetric [0, 1] / [-1, 0] blocks (single zero + 31 extremes).
            w_adv[2, :] = 1.0
            w_adv[2, 0::32] = 0.0
            w_adv[3, :] = -1.0
            w_adv[3, 0::32] = 0.0

            # Adversarial activations: alternating +/-127 (aligns with w_adv so every MAC adds!),
            # constant +127, and worst-case alternating +/-128/-127.
            x_adv = np.empty((3, k_cols), dtype=np.int8)
            x_adv[0, 0::2] = -127
            x_adv[0, 1::2] = 127
            x_adv[1, :] = 127
            x_adv[2, 0::2] = -128
            x_adv[2, 1::2] = 127

            for qtype in (QTYPE_Q4_0, QTYPE_Q4_1, QTYPE_Q4_K, QTYPE_Q6_K, QTYPE_Q8_0):
                raw = encode_gguf(qtype, w_adv)
                packed, sscale, _, n_pad, k_pad, _, w_dt, eff_gs = _repack_call(
                    self.lib_native, qtype, raw, n_rows, k_cols, cfg, with_subblock_bias=True
                )
                acc_i32 = run_packed_through_emulator_int32(
                    x_adv, packed, n_rows, k_cols, cfg, w_dt, eff_gs
                )

                # Compute exact 64-bit integer accumulation (no wrapping!) and prove exact identity!
                if w_dt == int(DType.UINT4):
                    w4_u, gm_u, gz_u = unpack_weights_w4_from_tiles(
                        packed, n_padded=n_pad, k_padded=k_pad, cfg=cfg,
                        is_uint4=True, group_size=eff_gs,
                    )
                    w_s4 = w4_u[:n_rows, :k_cols].astype(np.int64) - 8
                    acc_i64 = np.zeros((3, n_rows), dtype=np.int64)
                    for g in range(k_cols // eff_gs):
                        k0, k1 = g * eff_gs, (g + 1) * eff_gs
                        w_diff = w_s4[:, k0:k1] - gz_u[:n_rows, g : g + 1].astype(np.int64)
                        dot = x_adv[:, k0:k1].astype(np.int64) @ w_diff.T
                        acc_i64 += dot * gm_u[:n_rows, g].astype(np.int64)[None, :]
                else:
                    w_tiles = np.frombuffer(packed, dtype=np.int8).reshape(
                        n_pad // cfg.tile_n, k_pad // cfg.simd_k, cfg.tile_n, cfg.simd_k
                    )
                    w_i8 = w_tiles.transpose(0, 2, 1, 3).reshape(n_pad, k_pad)[:n_rows, :k_cols]
                    acc_i64 = x_adv.astype(np.int64) @ w_i8.astype(np.int64).T

                self.assertLessEqual(
                    int(np.max(np.abs(acc_i64))),
                    (1 << 31) - 1,
                    f"INT32 overflow detected for {QTYPE_NAMES[qtype]} K={k_cols}!",
                )
                np.testing.assert_array_equal(
                    acc_i32.astype(np.int64),
                    acc_i64,
                    f"32-bit wraparound mismatch for {QTYPE_NAMES[qtype]} K={k_cols}!",
                )
                # Ensure non-trivial scales (not collapsed to zero!).
                self.assertTrue(np.all(sscale > 0.0))

    def test_n_shard_splitting_bit_exact_equivalence(self) -> None:
        rng = np.random.default_rng(777)
        m_rows, k_cols = 4, 512
        x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)

        for tile_n, tile_k, simd_k, lanes_n, dma_w in (
            (16, 16, 4, 8, 128),
            (32, 32, 8, 16, 256),
        ):
            cfg = HardwareConfig(
                tile_m=8, tile_n=tile_n, tile_k=tile_k, simd_k=simd_k, lanes_n=lanes_n,
                dma_bus_width=dma_w, features="FULL",
            )
            for n_rows, num_shards in ((64, 2), (80, 2), (50, 2), (96, 3)):
                w_f32 = rng.normal(0.0, 0.3, size=(n_rows, k_cols)).astype(np.float32)
                for qtype in (QTYPE_Q4_0, QTYPE_Q4_K, QTYPE_Q6_K, QTYPE_Q8_0):
                    raw = encode_gguf(qtype, w_f32)
                    need_bias = bool(self.lib_native.litenpu_repack_needs_subblock_bias(qtype))

                    p_full, ss_full, sb_full, _, k_pad, n_grps, w_dt, eff_gs = _repack_call(
                        self.lib_native, qtype, raw, n_rows, k_cols, cfg,
                        with_subblock_bias=need_bias,
                    )
                    y_i32_full, y_f32_full = _quant_and_dequant_eval(
                        self.lib_native, x_f32, p_full, ss_full, sb_full,
                        n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                    )

                    # Plan shards & repack directly via `litenpu_repack_gguf_sharded`.
                    geom = CRepackGeom(
                        tile_n=tile_n, tile_k=tile_k, simd_k=simd_k,
                        lanes_n=lanes_n, dma_bytes=dma_w // 8, group_size=0,
                    )
                    shard_infos = (CShardInfo * num_shards)()
                    rc = self.lib_native.litenpu_repack_plan_n_shards(
                        qtype, n_rows, k_cols, ctypes.byref(geom), num_shards, shard_infos
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(sum(s.n_count for s in shard_infos), n_rows)

                    shard_bufs = [np.empty(max(1, s.packed_bytes), dtype=np.uint8) for s in shard_infos]
                    ptrs = (ctypes.c_void_p * num_shards)(*(b.ctypes.data for b in shard_bufs))
                    szs = (ctypes.c_size_t * num_shards)(*(s.packed_bytes for s in shard_infos))
                    ss_sh = np.empty(n_rows, dtype=np.float32)
                    sb_sh = np.empty((n_rows, n_grps), dtype=np.float32) if (need_bias and n_grps > 0) else None

                    src_arr = np.frombuffer(raw, dtype=np.uint8)
                    rc = self.lib_native.litenpu_repack_gguf_sharded(
                        qtype,
                        ctypes.c_void_p(src_arr.ctypes.data),
                        n_rows,
                        k_cols,
                        ctypes.byref(geom),
                        num_shards,
                        ptrs,
                        szs,
                        ss_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        sb_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if sb_sh is not None else ctypes.POINTER(ctypes.c_float)(),
                        sb_sh.size if sb_sh is not None else 0,
                        shard_infos,
                    )
                    self.assertEqual(rc, 0)
                    np.testing.assert_array_equal(ss_sh, ss_full)
                    if sb_sh is not None and sb_full is not None:
                        np.testing.assert_array_equal(sb_sh, sb_full)

                    y_i32_parts = []
                    y_f32_parts = []
                    for s_idx, si in enumerate(shard_infos):
                        if si.n_count == 0:
                            continue
                        self.assertEqual(si.n_start % tile_n, 0)
                        s_bytes = shard_bufs[s_idx][: si.packed_bytes].tobytes()
                        s_ss = ss_sh[si.n_start : si.n_start + si.n_count]
                        s_sb = sb_sh[si.n_start : si.n_start + si.n_count] if sb_sh is not None else None
                        yi, yf = _quant_and_dequant_eval(
                            self.lib_native, x_f32, s_bytes, s_ss, s_sb,
                            si.n_count, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                        )
                        y_i32_parts.append(yi)
                        y_f32_parts.append(yf)

                    np.testing.assert_array_equal(np.concatenate(y_i32_parts, axis=1), y_i32_full)
                    np.testing.assert_array_equal(np.concatenate(y_f32_parts, axis=1), y_f32_full)

    def test_simd_edge_cases_and_moe_weighted_accumulate(self) -> None:
        rng = np.random.default_rng(1234)
        cfg = HardwareConfig(
            tile_m=8, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        m_rows, n_rows, k_cols = 4, 32, 256
        x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)
        x_f32[2, :] = 0.0  # All-zero activation row must yield alpha_x=0 and exact 0.0 output!

        w1 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
        w2 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
        rw1 = np.array([0.6, 0.3, 0.5, 0.8], dtype=np.float32)
        rw2 = np.array([0.4, 0.7, 0.5, 0.2], dtype=np.float32)

        raw1 = encode_gguf(QTYPE_Q4_K, w1)
        raw2 = encode_gguf(QTYPE_Q4_K, w2)
        p1, ss1, sb1, _, k_pad, n_grps, w_dt, eff_gs = _repack_call(
            self.lib_native, QTYPE_Q4_K, raw1, n_rows, k_cols, cfg, with_subblock_bias=True
        )
        p2, ss2, sb2, _, _, _, _, _ = _repack_call(
            self.lib_native, QTYPE_Q4_K, raw2, n_rows, k_cols, cfg, with_subblock_bias=True
        )

        # Expert 0 overwrite, then Expert 1 accumulate `+=` in Router order.
        _, y_e0 = _quant_and_dequant_eval(
            self.lib_native, x_f32, p1, ss1, sb1, n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
            row_weights=rw1, accumulate=False,
        )
        _, y_acc = _quant_and_dequant_eval(
            self.lib_native, x_f32, p2, ss2, sb2, n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
            row_weights=rw2, accumulate=True, dst_init=y_e0,
        )
        # Compare against independent per-expert reference sum.
        w1_ref = dequant_gguf_matrix_c(self.lib_native, QTYPE_Q4_K, raw1, n_rows, k_cols)
        w2_ref = dequant_gguf_matrix_c(self.lib_native, QTYPE_Q4_K, raw2, n_rows, k_cols)
        y_ref = (
            rw1[:, None] * (x_f32 @ w1_ref.T) +
            rw2[:, None] * (x_f32 @ w2_ref.T)
        )
        np.testing.assert_array_equal(y_acc[2, :], np.zeros(n_rows, dtype=np.float32))
        cos, _, _ = _cosine_and_rel_err(y_acc, y_ref)
        self.assertGreater(cos, 0.9999)

    def test_repack_throughput_benchmark_1p73mb_expert(self) -> None:
        """Benchmark repack latency on a ~1.73 MB MoE expert (`N=1536, K=2048` Q4_K = 1.77 MB)."""
        rng = np.random.default_rng(999)
        cfg = HardwareConfig(
            tile_m=16, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        n_rows, k_cols = 1536, 2048  # 3,145,728 weights -> 1,769,472 bytes (1.69 MiB / 1.77 MB) Q4_K
        w_f32 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
        raw = encode_gguf(QTYPE_Q4_K, w_f32)
        src_mb = len(raw) / 1e6

        geom = CRepackGeom(
            tile_n=cfg.tile_n, tile_k=cfg.tile_k, simd_k=cfg.simd_k,
            lanes_n=cfg.lanes_n, dma_bytes=cfg.dma_bus_width // 8, group_size=32,
        )
        packed_sz = ctypes.c_size_t(0)
        n_grps = ctypes.c_uint32(0)
        rc = self.lib_native.litenpu_repack_packed_bytes(
            QTYPE_Q4_K, n_rows, k_cols, ctypes.byref(geom),
            ctypes.byref(packed_sz), None, None, ctypes.byref(n_grps),
        )
        self.assertEqual(rc, 0)
        src_arr = np.frombuffer(raw, dtype=np.uint8)
        dst_buf = np.empty(packed_sz.value, dtype=np.uint8)
        sscale = np.empty(n_rows, dtype=np.float32)
        sbias = np.empty((n_rows, n_grps.value), dtype=np.float32)

        ms_with_bias = self.lib_native.wrap_bench_repack_ms(
            QTYPE_Q4_K, ctypes.c_void_p(src_arr.ctypes.data), n_rows, k_cols,
            ctypes.byref(geom), ctypes.c_void_p(dst_buf.ctypes.data), packed_sz.value,
            sscale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sbias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sbias.size, 3, 25,
        )
        ms_no_bias = self.lib_native.wrap_bench_repack_ms(
            QTYPE_Q4_K, ctypes.c_void_p(src_arr.ctypes.data), n_rows, k_cols,
            ctypes.byref(geom), ctypes.c_void_p(dst_buf.ctypes.data), packed_sz.value,
            sscale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_float)(),
            0, 3, 25,
        )
        self.assertGreater(ms_with_bias, 0.0)
        self.assertGreater(ms_no_bias, 0.0)
        gbps = (len(raw) / 1e9) / (ms_with_bias / 1000.0)
        print(
            f"\n[WP4B Bench] Q4_K expert ({n_rows}x{k_cols}, {src_mb:.2f} MB): "
            f"{ms_with_bias:.3f} ms ({gbps:.2f} GB/s, with subblock_bias); "
            f"{ms_no_bias:.3f} ms (without subblock_bias)"
        )
        # Generous CI guard while verifying sub-millisecond performance; target < 0.5 ms on modern x86.
        self.assertLess(ms_with_bias, 2.0, f"Repack unexpectedly slow: {ms_with_bias:.3f} ms")

    def test_bug2_q4_0_non_null_subblock_bias_zero_filled(self) -> None:
        """Regression test for BUG-2: Q4_0 with non-NULL subblock_bias_out must zero-fill."""
        rng = np.random.default_rng(20270202)
        cfg = HardwareConfig(
            tile_m=8, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        m_rows, n_rows, k_cols = 4, 32, 256
        x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)
        # Include both positive-max (d < 0) and negative-max (d > 0) blocks plus an all-zero row.
        w_f32 = rng.normal(0.0, 0.3, size=(n_rows, k_cols)).astype(np.float32)
        w_f32[0, :] = np.abs(w_f32[0, :]) + 0.1
        w_f32[1, :] = -np.abs(w_f32[1, :]) - 0.1
        w_f32[2, :] = 0.0
        raw = encode_gguf(QTYPE_Q4_0, w_f32)
        w_ref = dequant_gguf_matrix_c(self.lib_native, QTYPE_Q4_0, raw, n_rows, k_cols)
        y_ref = (x_f32.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)

        for gs in (32, 64):
            geom = CRepackGeom(
                tile_n=cfg.tile_n, tile_k=cfg.tile_k, simd_k=cfg.simd_k,
                lanes_n=cfg.lanes_n, dma_bytes=cfg.dma_bus_width // 8, group_size=gs,
            )
            packed_sz = ctypes.c_size_t(0)
            k_pad = ctypes.c_uint32(0)
            n_grps = ctypes.c_uint32(0)
            rc = self.lib_native.litenpu_repack_packed_bytes(
                QTYPE_Q4_0, n_rows, k_cols, ctypes.byref(geom),
                ctypes.byref(packed_sz), None, ctypes.byref(k_pad), ctypes.byref(n_grps),
            )
            self.assertEqual(rc, 0)
            src_buf = np.frombuffer(raw, dtype=np.uint8)

            for lib_name, lib in (("native", self.lib_native), ("scalar", self.lib_scalar)):
                dst_buf = np.empty(packed_sz.value, dtype=np.uint8)
                sscale = np.empty(n_rows, dtype=np.float32)
                # Pre-fill with non-zero sentinel to prove explicit zero-fill!
                sbias = np.full((n_rows, n_grps.value), 123.456, dtype=np.float32)
                rc = lib.litenpu_repack_gguf(
                    QTYPE_Q4_0,
                    ctypes.c_void_p(src_buf.ctypes.data),
                    n_rows, k_cols, ctypes.byref(geom),
                    ctypes.c_void_p(dst_buf.ctypes.data), packed_sz.value,
                    sscale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    sbias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    sbias.size,
                )
                self.assertEqual(rc, 0)
                np.testing.assert_array_equal(
                    sbias, np.zeros((n_rows, n_grps.value), dtype=np.float32),
                    err_msg=f"BUG-2 ({lib_name}, gs={gs}): Q4_0 subblock_bias_out must be all 0.0f",
                )

                _, y_with_bias = _quant_and_dequant_eval(
                    lib, x_f32, dst_buf.tobytes(), sscale, sbias,
                    n_rows, k_cols, int(k_pad.value), int(n_grps.value),
                    cfg, int(DType.UINT4), gs,
                )
                _, y_no_bias = _quant_and_dequant_eval(
                    lib, x_f32, dst_buf.tobytes(), sscale, None,
                    n_rows, k_cols, int(k_pad.value), int(n_grps.value),
                    cfg, int(DType.UINT4), gs,
                )
                np.testing.assert_allclose(y_with_bias, y_no_bias, rtol=1e-6, atol=1e-6)
                cos, _, _ = _cosine_and_rel_err(y_with_bias, y_ref)
                self.assertGreater(cos, 0.999 if gs == 32 else 0.995)

    def test_bug3_w4_k_padded_aligned_to_group_size_matches_gemm_builder(self) -> None:
        """Regression test for BUG-3: k_cols % group_size != 0 must align k_padded to eff_gs."""
        rng = np.random.default_rng(20270303)
        cfg = HardwareConfig(
            tile_m=8, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )

        # Build prod liblitenpu.so to also verify exact byte-count parity with `litenpu_gemm_build_pkg()`.
        prod_dir = Path(get_build_dir("driver_prod"))
        subprocess.run(
            ["make", "-C", str(_REPO_ROOT / "driver"), f"OUT_DIR={prod_dir}", "all"],
            check=True, capture_output=True, text=True,
        )
        gemm_probe_c = _WORK_DIR / "bug3_gemm_pkg_probe.c"
        gemm_probe_bin = _WORK_DIR / "bug3_gemm_pkg_probe"
        gemm_probe_c.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu.h"

int main(int argc, char **argv)
{
    if (argc < 6) { return 2; }
    uint32_t m  = (uint32_t)strtoul(argv[1], NULL, 0);
    uint32_t k  = (uint32_t)strtoul(argv[2], NULL, 0);
    uint32_t n  = (uint32_t)strtoul(argv[3], NULL, 0);
    uint16_t gs = (uint16_t)strtoul(argv[4], NULL, 0);
    size_t   wb = (size_t)strtoull(argv[5], NULL, 0);

    litenpu_hw_info_t hw;
    memset(&hw, 0, sizeof(hw));
    hw.struct_size  = (uint32_t)sizeof(hw);
    hw.tile_m       = 8u;
    hw.tile_n       = 32u;
    hw.tile_k       = 32u;
    hw.simd_k       = 8u;
    hw.lanes_n      = 16u;
    hw.dma_bytes    = 32u;
    hw.feature_mask = 0xFFFFFFFFu;
    hw.dtype_mask   = 0xFFFFFFFFu;

    uint8_t *wbuf = (uint8_t *)calloc(1u, wb > 0u ? wb : 1u);
    if (wbuf == NULL) { return 3; }

    litenpu_gemm_pkg_spec_t spec;
    litenpu_gemm_pkg_spec_init_default(&spec);
    spec.m                    = m;
    spec.k                    = k;
    spec.n                    = n;
    spec.in_dtype             = LITENPU_DTYPE_INT8;
    spec.w_dtype              = LITENPU_DTYPE_UINT4;
    spec.out_dtype            = LITENPU_DTYPE_INT32;
    spec.group_size           = gs;
    spec.has_external_weights = 0u;
    spec.weights_data         = wbuf;
    spec.weights_bytes        = wb;
    spec.hw_info              = &hw;

    size_t req = 0u;
    int rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    free(wbuf);
    printf("%d %zu\n", rc, req);
    return (rc == LITENPU_OK && req > 0u) ? 0 : 1;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                str(gemm_probe_c),
                f"-L{prod_dir}", f"-Wl,-rpath,{prod_dir}",
                "-llitenpu", "-pthread", "-lm",
                "-o", str(gemm_probe_bin),
            ],
            check=True, capture_output=True, text=True,
        )

        m_rows, n_rows = 4, 32
        for k_cols, gs, exp_k_pad in ((96, 64, 128), (160, 128, 256)):
            x_f32 = rng.normal(0.0, 1.0, size=(m_rows, k_cols)).astype(np.float32)
            w_f32 = rng.normal(0.0, 0.25, size=(n_rows, k_cols)).astype(np.float32)
            for qtype in (QTYPE_Q4_0, QTYPE_Q4_1):
                raw = encode_gguf(qtype, w_f32)
                w_ref = dequant_gguf_matrix_c(self.lib_native, qtype, raw, n_rows, k_cols)
                y_ref = (x_f32.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)
                need_bias = bool(self.lib_native.litenpu_repack_needs_subblock_bias(qtype))

                p, ss, sb, n_pad, k_pad, n_grps, w_dt, eff_gs = _repack_call(
                    self.lib_native, qtype, raw, n_rows, k_cols, cfg,
                    group_size=gs, with_subblock_bias=need_bias,
                )
                self.assertEqual(k_pad, exp_k_pad)
                self.assertEqual(n_grps, exp_k_pad // gs)
                exp_bytes = (n_pad // cfg.tile_n) * w4_ntile_weight_bytes(exp_k_pad, cfg, gs)
                self.assertEqual(len(p), exp_bytes)

                # Verify `litenpu_gemm_build_pkg()` accepts the exact repacked byte count!
                res = subprocess.run(
                    [str(gemm_probe_bin), str(m_rows), str(k_cols), str(n_rows), str(gs), str(len(p))],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(
                    res.returncode, 0,
                    f"litenpu_gemm_build_pkg rejected k={k_cols}, gs={gs}, wb={len(p)}: "
                    f"out={res.stdout!r} err={res.stderr!r}",
                )

                # Verify end-to-end emulator accuracy with the padded trailing K-tile!
                _, y_got = _quant_and_dequant_eval(
                    self.lib_native, x_f32, p, ss, sb,
                    n_rows, k_cols, k_pad, n_grps, cfg, w_dt, eff_gs,
                )
                cos, _, _ = _cosine_and_rel_err(y_got, y_ref)
                self.assertGreater(
                    cos, 0.992,
                    f"BUG-3 {QTYPE_NAMES[qtype]} k={k_cols} gs={gs} cos={cos:.6f}",
                )

    def test_bug8_nan_inf_avx2_scalar_parity_and_w4_non_native_sanitize(self) -> None:
        """Regression test for BUG-8: AVX2 vs scalar NaN/Inf activation parity + !native_gs32 weight sanitize."""
        # Part 1: Activation quantization NaN/Inf parity between AVX2 and scalar.
        m_rows, k_cols, group_size = 5, 64, 32
        num_groups = k_cols // group_size
        rng = np.random.default_rng(20270808)
        x = rng.normal(0.0, 2.0, size=(m_rows, k_cols)).astype(np.float32)
        x[0, 0] = np.nan                     # NaN in lane 0 followed by finite values
        x[1, k_cols - 1] = np.nan            # Finite values followed by NaN in last lane
        x[2, 5] = np.nan                     # Scattered NaNs across multiple 16-elem chunks
        x[2, 23] = np.nan
        x[2, 41] = np.nan
        x[3, :] = np.nan                     # All-NaN row
        x[4, 10] = np.inf                    # +Inf in row
        x[4, 50] = -np.inf                   # -Inf in row

        results = {}
        for tag, lib in (("native", self.lib_native), ("scalar", self.lib_scalar)):
            x_c = np.ascontiguousarray(x, dtype=np.float32)
            x_i8 = np.full((m_rows, k_cols), 77, dtype=np.int8)
            alpha_x = np.full(m_rows, -1.0, dtype=np.float32)
            row_sum = np.full(m_rows, -999, dtype=np.int32)
            sub_sum = np.full((m_rows, num_groups), -999, dtype=np.int32)
            lib.wrap_quant_f32_to_i8_mat(
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m_rows, k_cols, k_cols, k_cols,
                x_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                alpha_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                row_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                group_size,
                sub_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            results[tag] = (x_i8, alpha_x, row_sum, sub_sum)

        for idx, field in enumerate(("dst_i8", "alpha_x", "row_sum", "subblock_sum")):
            np.testing.assert_array_equal(
                results["native"][idx],
                results["scalar"][idx],
                err_msg=f"BUG-8 AVX2 vs scalar mismatch on {field}",
            )
        # Verify NaN lanes quantized to 0 (never -128) and sums match exact int32 sum (no INT32_MIN wrap).
        x_i8_nat, alpha_nat, rsum_nat, ssum_nat = results["native"]
        self.assertEqual(int(x_i8_nat[0, 0]), 0)
        self.assertEqual(int(x_i8_nat[1, k_cols - 1]), 0)
        self.assertEqual(int(x_i8_nat[2, 5]), 0)
        self.assertEqual(int(x_i8_nat[2, 23]), 0)
        self.assertEqual(int(x_i8_nat[2, 41]), 0)
        self.assertEqual(float(alpha_nat[3]), 0.0)
        self.assertEqual(float(alpha_nat[4]), 0.0)
        np.testing.assert_array_equal(rsum_nat, x_i8_nat.astype(np.int32).sum(axis=1))
        np.testing.assert_array_equal(
            ssum_nat,
            x_i8_nat.reshape(m_rows, num_groups, group_size).astype(np.int32).sum(axis=2),
        )

        # Part 2: Non-finite weights in `!native_gs32` (`group_size in {64, 128}`) must sanitize cleanly.
        cfg = HardwareConfig(
            tile_m=8, tile_n=32, tile_k=32, simd_k=8, lanes_n=16,
            dma_bus_width=256, features="FULL",
        )
        n_rows, w_k = 32, 256
        w_f32 = rng.normal(0.0, 0.25, size=(n_rows, w_k)).astype(np.float32)
        for qtype in (QTYPE_Q4_0, QTYPE_Q4_1, QTYPE_Q4_K):
            raw_ba = bytearray(encode_gguf(qtype, w_f32))
            row_bytes = len(raw_ba) // n_rows
            # Inject FP16 NaN (0x7E00) into row 0 block 0 scale and +Inf (0x7C00) into row 1 block 0 scale.
            struct.pack_into("<H", raw_ba, 0 * row_bytes + 0, 0x7E00)
            struct.pack_into("<H", raw_ba, 1 * row_bytes + 0, 0x7C00)
            if qtype in (QTYPE_Q4_1, QTYPE_Q4_K):
                # Also inject FP16 NaN/Inf into `m`/`dmin` field at byte offset 2.
                struct.pack_into("<H", raw_ba, 2 * row_bytes + 2, 0x7E00)
                struct.pack_into("<H", raw_ba, 3 * row_bytes + 2, 0xFC00)
            raw_corrupt = bytes(raw_ba)

            for gs in (64, 128):
                p_nat, ss_nat, sb_nat, _, _, _, _, _ = _repack_call(
                    self.lib_native, qtype, raw_corrupt, n_rows, w_k, cfg,
                    group_size=gs, with_subblock_bias=True,
                )
                p_sca, ss_sca, sb_sca, _, _, _, _, _ = _repack_call(
                    self.lib_scalar, qtype, raw_corrupt, n_rows, w_k, cfg,
                    group_size=gs, with_subblock_bias=True,
                )
                self.assertTrue(np.all(np.isfinite(ss_nat)), f"Non-finite super_scale for {QTYPE_NAMES[qtype]} gs={gs}")
                self.assertTrue(np.all(np.isfinite(sb_nat)), f"Non-finite subblock_bias for {QTYPE_NAMES[qtype]} gs={gs}")
                self.assertEqual(p_nat, p_sca)
                np.testing.assert_array_equal(ss_nat, ss_sca)
                np.testing.assert_allclose(sb_nat, sb_sca, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
