#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""P12b adapter RAW/LOGICAL tensor-view layout selection tests.

Covers the ORT ``KernelComputeV2`` and ExecuTorch ``BackendInterface`` framework
wrappers:
  * RAW INT8 NHWC-shaped framework tensors select ``LITENPU_IO_LAYOUT_RAW`` and
    pass through the runtime without staging/layout/quant conversions (0 staging
    passes, 0-ULP output), while genuinely logical NCHW INT8 and FP32 framework
    tensors keep ``LITENPU_IO_LAYOUT_LOGICAL`` with correct transpose/quant/dequant
    and 0-ULP output;
  * ET wrapper RAW INT8 output tensors stay RAW/direct, while logical FP32 outputs
    keep LOGICAL dequant+transpose; per-tensor selection is independent (mixed
    RAW INT8 input + FP32 logical output);
  * captured-view runtime analysis counters emitted by the runtime's own
    ``litenpu_session_analyze_io_view`` prove fewer layout/quant staging copies;
  * warm RAW/LOGICAL calls perform zero adapter/runtime heap allocations;
  * strict standalone C99/C++17 compilation with/without ExecuTorch headers.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import DType, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import get_driver_include_dir, get_driver_internal_include_dir
from test.harness.distributions import quantize_input_nchw_to_nhwc
from test.harness.models import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ADAPTERS_COMMON_DIR = _REPO_ROOT / "adapters" / "common"
_MOCK_URI = "mock://?features=0x3&onchip_kb=64"
_IN_C, _IN_H, _IN_W = 16, 2, 4
_OUT_C, _OUT_H, _OUT_W = 8, 2, 4
_IN_ELEMS = _IN_C * _IN_H * _IN_W
_OUT_ELEMS = _OUT_C * _OUT_H * _OUT_W


def _run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env if env is not None else get_tool_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _shot(work: Path, name: str, source: str) -> Path:
    path = work / name
    path.write_text(source, encoding="utf-8")
    return path


_VIEW_COUNTER_HELPER_C = r"""
#include "litenpu_types.h"
#include "litenpu_session.h"

struct adapter_view_counters {
    int ok;
    int is_contiguous;
    int needs_quant;
    int layout_xform;
    int elem_count;
    int elem_bytes;
};

int adapter_test_analyze_view(const void *info_p, const void *view_p,
                              struct adapter_view_counters *out)
{
    litenpu_session_view_info_t analysis;
    const char *err = NULL;
    int rc;

    if (info_p == NULL || view_p == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = litenpu_session_analyze_io_view(
        (const litenpu_io_info_t *)info_p,
        (const litenpu_tensor_view_t *)view_p,
        &analysis,
        &err);
    out->ok = (rc == LITENPU_OK) ? 1 : 0;
    out->is_contiguous = analysis.is_contiguous ? 1 : 0;
    out->needs_quant = analysis.needs_quant ? 1 : 0;
    out->layout_xform = (int)analysis.layout_xform;
    out->elem_count = (int)analysis.elem_count;
    out->elem_bytes = (int)analysis.elem_bytes;
    return rc;
}
"""


_ADAPTER_IO_HELPER_PROBE_C = r"""#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu.h"
#include "litenpu_adapter_io.h"

static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("FAIL line %d: %s\n", __LINE__, #cond);                   \
            g_fail = 1;                                                      \
        }                                                                    \
    } while (0)

static void init_info_4d(
    litenpu_io_info_t *info,
    uint8_t            dtype,
    uint8_t            layout,
    uint32_t           d0,
    uint32_t           d1,
    uint32_t           d2,
    uint32_t           d3,
    uint32_t           byte_size,
    uint32_t           row_stride_bytes,
    uint8_t            prepack_kind)
{
    memset(info, 0, sizeof(*info));
    info->dtype             = dtype;
    info->layout            = layout;
    info->ndim              = 4u;
    info->shape[0]          = d0;
    info->shape[1]          = d1;
    info->shape[2]          = d2;
    info->shape[3]          = d3;
    info->byte_size         = byte_size;
    info->row_stride_bytes  = row_stride_bytes;
    info->prepack_kind      = prepack_kind;
}

static void init_info_3d(
    litenpu_io_info_t *info,
    uint8_t            dtype,
    uint8_t            layout,
    uint32_t           d0,
    uint32_t           d1,
    uint32_t           d2,
    uint32_t           byte_size)
{
    memset(info, 0, sizeof(*info));
    info->dtype           = dtype;
    info->layout          = layout;
    info->ndim            = 3u;
    info->shape[0]        = d0;
    info->shape[1]        = d1;
    info->shape[2]        = d2;
    info->byte_size       = byte_size;
    info->prepack_kind    = (uint8_t)LITENPU_IO_PREPACK_NONE;
}

static void init_info_2d(
    litenpu_io_info_t *info,
    uint8_t            dtype,
    uint8_t            layout,
    uint32_t           d0,
    uint32_t           d1,
    uint32_t           byte_size)
{
    memset(info, 0, sizeof(*info));
    info->dtype           = dtype;
    info->layout          = layout;
    info->ndim            = 2u;
    info->shape[0]        = d0;
    info->shape[1]        = d1;
    info->byte_size       = byte_size;
    info->prepack_kind    = (uint8_t)LITENPU_IO_PREPACK_NONE;
}

static void test_dtype_and_uris(void)
{
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_INT8) == 1u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_UINT8) == 1u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_INT16) == 2u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_FP16) == 2u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_BF16) == 2u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_INT32) == 4u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_FP32) == 4u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_INT4) == 0u);
    CHECK(litenpu_adapter_dtype_elem_bytes((uint8_t)LITENPU_DTYPE_UINT4) == 0u);
    CHECK(litenpu_adapter_dtype_elem_bytes(0x00u) == 0u);
    CHECK(litenpu_adapter_dtype_elem_bytes(0xFFu) == 0u);

    CHECK(LITENPU_ADAPTER_HW_URI_COUNT == 2u);
    CHECK(litenpu_adapter_hw_uri_count() == 2u);
    CHECK(strcmp(litenpu_adapter_hw_uri(0u), "npu://") == 0);
    CHECK(strcmp(litenpu_adapter_hw_uri(1u), "baremetal://") == 0);
    CHECK(litenpu_adapter_hw_uri(2u) == NULL);
    CHECK(!litenpu_adapter_probe_uri_available(NULL));
    CHECK(!litenpu_adapter_probe_uri_available(""));
    CHECK(!litenpu_adapter_probe_uri_available("no-such-scheme://"));
    CHECK(litenpu_adapter_probe_uri_available("mock://?features=0x3&onchip_kb=64"));
}

static void test_io_raw_shape(void)
{
    litenpu_io_info_t info;
    int64_t raw[LITENPU_TENSOR_MAX_DIMS];

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 16u, 2u, 4u, 128u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    memset(raw, 0, sizeof(raw));
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    CHECK(raw[0] == 1 && raw[1] == 2 && raw[2] == 4 && raw[3] == 16);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 3u, raw));
    CHECK(!litenpu_adapter_io_raw_shape(NULL, 4u, raw));
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, NULL));

    info.row_stride_bytes = 16u;
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    info.row_stride_bytes = 15u;
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    info.row_stride_bytes = 0u;
    info.byte_size = 127u;
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    info.byte_size = 128u;
    info.dtype = 0x00u;
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_FP32, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 4u, 2u, 2u, 64u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    CHECK(raw[0] == 1 && raw[1] == 2 && raw[2] == 2 && raw[3] == 4);
    info.row_stride_bytes = 16u;
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    info.row_stride_bytes = 12u;
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));

    init_info_3d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCL,
                 1u, 16u, 4u, 64u);
    CHECK(litenpu_adapter_io_raw_shape(&info, 3u, raw));
    CHECK(raw[0] == 1 && raw[1] == 4 && raw[2] == 16);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));

    init_info_2d(&info, (uint8_t)LITENPU_DTYPE_UINT8, (uint8_t)LITENPU_IO_LAYOUT_RAW,
                 2u, 3u, 6u);
    CHECK(litenpu_adapter_io_raw_shape(&info, 2u, raw));
    CHECK(raw[0] == 2 && raw[1] == 3);

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_LOGICAL,
                 1u, 2u, 3u, 4u, 24u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 16u, 2u, 0u, 0u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 0x80000000u, 1u, 1u, 128u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 65536u, 65536u, 1u, 1u, 0u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0u, 0u,
                 (uint8_t)LITENPU_IO_PREPACK_NONE);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 3u, 2u, 2u, 12u, 4u, (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC);
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    CHECK(raw[0] == 1 && raw[1] == 2 && raw[2] == 2 && raw[3] == 3);
    info.row_stride_bytes = 2u;
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    info.row_stride_bytes = 3u;
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_UINT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 3u, 2u, 2u, 12u, 3u, (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC);
    CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_FP32, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 3u, 2u, 2u, 48u, 12u, (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 3u, 2u, 2u, 12u, 3u, 2u);
    CHECK(!litenpu_adapter_io_raw_shape(&info, 4u, raw));
}

static void test_contiguity_and_strides(void)
{
    int64_t shape3[3] = {2, 3, 4};
    int64_t dense3[3] = {12, 4, 1};
    int64_t zero3[3] = {0, 0, 0};
    int64_t bad3[3] = {12, 4, 2};
    int64_t neg3[3] = {12, 4, -1};
    int64_t shape_zero[3] = {0, 3, 4};
    int64_t shape2[2] = {2, 2};
    int64_t dense2_fp32[2] = {8, 4};
    int64_t bad2_fp32[2] = {8, 1};
    int64_t ov_shape[2] = {2, 4611686018427387904LL};
    int64_t ov_strides[2] = {0, 4};

    CHECK(litenpu_adapter_view_is_contiguous(3u, shape3, dense3, 1u));
    CHECK(litenpu_adapter_view_is_contiguous(3u, shape3, zero3, 1u));
    CHECK(litenpu_adapter_view_is_contiguous(3u, shape_zero, zero3, 1u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, shape_zero, dense3, 1u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, shape3, bad3, 1u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, shape3, neg3, 1u));
    CHECK(litenpu_adapter_view_is_contiguous(2u, shape2, dense2_fp32, 4u));
    CHECK(!litenpu_adapter_view_is_contiguous(2u, shape2, bad2_fp32, 4u));
    CHECK(!litenpu_adapter_view_is_contiguous(2u, ov_shape, ov_strides, 4u));
    CHECK(!litenpu_adapter_view_is_contiguous(0u, shape3, dense3, 1u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, shape3, dense3, 0u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, NULL, dense3, 1u));
    CHECK(!litenpu_adapter_view_is_contiguous(3u, shape3, NULL, 1u));

    {
        litenpu_io_info_t info;
        int64_t raw[LITENPU_TENSOR_MAX_DIMS];
        int64_t shape[4] = {1, 16, 2, 4};
        int64_t cl[4] = {128, 1, 64, 16};
        int64_t dense[4] = {128, 8, 4, 1};
        int64_t zeros[4] = {0, 0, 0, 0};
        int64_t mismatch[4] = {128, 1, 64, 15};
        int64_t singleton_zero[4] = {0, 1, 64, 16};

        init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                     1u, 16u, 2u, 4u, 128u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
        CHECK(litenpu_adapter_io_raw_shape(&info, 4u, raw));
        CHECK(litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, cl, 1u, raw));
        CHECK(litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, singleton_zero, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, dense, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, zeros, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, mismatch, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, cl, 0u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(NULL, 4u, shape, cl, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, NULL, cl, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, NULL, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 4u, shape, cl, 1u, NULL));
    }

    {
        litenpu_io_info_t info;
        int64_t raw[LITENPU_TENSOR_MAX_DIMS];
        int64_t shape[3] = {1, 16, 4};
        int64_t nlc[3] = {64, 1, 16};
        int64_t logical[3] = {64, 4, 1};

        init_info_3d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCL,
                     1u, 16u, 4u, 64u);
        CHECK(litenpu_adapter_io_raw_shape(&info, 3u, raw));
        CHECK(litenpu_adapter_strides_match_raw_physical(&info, 3u, shape, nlc, 1u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 3u, shape, logical, 1u, raw));
    }

    {
        litenpu_io_info_t info;
        int64_t raw[LITENPU_TENSOR_MAX_DIMS];
        int64_t shape[2] = {2, 3};
        int64_t dense[2] = {3, 1};

        init_info_2d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_RAW,
                     2u, 3u, 6u);
        CHECK(litenpu_adapter_io_raw_shape(&info, 2u, raw));
        CHECK(!litenpu_adapter_strides_match_raw_physical(&info, 2u, shape, dense, 1u, raw));
    }
}

static void test_select_view_layout(void)
{
    litenpu_io_info_t info;
    int64_t raw_out[LITENPU_TENSOR_MAX_DIMS];
    int64_t raw_shape[4] = {1, 2, 4, 16};
    int64_t logical_shape[4] = {1, 16, 2, 4};
    int64_t cl_strides[4] = {128, 1, 64, 16};
    int64_t cl_strides_fp32[4] = {512, 4, 256, 64};
    int64_t dense_strides[4] = {128, 8, 4, 1};
    int64_t raw_dense_strides[4] = {128, 64, 16, 1};
    int64_t raw_bad_strides[4] = {128, 64, 16, 2};
    int64_t zero_strides[4] = {0, 0, 0, 0};

    init_info_4d(&info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                 1u, 16u, 2u, 4u, 128u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);

    /* ORT path (byte_strides == NULL): dense contiguous tensor, no stride metadata. */
    memset(raw_out, 0, sizeof(raw_out));
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    CHECK(raw_out[0] == 1 && raw_out[1] == 2 && raw_out[2] == 4 && raw_out[3] == 16);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, NULL, NULL) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, logical_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_FP32, 4u, raw_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_FP32, 4u, logical_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT16, 4u, raw_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT4, 4u, raw_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              NULL, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, NULL, NULL, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);

    /* ET path (explicit byte strides): RAW remap for channels-last logical shape. */
    memset(raw_out, 0, sizeof(raw_out));
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, logical_shape, cl_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
    CHECK(raw_out[0] == 1 && raw_out[1] == 2 && raw_out[2] == 4 && raw_out[3] == 16);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, logical_shape, cl_strides, NULL) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_FP32, 4u, logical_shape, cl_strides_fp32, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, logical_shape, dense_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, logical_shape, raw_bad_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);

    /* ET explicit-stride RAW-shaped dense/zero-stride tensors select RAW_SAME. */
    memset(raw_out, 0, sizeof(raw_out));
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, raw_dense_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    CHECK(raw_out[0] == 1 && raw_out[1] == 2 && raw_out[2] == 4 && raw_out[3] == 16);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, raw_bad_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT8, 4u, raw_shape, zero_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    CHECK(litenpu_adapter_select_view_layout(
              &info, (uint8_t)LITENPU_DTYPE_INT4, 4u, raw_shape, raw_dense_strides, raw_out) ==
          LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);

    /* Symmetric NCHW shape: logical dense stays LOGICAL, channels-last remaps RAW. */
    {
        litenpu_io_info_t sym;
        int64_t sym_shape[4] = {1, 4, 4, 4};
        int64_t sym_logical_strides[4] = {64, 16, 4, 1};
        int64_t sym_cl_strides[4] = {64, 1, 16, 4};
        int64_t sym_cl_strides_fp32[4] = {256, 4, 64, 16};

        init_info_4d(&sym, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                     1u, 4u, 4u, 4u, 64u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
        CHECK(litenpu_adapter_select_view_layout(
                  &sym, (uint8_t)LITENPU_DTYPE_INT8, 4u, sym_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
        CHECK(litenpu_adapter_select_view_layout(
                  &sym, (uint8_t)LITENPU_DTYPE_INT8, 4u, sym_shape, sym_logical_strides, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
        CHECK(litenpu_adapter_select_view_layout(
                  &sym, (uint8_t)LITENPU_DTYPE_INT8, 4u, sym_shape, sym_cl_strides, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
        CHECK(litenpu_adapter_select_view_layout(
                  &sym, (uint8_t)LITENPU_DTYPE_FP32, 4u, sym_shape, sym_cl_strides_fp32, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
        CHECK(litenpu_adapter_select_view_layout(
                  &sym, (uint8_t)LITENPU_DTYPE_FP32, 4u, sym_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    }

    /* NCL channels-last explicit strides + FP32 logical bindings. */
    {
        litenpu_io_info_t ncl;
        int64_t ncl_shape[3] = {1, 16, 4};
        int64_t ncl_cl[3] = {64, 1, 16};
        int64_t ncl_logical[3] = {64, 4, 1};
        int64_t ncl_dense_raw[3] = {64, 16, 1};
        int64_t ncl_raw_shape[3] = {1, 4, 16};

        init_info_3d(&ncl, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCL,
                     1u, 16u, 4u, 64u);
        CHECK(litenpu_adapter_select_view_layout(
                  &ncl, (uint8_t)LITENPU_DTYPE_INT8, 3u, ncl_shape, ncl_cl, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
        CHECK(raw_out[0] == 1 && raw_out[1] == 4 && raw_out[2] == 16);
        CHECK(litenpu_adapter_select_view_layout(
                  &ncl, (uint8_t)LITENPU_DTYPE_INT8, 3u, ncl_shape, ncl_logical, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
        CHECK(litenpu_adapter_select_view_layout(
                  &ncl, (uint8_t)LITENPU_DTYPE_INT8, 3u, ncl_raw_shape, ncl_dense_raw, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
    }

    /* FP32 binding metadata: raw-shaped FP32 selects RAW_SAME, logical selects LOGICAL. */
    {
        litenpu_io_info_t fpinfo;
        int64_t fp_raw[4] = {1, 2, 2, 4};
        int64_t fp_logical[4] = {1, 4, 2, 2};
        int64_t fp_cl[4] = {64, 4, 32, 16};
        int64_t fp_dense[4] = {64, 16, 8, 4};

        init_info_4d(&fpinfo, (uint8_t)LITENPU_DTYPE_FP32, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                     1u, 4u, 2u, 2u, 64u, 0u, (uint8_t)LITENPU_IO_PREPACK_NONE);
        CHECK(litenpu_adapter_select_view_layout(
                  &fpinfo, (uint8_t)LITENPU_DTYPE_FP32, 4u, fp_raw, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
        CHECK(raw_out[0] == 1 && raw_out[1] == 2 && raw_out[2] == 2 && raw_out[3] == 4);
        CHECK(litenpu_adapter_select_view_layout(
                  &fpinfo, (uint8_t)LITENPU_DTYPE_FP32, 4u, fp_logical, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
        CHECK(litenpu_adapter_select_view_layout(
                  &fpinfo, (uint8_t)LITENPU_DTYPE_FP32, 4u, fp_logical, fp_cl, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_REMAP);
        CHECK(litenpu_adapter_select_view_layout(
                  &fpinfo, (uint8_t)LITENPU_DTYPE_FP32, 4u, fp_logical, fp_dense, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    }

    /* RAW binding layout and CH_PAD_NHWC prepack metadata flow through shared validation. */
    {
        litenpu_io_info_t raw_info;
        litenpu_io_info_t prep;
        int64_t raw2_shape[2] = {2, 3};
        int64_t raw2_dense[2] = {3, 1};
        int64_t prep_raw_shape[4] = {1, 2, 2, 3};
        int64_t prep_logical_shape[4] = {1, 3, 2, 2};

        init_info_2d(&raw_info, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_RAW,
                     2u, 3u, 6u);
        CHECK(litenpu_adapter_select_view_layout(
                  &raw_info, (uint8_t)LITENPU_DTYPE_INT8, 2u, raw2_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
        CHECK(litenpu_adapter_select_view_layout(
                  &raw_info, (uint8_t)LITENPU_DTYPE_INT8, 2u, raw2_shape, raw2_dense, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
        CHECK(litenpu_adapter_select_view_layout(
                  &raw_info, (uint8_t)LITENPU_DTYPE_INT8, 2u, raw2_shape, zero_strides, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
        CHECK(litenpu_adapter_select_view_layout(
                  &raw_info, (uint8_t)LITENPU_DTYPE_INT8, 2u, raw2_shape,
                  raw_bad_strides, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);

        init_info_4d(&prep, (uint8_t)LITENPU_DTYPE_INT8, (uint8_t)LITENPU_IO_LAYOUT_NCHW,
                     1u, 3u, 2u, 2u, 12u, 4u, (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC);
        CHECK(litenpu_adapter_select_view_layout(
                  &prep, (uint8_t)LITENPU_DTYPE_INT8, 4u, prep_raw_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_RAW_SAME);
        CHECK(raw_out[0] == 1 && raw_out[1] == 2 && raw_out[2] == 2 && raw_out[3] == 3);
        CHECK(litenpu_adapter_select_view_layout(
                  &prep, (uint8_t)LITENPU_DTYPE_INT8, 4u, prep_logical_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);

        prep.row_stride_bytes = 2u;
        CHECK(litenpu_adapter_select_view_layout(
                  &prep, (uint8_t)LITENPU_DTYPE_INT8, 4u, prep_raw_shape, NULL, raw_out) ==
              LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL);
    }
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    test_dtype_and_uris();
    test_io_raw_shape();
    test_contiguity_and_strides();
    test_select_view_layout();

    if (g_fail != 0) {
        return 1;
    }
    printf("PASS ADAPTER_IO_HELPER_SHARED\n");
    return 0;
}
"""

_ORT_LAYOUT_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_ort_custom_op.h"

#define PROBE_URI "mock://?features=0x3&onchip_kb=64"
#define PROBE_IN_ELEMS 128u
#define PROBE_OUT_ELEMS 64u

struct adapter_view_counters {
    int ok;
    int is_contiguous;
    int needs_quant;
    int layout_xform;
    int elem_count;
    int elem_bytes;
};

int adapter_test_analyze_view(const void *info_p, const void *view_p,
                              struct adapter_view_counters *out);

struct OrtStatus {
    OrtErrorCode code;
    char msg[256];
};
struct OrtTensorTypeAndShapeInfo {
    ONNXTensorElementDataType dtype;
    size_t ndim;
    int64_t dims[4];
};
struct OrtValue {
    struct OrtTensorTypeAndShapeInfo tsi;
    void *data;
};
struct OrtKernelInfo {
    const uint8_t *pkg;
    size_t pkg_len;
};
struct OrtKernelContext {
    size_t num_in;
    size_t num_out;
    struct OrtValue *in_vals[1];
    struct OrtValue *out_vals[1];
    ONNXTensorElementDataType out_dtype;
};

static litenpu_io_info_t g_in_info;
static litenpu_io_info_t g_out_info;
static litenpu_tensor_view_t g_last_in;
static litenpu_tensor_view_t g_last_out;
static uint32_t g_ctx_calls = 0u;

extern int __real_litenpu_context_run(
    litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t,
    litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *);

int __wrap_litenpu_context_run(
    litenpu_context_t *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_run_stats_t *stats)
{
    if (num_in > 0u && inputs != NULL) {
        g_last_in = inputs[0];
    }
    if (num_out > 0u && outputs != NULL) {
        g_last_out = outputs[0];
    }
    g_ctx_calls += 1u;
    return __real_litenpu_context_run(ctx, inputs, num_in, outputs, num_out, stats);
}

static int    g_alloc_on = 0;
static size_t g_malloc_calls = 0u;
static size_t g_calloc_calls = 0u;
static size_t g_realloc_calls = 0u;
static size_t g_pm_calls = 0u;

extern void *__real_malloc(size_t size);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void *__real_realloc(void *ptr, size_t size);
extern int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);

void *__wrap_malloc(size_t size)
{
    if (g_alloc_on) g_malloc_calls += 1u;
    return __real_malloc(size);
}
void *__wrap_calloc(size_t nmemb, size_t size)
{
    if (g_alloc_on) g_calloc_calls += 1u;
    return __real_calloc(nmemb, size);
}
void *__wrap_realloc(void *ptr, size_t size)
{
    if (g_alloc_on) g_realloc_calls += 1u;
    return __real_realloc(ptr, size);
}
int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    if (g_alloc_on) g_pm_calls += 1u;
    return __real_posix_memalign(memptr, alignment, size);
}

static void alloc_count_reset(void)
{
    g_malloc_calls = 0u;
    g_calloc_calls = 0u;
    g_realloc_calls = 0u;
    g_pm_calls = 0u;
}

static uint8_t *read_file(const char *path, size_t expected)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    rewind(fp);
    if (sz <= 0 || (size_t)sz != expected) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    return buf;
}

static OrtStatus *ORT_API_CALL f_create_status(OrtErrorCode code, const char *msg)
{
    OrtStatus *s = (OrtStatus *)calloc(1u, sizeof(*s));
    if (s != NULL) {
        s->code = code;
        snprintf(s->msg, sizeof(s->msg), "%s", msg != NULL ? msg : "");
    }
    return s;
}
static OrtErrorCode ORT_API_CALL f_err_code(const OrtStatus *s) { return s != NULL ? s->code : ORT_OK; }
static const char *ORT_API_CALL f_err_msg(const OrtStatus *s) { return s != NULL ? s->msg : ""; }
static void ORT_API_CALL f_rel_status(OrtStatus *s) { free(s); }

static OrtStatus *ORT_API_CALL f_attr_string(
    const OrtKernelInfo *info, const char *name, char *out, size_t *sz)
{
    const char *src = NULL;
    size_t n;
    if (strcmp(name, "device_uri") == 0) {
        src = PROBE_URI;
        n = strlen(src) + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, src, n);
        *sz = n;
        return NULL;
    }
    if (strcmp(name, "fallback_policy") == 0) {
        src = "disabled";
        n = strlen(src) + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, src, n);
        *sz = n;
        return NULL;
    }
    if (strcmp(name, "litenpu_pkg_blob") == 0) {
        n = info->pkg_len + 1u;
        if (out == NULL) { *sz = n; return NULL; }
        memcpy(out, info->pkg, info->pkg_len);
        out[info->pkg_len] = '\0';
        *sz = n;
        return NULL;
    }
    return f_create_status(ORT_FAIL, "missing attr");
}

static OrtStatus *ORT_API_CALL f_get_tsi(const OrtValue *v, OrtTensorTypeAndShapeInfo **out)
{
    *out = (OrtTensorTypeAndShapeInfo *)(void *)&v->tsi;
    return NULL;
}
static void ORT_API_CALL f_rel_tsi(OrtTensorTypeAndShapeInfo *t) { (void)t; }
static OrtStatus *ORT_API_CALL f_get_et(const OrtTensorTypeAndShapeInfo *t, ONNXTensorElementDataType *out)
{
    *out = t->dtype;
    return NULL;
}
static OrtStatus *ORT_API_CALL f_get_dc(const OrtTensorTypeAndShapeInfo *t, size_t *out)
{
    *out = t->ndim;
    return NULL;
}
static OrtStatus *ORT_API_CALL f_get_dims(const OrtTensorTypeAndShapeInfo *t, int64_t *dims, size_t ndim)
{
    size_t i;
    for (i = 0u; i < ndim && i < 4u; ++i) dims[i] = t->dims[i];
    return NULL;
}
static OrtStatus *ORT_API_CALL f_get_count(const OrtTensorTypeAndShapeInfo *t, size_t *out)
{
    size_t i, total = 1u;
    for (i = 0u; i < t->ndim && i < 4u; ++i) total *= (size_t)t->dims[i];
    *out = total;
    return NULL;
}
static OrtStatus *ORT_API_CALL f_get_data(OrtValue *v, void **out)
{
    *out = v->data;
    return NULL;
}
static OrtStatus *ORT_API_CALL f_in_count(const OrtKernelContext *c, size_t *out) { *out = c->num_in; return NULL; }
static OrtStatus *ORT_API_CALL f_out_count(const OrtKernelContext *c, size_t *out) { *out = c->num_out; return NULL; }
static OrtStatus *ORT_API_CALL f_get_in(const OrtKernelContext *c, size_t i, const OrtValue **out)
{
    if (i >= c->num_in) return f_create_status(ORT_INVALID_ARGUMENT, "bad input");
    *out = c->in_vals[i];
    return NULL;
}
static OrtStatus *ORT_API_CALL f_get_out(
    OrtKernelContext *c, size_t i, const int64_t *dims, size_t ndim, OrtValue **out)
{
    OrtValue *v;
    size_t d;
    if (i >= c->num_out) return f_create_status(ORT_INVALID_ARGUMENT, "bad output");
    v = c->out_vals[i];
    v->tsi.dtype = c->out_dtype;
    v->tsi.ndim = ndim;
    for (d = 0u; d < ndim && d < 4u; ++d) v->tsi.dims[d] = dims[d];
    *out = v;
    return NULL;
}

static const OrtApi g_fake_api = {
    .CreateStatus                  = f_create_status,
    .GetErrorCode                  = f_err_code,
    .GetErrorMessage               = f_err_msg,
    .ReleaseStatus                 = f_rel_status,
    .GetTensorMutableData          = f_get_data,
    .GetTensorElementType          = f_get_et,
    .GetDimensionsCount            = f_get_dc,
    .GetDimensions                 = f_get_dims,
    .GetTensorShapeElementCount    = f_get_count,
    .GetTensorTypeAndShape         = f_get_tsi,
    .KernelInfoGetAttribute_string = f_attr_string,
    .KernelContext_GetInputCount   = f_in_count,
    .KernelContext_GetOutputCount  = f_out_count,
    .KernelContext_GetInput        = f_get_in,
    .KernelContext_GetOutput       = f_get_out,
    .ReleaseTensorTypeAndShapeInfo = f_rel_tsi,
};

static int load_public_io_infos(const uint8_t *pkg, size_t pkg_len)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t cfg;
    int rc;

    litenpu_model_cfg_init_default(&cfg);
    cfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_open_uri(PROBE_URI, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) return rc != LITENPU_OK ? rc : LITENPU_ERR_NOT_FOUND;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &cfg, &model);
    if (rc == LITENPU_OK && model != NULL) {
        rc = litenpu_model_get_input_info(model, 0u, &g_in_info);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_get_output_info(model, 0u, &g_out_info);
        }
    }
    if (model != NULL) litenpu_model_destroy(model);
    litenpu_close(dev);
    return rc;
}

static int print_view_counters(const char *tag)
{
    struct adapter_view_counters ci, co;
    int rci, rco;
    int in_staging, out_staging;
    memset(&ci, 0, sizeof(ci));
    memset(&co, 0, sizeof(co));
    rci = adapter_test_analyze_view(&g_in_info, &g_last_in, &ci);
    rco = adapter_test_analyze_view(&g_out_info, &g_last_out, &co);
    in_staging = (!ci.is_contiguous || ci.needs_quant || ci.layout_xform != 0) ? 1 : 0;
    out_staging = (!co.is_contiguous || co.needs_quant || co.layout_xform != 0) ? 1 : 0;
    (void)in_staging;
    (void)out_staging;
    printf("COUNTERS %s in_layout=%u out_layout=%u in_xform=%d out_xform=%d "
           "in_quant=%d out_quant=%d in_staging=%d out_staging=%d calls=%u\n",
           tag,
           (unsigned)g_last_in.layout, (unsigned)g_last_out.layout,
           ci.layout_xform, co.layout_xform,
           ci.needs_quant, co.needs_quant,
           in_staging, out_staging,
           (unsigned)g_ctx_calls);
    return (rci == LITENPU_OK && rco == LITENPU_OK && ci.ok && co.ok) ? 0 : 1;
}

int main(int argc, char **argv)
{
    uint8_t *pkg = NULL, *in_raw = NULL, *in_nchw = NULL, *in_fp = NULL;
    uint8_t *ref_nchw = NULL, *ref_fp = NULL;
    size_t pkg_len = 0u;
    const OrtCustomOp *op = NULL;
    void *kernel = NULL;
    OrtStatus *st = NULL;
    struct OrtKernelInfo kinfo;
    struct OrtKernelContext kctx;
    struct OrtValue in_val, out_val;
    uint8_t out_i8[PROBE_OUT_ELEMS];
    float out_fp[PROBE_OUT_ELEMS];
    int rc = 1;
    int i;

    if (argc != 7) {
        fprintf(stderr, "usage: %s pkg in_raw in_nchw ref_nchw in_fp ref_fp\n", argv[0]);
        return 2;
    }
    {
        FILE *fp = fopen(argv[1], "rb");
        long sz;
        if (fp == NULL) return 3;
        if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return 3; }
        sz = ftell(fp);
        rewind(fp);
        if (sz <= 0) { fclose(fp); return 3; }
        pkg_len = (size_t)sz;
        pkg = (uint8_t *)malloc(pkg_len);
        if (pkg == NULL || fread(pkg, 1u, pkg_len, fp) != pkg_len) { fclose(fp); return 3; }
        fclose(fp);
    }
    in_raw = read_file(argv[2], PROBE_IN_ELEMS);
    in_nchw = read_file(argv[3], PROBE_IN_ELEMS);
    ref_nchw = read_file(argv[4], PROBE_OUT_ELEMS);
    in_fp = read_file(argv[5], PROBE_IN_ELEMS * 4u);
    ref_fp = read_file(argv[6], PROBE_OUT_ELEMS * 4u);
    if (!in_raw || !in_nchw || !ref_nchw || !in_fp || !ref_fp) goto done;

    if (load_public_io_infos(pkg, pkg_len) != LITENPU_OK) goto done;
    if (g_in_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
        g_out_info.layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW) {
        fprintf(stderr, "FAIL: expected NCHW package IO metadata\n");
        goto done;
    }

    op = litenpu_ort_get_custom_op_descriptor();
    if (op == NULL || op->CreateKernelV2 == NULL || op->KernelComputeV2 == NULL) goto done;

    memset(&kinfo, 0, sizeof(kinfo));
    kinfo.pkg = pkg;
    kinfo.pkg_len = pkg_len;
    st = op->CreateKernelV2(op, &g_fake_api, &kinfo, &kernel);
    if (st != NULL || kernel == NULL) {
        fprintf(stderr, "FAIL: CreateKernelV2\n");
        if (st != NULL) f_rel_status(st);
        goto done;
    }

    /* 1. RAW INT8 NHWC-shaped input -> RAW view; logical INT8 output -> LOGICAL view. */
    memset(&kctx, 0, sizeof(kctx));
    memset(&in_val, 0, sizeof(in_val));
    memset(&out_val, 0, sizeof(out_val));
    memset(out_i8, 0, sizeof(out_i8));
    kctx.num_in = 1u;
    kctx.num_out = 1u;
    kctx.out_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    kctx.in_vals[0] = &in_val;
    kctx.out_vals[0] = &out_val;
    in_val.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    in_val.tsi.ndim = 4u;
    in_val.tsi.dims[0] = 1;
    in_val.tsi.dims[1] = 2;
    in_val.tsi.dims[2] = 4;
    in_val.tsi.dims[3] = 16;
    in_val.data = in_raw;
    out_val.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    out_val.tsi.ndim = 0u;
    out_val.data = out_i8;
    g_ctx_calls = 0u;
    st = op->KernelComputeV2(kernel, &kctx);
    if (st != NULL) {
        fprintf(stderr, "FAIL: RAW INT8 input compute: %s\n", f_err_msg(st));
        f_rel_status(st);
        goto done;
    }
    if (memcmp(out_i8, ref_nchw, PROBE_OUT_ELEMS) != 0) {
        fprintf(stderr, "FAIL: RAW input logical output not 0-ULP\n");
        goto done;
    }
    if (g_last_in.layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        g_last_out.layout != (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        fprintf(stderr, "FAIL: RAW input layout selection in=%u out=%u\n",
                (unsigned)g_last_in.layout, (unsigned)g_last_out.layout);
        goto done;
    }
    if (print_view_counters("RAW_IN_LOGICAL_OUT") != 0) goto done;

    /* Warm steady loop: no adapter/runtime per-call heap allocation on RAW input path. */
    alloc_count_reset();
    g_alloc_on = 1;
    for (i = 0; i < 8; ++i) {
        st = op->KernelComputeV2(kernel, &kctx);
        if (st != NULL) { f_rel_status(st); g_alloc_on = 0; goto done; }
    }
    g_alloc_on = 0;
    printf("ALLOC RAW_IN_LOGICAL_OUT malloc=%zu calloc=%zu realloc=%zu pm=%zu\n",
           g_malloc_calls, g_calloc_calls, g_realloc_calls, g_pm_calls);

    /* 2. Logical INT8 NCHW input/output must keep LOGICAL layout (no silent RAW relabel). */
    memset(&kctx, 0, sizeof(kctx));
    memset(&in_val, 0, sizeof(in_val));
    memset(&out_val, 0, sizeof(out_val));
    memset(out_i8, 0, sizeof(out_i8));
    kctx.num_in = 1u;
    kctx.num_out = 1u;
    kctx.out_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    kctx.in_vals[0] = &in_val;
    kctx.out_vals[0] = &out_val;
    in_val.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    in_val.tsi.ndim = 4u;
    in_val.tsi.dims[0] = 1;
    in_val.tsi.dims[1] = 16;
    in_val.tsi.dims[2] = 2;
    in_val.tsi.dims[3] = 4;
    in_val.data = in_nchw;
    out_val.data = out_i8;
    g_ctx_calls = 0u;
    st = op->KernelComputeV2(kernel, &kctx);
    if (st != NULL) {
        fprintf(stderr, "FAIL: logical INT8 compute: %s\n", f_err_msg(st));
        f_rel_status(st);
        goto done;
    }
    if (memcmp(out_i8, ref_nchw, PROBE_OUT_ELEMS) != 0) {
        fprintf(stderr, "FAIL: logical INT8 0-ULP mismatch\n");
        goto done;
    }
    if (g_last_in.layout != (uint8_t)LITENPU_IO_LAYOUT_LOGICAL ||
        g_last_out.layout != (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        fprintf(stderr, "FAIL: logical INT8 layout selection in=%u out=%u\n",
                (unsigned)g_last_in.layout, (unsigned)g_last_out.layout);
        goto done;
    }
    if (print_view_counters("LOGICAL_IN_LOGICAL_OUT_INT8") != 0) goto done;

    /* 3. FP32 LOGICAL NCHW input/output: quant/dequant + layout transform, 0-ULP. */
    memset(&kctx, 0, sizeof(kctx));
    memset(&in_val, 0, sizeof(in_val));
    memset(&out_val, 0, sizeof(out_val));
    memset(out_fp, 0, sizeof(out_fp));
    kctx.num_in = 1u;
    kctx.num_out = 1u;
    kctx.out_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    kctx.in_vals[0] = &in_val;
    kctx.out_vals[0] = &out_val;
    in_val.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    in_val.tsi.ndim = 4u;
    in_val.tsi.dims[0] = 1;
    in_val.tsi.dims[1] = 16;
    in_val.tsi.dims[2] = 2;
    in_val.tsi.dims[3] = 4;
    in_val.data = in_fp;
    out_val.tsi.dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    out_val.data = out_fp;
    g_ctx_calls = 0u;
    st = op->KernelComputeV2(kernel, &kctx);
    if (st != NULL) {
        fprintf(stderr, "FAIL: FP32 logical compute: %s\n", f_err_msg(st));
        f_rel_status(st);
        goto done;
    }
    if (memcmp(out_fp, ref_fp, PROBE_OUT_ELEMS * 4u) != 0) {
        fprintf(stderr, "FAIL: FP32 logical 0-ULP mismatch\n");
        goto done;
    }
    if (g_last_in.layout != (uint8_t)LITENPU_IO_LAYOUT_LOGICAL ||
        g_last_out.layout != (uint8_t)LITENPU_IO_LAYOUT_LOGICAL ||
        g_last_in.dtype != (uint8_t)LITENPU_DTYPE_FP32 ||
        g_last_out.dtype != (uint8_t)LITENPU_DTYPE_FP32) {
        fprintf(stderr, "FAIL: FP32 logical layout selection in=%u out=%u\n",
                (unsigned)g_last_in.layout, (unsigned)g_last_out.layout);
        goto done;
    }
    if (print_view_counters("FP32_LOGICAL_IN_OUT") != 0) goto done;

    /* Warm steady loop for FP32 LOGICAL path must also be allocation-free. */
    alloc_count_reset();
    g_alloc_on = 1;
    for (i = 0; i < 8; ++i) {
        st = op->KernelComputeV2(kernel, &kctx);
        if (st != NULL) { f_rel_status(st); g_alloc_on = 0; goto done; }
    }
    g_alloc_on = 0;
    printf("ALLOC FP32_LOGICAL_IN_OUT malloc=%zu calloc=%zu realloc=%zu pm=%zu\n",
           g_malloc_calls, g_calloc_calls, g_realloc_calls, g_pm_calls);

    rc = 0;
done:
    if (kernel != NULL && op != NULL && op->KernelDestroy != NULL) op->KernelDestroy(kernel);
    free(pkg);
    free(in_raw);
    free(in_nchw);
    free(ref_nchw);
    free(in_fp);
    free(ref_fp);
    if (rc == 0) {
        printf("PASS ORT_ADAPTER_RAW_LOGICAL_LAYOUT\n");
    }
    return rc;
}
"""


_ET_WRAPPER_PROBE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <vector>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>
#include "litenpu_et_backend.h"

#define PROBE_URI "mock://?features=0x3&onchip_kb=64"
#define PROBE_IN_ELEMS 128u
#define PROBE_OUT_ELEMS 64u

extern "C" {
struct adapter_view_counters {
    int ok;
    int is_contiguous;
    int needs_quant;
    int layout_xform;
    int elem_count;
    int elem_bytes;
};
int adapter_test_analyze_view(const void *info_p, const void *view_p,
                              struct adapter_view_counters *out);
int __real_litenpu_context_run(
    litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t,
    litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *);
}

static litenpu_io_info_t g_in_info;
static litenpu_io_info_t g_out_info;
static litenpu_tensor_view_t g_last_in;
static litenpu_tensor_view_t g_last_out;
static uint32_t g_ctx_calls = 0u;

extern "C" int __wrap_litenpu_context_run(
    litenpu_context_t *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_run_stats_t *stats)
{
    if (num_in > 0u && inputs != nullptr) g_last_in = inputs[0];
    if (num_out > 0u && outputs != nullptr) g_last_out = outputs[0];
    g_ctx_calls += 1u;
    return __real_litenpu_context_run(ctx, inputs, num_in, outputs, num_out, stats);
}

static int    g_alloc_on = 0;
static size_t g_new_count = 0u;
static size_t g_new_bytes = 0u;
static size_t g_heap_count = 0u;
static size_t g_heap_bytes = 0u;
static size_t g_pm_count = 0u;

extern "C" void *__real_malloc(size_t size);
extern "C" void *__real_calloc(size_t nmemb, size_t size);
extern "C" void *__real_realloc(void *ptr, size_t size);
extern "C" int   __real_posix_memalign(void **memptr, size_t alignment, size_t size);

static void record_new(size_t size)
{
    if (!g_alloc_on) return;
    g_new_count += 1u;
    g_new_bytes += size;
}
static void record_heap(size_t size)
{
    if (!g_alloc_on) return;
    g_heap_count += 1u;
    g_heap_bytes += size;
}
void *operator new(std::size_t n)
{
    record_new(n);
    void *p = __real_malloc(n == 0u ? 1u : n);
    if (p == nullptr) std::abort();
    return p;
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

extern "C" void *__wrap_malloc(size_t size) { record_heap(size); return __real_malloc(size); }
extern "C" void *__wrap_calloc(size_t nmemb, size_t size)
{
    record_heap(nmemb * size);
    return __real_calloc(nmemb, size);
}
extern "C" void *__wrap_realloc(void *ptr, size_t size) { record_heap(size); return __real_realloc(ptr, size); }
extern "C" int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    if (g_alloc_on) g_pm_count += 1u;
    return __real_posix_memalign(memptr, alignment, size);
}

static void alloc_count_reset()
{
    g_new_count = 0u;
    g_new_bytes = 0u;
    g_heap_count = 0u;
    g_heap_bytes = 0u;
    g_pm_count = 0u;
}

static bool read_file(const char *path, size_t expected, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs || out == nullptr) return false;
    const auto end = ifs.tellg();
    if (end <= 0 || static_cast<size_t>(end) != expected) return false;
    out->resize(expected);
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(expected));
    return static_cast<bool>(ifs) || ifs.eof();
}

static bool load_public_io_infos(const std::vector<uint8_t> &pkg)
{
    litenpu_device_t *dev = nullptr;
    litenpu_model_t *model = nullptr;
    litenpu_model_cfg_t cfg;
    int rc;

    litenpu_model_cfg_init_default(&cfg);
    cfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_open_uri(PROBE_URI, nullptr, &dev);
    if (rc != LITENPU_OK || dev == nullptr) return false;
    rc = litenpu_model_load_buffer(dev, pkg.data(), pkg.size(), &cfg, &model);
    if (rc == LITENPU_OK && model != nullptr) {
        rc = litenpu_model_get_input_info(model, 0u, &g_in_info);
        if (rc == LITENPU_OK) rc = litenpu_model_get_output_info(model, 0u, &g_out_info);
    }
    if (model != nullptr) litenpu_model_destroy(model);
    litenpu_close(dev);
    return rc == LITENPU_OK;
}

static int print_view_counters(const char *tag)
{
    adapter_view_counters ci{};
    adapter_view_counters co{};
    const int rci = adapter_test_analyze_view(&g_in_info, &g_last_in, &ci);
    const int rco = adapter_test_analyze_view(&g_out_info, &g_last_out, &co);
    const int in_staging = (!ci.is_contiguous || ci.needs_quant || ci.layout_xform != 0) ? 1 : 0;
    const int out_staging = (!co.is_contiguous || co.needs_quant || co.layout_xform != 0) ? 1 : 0;
    std::printf("COUNTERS %s in_layout=%u out_layout=%u in_xform=%d out_xform=%d "
                "in_quant=%d out_quant=%d in_staging=%d out_staging=%d calls=%u\n",
                tag,
                static_cast<unsigned>(g_last_in.layout),
                static_cast<unsigned>(g_last_out.layout),
                ci.layout_xform, co.layout_xform,
                ci.needs_quant, co.needs_quant,
                in_staging, out_staging,
                static_cast<unsigned>(g_ctx_calls));
    return (rci == LITENPU_OK && rco == LITENPU_OK && ci.ok && co.ok) ? 0 : 1;
}

struct EtTensorHolder {
    std::vector<executorch::aten::TensorImpl::SizesType> sizes;
    std::vector<executorch::aten::TensorImpl::DimOrderType> order;
    std::vector<executorch::aten::TensorImpl::StridesType> strides;
    std::unique_ptr<executorch::aten::TensorImpl> impl;
    std::unique_ptr<executorch::aten::Tensor> tensor;
    std::unique_ptr<executorch::runtime::EValue> eval;
};

static void make_tensor(
    EtTensorHolder &h,
    executorch::aten::ScalarType dtype,
    const std::vector<executorch::aten::TensorImpl::SizesType> &sizes,
    const std::vector<executorch::aten::TensorImpl::StridesType> &strides,
    void *data)
{
    h.sizes = sizes;
    h.order.resize(sizes.size());
    for (size_t i = 0u; i < sizes.size(); ++i) h.order[i] = static_cast<executorch::aten::TensorImpl::DimOrderType>(i);
    h.strides = strides;
    h.impl.reset(new executorch::aten::TensorImpl(
        dtype, static_cast<ssize_t>(sizes.size()), h.sizes.data(), data,
        h.order.data(), h.strides.data()));
    h.tensor.reset(new executorch::aten::Tensor(h.impl.get()));
    h.eval.reset(new executorch::runtime::EValue(*h.tensor));
}

int main(int argc, char **argv)
{
    if (argc != 8) {
        std::fprintf(stderr, "usage: %s pkg in_raw in_nchw ref_raw ref_nchw in_fp ref_fp\n", argv[0]);
        return 2;
    }
    executorch::runtime::runtime_init();

    std::vector<uint8_t> pkg, in_raw, in_nchw, ref_raw, ref_nchw, in_fp, ref_fp;
    {
        std::ifstream ifs(argv[1], std::ios::binary | std::ios::ate);
        if (!ifs) return 3;
        const auto end = ifs.tellg();
        if (end <= 0) return 3;
        pkg.resize(static_cast<size_t>(end));
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char *>(pkg.data()), static_cast<std::streamsize>(pkg.size()));
        if (!ifs) return 3;
    }
    if (!read_file(argv[2], PROBE_IN_ELEMS, &in_raw) ||
        !read_file(argv[3], PROBE_IN_ELEMS, &in_nchw) ||
        !read_file(argv[4], PROBE_OUT_ELEMS, &ref_raw) ||
        !read_file(argv[5], PROBE_OUT_ELEMS, &ref_nchw) ||
        !read_file(argv[6], PROBE_IN_ELEMS * 4u, &in_fp) ||
        !read_file(argv[7], PROBE_OUT_ELEMS * 4u, &ref_fp)) {
        return 4;
    }
    if (!load_public_io_infos(pkg)) return 5;
    if (g_in_info.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCHW) ||
        g_out_info.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCHW)) {
        std::fprintf(stderr, "FAIL: expected NCHW package IO metadata\n");
        return 6;
    }

    uint8_t arena[4096];
    executorch::runtime::MemoryAllocator alloc(sizeof(arena), arena);
    executorch::runtime::BackendInitContext init_ctx(&alloc);
    auto free_cb = [](void *ctx, void *data, size_t) {
        if (data != nullptr) std::memset(data, 0x55u, 16u);
        auto *vec = static_cast<std::vector<uint8_t> *>(ctx);
        if (vec != nullptr) vec->clear();
    };
    executorch::runtime::FreeableBuffer fb(pkg.data(), pkg.size(), free_cb, &pkg);
    const char *uri = PROBE_URI;
    const char *pol = "disabled";
    executorch::runtime::CompileSpec specs[2] = {
        {"device_uri", {const_cast<char *>(uri), std::strlen(uri)}},
        {"fallback_policy", {const_cast<char *>(pol), std::strlen(pol)}},
    };
    litenpu::executorch::LiteNPUETBackend et_be;
    auto res = et_be.init(init_ctx, &fb, {specs, 2});
    if (!res.ok()) {
        std::fprintf(stderr, "FAIL: ET wrapper init\n");
        return 7;
    }
    executorch::runtime::BackendExecutionContext exec_ctx;

    using executorch::aten::ScalarType;

    /* 1. RAW INT8 NHWC input/output: both views RAW, zero staging/quant/layout copies. */
    {
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(PROBE_OUT_ELEMS, 0u);
        make_tensor(in_h, ScalarType::Char, {1, 2, 4, 16}, {128, 64, 16, 1}, in_raw.data());
        make_tensor(out_h, ScalarType::Char, {1, 2, 4, 8}, {64, 32, 8, 1}, out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        g_ctx_calls = 0u;
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok) {
            std::fprintf(stderr, "FAIL: ET RAW path rc=%d\n", static_cast<int>(rc));
            et_be.destroy(res.get());
            return 8;
        }
        if (std::memcmp(out_buf.data(), ref_raw.data(), PROBE_OUT_ELEMS) != 0) {
            std::fprintf(stderr, "FAIL: ET RAW output 0-ULP mismatch\n");
            et_be.destroy(res.get());
            return 9;
        }
        if (g_last_in.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW) ||
            g_last_out.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW)) {
            std::fprintf(stderr, "FAIL: ET RAW layout selection in=%u out=%u\n",
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            et_be.destroy(res.get());
            return 10;
        }
        if (print_view_counters("ET_RAW_IN_OUT") != 0) {
            et_be.destroy(res.get());
            return 11;
        }
        alloc_count_reset();
        g_alloc_on = 1;
        for (int it = 0; it < 8; ++it) {
            const auto r = et_be.execute(exec_ctx, res.get(), {args, 2u});
            if (r != executorch::runtime::Error::Ok) { g_alloc_on = 0; et_be.destroy(res.get()); return 12; }
        }
        g_alloc_on = 0;
        std::printf("ALLOC ET_RAW_IN_OUT new_count=%zu new_bytes=%zu heap_count=%zu heap_bytes=%zu pm_count=%zu\n",
                    g_new_count, g_new_bytes, g_heap_count, g_heap_bytes, g_pm_count);
    }

    /* 2. Logical INT8 NCHW input/output: LOGICAL views (transpose), 0-ULP. */
    {
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(PROBE_OUT_ELEMS, 0u);
        make_tensor(in_h, ScalarType::Char, {1, 16, 2, 4}, {128, 8, 4, 1}, in_nchw.data());
        make_tensor(out_h, ScalarType::Char, {1, 8, 2, 4}, {64, 8, 4, 1}, out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        g_ctx_calls = 0u;
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok ||
            std::memcmp(out_buf.data(), ref_nchw.data(), PROBE_OUT_ELEMS) != 0) {
            std::fprintf(stderr, "FAIL: ET logical INT8 0-ULP\n");
            et_be.destroy(res.get());
            return 13;
        }
        if (g_last_in.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL) ||
            g_last_out.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL)) {
            std::fprintf(stderr, "FAIL: ET logical INT8 layout selection in=%u out=%u\n",
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            et_be.destroy(res.get());
            return 14;
        }
        if (print_view_counters("ET_LOGICAL_IN_OUT_INT8") != 0) {
            et_be.destroy(res.get());
            return 15;
        }
    }

    /* 3. FP32 LOGICAL input/output: LOGICAL quant/dequant+transpose, 0-ULP, no per-call alloc. */
    {
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(PROBE_OUT_ELEMS * 4u, 0u);
        make_tensor(in_h, ScalarType::Float, {1, 16, 2, 4}, {128, 8, 4, 1},
                    const_cast<uint8_t *>(in_fp.data()));
        make_tensor(out_h, ScalarType::Float, {1, 8, 2, 4}, {64, 8, 4, 1}, out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        g_ctx_calls = 0u;
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok) {
            std::fprintf(stderr, "FAIL: ET FP32 logical rc=%d\n", static_cast<int>(rc));
            et_be.destroy(res.get());
            return 16;
        }
        if (std::memcmp(out_buf.data(), ref_fp.data(), PROBE_OUT_ELEMS * 4u) != 0) {
            std::fprintf(stderr, "FAIL: ET FP32 logical 0-ULP mismatch\n");
            et_be.destroy(res.get());
            return 17;
        }
        if (g_last_in.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL) ||
            g_last_out.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL) ||
            g_last_in.dtype != static_cast<uint8_t>(LITENPU_DTYPE_FP32) ||
            g_last_out.dtype != static_cast<uint8_t>(LITENPU_DTYPE_FP32)) {
            std::fprintf(stderr, "FAIL: ET FP32 logical layout selection in=%u out=%u\n",
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            et_be.destroy(res.get());
            return 18;
        }
        if (print_view_counters("ET_FP32_LOGICAL_IN_OUT") != 0) {
            et_be.destroy(res.get());
            return 19;
        }
        alloc_count_reset();
        g_alloc_on = 1;
        for (int it = 0; it < 8; ++it) {
            const auto r = et_be.execute(exec_ctx, res.get(), {args, 2u});
            if (r != executorch::runtime::Error::Ok) { g_alloc_on = 0; et_be.destroy(res.get()); return 20; }
        }
        g_alloc_on = 0;
        std::printf("ALLOC ET_FP32_LOGICAL_IN_OUT new_count=%zu new_bytes=%zu heap_count=%zu heap_bytes=%zu pm_count=%zu\n",
                    g_new_count, g_new_bytes, g_heap_count, g_heap_bytes, g_pm_count);
    }

    /* 4. Channels-last logical-shaped NCHW tensors (explicit NHWC dense strides)
     * already store package RAW physical bytes: RAW remap, zero staging, 0-ULP. */
    {
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(PROBE_OUT_ELEMS, 0u);
        make_tensor(in_h, ScalarType::Char, {1, 16, 2, 4}, {128, 1, 64, 16},
                    in_raw.data());
        make_tensor(out_h, ScalarType::Char, {1, 8, 2, 4}, {64, 1, 32, 8},
                    out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        g_ctx_calls = 0u;
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok) {
            std::fprintf(stderr, "FAIL: ET channels-last rc=%d\n", static_cast<int>(rc));
            et_be.destroy(res.get());
            return 25;
        }
        if (std::memcmp(out_buf.data(), ref_raw.data(), PROBE_OUT_ELEMS) != 0) {
            std::fprintf(stderr, "FAIL: ET channels-last 0-ULP mismatch\n");
            et_be.destroy(res.get());
            return 26;
        }
        if (g_last_in.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW) ||
            g_last_out.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW) ||
            g_last_in.byte_strides[0] != 0 || g_last_out.byte_strides[0] != 0) {
            std::fprintf(stderr, "FAIL: ET channels-last layout remap in=%u out=%u\n",
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            et_be.destroy(res.get());
            return 27;
        }
        if (print_view_counters("ET_CHANNELS_LAST_RAW") != 0) {
            et_be.destroy(res.get());
            return 28;
        }
    }

    /* 5. Mixed RAW INT8 input + FP32 logical output: per-tensor independent selection. */
    {
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(PROBE_OUT_ELEMS * 4u, 0u);
        make_tensor(in_h, ScalarType::Char, {1, 2, 4, 16}, {128, 64, 16, 1},
                    const_cast<uint8_t *>(in_raw.data()));
        make_tensor(out_h, ScalarType::Float, {1, 8, 2, 4}, {64, 8, 4, 1}, out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        g_ctx_calls = 0u;
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok) {
            std::fprintf(stderr, "FAIL: ET mixed raw/fp32 rc=%d\n", static_cast<int>(rc));
            et_be.destroy(res.get());
            return 21;
        }
        if (std::memcmp(out_buf.data(), ref_fp.data(), PROBE_OUT_ELEMS * 4u) != 0) {
            std::fprintf(stderr, "FAIL: ET mixed raw/fp32 0-ULP mismatch\n");
            et_be.destroy(res.get());
            return 22;
        }
        if (g_last_in.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW) ||
            g_last_out.layout != static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL)) {
            std::fprintf(stderr, "FAIL: ET mixed layout selection in=%u out=%u\n",
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            et_be.destroy(res.get());
            return 23;
        }
        if (print_view_counters("ET_MIXED_RAW_IN_FP32_OUT") != 0) {
            et_be.destroy(res.get());
            return 24;
        }
    }

    et_be.destroy(res.get());
    std::printf("PASS ET_ADAPTER_RAW_LOGICAL_LAYOUT\n");
    return 0;
}
"""


_ET_SYMMETRIC_PROBE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>
#include "litenpu_et_backend.h"

#define PROBE_URI "mock://?features=0xf&onchip_kb=64"

extern "C" {
struct adapter_view_counters {
    int ok;
    int is_contiguous;
    int needs_quant;
    int layout_xform;
    int elem_count;
    int elem_bytes;
};
int adapter_test_analyze_view(const void *info_p, const void *view_p,
                              struct adapter_view_counters *out);
int __real_litenpu_context_run(
    litenpu_context_t *, const litenpu_tensor_view_t *, uint32_t,
    litenpu_tensor_view_t *, uint32_t, litenpu_run_stats_t *);
}

static litenpu_tensor_view_t g_last_in;
static litenpu_tensor_view_t g_last_out;

extern "C" int __wrap_litenpu_context_run(
    litenpu_context_t *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t num_in,
    litenpu_tensor_view_t *outputs,
    uint32_t num_out,
    litenpu_run_stats_t *stats)
{
    if (num_in > 0u && inputs != nullptr) g_last_in = inputs[0];
    if (num_out > 0u && outputs != nullptr) g_last_out = outputs[0];
    return __real_litenpu_context_run(ctx, inputs, num_in, outputs, num_out, stats);
}

static bool read_file_any(const std::string &path, std::vector<uint8_t> *out)
{
    std::ifstream ifs(path.c_str(), std::ios::binary | std::ios::ate);
    if (!ifs || out == nullptr) return false;
    const auto end = ifs.tellg();
    if (end <= 0) return false;
    out->resize(static_cast<size_t>(end));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(out->size()));
    return static_cast<bool>(ifs) || ifs.eof();
}

static bool read_file_exact(const std::string &path, size_t expected, std::vector<uint8_t> *out)
{
    return read_file_any(path, out) && out->size() == expected;
}

static uint64_t shape_elems(const litenpu_io_info_t &info)
{
    uint64_t n = 1u;
    for (uint32_t d = 0u; d < static_cast<uint32_t>(info.ndim); ++d) {
        n *= static_cast<uint64_t>(info.shape[d]);
    }
    return n;
}

static bool channels_last_element_strides(const litenpu_io_info_t &info,
                                          std::vector<executorch::aten::TensorImpl::StridesType> *out)
{
    out->clear();
    if (info.ndim == 4u && info.layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCHW)) {
        const int64_t c = static_cast<int64_t>(info.shape[1]);
        const int64_t h = static_cast<int64_t>(info.shape[2]);
        const int64_t w = static_cast<int64_t>(info.shape[3]);
        out->push_back(h * w * c);
        out->push_back(1);
        out->push_back(w * c);
        out->push_back(c);
        return true;
    }
    if (info.ndim == 3u && info.layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCL)) {
        const int64_t c = static_cast<int64_t>(info.shape[1]);
        const int64_t l = static_cast<int64_t>(info.shape[2]);
        out->push_back(l * c);
        out->push_back(1);
        out->push_back(c);
        return true;
    }
    return false;
}

static bool logical_element_strides(const litenpu_io_info_t &info,
                                    std::vector<executorch::aten::TensorImpl::StridesType> *out)
{
    out->assign(static_cast<size_t>(info.ndim), 0);
    int64_t stride = 1;
    for (uint32_t d = static_cast<uint32_t>(info.ndim); d > 0u; --d) {
        const uint32_t ax = d - 1u;
        (*out)[ax] = stride;
        stride *= static_cast<int64_t>(info.shape[ax]);
    }
    return true;
}

struct EtTensorHolder {
    std::vector<executorch::aten::TensorImpl::SizesType> sizes;
    std::vector<executorch::aten::TensorImpl::DimOrderType> order;
    std::vector<executorch::aten::TensorImpl::StridesType> strides;
    std::unique_ptr<executorch::aten::TensorImpl> impl;
    std::unique_ptr<executorch::aten::Tensor> tensor;
    std::unique_ptr<executorch::runtime::EValue> eval;
};

static void make_tensor(
    EtTensorHolder &h,
    executorch::aten::ScalarType dtype,
    const std::vector<executorch::aten::TensorImpl::SizesType> &sizes,
    const std::vector<executorch::aten::TensorImpl::StridesType> &strides,
    void *data)
{
    h.sizes = sizes;
    h.order.resize(sizes.size());
    for (size_t i = 0u; i < sizes.size(); ++i) {
        h.order[i] = static_cast<executorch::aten::TensorImpl::DimOrderType>(i);
    }
    h.strides = strides;
    h.impl.reset(new executorch::aten::TensorImpl(
        dtype, static_cast<ssize_t>(sizes.size()), h.sizes.data(), data,
        h.order.data(), h.strides.data()));
    h.tensor.reset(new executorch::aten::Tensor(h.impl.get()));
    h.eval.reset(new executorch::runtime::EValue(*h.tensor));
}

static std::vector<executorch::aten::TensorImpl::SizesType> sizes_from_info(
    const litenpu_io_info_t &info)
{
    std::vector<executorch::aten::TensorImpl::SizesType> out;
    for (uint32_t d = 0u; d < static_cast<uint32_t>(info.ndim); ++d) {
        out.push_back(static_cast<executorch::aten::TensorImpl::SizesType>(info.shape[d]));
    }
    return out;
}

static bool print_counters(const char *tag,
                           const litenpu_io_info_t &in_info,
                           const litenpu_io_info_t &out_info)
{
    adapter_view_counters ci{};
    adapter_view_counters co{};
    const int rci = adapter_test_analyze_view(&in_info, &g_last_in, &ci);
    const int rco = adapter_test_analyze_view(&out_info, &g_last_out, &co);
    const int in_staging = (!ci.is_contiguous || ci.needs_quant || ci.layout_xform != 0) ? 1 : 0;
    const int out_staging = (!co.is_contiguous || co.needs_quant || co.layout_xform != 0) ? 1 : 0;
    std::printf("CASE %s in_layout=%u out_layout=%u in_xform=%d out_xform=%d "
                "in_quant=%d out_quant=%d in_staging=%d out_staging=%d\n",
                tag,
                static_cast<unsigned>(g_last_in.layout),
                static_cast<unsigned>(g_last_out.layout),
                ci.layout_xform, co.layout_xform,
                ci.needs_quant, co.needs_quant,
                in_staging, out_staging);
    return (rci == LITENPU_OK && rco == LITENPU_OK && ci.ok && co.ok);
}

static bool run_fixture(
    const std::string &pkg_path,
    const std::string &dir,
    const std::string &prefix,
    bool has_sym_files,
    const std::string &override_in_fp_cl,
    const std::string &override_ref_fp_cl)
{
    std::vector<uint8_t> pkg;
    if (!read_file_any(pkg_path, &pkg) || pkg.empty()) {
        std::fprintf(stderr, "FAIL: read pkg %s\n", pkg_path.c_str());
        return false;
    }
    uint8_t arena[4096];
    executorch::runtime::MemoryAllocator alloc(sizeof(arena), arena);
    executorch::runtime::BackendInitContext init_ctx(&alloc);
    auto free_cb = [](void *ctx, void *data, size_t) {
        if (data != nullptr) std::memset(data, 0x55u, 16u);
        auto *vec = static_cast<std::vector<uint8_t> *>(ctx);
        if (vec != nullptr) vec->clear();
    };
    executorch::runtime::FreeableBuffer fb(pkg.data(), pkg.size(), free_cb, &pkg);
    const char *uri = PROBE_URI;
    const char *pol = "disabled";
    executorch::runtime::CompileSpec specs[2] = {
        {"device_uri", {const_cast<char *>(uri), std::strlen(uri)}},
        {"fallback_policy", {const_cast<char *>(pol), std::strlen(pol)}},
    };
    litenpu::executorch::LiteNPUETBackend et_be;
    auto res = et_be.init(init_ctx, &fb, {specs, 2});
    if (!res.ok()) {
        std::fprintf(stderr, "FAIL: ET wrapper init for %s\n", prefix.c_str());
        return false;
    }
    auto *bh = static_cast<litenpu::executorch::BackendHandle *>(res.get());
    litenpu_io_info_t in_info{};
    litenpu_io_info_t out_info{};
    if (litenpu_model_get_input_info(bh->model, 0u, &in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(bh->model, 0u, &out_info) != LITENPU_OK) {
        std::fprintf(stderr, "FAIL: io info %s\n", prefix.c_str());
        et_be.destroy(res.get());
        return false;
    }
    const size_t in_elems = static_cast<size_t>(shape_elems(in_info));
    const size_t out_elems = static_cast<size_t>(shape_elems(out_info));
    const auto in_sizes = sizes_from_info(in_info);
    const auto out_sizes = sizes_from_info(out_info);
    std::vector<executorch::aten::TensorImpl::StridesType> in_cl;
    std::vector<executorch::aten::TensorImpl::StridesType> out_cl;
    std::vector<executorch::aten::TensorImpl::StridesType> in_logical_strides;
    std::vector<executorch::aten::TensorImpl::StridesType> out_logical_strides;
    if (!channels_last_element_strides(in_info, &in_cl) ||
        !channels_last_element_strides(out_info, &out_cl)) {
        std::fprintf(stderr, "FAIL: CL strides %s\n", prefix.c_str());
        et_be.destroy(res.get());
        return false;
    }
    logical_element_strides(in_info, &in_logical_strides);
    logical_element_strides(out_info, &out_logical_strides);
    executorch::runtime::BackendExecutionContext exec_ctx;
    using executorch::aten::ScalarType;

    auto run_case = [&](const std::string &tag,
                        bool is_fp32,
                        bool expect_zero_strides,
                        const std::vector<executorch::aten::TensorImpl::StridesType> &in_st,
                        const std::vector<executorch::aten::TensorImpl::StridesType> &out_st,
                        const std::vector<uint8_t> &in_bytes,
                        const std::vector<uint8_t> &ref_bytes,
                        uint8_t expect_in_layout,
                        uint8_t expect_out_layout) -> bool {
        if (in_bytes.size() != in_elems * (is_fp32 ? 4u : 1u) ||
            ref_bytes.size() != out_elems * (is_fp32 ? 4u : 1u)) {
            std::fprintf(stderr, "FAIL: fixture size %s\n", tag.c_str());
            return false;
        }
        EtTensorHolder in_h, out_h;
        std::vector<uint8_t> out_buf(ref_bytes.size(), 0u);
        make_tensor(in_h, is_fp32 ? ScalarType::Float : ScalarType::Char,
                    in_sizes, in_st, const_cast<uint8_t *>(in_bytes.data()));
        make_tensor(out_h, is_fp32 ? ScalarType::Float : ScalarType::Char,
                    out_sizes, out_st, out_buf.data());
        executorch::runtime::EValue *args[2] = {in_h.eval.get(), out_h.eval.get()};
        const auto rc = et_be.execute(exec_ctx, res.get(), {args, 2u});
        if (rc != executorch::runtime::Error::Ok) {
            std::fprintf(stderr, "FAIL: execute %s rc=%d\n", tag.c_str(), static_cast<int>(rc));
            return false;
        }
        if (std::memcmp(out_buf.data(), ref_bytes.data(), ref_bytes.size()) != 0) {
            std::fprintf(stderr, "FAIL: 0-ULP mismatch %s\n", tag.c_str());
            return false;
        }
        const bool strides_bad = expect_zero_strides &&
            (g_last_in.byte_strides[0] != 0 || g_last_out.byte_strides[0] != 0);
        if (g_last_in.layout != expect_in_layout ||
            g_last_out.layout != expect_out_layout || strides_bad) {
            std::fprintf(stderr, "FAIL: layout %s in=%u out=%u\n", tag.c_str(),
                         static_cast<unsigned>(g_last_in.layout),
                         static_cast<unsigned>(g_last_out.layout));
            return false;
        }
        return print_counters(tag.c_str(), in_info, out_info);
    };

    bool ok = true;
    if (has_sym_files) {
        std::vector<uint8_t> in_i8, ref_i8, in_fp_cl, ref_fp_cl, in_fp_log, ref_fp_log;
        if (!read_file_exact(dir + "/" + prefix + "_in_i8_cl.bin", in_elems, &in_i8) ||
            !read_file_exact(dir + "/" + prefix + "_ref_i8_cl.bin", out_elems, &ref_i8) ||
            !read_file_exact(dir + "/" + prefix + "_in_fp_cl.bin", in_elems * 4u, &in_fp_cl) ||
            !read_file_exact(dir + "/" + prefix + "_ref_fp_cl.bin", out_elems * 4u, &ref_fp_cl) ||
            !read_file_exact(dir + "/" + prefix + "_in_fp_logical.bin", in_elems * 4u, &in_fp_log) ||
            !read_file_exact(dir + "/" + prefix + "_ref_fp_logical.bin", out_elems * 4u, &ref_fp_log)) {
            std::fprintf(stderr, "FAIL: read symmetric fixture %s\n", prefix.c_str());
            ok = false;
        } else {
            ok = ok && run_case(prefix + "_cl_i8", false, true, in_cl, out_cl,
                                in_i8, ref_i8,
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW),
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW));
            ok = ok && run_case(prefix + "_cl_fp32", true, true, in_cl, out_cl,
                                in_fp_cl, ref_fp_cl,
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_NHWC),
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_NHWC));
            ok = ok && run_case(prefix + "_logical_fp32", true, false, in_logical_strides, out_logical_strides,
                                in_fp_log, ref_fp_log,
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL),
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_LOGICAL));
        }
    } else {
        std::vector<uint8_t> in_fp_cl, ref_fp_cl;
        if (!read_file_exact(override_in_fp_cl, in_elems * 4u, &in_fp_cl) ||
            !read_file_exact(override_ref_fp_cl, out_elems * 4u, &ref_fp_cl)) {
            std::fprintf(stderr, "FAIL: read nonsym fixture %s\n", prefix.c_str());
            ok = false;
        } else {
            ok = ok && run_case(prefix + "_cl_fp32", true, true, in_cl, out_cl,
                                in_fp_cl, ref_fp_cl,
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_NHWC),
                                static_cast<uint8_t>(LITENPU_IO_LAYOUT_NHWC));
        }
    }
    et_be.destroy(res.get());
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s sym_dir nonsym_pkg nonsym_in_fp_cl nonsym_ref_fp_cl\n", argv[0]);
        return 2;
    }
    executorch::runtime::runtime_init();
    const std::string sym_dir = argv[1];
    bool ok = true;
    ok = ok && run_fixture(sym_dir + "/nchw4_pkg.bin", sym_dir, "nchw4",
                           true, "", "");
    ok = ok && run_fixture(sym_dir + "/nchw2_pkg.bin", sym_dir, "nchw2",
                           true, "", "");
    ok = ok && run_fixture(sym_dir + "/ncl4_pkg.bin", sym_dir, "ncl4",
                           true, "", "");
    ok = ok && run_fixture(sym_dir + "/ncl2_pkg.bin", sym_dir, "ncl2",
                           true, "", "");
    ok = ok && run_fixture(argv[2], sym_dir, "nonsym",
                           false, argv[3], argv[4]);
    if (!ok) return 1;
    std::printf("PASS ET_ADAPTER_CHANNELS_LAST_SYMMETRIC\n");
    return 0;
}
"""


class TestAdapterRawLogicalLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._work = get_build_dir("fix_p12b", "adapter_raw_logical")
        cls._work.mkdir(parents=True, exist_ok=True)
        cls._driver = cls._build_mock_driver()
        cls._build_fixture()
        cls._build_symmetric_fixtures()
        cls._helper_obj = cls._compile_view_counter_helper()

    @classmethod
    def _build_mock_driver(cls) -> Path:
        drv_dir = cls._work / "driver_mock"
        mk = _run([
            "make", "-C", str(_REPO_ROOT / "driver"), "all",
            f"OUT_DIR={drv_dir}", "LITENPU_ENABLE_MOCK_BACKEND=1",
            f"-j{os.cpu_count() or 4}",
        ])
        if mk.returncode != 0:
            raise RuntimeError(f"mock driver build failed:\n{mk.stdout}\n{mk.stderr}")
        lib = drv_dir / "liblitenpu.a"
        if not lib.is_file():
            raise RuntimeError(f"mock driver archive missing: {lib}")
        return lib

    @classmethod
    def _compile_view_counter_helper(cls) -> Path:
        work = cls._work / "helper"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "view_counter_helper.c", _VIEW_COUNTER_HELPER_C)
        obj = work / "view_counter_helper.o"
        cc = shutil.which(os.environ.get("CC", "gcc") or "gcc")
        if cc is None:
            raise RuntimeError("host C compiler required")
        comp = _run([
            cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_include_dir()}",
            "-c", str(src), "-o", str(obj),
        ])
        if comp.returncode != 0:
            raise RuntimeError(f"view counter helper compile failed:\n{comp.stderr}")
        return obj

    @classmethod
    def _build_fixture(cls) -> None:
        rng = np.random.default_rng(1207)
        b = OnnxQDQGraphBuilder("adapter_layout_nchw", act_dtype=DType.INT8)
        x_dq = b.qdq("X", "in", 0.03, -4)
        y_dq = b.conv2d(rng, x_dq, "c0", _IN_C, _OUT_C, kh=3, kw=3, stride=1, pad=1, act="relu")
        model = b.finalize("X", (1, _IN_C, _IN_H, _IN_W), y_dq, (1, _OUT_C, _OUT_H, _OUT_W))
        onnx.checker.check_model(model)

        cfg = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        compiled = compile_onnx_to_package(model, hw_config=cfg)
        in_binding = next(r for r in compiled.io_bindings if int(r.direction) == 0)
        out_binding = next(r for r in compiled.io_bindings if int(r.direction) == 1)
        if int(in_binding.layout) != 1 or int(out_binding.layout) != 1:
            raise RuntimeError("expected NCHW package IO metadata")
        if int(in_binding.prepack_kind) != 0 or int(out_binding.prepack_kind) != 0:
            raise RuntimeError("expected prepack-free fixture")
        if int(in_binding.byte_size) != _IN_ELEMS or int(out_binding.byte_size) != _OUT_ELEMS:
            raise RuntimeError("unexpected IO byte size")

        x_fp = rng.uniform(-0.8, 0.8, size=(1, _IN_C, _IN_H, _IN_W)).astype(np.float32)
        q_in_raw = quantize_input_nchw_to_nhwc(
            x_fp,
            float(compiled.graph_ir.input_scale),
            int(compiled.graph_ir.input_zp),
            DType.INT8,
            nchw=True,
        ).reshape(1, _IN_H, _IN_W, _IN_C)
        q_in_nchw = np.ascontiguousarray(q_in_raw.transpose(0, 3, 1, 2))
        q_in_raw = np.ascontiguousarray(q_in_raw)

        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
        out_raw = np.asarray(
            emu.run(np.ascontiguousarray(q_in_raw.reshape(_IN_H, _IN_W, _IN_C))),
            dtype=np.int8,
        ).reshape(1, _OUT_H, _OUT_W, _OUT_C)
        out_raw = np.ascontiguousarray(out_raw)
        out_nchw = np.ascontiguousarray(out_raw.transpose(0, 3, 1, 2))
        out_fp_logical = (
            (out_nchw.astype(np.int32) - np.int32(int(compiled.graph_ir.output_zp)))
            .astype(np.float32) * np.float32(float(compiled.graph_ir.output_scale))
        ).astype(np.float32)
        out_fp_logical = np.ascontiguousarray(out_fp_logical)
        x_fp = np.ascontiguousarray(x_fp)
        x_fp_cl = np.ascontiguousarray(x_fp.transpose(0, 2, 3, 1))
        out_fp_cl = (
            (out_raw.astype(np.int32) - np.int32(int(compiled.graph_ir.output_zp)))
            .astype(np.float32) * np.float32(float(compiled.graph_ir.output_scale))
        ).astype(np.float32)
        out_fp_cl = np.ascontiguousarray(out_fp_cl)

        cls._cfg = cfg
        cls._compiled = compiled
        cls._pkg_path = cls._work / "layout_nchw.pkg.bin"
        cls._pkg_path.write_bytes(compiled.pkg_bytes)
        cls._in_raw_path = cls._work / "in_raw_nhwc.bin"
        cls._in_nchw_path = cls._work / "in_nchw.bin"
        cls._ref_raw_path = cls._work / "ref_raw_nhwc.bin"
        cls._ref_nchw_path = cls._work / "ref_nchw.bin"
        cls._in_fp_path = cls._work / "in_fp_logical.bin"
        cls._ref_fp_path = cls._work / "ref_fp_logical.bin"
        cls._in_fp_cl_path = cls._work / "in_fp_channels_last.bin"
        cls._ref_fp_cl_path = cls._work / "ref_fp_channels_last.bin"
        cls._in_raw_path.write_bytes(q_in_raw.tobytes())
        cls._in_nchw_path.write_bytes(q_in_nchw.tobytes())
        cls._ref_raw_path.write_bytes(out_raw.tobytes())
        cls._ref_nchw_path.write_bytes(out_nchw.tobytes())
        cls._in_fp_path.write_bytes(x_fp.tobytes())
        cls._ref_fp_path.write_bytes(out_fp_logical.tobytes())
        cls._in_fp_cl_path.write_bytes(x_fp_cl.tobytes())
        cls._ref_fp_cl_path.write_bytes(out_fp_cl.tobytes())

    @classmethod
    def _write_sym_fixture(
        cls,
        out_dir: Path,
        prefix: str,
        model: onnx.ModelProto,
        cfg: HardwareConfig,
        x_fp: np.ndarray,
        *,
        is_ncl: bool,
    ) -> None:
        compiled = compile_onnx_to_package(model, hw_config=cfg)
        expected_layout = 2 if is_ncl else 1
        in_b = next(r for r in compiled.io_bindings if int(r.direction) == 0)
        out_b = next(r for r in compiled.io_bindings if int(r.direction) == 1)
        if int(in_b.layout) != expected_layout or int(out_b.layout) != expected_layout:
            raise RuntimeError(f"{prefix}: expected layout {expected_layout}")
        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
        in_scale = float(compiled.graph_ir.input_scale)
        in_zp = int(compiled.graph_ir.input_zp)
        out_scale = float(compiled.graph_ir.output_scale)
        out_zp = int(compiled.graph_ir.output_zp)
        if is_ncl:
            q_raw = quantize_input_nchw_to_nhwc(
                x_fp, in_scale, in_zp, DType.INT8, nchw=False, ncl_3d=True
            )
            q_raw = np.ascontiguousarray(q_raw)
            out_raw = np.asarray(emu.run(q_raw), dtype=np.int8).reshape(q_raw.shape)
            out_raw = np.ascontiguousarray(out_raw)
            x_fp_cl = np.ascontiguousarray(x_fp.transpose(0, 2, 1))
            out_logical = np.ascontiguousarray(out_raw.transpose(0, 2, 1))
        else:
            q_raw = quantize_input_nchw_to_nhwc(
                x_fp, in_scale, in_zp, DType.INT8, nchw=True
            )
            q_raw = np.ascontiguousarray(q_raw.reshape(1, *q_raw.shape))
            out_raw = np.asarray(emu.run(np.ascontiguousarray(q_raw.reshape(q_raw.shape[1:]))), dtype=np.int8)
            out_raw = np.ascontiguousarray(out_raw.reshape(1, *out_raw.shape))
            x_fp_cl = np.ascontiguousarray(x_fp.transpose(0, 2, 3, 1))
            out_logical = np.ascontiguousarray(out_raw.transpose(0, 3, 1, 2))
        out_fp_cl = (
            (out_raw.astype(np.int32) - np.int32(out_zp)).astype(np.float32)
            * np.float32(out_scale)
        ).astype(np.float32)
        out_fp_cl = np.ascontiguousarray(out_fp_cl)
        out_fp_logical = (
            (out_logical.astype(np.int32) - np.int32(out_zp)).astype(np.float32)
            * np.float32(out_scale)
        ).astype(np.float32)
        out_fp_logical = np.ascontiguousarray(out_fp_logical)
        (out_dir / f"{prefix}_pkg.bin").write_bytes(compiled.pkg_bytes)
        (out_dir / f"{prefix}_in_i8_cl.bin").write_bytes(q_raw.tobytes())
        (out_dir / f"{prefix}_ref_i8_cl.bin").write_bytes(out_raw.tobytes())
        (out_dir / f"{prefix}_in_fp_cl.bin").write_bytes(x_fp_cl.tobytes())
        (out_dir / f"{prefix}_ref_fp_cl.bin").write_bytes(out_fp_cl.tobytes())
        (out_dir / f"{prefix}_in_fp_logical.bin").write_bytes(
            np.ascontiguousarray(x_fp).tobytes()
        )
        (out_dir / f"{prefix}_ref_fp_logical.bin").write_bytes(out_fp_logical.tobytes())

    @classmethod
    def _build_symmetric_fixtures(cls) -> None:
        sym_dir = cls._work / "sym_layouts"
        sym_dir.mkdir(parents=True, exist_ok=True)
        cls._sym_dir = sym_dir
        rng = np.random.default_rng(1208)
        cfg_cnn = HardwareConfig(features="CNN", onchip_arena_bytes=65536)
        for c, h, w in ((4, 4, 4), (2, 2, 2)):
            b = OnnxQDQGraphBuilder(f"adapter_sym_nchw_{c}", act_dtype=DType.INT8)
            x_dq = b.qdq("X", "in", 0.03, -3)
            y_dq = b.conv2d(rng, x_dq, "c0", c, c, kh=3, kw=3, stride=1, pad=1, act="relu")
            model = b.finalize("X", (1, c, h, w), y_dq, (1, c, h, w))
            onnx.checker.check_model(model)
            x_fp = rng.uniform(-0.8, 0.8, size=(1, c, h, w)).astype(np.float32)
            cls._write_sym_fixture(
                sym_dir, f"nchw{c}", model, cfg_cnn, x_fp, is_ncl=False
            )
        for c, length in ((4, 4), (2, 2)):
            b = OnnxQDQGraphBuilder(f"adapter_sym_ncl_{c}", act_dtype=DType.INT8)
            x_dq = b.qdq("X", "in", 0.03, -4)
            w_fp = (rng.standard_normal((c, c, 3)) * 0.15).astype(np.float32)
            sc_w = np.maximum(np.max(np.abs(w_fp), axis=(1, 2)) / 110.0, 1e-4).astype(np.float32)
            zp_w = np.zeros((c,), dtype=np.int8)
            w_q = np.clip(np.rint(w_fp / sc_w[:, None, None]), -127, 127).astype(np.int8)
            b.nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    [b.const("wq", w_q), b.const("ws", sc_w), b.const("wz", zp_w)],
                    ["wdq"],
                    axis=0,
                )
            )
            bias = b.const("cb", (rng.standard_normal((c,)) * 0.05).astype(np.float32))
            b.nodes.append(
                helper.make_node(
                    "Conv", [x_dq, "wdq", bias], ["c1d"],
                    strides=[1], pads=[1, 1], dilations=[1],
                )
            )
            b.nodes.append(helper.make_node("Relu", ["c1d"], ["c1d_relu"]))
            y_dq = b.qdq("c1d_relu", "out", 0.035, -3)
            model = b.finalize("X", (1, c, length), y_dq, (1, c, length))
            onnx.checker.check_model(model)
            x_fp = rng.uniform(-0.8, 0.8, size=(1, c, length)).astype(np.float32)
            cls._write_sym_fixture(
                sym_dir, f"ncl{length}", model, cfg_cnn, x_fp, is_ncl=True
            )

    def _tools(self) -> tuple[str, str, str]:
        cc = shutil.which(os.environ.get("CC", "gcc") or "gcc")
        cxx = shutil.which(os.environ.get("CXX", "g++") or "g++")
        self.assertIsNotNone(cc, "host C compiler required")
        self.assertIsNotNone(cxx, "host C++ compiler required")
        return cc, cxx, str(get_driver_include_dir())

    def test_01_ort_kernel_adaptive_view_layout_and_counters(self) -> None:
        cc, _, inc_dir = self._tools()
        ort_dir = _REPO_ROOT / "adapters" / "onnxruntime"
        work = self._work / "ort_layout"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_ort_layout.c", _ORT_LAYOUT_PROBE_C)
        bin_path = work / "probe_ort_layout"
        comp = _run([
            cc, "-std=c99", "-O1", "-g",
            "-DLITENPU_ORT_FORCE_FALLBACK_ABI=1",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{ort_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            str(src), str(self._helper_obj),
            str(ort_dir / "litenpu_ort_custom_op.c"),
            "-Wl,--whole-archive", str(self._driver), "-Wl,--no-whole-archive",
            "-Wl,--wrap=litenpu_context_run",
            "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign",
            "-pthread", "-lm", "-o", str(bin_path),
        ])
        self.assertEqual(comp.returncode, 0, f"ORT layout probe compile failed:\n{comp.stderr}")
        run = _run([
            str(bin_path),
            str(self._pkg_path), str(self._in_raw_path), str(self._in_nchw_path),
            str(self._ref_nchw_path), str(self._in_fp_path), str(self._ref_fp_path),
        ], timeout=60)
        self.assertEqual(run.returncode, 0, f"ORT layout probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ORT_ADAPTER_RAW_LOGICAL_LAYOUT", run.stdout)
        self.assertIn(
            "COUNTERS RAW_IN_LOGICAL_OUT in_layout=0 out_layout=4 "
            "in_xform=0 out_xform=1 in_quant=0 out_quant=0 in_staging=0 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS LOGICAL_IN_LOGICAL_OUT_INT8 in_layout=4 out_layout=4 "
            "in_xform=1 out_xform=1 in_quant=0 out_quant=0 in_staging=1 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS FP32_LOGICAL_IN_OUT in_layout=4 out_layout=4 "
            "in_xform=1 out_xform=1 in_quant=1 out_quant=1 in_staging=1 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "ALLOC RAW_IN_LOGICAL_OUT malloc=0 calloc=0 realloc=0 pm=0",
            run.stdout,
        )
        self.assertIn(
            "ALLOC FP32_LOGICAL_IN_OUT malloc=0 calloc=0 realloc=0 pm=0",
            run.stdout,
        )

    def _et_artifacts(self) -> tuple[Path, Path, Path, Path, Path]:
        et_src = get_build_dir("executorch_src")
        et_x86 = get_build_dir("verify_p4_et_x86")
        et_src_link = et_x86 / "_et_src_link"
        et_exec_lib = et_x86 / "cmake_build" / "libexecutorch.a"
        et_core_lib = et_x86 / "cmake_build" / "libexecutorch_core.a"
        et_cmake_include = et_x86 / "cmake_build" / "include"
        self.assertTrue(
            et_src_link.is_dir() and et_exec_lib.is_file() and
            et_core_lib.is_file() and et_cmake_include.is_dir(),
            "ExecuTorch x86 runtime artifacts are required for wrapper layout test",
        )
        return et_src, et_src_link, et_exec_lib, et_core_lib, et_cmake_include

    def test_02_et_wrapper_adaptive_view_layout_counters_and_alloc(self) -> None:
        cc, cxx, inc_dir = self._tools()
        self.assertIsNotNone(cc)
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        et_src, et_src_link, et_exec_lib, et_core_lib, et_cmake_include = self._et_artifacts()
        work = self._work / "et_layout"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_et_layout.cpp", _ET_WRAPPER_PROBE_CPP)
        bin_path = work / "probe_et_layout"
        comp = _run([
            cxx, "-std=c++17", "-O2", "-g",
            "-fno-exceptions", "-fno-rtti",
            "-DEXECUTORCH_HEADER_AVAILABLE",
            "-DC10_USING_CUSTOM_GENERATED_MACROS",
            "-DET_LOG_ENABLED=0",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-isystem", str(et_src_link),
            "-isystem", str(et_src / "runtime" / "core" / "portable_type" / "c10"),
            "-isystem", str(et_cmake_include),
            str(src), str(self._helper_obj),
            str(et_dir / "litenpu_et_backend.cpp"),
            "-Wl,--whole-archive",
            str(et_exec_lib), str(self._driver),
            "-Wl,--no-whole-archive",
            str(et_core_lib),
            "-Wl,--wrap=litenpu_context_run",
            "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign",
            "-pthread", "-lm", "-o", str(bin_path),
        ], timeout=180)
        self.assertEqual(comp.returncode, 0, f"ET layout probe compile failed:\n{comp.stderr}")
        run = _run([
            str(bin_path),
            str(self._pkg_path), str(self._in_raw_path), str(self._in_nchw_path),
            str(self._ref_raw_path), str(self._ref_nchw_path),
            str(self._in_fp_path), str(self._ref_fp_path),
        ], timeout=60)
        self.assertEqual(run.returncode, 0, f"ET layout probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ET_ADAPTER_RAW_LOGICAL_LAYOUT", run.stdout)
        self.assertIn(
            "COUNTERS ET_RAW_IN_OUT in_layout=0 out_layout=0 "
            "in_xform=0 out_xform=0 in_quant=0 out_quant=0 in_staging=0 out_staging=0 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS ET_LOGICAL_IN_OUT_INT8 in_layout=4 out_layout=4 "
            "in_xform=1 out_xform=1 in_quant=0 out_quant=0 in_staging=1 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS ET_FP32_LOGICAL_IN_OUT in_layout=4 out_layout=4 "
            "in_xform=1 out_xform=1 in_quant=1 out_quant=1 in_staging=1 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS ET_CHANNELS_LAST_RAW in_layout=0 out_layout=0 "
            "in_xform=0 out_xform=0 in_quant=0 out_quant=0 in_staging=0 out_staging=0 calls=1",
            run.stdout,
        )
        self.assertIn(
            "COUNTERS ET_MIXED_RAW_IN_FP32_OUT in_layout=0 out_layout=4 "
            "in_xform=0 out_xform=1 in_quant=0 out_quant=1 in_staging=0 out_staging=1 calls=1",
            run.stdout,
        )
        self.assertIn(
            "ALLOC ET_RAW_IN_OUT new_count=0 new_bytes=0 heap_count=0 heap_bytes=0 pm_count=0",
            run.stdout,
        )
        self.assertIn(
            "ALLOC ET_FP32_LOGICAL_IN_OUT new_count=0 new_bytes=0 heap_count=0 heap_bytes=0 pm_count=0",
            run.stdout,
        )

    def test_04_et_channels_last_symmetric_nchw_ncl_0ulp(self) -> None:
        _, cxx, inc_dir = self._tools()
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        et_src, et_src_link, et_exec_lib, et_core_lib, et_cmake_include = self._et_artifacts()
        work = self._work / "et_layout_sym"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_et_layout_sym.cpp", _ET_SYMMETRIC_PROBE_CPP)
        bin_path = work / "probe_et_layout_sym"
        comp = _run([
            cxx, "-std=c++17", "-O2", "-g",
            "-fno-exceptions", "-fno-rtti",
            "-DEXECUTORCH_HEADER_AVAILABLE",
            "-DC10_USING_CUSTOM_GENERATED_MACROS",
            "-DET_LOG_ENABLED=0",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-isystem", str(et_src_link),
            "-isystem", str(et_src / "runtime" / "core" / "portable_type" / "c10"),
            "-isystem", str(et_cmake_include),
            str(src), str(self._helper_obj),
            str(et_dir / "litenpu_et_backend.cpp"),
            "-Wl,--whole-archive",
            str(et_exec_lib), str(self._driver),
            "-Wl,--no-whole-archive",
            str(et_core_lib),
            "-Wl,--wrap=litenpu_context_run",
            "-pthread", "-lm", "-o", str(bin_path),
        ], timeout=180)
        self.assertEqual(comp.returncode, 0, f"ET symmetric layout probe compile failed:\n{comp.stderr}")
        run = _run([
            str(bin_path),
            str(self._sym_dir),
            str(self._pkg_path),
            str(self._in_fp_cl_path),
            str(self._ref_fp_cl_path),
        ], timeout=120)
        self.assertEqual(run.returncode, 0, f"ET symmetric layout probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS ET_ADAPTER_CHANNELS_LAST_SYMMETRIC", run.stdout)
        for prefix, xform in (("nchw4", 1), ("nchw2", 1), ("ncl4", 2), ("ncl2", 2)):
            self.assertIn(
                f"CASE {prefix}_cl_i8 in_layout=0 out_layout=0 "
                "in_xform=0 out_xform=0 in_quant=0 out_quant=0 in_staging=0 out_staging=0",
                run.stdout,
            )
            self.assertIn(
                f"CASE {prefix}_cl_fp32 in_layout=3 out_layout=3 "
                "in_xform=0 out_xform=0 in_quant=1 out_quant=1 in_staging=1 out_staging=1",
                run.stdout,
            )
            self.assertIn(
                f"CASE {prefix}_logical_fp32 in_layout=4 out_layout=4 "
                f"in_xform={xform} out_xform={xform} in_quant=1 out_quant=1 "
                "in_staging=1 out_staging=1",
                run.stdout,
            )
        self.assertIn(
            "CASE nonsym_cl_fp32 in_layout=3 out_layout=3 "
            "in_xform=0 out_xform=0 in_quant=1 out_quant=1 in_staging=1 out_staging=1",
            run.stdout,
        )

    def test_03_strict_standalone_adapter_compile_without_et_headers(self) -> None:
        _, cxx, inc_dir = self._tools()
        et_dir = _REPO_ROOT / "adapters" / "executorch"
        work = self._work / "et_standalone_compile"
        work.mkdir(parents=True, exist_ok=True)
        obj = work / "litenpu_et_backend.o"
        comp = _run([
            cxx, "-std=c++17", "-O2", "-g",
            "-fno-exceptions", "-fno-rtti",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{et_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-c", str(et_dir / "litenpu_et_backend.cpp"),
            "-o", str(obj),
        ])
        self.assertEqual(comp.returncode, 0, f"ET standalone strict compile failed:\n{comp.stderr}")
        ort_dir = _REPO_ROOT / "adapters" / "onnxruntime"
        cc, _, _ = self._tools()
        ort_obj = work / "litenpu_ort_custom_op.o"
        comp_ort = _run([
            cc, "-std=c99", "-O2", "-g",
            "-DLITENPU_ORT_FORCE_FALLBACK_ABI=1",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}", f"-I{ort_dir}", f"-I{_ADAPTERS_COMMON_DIR}",
            "-c", str(ort_dir / "litenpu_ort_custom_op.c"),
            "-o", str(ort_obj),
        ])
        self.assertEqual(comp_ort.returncode, 0, f"ORT strict compile failed:\n{comp_ort.stderr}")

    def test_05_shared_adapter_io_helper_c99_cpp17_and_et_strides_semantics(self) -> None:
        """Shared ORT/ET adapter IO header compiles strict C99/C++17 and covers both layout paths."""
        cc, cxx, inc_dir = self._tools()
        common_dir = str(_ADAPTERS_COMMON_DIR)
        work = self._work / "adapter_io_helper"
        work.mkdir(parents=True, exist_ok=True)
        src = _shot(work, "probe_adapter_io_helper.c", _ADAPTER_IO_HELPER_PROBE_C)

        # Header-only compile smoke for both languages (no adapter translation units).
        for lang, tool, std, obj_name in (
            ("c99", cc, "-std=c99", "helper_c99.o"),
            ("cpp17", cxx, "-std=c++17", "helper_cpp17.o"),
        ):
            with self.subTest(lang=lang):
                obj = work / obj_name
                comp = _run([
                    tool, std, "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    f"-I{inc_dir}", f"-I{common_dir}",
                    "-c", str(src), "-o", str(obj),
                ])
                self.assertEqual(
                    comp.returncode, 0,
                    f"shared adapter IO helper strict {lang} compile failed:\n{comp.stderr}",
                )

        # Behavior probe: pure helper paths in C99 and C++17 (mock device linked only for USB URI probe).
        for lang, tool, std in (("c99", cc, "-std=c99"), ("cpp17", cxx, "-std=c++17")):
            with self.subTest(run=lang):
                bin_path = work / f"probe_adapter_io_helper_{lang}"
                comp = _run([
                    tool, std, "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                    f"-I{inc_dir}", f"-I{common_dir}",
                    str(src),
                    "-Wl,--whole-archive", str(self._driver), "-Wl,--no-whole-archive",
                    "-pthread", "-lm", "-o", str(bin_path),
                ])
                self.assertEqual(
                    comp.returncode, 0,
                    f"shared adapter IO helper {lang} probe compile failed:\n{comp.stderr}",
                )
                run = _run([str(bin_path)], timeout=60)
                self.assertEqual(
                    run.returncode, 0,
                    f"shared adapter IO helper {lang} probe failed:\n{run.stdout}\n{run.stderr}",
                )
                self.assertIn("PASS ADAPTER_IO_HELPER_SHARED", run.stdout)


if __name__ == "__main__":
    unittest.main()
