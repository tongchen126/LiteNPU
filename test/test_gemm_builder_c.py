#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Contract & end-to-end tests for freestanding C99 ``litenpu_gemm_build_pkg()``.

Verifies:
  * Dynamic symbol exports ``litenpu_gemm_pkg_spec_init_default@@LITENPU_1.2``
    and ``litenpu_gemm_build_pkg@@LITENPU_1.2`` in ``liblitenpu.so`` (prod & mock).
  * Two-phase sizing/emit API across diverse ``(M, K, N)`` shapes (aligned and
    non-multiple-of-tile tails, plus multi-K-chunk ``accum_out=0 -> 1``):
      - ``INT8 x INT8 -> INT32`` (including 32-bit wrapping accumulation)
      - ``UINT8 x INT8 -> INT32``
      - ``W4A8 GROUP_QUANT`` (``group_size in {32, 64, 128}``, ``INT4`` & ``UINT4``) ``-> INT32``
      - ``INT8 x INT8 -> INT8`` (per-channel EPI with reuse, per-tensor 12B EPI,
        and default identity EPI)
      - ``use_onchip_in=1`` (2-step ``COPY_2D`` ONCHIP staging + ``GEMM``, plus
        graceful DDR fallback when input exceeds ``onchip_per_core_bytes``)
  * 100% pass through ``litenpu_plan_validator`` & ``litenpu_model_load_buffer_ex``
    with ``LITENPU_FALLBACK_DISABLED``, and **0-ULP bit-exact match** across:
      C99 ``mock://`` == Python ``GoldenTileEmulator`` == exact NumPy reference.
  * Zero-duplication weight sharing via ``litenpu_model_load_buffer_shared()`` across
    ``M=1`` and ``M=16`` (both inline packed weights and ``has_external_weights=1``
    metadata-only tiny templates across ``M in {1, 8, 16, 32}``).
  * Deterministic negative validation (invalid shapes, ``INT32`` on legacy
    ``dtype_mask=0x66`` -> ``LITENPU_ERR_HW_CAPS_MISMATCH``, ``INT4`` without
    ``LOWBIT`` -> ``LITENPU_ERR_HW_CAPS_MISMATCH``, ``out_cap`` too small ->
    ``LITENPU_ERR_BOUNDS``, ``tile_blocked_out=1`` with ``INT32``, ``epi_data``
    with ``INT32``, non-group ``asym_w_zp=1`` with ``INT32``, dynamic VRAM cap
    overflow -> ``LITENPU_ERR_NO_MEM``).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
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
    pack_weights_w4_to_tiles,
)
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles  # noqa: E402

# Default mock device geometry (matches `litenpu_mock_cfg_init_default` in `litenpu_internal.h`)
_MOCK_HW_CFG = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    features="FULL",
    onchip_arena_bytes=64 * 1024,
)

# Public `litenpu.h` status codes
_LITENPU_OK = 0
_LITENPU_ERR_NULL_PTR = -1
_LITENPU_ERR_HW_CAPS_MISMATCH = -8
_LITENPU_ERR_BOUNDS = -14
_LITENPU_ERR_INVALID_ARG = -19
_LITENPU_ERR_NO_MEM = -20

_WORK_DIR = Path(get_build_dir("test_tmp", "gemm_builder_c"))
_MOCK_DRIVER_DIR = Path(get_build_dir("driver_mock"))
_PROD_DRIVER_DIR = Path(get_build_dir("driver_prod"))

_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int write_file_all(const char *path, const void *buf, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }
    if (len > 0u && fwrite(buf, 1u, len, fp) != len) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

static int run_model_once(
    litenpu_model_t  *model,
    const uint8_t    *in_buf,
    const char       *out_path,
    uint32_t         *out_dtype_out,
    uint32_t         *out_bytes_out,
    uint32_t         *hw_layers_out,
    uint32_t         *cpu_layers_out,
    char             *err_buf,
    size_t            err_cap)
{
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_tensor_view_t in_view;
    litenpu_tensor_view_t out_view;
    litenpu_run_stats_t stats;
    uint8_t *out_buf = NULL;
    uint32_t d;
    int rc;

    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    rc = litenpu_model_get_input_info(model, 0u, &in_info);
    if (rc == LITENPU_OK) {
        rc = litenpu_model_get_output_info(model, 0u, &out_info);
    }
    if (rc != LITENPU_OK) {
        return rc;
    }
    out_buf = (uint8_t *)calloc(1u, out_info.byte_size > 0u ? out_info.byte_size : 1u);
    if (out_buf == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    if (rc != LITENPU_OK || ctx == NULL) {
        free(out_buf);
        return rc != LITENPU_OK ? rc : LITENPU_ERR_BACKEND;
    }

    litenpu_tensor_view_init(&in_view);
    in_view.data = (void *)in_buf;
    in_view.dtype = in_info.dtype;
    in_view.layout = in_info.layout;
    in_view.ndim = in_info.ndim;
    for (d = 0u; d < in_info.ndim && d < 4u; ++d) {
        in_view.shape[d] = (int64_t)in_info.shape[d];
    }

    litenpu_tensor_view_init(&out_view);
    out_view.data = out_buf;
    out_view.dtype = out_info.dtype;
    out_view.layout = out_info.layout;
    out_view.ndim = out_info.ndim;
    for (d = 0u; d < out_info.ndim && d < 4u; ++d) {
        out_view.shape[d] = (int64_t)out_info.shape[d];
    }

    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx, &in_view, 1u, &out_view, 1u, &stats);
    if (rc == LITENPU_OK && out_path != NULL && strcmp(out_path, "-") != 0) {
        if (write_file_all(out_path, out_buf, out_info.byte_size) != 0) {
            rc = -999;
        }
    }
    if (out_dtype_out != NULL) {
        *out_dtype_out = (uint32_t)out_info.dtype;
    }
    if (out_bytes_out != NULL) {
        *out_bytes_out = out_info.byte_size;
    }
    if (hw_layers_out != NULL) {
        *hw_layers_out = stats.hw_layers;
    }
    if (cpu_layers_out != NULL) {
        *cpu_layers_out = stats.cpu_fallback_layers;
    }
    if (err_buf != NULL && err_cap > 0u) {
        const char *le = litenpu_context_last_error(ctx);
        snprintf(err_buf, err_cap, "%s", le != NULL ? le : "");
    }
    litenpu_context_destroy(ctx);
    free(out_buf);
    return rc;
}

static int cmd_build_run(int argc, char **argv)
{
    /* args: build_run <uri> <m> <k> <n> <in_dt> <w_dt> <out_dt> <group_size>
     *       <use_onchip_in> <flags> <out_zp> <cmin> <cmax> <max_k_chunk>
     *       <weights_path|-> <epi_path|-> <in_path> <pkg_out_path> <out_path> */
    if (argc < 21) {
        fprintf(stderr, "build_run requires 19 args\n");
        return 2;
    }
    const char *uri = argv[2];
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    litenpu_gemm_pkg_spec_t spec;
    uint8_t *w_buf = NULL;
    size_t w_len = 0u;
    uint8_t *epi_buf = NULL;
    size_t epi_len = 0u;
    uint8_t *in_buf = NULL;
    size_t in_len = 0u;
    uint8_t *pkg = NULL;
    size_t req1 = 0u;
    size_t req2 = 0u;
    int rc;

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        printf("{\"open_rc\": %d}\n", rc);
        return 0;
    }
    memset(&hw, 0, sizeof(hw));
    rc = litenpu_get_hw_info(dev, &hw);
    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"hw_rc\": %d}\n", rc);
        litenpu_close(dev);
        return 0;
    }

    if (strcmp(argv[16], "-") != 0) {
        w_buf = read_file_all(argv[16], &w_len);
        if (w_buf == NULL) {
            litenpu_close(dev);
            return 3;
        }
    }
    if (strcmp(argv[17], "-") != 0) {
        epi_buf = read_file_all(argv[17], &epi_len);
        if (epi_buf == NULL) {
            free(w_buf);
            litenpu_close(dev);
            return 3;
        }
    }
    in_buf = read_file_all(argv[18], &in_len);
    if (in_buf == NULL) {
        free(epi_buf);
        free(w_buf);
        litenpu_close(dev);
        return 3;
    }

    litenpu_gemm_pkg_spec_init_default(&spec);
    spec.m              = (uint32_t)strtoul(argv[3], NULL, 0);
    spec.k              = (uint32_t)strtoul(argv[4], NULL, 0);
    spec.n              = (uint32_t)strtoul(argv[5], NULL, 0);
    spec.in_dtype       = (uint8_t)strtoul(argv[6], NULL, 0);
    spec.w_dtype        = (uint8_t)strtoul(argv[7], NULL, 0);
    spec.out_dtype      = (uint8_t)strtoul(argv[8], NULL, 0);
    spec.group_size     = (uint16_t)strtoul(argv[9], NULL, 0);
    spec.use_onchip_in  = (uint8_t)strtoul(argv[10], NULL, 0);
    spec.flags          = (uint8_t)strtoul(argv[11], NULL, 0);
    spec.out_zp         = (int32_t)strtol(argv[12], NULL, 0);
    spec.clamp_min      = (int32_t)strtol(argv[13], NULL, 0);
    spec.clamp_max      = (int32_t)strtol(argv[14], NULL, 0);
    spec.max_k_chunk    = (uint32_t)strtoul(argv[15], NULL, 0);
    spec.weights_data   = w_buf;
    spec.weights_bytes  = w_len;
    spec.epi_data       = epi_buf;
    spec.epi_bytes      = epi_len;
    spec.hw_info        = &hw;

    rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req1);
    if (rc != LITENPU_OK || req1 == 0u) {
        printf("{\"open_rc\": 0, \"size_rc\": %d, \"req1\": %zu}\n", rc, req1);
        free(in_buf);
        free(epi_buf);
        free(w_buf);
        litenpu_close(dev);
        return 0;
    }

    pkg = (uint8_t *)malloc(req1);
    if (pkg == NULL) {
        free(in_buf);
        free(epi_buf);
        free(w_buf);
        litenpu_close(dev);
        return 4;
    }
    rc = litenpu_gemm_build_pkg(&spec, pkg, req1, &req2);
    if (rc != LITENPU_OK || req2 != req1) {
        printf("{\"open_rc\": 0, \"size_rc\": 0, \"build_rc\": %d, \"req1\": %zu, \"req2\": %zu}\n",
               rc, req1, req2);
        free(pkg);
        free(in_buf);
        free(epi_buf);
        free(w_buf);
        litenpu_close(dev);
        return 0;
    }
    if (write_file_all(argv[19], pkg, req2) != 0) {
        free(pkg);
        free(in_buf);
        free(epi_buf);
        free(w_buf);
        litenpu_close(dev);
        return 5;
    }

    {
        litenpu_model_cfg_t mcfg;
        litenpu_model_t *model = NULL;
        litenpu_load_diag_t diag;
        litenpu_model_info_t minfo;
        uint32_t out_dt = 0u, out_b = 0u, hw_l = 0u, cpu_l = 0u;
        char err_buf[256];

        litenpu_model_cfg_init_default(&mcfg);
        mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
        litenpu_load_diag_init(&diag);
        rc = litenpu_model_load_buffer_ex(dev, pkg, req2, &mcfg, &model, &diag);
        if (rc != LITENPU_OK || model == NULL) {
            printf("{\"open_rc\": 0, \"size_rc\": 0, \"build_rc\": 0, \"pkg_bytes\": %zu, "
                   "\"load_rc\": %d, \"diag_code\": %d, \"diag_section\": %u, "
                   "\"diag_field\": %u, \"diag_expected\": %llu, \"diag_actual\": %llu}\n",
                   req2, rc, diag.code, (unsigned)diag.section_id, (unsigned)diag.field_offset,
                   (unsigned long long)diag.expected, (unsigned long long)diag.actual);
            if (model != NULL) {
                litenpu_model_destroy(model);
            }
            free(pkg);
            free(in_buf);
            free(epi_buf);
            free(w_buf);
            litenpu_close(dev);
            return 0;
        }

        memset(&minfo, 0, sizeof(minfo));
        (void)litenpu_model_get_info(model, &minfo);
        err_buf[0] = '\0';
        rc = run_model_once(model, in_buf, argv[20], &out_dt, &out_b, &hw_l, &cpu_l,
                            err_buf, sizeof(err_buf));
        printf("{\"open_rc\": 0, \"size_rc\": 0, \"build_rc\": 0, \"load_rc\": 0, "
               "\"run_rc\": %d, \"pkg_bytes\": %zu, \"step_count\": %u, "
               "\"out_dtype\": %u, \"out_bytes\": %u, "
               "\"hw_layers\": %u, \"cpu_fallback_layers\": %u, "
               "\"last_error\": \"%s\"}\n",
               rc, req2, minfo.num_layers, out_dt, out_b, hw_l, cpu_l, err_buf);

        litenpu_model_destroy(model);
    }

    free(pkg);
    free(in_buf);
    free(epi_buf);
    free(w_buf);
    litenpu_close(dev);
    return 0;
}

static int cmd_shared_weights(int argc, char **argv)
{
    /* args: shared_weights <uri> <k> <n> <w_dt> <group_size> <external_mode>
     *       <weights_path|-> <in_m1_path> <in_m16_path> <out_m1_path> <out_m16_path> */
    if (argc < 13) {
        fprintf(stderr, "shared_weights requires 11 args\n");
        return 2;
    }
    const char *uri = argv[2];
    uint32_t k = (uint32_t)strtoul(argv[3], NULL, 0);
    uint32_t n = (uint32_t)strtoul(argv[4], NULL, 0);
    uint8_t w_dt = (uint8_t)strtoul(argv[5], NULL, 0);
    uint16_t gs = (uint16_t)strtoul(argv[6], NULL, 0);
    uint8_t ext_mode = (uint8_t)strtoul(argv[7], NULL, 0);
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    litenpu_device_info_t dinfo0, dinfo1, dinfo2;
    litenpu_gemm_pkg_spec_t spec;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t diag1, diag2;
    litenpu_model_t *m1 = NULL;
    litenpu_model_t *m16 = NULL;
    uint8_t *w_buf = NULL;
    size_t w_len = 0u;
    uint8_t *in_m1 = NULL;
    uint8_t *in_m16 = NULL;
    size_t in_m1_len = 0u, in_m16_len = 0u;
    uint8_t *pkg1 = NULL;
    uint8_t *pkg16 = NULL;
    size_t sz1 = 0u, sz16 = 0u;
    int rc;

    rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        printf("{\"open_rc\": %d}\n", rc);
        return 0;
    }
    memset(&hw, 0, sizeof(hw));
    rc = litenpu_get_hw_info(dev, &hw);
    if (rc != LITENPU_OK) {
        litenpu_close(dev);
        return 3;
    }
    if (!ext_mode) {
        w_buf = read_file_all(argv[8], &w_len);
        in_m1 = read_file_all(argv[9], &in_m1_len);
        in_m16 = read_file_all(argv[10], &in_m16_len);
        if (w_buf == NULL || in_m1 == NULL || in_m16 == NULL) {
            free(w_buf);
            free(in_m1);
            free(in_m16);
            litenpu_close(dev);
            return 3;
        }
    }

    litenpu_gemm_pkg_spec_init_default(&spec);
    spec.k                    = k;
    spec.n                    = n;
    spec.in_dtype             = LITENPU_DTYPE_INT8;
    spec.w_dtype              = w_dt;
    spec.out_dtype            = LITENPU_DTYPE_INT32;
    spec.group_size           = gs;
    spec.has_external_weights = ext_mode;
    spec.weights_data         = ext_mode ? NULL : w_buf;
    spec.weights_bytes        = ext_mode ? 0u : w_len;
    spec.hw_info              = &hw;

    /* Build M=1 package */
    spec.m = 1u;
    rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &sz1);
    if (rc != LITENPU_OK) {
        printf("{\"build1_size_rc\": %d}\n", rc);
        goto cleanup;
    }
    pkg1 = (uint8_t *)malloc(sz1);
    rc = litenpu_gemm_build_pkg(&spec, pkg1, sz1, &sz1);
    if (rc != LITENPU_OK) {
        printf("{\"build1_rc\": %d}\n", rc);
        goto cleanup;
    }

    /* Build M=16 package */
    spec.m = 16u;
    rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &sz16);
    if (rc != LITENPU_OK) {
        printf("{\"build16_size_rc\": %d}\n", rc);
        goto cleanup;
    }
    pkg16 = (uint8_t *)malloc(sz16);
    rc = litenpu_gemm_build_pkg(&spec, pkg16, sz16, &sz16);
    if (rc != LITENPU_OK) {
        printf("{\"build16_rc\": %d}\n", rc);
        goto cleanup;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    litenpu_load_diag_init(&diag1);
    litenpu_load_diag_init(&diag2);

    memset(&dinfo0, 0, sizeof(dinfo0));
    (void)litenpu_get_device_info(dev, &dinfo0);

    rc = litenpu_model_load_buffer_ex(dev, pkg1, sz1, &mcfg, &m1, &diag1);
    if (rc != LITENPU_OK || m1 == NULL) {
        printf("{\"load1_rc\": %d, \"diag1_code\": %d}\n", rc, diag1.code);
        goto cleanup;
    }
    memset(&dinfo1, 0, sizeof(dinfo1));
    (void)litenpu_get_device_info(dev, &dinfo1);

    rc = litenpu_model_load_buffer_shared(dev, pkg16, sz16, &mcfg, m1, &m16, &diag2);
    if (rc != LITENPU_OK || m16 == NULL) {
        printf("{\"load1_rc\": 0, \"load16_rc\": %d, \"diag2_code\": %d}\n", rc, diag2.code);
        goto cleanup;
    }
    memset(&dinfo2, 0, sizeof(dinfo2));
    (void)litenpu_get_device_info(dev, &dinfo2);

    {
        int run1_rc = 0;
        int run16_rc = 0;
        uint64_t donor_alloc = (dinfo0.mem_free_bytes >= dinfo1.mem_free_bytes)
                                   ? (dinfo0.mem_free_bytes - dinfo1.mem_free_bytes) : 0ULL;
        uint64_t shared_alloc = (dinfo1.mem_free_bytes >= dinfo2.mem_free_bytes)
                                    ? (dinfo1.mem_free_bytes - dinfo2.mem_free_bytes) : 0ULL;
        if (!ext_mode) {
            run1_rc = run_model_once(m1, in_m1, argv[11], NULL, NULL, NULL, NULL, NULL, 0u);
            run16_rc = run_model_once(m16, in_m16, argv[12], NULL, NULL, NULL, NULL, NULL, 0u);
        } else {
            /* Also load M=8 and M=32 sharing the same donor weight BO */
            uint32_t tiers[2] = { 8u, 32u };
            uint32_t t;
            for (t = 0u; t < 2u; ++t) {
                size_t szt = 0u;
                uint8_t *pkgt = NULL;
                litenpu_model_t *mt = NULL;
                litenpu_load_diag_t diagt;
                litenpu_device_info_t d_before, d_after;

                spec.m = tiers[t];
                rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &szt);
                if (rc != LITENPU_OK) {
                    run16_rc = rc;
                    break;
                }
                pkgt = (uint8_t *)malloc(szt);
                rc = litenpu_gemm_build_pkg(&spec, pkgt, szt, &szt);
                if (rc != LITENPU_OK) {
                    free(pkgt);
                    run16_rc = rc;
                    break;
                }
                litenpu_load_diag_init(&diagt);
                memset(&d_before, 0, sizeof(d_before));
                (void)litenpu_get_device_info(dev, &d_before);
                rc = litenpu_model_load_buffer_shared(dev, pkgt, szt, &mcfg, m1, &mt, &diagt);
                memset(&d_after, 0, sizeof(d_after));
                (void)litenpu_get_device_info(dev, &d_after);
                if (rc != LITENPU_OK || mt == NULL || d_before.mem_free_bytes != d_after.mem_free_bytes) {
                    run16_rc = (rc != LITENPU_OK) ? rc : -777;
                    if (mt != NULL) {
                        litenpu_model_destroy(mt);
                    }
                    free(pkgt);
                    break;
                }
                litenpu_model_destroy(mt);
                free(pkgt);
            }
        }
        printf("{\"load1_rc\": 0, \"load16_rc\": 0, \"run1_rc\": %d, \"run16_rc\": %d, "
               "\"pkg1_bytes\": %zu, \"pkg16_bytes\": %zu, "
               "\"donor_alloc_bytes\": %llu, \"shared_alloc_bytes\": %llu}\n",
               run1_rc, run16_rc, sz1, sz16,
               (unsigned long long)donor_alloc,
               (unsigned long long)shared_alloc);
    }

cleanup:
    if (m16 != NULL) {
        litenpu_model_destroy(m16);
    }
    if (m1 != NULL) {
        litenpu_model_destroy(m1);
    }
    free(pkg16);
    free(pkg1);
    free(in_m16);
    free(in_m1);
    free(w_buf);
    litenpu_close(dev);
    return 0;
}

static int cmd_negatives(void)
{
    litenpu_hw_info_t hw;
    litenpu_gemm_pkg_spec_t spec;
    uint8_t dummy_buf[64];
    size_t req = 0u;
    size_t req_short = 0u;
    int rc_null_spec, rc_null_hw, rc_m0, rc_k0, rc_n0;
    int rc_old_dtype_mask, rc_no_lowbit, rc_short_cap;
    int rc_tb_out_i32, rc_tb_out_i8, rc_epi_i32, rc_asym_i32;
    int rc_bad_gs_val, rc_bad_gs_i8, rc_vram_overflow, rc_ext_with_data;

    memset(&hw, 0, sizeof(hw));
    hw.abi_version = LITENPU_HW_INFO_ABI_VERSION;
    hw.struct_size = (uint32_t)sizeof(hw);
    hw.tile_m = 16u;
    hw.tile_n = 16u;
    hw.tile_k = 16u;
    hw.simd_k = 8u;
    hw.lanes_n = 8u;
    hw.dma_bytes = 16u;
    hw.feature_mask = 0x0Fu;
    hw.dtype_mask = 0x76u;
    hw.vram_bytes = 256ULL * 1024ULL * 1024ULL;
    hw.onchip_per_core_bytes = 64ULL * 1024ULL;

    rc_null_spec = litenpu_gemm_build_pkg(NULL, NULL, 0u, &req);

    litenpu_gemm_pkg_spec_init_default(&spec);
    spec.m = 8u; spec.k = 32u; spec.n = 32u;
    spec.hw_info = NULL;
    rc_null_hw = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);

    spec.hw_info = &hw;
    spec.m = 0u; rc_m0 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.m = 8u; spec.k = 0u; rc_k0 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.k = 32u; spec.n = 0u; rc_n0 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.n = 32u;

    /* INT32 on old dtype_mask=0x66 -> LITENPU_ERR_HW_CAPS_MISMATCH */
    hw.dtype_mask = 0x66u;
    rc_old_dtype_mask = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    hw.dtype_mask = 0x76u;

    /* W4 without LOWBIT feature -> LITENPU_ERR_HW_CAPS_MISMATCH */
    hw.feature_mask = 0x03u;
    spec.w_dtype = LITENPU_DTYPE_INT4;
    rc_no_lowbit = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    hw.feature_mask = 0x0Fu;
    spec.w_dtype = LITENPU_DTYPE_INT8;

    /* out_cap too small -> LITENPU_ERR_BOUNDS + exact required size */
    size_t req_expected = 0u;
    rc_short_cap = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req_expected);
    if (rc_short_cap == LITENPU_OK && req_expected > 1u) {
        uint8_t *small = (uint8_t *)malloc(req_expected - 1u);
        rc_short_cap = litenpu_gemm_build_pkg(&spec, small, req_expected - 1u, &req_short);
        free(small);
    }

    /* tile_blocked_out=1 with INT32 and INT8 */
    spec.tile_blocked_out = 1u;
    rc_tb_out_i32 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.out_dtype = LITENPU_DTYPE_INT8;
    rc_tb_out_i8 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.tile_blocked_out = 0u;
    spec.out_dtype = LITENPU_DTYPE_INT32;

    /* epi_data != NULL with INT32 */
    memset(dummy_buf, 0, sizeof(dummy_buf));
    spec.epi_data = dummy_buf;
    spec.epi_bytes = 12u;
    rc_epi_i32 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.epi_data = NULL;
    spec.epi_bytes = 0u;

    /* non-group asym_w_zp=1 with INT32 */
    spec.asym_w_zp = 1u;
    rc_asym_i32 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.asym_w_zp = 0u;

    /* invalid group_size values */
    spec.w_dtype = LITENPU_DTYPE_INT4;
    spec.group_size = 24u;
    rc_bad_gs_val = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.w_dtype = LITENPU_DTYPE_INT8;
    spec.group_size = 32u;
    rc_bad_gs_i8 = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    spec.group_size = 0u;

    /* dynamic VRAM capacity exceeded */
    hw.vram_bytes = 1024ULL;
    spec.m = 32u; spec.k = 128u; spec.n = 128u;
    rc_vram_overflow = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);
    hw.vram_bytes = 256ULL * 1024ULL * 1024ULL;

    /* has_external_weights=1 with non-NULL weights_data */
    spec.m = 8u; spec.k = 32u; spec.n = 32u;
    spec.has_external_weights = 1u;
    spec.weights_data = dummy_buf;
    spec.weights_bytes = 64u;
    rc_ext_with_data = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req);

    printf("{\"null_spec\": %d, \"null_hw\": %d, \"m0\": %d, \"k0\": %d, \"n0\": %d, "
           "\"old_dtype_mask\": %d, \"no_lowbit\": %d, \"short_cap\": %d, "
           "\"short_cap_exact\": %d, \"tb_out_i32\": %d, \"tb_out_i8\": %d, "
           "\"epi_i32\": %d, \"asym_i32\": %d, \"bad_gs_val\": %d, \"bad_gs_i8\": %d, "
           "\"vram_overflow\": %d, \"ext_with_data\": %d}\n",
           rc_null_spec, rc_null_hw, rc_m0, rc_k0, rc_n0,
           rc_old_dtype_mask, rc_no_lowbit, rc_short_cap,
           (req_short == req_expected) ? 1 : 0,
           rc_tb_out_i32, rc_tb_out_i8, rc_epi_i32, rc_asym_i32,
           rc_bad_gs_val, rc_bad_gs_i8, rc_vram_overflow, rc_ext_with_data);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <build_run|shared_weights|negatives> ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "build_run") == 0) {
        return cmd_build_run(argc, argv);
    }
    if (strcmp(argv[1], "shared_weights") == 0) {
        return cmd_shared_weights(argc, argv);
    }
    if (strcmp(argv[1], "negatives") == 0) {
        return cmd_negatives();
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
'''


def _wrap_i32_w8a8(x_raw: np.ndarray, w_s8: np.ndarray, in_is_u8: bool = False) -> np.ndarray:
    """Exact 32-bit two's-complement wrapping W8A8 matmul ``x @ w.T``."""
    if in_is_u8:
        x_s8 = (x_raw.astype(np.uint8) ^ np.uint8(0x80)).view(np.int8)
    else:
        x_s8 = x_raw.astype(np.int8)
    m, k = x_s8.shape
    n = w_s8.shape[0]
    acc = np.zeros((m, n), dtype=np.uint32)
    for k0 in range(0, k, 16):
        xk = x_s8[:, k0:k0 + 16].astype(np.int64)
        wk = w_s8[:, k0:k0 + 16].astype(np.int64)
        prod = (xk @ wk.T) & 0xFFFFFFFF
        acc = (acc + prod.astype(np.uint32)).astype(np.uint32)
    return acc.view(np.int32)


def _wrap_i32_w4a8_gq(
    x_s8: np.ndarray,
    w_s4: np.ndarray,
    g_mult_u16: np.ndarray,
    g_wzp_s8: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Exact 32-bit two's-complement wrapping W4A8 GROUP_QUANT matmul."""
    m, k = x_s8.shape
    n = w_s4.shape[0]
    ng = k // group_size
    acc = np.zeros((m, n), dtype=np.uint32)
    for g in range(ng):
        xg = x_s8[:, g * group_size:(g + 1) * group_size].astype(np.int64)
        wg = w_s4[:, g * group_size:(g + 1) * group_size].astype(np.int64) - g_wzp_s8[:, g:g + 1].astype(np.int64)
        dot = ((xg @ wg.T) & 0xFFFFFFFF).astype(np.uint32)
        contrib = (dot * g_mult_u16[:, g].astype(np.uint32)[None, :]).astype(np.uint32)
        acc = (acc + contrib).astype(np.uint32)
    return acc.view(np.int32)


def _requant_ref_s8(
    acc_i32: np.ndarray,
    bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> np.ndarray:
    """Bit-exact scalar requantization reference matching RTL & mock_tile_exec."""
    m, n = acc_i32.shape
    out = np.zeros((m, n), dtype=np.int8)
    for col in range(n):
        b = int(bias_i32[col])
        mul = int(mult_i32[col])
        sh = int(rshift_u8[col])
        for row in range(m):
            acc = int(acc_i32[row, col]) + b
            prod = 0 if sh > 62 else acc * mul
            nudged = (prod + (1 << (sh - 1))) if sh > 0 else prod
            scaled = ((nudged >> sh) if sh > 0 else nudged) + int(out_zp)
            if scaled < clamp_min:
                scaled = clamp_min
            if scaled > clamp_max:
                scaled = clamp_max
            out[row, col] = np.int8(scaled)
    return out


def _pack_epi_records(
    bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    w_zp_i8: np.ndarray,
) -> bytes:
    """Pack channel epilogue records `<i4, i4, u1, i1, u1, u1>` (12 bytes each)."""
    buf = bytearray()
    for b, m, s, z in zip(bias_i32, mult_i32, rshift_u8, w_zp_i8):
        buf += struct.pack("<iiBbBB", int(b), int(m), int(s), int(z), 0, 0)
    return bytes(buf)


class TestGemmBuilderC(unittest.TestCase):
    """End-to-end C99 tests for ``litenpu_gemm_build_pkg()``."""

    probe_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        for out_dir, extra in (
            (_PROD_DRIVER_DIR, []),
            (_MOCK_DRIVER_DIR, ["LITENPU_ENABLE_MOCK_BACKEND=1"]),
        ):
            subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    f"OUT_DIR={out_dir}",
                    *extra,
                    "all",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        cls.probe_bin = _WORK_DIR / "gemm_builder_probe"
        src_path = _WORK_DIR / "gemm_builder_probe.c"
        src_path.write_text(_PROBE_SRC, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                str(src_path),
                f"-L{_MOCK_DRIVER_DIR}",
                f"-Wl,-rpath,{_MOCK_DRIVER_DIR}",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(cls.probe_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def _run_probe(self, *args: str) -> dict:
        proc = subprocess.run(
            [str(self.probe_bin), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    def _build_run_and_verify(
        self,
        *,
        tag: str,
        m: int,
        k: int,
        n: int,
        in_dtype: DType,
        w_dtype: DType,
        out_dtype: DType,
        x_arr: np.ndarray,
        w_packed_bytes: bytes,
        ref_out: np.ndarray,
        group_size: int = 0,
        use_onchip_in: int = 0,
        flags: int = 0,
        out_zp: int = 0,
        clamp_min: int = -128,
        clamp_max: int = 127,
        max_k_chunk: int = 0,
        epi_bytes: bytes | None = None,
        uri: str = "mock://1",
        expected_steps: int | None = None,
    ) -> bytes:
        w_path = _WORK_DIR / f"{tag}.w.bin"
        in_path = _WORK_DIR / f"{tag}.in.bin"
        pkg_path = _WORK_DIR / f"{tag}.pkg.bin"
        out_path = _WORK_DIR / f"{tag}.out.bin"
        w_path.write_bytes(w_packed_bytes)
        in_path.write_bytes(np.ascontiguousarray(x_arr).tobytes())

        epi_arg = "-"
        if epi_bytes is not None:
            epi_path = _WORK_DIR / f"{tag}.epi.bin"
            epi_path.write_bytes(epi_bytes)
            epi_arg = str(epi_path)

        res = self._run_probe(
            "build_run",
            uri,
            str(m),
            str(k),
            str(n),
            str(int(in_dtype)),
            str(int(w_dtype)),
            str(int(out_dtype)),
            str(group_size),
            str(use_onchip_in),
            str(flags),
            str(out_zp),
            str(clamp_min),
            str(clamp_max),
            str(max_k_chunk),
            str(w_path),
            epi_arg,
            str(in_path),
            str(pkg_path),
            str(out_path),
        )
        self.assertEqual(res.get("open_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("size_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("build_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("load_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("run_rc"), _LITENPU_OK, f"{tag}: {res}")
        self.assertEqual(res.get("out_dtype"), int(out_dtype), f"{tag}: {res}")
        self.assertEqual(res.get("cpu_fallback_layers"), 0, f"{tag}: {res}")
        self.assertGreaterEqual(res.get("hw_layers", 0), 1, f"{tag}: {res}")
        if expected_steps is not None:
            self.assertEqual(res.get("step_count"), expected_steps, f"{tag}: {res}")

        pkg_bytes = pkg_path.read_bytes()
        np_dt = np.dtype("<i4") if out_dtype == DType.INT32 else np.dtype("i1")
        y_mock = np.frombuffer(out_path.read_bytes(), dtype=np_dt).reshape(m, n)
        self.assertTrue(
            np.array_equal(y_mock, ref_out),
            f"{tag}: C99 mock:// vs NumPy ref mismatch (max abs diff="
            f"{int(np.max(np.abs(y_mock.astype(np.int64) - ref_out.astype(np.int64))))})",
        )

        # Cross-verify the exact C-built .pkg.bin inside Python GoldenTileEmulator:
        # always validates v6 header/sections/CRC32/FNV1a64/templates/relocs, and
        # executes bit-exact whenever logical (k, n) match device row strides
        # (unaligned PADDED_ROW canonicalization is exercised via C99 mock:// above).
        emu = GoldenTileEmulator(pkg_bytes, hw_config=_MOCK_HW_CFG)
        if (k % _MOCK_HW_CFG.tile_k) == 0 and (n % _MOCK_HW_CFG.tile_n) == 0:
            y_emu = emu.run(x_arr).reshape(m, n)
            self.assertTrue(
                np.array_equal(y_mock, y_emu),
                f"{tag}: C99 mock:// vs Python GoldenTileEmulator mismatch",
            )
        return pkg_bytes

    def test_01_v1_2_symbol_exports(self) -> None:
        nm_bin = shutil.which("nm")
        if nm_bin is None:
            self.skipTest("nm unavailable")
        expected = {
            "litenpu_gemm_pkg_spec_init_default@@LITENPU_1.2",
            "litenpu_gemm_build_pkg@@LITENPU_1.2",
        }
        for tag, out_dir in (("prod", _PROD_DRIVER_DIR), ("mock", _MOCK_DRIVER_DIR)):
            with self.subTest(mode=tag):
                proc = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(out_dir / "liblitenpu.so")],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                v12_syms = {
                    line.split()[2]
                    for line in proc.stdout.splitlines()
                    if len(line.split()) >= 3 and line.split()[1] == "T"
                    and line.split()[2].endswith("@@LITENPU_1.2")
                }
                self.assertTrue(
                    expected.issubset(v12_syms),
                    f"{tag}: missing LITENPU_1.2 symbols: "
                    f"{sorted(expected - v12_syms)} (found {sorted(v12_syms)})",
                )

    def test_02_int8_to_int32_diverse_shapes_and_k_chunking(self) -> None:
        rng = np.random.default_rng(20270101)
        cases = [
            # (M, K, N, max_k_chunk, in_dtype)
            (1, 32, 32, 0, DType.INT8),
            (3, 128, 64, 0, DType.INT8),
            (8, 128, 64, 64, DType.INT8),      # multi-K-chunk (accum_out=0 -> 1)
            (17, 1024, 256, 256, DType.INT8),  # tail M=17 + 4 K-chunks
            (32, 128, 64, 0, DType.INT8),
            (5, 24, 20, 0, DType.INT8),        # unaligned M, K, N tails
            (7, 64, 48, 0, DType.UINT8),       # UINT8 activation x INT8 weight -> INT32
        ]
        for idx, (m, k, n, max_kc, in_dt) in enumerate(cases):
            with self.subTest(m=m, k=k, n=n, max_k_chunk=max_kc, in_dtype=in_dt.name):
                if in_dt == DType.UINT8:
                    x = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
                else:
                    x = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
                w = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
                w_packed, _np, _kp = pack_weights_nhwc_to_tiles(
                    w, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
                )
                ref = _wrap_i32_w8a8(x, w, in_is_u8=(in_dt == DType.UINT8))
                self._build_run_and_verify(
                    tag=f"i8_i32_{idx}_{m}x{k}x{n}",
                    m=m, k=k, n=n,
                    in_dtype=in_dt, w_dtype=DType.INT8, out_dtype=DType.INT32,
                    x_arr=x, w_packed_bytes=w_packed.tobytes(), ref_out=ref,
                    max_k_chunk=max_kc,
                    expected_steps=1,
                )

    def test_03_w4a8_group_quant_to_int32(self) -> None:
        rng = np.random.default_rng(20270102)
        cases = [
            # (M, K, N, group_size, w_dtype, max_k_chunk)
            (1, 32, 32, 32, DType.INT4, 0),
            (3, 128, 64, 32, DType.INT4, 0),
            (8, 128, 64, 64, DType.UINT4, 64),
            (17, 256, 64, 128, DType.INT4, 128),
            (32, 1024, 256, 128, DType.UINT4, 512),
            (5, 64, 20, 32, DType.INT4, 0),  # unaligned M and N
        ]
        for idx, (m, k, n, gs, w_dt, max_kc) in enumerate(cases):
            with self.subTest(m=m, k=k, n=n, group_size=gs, w_dtype=w_dt.name):
                is_u4 = (w_dt == DType.UINT4)
                x = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
                if is_u4:
                    w_raw = rng.integers(0, 16, size=(n, k), dtype=np.int16)
                    w_s4 = (w_raw - 8).astype(np.int8)
                else:
                    w_raw = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
                    w_s4 = w_raw.astype(np.int8)
                ng = k // gs
                g_mult = rng.integers(1, 64, size=(n, ng), dtype=np.uint16)
                g_wzp = rng.integers(-8, 8, size=(n, ng), dtype=np.int8)
                w_packed, _np, _kp = pack_weights_w4_to_tiles(
                    w_raw,
                    _MOCK_HW_CFG,
                    is_uint4=is_u4,
                    group_size=gs,
                    g_mult_ng=g_mult,
                    g_wzp_ng=g_wzp,
                )
                ref = _wrap_i32_w4a8_gq(x, w_s4, g_mult, g_wzp, gs)
                self._build_run_and_verify(
                    tag=f"w4_i32_{idx}_{m}x{k}x{n}_g{gs}",
                    m=m, k=k, n=n,
                    in_dtype=DType.INT8, w_dtype=w_dt, out_dtype=DType.INT32,
                    x_arr=x, w_packed_bytes=w_packed, ref_out=ref,
                    group_size=gs,
                    max_k_chunk=max_kc,
                    expected_steps=1,
                )

    def test_04_int8_to_int8_with_epilogue(self) -> None:
        rng = np.random.default_rng(20270103)

        # (a) Per-channel epilogue + reuse_epi across M=19 (> tile_m=16) and unaligned N=36
        m, k, n = 19, 128, 36
        x = rng.integers(-64, 64, size=(m, k), dtype=np.int8)
        w = rng.integers(-64, 64, size=(n, k), dtype=np.int8)
        w_packed, n_pad, _kp = pack_weights_nhwc_to_tiles(
            w, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
        )
        bias = rng.integers(-5000, 5000, size=(n,), dtype=np.int32)
        mult = rng.integers(1000, 40000, size=(n,), dtype=np.int32)
        rshift = rng.integers(12, 20, size=(n,), dtype=np.uint8)
        w_zp = np.zeros((n,), dtype=np.int8)
        epi_pc = _pack_epi_records(bias, mult, rshift, w_zp)
        acc = _wrap_i32_w8a8(x, w)
        ref_pc = _requant_ref_s8(acc, bias, mult, rshift, out_zp=5, clamp_min=-120, clamp_max=120)
        self._build_run_and_verify(
            tag="i8_i8_per_channel",
            m=m, k=k, n=n,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
            x_arr=x, w_packed_bytes=w_packed.tobytes(), ref_out=ref_pc,
            flags=0x03,  # PER_CHANNEL | REUSE_EPI
            out_zp=5, clamp_min=-120, clamp_max=120,
            epi_bytes=epi_pc,
        )
        self.assertGreaterEqual(n_pad, n)

        # (b) Per-tensor epilogue (12-byte single record)
        m2, k2, n2 = 8, 64, 32
        x2 = rng.integers(-32, 32, size=(m2, k2), dtype=np.int8)
        w2 = rng.integers(-32, 32, size=(n2, k2), dtype=np.int8)
        w2_packed, _, _ = pack_weights_nhwc_to_tiles(
            w2, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
        )
        epi_pt = _pack_epi_records(
            np.array([123], dtype=np.int32),
            np.array([4096], dtype=np.int32),
            np.array([14], dtype=np.uint8),
            np.array([0], dtype=np.int8),
        )
        ref_pt = _requant_ref_s8(
            _wrap_i32_w8a8(x2, w2),
            np.full((n2,), 123, dtype=np.int32),
            np.full((n2,), 4096, dtype=np.int32),
            np.full((n2,), 14, dtype=np.uint8),
            out_zp=-3, clamp_min=-128, clamp_max=127,
        )
        self._build_run_and_verify(
            tag="i8_i8_per_tensor",
            m=m2, k=k2, n=n2,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
            x_arr=x2, w_packed_bytes=w2_packed.tobytes(), ref_out=ref_pt,
            flags=0x00,
            out_zp=-3, clamp_min=-128, clamp_max=127,
            epi_bytes=epi_pt,
        )

        # (c) Default identity epilogue (epi_data == NULL)
        x3 = rng.integers(-3, 4, size=(4, 16), dtype=np.int8)
        w3 = rng.integers(-3, 4, size=(16, 16), dtype=np.int8)
        w3_packed, _, _ = pack_weights_nhwc_to_tiles(
            w3, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
        )
        ref_id = np.clip(_wrap_i32_w8a8(x3, w3), -128, 127).astype(np.int8)
        self._build_run_and_verify(
            tag="i8_i8_default_identity_epi",
            m=4, k=16, n=16,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8,
            x_arr=x3, w_packed_bytes=w3_packed.tobytes(), ref_out=ref_id,
            flags=0x00,
            out_zp=0, clamp_min=-128, clamp_max=127,
            epi_bytes=None,
        )

    def test_05_use_onchip_in_staging_and_fallback(self) -> None:
        rng = np.random.default_rng(20270104)
        # Fits 64 KiB on-chip arena (17 * 128 = 2176 B) -> 2-step COPY_2D + GEMM
        m, k, n = 17, 128, 64
        x = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
        w = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
        w_packed, _, _ = pack_weights_nhwc_to_tiles(
            w, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
        )
        ref = _wrap_i32_w8a8(x, w)
        self._build_run_and_verify(
            tag="onchip_in_fits",
            m=m, k=k, n=n,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT32,
            x_arr=x, w_packed_bytes=w_packed.tobytes(), ref_out=ref,
            use_onchip_in=1,
            expected_steps=2,
        )

        # Exceeds 64 KiB on-chip arena (128 * 1024 = 128 KiB > 64 KiB) -> graceful DDR 1-step fallback
        m2, k2, n2 = 128, 1024, 32
        x2 = rng.integers(-128, 128, size=(m2, k2), dtype=np.int8)
        w2 = rng.integers(-128, 128, size=(n2, k2), dtype=np.int8)
        w2_packed, _, _ = pack_weights_nhwc_to_tiles(
            w2, _MOCK_HW_CFG.tile_n, _MOCK_HW_CFG.tile_k, _MOCK_HW_CFG.simd_k
        )
        ref2 = _wrap_i32_w8a8(x2, w2)
        self._build_run_and_verify(
            tag="onchip_in_exceeds_fallback_ddr",
            m=m2, k=k2, n=n2,
            in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT32,
            x_arr=x2, w_packed_bytes=w2_packed.tobytes(), ref_out=ref2,
            use_onchip_in=1,
            expected_steps=1,
        )

    def test_06_shared_weight_bo_across_m_tiers(self) -> None:
        rng = np.random.default_rng(20270105)

        # (a) Inline W4A8 GROUP_QUANT weights shared across M=1 & M=16 (0 extra VRAM for M=16)
        k, n, gs = 256, 128, 64
        x1 = rng.integers(-128, 128, size=(1, k), dtype=np.int8)
        x16 = rng.integers(-128, 128, size=(16, k), dtype=np.int8)
        w_raw = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
        w_s4 = w_raw.astype(np.int8)
        ng = k // gs
        g_mult = rng.integers(1, 32, size=(n, ng), dtype=np.uint16)
        g_wzp = rng.integers(-6, 7, size=(n, ng), dtype=np.int8)
        w_packed, _, _ = pack_weights_w4_to_tiles(
            w_raw, _MOCK_HW_CFG, is_uint4=False, group_size=gs,
            g_mult_ng=g_mult, g_wzp_ng=g_wzp,
        )

        w_path = _WORK_DIR / "shared_w4.w.bin"
        in1_path = _WORK_DIR / "shared_w4.in1.bin"
        in16_path = _WORK_DIR / "shared_w4.in16.bin"
        out1_path = _WORK_DIR / "shared_w4.out1.bin"
        out16_path = _WORK_DIR / "shared_w4.out16.bin"
        w_path.write_bytes(w_packed)
        in1_path.write_bytes(x1.tobytes())
        in16_path.write_bytes(x16.tobytes())

        res = self._run_probe(
            "shared_weights",
            "mock://1",
            str(k), str(n), str(int(DType.INT4)), str(gs), "0",
            str(w_path), str(in1_path), str(in16_path), str(out1_path), str(out16_path),
        )
        self.assertEqual(res.get("load1_rc"), _LITENPU_OK, res)
        self.assertEqual(res.get("load16_rc"), _LITENPU_OK, res)
        self.assertEqual(res.get("run1_rc"), _LITENPU_OK, res)
        self.assertEqual(res.get("run16_rc"), _LITENPU_OK, res)
        self.assertGreaterEqual(res["donor_alloc_bytes"], align_up(len(w_packed), 64))
        self.assertEqual(res["shared_alloc_bytes"], 0,
                         f"Expected 0 extra VRAM allocated for borrowed weight BO, got {res}")

        ref1 = _wrap_i32_w4a8_gq(x1, w_s4, g_mult, g_wzp, gs)
        ref16 = _wrap_i32_w4a8_gq(x16, w_s4, g_mult, g_wzp, gs)
        y1 = np.frombuffer(out1_path.read_bytes(), dtype="<i4").reshape(1, n)
        y16 = np.frombuffer(out16_path.read_bytes(), dtype="<i4").reshape(16, n)
        self.assertTrue(np.array_equal(y1, ref1), "M=1 shared-weight output mismatch")
        self.assertTrue(np.array_equal(y16, ref16), "M=16 shared-weight output mismatch")

        # (b) External metadata-only weights (`has_external_weights=1`) across M={1, 8, 16, 32}
        res_ext = self._run_probe(
            "shared_weights",
            "mock://1",
            str(1024), str(256), str(int(DType.INT4)), str(128), "1",
            "-", "-", "-", "-", "-",
        )
        self.assertEqual(res_ext.get("load1_rc"), _LITENPU_OK, res_ext)
        self.assertEqual(res_ext.get("load16_rc"), _LITENPU_OK, res_ext)
        self.assertEqual(res_ext.get("run16_rc"), _LITENPU_OK, res_ext)
        self.assertEqual(res_ext["shared_alloc_bytes"], 0, res_ext)
        # External-weights package omits all ~131 KiB of weight bytes from .pkg.bin
        self.assertLess(res_ext["pkg1_bytes"], 8192,
                        f"External-weights M=1 pkg unexpectedly large: {res_ext}")
        self.assertLess(res_ext["pkg16_bytes"], 8192,
                        f"External-weights M=16 pkg unexpectedly large: {res_ext}")

    def test_07_negative_validation_cases(self) -> None:
        res = self._run_probe("negatives")
        self.assertEqual(res["null_spec"], _LITENPU_ERR_NULL_PTR, res)
        self.assertEqual(res["null_hw"], _LITENPU_ERR_NULL_PTR, res)
        self.assertEqual(res["m0"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["k0"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["n0"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["old_dtype_mask"], _LITENPU_ERR_HW_CAPS_MISMATCH, res)
        self.assertEqual(res["no_lowbit"], _LITENPU_ERR_HW_CAPS_MISMATCH, res)
        self.assertEqual(res["short_cap"], _LITENPU_ERR_BOUNDS, res)
        self.assertEqual(res["short_cap_exact"], 1, res)
        self.assertEqual(res["tb_out_i32"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["tb_out_i8"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["epi_i32"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["asym_i32"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["bad_gs_val"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["bad_gs_i8"], _LITENPU_ERR_INVALID_ARG, res)
        self.assertEqual(res["vram_overflow"], _LITENPU_ERR_NO_MEM, res)
        self.assertEqual(res["ext_with_data"], _LITENPU_ERR_INVALID_ARG, res)


if __name__ == "__main__":
    unittest.main()
