#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 5 tests: Dynamic ``const_bo_offset`` / ``epi_bo_offset`` + ``OP_SET_BASE``
single-fence batch submission (``litenpu_context_run_batch_ext``) & kernel validation.

Covers:
  1. Dynamic ABI symbol exports (``LITENPU_1.2``) in both prod and mock ``liblitenpu.so``.
  2. Standalone freestanding C99 unit tests of ``lp_reloc_binding_validate_space_override()``
     (64B alignment, bounds, 64-bit integer wraparound, dynamic 64 GiB+ ``phys_addr_bits``
     address-fit, read-only enforcement, and invalid space rejection).
  3. End-to-end ``mock://`` MoE Slab BO tests (``E=8`` packed experts in 1 Slab BO,
     single-expert template via ``litenpu_gemm_build_pkg(has_external_weights=1)``):
       * ``W4A8 -> INT32`` (``INT4`` & ``UINT4`` group-quant)
       * ``INT8 -> INT32``
       * ``INT8 -> INT8`` with per-expert ``epi_bo_offset`` inside 1 Epilogue Slab BO
       * Random Top-K (``K=4``, ``K=8``) batches (direct BO views, host-pointer views,
         shared-X and distinct-X, implicit ``flags=0`` override, default-BO untouched check)
       * 0-ULP bit-exact match vs 8 standalone models AND NumPy reference
       * Single batch submit + single Fence (``submitted_jobs`` delta == 1,
         ``completed_jobs`` delta == 1, ``failed_jobs`` delta == 0)
       * Batch vs serial latency speedup check
  4. Full public API security negatives on ``mock://`` (alignment, OOB, 64-bit wrap,
     NULL BO with override flag, non-zero offset with NULL BO, bad flags/reserved0,
     foreign-device BO) with zero failed hardware jobs.
  5. Live FPGA ``npu://`` hardware verification (runs automatically when the
     NPU character device node is accessible):
       * Dynamic ``litenpu_get_hw_info()`` geometry adaptation (never hardcoded!)
       * ``E=8`` Slab BO (both ``DEVICE_ONLY`` and ``HOST_RW``) + ``K=8`` single-fence
         ``OP_SET_BASE`` batch execution with 0-ULP bit-exact match & latency speedup
       * Public API negatives + direct Linux NPU UAPI ioctl security probes
         (misaligned offset -> ``EINVAL``, OOB/wrap -> ``EACCES``, malicious WRITE to
         ``NPU_SPACE_WEIGHTS`` or ``NPU_SPACE_LUT`` -> ``EACCES``, ``failed_jobs == 0``).
"""

from __future__ import annotations

import json
import os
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
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles  # noqa: E402

# Public `litenpu.h` status codes
_LITENPU_OK = 0
_LITENPU_ERR_NULL_PTR = -1
_LITENPU_ERR_ALIGNMENT = -2
_LITENPU_ERR_BOUNDS = -14
_LITENPU_ERR_INVALID_ARG = -19

# Feature / dtype capability bits
_FEAT_LOWBIT = 1 << 3
_DTYPE_BIT_INT8 = 1 << int(DType.INT8)
_DTYPE_BIT_INT32 = 1 << int(DType.INT32)

_WORK_DIR = Path(get_build_dir("test_tmp", "batch_const_offset"))
_MOCK_DRIVER_DIR = Path(get_build_dir("driver_mock"))
_PROD_DRIVER_DIR = Path(get_build_dir("driver_prod"))

_NPU_DEV_PATH = os.environ.get("LITENPU_NPU_DEV_NODE") or os.path.join(os.sep, "dev", "npu")
_HAS_LIVE_NPU = os.path.exists(_NPU_DEV_PATH) and os.access(_NPU_DEV_PATH, os.R_OK | os.W_OK)

_BATCH_PROBE_SRC = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu.h"

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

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

static int parse_u64_csv(const char *csv, uint64_t *out, uint32_t max_n, uint32_t *count_out)
{
    uint32_t n = 0u;
    const char *p = csv;
    if (csv == NULL || csv[0] == '\0' || strcmp(csv, "-") == 0) {
        *count_out = 0u;
        return 0;
    }
    while (*p != '\0') {
        char *end = NULL;
        unsigned long long v = strtoull(p, &end, 0);
        if (end == p || n >= max_n) {
            return -1;
        }
        out[n++] = (uint64_t)v;
        if (*end == ',') {
            p = end + 1;
        } else if (*end == '\0') {
            break;
        } else {
            return -1;
        }
    }
    *count_out = n;
    return 0;
}

static int build_gemm_pkg_buf(
    const litenpu_hw_info_t *hw,
    uint32_t m, uint32_t k, uint32_t n,
    uint8_t in_dt, uint8_t w_dt, uint8_t out_dt,
    uint16_t group_size, uint8_t flags,
    int32_t out_zp, int32_t cmin, int32_t cmax,
    uint8_t has_external_weights,
    const void *w_data, size_t w_bytes,
    const void *epi_data, size_t epi_bytes,
    uint8_t **pkg_out, size_t *pkg_len_out)
{
    litenpu_gemm_pkg_spec_t spec;
    size_t req1 = 0u;
    size_t req2 = 0u;
    uint8_t *buf;
    int rc;

    litenpu_gemm_pkg_spec_init_default(&spec);
    spec.m                    = m;
    spec.k                    = k;
    spec.n                    = n;
    spec.in_dtype             = in_dt;
    spec.w_dtype              = w_dt;
    spec.out_dtype            = out_dt;
    spec.group_size           = group_size;
    spec.has_external_weights = has_external_weights;
    spec.flags                = flags;
    spec.out_zp               = out_zp;
    spec.clamp_min            = cmin;
    spec.clamp_max            = cmax;
    spec.weights_data         = has_external_weights ? NULL : w_data;
    spec.weights_bytes        = has_external_weights ? 0u : w_bytes;
    spec.epi_data             = epi_data;
    spec.epi_bytes            = epi_bytes;
    spec.hw_info              = hw;

    rc = litenpu_gemm_build_pkg(&spec, NULL, 0u, &req1);
    if (rc != LITENPU_OK || req1 == 0u) {
        return rc != LITENPU_OK ? rc : LITENPU_ERR_INVALID_ARG;
    }
    buf = (uint8_t *)malloc(req1);
    if (buf == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    rc = litenpu_gemm_build_pkg(&spec, buf, req1, &req2);
    if (rc != LITENPU_OK || req2 != req1) {
        free(buf);
        return rc != LITENPU_OK ? rc : LITENPU_ERR_BOUNDS;
    }
    *pkg_out = buf;
    *pkg_len_out = req1;
    return LITENPU_OK;
}

static void init_view_from_info(
    litenpu_tensor_view_t *view,
    const litenpu_io_info_t *info,
    void *host_ptr,
    litenpu_bo_t *bo,
    uint64_t bo_offset)
{
    uint32_t d;
    litenpu_tensor_view_init(view);
    view->data      = host_ptr;
    view->bo        = bo;
    view->bo_offset = bo_offset;
    view->dtype     = info->dtype;
    view->layout    = info->layout;
    view->ndim      = info->ndim;
    for (d = 0u; d < info->ndim && d < 4u; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
}

static int cmd_hw_info(int argc, char **argv)
{
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc;

    if (argc < 3) {
        return 2;
    }
    rc = litenpu_open_uri(argv[2], NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        printf("{\"open_rc\": %d}\n", rc);
        return 0;
    }
    memset(&hw, 0, sizeof(hw));
    rc = litenpu_get_hw_info(dev, &hw);
    printf("{\"open_rc\": 0, \"hw_rc\": %d, \"num_cores\": %u, "
           "\"tile_m\": %u, \"tile_n\": %u, \"tile_k\": %u, "
           "\"simd_k\": %u, \"lanes_n\": %u, \"dma_bytes\": %u, "
           "\"feature_mask\": %u, \"dtype_mask\": %u, "
           "\"vram_bytes\": %llu, \"mem_is_device_local\": %u, "
           "\"phys_addr_bits\": %u}\n",
           rc, hw.num_cores, hw.tile_m, hw.tile_n, hw.tile_k,
           hw.simd_k, hw.lanes_n, hw.dma_bytes,
           hw.feature_mask, hw.dtype_mask,
           (unsigned long long)hw.vram_bytes,
           hw.mem_is_device_local, hw.phys_addr_bits);
    litenpu_close(dev);
    return 0;
}

static int cmd_moe_slab_bench(int argc, char **argv)
{
    /* args:
     *  2: uri
     *  3: m  4: k  5: n
     *  6: in_dt  7: w_dt  8: out_dt  9: group_size  10: gemm_flags
     * 11: out_zp 12: cmin 13: cmax
     * 14: num_experts (E)
     * 15: bo_kind ("host_rw" or "device_only")
     * 16: use_host_io (0=direct BO views, 1=host pointer views)
     * 17: use_implicit_flag0 (0=explicit OVERRIDE flags, 1=flags=0 implicit override)
     * 18: has_external_template (1=has_external_weights=1, 0=inline expert 0 + default untouched check)
     * 19: k_indices_csv (e.g. "3,0,7,2,5,1,6,4")
     * 20: w_slab_path
     * 21: w_offsets_csv
     * 22: w_elem_bytes
     * 23: epi_slab_path ("-" if none)
     * 24: epi_offsets_csv ("-" if none)
     * 25: epi_elem_bytes
     * 26: x_dir (contains x_0.bin .. x_{K-1}.bin)
     * 27: out_dir (writes out_0.bin..out_{K-1}.bin & ref_0.bin..ref_{K-1}.bin)
     * 28: bench_iters (e.g. 16, 0 = skip timing loop)
     */
    if (argc < 29) {
        fprintf(stderr, "moe_slab_bench expects 29 args, got %d\n", argc);
        return 2;
    }
    const char *uri            = argv[2];
    uint32_t m                 = (uint32_t)strtoul(argv[3], NULL, 0);
    uint32_t k                 = (uint32_t)strtoul(argv[4], NULL, 0);
    uint32_t n                 = (uint32_t)strtoul(argv[5], NULL, 0);
    uint8_t in_dt              = (uint8_t)strtoul(argv[6], NULL, 0);
    uint8_t w_dt               = (uint8_t)strtoul(argv[7], NULL, 0);
    uint8_t out_dt             = (uint8_t)strtoul(argv[8], NULL, 0);
    uint16_t group_size        = (uint16_t)strtoul(argv[9], NULL, 0);
    uint8_t gemm_flags         = (uint8_t)strtoul(argv[10], NULL, 0);
    int32_t out_zp             = (int32_t)strtol(argv[11], NULL, 0);
    int32_t cmin               = (int32_t)strtol(argv[12], NULL, 0);
    int32_t cmax               = (int32_t)strtol(argv[13], NULL, 0);
    uint32_t num_experts       = (uint32_t)strtoul(argv[14], NULL, 0);
    int use_device_only        = (strcmp(argv[15], "device_only") == 0) ? 1 : 0;
    int use_host_io            = (int)strtol(argv[16], NULL, 0);
    int use_implicit_flag0     = (int)strtol(argv[17], NULL, 0);
    uint8_t has_ext_tmpl       = (uint8_t)strtoul(argv[18], NULL, 0);
    const char *k_indices_csv  = argv[19];
    const char *w_slab_path    = argv[20];
    const char *w_offsets_csv  = argv[21];
    size_t w_elem_bytes        = (size_t)strtoull(argv[22], NULL, 0);
    const char *epi_slab_path  = argv[23];
    const char *epi_offsets_csv= argv[24];
    size_t epi_elem_bytes      = (size_t)strtoull(argv[25], NULL, 0);
    const char *x_dir          = argv[26];
    const char *out_dir        = argv[27];
    uint32_t bench_iters       = (uint32_t)strtoul(argv[28], NULL, 0);

    uint64_t k_indices[32];
    uint64_t w_offsets[32];
    uint64_t epi_offsets[32];
    uint32_t num_k = 0u, num_w_off = 0u, num_epi_off = 0u;
    int has_epi = (strcmp(epi_slab_path, "-") != 0) ? 1 : 0;

    if (parse_u64_csv(k_indices_csv, k_indices, 32u, &num_k) != 0 ||
        parse_u64_csv(w_offsets_csv, w_offsets, 32u, &num_w_off) != 0 ||
        parse_u64_csv(epi_offsets_csv, epi_offsets, 32u, &num_epi_off) != 0) {
        fprintf(stderr, "invalid csv args\n");
        return 2;
    }
    if (num_k == 0u || num_w_off != num_experts || (has_epi && num_epi_off != num_experts)) {
        fprintf(stderr, "count mismatch\n");
        return 2;
    }

    size_t w_slab_len = 0u;
    uint8_t *w_slab = read_file_all(w_slab_path, &w_slab_len);
    size_t epi_slab_len = 0u;
    uint8_t *epi_slab = has_epi ? read_file_all(epi_slab_path, &epi_slab_len) : NULL;
    if (w_slab == NULL || (has_epi && epi_slab == NULL)) {
        fprintf(stderr, "failed reading slab files\n");
        free(w_slab);
        free(epi_slab);
        return 3;
    }

    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc = litenpu_open_uri(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        printf("{\"open_rc\": %d}\n", rc);
        free(w_slab);
        free(epi_slab);
        return 0;
    }
    memset(&hw, 0, sizeof(hw));
    rc = litenpu_get_hw_info(dev, &hw);
    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"hw_rc\": %d}\n", rc);
        litenpu_close(dev);
        free(w_slab);
        free(epi_slab);
        return 0;
    }

    /* 1. Build 1 shared template model */
    uint8_t *tmpl_pkg = NULL;
    size_t tmpl_pkg_len = 0u;
    const void *tmpl_w = has_ext_tmpl ? NULL : (const void *)(w_slab + w_offsets[0]);
    const void *tmpl_e = has_epi ? (const void *)(epi_slab + epi_offsets[0]) : NULL;
    rc = build_gemm_pkg_buf(&hw, m, k, n, in_dt, w_dt, out_dt, group_size, gemm_flags,
                            out_zp, cmin, cmax, has_ext_tmpl,
                            tmpl_w, w_elem_bytes, tmpl_e, has_epi ? epi_elem_bytes : 0u,
                            &tmpl_pkg, &tmpl_pkg_len);
    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"tmpl_build_rc\": %d}\n", rc);
        litenpu_close(dev);
        free(w_slab);
        free(epi_slab);
        return 0;
    }

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    litenpu_model_t *tmpl_model = NULL;
    litenpu_load_diag_t diag;
    memset(&diag, 0, sizeof(diag));
    rc = litenpu_model_load_buffer_ex(dev, tmpl_pkg, tmpl_pkg_len, &mcfg, &tmpl_model, &diag);
    if (rc != LITENPU_OK || tmpl_model == NULL) {
        printf("{\"open_rc\": 0, \"tmpl_load_rc\": %d, \"diag_code\": %u}\n", rc, diag.code);
        free(tmpl_pkg);
        litenpu_close(dev);
        free(w_slab);
        free(epi_slab);
        return 0;
    }

    litenpu_io_info_t in_info, out_info;
    memset(&in_info, 0, sizeof(in_info));
    memset(&out_info, 0, sizeof(out_info));
    (void)litenpu_model_get_input_info(tmpl_model, 0u, &in_info);
    (void)litenpu_model_get_output_info(tmpl_model, 0u, &out_info);

    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    litenpu_context_t *tmpl_ctx = NULL;
    rc = litenpu_model_create_context(tmpl_model, &ccfg, &tmpl_ctx);
    if (rc != LITENPU_OK || tmpl_ctx == NULL) {
        printf("{\"open_rc\": 0, \"tmpl_ctx_rc\": %d}\n", rc);
        litenpu_model_destroy(tmpl_model);
        free(tmpl_pkg);
        litenpu_close(dev);
        free(w_slab);
        free(epi_slab);
        return 0;
    }

    /* 2. Allocate 1 Weight Slab BO (+ optional 1 Epilogue Slab BO) */
    uint32_t slab_bo_flags = use_device_only ? LITENPU_BO_FLAG_DEVICE_ONLY : 0u;
    litenpu_bo_t *w_slab_bo = NULL;
    litenpu_bo_t *epi_slab_bo = NULL;
    rc = litenpu_bo_alloc_ex(dev, LITENPU_BO_WEIGHTS, (uint64_t)w_slab_len, 64ULL, slab_bo_flags, &w_slab_bo);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_write(dev, w_slab_bo, 0ULL, w_slab, (uint64_t)w_slab_len);
    }
    if (rc == LITENPU_OK && has_epi) {
        rc = litenpu_bo_alloc_ex(dev, LITENPU_BO_WEIGHTS, (uint64_t)epi_slab_len, 64ULL, slab_bo_flags, &epi_slab_bo);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_write(dev, epi_slab_bo, 0ULL, epi_slab, (uint64_t)epi_slab_len);
        }
    }
    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"slab_bo_rc\": %d}\n", rc);
        if (epi_slab_bo) (void)litenpu_bo_free(dev, epi_slab_bo);
        if (w_slab_bo) (void)litenpu_bo_free(dev, w_slab_bo);
        litenpu_context_destroy(tmpl_ctx);
        litenpu_model_destroy(tmpl_model);
        free(tmpl_pkg);
        litenpu_close(dev);
        free(w_slab);
        free(epi_slab);
        return 0;
    }

    /* 3. Load per-item inputs and prepare direct BO or host-ptr views */
    uint8_t *x_host[32];
    uint8_t *out_host[32];
    litenpu_bo_t *in_bos[32];
    litenpu_bo_t *out_bos[32];
    litenpu_tensor_view_t in_views[32];
    litenpu_tensor_view_t out_views[32];
    litenpu_batch_item_ext_t items[32];
    memset(x_host, 0, sizeof(x_host));
    memset(out_host, 0, sizeof(out_host));
    memset(in_bos, 0, sizeof(in_bos));
    memset(out_bos, 0, sizeof(out_bos));

    for (uint32_t i = 0u; i < num_k; ++i) {
        char path[512];
        size_t x_len = 0u;
        snprintf(path, sizeof(path), "%s/x_%u.bin", x_dir, i);
        x_host[i] = read_file_all(path, &x_len);
        out_host[i] = (uint8_t *)calloc(1u, out_info.byte_size > 0u ? out_info.byte_size : 1u);
        if (x_host[i] == NULL || out_host[i] == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            break;
        }
        if (!use_host_io) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_info.byte_size, &in_bos[i]);
            if (rc == LITENPU_OK) {
                rc = litenpu_bo_write(dev, in_bos[i], 0ULL, x_host[i], (uint64_t)in_info.byte_size);
            }
            if (rc == LITENPU_OK) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_info.byte_size, &out_bos[i]);
            }
            if (rc != LITENPU_OK) {
                break;
            }
            init_view_from_info(&in_views[i], &in_info, NULL, in_bos[i], 0ULL);
            init_view_from_info(&out_views[i], &out_info, NULL, out_bos[i], 0ULL);
        } else {
            init_view_from_info(&in_views[i], &in_info, x_host[i], NULL, 0ULL);
            init_view_from_info(&out_views[i], &out_info, out_host[i], NULL, 0ULL);
        }

        uint32_t exp_idx = (uint32_t)k_indices[i];
        litenpu_batch_item_ext_init_default(&items[i]);
        items[i].base.inputs      = &in_views[i];
        items[i].base.num_in      = 1u;
        items[i].base.outputs     = &out_views[i];
        items[i].base.num_out     = 1u;
        items[i].const_bo         = w_slab_bo;
        items[i].const_bo_offset  = w_offsets[exp_idx];
        items[i].flags            = use_implicit_flag0 ? 0u : (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
        if (has_epi) {
            items[i].epi_bo        = epi_slab_bo;
            items[i].epi_bo_offset = epi_offsets[exp_idx];
            if (!use_implicit_flag0) {
                items[i].flags |= (uint32_t)LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
            }
        }
    }

    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"io_prep_rc\": %d}\n", rc);
        goto cleanup_all;
    }

    /* Optional: if inline template (expert 0), capture default run BEFORE run_batch_ext */
    uint8_t *def_before = NULL;
    uint8_t *def_after = NULL;
    int default_untouched_ok = 1;
    if (!has_ext_tmpl) {
        litenpu_tensor_view_t d_in, d_out;
        litenpu_run_stats_t d_st;
        def_before = (uint8_t *)calloc(1u, out_info.byte_size);
        def_after  = (uint8_t *)calloc(1u, out_info.byte_size);
        init_view_from_info(&d_in, &in_info, x_host[0], NULL, 0ULL);
        init_view_from_info(&d_out, &out_info, def_before, NULL, 0ULL);
        rc = litenpu_context_run(tmpl_ctx, &d_in, 1u, &d_out, 1u, &d_st);
        if (rc != LITENPU_OK) {
            default_untouched_ok = 0;
        }
    }

    /* 4. Single-fence batch run + device stats delta check */
    litenpu_device_stats_t st_before, st_after;
    litenpu_run_stats_t batch_stats;
    memset(&st_before, 0, sizeof(st_before));
    memset(&st_after, 0, sizeof(st_after));
    memset(&batch_stats, 0, sizeof(batch_stats));

    (void)litenpu_get_device_stats(dev, &st_before);
    int batch_rc = litenpu_context_run_batch_ext(tmpl_ctx, items, num_k, &batch_stats);
    (void)litenpu_get_device_stats(dev, &st_after);

    uint64_t delta_submitted = st_after.submitted_jobs - st_before.submitted_jobs;
    uint64_t delta_completed = st_after.completed_jobs - st_before.completed_jobs;
    uint64_t delta_failed    = st_after.failed_jobs    - st_before.failed_jobs;
    const char *last_err = litenpu_context_last_error(tmpl_ctx);

    if (batch_rc == LITENPU_OK) {
        for (uint32_t i = 0u; i < num_k; ++i) {
            char path[512];
            if (!use_host_io) {
                (void)litenpu_bo_read(dev, out_bos[i], 0ULL, out_host[i], (uint64_t)out_info.byte_size);
            }
            snprintf(path, sizeof(path), "%s/out_%u.bin", out_dir, i);
            (void)write_file_all(path, out_host[i], out_info.byte_size);
        }
    }

    /* Verify default model weights/epi were NOT mutated by run_batch_ext */
    if (!has_ext_tmpl && batch_rc == LITENPU_OK) {
        litenpu_tensor_view_t d_in, d_out;
        litenpu_run_stats_t d_st;
        init_view_from_info(&d_in, &in_info, x_host[0], NULL, 0ULL);
        init_view_from_info(&d_out, &out_info, def_after, NULL, 0ULL);
        rc = litenpu_context_run(tmpl_ctx, &d_in, 1u, &d_out, 1u, &d_st);
        if (rc != LITENPU_OK || memcmp(def_before, def_after, out_info.byte_size) != 0) {
            default_untouched_ok = 0;
        }
    }
    free(def_before);
    free(def_after);

    /* 5. Build E standalone models for 0-ULP reference + serial baseline timing */
    litenpu_model_t *ref_models[32];
    litenpu_context_t *ref_ctxs[32];
    memset(ref_models, 0, sizeof(ref_models));
    memset(ref_ctxs, 0, sizeof(ref_ctxs));
    int ref_rc = LITENPU_OK;

    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint8_t *epkg = NULL;
        size_t epkg_len = 0u;
        ref_rc = build_gemm_pkg_buf(
            &hw, m, k, n, in_dt, w_dt, out_dt, group_size, gemm_flags,
            out_zp, cmin, cmax, 0u,
            w_slab + w_offsets[e], w_elem_bytes,
            has_epi ? (epi_slab + epi_offsets[e]) : NULL,
            has_epi ? epi_elem_bytes : 0u,
            &epkg, &epkg_len);
        if (ref_rc == LITENPU_OK) {
            ref_rc = litenpu_model_load_buffer(dev, epkg, epkg_len, &mcfg, &ref_models[e]);
        }
        free(epkg);
        if (ref_rc == LITENPU_OK) {
            ref_rc = litenpu_model_create_context(ref_models[e], &ccfg, &ref_ctxs[e]);
        }
        if (ref_rc != LITENPU_OK) {
            break;
        }
    }

    if (ref_rc == LITENPU_OK) {
        uint8_t *tmp_out = (uint8_t *)calloc(1u, out_info.byte_size);
        for (uint32_t i = 0u; i < num_k; ++i) {
            uint32_t exp_idx = (uint32_t)k_indices[i];
            litenpu_tensor_view_t r_in, r_out;
            litenpu_run_stats_t r_st;
            char path[512];
            init_view_from_info(&r_in, &in_info, x_host[i], NULL, 0ULL);
            init_view_from_info(&r_out, &out_info, tmp_out, NULL, 0ULL);
            ref_rc = litenpu_context_run(ref_ctxs[exp_idx], &r_in, 1u, &r_out, 1u, &r_st);
            if (ref_rc != LITENPU_OK) {
                break;
            }
            snprintf(path, sizeof(path), "%s/ref_%u.bin", out_dir, i);
            (void)write_file_all(path, tmp_out, out_info.byte_size);
        }
        free(tmp_out);
    }

    /* 6. Latency benchmark: 1x run_batch_ext(K) vs Kx serial context_run() */
    double batch_us = 0.0;
    double serial_us = 0.0;
    double speedup = 0.0;
    if (batch_rc == LITENPU_OK && ref_rc == LITENPU_OK && bench_iters > 0u) {
        litenpu_run_stats_t tmp_st;
        /* Warmup */
        for (uint32_t w = 0u; w < 2u; ++w) {
            (void)litenpu_context_run_batch_ext(tmpl_ctx, items, num_k, &tmp_st);
            for (uint32_t i = 0u; i < num_k; ++i) {
                uint32_t exp_idx = (uint32_t)k_indices[i];
                (void)litenpu_context_run(ref_ctxs[exp_idx], &in_views[i], 1u, &out_views[i], 1u, &tmp_st);
            }
        }
        uint64_t t0 = monotonic_ns();
        for (uint32_t it = 0u; it < bench_iters; ++it) {
            (void)litenpu_context_run_batch_ext(tmpl_ctx, items, num_k, &tmp_st);
        }
        uint64_t t1 = monotonic_ns();
        for (uint32_t it = 0u; it < bench_iters; ++it) {
            for (uint32_t i = 0u; i < num_k; ++i) {
                uint32_t exp_idx = (uint32_t)k_indices[i];
                (void)litenpu_context_run(ref_ctxs[exp_idx], &in_views[i], 1u, &out_views[i], 1u, &tmp_st);
            }
        }
        uint64_t t2 = monotonic_ns();
        batch_us  = (double)(t1 - t0) / (1000.0 * (double)bench_iters);
        serial_us = (double)(t2 - t1) / (1000.0 * (double)bench_iters);
        if (batch_us > 0.0) {
            speedup = serial_us / batch_us;
        }
    }

    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (ref_ctxs[e]) litenpu_context_destroy(ref_ctxs[e]);
        if (ref_models[e]) litenpu_model_destroy(ref_models[e]);
    }

    printf("{\"open_rc\": 0, \"batch_rc\": %d, \"ref_rc\": %d, "
           "\"delta_submitted_jobs\": %llu, \"delta_completed_jobs\": %llu, "
           "\"delta_failed_jobs\": %llu, \"hw_layers\": %u, "
           "\"cpu_fallback_layers\": %u, \"default_untouched_ok\": %d, "
           "\"batch_us\": %.2f, \"serial_us\": %.2f, \"speedup\": %.3f, "
           "\"last_error\": \"%s\"}\n",
           batch_rc, ref_rc,
           (unsigned long long)delta_submitted,
           (unsigned long long)delta_completed,
           (unsigned long long)delta_failed,
           batch_stats.hw_layers,
           batch_stats.cpu_fallback_layers,
           default_untouched_ok,
           batch_us, serial_us, speedup,
           last_err != NULL ? last_err : "");

cleanup_all:
    for (uint32_t i = 0u; i < num_k; ++i) {
        if (out_bos[i]) (void)litenpu_bo_free(dev, out_bos[i]);
        if (in_bos[i]) (void)litenpu_bo_free(dev, in_bos[i]);
        free(out_host[i]);
        free(x_host[i]);
    }
    if (epi_slab_bo) (void)litenpu_bo_free(dev, epi_slab_bo);
    if (w_slab_bo) (void)litenpu_bo_free(dev, w_slab_bo);
    litenpu_context_destroy(tmpl_ctx);
    litenpu_model_destroy(tmpl_model);
    free(tmpl_pkg);
    litenpu_close(dev);
    free(w_slab);
    free(epi_slab);
    return 0;
}

static int cmd_api_negatives(int argc, char **argv)
{
    if (argc < 3) {
        return 2;
    }
    const char *uri = argv[2];
    int test_foreign_bo = (argc >= 4) ? (int)strtol(argv[3], NULL, 0) : 0;

    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc = litenpu_open_uri(uri, NULL, &dev);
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

    uint32_t m = hw.tile_m;
    uint32_t k = hw.tile_k;
    uint32_t n = hw.tile_n;
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t epi_bytes = (size_t)n * 12u;
    uint8_t *w_dummy = (uint8_t *)calloc(1u, w_bytes);
    uint8_t *epi_dummy = (uint8_t *)calloc(1u, epi_bytes);

    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    rc = build_gemm_pkg_buf(&hw, m, k, n,
                            LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                            0u, (uint8_t)LITENPU_GEMM_PKG_FLAG_PER_CHANNEL,
                            0, -128, 127, 0u,
                            w_dummy, w_bytes, epi_dummy, epi_bytes,
                            &pkg, &pkg_len);
    free(w_dummy);
    free(epi_dummy);
    if (rc != LITENPU_OK) {
        printf("{\"open_rc\": 0, \"build_rc\": %d}\n", rc);
        litenpu_close(dev);
        return 0;
    }

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    litenpu_model_t *model = NULL;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    free(pkg);
    if (rc != LITENPU_OK || model == NULL) {
        printf("{\"open_rc\": 0, \"load_rc\": %d}\n", rc);
        litenpu_close(dev);
        return 0;
    }

    litenpu_io_info_t in_info, out_info;
    (void)litenpu_model_get_input_info(model, 0u, &in_info);
    (void)litenpu_model_get_output_info(model, 0u, &out_info);

    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    litenpu_context_t *ctx = NULL;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    if (rc != LITENPU_OK || ctx == NULL) {
        printf("{\"open_rc\": 0, \"ctx_rc\": %d}\n", rc);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return 0;
    }

    /* Allocate 2-slot weight slab & 2-slot epi slab + IO BOs */
    uint64_t w_slot_aligned   = ((uint64_t)w_bytes + 63ULL) & ~63ULL;
    uint64_t epi_slot_aligned = ((uint64_t)epi_bytes + 63ULL) & ~63ULL;
    uint64_t w_bo_size   = w_slot_aligned * 2ULL;
    uint64_t epi_bo_size = epi_slot_aligned * 2ULL;

    litenpu_bo_t *w_bo = NULL, *epi_bo = NULL, *in_bo = NULL, *out_bo = NULL;
    (void)litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_bo_size, &w_bo);
    (void)litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, epi_bo_size, &epi_bo);
    (void)litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_info.byte_size, &in_bo);
    (void)litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_info.byte_size, &out_bo);

    litenpu_tensor_view_t in_v, out_v;
    init_view_from_info(&in_v, &in_info, NULL, in_bo, 0ULL);
    init_view_from_info(&out_v, &out_info, NULL, out_bo, 0ULL);

    litenpu_device_stats_t st0, st1;
    memset(&st0, 0, sizeof(st0));
    memset(&st1, 0, sizeof(st1));
    (void)litenpu_get_device_stats(dev, &st0);

    litenpu_batch_item_ext_t it;
    litenpu_run_stats_t rs;

    /* 1. null ctx / null items / zero items */
    int rc_null_ctx   = litenpu_context_run_batch_ext(NULL, &it, 1u, &rs);
    int rc_null_items = litenpu_context_run_batch_ext(ctx, NULL, 1u, &rs);
    int rc_zero_items = litenpu_context_run_batch_ext(ctx, &it, 0u, &rs);

    /* Helper macro to reset valid item */
#define RESET_ITEM() do { \
    litenpu_batch_item_ext_init_default(&it); \
    it.base.inputs  = &in_v; \
    it.base.num_in  = 1u; \
    it.base.outputs = &out_v; \
    it.base.num_out = 1u; \
} while (0)

    /* 2. Misaligned const_bo_offset (1, 32, 63) */
    RESET_ITEM();
    it.const_bo = w_bo; it.const_bo_offset = 1ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_align_w1 = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.const_bo = w_bo; it.const_bo_offset = 32ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_align_w32 = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.const_bo = w_bo; it.const_bo_offset = 63ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_align_w63 = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 3. Misaligned epi_bo_offset (4) */
    RESET_ITEM();
    it.epi_bo = epi_bo; it.epi_bo_offset = 4ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
    int rc_align_e4 = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 4. OOB const_bo_offset (64B aligned, offset + span > bo_size) */
    RESET_ITEM();
    it.const_bo = w_bo; it.const_bo_offset = w_bo_size - 64ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_oob_w = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 5. OOB epi_bo_offset */
    RESET_ITEM();
    it.epi_bo = epi_bo; it.epi_bo_offset = epi_bo_size - 64ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
    int rc_oob_e = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 6. 64-bit integer wraparound (64B-aligned UINT64_MAX - 63) */
    RESET_ITEM();
    it.const_bo = w_bo; it.const_bo_offset = 0xFFFFFFFFFFFFFFC0ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_wrap_w = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.epi_bo = epi_bo; it.epi_bo_offset = 0xFFFFFFFFFFFFFFC0ULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
    int rc_wrap_e = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 7. OVERRIDE_CONST / OVERRIDE_EPI with NULL BO */
    RESET_ITEM();
    it.const_bo = NULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
    int rc_null_w_flag = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.epi_bo = NULL; it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
    int rc_null_e_flag = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 8. NULL BO with non-zero offset (flags == 0) */
    RESET_ITEM();
    it.const_bo = NULL; it.const_bo_offset = 64ULL; it.flags = 0u;
    int rc_null_w_off = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.epi_bo = NULL; it.epi_bo_offset = 64ULL; it.flags = 0u;
    int rc_null_e_off = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 9. Unknown flag bit & non-zero reserved0 */
    RESET_ITEM();
    it.flags = (1u << 7);
    int rc_bad_flags = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    RESET_ITEM();
    it.reserved0 = 1u;
    int rc_bad_rsvd = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);

    /* 10. Foreign-device BO */
    int rc_foreign_bo = 0;
    if (test_foreign_bo) {
        litenpu_device_t *dev2 = NULL;
        litenpu_bo_t *foreign_bo = NULL;
        if (litenpu_open_uri(uri, NULL, &dev2) == LITENPU_OK && dev2 != NULL) {
            if (litenpu_bo_alloc(dev2, LITENPU_BO_WEIGHTS, w_bo_size, &foreign_bo) == LITENPU_OK) {
                RESET_ITEM();
                it.const_bo = foreign_bo;
                it.const_bo_offset = 0ULL;
                it.flags = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
                rc_foreign_bo = litenpu_context_run_batch_ext(ctx, &it, 1u, &rs);
                (void)litenpu_bo_free(dev2, foreign_bo);
            }
            litenpu_close(dev2);
        }
    }

#undef RESET_ITEM

    (void)litenpu_get_device_stats(dev, &st1);
    uint64_t delta_failed = st1.failed_jobs - st0.failed_jobs;

    printf("{\"open_rc\": 0, \"null_ctx\": %d, \"null_items\": %d, \"zero_items\": %d, "
           "\"align_w1\": %d, \"align_w32\": %d, \"align_w63\": %d, \"align_e4\": %d, "
           "\"oob_w\": %d, \"oob_e\": %d, \"wrap_w\": %d, \"wrap_e\": %d, "
           "\"null_w_flag\": %d, \"null_e_flag\": %d, \"null_w_off\": %d, \"null_e_off\": %d, "
           "\"bad_flags\": %d, \"bad_rsvd\": %d, \"foreign_bo\": %d, "
           "\"delta_failed_jobs\": %llu}\n",
           rc_null_ctx, rc_null_items, rc_zero_items,
           rc_align_w1, rc_align_w32, rc_align_w63, rc_align_e4,
           rc_oob_w, rc_oob_e, rc_wrap_w, rc_wrap_e,
           rc_null_w_flag, rc_null_e_flag, rc_null_w_off, rc_null_e_off,
           rc_bad_flags, rc_bad_rsvd, rc_foreign_bo,
           (unsigned long long)delta_failed);

    (void)litenpu_bo_free(dev, out_bo);
    (void)litenpu_bo_free(dev, in_bo);
    (void)litenpu_bo_free(dev, epi_bo);
    (void)litenpu_bo_free(dev, w_bo);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    return 0;
}

static int cmd_mixed_override_batch(int argc, char **argv)
{
    /* Regression probe for BUG-10:
     *   Case A (INT8 -> INT8 with inline default epilogue):
     *     4-item batch mixing item 0 (epi_bo override), item 1 (epi_bo == NULL default),
     *     item 2 (different epi_bo override), item 3 (const_bo == NULL & epi_bo == NULL).
     *   Case B (INT8 -> INT32 where template has NO LUT):
     *     2-item batch where item 0 passes a valid non-NULL epi_bo (sets bts[0].valid_mask LUT bit)
     *     and item 1 passes epi_bo == NULL, followed by a 2-item batch with epi_bo == NULL for both.
     */
    if (argc < 3) {
        return 2;
    }
    const char *uri = argv[2];
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc = litenpu_open_uri(uri, NULL, &dev);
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

    uint32_t m = hw.tile_m;
    uint32_t k = hw.tile_k * 2u;
    uint32_t n = hw.tile_n;
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t epi_bytes = (size_t)n * 12u;
    size_t in_bytes = (size_t)m * (size_t)k;
    size_t out_i8_bytes = (size_t)m * (size_t)n;
    size_t out_i32_bytes = (size_t)m * (size_t)n * 4u;

    uint8_t *w0 = (uint8_t *)malloc(w_bytes);
    uint8_t *w1 = (uint8_t *)malloc(w_bytes);
    uint8_t *e0 = (uint8_t *)malloc(epi_bytes);
    uint8_t *e1 = (uint8_t *)malloc(epi_bytes);
    uint8_t *e2 = (uint8_t *)malloc(epi_bytes);
    uint8_t *x0 = (uint8_t *)malloc(in_bytes);
    for (size_t i = 0u; i < w_bytes; ++i) {
        w0[i] = (uint8_t)((int8_t)((int)(i % 13u) - 6));
        w1[i] = (uint8_t)((int8_t)((int)((i * 3u + 5u) % 13u) - 6));
    }
    for (uint32_t ch = 0u; ch < n; ++ch) {
        int32_t b0 = (int32_t)(ch * 7u) - 40, b1 = (int32_t)(ch * 11u) + 120, b2 = -(int32_t)(ch * 5u) - 90;
        int32_t m0 = 2048, m1 = 3072, m2 = 4096;
        uint8_t s0 = 15u, s1 = 15u, s2 = 16u;
        uint8_t z = 0u;
        memcpy(e0 + ch * 12u + 0u, &b0, 4u); memcpy(e0 + ch * 12u + 4u, &m0, 4u); e0[ch * 12u + 8u] = s0; e0[ch * 12u + 9u] = z; e0[ch * 12u + 10u] = 0u; e0[ch * 12u + 11u] = 0u;
        memcpy(e1 + ch * 12u + 0u, &b1, 4u); memcpy(e1 + ch * 12u + 4u, &m1, 4u); e1[ch * 12u + 8u] = s1; e1[ch * 12u + 9u] = z; e1[ch * 12u + 10u] = 0u; e1[ch * 12u + 11u] = 0u;
        memcpy(e2 + ch * 12u + 0u, &b2, 4u); memcpy(e2 + ch * 12u + 4u, &m2, 4u); e2[ch * 12u + 8u] = s2; e2[ch * 12u + 9u] = z; e2[ch * 12u + 10u] = 0u; e2[ch * 12u + 11u] = 0u;
    }
    for (size_t i = 0u; i < in_bytes; ++i) {
        x0[i] = (uint8_t)((int8_t)((int)((i * 7u + 1u) % 21u) - 10));
    }

    /* Case A: INT8 -> INT8 model with default inline w0 + e0 */
    uint8_t *pkg_a = NULL;
    size_t pkg_a_len = 0u;
    rc = build_gemm_pkg_buf(&hw, m, k, n, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                            0u, 1u, 0, -128, 127, 0u, w0, w_bytes, e0, epi_bytes, &pkg_a, &pkg_a_len);

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;

    litenpu_model_t *m_a = NULL;
    litenpu_context_t *ctx_a = NULL;
    litenpu_load_diag_t diag;
    memset(&diag, 0, sizeof(diag));
    if (rc == LITENPU_OK) {
        rc = litenpu_model_load_buffer_ex(dev, pkg_a, pkg_a_len, &mcfg, &m_a, &diag);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_model_create_context(m_a, &ccfg, &ctx_a);
    }

    litenpu_bo_t *w_slab_bo = NULL;
    litenpu_bo_t *e_slab_bo = NULL;
    uint64_t w_stride = ((uint64_t)w_bytes + 63ULL) & ~63ULL;
    uint64_t e_stride = ((uint64_t)epi_bytes + 63ULL) & ~63ULL;
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_stride * 2ULL, &w_slab_bo);
        if (rc == LITENPU_OK) {
            (void)litenpu_bo_write(dev, w_slab_bo, 0ULL, w0, (uint64_t)w_bytes);
            (void)litenpu_bo_write(dev, w_slab_bo, w_stride, w1, (uint64_t)w_bytes);
        }
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, e_stride * 3ULL, &e_slab_bo);
        if (rc == LITENPU_OK) {
            (void)litenpu_bo_write(dev, e_slab_bo, 0ULL, e0, (uint64_t)epi_bytes);
            (void)litenpu_bo_write(dev, e_slab_bo, e_stride, e1, (uint64_t)epi_bytes);
            (void)litenpu_bo_write(dev, e_slab_bo, e_stride * 2ULL, e2, (uint64_t)epi_bytes);
        }
    }

    int case_a_rc = rc;
    int case_a_exact = 0;
    uint64_t case_a_delta_sub = 0ULL;
    uint64_t case_a_delta_fail = 0ULL;
    if (rc == LITENPU_OK) {
        litenpu_io_info_t in_info, out_info;
        (void)litenpu_model_get_input_info(m_a, 0u, &in_info);
        (void)litenpu_model_get_output_info(m_a, 0u, &out_info);

        uint8_t *got[4], *ref[4];
        litenpu_tensor_view_t inv[4], outv[4];
        litenpu_batch_item_ext_t items[4];
        for (int i = 0; i < 4; ++i) {
            got[i] = (uint8_t *)calloc(1u, out_i8_bytes);
            ref[i] = (uint8_t *)calloc(1u, out_i8_bytes);
            init_view_from_info(&inv[i], &in_info, x0, NULL, 0ULL);
            init_view_from_info(&outv[i], &out_info, got[i], NULL, 0ULL);
            litenpu_batch_item_ext_init_default(&items[i]);
            items[i].base.inputs  = &inv[i];
            items[i].base.num_in  = 1u;
            items[i].base.outputs = &outv[i];
            items[i].base.num_out = 1u;
        }
        /* Item 0: override const (w1) + epi (e1) */
        items[0].const_bo = w_slab_bo; items[0].const_bo_offset = w_stride;
        items[0].epi_bo   = e_slab_bo; items[0].epi_bo_offset   = e_stride;
        items[0].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST | LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
        /* Item 1: override const (w1) ONLY, epi_bo == NULL (uses model default e0!) */
        items[1].const_bo = w_slab_bo; items[1].const_bo_offset = w_stride;
        items[1].epi_bo   = NULL;      items[1].epi_bo_offset   = 0ULL;
        items[1].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
        /* Item 2: const_bo == NULL (default w0), override epi (e2) */
        items[2].const_bo = NULL;      items[2].const_bo_offset = 0ULL;
        items[2].epi_bo   = e_slab_bo; items[2].epi_bo_offset   = e_stride * 2ULL;
        items[2].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
        /* Item 3: both NULL (default w0 + default e0) */
        items[3].const_bo = NULL;      items[3].epi_bo = NULL;
        items[3].flags    = 0u;

        litenpu_device_stats_t st0, st1;
        litenpu_run_stats_t bst;
        memset(&st0, 0, sizeof(st0)); memset(&st1, 0, sizeof(st1)); memset(&bst, 0, sizeof(bst));
        (void)litenpu_get_device_stats(dev, &st0);
        case_a_rc = litenpu_context_run_batch_ext(ctx_a, items, 4u, &bst);
        (void)litenpu_get_device_stats(dev, &st1);
        case_a_delta_sub  = st1.submitted_jobs - st0.submitted_jobs;
        case_a_delta_fail = st1.failed_jobs    - st0.failed_jobs;

        if (case_a_rc == LITENPU_OK) {
            const uint8_t *rw[4] = { w1, w1, w0, w0 };
            const uint8_t *re[4] = { e1, e0, e2, e0 };
            case_a_exact = 1;
            for (int i = 0; i < 4; ++i) {
                uint8_t *rpkg = NULL; size_t rpkg_len = 0u;
                litenpu_model_t *rm = NULL; litenpu_context_t *rctx = NULL;
                int rrc = build_gemm_pkg_buf(&hw, m, k, n, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                                             0u, 1u, 0, -128, 127, 0u, rw[i], w_bytes, re[i], epi_bytes, &rpkg, &rpkg_len);
                if (rrc == LITENPU_OK) rrc = litenpu_model_load_buffer_ex(dev, rpkg, rpkg_len, &mcfg, &rm, &diag);
                if (rrc == LITENPU_OK) rrc = litenpu_model_create_context(rm, &ccfg, &rctx);
                if (rrc == LITENPU_OK) {
                    litenpu_tensor_view_t r_in, r_out;
                    litenpu_run_stats_t rst;
                    init_view_from_info(&r_in, &in_info, x0, NULL, 0ULL);
                    init_view_from_info(&r_out, &out_info, ref[i], NULL, 0ULL);
                    rrc = litenpu_context_run(rctx, &r_in, 1u, &r_out, 1u, &rst);
                }
                if (rrc != LITENPU_OK || memcmp(got[i], ref[i], out_i8_bytes) != 0) {
                    case_a_exact = 0;
                }
                if (rctx) litenpu_context_destroy(rctx);
                if (rm) litenpu_model_destroy(rm);
                free(rpkg);
            }
        }
        for (int i = 0; i < 4; ++i) { free(got[i]); free(ref[i]); }
    }

    /* Case B: INT8 -> INT32 model (no LUT in template -> runner->bindings does NOT bind LUT).
     * Item 0 passes non-NULL epi_bo (sets bts[0].valid_mask LUT bit!), item 1 passes epi_bo == NULL. */
    int case_b_skipped = 0;
    int case_b_rc1 = 0, case_b_rc2 = 0, case_b_exact = 0;
    uint64_t case_b_delta_sub1 = 0ULL, case_b_delta_sub2 = 0ULL, case_b_delta_fail = 0ULL;
    if ((hw.dtype_mask & (1u << LITENPU_DTYPE_INT32)) == 0u) {
        case_b_skipped = 1;
    } else {
        uint8_t *pkg_b = NULL; size_t pkg_b_len = 0u;
        litenpu_model_t *m_b = NULL; litenpu_context_t *ctx_b = NULL;
        int brc = build_gemm_pkg_buf(&hw, m, k, n, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT32,
                                     0u, 0u, 0, -128, 127, 0u, w0, w_bytes, NULL, 0u, &pkg_b, &pkg_b_len);
        if (brc == LITENPU_OK) brc = litenpu_model_load_buffer_ex(dev, pkg_b, pkg_b_len, &mcfg, &m_b, &diag);
        if (brc == LITENPU_OK) brc = litenpu_model_create_context(m_b, &ccfg, &ctx_b);
        case_b_rc1 = brc;
        if (brc == LITENPU_OK) {
            litenpu_io_info_t in_info, out_info;
            (void)litenpu_model_get_input_info(m_b, 0u, &in_info);
            (void)litenpu_model_get_output_info(m_b, 0u, &out_info);

            uint8_t *got1[2], *got2[2];
            litenpu_tensor_view_t inv[2], outv1[2], outv2[2];
            litenpu_batch_item_ext_t items1[2], items2[2];
            for (int i = 0; i < 2; ++i) {
                got1[i] = (uint8_t *)calloc(1u, out_i32_bytes);
                got2[i] = (uint8_t *)calloc(1u, out_i32_bytes);
                init_view_from_info(&inv[i], &in_info, x0, NULL, 0ULL);
                init_view_from_info(&outv1[i], &out_info, got1[i], NULL, 0ULL);
                init_view_from_info(&outv2[i], &out_info, got2[i], NULL, 0ULL);
                litenpu_batch_item_ext_init_default(&items1[i]);
                items1[i].base.inputs  = &inv[i];   items1[i].base.num_in  = 1u;
                items1[i].base.outputs = &outv1[i]; items1[i].base.num_out = 1u;
                litenpu_batch_item_ext_init_default(&items2[i]);
                items2[i].base.inputs  = &inv[i];   items2[i].base.num_in  = 1u;
                items2[i].base.outputs = &outv2[i]; items2[i].base.num_out = 1u;
            }
            /* Batch 1: item 0 overrides epi_bo + const_bo(w1), item 1 has epi_bo == NULL + const_bo(w0) */
            items1[0].const_bo = w_slab_bo; items1[0].const_bo_offset = w_stride;
            items1[0].epi_bo   = e_slab_bo; items1[0].epi_bo_offset   = 0ULL;
            items1[0].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST | LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI;
            items1[1].const_bo = w_slab_bo; items1[1].const_bo_offset = 0ULL;
            items1[1].epi_bo   = NULL;      items1[1].epi_bo_offset   = 0ULL;
            items1[1].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;

            /* Batch 2: neither item overrides epi_bo (verifies same outputs & stable graph cache) */
            items2[0].const_bo = w_slab_bo; items2[0].const_bo_offset = w_stride;
            items2[0].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;
            items2[1].const_bo = w_slab_bo; items2[1].const_bo_offset = 0ULL;
            items2[1].flags    = LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST;

            litenpu_device_stats_t st0, st1, st2;
            litenpu_run_stats_t bst;
            memset(&st0, 0, sizeof(st0)); memset(&st1, 0, sizeof(st1)); memset(&st2, 0, sizeof(st2));
            (void)litenpu_get_device_stats(dev, &st0);
            case_b_rc1 = litenpu_context_run_batch_ext(ctx_b, items1, 2u, &bst);
            (void)litenpu_get_device_stats(dev, &st1);
            case_b_rc2 = litenpu_context_run_batch_ext(ctx_b, items2, 2u, &bst);
            (void)litenpu_get_device_stats(dev, &st2);
            case_b_delta_sub1 = st1.submitted_jobs - st0.submitted_jobs;
            case_b_delta_sub2 = st2.submitted_jobs - st1.submitted_jobs;
            case_b_delta_fail = st2.failed_jobs    - st0.failed_jobs;
            if (case_b_rc1 == LITENPU_OK && case_b_rc2 == LITENPU_OK &&
                memcmp(got1[0], got2[0], out_i32_bytes) == 0 &&
                memcmp(got1[1], got2[1], out_i32_bytes) == 0) {
                case_b_exact = 1;
            }
            for (int i = 0; i < 2; ++i) { free(got1[i]); free(got2[i]); }
        }
        if (ctx_b) litenpu_context_destroy(ctx_b);
        if (m_b) litenpu_model_destroy(m_b);
        free(pkg_b);
    }

    printf("{\"open_rc\": 0, \"case_a_rc\": %d, \"case_a_exact\": %d, "
           "\"case_a_delta_sub\": %llu, \"case_a_delta_fail\": %llu, "
           "\"case_b_skipped\": %d, \"case_b_rc1\": %d, \"case_b_rc2\": %d, "
           "\"case_b_exact\": %d, \"case_b_delta_sub1\": %llu, "
           "\"case_b_delta_sub2\": %llu, \"case_b_delta_fail\": %llu}\n",
           case_a_rc, case_a_exact,
           (unsigned long long)case_a_delta_sub, (unsigned long long)case_a_delta_fail,
           case_b_skipped, case_b_rc1, case_b_rc2, case_b_exact,
           (unsigned long long)case_b_delta_sub1, (unsigned long long)case_b_delta_sub2,
           (unsigned long long)case_b_delta_fail);

    if (e_slab_bo) (void)litenpu_bo_free(dev, e_slab_bo);
    if (w_slab_bo) (void)litenpu_bo_free(dev, w_slab_bo);
    if (ctx_a) litenpu_context_destroy(ctx_a);
    if (m_a) litenpu_model_destroy(m_a);
    free(pkg_a);
    free(w0); free(w1); free(e0); free(e1); free(e2); free(x0);
    litenpu_close(dev);
    return 0;
}

static int cmd_parallel_group_check(int argc, char **argv)
{
    /* Regression probe for BUG-4:
     * Executes 2 distinct N-shard contexts via `litenpu_run_parallel_group()`.
     * On multi-core devices (`num_cores > 1`), verifies distinct `graph_handle`s are
     * NOT serialized into 1 coalesced job on 1 core (`delta_submitted_jobs == 2`).
     */
    if (argc < 3) {
        return 2;
    }
    const char *uri = argv[2];
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc = litenpu_open_uri(uri, NULL, &dev);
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

    uint32_t m = hw.tile_m;
    uint32_t k = hw.tile_k * 2u;
    uint32_t n = hw.tile_n;
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t epi_bytes = (size_t)n * 12u;
    size_t in_bytes = (size_t)m * (size_t)k;
    size_t out_bytes = (size_t)m * (size_t)n;

    uint8_t *w[2], *e[2], *x_in, *got[2], *ref[2];
    x_in = (uint8_t *)malloc(in_bytes);
    for (size_t i = 0u; i < in_bytes; ++i) {
        x_in[i] = (uint8_t)((int8_t)((int)((i * 5u + 3u) % 19u) - 9));
    }
    for (int s = 0; s < 2; ++s) {
        w[s]   = (uint8_t *)malloc(w_bytes);
        e[s]   = (uint8_t *)malloc(epi_bytes);
        got[s] = (uint8_t *)calloc(1u, out_bytes);
        ref[s] = (uint8_t *)calloc(1u, out_bytes);
        for (size_t i = 0u; i < w_bytes; ++i) {
            w[s][i] = (uint8_t)((int8_t)((int)(((i + (size_t)s * 17u) * 3u) % 15u) - 7));
        }
        for (uint32_t ch = 0u; ch < n; ++ch) {
            int32_t b = (int32_t)(ch * (uint32_t)(s + 3)) - 20;
            int32_t mul = 2048 + s * 512;
            uint8_t sh = 15u;
            memcpy(e[s] + ch * 12u + 0u, &b, 4u);
            memcpy(e[s] + ch * 12u + 4u, &mul, 4u);
            e[s][ch * 12u + 8u] = sh;
            e[s][ch * 12u + 9u] = 0u;
            e[s][ch * 12u + 10u] = 0u;
            e[s][ch * 12u + 11u] = 0u;
        }
    }

    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;

    litenpu_model_t *models[2] = { NULL, NULL };
    litenpu_context_t *ctxs[2] = { NULL, NULL };
    litenpu_io_info_t in_info[2], out_info[2];
    litenpu_load_diag_t diag;
    memset(&diag, 0, sizeof(diag));

    for (int s = 0; s < 2 && rc == LITENPU_OK; ++s) {
        uint8_t *pkg = NULL; size_t pkg_len = 0u;
        /* Slightly different K-dim or identical shape? Distinct models always get distinct graph_handles! */
        rc = build_gemm_pkg_buf(&hw, m, k, n, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                                0u, 1u, 0, -128, 127, 0u, w[s], w_bytes, e[s], epi_bytes, &pkg, &pkg_len);
        if (rc == LITENPU_OK) rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, &models[s], &diag);
        if (rc == LITENPU_OK) rc = litenpu_model_create_context(models[s], &ccfg, &ctxs[s]);
        if (rc == LITENPU_OK) {
            (void)litenpu_model_get_input_info(models[s], 0u, &in_info[s]);
            (void)litenpu_model_get_output_info(models[s], 0u, &out_info[s]);
        }
        free(pkg);
    }

    int pg_rc = rc;
    int exact = 0;
    uint64_t delta_sub = 0ULL, delta_comp = 0ULL, delta_fail = 0ULL;
    uint32_t active_cores_delta = 0u;

    if (rc == LITENPU_OK) {
        litenpu_tensor_view_t inv[2], outv_pg[2], outv_ref[2];
        litenpu_parallel_item_t pg_items[2];
        for (int s = 0; s < 2; ++s) {
            init_view_from_info(&inv[s], &in_info[s], x_in, NULL, 0ULL);
            init_view_from_info(&outv_pg[s], &out_info[s], got[s], NULL, 0ULL);
            init_view_from_info(&outv_ref[s], &out_info[s], ref[s], NULL, 0ULL);
            litenpu_run_stats_t rst;
            (void)litenpu_context_run(ctxs[s], &inv[s], 1u, &outv_ref[s], 1u, &rst);
            memset(&pg_items[s], 0, sizeof(pg_items[s]));
            pg_items[s].ctx     = ctxs[s];
            pg_items[s].inputs  = &inv[s];
            pg_items[s].num_in  = 1u;
            pg_items[s].outputs = &outv_pg[s];
            pg_items[s].num_out = 1u;
        }

        litenpu_device_stats_t st0, st1;
        litenpu_run_stats_t pst;
        memset(&st0, 0, sizeof(st0)); memset(&st1, 0, sizeof(st1)); memset(&pst, 0, sizeof(pst));
        (void)litenpu_get_device_stats(dev, &st0);
        pg_rc = litenpu_run_parallel_group(pg_items, 2u, 0u, &pst);
        (void)litenpu_get_device_stats(dev, &st1);

        delta_sub  = st1.submitted_jobs - st0.submitted_jobs;
        delta_comp = st1.completed_jobs - st0.completed_jobs;
        delta_fail = st1.failed_jobs    - st0.failed_jobs;
        for (uint32_t c = 0u; c < hw.num_cores && c < 8u; ++c) {
            if (st1.per_core_completed[c] > st0.per_core_completed[c]) {
                active_cores_delta += 1u;
            }
        }
        if (pg_rc == LITENPU_OK &&
            memcmp(got[0], ref[0], out_bytes) == 0 &&
            memcmp(got[1], ref[1], out_bytes) == 0) {
            exact = 1;
        }
    }

    printf("{\"open_rc\": 0, \"num_cores\": %u, \"pg_rc\": %d, \"exact\": %d, "
           "\"delta_submitted_jobs\": %llu, \"delta_completed_jobs\": %llu, "
           "\"delta_failed_jobs\": %llu, \"active_cores_delta\": %u}\n",
           hw.num_cores, pg_rc, exact,
           (unsigned long long)delta_sub, (unsigned long long)delta_comp,
           (unsigned long long)delta_fail, active_cores_delta);

    for (int s = 0; s < 2; ++s) {
        if (ctxs[s]) litenpu_context_destroy(ctxs[s]);
        if (models[s]) litenpu_model_destroy(models[s]);
        free(w[s]); free(e[s]); free(got[s]); free(ref[s]);
    }
    free(x_in);
    litenpu_close(dev);
    return 0;
}

static int cmd_stage_bo_reuse(int argc, char **argv)
{
    if (argc < 3) {
        return 2;
    }
    const char *uri = argv[2];
    litenpu_device_t *dev = NULL;
    litenpu_hw_info_t hw;
    int rc = litenpu_open_uri(uri, NULL, &dev);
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

    const uint32_t E = 4u;
    const uint32_t m = hw.tile_m;
    const uint32_t k = hw.tile_k * 2u;
    const uint32_t n = hw.tile_n * 2u;
    const size_t w_bytes = (size_t)n * (size_t)k;
    const size_t epi_bytes = (size_t)n * 12u;
    const uint64_t w_stride = ((uint64_t)w_bytes + 63ULL) & ~63ULL;
    const uint64_t epi_stride = ((uint64_t)epi_bytes + 63ULL) & ~63ULL;

    uint8_t *w_slab = (uint8_t *)calloc(1u, (size_t)(w_stride * E));
    uint8_t *epi_slab = (uint8_t *)calloc(1u, (size_t)(epi_stride * E));
    if (w_slab == NULL || epi_slab == NULL) {
        free(w_slab);
        free(epi_slab);
        litenpu_close(dev);
        return 3;
    }

    for (uint32_t e = 0u; e < E; ++e) {
        int8_t *wp = (int8_t *)(w_slab + (size_t)(w_stride * e));
        uint8_t *ep = epi_slab + (size_t)(epi_stride * e);
        for (size_t idx = 0u; idx < w_bytes; ++idx) {
            int v = (int)(((idx * 7u + e * 13u + 3u) % 11u)) - 5;
            wp[idx] = (int8_t)v;
        }
        for (uint32_t ch = 0u; ch < n; ++ch) {
            int32_t bias = (int32_t)((e + 1u) * 3u - (ch % 5u));
            int32_t mult = (int32_t)(0x40000000u - (e * 0x04000000u));
            uint8_t shift = 11u;
            uint8_t *rec = ep + (size_t)ch * 12u;
            memcpy(rec + 0u, &bias, 4u);
            memcpy(rec + 4u, &mult, 4u);
            rec[8] = shift;
            rec[9] = 0u;
            rec[10] = 0u;
            rec[11] = 0u;
        }
    }

    uint8_t *tmpl_pkg = NULL;
    size_t tmpl_pkg_len = 0u;
    rc = build_gemm_pkg_buf(&hw, m, k, n,
                            LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                            0u, (uint8_t)LITENPU_GEMM_PKG_FLAG_PER_CHANNEL,
                            0, -128, 127, 1u,
                            NULL, 0u, epi_slab, epi_bytes,
                            &tmpl_pkg, &tmpl_pkg_len);
    litenpu_model_cfg_t mcfg;
    litenpu_model_cfg_init_default(&mcfg);
    litenpu_model_t *model = NULL;
    if (rc == LITENPU_OK) {
        rc = litenpu_model_load_buffer(dev, tmpl_pkg, tmpl_pkg_len, &mcfg, &model);
    }
    free(tmpl_pkg);

    litenpu_bo_t *w_bo = NULL;
    litenpu_bo_t *epi_bo = NULL;
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_stride * E, &w_bo);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_write(dev, w_bo, 0ULL, w_slab, w_stride * E);
        }
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, epi_stride * E, &epi_bo);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_write(dev, epi_bo, 0ULL, epi_slab, epi_stride * E);
        }
    }

    /* Reference standalone models for 0-ULP verification */
    litenpu_model_t *ref_models[4] = {NULL, NULL, NULL, NULL};
    litenpu_context_t *ref_ctxs[4] = {NULL, NULL, NULL, NULL};
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    for (uint32_t e = 0u; e < E && rc == LITENPU_OK; ++e) {
        uint8_t *epkg = NULL;
        size_t epkg_len = 0u;
        rc = build_gemm_pkg_buf(&hw, m, k, n,
                                LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
                                0u, (uint8_t)LITENPU_GEMM_PKG_FLAG_PER_CHANNEL,
                                0, -128, 127, 0u,
                                w_slab + (size_t)(w_stride * e), w_bytes,
                                epi_slab + (size_t)(epi_stride * e), epi_bytes,
                                &epkg, &epkg_len);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_load_buffer(dev, epkg, epkg_len, &mcfg, &ref_models[e]);
        }
        free(epkg);
        if (rc == LITENPU_OK) {
            rc = litenpu_model_create_context(ref_models[e], &ccfg, &ref_ctxs[e]);
        }
    }

    if (rc != LITENPU_OK || model == NULL) {
        printf("{\"open_rc\": 0, \"setup_rc\": %d}\n", rc);
        goto done;
    }

    litenpu_io_info_t in_info, out_info;
    (void)litenpu_model_get_input_info(model, 0u, &in_info);
    (void)litenpu_model_get_output_info(model, 0u, &out_info);

    litenpu_device_info_t di_before_ctx, di_after_k2_a, di_after_k2_b;
    litenpu_device_info_t di_after_k8_a, di_after_k4, di_after_k8_b, di_after_destroy;
    memset(&di_before_ctx, 0, sizeof(di_before_ctx));
    memset(&di_after_k2_a, 0, sizeof(di_after_k2_a));
    memset(&di_after_k2_b, 0, sizeof(di_after_k2_b));
    memset(&di_after_k8_a, 0, sizeof(di_after_k8_a));
    memset(&di_after_k4, 0, sizeof(di_after_k4));
    memset(&di_after_k8_b, 0, sizeof(di_after_k8_b));
    memset(&di_after_destroy, 0, sizeof(di_after_destroy));

    litenpu_device_stats_t st0, st1;
    memset(&st0, 0, sizeof(st0));
    memset(&st1, 0, sizeof(st1));
    (void)litenpu_get_device_stats(dev, &st0);
    (void)litenpu_get_device_info(dev, &di_before_ctx);

    litenpu_context_t *ctx = NULL;
    rc = litenpu_model_create_context(model, &ccfg, &ctx);
    if (rc != LITENPU_OK || ctx == NULL) {
        printf("{\"open_rc\": 0, \"ctx_rc\": %d}\n", rc);
        goto done;
    }

    const uint32_t seq_counts[5] = {2u, 2u, 8u, 4u, 8u};
    litenpu_device_info_t *seq_di[5] = {
        &di_after_k2_a, &di_after_k2_b, &di_after_k8_a, &di_after_k4, &di_after_k8_b
    };
    int all_rc_ok = 1;
    int all_exact = 1;

    uint8_t *x_bufs[8];
    uint8_t *y_bufs[8];
    uint8_t *ref_buf = (uint8_t *)calloc(1u, out_info.byte_size);
    for (uint32_t i = 0u; i < 8u; ++i) {
        x_bufs[i] = (uint8_t *)malloc(in_info.byte_size);
        y_bufs[i] = (uint8_t *)malloc(out_info.byte_size);
    }

    for (uint32_t round = 0u; round < 5u; ++round) {
        uint32_t cnt = seq_counts[round];
        litenpu_tensor_view_t in_v[8], out_v[8];
        litenpu_batch_item_ext_t items[8];
        litenpu_run_stats_t rs;
        uint32_t exps[8];

        for (uint32_t i = 0u; i < cnt; ++i) {
            exps[i] = (round * 3u + i) % E;
            for (uint32_t b = 0u; b < in_info.byte_size; ++b) {
                x_bufs[i][b] = (uint8_t)((int8_t)(((b * 5u + round * 17u + i * 11u) % 13u) - 6));
            }
            memset(y_bufs[i], 0xA5, out_info.byte_size);
            init_view_from_info(&in_v[i], &in_info, x_bufs[i], NULL, 0ULL);
            init_view_from_info(&out_v[i], &out_info, y_bufs[i], NULL, 0ULL);
            litenpu_batch_item_ext_init_default(&items[i]);
            items[i].base.inputs     = &in_v[i];
            items[i].base.num_in     = 1u;
            items[i].base.outputs    = &out_v[i];
            items[i].base.num_out    = 1u;
            items[i].const_bo        = w_bo;
            items[i].const_bo_offset = w_stride * exps[i];
            items[i].epi_bo          = epi_bo;
            items[i].epi_bo_offset   = epi_stride * exps[i];
            items[i].flags           = (uint32_t)(LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST |
                                                  LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI);
        }

        int brc = litenpu_context_run_batch_ext(ctx, items, cnt, &rs);
        (void)litenpu_get_device_info(dev, seq_di[round]);
        if (brc != LITENPU_OK) {
            all_rc_ok = 0;
            all_exact = 0;
            break;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            litenpu_tensor_view_t ri, ro;
            litenpu_run_stats_t rrs;
            memset(ref_buf, 0, out_info.byte_size);
            init_view_from_info(&ri, &in_info, x_bufs[i], NULL, 0ULL);
            init_view_from_info(&ro, &out_info, ref_buf, NULL, 0ULL);
            if (litenpu_context_run(ref_ctxs[exps[i]], &ri, 1u, &ro, 1u, &rrs) != LITENPU_OK ||
                memcmp(y_bufs[i], ref_buf, out_info.byte_size) != 0) {
                all_exact = 0;
            }
        }
    }

    for (uint32_t i = 0u; i < 8u; ++i) {
        free(x_bufs[i]);
        free(y_bufs[i]);
    }
    free(ref_buf);

    litenpu_context_destroy(ctx);
    (void)litenpu_get_device_info(dev, &di_after_destroy);
    (void)litenpu_get_device_stats(dev, &st1);

    printf("{\"open_rc\": 0, \"all_rc_ok\": %d, \"all_exact\": %d, "
           "\"mem_free_before_ctx\": %llu, \"mem_free_after_k2_a\": %llu, "
           "\"mem_free_after_k2_b\": %llu, \"mem_free_after_k8_a\": %llu, "
           "\"mem_free_after_k4\": %llu, \"mem_free_after_k8_b\": %llu, "
           "\"mem_free_after_destroy\": %llu, \"delta_failed_jobs\": %llu}\n",
           all_rc_ok, all_exact,
           (unsigned long long)di_before_ctx.mem_free_bytes,
           (unsigned long long)di_after_k2_a.mem_free_bytes,
           (unsigned long long)di_after_k2_b.mem_free_bytes,
           (unsigned long long)di_after_k8_a.mem_free_bytes,
           (unsigned long long)di_after_k4.mem_free_bytes,
           (unsigned long long)di_after_k8_b.mem_free_bytes,
           (unsigned long long)di_after_destroy.mem_free_bytes,
           (unsigned long long)(st1.failed_jobs - st0.failed_jobs));

done:
    for (uint32_t e = 0u; e < E; ++e) {
        if (ref_ctxs[e]) litenpu_context_destroy(ref_ctxs[e]);
        if (ref_models[e]) litenpu_model_destroy(ref_models[e]);
    }
    if (epi_bo) (void)litenpu_bo_free(dev, epi_bo);
    if (w_bo) (void)litenpu_bo_free(dev, w_bo);
    if (model) litenpu_model_destroy(model);
    free(w_slab);
    free(epi_slab);
    litenpu_close(dev);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <hw_info|moe_slab_bench|api_negatives|mixed_override_batch|parallel_group_check|stage_bo_reuse> ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "hw_info") == 0) {
        return cmd_hw_info(argc, argv);
    }
    if (strcmp(argv[1], "moe_slab_bench") == 0) {
        return cmd_moe_slab_bench(argc, argv);
    }
    if (strcmp(argv[1], "api_negatives") == 0) {
        return cmd_api_negatives(argc, argv);
    }
    if (strcmp(argv[1], "mixed_override_batch") == 0) {
        return cmd_mixed_override_batch(argc, argv);
    }
    if (strcmp(argv[1], "parallel_group_check") == 0) {
        return cmd_parallel_group_check(argc, argv);
    }
    if (strcmp(argv[1], "stage_bo_reuse") == 0) {
        return cmd_stage_bo_reuse(argc, argv);
    }
    fprintf(stderr, "unknown subcommand: %s\n", argv[1]);
    return 2;
}
'''

_RELOC_UNIT_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "internal/litenpu_reloc_binding.h"

int main(void)
{
    uint64_t end_out = 0ULL;
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    int rc_ok_basic;
    int rc_ok_64gib;
    int rc_fail_32bit_phys;
    int rc_align_1, rc_align_32, rc_align_63;
    int rc_oob_span, rc_oob_eq, rc_bo_zero;
    int rc_wrap_off, rc_wrap_span, rc_wrap_dev;
    int rc_ro_write, rc_ro_read;
    int rc_bad_space0, rc_bad_space7, rc_bad_space99;
    int rc_eval_readonly, rc_eval_write;

    /* Valid basic check */
    rc_ok_basic = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 4096ULL, 65536ULL, 0x10000000ULL, 36u,
        1024ULL, 512ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, &end_out);

    /* Dynamic 64 GiB+ BO & 48 GiB offset on 40-bit phys_addr_bits */
    rc_ok_64gib = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 48ULL * gib, 64ULL * gib, 4ULL * gib, 40u,
        4096ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, &end_out);

    /* Same 48 GiB offset must fail on 32-bit phys_addr_bits */
    rc_fail_32bit_phys = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 48ULL * gib, 64ULL * gib, 0ULL, 32u,
        4096ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, &end_out);

    /* Non-64B aligned offsets */
    rc_align_1 = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 1ULL, 65536ULL, 0ULL, 36u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_align_32 = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_LUT, 32ULL, 65536ULL, 0ULL, 36u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_align_63 = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 63ULL, 65536ULL, 0ULL, 36u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);

    /* OOB / zero bo_size */
    rc_oob_span = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 65536ULL - 64ULL, 65536ULL, 0ULL, 36u,
        128ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_oob_eq = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 65536ULL, 65536ULL, 0ULL, 36u,
        0ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_bo_zero = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 0ULL, 0ULL, 0ULL, 36u,
        0ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);

    /* 64-bit integer wraparound tests */
    rc_wrap_off = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, UINT64_MAX - 63ULL, 65536ULL, 0ULL, 48u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_wrap_span = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 0ULL, 65536ULL, 0ULL, 48u,
        64ULL, UINT64_MAX, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_wrap_dev = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 256ULL, 65536ULL, UINT64_MAX - 127ULL, 64u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);

    /* Read-only enforcement */
    rc_ro_write = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_WEIGHTS, 0ULL, 65536ULL, 0ULL, 36u,
        64ULL, 0ULL, (uint8_t)(LP_RELOC_BINDING_FLAG_READ | LP_RELOC_BINDING_FLAG_WRITE), 1u, NULL);
    rc_ro_read = lp_reloc_binding_validate_space_override(
        (uint8_t)LP_HWD_SPACE_LUT, 0ULL, 65536ULL, 0ULL, 36u,
        64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);

    /* Invalid / non-bindable space IDs */
    rc_bad_space0 = lp_reloc_binding_validate_space_override(
        0u, 0ULL, 65536ULL, 0ULL, 36u, 64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_bad_space7 = lp_reloc_binding_validate_space_override(
        7u, 0ULL, 65536ULL, 0ULL, 36u, 64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);
    rc_bad_space99 = lp_reloc_binding_validate_space_override(
        99u, 0ULL, 65536ULL, 0ULL, 36u, 64ULL, 0ULL, (uint8_t)LP_RELOC_BINDING_FLAG_READ, 1u, NULL);

    /* Evaluate a synthetic TILE template writing to WEIGHTS -> must flag WRITE & reject */
    {
        uint32_t words[LP_HWD_FIELD_COUNT];
        uint8_t desc[LP_HWD_BYTES];
        lp_hwd_eval_inputs_t ev;
        uint8_t acc[LP_RELOC_BINDING_SPACE_COUNT];
        uint64_t mins[LP_RELOC_BINDING_SPACE_COUNT];
        uint32_t used_mask = 0u;

        memset(&ev, 0, sizeof(ev));
        ev.tile_m    = 16u;
        ev.tile_n    = 16u;
        ev.tile_k    = 16u;
        ev.dma_bytes = 16u;

        lp_hwd_words_zero(words);
        {
            uint32_t fl = 0u;
            fl = lp_hwd_set_flags_op_mode(fl, (uint32_t)LP_HWD_OP_MODE_GEMM);
            fl = lp_hwd_set_flags_in_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
            fl = lp_hwd_set_flags_w_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
            fl = lp_hwd_set_flags_out_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
            fl = lp_hwd_set_flags_accum_init(fl, 1u);
            fl = lp_hwd_set_flags_accum_out(fl, 1u);
            fl = lp_hwd_set_flags_m_valid(fl, 16u);
            words[LP_HWD_FIELD_FLAGS_WORD] = fl;
        }
        words[LP_HWD_FIELD_K_LEN_WORD] = 16u;
        words[LP_HWD_FIELD_IN_ROW_STRIDE_WORD] = 16u;
        words[LP_HWD_FIELD_OUT_ROW_STRIDE_WORD] = 16u;
        /* Normal READ-only WEIGHTS */
        words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
            (uint8_t)LP_HWD_SPACE_INPUT,
            (uint8_t)LP_HWD_SPACE_WEIGHTS,
            (uint8_t)LP_HWD_SPACE_LUT,
            (uint8_t)LP_HWD_SPACE_OUTPUT,
            0u, 0u, 0u, 0u,
            (uint8_t)LP_HWD_DESC_OPCODE_TILE);
        lp_hwd_desc_pack(words, desc);
        if (lp_reloc_binding_eval_templates_space_access(
                desc, (uint32_t)LP_HWD_BYTES, &ev, acc, mins, &used_mask) != 0) {
            rc_eval_readonly = -99;
        } else {
            rc_eval_readonly = lp_reloc_binding_validate_space_override(
                (uint8_t)LP_HWD_SPACE_WEIGHTS, 0ULL, 65536ULL, 0ULL, 36u,
                mins[LP_HWD_SPACE_WEIGHTS], 0ULL, acc[LP_HWD_SPACE_WEIGHTS], 1u, NULL);
        }

        /* Malicious WRITE into WEIGHTS */
        words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
            (uint8_t)LP_HWD_SPACE_INPUT,
            (uint8_t)LP_HWD_SPACE_WEIGHTS,
            (uint8_t)LP_HWD_SPACE_LUT,
            (uint8_t)LP_HWD_SPACE_WEIGHTS,
            0u, 0u, 0u, 0u,
            (uint8_t)LP_HWD_DESC_OPCODE_TILE);
        lp_hwd_desc_pack(words, desc);
        if (lp_reloc_binding_eval_templates_space_access(
                desc, (uint32_t)LP_HWD_BYTES, &ev, acc, mins, &used_mask) != 0) {
            rc_eval_write = -99;
        } else {
            rc_eval_write = lp_reloc_binding_validate_space_override(
                (uint8_t)LP_HWD_SPACE_WEIGHTS, 0ULL, 65536ULL, 0ULL, 36u,
                mins[LP_HWD_SPACE_WEIGHTS], 0ULL, acc[LP_HWD_SPACE_WEIGHTS], 1u, NULL);
        }
    }

    printf("{\"ok_basic\": %d, \"ok_64gib\": %d, \"fail_32bit_phys\": %d, "
           "\"align_1\": %d, \"align_32\": %d, \"align_63\": %d, "
           "\"oob_span\": %d, \"oob_eq\": %d, \"bo_zero\": %d, "
           "\"wrap_off\": %d, \"wrap_span\": %d, \"wrap_dev\": %d, "
           "\"ro_write\": %d, \"ro_read\": %d, "
           "\"bad_space0\": %d, \"bad_space7\": %d, \"bad_space99\": %d, "
           "\"eval_readonly\": %d, \"eval_write\": %d}\n",
           rc_ok_basic, rc_ok_64gib, rc_fail_32bit_phys,
           rc_align_1, rc_align_32, rc_align_63,
           rc_oob_span, rc_oob_eq, rc_bo_zero,
           rc_wrap_off, rc_wrap_span, rc_wrap_dev,
           rc_ro_write, rc_ro_read,
           rc_bad_space0, rc_bad_space7, rc_bad_space99,
           rc_eval_readonly, rc_eval_write);
    return 0;
}
'''

_KERNEL_UAPI_NEG_PROBE_SRC = r'''
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "uapi/litenpu.h"
#include "internal/litenpu_reloc_binding.h"

static int create_bo(int fd, uint64_t size, uint32_t *handle_out)
{
    struct npu_ioc_bo_create req;
    memset(&req, 0, sizeof(req));
    req.size  = size;
    req.align = 64ULL;
    req.flags = NPU_BO_FLAG_HOST_RW;
    if (ioctl(fd, NPU_IOC_BO_CREATE, &req) < 0) {
        return -errno;
    }
    *handle_out = req.handle;
    return 0;
}

static void destroy_bo(int fd, uint32_t handle)
{
    struct npu_ioc_bo_destroy req;
    if (handle == 0u) return;
    memset(&req, 0, sizeof(req));
    req.handle = handle;
    (void)ioctl(fd, NPU_IOC_BO_DESTROY, &req);
}

static int create_single_tile_graph(
    int fd,
    uint8_t in_space,
    uint8_t w_space,
    uint8_t epi_space,
    uint8_t out_space,
    uint32_t tile_m,
    uint32_t tile_k,
    uint32_t tile_n,
    uint32_t *graph_handle_out)
{
    uint32_t words[LP_HWD_FIELD_COUNT];
    uint8_t desc[LP_HWD_BYTES];
    struct npu_ioc_graph_create_v2 req;

    lp_hwd_words_zero(words);
    {
        uint32_t fl = 0u;
        fl = lp_hwd_set_flags_op_mode(fl, (uint32_t)LP_HWD_OP_MODE_GEMM);
        fl = lp_hwd_set_flags_in_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
        fl = lp_hwd_set_flags_w_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
        fl = lp_hwd_set_flags_out_dtype(fl, (uint32_t)LP_HWD_DTYPE_INT8);
        fl = lp_hwd_set_flags_accum_init(fl, 1u);
        fl = lp_hwd_set_flags_accum_out(fl, 1u);
        fl = lp_hwd_set_flags_m_valid(fl, tile_m);
        words[LP_HWD_FIELD_FLAGS_WORD] = fl;
    }
    words[LP_HWD_FIELD_K_LEN_WORD]          = tile_k;
    words[LP_HWD_FIELD_IN_ROW_STRIDE_WORD]  = tile_k;
    words[LP_HWD_FIELD_OUT_ROW_STRIDE_WORD] = tile_n;
    words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD] = lp_hwd_pack_addr_space_cfg(
        in_space, w_space, epi_space, out_space,
        0u, 0u, 0u, 0u,
        (uint8_t)LP_HWD_DESC_OPCODE_TILE);
    lp_hwd_desc_pack(words, desc);

    memset(&req, 0, sizeof(req));
    req.descs_ptr         = (uint64_t)(uintptr_t)desc;
    req.relocs_ptr        = 0ULL;
    req.num_descs         = 1u;
    req.num_relocs        = 0u;
    req.required_features = 0u;
    req.abi_version       = NPU_UAPI_ABI_VERSION;
    req.struct_size       = (uint32_t)sizeof(req);
    if (ioctl(fd, NPU_IOC_GRAPH_CREATE_V2, &req) < 0) {
        return -errno;
    }
    *graph_handle_out = req.graph_handle;
    return 0;
}

static void destroy_graph(int fd, uint32_t handle)
{
    struct npu_ioc_graph_destroy req;
    if (handle == 0u) return;
    memset(&req, 0, sizeof(req));
    req.graph_handle = handle;
    (void)ioctl(fd, NPU_IOC_GRAPH_DESTROY, &req);
}

static int submit_batch_1(int fd, uint32_t gh, const struct npu_space_binding *b, uint32_t nb)
{
    struct npu_ioc_submit sub;
    struct npu_ioc_submit_batch batch;
    memset(&sub, 0, sizeof(sub));
    sub.bindings_ptr = (uint64_t)(uintptr_t)b;
    sub.graph_handle = gh;
    sub.num_bindings = nb;
    sub.priority     = NPU_PRIO_NORMAL;
    sub.repeat       = 1u;

    memset(&batch, 0, sizeof(batch));
    batch.submits_ptr = (uint64_t)(uintptr_t)&sub;
    batch.num_submits = 1u;
    batch.flags       = NPU_BATCH_GROUP_FENCE;
    if (ioctl(fd, NPU_IOC_SUBMIT_BATCH, &batch) < 0) {
        return errno;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        printf("{\"open_errno\": %d}\n", EINVAL);
        return 0;
    }
    int fd = open(argv[1], O_RDWR);
    if (fd < 0) {
        printf("{\"open_errno\": %d}\n", errno);
        return 0;
    }

    struct npu_ioc_device_info dinfo;
    struct npu_ioc_device_stats st0, st1;
    memset(&dinfo, 0, sizeof(dinfo));
    memset(&st0, 0, sizeof(st0));
    memset(&st1, 0, sizeof(st1));
    (void)ioctl(fd, NPU_IOC_QUERY_DEVICE, &dinfo);
    (void)ioctl(fd, NPU_IOC_QUERY_STATS, &st0);

    uint32_t bo_in = 0u, bo_w = 0u, bo_e = 0u, bo_out = 0u;
    uint64_t bo_sz = 16384ULL;
    (void)create_bo(fd, bo_sz, &bo_in);
    (void)create_bo(fd, bo_sz, &bo_w);
    (void)create_bo(fd, bo_sz, &bo_e);
    (void)create_bo(fd, bo_sz, &bo_out);

    uint32_t g_ok = 0u, g_wr_w = 0u, g_wr_lut = 0u;
    int rc_g_ok = create_single_tile_graph(
        fd, NPU_SPACE_INPUT, NPU_SPACE_WEIGHTS, NPU_SPACE_LUT, NPU_SPACE_OUTPUT,
        dinfo.tile_m, dinfo.tile_k, dinfo.tile_n, &g_ok);
    int rc_g_wr_w = create_single_tile_graph(
        fd, NPU_SPACE_INPUT, NPU_SPACE_WEIGHTS, NPU_SPACE_LUT, NPU_SPACE_WEIGHTS,
        dinfo.tile_m, dinfo.tile_k, dinfo.tile_n, &g_wr_w);
    int rc_g_wr_lut = create_single_tile_graph(
        fd, NPU_SPACE_INPUT, NPU_SPACE_WEIGHTS, NPU_SPACE_LUT, NPU_SPACE_LUT,
        dinfo.tile_m, dinfo.tile_k, dinfo.tile_n, &g_wr_lut);

    struct npu_space_binding binds[4];
    memset(binds, 0, sizeof(binds));
    binds[0].space_id = NPU_SPACE_INPUT;   binds[0].bo_handle = bo_in;  binds[0].flags = NPU_BIND_READ;
    binds[1].space_id = NPU_SPACE_WEIGHTS; binds[1].bo_handle = bo_w;   binds[1].flags = NPU_BIND_READ;
    binds[2].space_id = NPU_SPACE_LUT;     binds[2].bo_handle = bo_e;   binds[2].flags = NPU_BIND_READ;
    binds[3].space_id = NPU_SPACE_OUTPUT;  binds[3].bo_handle = bo_out; binds[3].flags = NPU_BIND_WRITE;

    /* 1. Misaligned WEIGHTS offset (32B) -> EINVAL */
    binds[1].offset = 32ULL;
    int err_align = submit_batch_1(fd, g_ok, binds, 4u);

    /* 2. OOB WEIGHTS offset (bo_sz - 64) -> EACCES */
    binds[1].offset = bo_sz - 64ULL;
    int err_oob = submit_batch_1(fd, g_ok, binds, 4u);

    /* 3. 64-bit wraparound WEIGHTS offset -> EACCES */
    binds[1].offset = 0xFFFFFFFFFFFFFFC0ULL;
    int err_wrap = submit_batch_1(fd, g_ok, binds, 4u);

    /* 4. Bogus BO handle -> ENOENT/EINVAL */
    binds[1].offset = 0ULL;
    binds[1].bo_handle = 0xDEADBEEFu;
    int err_bad_bo = submit_batch_1(fd, g_ok, binds, 4u);
    binds[1].bo_handle = bo_w;

    /* 5. Malicious graph attempting WRITE into read-only WEIGHTS -> EACCES */
    int err_wr_w = -1;
    if (rc_g_wr_w == 0) {
        struct npu_space_binding bw[3];
        memset(bw, 0, sizeof(bw));
        bw[0].space_id = NPU_SPACE_INPUT;   bw[0].bo_handle = bo_in; bw[0].flags = NPU_BIND_READ;
        bw[1].space_id = NPU_SPACE_WEIGHTS; bw[1].bo_handle = bo_w;  bw[1].flags = NPU_BIND_READ | NPU_BIND_WRITE;
        bw[2].space_id = NPU_SPACE_LUT;     bw[2].bo_handle = bo_e;  bw[2].flags = NPU_BIND_READ;
        err_wr_w = submit_batch_1(fd, g_wr_w, bw, 3u);
    }

    /* 6. Malicious graph attempting WRITE into read-only LUT/EPI -> EACCES */
    int err_wr_lut = -1;
    if (rc_g_wr_lut == 0) {
        struct npu_space_binding bl[3];
        memset(bl, 0, sizeof(bl));
        bl[0].space_id = NPU_SPACE_INPUT;   bl[0].bo_handle = bo_in; bl[0].flags = NPU_BIND_READ;
        bl[1].space_id = NPU_SPACE_WEIGHTS; bl[1].bo_handle = bo_w;  bl[1].flags = NPU_BIND_READ;
        bl[2].space_id = NPU_SPACE_LUT;     bl[2].bo_handle = bo_e;  bl[2].flags = NPU_BIND_READ | NPU_BIND_WRITE;
        err_wr_lut = submit_batch_1(fd, g_wr_lut, bl, 3u);
    }

    (void)ioctl(fd, NPU_IOC_QUERY_STATS, &st1);
    uint64_t delta_failed = st1.failed_jobs - st0.failed_jobs;

    destroy_graph(fd, g_wr_lut);
    destroy_graph(fd, g_wr_w);
    destroy_graph(fd, g_ok);
    destroy_bo(fd, bo_out);
    destroy_bo(fd, bo_e);
    destroy_bo(fd, bo_w);
    destroy_bo(fd, bo_in);
    close(fd);

    printf("{\"open_errno\": 0, \"rc_g_ok\": %d, \"rc_g_wr_w\": %d, \"rc_g_wr_lut\": %d, "
           "\"err_align\": %d, \"err_oob\": %d, \"err_wrap\": %d, \"err_bad_bo\": %d, "
           "\"err_wr_w\": %d, \"err_wr_lut\": %d, \"einval\": %d, \"eacces\": %d, "
           "\"enoent\": %d, \"delta_failed_jobs\": %llu}\n",
           rc_g_ok, rc_g_wr_w, rc_g_wr_lut,
           err_align, err_oob, err_wrap, err_bad_bo,
           err_wr_w, err_wr_lut, EINVAL, EACCES, ENOENT,
           (unsigned long long)delta_failed);
    return 0;
}
'''


def _wrap_i32_w8a8(x_s8: np.ndarray, w_s8: np.ndarray) -> np.ndarray:
    """Exact 32-bit two's-complement wrapping W8A8 matmul ``x @ w.T``."""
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
        wg = (
            w_s4[:, g * group_size:(g + 1) * group_size].astype(np.int64)
            - g_wzp_s8[:, g:g + 1].astype(np.int64)
        )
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


def _build_slab(chunks: list[bytes], extra_pad_bytes: int = 128) -> tuple[bytes, list[int]]:
    """Pack ``E`` chunks into 1 contiguous Slab at distinct 64B-aligned non-contiguous offsets."""
    slab = bytearray()
    offsets: list[int] = []
    for idx, ch in enumerate(chunks):
        # Intentionally include a non-zero leading gap and variable 64B-aligned padding
        gap = 64 * ((idx % 3) + 1) + extra_pad_bytes
        slab.extend(b"\x5A" * gap)
        off = align_up(len(slab), 64)
        if off > len(slab):
            slab.extend(b"\x00" * (off - len(slab)))
        offsets.append(off)
        slab.extend(ch)
        pad_end = align_up(len(slab), 64)
        if pad_end > len(slab):
            slab.extend(b"\x00" * (pad_end - len(slab)))
    # Trailing guard padding
    slab.extend(b"\xA5" * 128)
    return bytes(slab), offsets


class TestBatchConstOffset(unittest.TestCase):
    """Stage 5 tests for ``litenpu_context_run_batch_ext()`` and kernel validation."""

    mock_probe_bin: Path
    prod_probe_bin: Path
    reloc_probe_bin: Path
    kernel_uapi_probe_bin: Path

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

        probe_c = _WORK_DIR / "batch_ext_probe.c"
        probe_c.write_text(_BATCH_PROBE_SRC, encoding="utf-8")

        cls.mock_probe_bin = _WORK_DIR / "batch_ext_probe_mock"
        cls.prod_probe_bin = _WORK_DIR / "batch_ext_probe_prod"
        for out_bin, lib_dir in (
            (cls.mock_probe_bin, _MOCK_DRIVER_DIR),
            (cls.prod_probe_bin, _PROD_DRIVER_DIR),
        ):
            subprocess.run(
                [
                    "gcc",
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{_REPO_ROOT / 'driver' / 'include'}",
                    str(probe_c),
                    f"-L{lib_dir}",
                    f"-Wl,-rpath,{lib_dir}",
                    "-llitenpu",
                    "-pthread",
                    "-lm",
                    "-o",
                    str(out_bin),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        reloc_c = _WORK_DIR / "reloc_unit_probe.c"
        reloc_c.write_text(_RELOC_UNIT_PROBE_SRC, encoding="utf-8")
        cls.reloc_probe_bin = _WORK_DIR / "reloc_unit_probe"
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
                str(reloc_c),
                str(_REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
                "-o",
                str(cls.reloc_probe_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        uapi_c = _WORK_DIR / "kernel_uapi_neg_probe.c"
        uapi_c.write_text(_KERNEL_UAPI_NEG_PROBE_SRC, encoding="utf-8")
        cls.kernel_uapi_probe_bin = _WORK_DIR / "kernel_uapi_neg_probe"
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
                str(uapi_c),
                "-o",
                str(cls.kernel_uapi_probe_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def _run_json(self, bin_path: Path, *args: str) -> dict:
        proc = subprocess.run(
            [str(bin_path), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    def _run_moe_slab_case(
        self,
        *,
        probe_bin: Path,
        uri: str,
        hw: dict,
        tag: str,
        m: int,
        k: int,
        n: int,
        w_dtype: DType,
        out_dtype: DType,
        group_size: int = 0,
        num_experts: int = 8,
        k_indices: list[int],
        bo_kind: str = "host_rw",
        use_host_io: int = 0,
        use_implicit_flag0: int = 0,
        has_external_template: int = 1,
        shared_x: bool = False,
        bench_iters: int = 0,
        seed: int = 20270501,
    ) -> dict:
        rng = np.random.default_rng(seed)
        tm = int(hw["tile_m"])
        tn = int(hw["tile_n"])
        tk = int(hw["tile_k"])
        simd_k = int(hw["simd_k"])
        dma_bytes = int(hw["dma_bytes"])
        lanes_n = int(hw["lanes_n"])

        case_dir = _WORK_DIR / tag
        x_dir = case_dir / "x"
        out_dir = case_dir / "out"
        x_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        w_chunks: list[bytes] = []
        epi_chunks: list[bytes] = []
        w_raw_experts: list[tuple] = []
        epi_params_experts: list[tuple] = []

        is_w4 = w_dtype in (DType.INT4, DType.UINT4)
        is_u4 = w_dtype == DType.UINT4
        has_epi = out_dtype != DType.INT32

        hw_cfg = HardwareConfig(
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            simd_k=simd_k,
            lanes_n=lanes_n,
            dma_bus_width=dma_bytes * 8,
            features="FULL",
        )

        for _e in range(num_experts):
            if is_w4:
                if is_u4:
                    w_raw = rng.integers(0, 16, size=(n, k), dtype=np.int16)
                    w_s4 = (w_raw - 8).astype(np.int8)
                else:
                    w_raw = rng.integers(-8, 8, size=(n, k), dtype=np.int16)
                    w_s4 = w_raw.astype(np.int8)
                ng = k // group_size
                g_mult = rng.integers(1, 32, size=(n, ng), dtype=np.uint16)
                g_wzp = rng.integers(-4, 5, size=(n, ng), dtype=np.int8)
                w_bytes, _, _ = pack_weights_w4_to_tiles(
                    w_raw,
                    hw_cfg,
                    is_uint4=is_u4,
                    group_size=group_size,
                    g_mult_ng=g_mult,
                    g_wzp_ng=g_wzp,
                )
                w_raw_experts.append((w_s4, g_mult, g_wzp))
            else:
                w_s8 = rng.integers(-64, 64, size=(n, k), dtype=np.int8)
                packed, _, _ = pack_weights_nhwc_to_tiles(w_s8, tn, tk, simd_k)
                w_bytes = packed.tobytes()
                w_raw_experts.append((w_s8,))
            w_chunks.append(w_bytes)

            if has_epi:
                bias = rng.integers(-500, 501, size=(n,), dtype=np.int32)
                mult = rng.integers(1 << 10, 1 << 14, size=(n,), dtype=np.int32)
                rshift = rng.integers(16, 20, size=(n,), dtype=np.uint8)
                w_zp = np.zeros((n,), dtype=np.int8)
                epi_chunks.append(_pack_epi_records(bias, mult, rshift, w_zp))
                epi_params_experts.append((bias, mult, rshift))

        w_slab_bytes, w_offsets = _build_slab(w_chunks)
        w_slab_path = case_dir / "w_slab.bin"
        w_slab_path.write_bytes(w_slab_bytes)

        if has_epi:
            epi_slab_bytes, epi_offsets = _build_slab(epi_chunks)
            epi_slab_path = case_dir / "epi_slab.bin"
            epi_slab_path.write_bytes(epi_slab_bytes)
            epi_slab_arg = str(epi_slab_path)
            epi_off_arg = ",".join(str(o) for o in epi_offsets)
            epi_elem_bytes = len(epi_chunks[0])
            gemm_flags = 1  # LITENPU_GEMM_PKG_FLAG_PER_CHANNEL
        else:
            epi_slab_arg = "-"
            epi_off_arg = "-"
            epi_elem_bytes = 0
            gemm_flags = 0

        # Prepare per-item input tensors
        shared_x_arr = rng.integers(-64, 64, size=(m, k), dtype=np.int8)
        x_items: list[np.ndarray] = []
        for i in range(len(k_indices)):
            xi = shared_x_arr if shared_x else rng.integers(-64, 64, size=(m, k), dtype=np.int8)
            x_items.append(xi)
            (x_dir / f"x_{i}.bin").write_bytes(xi.tobytes())

        res = self._run_json(
            probe_bin,
            "moe_slab_bench",
            uri,
            str(m), str(k), str(n),
            str(int(DType.INT8)), str(int(w_dtype)), str(int(out_dtype)),
            str(group_size), str(gemm_flags),
            "0", "-128", "127",
            str(num_experts),
            bo_kind,
            str(use_host_io),
            str(use_implicit_flag0),
            str(has_external_template),
            ",".join(str(e) for e in k_indices),
            str(w_slab_path),
            ",".join(str(o) for o in w_offsets),
            str(len(w_chunks[0])),
            epi_slab_arg,
            epi_off_arg,
            str(epi_elem_bytes),
            str(x_dir),
            str(out_dir),
            str(bench_iters),
        )

        self.assertEqual(res.get("open_rc"), 0, f"{tag}: open failed: {res}")
        self.assertEqual(res.get("batch_rc"), 0, f"{tag}: batch_ext failed: {res}")
        self.assertEqual(res.get("ref_rc"), 0, f"{tag}: standalone ref failed: {res}")
        self.assertEqual(res.get("cpu_fallback_layers"), 0, f"{tag}: unexpected CPU fallback: {res}")
        self.assertEqual(res.get("default_untouched_ok"), 1, f"{tag}: default model BO mutated: {res}")
        # Single batch submit + single hardware Fence!
        self.assertEqual(res.get("delta_submitted_jobs"), 1, f"{tag}: expected 1 submitted job: {res}")
        self.assertEqual(res.get("delta_completed_jobs"), 1, f"{tag}: expected 1 completed job: {res}")
        self.assertEqual(res.get("delta_failed_jobs"), 0, f"{tag}: failed_jobs != 0: {res}")

        # Verify 0-ULP bit-exact match vs standalone models AND NumPy golden reference
        np_out_dt = np.int32 if out_dtype == DType.INT32 else np.int8
        for i, exp_idx in enumerate(k_indices):
            got = np.frombuffer((out_dir / f"out_{i}.bin").read_bytes(), dtype=np_out_dt).reshape(m, n)
            ref_standalone = np.frombuffer((out_dir / f"ref_{i}.bin").read_bytes(), dtype=np_out_dt).reshape(m, n)
            np.testing.assert_array_equal(
                got, ref_standalone,
                err_msg=f"{tag}[item={i}, expert={exp_idx}]: batch_ext vs standalone model mismatch",
            )
            if is_w4:
                w_s4, g_mult, g_wzp = w_raw_experts[exp_idx]
                acc_ref = _wrap_i32_w4a8_gq(x_items[i], w_s4, g_mult, g_wzp, group_size)
            else:
                (w_s8,) = w_raw_experts[exp_idx]
                acc_ref = _wrap_i32_w8a8(x_items[i], w_s8)
            if has_epi:
                bias, mult, rshift = epi_params_experts[exp_idx]
                np_ref = _requant_ref_s8(acc_ref, bias, mult, rshift, 0, -128, 127)
            else:
                np_ref = acc_ref
            np.testing.assert_array_equal(
                got, np_ref,
                err_msg=f"{tag}[item={i}, expert={exp_idx}]: batch_ext vs NumPy reference mismatch",
            )
        return res

    # ------------------------------------------------------------------ #
    # Test 0: Symbol exports (LITENPU_1.2)
    # ------------------------------------------------------------------ #
    def test_00_v1_2_symbol_exports(self) -> None:
        nm_bin = shutil.which("nm")
        if nm_bin is None:
            self.skipTest("nm unavailable")
        required = {
            "litenpu_batch_item_ext_init_default@@LITENPU_1.2",
            "litenpu_context_run_batch_ext@@LITENPU_1.2",
        }
        for mode, out_dir in (("prod", _PROD_DRIVER_DIR), ("mock", _MOCK_DRIVER_DIR)):
            with self.subTest(mode=mode):
                proc = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(out_dir / "liblitenpu.so")],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                v12_syms = {
                    line.split()[2]
                    for line in proc.stdout.splitlines()
                    if len(line.split()) >= 3
                    and line.split()[1] == "T"
                    and line.split()[2].endswith("@@LITENPU_1.2")
                }
                self.assertTrue(
                    required.issubset(v12_syms),
                    f"{mode}: missing LITENPU_1.2 exports {required - v12_syms}; got {v12_syms}",
                )

    # ------------------------------------------------------------------ #
    # Test 1: Freestanding `litenpu_reloc_binding.c` security unit tests
    # ------------------------------------------------------------------ #
    def test_01_reloc_binding_override_validator(self) -> None:
        res = self._run_json(self.reloc_probe_bin)
        self.assertEqual(res["ok_basic"], 0)
        self.assertEqual(res["ok_64gib"], 0)
        self.assertEqual(res["fail_32bit_phys"], -2)   # LP_RELOC_BINDING_ERR_BOUNDS
        self.assertEqual(res["align_1"], -4)           # LP_RELOC_BINDING_ERR_ALIGNMENT
        self.assertEqual(res["align_32"], -4)
        self.assertEqual(res["align_63"], -4)
        self.assertEqual(res["oob_span"], -2)
        self.assertEqual(res["oob_eq"], -2)
        self.assertEqual(res["bo_zero"], -2)
        self.assertEqual(res["wrap_off"], -2)
        self.assertEqual(res["wrap_span"], -2)
        self.assertEqual(res["wrap_dev"], -2)
        self.assertEqual(res["ro_write"], -5)          # LP_RELOC_BINDING_ERR_READONLY
        self.assertEqual(res["ro_read"], 0)
        self.assertEqual(res["bad_space0"], -1)        # LP_RELOC_BINDING_ERR_INVALID
        self.assertEqual(res["bad_space7"], -1)
        self.assertEqual(res["bad_space99"], -1)
        self.assertEqual(res["eval_readonly"], 0)
        self.assertEqual(res["eval_write"], -5)

    # ------------------------------------------------------------------ #
    # Test 2: Mock MoE Slab BO (W4A8->INT32, INT8->INT32, INT8->INT8 + epi_bo_offset)
    # ------------------------------------------------------------------ #
    def test_02_mock_moe_slab_w4a8_and_int8_single_fence(self) -> None:
        hw = self._run_json(self.mock_probe_bin, "hw_info", "mock://")
        self.assertEqual(hw["open_rc"], 0)
        self.assertEqual(hw["hw_rc"], 0)

        # (a) W4A8 INT4 group_size=32 -> INT32, E=8 Slab, K=4 Top-K (direct BO, shared X)
        self._run_moe_slab_case(
            probe_bin=self.mock_probe_bin,
            uri="mock://",
            hw=hw,
            tag="mock_w4_i4_k4",
            m=16, k=64, n=32,
            w_dtype=DType.INT4,
            out_dtype=DType.INT32,
            group_size=32,
            num_experts=8,
            k_indices=[5, 1, 7, 2],
            bo_kind="host_rw",
            use_host_io=0,
            shared_x=True,
            seed=101,
        )

        # (b) W4A8 UINT4 group_size=64 -> INT32, E=8 Slab, K=8 (host-ptr IO, distinct X)
        res_w4_k8 = self._run_moe_slab_case(
            probe_bin=self.mock_probe_bin,
            uri="mock://",
            hw=hw,
            tag="mock_w4_u4_k8",
            m=8, k=128, n=32,
            w_dtype=DType.UINT4,
            out_dtype=DType.INT32,
            group_size=64,
            num_experts=8,
            k_indices=[3, 0, 7, 2, 5, 1, 6, 4],
            bo_kind="host_rw",
            use_host_io=1,
            shared_x=False,
            bench_iters=12,
            seed=102,
        )

        # (c) INT8 -> INT32, E=8 Slab, K=8 (direct BO, implicit flags=0, timed)
        res_i8_k8 = self._run_moe_slab_case(
            probe_bin=self.mock_probe_bin,
            uri="mock://",
            hw=hw,
            tag="mock_i8_i32_k8",
            m=16, k=64, n=32,
            w_dtype=DType.INT8,
            out_dtype=DType.INT32,
            group_size=0,
            num_experts=8,
            k_indices=[7, 6, 5, 4, 3, 2, 1, 0],
            bo_kind="host_rw",
            use_host_io=0,
            use_implicit_flag0=1,
            shared_x=True,
            bench_iters=16,
            seed=103,
        )

        # (d) INT8 -> INT8 with BOTH const_bo_offset AND epi_bo_offset,
        #     inline expert-0 default model verifying default BOs stay untouched!
        self._run_moe_slab_case(
            probe_bin=self.mock_probe_bin,
            uri="mock://",
            hw=hw,
            tag="mock_i8_i8_epi_k8",
            m=16, k=64, n=32,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            group_size=0,
            num_experts=8,
            k_indices=[4, 2, 7, 1, 6, 3, 5, 0],
            bo_kind="host_rw",
            use_host_io=0,
            has_external_template=0,
            shared_x=False,
            seed=104,
        )

        print(
            f"\n[mock:// K=8] W4A8->INT32: batch={res_w4_k8['batch_us']:.1f}us "
            f"serial={res_w4_k8['serial_us']:.1f}us speedup={res_w4_k8['speedup']:.2f}x | "
            f"INT8->INT32: batch={res_i8_k8['batch_us']:.1f}us "
            f"serial={res_i8_k8['serial_us']:.1f}us speedup={res_i8_k8['speedup']:.2f}x"
        )
        # Mock runs CPU emulation in-process (minimal fence overhead); verify non-regression
        self.assertGreater(res_i8_k8["speedup"], 0.8, f"unexpected mock regression: {res_i8_k8}")

    # ------------------------------------------------------------------ #
    # Test 3: Public API security negatives on mock://
    # ------------------------------------------------------------------ #
    def test_03_mock_api_security_negatives(self) -> None:
        res = self._run_json(self.mock_probe_bin, "api_negatives", "mock://", "1")
        self.assertEqual(res["open_rc"], 0)
        self.assertEqual(res["null_ctx"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(res["null_items"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(res["zero_items"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["align_w1"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(res["align_w32"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(res["align_w63"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(res["align_e4"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(res["oob_w"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(res["oob_e"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(res["wrap_w"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(res["wrap_e"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(res["null_w_flag"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(res["null_e_flag"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(res["null_w_off"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["null_e_off"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["bad_flags"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["bad_rsvd"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["foreign_bo"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(res["delta_failed_jobs"], 0)

    # ------------------------------------------------------------------ #
    # Test 4: Live FPGA `npu://` single-fence MoE Slab BO
    # ------------------------------------------------------------------ #
    @unittest.skipUnless(_HAS_LIVE_NPU, "NPU char device node not accessible")
    def test_04_live_npu_moe_slab_single_fence(self) -> None:
        hw = self._run_json(self.prod_probe_bin, "hw_info", "npu://")
        self.assertEqual(hw["open_rc"], 0, f"failed to open npu://: {hw}")
        self.assertEqual(hw["hw_rc"], 0, f"failed to query hw_info on npu://: {hw}")

        tm = int(hw["tile_m"])
        tk = int(hw["tile_k"])
        tn = int(hw["tile_n"])
        feat = int(hw["feature_mask"])
        dt_mask = int(hw["dtype_mask"])
        has_i32 = (dt_mask & _DTYPE_BIT_INT32) != 0
        has_lowbit = (feat & _FEAT_LOWBIT) != 0
        bo_kind = "device_only" if int(hw["mem_is_device_local"]) != 0 else "host_rw"

        # (a) INT8 -> INT8 with BOTH const_bo_offset AND epi_bo_offset (DEVICE_ONLY Slab BO on VRAM!)
        res_i8_epi = self._run_moe_slab_case(
            probe_bin=self.prod_probe_bin,
            uri="npu://",
            hw=hw,
            tag="live_npu_i8_i8_epi_k8",
            m=tm, k=tk * 2, n=tn * 2,
            w_dtype=DType.INT8,
            out_dtype=DType.INT8,
            group_size=0,
            num_experts=8,
            k_indices=[3, 0, 7, 2, 5, 1, 6, 4],
            bo_kind=bo_kind,
            use_host_io=0,
            has_external_template=0,
            shared_x=True,
            bench_iters=20,
            seed=201,
        )

        msg_parts = [
            f"INT8->INT8+epi({bo_kind}): batch={res_i8_epi['batch_us']:.1f}us "
            f"serial={res_i8_epi['serial_us']:.1f}us speedup={res_i8_epi['speedup']:.2f}x"
        ]

        # (b) INT8 -> INT32 if bitstream supports INT32 output
        if has_i32:
            res_i8_i32 = self._run_moe_slab_case(
                probe_bin=self.prod_probe_bin,
                uri="npu://",
                hw=hw,
                tag="live_npu_i8_i32_k8",
                m=tm, k=tk * 2, n=tn * 2,
                w_dtype=DType.INT8,
                out_dtype=DType.INT32,
                group_size=0,
                num_experts=8,
                k_indices=[7, 5, 3, 1, 6, 4, 2, 0],
                bo_kind="host_rw",
                use_host_io=0,
                has_external_template=1,
                shared_x=False,
                bench_iters=20,
                seed=202,
            )
            msg_parts.append(
                f"INT8->INT32(host_rw): batch={res_i8_i32['batch_us']:.1f}us "
                f"serial={res_i8_i32['serial_us']:.1f}us speedup={res_i8_i32['speedup']:.2f}x"
            )

        # (c) W4A8 -> INT32 if bitstream supports LOWBIT + INT32 (or W4A8 -> INT8 otherwise)
        if has_lowbit:
            gs = max(32, tk)
            out_dt_w4 = DType.INT32 if has_i32 else DType.INT8
            res_w4 = self._run_moe_slab_case(
                probe_bin=self.prod_probe_bin,
                uri="npu://",
                hw=hw,
                tag=f"live_npu_w4_{out_dt_w4.name.lower()}_k8",
                m=tm, k=gs * 2, n=tn * 2,
                w_dtype=DType.INT4,
                out_dtype=out_dt_w4,
                group_size=gs,
                num_experts=8,
                k_indices=[2, 6, 0, 4, 7, 3, 5, 1],
                bo_kind=bo_kind,
                use_host_io=0,
                has_external_template=1,
                shared_x=True,
                bench_iters=20,
                seed=203,
            )
            msg_parts.append(
                f"W4A8->{out_dt_w4.name}({bo_kind}): batch={res_w4['batch_us']:.1f}us "
                f"serial={res_w4['serial_us']:.1f}us speedup={res_w4['speedup']:.2f}x"
            )

        print(f"\n[live npu:// tile={tm}x{tn}x{tk} K=8] " + " | ".join(msg_parts))
        self.assertGreater(res_i8_epi["speedup"], 1.0, f"expected live speedup > 1.0: {res_i8_epi}")

    # ------------------------------------------------------------------ #
    # Test 5: Live FPGA `npu://` public API + direct kernel UAPI negatives
    # ------------------------------------------------------------------ #
    @unittest.skipUnless(_HAS_LIVE_NPU, "NPU char device node not accessible")
    def test_05_live_npu_and_kernel_uapi_security_negatives(self) -> None:
        # Public API negatives against prod liblitenpu.so + npu://
        api_res = self._run_json(self.prod_probe_bin, "api_negatives", "npu://", "1")
        self.assertEqual(api_res["open_rc"], 0)
        self.assertEqual(api_res["align_w1"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(api_res["align_e4"], _LITENPU_ERR_ALIGNMENT)
        self.assertEqual(api_res["oob_w"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(api_res["oob_e"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(api_res["wrap_w"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(api_res["wrap_e"], _LITENPU_ERR_BOUNDS)
        self.assertEqual(api_res["null_w_flag"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(api_res["null_e_flag"], _LITENPU_ERR_NULL_PTR)
        self.assertEqual(api_res["foreign_bo"], _LITENPU_ERR_INVALID_ARG)
        self.assertEqual(api_res["delta_failed_jobs"], 0)

        # Direct kernel UAPI ioctl negatives bypassing userspace driver completely!
        k_res = self._run_json(self.kernel_uapi_probe_bin, _NPU_DEV_PATH)
        self.assertEqual(k_res["open_errno"], 0)
        self.assertEqual(k_res["rc_g_ok"], 0)
        self.assertEqual(k_res["err_align"], k_res["einval"], f"kernel misaligned offset: {k_res}")
        self.assertEqual(k_res["err_oob"], k_res["eacces"], f"kernel OOB offset: {k_res}")
        self.assertEqual(k_res["err_wrap"], k_res["eacces"], f"kernel 64-bit wrap: {k_res}")
        self.assertIn(k_res["err_bad_bo"], (k_res["enoent"], k_res["einval"]), f"kernel bad BO: {k_res}")
        # Malicious WRITE into WEIGHTS and LUT must both be rejected by kernel with EACCES
        self.assertEqual(k_res["rc_g_wr_w"], 0, f"malicious WEIGHTS graph create: {k_res}")
        self.assertEqual(k_res["err_wr_w"], k_res["eacces"], f"kernel WRITE->WEIGHTS: {k_res}")
        self.assertEqual(k_res["rc_g_wr_lut"], 0, f"malicious LUT graph create: {k_res}")
        self.assertEqual(k_res["err_wr_lut"], k_res["eacces"], f"kernel WRITE->LUT: {k_res}")
        self.assertEqual(k_res["delta_failed_jobs"], 0)

    # ------------------------------------------------------------------ #
    # Test 6: Mixed override batch regression (BUG-10) on mock:// & npu://
    # ------------------------------------------------------------------ #
    def test_06_mixed_override_batch_bug10(self) -> None:
        targets = [("mock://", self.mock_probe_bin)]
        if _HAS_LIVE_NPU:
            targets.append(("npu://", self.prod_probe_bin))
        for uri, probe_bin in targets:
            with self.subTest(uri=uri):
                res = self._run_json(probe_bin, "mixed_override_batch", uri)
                self.assertEqual(res["open_rc"], 0, f"{uri}: {res}")
                self.assertEqual(res["case_a_rc"], 0, f"{uri}: Case A failed: {res}")
                self.assertEqual(res["case_a_exact"], 1, f"{uri}: Case A mismatch: {res}")
                self.assertEqual(res["case_a_delta_sub"], 1, f"{uri}: Case A expected 1 job: {res}")
                self.assertEqual(res["case_a_delta_fail"], 0, f"{uri}: Case A failed jobs: {res}")
                if res["case_b_skipped"] == 0:
                    self.assertEqual(res["case_b_rc1"], 0, f"{uri}: Case B batch 1 failed: {res}")
                    self.assertEqual(res["case_b_rc2"], 0, f"{uri}: Case B batch 2 failed: {res}")
                    self.assertEqual(res["case_b_exact"], 1, f"{uri}: Case B mismatch: {res}")
                    self.assertEqual(res["case_b_delta_sub1"], 1, f"{uri}: Case B batch 1 jobs: {res}")
                    self.assertEqual(res["case_b_delta_sub2"], 1, f"{uri}: Case B batch 2 jobs: {res}")
                    self.assertEqual(res["case_b_delta_fail"], 0, f"{uri}: Case B failed jobs: {res}")

    # ------------------------------------------------------------------ #
    # Test 7: Parallel group distinct-graph dispatch regression (BUG-4)
    # ------------------------------------------------------------------ #
    @unittest.skipUnless(_HAS_LIVE_NPU, "NPU char device node not accessible")
    def test_07_live_npu_parallel_group_distinct_graphs_bug4(self) -> None:
        res = self._run_json(self.prod_probe_bin, "parallel_group_check", "npu://")
        self.assertEqual(res["open_rc"], 0, f"open failed: {res}")
        self.assertEqual(res["pg_rc"], 0, f"litenpu_run_parallel_group failed: {res}")
        self.assertEqual(res["exact"], 1, f"parallel group output mismatch: {res}")
        self.assertEqual(res["delta_failed_jobs"], 0, f"unexpected failed jobs: {res}")
        if int(res["num_cores"]) > 1:
            # Multi-core: distinct graph_handles must NOT coalesce/serialize onto 1 core!
            self.assertEqual(
                res["delta_submitted_jobs"], 2,
                f"BUG-4: 2 distinct graphs on {res['num_cores']}-core NPU were serialized: {res}",
            )
            self.assertEqual(res["delta_completed_jobs"], 2, f"{res}")
            self.assertGreaterEqual(
                int(res["active_cores_delta"]), 2,
                f"BUG-4: expected parallel dispatch across >=2 cores: {res}",
            )
        else:
            self.assertGreaterEqual(int(res["delta_submitted_jobs"]), 1, f"{res}")
            self.assertEqual(res["delta_completed_jobs"], res["delta_submitted_jobs"], f"{res}")

    # ------------------------------------------------------------------ #
    # Test 8: Host-pointer staging BO reuse + zero VRAM leak (PERF-2)
    # ------------------------------------------------------------------ #
    def test_08_host_stage_bo_reuse_and_zero_leak_perf2(self) -> None:
        targets = [("mock://", self.mock_probe_bin)]
        if _HAS_LIVE_NPU:
            targets.append(("npu://", self.prod_probe_bin))
        for uri, probe_bin in targets:
            with self.subTest(uri=uri):
                res = self._run_json(probe_bin, "stage_bo_reuse", uri)
                self.assertEqual(res["open_rc"], 0, f"{uri}: {res}")
                self.assertEqual(res["all_rc_ok"], 1, f"{uri}: batch_ext failed: {res}")
                self.assertEqual(res["all_exact"], 1, f"{uri}: 0-ULP mismatch across reused staging BOs: {res}")
                self.assertEqual(res["delta_failed_jobs"], 0, f"{uri}: failed jobs: {res}")
                # Repeated K=2 reuses cached staging BOs without extra VRAM alloc
                self.assertEqual(
                    res["mem_free_after_k2_b"], res["mem_free_after_k2_a"],
                    f"{uri}: K=2 repeat did not reuse staging BOs: {res}",
                )
                # High-water mark grows cleanly for K=8, then K=4 & K=8 reuse it
                self.assertLessEqual(
                    res["mem_free_after_k8_a"], res["mem_free_after_k2_a"],
                    f"{uri}: K=8 unexpected free increase: {res}",
                )
                self.assertEqual(
                    res["mem_free_after_k4"], res["mem_free_after_k8_a"],
                    f"{uri}: K=4 shrink did not reuse K=8 staging BOs: {res}",
                )
                self.assertEqual(
                    res["mem_free_after_k8_b"], res["mem_free_after_k8_a"],
                    f"{uri}: K=8 repeat did not reuse staging BOs: {res}",
                )
                # Context destroy frees both cached staging BOs -> zero VRAM leak!
                self.assertEqual(
                    res["mem_free_after_destroy"], res["mem_free_before_ctx"],
                    f"{uri}: VRAM leak after context destroy: {res}",
                )


if __name__ == "__main__":
    unittest.main()
