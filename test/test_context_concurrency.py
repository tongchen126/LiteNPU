#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 execution-context concurrency and lifecycle tests.

Compiles a host C probe under ``build/refactor/P5/TEST_CONTEXT_CONCURRENCY``
against the driver common sources and mock backend, using a freshly compiled
v6 package fixture and clean-room numpy oracle golden vectors. The probe
verifies:

* N execution contexts sharing one immutable model concurrently run
  0-ULP outputs in isolated workspaces with shared model BOs across rounds;
* same-context simultaneous/concurrent submission returns
  ``LITENPU_ERR_BUSY`` atomically before mutation with deterministic
  backend-handshake synchronization, and the context remains usable;
* context sync/async/poll/wait/cancel/timeout/destroy-inflight semantics,
  including deferred-cancel success/non-success vs in-flight ``BUSY``,
  pinned BO retention across timeout, and truthful ``last_error`` update/clear;
* named ``bind_io`` validation and bound-view execution with NULL/0 args;
* batch flags (``SPREAD`` rejection, ``GROUP_WAIT``/``DMA_COHERENT_IO``
  acceptance with serial semantics, unknown flags rejection);
* session 1-context sugar equivalence for sync/async/batch outputs and
  preserved negative API validation;
* workspace BO lifecycle recovery after cross-context reset/timeout/deferred-cancel/
  watchdog events and multi-round concurrent 4-context free-all-BOs recovery stress
  (fresh generations, exact BO/device accounting, 0-ULP, no stale permanent failure).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("refactor", "P5", "TEST_CONTEXT_CONCURRENCY")
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_NUM_VARIANTS = 4
_INPUT_BYTES = 24
_OUTPUT_BYTES = 12

_CONTEXT_CONCURRENCY_PROBE_C = r"""
/* Host P5 execution-context concurrency / lifecycle probe (mock + v6 fixture). */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_context.h"

/* Named probe constants (no raw magic numbers in probe logic). */
#define PROBE_ARG_COUNT             3
#define PROBE_RESULT_OK             0
#define PROBE_RESULT_FAIL           1
#define PROBE_ZERO                  0u
#define PROBE_ONE                   1u
#define PROBE_TWO                   2u
#define PROBE_THREE                 3u
#define PROBE_FOUR                  4u
#define PROBE_U64_ZERO              0ULL
#define PROBE_PATH_CAP              512u
#define PROBE_REL_CAP               128u
#define PROBE_ERR_COPY_CAP          256u
#define PROBE_MOCK_URI              "mock://"
#define PROBE_WRAP_MOCK_URI         "mock://?cores=1&features=0xf&onchip_kb=0"
#define PROBE_CORE_COUNT            PROBE_ONE
#define PROBE_CORE_ZERO             PROBE_ZERO
#define PROBE_FEATURE_MASK          0xFu
#define PROBE_MODEL_NUM_IO          PROBE_ONE
#define PROBE_OUT_SENTINEL          0xA5u
#define PROBE_HANDLE_SENTINEL       0x5Au
#define PROBE_BUFFER_GUARD_BYTES    64u
#define PROBE_NUM_CONTEXTS          PROBE_FOUR
#define PROBE_NUM_VARIANTS          PROBE_FOUR
#define PROBE_CONCURRENT_ROUNDS     PROBE_THREE
#define PROBE_FAKE_US_STEP          1000ULL
#define PROBE_FAKE_PERF_STEP        10u
#define PROBE_TIMEOUT_MS            5u
#define PROBE_WAIT_OK_TIMEOUT_MS    100u
#define PROBE_POLL_SPIN_LIMIT       100000u
#define PROBE_RING_ORDER            ((uint8_t)LITENPU_CMDQ_MIN_RING_ORDER)
#define PROBE_RING_SIZE             (PROBE_ONE << PROBE_RING_ORDER)
#define PROBE_RING_USABLE_SLOTS     (PROBE_RING_SIZE - PROBE_ONE)
#define PROBE_RAW_DESC_IN_BASE      PROBE_ONE
#define PROBE_INVALID_LAYOUT        ((uint8_t)(LITENPU_IO_LAYOUT_LOGICAL + PROBE_ONE))
#define PROBE_BATCH_UNKNOWN_FLAG    (PROBE_ONE << 31)
#define PROBE_SMALL_BO_DIVISOR      PROBE_TWO
#define PROBE_FNV_OFFSET            14695981039346656037ULL
#define PROBE_FNV_PRIME             1099511628211ULL
#define PROBE_HANDSHAKE_TIMEOUT_S   5
#define PROBE_CTX_LONG_TIMEOUT_MS   600000u
#define PROBE_MODEL_BO_CAP          LITENPU_RT_MAX_SLOTS
#define PROBE_CORE_BIT(core_id)     (PROBE_ONE << (core_id))

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

/* File / Byte Helpers -------------------------------------------------------------------------- */

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = (size_t)PROBE_ZERO;
    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > (size_t)PROBE_ZERO ? (size_t)sz : (size_t)PROBE_ONE);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)PROBE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_path_join(char *dst, size_t cap, const char *dir, const char *rel)
{
    int n;
    if (dst == NULL || cap == (size_t)PROBE_ZERO || dir == NULL || rel == NULL) {
        return PROBE_RESULT_FAIL;
    }
    n = snprintf(dst, cap, "%s/%s", dir, rel);
    return (n > 0 && (size_t)n < cap) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static uint32_t probe_compare_bytes(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t i;
    uint32_t mism = PROBE_ZERO;
    for (i = (size_t)PROBE_ZERO; i < n; ++i) {
        if (a[i] != b[i]) {
            mism += PROBE_ONE;
        }
    }
    return mism;
}

static void probe_fill_sentinel(uint8_t *buf, size_t len)
{
    memset(buf, (int)PROBE_OUT_SENTINEL, len + (size_t)PROBE_BUFFER_GUARD_BYTES);
}

static int probe_buffer_untouched(const uint8_t *buf, size_t len)
{
    size_t i;
    size_t total = len + (size_t)PROBE_BUFFER_GUARD_BYTES;
    for (i = (size_t)PROBE_ZERO; i < total; ++i) {
        if (buf[i] != (uint8_t)PROBE_OUT_SENTINEL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_check_output(
    const uint8_t *buf,
    const uint8_t *expected,
    size_t out_len)
{
    size_t i;
    if (probe_compare_bytes(buf, expected, out_len) != PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    for (i = (size_t)PROBE_ZERO; i < (size_t)PROBE_BUFFER_GUARD_BYTES; ++i) {
        if (buf[out_len + i] != (uint8_t)PROBE_OUT_SENTINEL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static uint8_t *probe_alloc_out_buf(size_t out_len)
{
    size_t total = out_len + (size_t)PROBE_BUFFER_GUARD_BYTES;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (buf != NULL) {
        probe_fill_sentinel(buf, out_len);
    }
    return buf;
}

static uint64_t probe_fnv1a(const uint8_t *data, uint64_t len)
{
    uint64_t h = PROBE_FNV_OFFSET;
    uint64_t i;
    for (i = PROBE_U64_ZERO; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= PROBE_FNV_PRIME;
    }
    return h;
}

static int probe_handle_is_zero(const litenpu_async_handle_t *h)
{
    if (h == NULL) {
        return PROBE_RESULT_FAIL;
    }
    return (h->handle_id == PROBE_U64_ZERO &&
            h->reserved[0] == PROBE_U64_ZERO &&
            h->reserved[1] == PROBE_U64_ZERO &&
            h->reserved[2] == PROBE_U64_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

/* Model / Fixture / View Helpers --------------------------------------------------------------- */

static int probe_open_mock_dev(litenpu_device_t **dev_out)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    int rc;

    *dev_out = NULL;
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = PROBE_CORE_COUNT;
    mcfg.use_zero_onchip = true;
    mcfg.onchip_kb = PROBE_ZERO;
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = 0u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = PROBE_FEATURE_MASK;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri(PROBE_MOCK_URI, &dcfg, dev_out);
    return rc;
}

static int probe_load_model_fixture(
    litenpu_device_t  *dev,
    const char        *fixdir,
    litenpu_model_t  **model_out)
{
    char pkg_path[PROBE_PATH_CAP];
    uint8_t *pkg = NULL;
    size_t pkg_len = (size_t)PROBE_ZERO;
    litenpu_model_cfg_t mcfg;
    int rc;

    *model_out = NULL;
    if (probe_path_join(pkg_path, sizeof(pkg_path), fixdir, "pkg.bin") != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    pkg = probe_read_file(pkg_path, &pkg_len);
    if (pkg == NULL || pkg_len == (size_t)PROBE_ZERO) {
        free(pkg);
        return PROBE_RESULT_FAIL;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, model_out);
    free(pkg);
    return rc;
}

static int probe_get_single_io(
    const litenpu_model_t *model,
    litenpu_io_info_t     *in_info,
    litenpu_io_info_t     *out_info)
{
    if (model == NULL || in_info == NULL || out_info == NULL) {
        return PROBE_RESULT_FAIL;
    }
    if (litenpu_model_num_inputs(model) != PROBE_MODEL_NUM_IO ||
        litenpu_model_num_outputs(model) != PROBE_MODEL_NUM_IO) {
        return PROBE_RESULT_FAIL;
    }
    memset(in_info, PROBE_ZERO, sizeof(*in_info));
    memset(out_info, PROBE_ZERO, sizeof(*out_info));
    if (litenpu_model_get_input_info(model, PROBE_ZERO, in_info) != LITENPU_OK ||
        litenpu_model_get_output_info(model, PROBE_ZERO, out_info) != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (in_info->byte_size == PROBE_ZERO || out_info->byte_size == PROBE_ZERO) {
        return PROBE_RESULT_FAIL;
    }
    if (in_info->name[0] == '\0' || out_info->name[0] == '\0') {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

typedef struct {
    uint8_t *in;
    size_t   in_len;
    uint8_t *exp;
    size_t   out_len;
} probe_variant_t;

static void probe_free_variant(probe_variant_t *v)
{
    if (v == NULL) {
        return;
    }
    free(v->in);
    free(v->exp);
    v->in = NULL;
    v->exp = NULL;
    v->in_len = (size_t)PROBE_ZERO;
    v->out_len = (size_t)PROBE_ZERO;
}

static int probe_load_variants(
    const char          *fixdir,
    probe_variant_t     *variants,
    uint32_t             count,
    uint32_t             in_bytes,
    uint32_t             out_bytes)
{
    uint32_t i;
    if (variants == NULL || count > PROBE_NUM_VARIANTS) {
        return PROBE_RESULT_FAIL;
    }
    memset(variants, PROBE_ZERO, (size_t)PROBE_NUM_VARIANTS * sizeof(*variants));
    for (i = PROBE_ZERO; i < count; ++i) {
        char rel[PROBE_REL_CAP];
        char path[PROBE_PATH_CAP];
        int n;
        n = snprintf(rel, sizeof(rel), "input_%u.bin", i);
        if (n <= 0 || (size_t)n >= sizeof(rel) ||
            probe_path_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
        variants[i].in = probe_read_file(path, &variants[i].in_len);
        n = snprintf(rel, sizeof(rel), "expected_%u.bin", i);
        if (n <= 0 || (size_t)n >= sizeof(rel) ||
            probe_path_join(path, sizeof(path), fixdir, rel) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
        variants[i].exp = probe_read_file(path, &variants[i].out_len);
        if (variants[i].in == NULL || variants[i].exp == NULL ||
            variants[i].in_len != (size_t)in_bytes ||
            variants[i].out_len != (size_t)out_bytes) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static void probe_free_variants(probe_variant_t *variants, uint32_t count)
{
    uint32_t i;
    if (variants == NULL) {
        return;
    }
    for (i = PROBE_ZERO; i < count && i < PROBE_NUM_VARIANTS; ++i) {
        probe_free_variant(&variants[i]);
    }
}

static int probe_make_view_from_info(
    litenpu_tensor_view_t    *view,
    const litenpu_io_info_t  *info,
    void                     *data)
{
    uint32_t d;
    if (view == NULL || info == NULL) {
        return PROBE_RESULT_FAIL;
    }
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = PROBE_ZERO; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    view->scale = 0.0f;
    view->zero_point = 0;
    return PROBE_RESULT_OK;
}

static int probe_make_views_for_model(
    const litenpu_model_t *model,
    litenpu_tensor_view_t *in_view,
    void                  *in_data,
    litenpu_tensor_view_t *out_view,
    void                  *out_data)
{
    litenpu_io_info_t info;
    int rc;

    memset(&info, PROBE_ZERO, sizeof(info));
    rc = litenpu_model_get_input_info(model, PROBE_ZERO, &info);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (probe_make_view_from_info(in_view, &info, in_data) != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    memset(&info, PROBE_ZERO, sizeof(info));
    rc = litenpu_model_get_output_info(model, PROBE_ZERO, &info);
    if (rc != LITENPU_OK) {
        return PROBE_RESULT_FAIL;
    }
    return probe_make_view_from_info(out_view, &info, out_data);
}

typedef struct {
    uint32_t      count;
    litenpu_bo_t *bos[PROBE_MODEL_BO_CAP];
    uint64_t      hashes[PROBE_MODEL_BO_CAP];
} probe_model_bo_snapshot_t;

static int probe_snapshot_model_bos(
    const litenpu_model_t       *model,
    probe_model_bo_snapshot_t   *snap)
{
    litenpu_rt_model_t *rt;
    uint32_t i;

    if (model == NULL || snap == NULL) {
        return PROBE_RESULT_FAIL;
    }
    memset(snap, PROBE_ZERO, sizeof(*snap));
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL || !litenpu_rt_model_is_initialized(rt)) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        const uint8_t *host_ptr;
        uint64_t size;
        if (s == NULL) {
            return PROBE_RESULT_FAIL;
        }
        if (!litenpu_rt_owner_is_model_owned(s->owner_class)) {
            continue;
        }
        if (s->bo == NULL || snap->count >= PROBE_MODEL_BO_CAP) {
            return PROBE_RESULT_FAIL;
        }
        host_ptr = (const uint8_t *)litenpu_bo_host_ptr(s->bo);
        size = litenpu_bo_size(s->bo);
        if (host_ptr == NULL || size == PROBE_U64_ZERO) {
            return PROBE_RESULT_FAIL;
        }
        snap->bos[snap->count] = s->bo;
        snap->hashes[snap->count] = probe_fnv1a(host_ptr, size);
        snap->count += PROBE_ONE;
    }
    return (snap->count > PROBE_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static int probe_verify_model_bos(
    const litenpu_model_t             *model,
    const probe_model_bo_snapshot_t   *before)
{
    probe_model_bo_snapshot_t after;
    uint32_t i;
    if (probe_snapshot_model_bos(model, &after) != PROBE_RESULT_OK) {
        return PROBE_RESULT_FAIL;
    }
    if (after.count != before->count) {
        return PROBE_RESULT_FAIL;
    }
    for (i = PROBE_ZERO; i < before->count; ++i) {
        if (after.bos[i] != before->bos[i] || after.hashes[i] != before->hashes[i]) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static uint32_t probe_count_pinned_bos(const litenpu_device_t *dev)
{
    uint32_t pinned = PROBE_ZERO;
    uint32_t i;
    if (dev == NULL) {
        return PROBE_ZERO;
    }
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = PROBE_ZERO; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u && chunk->slots[i].pin_count > 0u) {
                    pinned += PROBE_ONE;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = PROBE_ZERO; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u && dev->bo_slots[i].pin_count > 0u) {
                pinned += PROBE_ONE;
            }
        }
    }
    return pinned;
}

static uint32_t probe_active_bo_count(const litenpu_device_t *dev)
{
    uint32_t n = PROBE_ZERO;
    uint32_t i;
    if (dev == NULL) {
        return PROBE_ZERO;
    }
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = PROBE_ZERO; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    n += PROBE_ONE;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = PROBE_ZERO; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) {
                n += PROBE_ONE;
            }
        }
    }
    return n;
}

static uint32_t probe_model_bo_count(const litenpu_model_t *model)
{
    litenpu_rt_model_t *rt;
    uint32_t n = PROBE_ZERO;
    uint32_t i;
    if (model == NULL) {
        return PROBE_ZERO;
    }
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL) {
        return PROBE_ZERO;
    }
    for (i = PROBE_ZERO; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        if (s != NULL && litenpu_rt_owner_is_model_owned(s->owner_class) &&
            s->bo != NULL && s->bo->in_use != 0u) {
            n += PROBE_ONE;
        }
    }
    return n;
}

static uint32_t probe_bo_is_model_owned(
    const litenpu_model_t *model,
    const litenpu_bo_t    *bo)
{
    litenpu_rt_model_t *rt;
    uint32_t i;
    if (model == NULL || bo == NULL) {
        return PROBE_ZERO;
    }
    rt = litenpu_model_get_rt_model(model);
    if (rt == NULL) {
        return PROBE_ZERO;
    }
    for (i = PROBE_ZERO; i < litenpu_rt_model_slot_count(rt); ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        if (s != NULL && litenpu_rt_owner_is_model_owned(s->owner_class) &&
            s->bo == bo) {
            return PROBE_ONE;
        }
    }
    return PROBE_ZERO;
}

static int probe_free_all_workspace_bos(
    litenpu_device_t      *dev,
    const litenpu_model_t *model,
    uint32_t              *freed_out,
    uint32_t              *busy_out)
{
    uint32_t freed = PROBE_ZERO;
    uint32_t busy = PROBE_ZERO;
    uint32_t round;
    uint32_t i;

    for (round = PROBE_ZERO; round < PROBE_TWO; ++round) {
        bool want_subview = (round == PROBE_ZERO);
        if (dev->bo_chunks != NULL) {
            litenpu_bo_chunk_t *chunk = dev->bo_chunks;
            while (chunk != NULL) {
                for (i = PROBE_ZERO; i < chunk->cap; ++i) {
                    litenpu_bo_t *bo = &chunk->slots[i];
                    if (bo->in_use == PROBE_ZERO ||
                        probe_bo_is_model_owned(model, bo) != PROBE_ZERO ||
                        ((bo->is_subview != 0u) != want_subview)) {
                        continue;
                    }
                    if (litenpu_bo_free(dev, bo) == LITENPU_OK) {
                        freed += PROBE_ONE;
                    } else {
                        busy += PROBE_ONE;
                    }
                }
                chunk = chunk->next;
            }
        } else if (dev->bo_slots != NULL) {
            for (i = PROBE_ZERO; i < dev->bo_slot_cap; ++i) {
                litenpu_bo_t *bo = &dev->bo_slots[i];
                if (bo->in_use == PROBE_ZERO ||
                    probe_bo_is_model_owned(model, bo) != PROBE_ZERO ||
                    ((bo->is_subview != 0u) != want_subview)) {
                    continue;
                }
                if (litenpu_bo_free(dev, bo) == LITENPU_OK) {
                    freed += PROBE_ONE;
                } else {
                    busy += PROBE_ONE;
                }
            }
        }
    }
    if (freed_out != NULL) {
        *freed_out = freed;
    }
    if (busy_out != NULL) {
        *busy_out = busy;
    }
    return busy == PROBE_ZERO ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

/* Async Poll Helpers --------------------------------------------------------------------------- */

static int probe_context_poll_done(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t              *spins_out)
{
    uint32_t spins = PROBE_ZERO;
    int rc;
    for (;;) {
        rc = litenpu_context_poll(ctx, handle);
        if (rc != LITENPU_POLL_PENDING) {
            break;
        }
        spins += PROBE_ONE;
        if (spins >= PROBE_POLL_SPIN_LIMIT) {
            break;
        }
    }
    if (spins_out != NULL) {
        *spins_out = spins;
    }
    return rc;
}

static int probe_session_poll_done(
    litenpu_session_t     *sess,
    litenpu_async_handle_t handle,
    uint32_t              *spins_out)
{
    uint32_t spins = PROBE_ZERO;
    int rc;
    for (;;) {
        rc = litenpu_session_poll(sess, handle);
        if (rc != LITENPU_POLL_PENDING) {
            break;
        }
        spins += PROBE_ONE;
        if (spins >= PROBE_POLL_SPIN_LIMIT) {
            break;
        }
    }
    if (spins_out != NULL) {
        *spins_out = spins;
    }
    return rc;
}

/* Wrapper Mock Backend (Hold Core / Gate WPTR / Deterministic Handshake) ------------------------ */

typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    int             gate_enabled;
    int             gate_entered;
    int             gate_release;
    uint32_t        held_reads;
    uint32_t        done_count;
} probe_hs_t;

typedef struct {
    void         *inner_bctx;
    uint64_t      fake_now_us;
    uint32_t      hold_mask;
    uint32_t      hold_rptr[LITENPU_MAX_CORES];
    uint32_t      hold_seq[LITENPU_MAX_CORES];
    uint32_t      held_wptr[LITENPU_MAX_CORES];
    uint8_t       has_held_wptr[LITENPU_MAX_CORES];
    uint32_t      prog_perf_mask;
    uint32_t      fake_perf[LITENPU_MAX_CORES];
    probe_hs_t    hs;
} probe_wrap_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

static void probe_hs_init(probe_hs_t *hs)
{
    memset(hs, PROBE_ZERO, sizeof(*hs));
    (void)pthread_mutex_init(&hs->mtx, NULL);
    (void)pthread_cond_init(&hs->cv, NULL);
}

static void probe_hs_destroy(probe_hs_t *hs)
{
    (void)pthread_cond_destroy(&hs->cv);
    (void)pthread_mutex_destroy(&hs->mtx);
}

static int probe_hs_timedwait_locked(probe_hs_t *hs)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return -1;
    }
    ts.tv_sec += PROBE_HANDSHAKE_TIMEOUT_S;
    return pthread_cond_timedwait(&hs->cv, &hs->mtx, &ts);
}

static void probe_gate_enable(probe_hs_t *hs)
{
    pthread_mutex_lock(&hs->mtx);
    hs->gate_enabled = 1;
    hs->gate_entered = 0;
    hs->gate_release = 0;
    hs->done_count = PROBE_ZERO;
    pthread_mutex_unlock(&hs->mtx);
}

static void probe_gate_disable(probe_hs_t *hs)
{
    pthread_mutex_lock(&hs->mtx);
    hs->gate_enabled = 0;
    hs->gate_entered = 0;
    hs->gate_release = 0;
    hs->done_count = PROBE_ZERO;
    pthread_cond_broadcast(&hs->cv);
    pthread_mutex_unlock(&hs->mtx);
}

static int probe_wait_gate_entered(probe_hs_t *hs)
{
    int ok = PROBE_RESULT_OK;
    pthread_mutex_lock(&hs->mtx);
    while (hs->gate_entered == 0) {
        if (probe_hs_timedwait_locked(hs) != 0) {
            ok = PROBE_RESULT_FAIL;
            break;
        }
    }
    pthread_mutex_unlock(&hs->mtx);
    return ok;
}

static void probe_gate_release(probe_hs_t *hs)
{
    pthread_mutex_lock(&hs->mtx);
    hs->gate_release = 1;
    pthread_cond_broadcast(&hs->cv);
    pthread_mutex_unlock(&hs->mtx);
}

static void probe_hs_worker_done(probe_hs_t *hs)
{
    pthread_mutex_lock(&hs->mtx);
    hs->done_count += PROBE_ONE;
    pthread_cond_broadcast(&hs->cv);
    pthread_mutex_unlock(&hs->mtx);
}

static int probe_wait_done_at_least(probe_hs_t *hs, uint32_t target)
{
    int ok = PROBE_RESULT_OK;
    pthread_mutex_lock(&hs->mtx);
    while (hs->done_count < target) {
        if (probe_hs_timedwait_locked(hs) != 0) {
            ok = PROBE_RESULT_FAIL;
            break;
        }
    }
    pthread_mutex_unlock(&hs->mtx);
    return ok;
}

static uint32_t probe_snapshot_held_reads(probe_hs_t *hs)
{
    uint32_t val;
    pthread_mutex_lock(&hs->mtx);
    val = hs->held_reads;
    pthread_mutex_unlock(&hs->mtx);
    return val;
}

static int probe_wait_held_reads_after(probe_hs_t *hs, uint32_t snapshot)
{
    int ok = PROBE_RESULT_OK;
    pthread_mutex_lock(&hs->mtx);
    while (hs->held_reads <= snapshot) {
        if (probe_hs_timedwait_locked(hs) != 0) {
            ok = PROBE_RESULT_FAIL;
            break;
        }
    }
    pthread_mutex_unlock(&hs->mtx);
    return ok;
}

static uint32_t wrap_get_num_cores(void *bctx)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    return g_inner_ops->get_num_cores(w->inner_bctx);
}

static int wrap_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    return g_inner_ops->get_core_topology(w->inner_bctx, core_id, out);
}

static uint32_t wrap_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    uint32_t out = PROBE_ZERO;
    int handled = 0;

    pthread_mutex_lock(&w->hs.mtx);
    if ((w->hold_mask & PROBE_CORE_BIT(core_id)) != 0u) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            out = w->hold_rptr[core_id];
            handled = 1;
        } else if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            out = w->hold_seq[core_id];
            handled = 1;
        } else if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->prog_perf_mask & PROBE_CORE_BIT(core_id)) != 0u) {
                w->fake_perf[core_id] += PROBE_FAKE_PERF_STEP;
            }
            out = w->fake_perf[core_id];
            handled = 1;
        } else if (reg_offset == LITENPU_REG_STATUS) {
            out = LITENPU_STATUS_BUSY;
            handled = 1;
        } else if (reg_offset == LITENPU_REG_CMDQ_STATUS) {
            out = LITENPU_CMDQ_STATUS_BUSY;
            handled = 1;
        }
        if (handled != 0) {
            w->hs.held_reads += PROBE_ONE;
            pthread_cond_broadcast(&w->hs.cv);
            pthread_mutex_unlock(&w->hs.mtx);
            return out;
        }
    }
    pthread_mutex_unlock(&w->hs.mtx);
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_clear_hold_locked(probe_wrap_t *w, uint32_t core_id)
{
    w->hold_mask &= ~PROBE_CORE_BIT(core_id);
    w->prog_perf_mask &= ~PROBE_CORE_BIT(core_id);
    w->has_held_wptr[core_id] = 0u;
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    int stored = 0;

    if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != 0u) ||
        (reg_offset == LITENPU_REG_CMDQ_CTRL && val != 0u)) {
        pthread_mutex_lock(&w->hs.mtx);
        wrap_clear_hold_locked(w, core_id);
        pthread_mutex_unlock(&w->hs.mtx);
    }
    if (reg_offset == LITENPU_REG_CMDQ_WPTR) {
        pthread_mutex_lock(&w->hs.mtx);
        if (w->hs.gate_enabled != 0) {
            w->hs.gate_entered = 1;
            pthread_cond_broadcast(&w->hs.cv);
            while (w->hs.gate_release == 0) {
                if (probe_hs_timedwait_locked(&w->hs) != 0) {
                    break;
                }
            }
        }
        if ((w->hold_mask & PROBE_CORE_BIT(core_id)) != 0u) {
            w->held_wptr[core_id] = val;
            w->has_held_wptr[core_id] = 1u;
            stored = 1;
        }
        pthread_mutex_unlock(&w->hs.mtx);
        if (stored != 0) {
            return;
        }
    }
    g_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int wrap_mem_alloc64(
    void *bctx,
    uint64_t size,
    uint64_t align,
    litenpu_dev_addr_t *dev_addr_out,
    void **host_ptr_out)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(
    void *bctx,
    litenpu_dev_addr_t dev_addr,
    void *host_ptr,
    uint64_t size)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    g_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int wrap_mem_sync64(
    void *bctx,
    litenpu_dev_addr_t dev_addr,
    void *host_ptr,
    uint64_t size,
    uint32_t dir)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t wrap_now_us(void *bctx)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    uint64_t out;
    pthread_mutex_lock(&w->hs.mtx);
    w->fake_now_us += PROBE_FAKE_US_STEP;
    out = w->fake_now_us;
    pthread_mutex_unlock(&w->hs.mtx);
    return out;
}

static const litenpu_backend_ops_t g_wrap_ops = {
    "wrap_mock",
    NULL,
    NULL,
    wrap_get_num_cores,
    wrap_get_core_topology,
    wrap_reg_read32,
    wrap_reg_write32,
    wrap_mem_alloc64,
    wrap_mem_free64,
    wrap_mem_sync64,
    NULL,
    wrap_now_us
};

static int probe_open_wrap_dev(
    litenpu_device_t  **dev_out,
    probe_wrap_t       *w,
    void              **inner_out)
{
    litenpu_device_cfg_t cfg;
    int rc;

    memset(w, PROBE_ZERO, sizeof(*w));
    probe_hs_init(&w->hs);
    *inner_out = NULL;
    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(PROBE_WRAP_MOCK_URI, NULL, inner_out);
    if (rc != LITENPU_OK) {
        probe_hs_destroy(&w->hs);
        return rc;
    }
    w->inner_bctx = *inner_out;
    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = false;
    cfg.cmdq_ring_order = PROBE_RING_ORDER;
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(*inner_out);
        *inner_out = NULL;
        probe_hs_destroy(&w->hs);
    }
    return rc;
}

static void probe_close_wrap_dev(litenpu_device_t *dev, void *inner_bctx, probe_wrap_t *w)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (inner_bctx != NULL) {
        g_inner_ops->close(inner_bctx);
    }
    probe_hs_destroy(&w->hs);
}

static void wrap_hold_core(probe_wrap_t *w, uint32_t core_id, int progressing)
{
    uint32_t rptr;
    uint32_t seq;
    uint32_t perf;

    rptr = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    seq = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    perf = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_PERF_CYCLES);
    pthread_mutex_lock(&w->hs.mtx);
    w->hold_rptr[core_id] = rptr;
    w->hold_seq[core_id] = seq;
    w->fake_perf[core_id] = perf;
    w->has_held_wptr[core_id] = 0u;
    w->hold_mask |= PROBE_CORE_BIT(core_id);
    if (progressing != 0) {
        w->prog_perf_mask |= PROBE_CORE_BIT(core_id);
    } else {
        w->prog_perf_mask &= ~PROBE_CORE_BIT(core_id);
    }
    pthread_mutex_unlock(&w->hs.mtx);
}

static void wrap_release_core(probe_wrap_t *w, uint32_t core_id)
{
    uint32_t held;
    uint8_t has;
    pthread_mutex_lock(&w->hs.mtx);
    held = w->held_wptr[core_id];
    has = w->has_held_wptr[core_id];
    wrap_clear_hold_locked(w, core_id);
    pthread_mutex_unlock(&w->hs.mtx);
    if (has != 0u) {
        g_inner_ops->reg_write32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_WPTR, held);
    }
}

/* Worker Thread Functions ---------------------------------------------------------------------- */

typedef struct {
    litenpu_context_t     *ctx;
    const litenpu_model_t *model;
    const uint8_t         *in_buf;
    const uint8_t         *exp_buf;
    size_t                 out_len;
    uint8_t               *out_buf;
    uint32_t               rounds;
    uint32_t               rounds_ok;
    uint32_t               mismatches;
    int                    last_rc;
    pthread_barrier_t     *barrier;
} probe_worker_arg_t;

static void *probe_concurrency_worker(void *arg)
{
    probe_worker_arg_t *w = (probe_worker_arg_t *)arg;
    uint32_t round;

    w->rounds_ok = PROBE_ZERO;
    w->mismatches = PROBE_ZERO;
    w->last_rc = LITENPU_OK;
    for (round = PROBE_ZERO; round < w->rounds; ++round) {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        int prep;
        int rc;

        memset(&stats, PROBE_ZERO, sizeof(stats));
        probe_fill_sentinel(w->out_buf, w->out_len);
        prep = probe_make_views_for_model(
            w->model, &in_v, (void *)(uintptr_t)w->in_buf, &out_v, w->out_buf);
        (void)pthread_barrier_wait(w->barrier);
        if (prep == PROBE_RESULT_OK) {
            rc = litenpu_context_run(w->ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        } else {
            rc = PROBE_RESULT_FAIL;
        }
        if (rc == LITENPU_OK &&
            probe_check_output(w->out_buf, w->exp_buf, w->out_len) == PROBE_RESULT_OK &&
            stats.logical_ops > PROBE_U64_ZERO) {
            w->rounds_ok += PROBE_ONE;
        } else {
            w->mismatches += PROBE_ONE;
            w->last_rc = (rc != LITENPU_OK) ? rc : LITENPU_ERR_BACKEND;
        }
        (void)pthread_barrier_wait(w->barrier);
    }
    return NULL;
}

typedef struct {
    litenpu_context_t     *ctx;
    const litenpu_model_t *model;
    const uint8_t         *in_buf;
    const uint8_t         *exp_buf;
    size_t                 out_len;
    uint8_t               *out_buf;
    pthread_barrier_t     *barrier;
    probe_hs_t            *hs;
    int                    rc;
    int                    ok_match;
    int                    busy_untouched;
} probe_submit_arg_t;

static void *probe_submit_worker(void *arg)
{
    probe_submit_arg_t *a = (probe_submit_arg_t *)arg;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    int prep;

    memset(&stats, PROBE_ZERO, sizeof(stats));
    a->ok_match = PROBE_RESULT_FAIL;
    a->busy_untouched = PROBE_RESULT_FAIL;
    probe_fill_sentinel(a->out_buf, a->out_len);
    prep = probe_make_views_for_model(
        a->model, &in_v, (void *)(uintptr_t)a->in_buf, &out_v, a->out_buf);
    (void)pthread_barrier_wait(a->barrier);
    if (prep == PROBE_RESULT_OK) {
        a->rc = litenpu_context_run(a->ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
    } else {
        a->rc = PROBE_RESULT_FAIL;
    }
    if (a->rc == LITENPU_OK && stats.logical_ops > PROBE_U64_ZERO) {
        a->ok_match = probe_check_output(a->out_buf, a->exp_buf, a->out_len);
    } else if (a->rc == LITENPU_ERR_BUSY) {
        a->busy_untouched = probe_buffer_untouched(a->out_buf, a->out_len);
    }
    probe_hs_worker_done(a->hs);
    return NULL;
}

typedef struct {
    litenpu_context_t *ctx;
    probe_hs_t        *hs;
} probe_destroy_arg_t;

static void *probe_destroy_worker(void *arg)
{
    probe_destroy_arg_t *d = (probe_destroy_arg_t *)arg;
    litenpu_context_destroy(d->ctx);
    return NULL;
}

/* Test Mode 1: Concurrent N Contexts on Shared Model + Workspace/BO Isolation ------------------ */

static int test_concurrency(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t load_diag;
    litenpu_context_t *ctxs[PROBE_NUM_CONTEXTS];
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_one;
    litenpu_device_info_t info_all;
    litenpu_device_info_t info_after;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_model_bo_snapshot_t snap;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    probe_worker_arg_t args[PROBE_NUM_CONTEXTS];
    pthread_t threads[PROBE_NUM_CONTEXTS];
    pthread_barrier_t barrier;
    uint64_t ws_one;
    uint64_t ws_all;
    uint32_t i;
    int rc;

    memset(ctxs, PROBE_ZERO, sizeof(ctxs));
    memset(variants, PROBE_ZERO, sizeof(variants));
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open plain mock dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info base");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model fixture");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "single IO metadata");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model");
    rt = litenpu_model_get_rt_model(model);
    PROBE_CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt model present");
    PROBE_CHECK(litenpu_rt_model_get_model_bo_required_bytes(rt) > PROBE_U64_ZERO,
          "model BO bytes nonzero");
    PROBE_CHECK(info_model.mem_free_bytes +
          litenpu_rt_model_get_model_bo_required_bytes(rt) == info_base.mem_free_bytes,
          "model residency admission charge");
    PROBE_CHECK(probe_snapshot_model_bos(model, &snap) == PROBE_RESULT_OK, "snapshot model BOs");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load variant fixtures");

    /* Public context creation failure diagnostic (reserved config rejected). */
    {
        litenpu_context_cfg_t bad_cfg;
        litenpu_context_t *bad_ctx = NULL;
        litenpu_context_cfg_init_default(&bad_cfg);
        bad_cfg._reserved_u32 = PROBE_ONE;
        memset(&load_diag, PROBE_OUT_SENTINEL, sizeof(load_diag));
        PROBE_CHECK(litenpu_model_create_context_ex(model, &bad_cfg, &bad_ctx,
                      &load_diag) == LITENPU_ERR_INVALID_ARG && bad_ctx == NULL,
              "context config rejection");
        PROBE_CHECK(load_diag.code == LITENPU_ERR_INVALID_ARG &&
              load_diag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT,
              "context config rejection public diag");
        PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO,
              "context config rejection left pins");
    }

    litenpu_context_cfg_init_default(&ccfg);
    memset(&load_diag, PROBE_OUT_SENTINEL, sizeof(load_diag));
    PROBE_CHECK(litenpu_model_create_context_ex(model, &ccfg, &ctxs[PROBE_ZERO],
          &load_diag) == LITENPU_OK && ctxs[PROBE_ZERO] != NULL,
          "create context 0");
    PROBE_CHECK(load_diag.code == LITENPU_OK &&
          load_diag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&
          load_diag.required_bytes > PROBE_U64_ZERO &&
          load_diag.available_bytes == info_model.mem_free_bytes,
          "context 0 public load diag");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_one) == LITENPU_OK, "info after ctx0");
    ws_one = info_model.mem_free_bytes - info_one.mem_free_bytes;
    PROBE_CHECK(ws_one > PROBE_U64_ZERO, "context workspace charged");
    PROBE_CHECK(probe_verify_model_bos(model, &snap) == PROBE_RESULT_OK,
          "model BOs unchanged after ctx0");

    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_context_cfg_t cfg_i;
        litenpu_context_cfg_init_default(&cfg_i);
        PROBE_CHECK(litenpu_model_create_context(model, &cfg_i, &ctxs[i]) == LITENPU_OK &&
              ctxs[i] != NULL, "create context N");
    }
    PROBE_CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK, "info after N contexts");
    ws_all = info_model.mem_free_bytes - info_all.mem_free_bytes;
    PROBE_CHECK(ws_all == (uint64_t)PROBE_NUM_CONTEXTS * ws_one,
          "N contexts allocate N isolated workspaces");
    PROBE_CHECK(probe_verify_model_bos(model, &snap) == PROBE_RESULT_OK,
          "model BOs unchanged after N contexts");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "no pins after context creation");

    PROBE_CHECK(pthread_barrier_init(&barrier, NULL, PROBE_NUM_CONTEXTS) == 0, "barrier init");
    memset(args, PROBE_ZERO, sizeof(args));
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        args[i].ctx = ctxs[i];
        args[i].model = model;
        args[i].in_buf = variants[i].in;
        args[i].exp_buf = variants[i].exp;
        args[i].out_len = variants[i].out_len;
        args[i].out_buf = probe_alloc_out_buf(variants[i].out_len);
        PROBE_CHECK(args[i].out_buf != NULL, "alloc worker output");
        args[i].rounds = PROBE_CONCURRENT_ROUNDS;
        args[i].barrier = &barrier;
        PROBE_CHECK(pthread_create(&threads[i], NULL, probe_concurrency_worker, &args[i]) == 0,
              "create concurrency worker");
    }
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(pthread_join(threads[i], NULL) == 0, "join concurrency worker");
        PROBE_CHECK(args[i].last_rc == LITENPU_OK && args[i].mismatches == PROBE_ZERO &&
              args[i].rounds_ok == PROBE_CONCURRENT_ROUNDS,
              "concurrent worker 0-ULP every round");
        PROBE_CHECK(strlen(litenpu_context_last_error(ctxs[i])) == (size_t)PROBE_ZERO,
              "worker context last_error clear");
    }
    (void)pthread_barrier_destroy(&barrier);
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "no pins after concurrent rounds");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "info after rounds");
    PROBE_CHECK(info_after.mem_free_bytes == info_all.mem_free_bytes,
          "no workspace leak after rounds");
    PROBE_CHECK(probe_verify_model_bos(model, &snap) == PROBE_RESULT_OK,
          "shared model BOs immutable after concurrent rounds");

    /* Sequential repeat after concurrent rounds must be identical 0-ULP. */
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        probe_fill_sentinel(args[i].out_buf, args[i].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[i].in, &out_v,
                  args[i].out_buf) == PROBE_RESULT_OK, "repeat views");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run(ctxs[i], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
              LITENPU_OK, "sequential repeat run");
        PROBE_CHECK(probe_check_output(args[i].out_buf, variants[i].exp, variants[i].out_len) ==
              PROBE_RESULT_OK, "sequential repeat 0-ULP");
        PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "repeat stats populated");
        PROBE_CHECK(strlen(litenpu_context_last_error(ctxs[i])) == (size_t)PROBE_ZERO,
              "repeat last_error clear");
    }

    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
    }
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "info after ctx destroy");
    PROBE_CHECK(info_after.mem_free_bytes == info_model.mem_free_bytes,
          "context destroy releases workspace");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "no pins after ctx destroy");
    litenpu_model_destroy(model);
    model = NULL;
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "info after model destroy");
    PROBE_CHECK(info_after.mem_free_bytes == info_base.mem_free_bytes,
          "model destroy releases shared BOs");
    litenpu_close(dev);
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        free(args[i].out_buf);
    }
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 2: Same-Context Simultaneous/Concurrent Submit BUSY Atomicity ----------------------- */

static int test_busy_submit(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    void *inner = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    probe_submit_arg_t args[PROBE_NUM_CONTEXTS];
    pthread_t threads[PROBE_NUM_CONTEXTS];
    pthread_barrier_t barrier;
    uint32_t i;
    uint32_t ok_count = PROBE_ZERO;
    uint32_t busy_count = PROBE_ZERO;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    memset(args, PROBE_ZERO, sizeof(args));
    rc = probe_open_wrap_dev(&dev, &w, &inner);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap device busy");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load busy model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "busy IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load busy variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create busy ctx");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "busy baseline pins zero");

    /* Deterministic simultaneous race: gate the first winner inside backend WPTR write. */
    probe_gate_enable(&w.hs);
    PROBE_CHECK(pthread_barrier_init(&barrier, NULL, PROBE_NUM_CONTEXTS) == 0, "busy barrier init");
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        args[i].ctx = ctx;
        args[i].model = model;
        args[i].in_buf = variants[i].in;
        args[i].exp_buf = variants[i].exp;
        args[i].out_len = variants[i].out_len;
        args[i].out_buf = probe_alloc_out_buf(variants[i].out_len);
        PROBE_CHECK(args[i].out_buf != NULL, "alloc busy output");
        args[i].barrier = &barrier;
        args[i].hs = &w.hs;
        PROBE_CHECK(pthread_create(&threads[i], NULL, probe_submit_worker, &args[i]) == 0,
              "create busy worker");
    }
    PROBE_CHECK(probe_wait_gate_entered(&w.hs) == PROBE_RESULT_OK, "winner entered backend gate");
    PROBE_CHECK(probe_wait_done_at_least(&w.hs, PROBE_NUM_CONTEXTS - PROBE_ONE) == PROBE_RESULT_OK,
          "all losing submits returned BUSY before winner release");
    probe_gate_release(&w.hs);
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(pthread_join(threads[i], NULL) == 0, "join busy worker");
    }
    (void)pthread_barrier_destroy(&barrier);
    probe_gate_disable(&w.hs);

    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        if (args[i].rc == LITENPU_OK) {
            ok_count += PROBE_ONE;
            PROBE_CHECK(args[i].ok_match == PROBE_RESULT_OK, "winning submit 0-ULP output");
        } else if (args[i].rc == LITENPU_ERR_BUSY) {
            busy_count += PROBE_ONE;
            PROBE_CHECK(args[i].busy_untouched == PROBE_RESULT_OK,
                  "BUSY submit mutated no output");
        } else {
            PROBE_CHECK(0, "unexpected simultaneous submit rc");
        }
    }
    PROBE_CHECK(ok_count == PROBE_ONE && busy_count == PROBE_NUM_CONTEXTS - PROBE_ONE,
          "exactly one simultaneous submit succeeds, rest BUSY");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "no pins after simultaneous race");

    /* Context remains usable after BUSY replies. */
    {
        uint8_t *out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        PROBE_CHECK(out != NULL, "alloc post-race output");
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
              PROBE_RESULT_OK, "post-race views");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
              LITENPU_OK, "context usable after BUSY");
        PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
              PROBE_RESULT_OK, "post-BUSY run 0-ULP");
        PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
              "post-BUSY success clears error");
        PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "post-BUSY pins zero");

        /* Outstanding async handle: run/run_async/run_batch all reject BUSY before mutation. */
        wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
        probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
        {
            litenpu_async_handle_t h;
            litenpu_async_handle_t h2;
            litenpu_batch_item_t item;
            uint8_t *out_batch = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
            litenpu_tensor_view_t bi;
            litenpu_tensor_view_t bo;
            PROBE_CHECK(out_batch != NULL, "alloc busy batch output");
            PROBE_CHECK(probe_make_views_for_model(
                      model, &bi, (void *)(uintptr_t)variants[PROBE_ONE].in, &bo, out_batch) ==
                  PROBE_RESULT_OK, "busy batch item views");
            probe_fill_sentinel(out_batch, variants[PROBE_ONE].out_len);
            memset(&h, PROBE_ZERO, sizeof(h));
            PROBE_CHECK(litenpu_context_run_async(
                      ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
                  h.handle_id != PROBE_U64_ZERO, "async submit held");
            PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "held async pins BOs");
            rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
            PROBE_CHECK(rc == LITENPU_ERR_BUSY, "run while async outstanding BUSY");
            PROBE_CHECK(probe_buffer_untouched(out, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
                  "busy run mutated no output");
            memset(&h2, PROBE_HANDLE_SENTINEL, sizeof(h2));
            rc = litenpu_context_run_async(
                ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h2);
            PROBE_CHECK(rc == LITENPU_ERR_BUSY && probe_handle_is_zero(&h2) == PROBE_RESULT_OK,
                  "busy async returns BUSY with zeroed handle");
            PROBE_CHECK(probe_buffer_untouched(out, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
                  "busy async mutated no output");
            memset(&item, PROBE_ZERO, sizeof(item));
            item.inputs = &bi;
            item.num_in = PROBE_ONE;
            item.outputs = &bo;
            item.num_out = PROBE_ONE;
            rc = litenpu_context_run_batch(
                ctx, &item, PROBE_ONE, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
            PROBE_CHECK(rc == LITENPU_ERR_BUSY, "busy batch returns BUSY");
            PROBE_CHECK(probe_buffer_untouched(out_batch, variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
                  "busy batch mutated no output");
            PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "busy submissions kept pins held");
            wrap_release_core(&w, PROBE_CORE_ZERO);
            probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
            memset(&stats, PROBE_ZERO, sizeof(stats));
            rc = litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats);
            PROBE_CHECK(rc == LITENPU_OK, "wait held async after release");
            PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
                  PROBE_RESULT_OK, "held async 0-ULP");
            PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "held async completion unpins");
            free(out_batch);
        }
        /* Final usability check after outstanding async completion. */
        probe_fill_sentinel(out, variants[PROBE_ONE].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_v, out) ==
              PROBE_RESULT_OK, "post-async views");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
              LITENPU_OK, "context usable after async complete");
        PROBE_CHECK(probe_check_output(out, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
              PROBE_RESULT_OK, "post-async run 0-ULP");
        free(out);
    }

    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, inner, &w);
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        free(args[i].out_buf);
    }
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 3: Context Sync/Async/Poll/Wait/Last-Error Lifecycle ------------------------------- */

static int test_async_lifecycle(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    uint8_t *out;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t h;
    litenpu_async_handle_t h2;
    litenpu_async_handle_t zero_h;
    uint32_t spins = PROBE_ZERO;
    char first_err[PROBE_ERR_COPY_CAP];
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open lifecycle mock dev");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load lifecycle model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "lifecycle IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load lifecycle variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create lifecycle ctx");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc lifecycle out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "lifecycle views");

    /* Sync 0-ULP + stats + last_error clear. */
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "lifecycle sync run");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "lifecycle sync 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO && stats.total_layers > PROBE_ZERO,
          "lifecycle sync stats");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "lifecycle sync error empty");

    /* Failure sets last_error; next success clears it. */
    PROBE_CHECK(litenpu_context_run(ctx, NULL, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
          LITENPU_ERR_NULL_PTR, "null input array NULL_PTR");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "null input sets last_error");
    (void)snprintf(first_err, sizeof(first_err), "%s", litenpu_context_last_error(ctx));
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ZERO, &out_v, PROBE_ONE, &stats) ==
          LITENPU_ERR_INVALID_ARG, "input count mismatch INVALID_ARG");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO &&
          strcmp(first_err, litenpu_context_last_error(ctx)) != 0,
          "count mismatch updates last_error");
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "success after failure");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "post-failure 0-ULP");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "success clears last_error");

    /* Async poll loop + idempotent DONE + wait unpack + repeat/unknown handle errors. */
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "lifecycle async submit");
    memset(&h2, PROBE_HANDLE_SENTINEL, sizeof(h2));
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h2);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY && probe_handle_is_zero(&h2) == PROBE_RESULT_OK,
          "second async submit BUSY handle zeroed");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY, "sync submit while async active BUSY");
    PROBE_CHECK(probe_buffer_untouched(out, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "sync BUSY while async active untouched");
    rc = probe_context_poll_done(ctx, h, &spins);
    PROBE_CHECK(rc == LITENPU_POLL_DONE && spins < PROBE_POLL_SPIN_LIMIT, "async poll DONE");
    PROBE_CHECK(litenpu_context_poll(ctx, h) == LITENPU_POLL_DONE, "poll DONE idempotent");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) == LITENPU_OK,
          "wait after poll OK");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "poll+wait 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "poll+wait stats");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "poll+wait clears error");
    PROBE_CHECK(litenpu_context_poll(ctx, h) == LITENPU_ERR_JOB_NOT_FOUND,
          "poll consumed handle JOB_NOT_FOUND");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "consumed poll sets last_error");
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) ==
          LITENPU_ERR_JOB_NOT_FOUND, "wait consumed handle JOB_NOT_FOUND");
    PROBE_CHECK(litenpu_context_cancel(ctx, h) == LITENPU_ERR_JOB_NOT_FOUND,
          "cancel consumed handle JOB_NOT_FOUND");

    /* Direct wait path with variant 1. */
    probe_fill_sentinel(out, variants[PROBE_ONE].out_len);
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_v, out) ==
          PROBE_RESULT_OK, "variant1 views");
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "direct wait async submit");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) == LITENPU_OK,
          "direct wait OK");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "direct wait 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "direct wait stats");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "direct wait clears error");

    /* Unknown handle negatives + NULL context last_error. */
    memset(&zero_h, PROBE_ZERO, sizeof(zero_h));
    PROBE_CHECK(litenpu_context_poll(ctx, zero_h) == LITENPU_ERR_JOB_NOT_FOUND, "unknown poll");
    PROBE_CHECK(litenpu_context_wait(ctx, zero_h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) ==
          LITENPU_ERR_JOB_NOT_FOUND, "unknown wait");
    PROBE_CHECK(litenpu_context_cancel(ctx, zero_h) == LITENPU_ERR_JOB_NOT_FOUND, "unknown cancel");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "unknown handle sets last_error");
    PROBE_CHECK(litenpu_context_last_error(NULL) != NULL &&
          strlen(litenpu_context_last_error(NULL)) > (size_t)PROBE_ZERO,
          "NULL context last_error nonempty");
    PROBE_CHECK(litenpu_context_run(NULL, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) ==
          LITENPU_ERR_NULL_PTR, "NULL ctx run NULL_PTR");
    PROBE_CHECK(litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, NULL) ==
          LITENPU_ERR_NULL_PTR, "NULL handle out NULL_PTR");
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "final success clears error");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "final last_error clear");

    free(out);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 4: Timeout Keeps Pending/Busy/Pins + In-Flight Cancel BUSY ------------------------- */

static int test_timeout_inflight(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    void *inner = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    uint8_t *out;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t h;
    litenpu_async_handle_t h2;
    litenpu_batch_item_t item;
    uint8_t *out_batch;
    litenpu_tensor_view_t bi;
    litenpu_tensor_view_t bo;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w, &inner);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap timeout device");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load timeout model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "timeout IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load timeout variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create timeout ctx");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_batch = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
    PROBE_CHECK(out != NULL && out_batch != NULL, "alloc timeout outputs");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "timeout views");
    memset(&item, PROBE_ZERO, sizeof(item));
    PROBE_CHECK(probe_make_views_for_model(
              model, &bi, (void *)(uintptr_t)variants[PROBE_ONE].in, &bo, out_batch) ==
          PROBE_RESULT_OK, "timeout batch views");
    item.inputs = &bi;
    item.num_in = PROBE_ONE;
    item.outputs = &bo;
    item.num_out = PROBE_ONE;

    wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "timeout async submit");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "timeout async pins BOs");

    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_wait(ctx, h, PROBE_TIMEOUT_MS, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "wait timeout HAL_TIMEOUT");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "timeout sets last_error");
    rc = litenpu_context_wait(ctx, h, PROBE_TIMEOUT_MS, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "repeated timeout HAL_TIMEOUT");
    PROBE_CHECK(litenpu_context_poll(ctx, h) == LITENPU_POLL_PENDING, "poll pending after timeout");
    PROBE_CHECK(litenpu_context_cancel(ctx, h) == LITENPU_ERR_BUSY, "in-flight cancel BUSY");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "in-flight cancel BUSY sets last_error");
    rc = litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY, "context stays busy after timeout");
    PROBE_CHECK(probe_buffer_untouched(out, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "busy run after timeout untouched");
    memset(&h2, PROBE_HANDLE_SENTINEL, sizeof(h2));
    rc = litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h2);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY && probe_handle_is_zero(&h2) == PROBE_RESULT_OK,
          "busy async after timeout zeroed handle");
    rc = litenpu_context_run_batch(
        ctx, &item, PROBE_ONE, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY, "busy batch after timeout BUSY");
    PROBE_CHECK(probe_buffer_untouched(out_batch, variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
          "busy batch after timeout untouched");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "timeout keeps BO pins");

    wrap_release_core(&w, PROBE_CORE_ZERO);
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "wait after timeout release OK");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "timeout/release 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "timeout/release stats");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "completion releases BO pins");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "completion clears timeout error");

    /* Context remains usable with next input variant. */
    probe_fill_sentinel(out, variants[PROBE_ONE].out_len);
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_v, out) ==
          PROBE_RESULT_OK, "timeout post views");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "usable after timeout completion");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "post-timeout 0-ULP");

    free(out);
    free(out_batch);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, inner, &w);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 5: Deferred Cancel Succeeds + Retires Non-Success; Context Usable ------------------ */

static int test_deferred_cancel(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    void *inner = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    litenpu_async_handle_t h;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    uint8_t *out;
    uint32_t i;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w, &inner);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap deferred device");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load deferred model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "deferred IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load deferred variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create deferred ctx");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc deferred out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "deferred views");

    wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    litenpu_hw_desc_zero(&desc);
    desc.in_base = PROBE_RAW_DESC_IN_BASE;
    for (i = PROBE_ZERO; i < PROBE_RING_USABLE_SLOTS; ++i) {
        memset(&fence, PROBE_ZERO, sizeof(fence));
        PROBE_CHECK(litenpu_submit_descs(dev, &desc, PROBE_ONE, NULL, &opts, &fence) == LITENPU_OK,
              "fill command ring raw desc");
    }
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].sw_wptr == PROBE_RING_USABLE_SLOTS,
          "command ring filled to usable slots");

    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "deferred async submit");
    PROBE_CHECK(dev->deferred_job_count == PROBE_ONE, "deferred job queued");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "deferred job pins BOs");

    PROBE_CHECK(litenpu_context_cancel(ctx, h) == LITENPU_OK, "deferred cancel OK");
    PROBE_CHECK(dev->deferred_job_count == PROBE_ZERO, "deferred queue entry removed");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "deferred cancel releases pins");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "deferred cancel clears last_error");

    /* Context must not remain busy after deferred cancel (validation error, not BUSY). */
    rc = litenpu_context_run(ctx, NULL, PROBE_ZERO, NULL, PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "context not busy after deferred cancel");
    PROBE_CHECK(litenpu_context_poll(ctx, h) == LITENPU_ERR_BUSY, "cancelled poll non-success BUSY");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "cancelled poll sets last_error");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) == LITENPU_ERR_BUSY,
          "cancelled wait non-success BUSY");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "cancelled wait sets last_error");

    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK, "reset held direct jobs");
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "deferred post-cancel views");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "context usable after deferred cancel");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "post-cancel 0-ULP");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "post-cancel success clears last_error");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "post-cancel pins clear");

    free(out);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, inner, &w);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 6: Destroy With In-Flight Async Waits/Retires and Frees Resources ------------------ */

static int test_destroy_inflight(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    void *inner = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_ctx;
    litenpu_device_info_t info_after;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_async_handle_t h;
    uint8_t *out;
    uint32_t snapshot;
    pthread_t destroy_thread;
    probe_destroy_arg_t darg;
    uint64_t ws_one;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w, &inner);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap destroy device");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "destroy info base");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load destroy model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "destroy IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load destroy variants");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "destroy info model");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = PROBE_CTX_LONG_TIMEOUT_MS;
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create destroy ctx");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_ctx) == LITENPU_OK, "destroy info ctx");
    ws_one = info_model.mem_free_bytes - info_ctx.mem_free_bytes;
    PROBE_CHECK(ws_one > PROBE_U64_ZERO, "destroy ctx workspace charged");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc destroy out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "destroy views");

    wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "destroy async submit");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "destroy async pins BOs");
    snapshot = probe_snapshot_held_reads(&w.hs);
    darg.ctx = ctx;
    darg.hs = &w.hs;
    PROBE_CHECK(pthread_create(&destroy_thread, NULL, probe_destroy_worker, &darg) == 0,
          "create destroy thread");
    PROBE_CHECK(probe_wait_held_reads_after(&w.hs, snapshot) == PROBE_RESULT_OK,
          "destroy thread waits on held in-flight job");
    wrap_release_core(&w, PROBE_CORE_ZERO);
    PROBE_CHECK(pthread_join(destroy_thread, NULL) == 0, "join destroy thread");
    ctx = NULL;

    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "destroy releases BO pins");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "destroy info after");
    PROBE_CHECK(info_after.mem_free_bytes == info_model.mem_free_bytes,
          "destroy with inflight releases workspace");
    litenpu_model_destroy(model);
    model = NULL;
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "destroy info after model");
    PROBE_CHECK(info_after.mem_free_bytes == info_base.mem_free_bytes, "destroy model frees BOs");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "destroy final pins zero");
    free(out);
    probe_close_wrap_dev(dev, inner, &w);

    /* Immediate destroy with an unobserved async request (normal mock). */
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open normal destroy dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "normal destroy base");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load normal destroy model");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "normal destroy model info");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create normal destroy ctx");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc normal destroy out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "normal destroy views");
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "normal destroy async submit");
    litenpu_context_destroy(ctx);
    ctx = NULL;
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "normal destroy pins zero");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "normal destroy info after");
    PROBE_CHECK(info_after.mem_free_bytes == info_model.mem_free_bytes,
          "normal destroy releases workspace");
    litenpu_model_destroy(model);
    PROBE_CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "normal destroy info final");
    PROBE_CHECK(info_after.mem_free_bytes == info_base.mem_free_bytes, "normal destroy model free");
    litenpu_close(dev);
    free(out);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 7: Named bind_io Validation + Bound View Run with NULL/0 Arguments ----------------- */

static int test_bind_io(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_tensor_view_t bad_v;
    litenpu_tensor_view_t in_v1;
    litenpu_bo_t *small_bo = NULL;
    litenpu_run_stats_t stats;
    litenpu_async_handle_t h;
    uint8_t *out;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open bind mock dev");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load bind model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "bind IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load bind variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create bind ctx");
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc bind out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "bind views");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v1, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_v, out) ==
          PROBE_RESULT_OK, "bind variant1 views");
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);

    PROBE_CHECK(litenpu_context_bind_io(NULL, in_info.name, &in_v) == LITENPU_ERR_NULL_PTR,
          "bind NULL ctx NULL_PTR");
    PROBE_CHECK(litenpu_context_bind_io(ctx, NULL, &in_v) == LITENPU_ERR_NULL_PTR,
          "bind NULL name NULL_PTR");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "bind NULL name sets error");
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, NULL) == LITENPU_ERR_NULL_PTR,
          "bind NULL view NULL_PTR");
    PROBE_CHECK(litenpu_context_bind_io(ctx, "missing_io_name", &in_v) == LITENPU_ERR_INVALID_ARG,
          "bind bad name INVALID_ARG");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "bind bad name sets error");

    bad_v = in_v;
    bad_v.shape[PROBE_ZERO] = bad_v.shape[PROBE_ZERO] + 1;
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &bad_v) == LITENPU_ERR_INVALID_ARG,
          "bind bad shape INVALID_ARG");
    bad_v = in_v;
    bad_v.ndim = PROBE_ZERO;
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &bad_v) == LITENPU_ERR_INVALID_ARG,
          "bind bad ndim INVALID_ARG");
    bad_v = in_v;
    bad_v.layout = PROBE_INVALID_LAYOUT;
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &bad_v) == LITENPU_ERR_INVALID_ARG,
          "bind bad layout INVALID_ARG");
    bad_v = in_v;
    bad_v.dtype = (uint8_t)LITENPU_DTYPE_FP16;
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &bad_v) == LITENPU_ERR_UNSUPPORTED_DTYPE,
          "bind bad dtype UNSUPPORTED_DTYPE");
    rc = litenpu_bo_alloc(
        dev, LITENPU_BO_INPUT,
        (uint64_t)(in_info.byte_size / PROBE_SMALL_BO_DIVISOR), &small_bo);
    PROBE_CHECK(rc == LITENPU_OK && small_bo != NULL, "alloc small BO for byte-size bind");
    bad_v = in_v;
    bad_v.bo = small_bo;
    bad_v.bo_offset = PROBE_U64_ZERO;
    bad_v.data = litenpu_bo_host_ptr(small_bo);
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &bad_v) == LITENPU_ERR_BOUNDS,
          "bind wrong byte size BOUNDS");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
          "bind byte-size error sets last_error");
    PROBE_CHECK(litenpu_bo_free(dev, small_bo) == LITENPU_OK, "free small BO");
    small_bo = NULL;
    PROBE_CHECK(litenpu_context_bind_io(ctx, "missing_out_name", &out_v) == LITENPU_ERR_INVALID_ARG,
          "bind output bad name INVALID_ARG");
    bad_v = out_v;
    bad_v.shape[PROBE_ZERO] = bad_v.shape[PROBE_ZERO] + 1;
    PROBE_CHECK(litenpu_context_bind_io(ctx, out_info.name, &bad_v) == LITENPU_ERR_INVALID_ARG,
          "bind output bad shape INVALID_ARG");
    /* Failed binds must not have populated bound views. */
    PROBE_CHECK(litenpu_context_run(ctx, NULL, PROBE_ZERO, NULL, PROBE_ZERO, &stats) ==
          LITENPU_ERR_INVALID_ARG, "incomplete bound views INVALID_ARG");

    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &in_v) == LITENPU_OK,
          "bind input valid");
    PROBE_CHECK(litenpu_context_bind_io(ctx, out_info.name, &out_v) == LITENPU_OK,
          "bind output valid");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "valid bind clears last_error");

    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run(ctx, NULL, PROBE_ZERO, NULL, PROBE_ZERO, &stats) == LITENPU_OK,
          "bound sync run NULL/0");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "bound sync 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "bound sync stats");

    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(ctx, NULL, PROBE_ZERO, NULL, PROBE_ZERO, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "bound async submit NULL/0");
    rc = probe_context_poll_done(ctx, h, NULL);
    PROBE_CHECK(rc == LITENPU_POLL_DONE, "bound async poll DONE");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats) == LITENPU_OK,
          "bound async wait");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "bound async 0-ULP");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "bound async error clear");

    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run_batch(
              ctx, NULL, PROBE_ZERO, LITENPU_BATCH_FLAG_GROUP_WAIT, &stats) == LITENPU_OK,
          "bound batch NULL/0");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "bound batch 0-ULP");
    PROBE_CHECK(stats.logical_ops > PROBE_U64_ZERO, "bound batch stats");

    /* Rebind input to variant 1; bound run must pick up updated stored view. */
    PROBE_CHECK(litenpu_context_bind_io(ctx, in_info.name, &in_v1) == LITENPU_OK,
          "rebind input variant1");
    probe_fill_sentinel(out, variants[PROBE_ONE].out_len);
    PROBE_CHECK(litenpu_context_run(ctx, NULL, PROBE_ZERO, NULL, PROBE_ZERO, &stats) == LITENPU_OK,
          "rebound sync run");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "rebound sync 0-ULP");

    free(out);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 8: Batch Flags SPREAD Reject / GROUP_WAIT & DMA_COHERENT_IO Serial Accept ---------- */

static int test_batch_flags(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_tensor_view_t in_a;
    litenpu_tensor_view_t out_a_v;
    litenpu_tensor_view_t in_b;
    litenpu_tensor_view_t out_b_v;
    litenpu_batch_item_t items[PROBE_TWO];
    litenpu_run_stats_t single_stats;
    litenpu_run_stats_t stats;
    uint8_t *out_a;
    uint8_t *out_b;
    uint8_t *single_out;
    uint32_t i;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open batch mock dev");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load batch model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "batch IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load batch variants");
    litenpu_context_cfg_init_default(&ccfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create batch ctx");
    out_a = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_b = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
    single_out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out_a != NULL && out_b != NULL && single_out != NULL, "alloc batch outputs");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_a, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_a_v, out_a) ==
          PROBE_RESULT_OK, "batch item A views");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_b, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_b_v, out_b) ==
          PROBE_RESULT_OK, "batch item B views");
    memset(items, PROBE_ZERO, sizeof(items));
    items[0].inputs = &in_a;
    items[0].num_in = PROBE_ONE;
    items[0].outputs = &out_a_v;
    items[0].num_out = PROBE_ONE;
    items[1].inputs = &in_b;
    items[1].num_in = PROBE_ONE;
    items[1].outputs = &out_b_v;
    items[1].num_out = PROBE_ONE;

    /* Single-run baseline stats for serial aggregation comparison. */
    {
        litenpu_tensor_view_t s_out_v;
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_a, (void *)(uintptr_t)variants[PROBE_ZERO].in, &s_out_v, single_out) ==
              PROBE_RESULT_OK, "single baseline views");
        memset(&single_stats, PROBE_ZERO, sizeof(single_stats));
        PROBE_CHECK(litenpu_context_run(ctx, &in_a, PROBE_ONE, &s_out_v, PROBE_ONE, &single_stats) ==
              LITENPU_OK, "single baseline run");
        PROBE_CHECK(probe_check_output(single_out, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
              PROBE_RESULT_OK, "single baseline 0-ULP");
        PROBE_CHECK(single_stats.logical_ops > PROBE_U64_ZERO, "single baseline ops");
    }

    /* Accepted flags with serial semantics: 0, GROUP_WAIT, DMA_COHERENT_IO, both. */
    {
        const uint32_t ok_flags[PROBE_FOUR] = {
            PROBE_ZERO,
            LITENPU_BATCH_FLAG_GROUP_WAIT,
            LITENPU_BATCH_FLAG_DMA_COHERENT_IO,
            LITENPU_BATCH_FLAG_GROUP_WAIT | LITENPU_BATCH_FLAG_DMA_COHERENT_IO
        };
        for (i = PROBE_ZERO; i < PROBE_FOUR; ++i) {
            probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
            probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
            memset(&stats, PROBE_ZERO, sizeof(stats));
            rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, ok_flags[i], &stats);
            PROBE_CHECK(rc == LITENPU_OK, "batch accepted flags");
            PROBE_CHECK(probe_check_output(out_a, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
                  PROBE_RESULT_OK, "batch item A 0-ULP");
            PROBE_CHECK(probe_check_output(out_b, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
                  PROBE_RESULT_OK, "batch item B 0-ULP");
            PROBE_CHECK(stats.logical_ops == (single_stats.logical_ops * PROBE_TWO),
                  "serial batch logical ops aggregated");
            PROBE_CHECK(stats.total_layers == single_stats.total_layers,
                  "serial batch layers recorded");
            PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
                  "accepted batch clears last_error");
            PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "batch releases pins");
        }
    }

    /* SPREAD deterministic rejection (alone and with GROUP_WAIT), no mutation, stable repeat. */
    {
        const uint32_t spread_flags[PROBE_TWO] = {
            LITENPU_BATCH_FLAG_SPREAD,
            LITENPU_BATCH_FLAG_SPREAD | LITENPU_BATCH_FLAG_GROUP_WAIT
        };
        for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
            uint32_t repeat;
            for (repeat = PROBE_ZERO; repeat < PROBE_TWO; ++repeat) {
                probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
                probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
                memset(&stats, PROBE_ZERO, sizeof(stats));
                rc = litenpu_context_run_batch(
                    ctx, items, PROBE_TWO, spread_flags[i], &stats);
                PROBE_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "batch SPREAD rejected");
                PROBE_CHECK(probe_buffer_untouched(out_a, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK &&
                      probe_buffer_untouched(out_b, variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
                      "rejected SPREAD batch mutated no output");
                PROBE_CHECK(strstr(litenpu_context_last_error(ctx), "SPREAD") != NULL,
                      "SPREAD last_error mentions SPREAD");
            }
        }
    }

    /* Unknown flags INVALID_ARG (alone and combined with SPREAD -> INVALID_ARG precedence). */
    {
        const uint32_t unknown_flags[PROBE_TWO] = {
            PROBE_BATCH_UNKNOWN_FLAG,
            PROBE_BATCH_UNKNOWN_FLAG | LITENPU_BATCH_FLAG_SPREAD
        };
        for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
            probe_fill_sentinel(out_a, variants[PROBE_ZERO].out_len);
            probe_fill_sentinel(out_b, variants[PROBE_ONE].out_len);
            memset(&stats, PROBE_ZERO, sizeof(stats));
            rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, unknown_flags[i], &stats);
            PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "batch unknown flag INVALID_ARG");
            PROBE_CHECK(probe_buffer_untouched(out_a, variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK &&
                  probe_buffer_untouched(out_b, variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
                  "unknown flag batch mutated no output");
            PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) > (size_t)PROBE_ZERO,
                  "unknown flag sets last_error");
        }
    }

    /* Negative batch API validation. */
    PROBE_CHECK(litenpu_context_run_batch(ctx, items, PROBE_ZERO, PROBE_ZERO, &stats) ==
          LITENPU_ERR_INVALID_ARG, "batch num_items 0 INVALID_ARG");
    PROBE_CHECK(litenpu_context_run_batch(ctx, NULL, PROBE_ONE, PROBE_ZERO, &stats) ==
          LITENPU_ERR_NULL_PTR, "batch items NULL NULL_PTR");
    PROBE_CHECK(litenpu_context_run_batch(NULL, items, PROBE_TWO, PROBE_ZERO, &stats) ==
          LITENPU_ERR_NULL_PTR, "batch ctx NULL NULL_PTR");
    PROBE_CHECK(litenpu_context_run_batch(ctx, items, PROBE_TWO, PROBE_ZERO, &stats) == LITENPU_OK,
          "batch final success clears error");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO,
          "batch final last_error clear");

    free(out_a);
    free(out_b);
    free(single_out);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

/* Test Mode 9: Session 1-Context Sugar Equivalence + Negative API Validation ------------------- */

static int test_session_equiv(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_session_cfg_t scfg;
    litenpu_context_t *ctx = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_tensor_view_t in0;
    litenpu_tensor_view_t out_ctx_v;
    litenpu_tensor_view_t out_sess_v;
    litenpu_tensor_view_t out_sess2_v;
    litenpu_tensor_view_t in1;
    litenpu_batch_item_t items_ctx[PROBE_TWO];
    litenpu_batch_item_t items_sess[PROBE_TWO];
    litenpu_tensor_view_t c_in[PROBE_TWO];
    litenpu_tensor_view_t c_out[PROBE_TWO];
    litenpu_tensor_view_t s_in[PROBE_TWO];
    litenpu_tensor_view_t s_out[PROBE_TWO];
    litenpu_run_stats_t stats_ctx;
    litenpu_run_stats_t stats_sess;
    litenpu_async_handle_t h;
    litenpu_async_handle_t h2;
    uint8_t *out_ctx;
    uint8_t *out_sess;
    uint8_t *out_c0;
    uint8_t *out_c1;
    uint8_t *out_s0;
    uint8_t *out_s1;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL, "open session mock dev");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load session model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "session IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load session variants");
    litenpu_context_cfg_init_default(&ccfg);
    litenpu_session_cfg_init_default(&scfg);
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
          "create equiv ctx");
    PROBE_CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK && sess != NULL,
          "create equiv session");
    out_ctx = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_sess = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_c0 = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_c1 = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
    out_s0 = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    out_s1 = probe_alloc_out_buf(variants[PROBE_ONE].out_len);
    PROBE_CHECK(out_ctx != NULL && out_sess != NULL && out_c0 != NULL && out_c1 != NULL &&
          out_s0 != NULL && out_s1 != NULL, "alloc session outputs");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in0, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_ctx_v, out_ctx) ==
          PROBE_RESULT_OK, "equiv ctx views");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in0, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_sess_v, out_sess) ==
          PROBE_RESULT_OK, "equiv sess views");

    /* Sync equivalence 0-ULP + same basic stats. */
    probe_fill_sentinel(out_ctx, variants[PROBE_ZERO].out_len);
    probe_fill_sentinel(out_sess, variants[PROBE_ZERO].out_len);
    memset(&stats_ctx, PROBE_ZERO, sizeof(stats_ctx));
    memset(&stats_sess, PROBE_ZERO, sizeof(stats_sess));
    PROBE_CHECK(litenpu_context_run(ctx, &in0, PROBE_ONE, &out_ctx_v, PROBE_ONE, &stats_ctx) ==
          LITENPU_OK, "equiv ctx sync");
    PROBE_CHECK(litenpu_session_run(sess, &in0, PROBE_ONE, &out_sess_v, PROBE_ONE, &stats_sess) ==
          LITENPU_OK, "equiv session sync");
    PROBE_CHECK(probe_check_output(out_ctx, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "equiv ctx sync 0-ULP");
    PROBE_CHECK(probe_check_output(out_sess, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "equiv session sync 0-ULP");
    PROBE_CHECK(stats_ctx.logical_ops == stats_sess.logical_ops &&
          stats_ctx.total_layers == stats_sess.total_layers &&
          stats_sess.logical_ops > PROBE_U64_ZERO, "equiv sync stats match");
    PROBE_CHECK(strlen(litenpu_context_last_error(ctx)) == (size_t)PROBE_ZERO &&
          strlen(litenpu_session_last_error(sess)) == (size_t)PROBE_ZERO,
          "equiv sync errors empty");

    /* Negative API validation preserved for both surfaces. */
    PROBE_CHECK(litenpu_context_run(ctx, NULL, PROBE_ONE, &out_ctx_v, PROBE_ONE, &stats_ctx) ==
          LITENPU_ERR_NULL_PTR, "ctx negative null inputs");
    PROBE_CHECK(litenpu_session_run(sess, NULL, PROBE_ONE, &out_sess_v, PROBE_ONE, &stats_sess) ==
          LITENPU_ERR_NULL_PTR, "session negative null inputs");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) > (size_t)PROBE_ZERO,
          "session negative sets last_error");
    PROBE_CHECK(litenpu_session_run(sess, &in0, PROBE_ZERO, &out_sess_v, PROBE_ONE, &stats_sess) ==
          LITENPU_ERR_INVALID_ARG, "session negative count mismatch");
    PROBE_CHECK(litenpu_context_run(ctx, &in0, PROBE_ZERO, &out_ctx_v, PROBE_ONE, &stats_ctx) ==
          LITENPU_ERR_INVALID_ARG, "ctx negative count mismatch");
    PROBE_CHECK(litenpu_session_run_async(sess, &in0, PROBE_ONE, &out_sess_v, PROBE_ONE, NULL) ==
          LITENPU_ERR_NULL_PTR, "session async null handle NULL_PTR");
    PROBE_CHECK(litenpu_session_run_batch(sess, NULL, PROBE_TWO, PROBE_ZERO, &stats_sess) ==
          LITENPU_ERR_NULL_PTR, "session batch null items NULL_PTR");
    PROBE_CHECK(litenpu_session_run_batch(sess, items_sess, PROBE_ZERO, PROBE_ZERO, &stats_sess) ==
          LITENPU_ERR_INVALID_ARG, "session batch zero items INVALID_ARG");
    PROBE_CHECK(litenpu_session_run(NULL, &in0, PROBE_ONE, &out_sess_v, PROBE_ONE, &stats_sess) ==
          LITENPU_ERR_NULL_PTR, "session run NULL session");
    /* Valid sync clears session error again. */
    probe_fill_sentinel(out_sess, variants[PROBE_ZERO].out_len);
    PROBE_CHECK(litenpu_session_run(sess, &in0, PROBE_ONE, &out_sess_v, PROBE_ONE, &stats_sess) ==
          LITENPU_OK, "session sync after negatives");
    PROBE_CHECK(probe_check_output(out_sess, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK, "session post-negative 0-ULP");
    PROBE_CHECK(strlen(litenpu_session_last_error(sess)) == (size_t)PROBE_ZERO,
          "session success clears error");

    /* Async equivalence with variant 1: context single-flight, session multi-in-flight. */
    probe_fill_sentinel(out_ctx, variants[PROBE_ONE].out_len);
    probe_fill_sentinel(out_sess, variants[PROBE_ONE].out_len);
    probe_fill_sentinel(out_s1, variants[PROBE_ONE].out_len);
    PROBE_CHECK(probe_make_views_for_model(
              model, &in1, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_ctx_v, out_ctx) ==
          PROBE_RESULT_OK, "equiv async ctx views");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in1, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_sess_v, out_sess) ==
          PROBE_RESULT_OK, "equiv async sess views");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in1, (void *)(uintptr_t)variants[PROBE_ONE].in, &out_sess2_v, out_s1) ==
          PROBE_RESULT_OK, "equiv async sess2 views");
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(
              ctx, &in1, PROBE_ONE, &out_ctx_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "equiv ctx async submit");
    memset(&h2, PROBE_HANDLE_SENTINEL, sizeof(h2));
    rc = litenpu_context_run_async(ctx, &in1, PROBE_ONE, &out_ctx_v, PROBE_ONE, &h2);
    PROBE_CHECK(rc == LITENPU_ERR_BUSY && probe_handle_is_zero(&h2) == PROBE_RESULT_OK,
          "context async second submit BUSY zeroed handle");
    PROBE_CHECK(probe_context_poll_done(ctx, h, NULL) == LITENPU_POLL_DONE, "equiv ctx async poll");
    memset(&stats_ctx, PROBE_ZERO, sizeof(stats_ctx));
    PROBE_CHECK(litenpu_context_wait(ctx, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats_ctx) == LITENPU_OK,
          "equiv ctx async wait");
    PROBE_CHECK(probe_check_output(out_ctx, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "equiv ctx async 0-ULP");

    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_session_run_async(
              sess, &in1, PROBE_ONE, &out_sess_v, PROBE_ONE, &h) == LITENPU_OK &&
          h.handle_id != PROBE_U64_ZERO, "equiv session async submit");
    memset(&h2, PROBE_HANDLE_SENTINEL, sizeof(h2));
    rc = litenpu_session_run_async(sess, &in1, PROBE_ONE, &out_sess2_v, PROBE_ONE, &h2);
    PROBE_CHECK(rc == LITENPU_OK && h2.handle_id != PROBE_U64_ZERO &&
          h2.handle_id != h.handle_id,
          "session async second concurrent request accepted on fresh session");
    PROBE_CHECK(probe_session_poll_done(sess, h, NULL) == LITENPU_POLL_DONE,
          "equiv session async poll");
    memset(&stats_sess, PROBE_ZERO, sizeof(stats_sess));
    PROBE_CHECK(litenpu_session_wait(sess, h, PROBE_WAIT_OK_TIMEOUT_MS, &stats_sess) == LITENPU_OK,
          "equiv session async wait");
    PROBE_CHECK(probe_check_output(out_sess, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "equiv session async 0-ULP");
    {
        litenpu_run_stats_t s2;
        memset(&s2, PROBE_ZERO, sizeof(s2));
        PROBE_CHECK(litenpu_session_wait(sess, h2, PROBE_WAIT_OK_TIMEOUT_MS, &s2) == LITENPU_OK,
              "equiv session async2 wait");
        PROBE_CHECK(probe_check_output(out_s1, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
              PROBE_RESULT_OK, "equiv session async2 0-ULP");
        PROBE_CHECK(s2.logical_ops == stats_ctx.logical_ops,
              "equiv session async2 stats match");
    }
    PROBE_CHECK(stats_ctx.logical_ops == stats_sess.logical_ops &&
          stats_ctx.total_layers == stats_sess.total_layers &&
          stats_sess.logical_ops > PROBE_U64_ZERO, "equiv async stats match");

    /* Batch equivalence (two items) with GROUP_WAIT|DMA_COHERENT_IO and SPREAD negatives. */
    PROBE_CHECK(probe_make_views_for_model(
              model, &c_in[0], (void *)(uintptr_t)variants[PROBE_ZERO].in, &c_out[0], out_c0) ==
          PROBE_RESULT_OK, "batch equiv ctx item0");
    PROBE_CHECK(probe_make_views_for_model(
              model, &c_in[1], (void *)(uintptr_t)variants[PROBE_ONE].in, &c_out[1], out_c1) ==
          PROBE_RESULT_OK, "batch equiv ctx item1");
    PROBE_CHECK(probe_make_views_for_model(
              model, &s_in[0], (void *)(uintptr_t)variants[PROBE_ZERO].in, &s_out[0], out_s0) ==
          PROBE_RESULT_OK, "batch equiv sess item0");
    PROBE_CHECK(probe_make_views_for_model(
              model, &s_in[1], (void *)(uintptr_t)variants[PROBE_ONE].in, &s_out[1], out_s1) ==
          PROBE_RESULT_OK, "batch equiv sess item1");
    memset(items_ctx, PROBE_ZERO, sizeof(items_ctx));
    memset(items_sess, PROBE_ZERO, sizeof(items_sess));
    items_ctx[0].inputs = &c_in[0];
    items_ctx[0].num_in = PROBE_ONE;
    items_ctx[0].outputs = &c_out[0];
    items_ctx[0].num_out = PROBE_ONE;
    items_ctx[1].inputs = &c_in[1];
    items_ctx[1].num_in = PROBE_ONE;
    items_ctx[1].outputs = &c_out[1];
    items_ctx[1].num_out = PROBE_ONE;
    items_sess[0].inputs = &s_in[0];
    items_sess[0].num_in = PROBE_ONE;
    items_sess[0].outputs = &s_out[0];
    items_sess[0].num_out = PROBE_ONE;
    items_sess[1].inputs = &s_in[1];
    items_sess[1].num_in = PROBE_ONE;
    items_sess[1].outputs = &s_out[1];
    items_sess[1].num_out = PROBE_ONE;

    probe_fill_sentinel(out_c0, variants[PROBE_ZERO].out_len);
    probe_fill_sentinel(out_c1, variants[PROBE_ONE].out_len);
    probe_fill_sentinel(out_s0, variants[PROBE_ZERO].out_len);
    probe_fill_sentinel(out_s1, variants[PROBE_ONE].out_len);
    memset(&stats_ctx, PROBE_ZERO, sizeof(stats_ctx));
    memset(&stats_sess, PROBE_ZERO, sizeof(stats_sess));
    PROBE_CHECK(litenpu_context_run_batch(
              ctx, items_ctx, PROBE_TWO,
              LITENPU_BATCH_FLAG_GROUP_WAIT | LITENPU_BATCH_FLAG_DMA_COHERENT_IO,
              &stats_ctx) == LITENPU_OK, "equiv ctx batch");
    PROBE_CHECK(litenpu_session_run_batch(
              sess, items_sess, PROBE_TWO,
              LITENPU_BATCH_FLAG_GROUP_WAIT | LITENPU_BATCH_FLAG_DMA_COHERENT_IO,
              &stats_sess) == LITENPU_OK, "equiv session batch");
    PROBE_CHECK(probe_check_output(out_c0, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK &&
          probe_check_output(out_c1, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "equiv ctx batch 0-ULP");
    PROBE_CHECK(probe_check_output(out_s0, variants[PROBE_ZERO].exp, variants[PROBE_ZERO].out_len) ==
          PROBE_RESULT_OK &&
          probe_check_output(out_s1, variants[PROBE_ONE].exp, variants[PROBE_ONE].out_len) ==
          PROBE_RESULT_OK, "equiv session batch 0-ULP");
    PROBE_CHECK(stats_ctx.logical_ops == stats_sess.logical_ops &&
          stats_ctx.logical_ops > PROBE_U64_ZERO && stats_ctx.total_layers == stats_sess.total_layers,
          "equiv batch stats match");

    PROBE_CHECK(litenpu_session_run_batch(
              sess, items_sess, PROBE_TWO, LITENPU_BATCH_FLAG_SPREAD, &stats_sess) ==
          LITENPU_ERR_UNSUPPORTED_OP, "session batch SPREAD reject preserved");
    PROBE_CHECK(strstr(litenpu_session_last_error(sess), "SPREAD") != NULL,
          "session SPREAD error mentions SPREAD");
    PROBE_CHECK(litenpu_session_run_batch(
              sess, items_sess, PROBE_TWO, PROBE_BATCH_UNKNOWN_FLAG, &stats_sess) ==
          LITENPU_ERR_INVALID_ARG, "session batch unknown flag INVALID_ARG");
    PROBE_CHECK(litenpu_context_run_batch(
              ctx, items_ctx, PROBE_TWO, LITENPU_BATCH_FLAG_SPREAD, &stats_ctx) ==
          LITENPU_ERR_UNSUPPORTED_OP, "ctx batch SPREAD reject preserved");

    free(out_ctx);
    free(out_sess);
    free(out_c0);
    free(out_c1);
    free(out_s0);
    free(out_s1);
    litenpu_context_destroy(ctx);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    return PROBE_RESULT_OK;
}

static int test_workspace_wrap_events(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    void *inner = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx[PROBE_TWO];
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    probe_model_bo_snapshot_t model_snap;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_all;
    litenpu_device_info_t info_rec;
    uint8_t *out_buf[PROBE_NUM_VARIANTS];
    uint32_t mb;
    uint32_t active_full;
    uint32_t freed = 0u;
    uint32_t busy = 0u;
    uint32_t i;
    int rc;

    memset(ctx, PROBE_ZERO, sizeof(ctx));
    memset(out_buf, PROBE_ZERO, sizeof(out_buf));
    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w, &inner);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap events dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK,
          "events info base");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "events load model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK,
          "events IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "events load variants");
    PROBE_CHECK(probe_snapshot_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "events snapshot model BOs");
    mb = probe_model_bo_count(model);
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        litenpu_context_cfg_init_default(&ccfg);
        PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx[i]) == LITENPU_OK &&
              ctx[i] != NULL, "events create context");
        out_buf[i] = probe_alloc_out_buf(variants[i].out_len);
        PROBE_CHECK(out_buf[i] != NULL, "events alloc output");
    }
    active_full = probe_active_bo_count(dev);
    PROBE_CHECK(active_full > mb &&
          ((active_full - mb) % PROBE_TWO) == 0u,
          "events workspace BO delta integral");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK,
          "events info all contexts");

    /* Timeout keeps pending/pins and cancel BUSY; release completes 0-ULP. */
    {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        litenpu_async_handle_t h;
        probe_fill_sentinel(out_buf[PROBE_ZERO], variants[PROBE_ZERO].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in,
                  &out_v, out_buf[PROBE_ZERO]) == PROBE_RESULT_OK,
              "recovery timeout views");
        wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
        memset(&h, PROBE_ZERO, sizeof(h));
        PROBE_CHECK(litenpu_context_run_async(
                  ctx[PROBE_ZERO], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
              LITENPU_OK && h.handle_id != PROBE_U64_ZERO,
              "recovery timeout async submit");
        PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO,
              "recovery timeout pins BOs");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_wait(ctx[PROBE_ZERO], h, PROBE_TIMEOUT_MS,
                      &stats) == LITENPU_ERR_HAL_TIMEOUT,
              "recovery wait timeout HAL_TIMEOUT");
        PROBE_CHECK(litenpu_context_cancel(ctx[PROBE_ZERO], h) == LITENPU_ERR_BUSY,
              "recovery in-flight cancel BUSY");
        wrap_release_core(&w, PROBE_CORE_ZERO);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_wait(ctx[PROBE_ZERO], h, PROBE_WAIT_OK_TIMEOUT_MS,
                      &stats) == LITENPU_OK,
              "recovery wait completes after release");
        PROBE_CHECK(probe_check_output(out_buf[PROBE_ZERO],
                      variants[PROBE_ZERO].exp,
                      variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
              "recovery timeout/release 0-ULP");
        PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO,
              "recovery timeout completion clears pins");
    }

    /* Deferred cancel releases pins; held raw jobs retired by device reset. */
    {
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_fence_t fence;
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_async_handle_t h;
        wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = PROBE_CORE_ZERO;
        litenpu_hw_desc_zero(&desc);
        desc.in_base = PROBE_RAW_DESC_IN_BASE;
        for (i = PROBE_ZERO; i < PROBE_RING_USABLE_SLOTS; ++i) {
            memset(&fence, PROBE_ZERO, sizeof(fence));
            PROBE_CHECK(litenpu_submit_descs(dev, &desc, PROBE_ONE, NULL,
                          &opts, &fence) == LITENPU_OK,
                  "recovery fill ring raw desc");
        }
        PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].sw_wptr >= PROBE_RING_USABLE_SLOTS &&
              (dev->cores[PROBE_CORE_ZERO].sw_wptr -
               dev->cores[PROBE_CORE_ZERO].hw_rptr) ==
                  PROBE_RING_USABLE_SLOTS,
              "recovery ring filled");
        probe_fill_sentinel(out_buf[PROBE_ONE], variants[PROBE_ONE].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ONE].in,
                  &out_v, out_buf[PROBE_ONE]) == PROBE_RESULT_OK,
              "recovery deferred views");
        memset(&h, PROBE_ZERO, sizeof(h));
        PROBE_CHECK(litenpu_context_run_async(
                  ctx[PROBE_ONE], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
              LITENPU_OK && h.handle_id != PROBE_U64_ZERO,
              "recovery deferred async submit");
        PROBE_CHECK(dev->deferred_job_count == PROBE_ONE &&
              probe_count_pinned_bos(dev) > PROBE_ZERO,
              "recovery deferred job queued/pinned");
        PROBE_CHECK(litenpu_context_cancel(ctx[PROBE_ONE], h) == LITENPU_OK,
              "recovery deferred cancel OK");
        PROBE_CHECK(dev->deferred_job_count == PROBE_ZERO &&
              probe_count_pinned_bos(dev) == PROBE_ZERO,
              "recovery deferred cancel releases entry/pins");
        PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK,
              "recovery device reset retires held direct jobs");
        PROBE_CHECK(probe_buffer_untouched(out_buf[PROBE_ONE],
                      variants[PROBE_ONE].out_len) == PROBE_RESULT_OK,
              "recovery cancelled deferred output untouched");
    }


    /* Fault/watchdog reset on context 0 while context 1 stays idle. */
    {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        litenpu_device_stats_t dstats;
        uint32_t wd_before = PROBE_ZERO;
        PROBE_CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK,
              "events stats before fault");
        wd_before = dstats.watchdog_resets;
        probe_fill_sentinel(out_buf[PROBE_ZERO], variants[PROBE_ZERO].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in,
                  &out_v, out_buf[PROBE_ZERO]) == PROBE_RESULT_OK,
              "events fault views");
        dev->ops->reg_write32(dev->bctx, PROBE_CORE_ZERO,
                              LITENPU_MOCK_REG_FAULT_INJECT,
                              LITENPU_STATUS_DMA_ERR);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_context_run(ctx[PROBE_ZERO], &in_v, PROBE_ONE, &out_v,
                                 PROBE_ONE, &stats);
        PROBE_CHECK(rc != LITENPU_OK, "events faulted context reports error");
        PROBE_CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK &&
              dstats.watchdog_resets >= wd_before + PROBE_ONE,
              "events fault triggers watchdog reset");
        PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO &&
              probe_active_bo_count(dev) == active_full,
              "events watchdog reset preserves live workspace BOs");
    }

    /* Recover both contexts after timeout/cancel/watchdog transient events. */
    PROBE_CHECK(probe_free_all_workspace_bos(dev, model, &freed, &busy) ==
          PROBE_RESULT_OK && busy == PROBE_ZERO &&
          freed == active_full - mb && probe_active_bo_count(dev) == mb,
          "events invalidate all workspace BOs");
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        probe_fill_sentinel(out_buf[i], variants[i].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[i].in, &out_v,
                  out_buf[i]) == PROBE_RESULT_OK, "events recovery views");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run(ctx[i], &in_v, PROBE_ONE, &out_v,
                      PROBE_ONE, &stats) == LITENPU_OK, "events recovery run");
        PROBE_CHECK(probe_check_output(out_buf[i], variants[i].exp,
                      variants[i].out_len) == PROBE_RESULT_OK,
              "events recovery 0-ULP");
    }
    PROBE_CHECK(probe_active_bo_count(dev) == active_full &&
          probe_count_pinned_bos(dev) == PROBE_ZERO &&
          probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "events recovery restores BO accounting/model BOs");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_rec) == LITENPU_OK &&
          info_rec.mem_free_bytes == info_all.mem_free_bytes,
          "events recovery restores device free memory");
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        litenpu_context_destroy(ctx[i]);
        ctx[i] = NULL;
        free(out_buf[i]);
        out_buf[i] = NULL;
    }
    PROBE_CHECK(probe_active_bo_count(dev) == mb &&
          probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "events context destroy leaves model BOs");
    litenpu_model_destroy(model);
    model = NULL;
    PROBE_CHECK(litenpu_get_device_info(dev, &info_rec) == LITENPU_OK &&
          info_rec.mem_free_bytes == info_base.mem_free_bytes &&
          probe_active_bo_count(dev) == PROBE_ZERO,
          "events destroy restores baseline");
    probe_close_wrap_dev(dev, inner, &w);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    (void)info_model;
    return PROBE_RESULT_OK;
}

/* Test Mode 10: Workspace lifecycle recovery + cross-context reset/cancel/timeout/watchdog stress. */
static int test_workspace_recovery(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx[PROBE_NUM_CONTEXTS];
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    probe_model_bo_snapshot_t model_snap;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_all;
    litenpu_device_info_t info_rec;
    uint8_t *out_buf[PROBE_NUM_VARIANTS];
    probe_worker_arg_t wargs[PROBE_NUM_CONTEXTS];
    pthread_t threads[PROBE_NUM_CONTEXTS];
    pthread_barrier_t barrier;
    uint32_t mb;
    uint32_t active_full;
    uint32_t ws_bos;
    uint32_t freed = 0u;
    uint32_t busy = 0u;
    uint32_t round;
    uint32_t i;
    int rc;

    PROBE_CHECK(test_workspace_wrap_events(fixdir) == PROBE_RESULT_OK,
          "workspace wrap timeout/cancel/watchdog recovery events");
    memset(ctx, PROBE_ZERO, sizeof(ctx));
    memset(out_buf, PROBE_ZERO, sizeof(out_buf));
    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_mock_dev(&dev);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open plain mock workspace recovery dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK,
          "recovery info base");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "recovery load model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK,
          "recovery IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "recovery load variants");
    PROBE_CHECK(probe_snapshot_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "recovery snapshot model BOs");
    mb = probe_model_bo_count(model);
    PROBE_CHECK(mb > PROBE_ZERO && probe_active_bo_count(dev) == mb,
          "recovery model-only BO baseline");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK,
          "recovery info model");

    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_context_cfg_init_default(&ccfg);
        PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx[i]) == LITENPU_OK &&
              ctx[i] != NULL, "recovery create context");
        out_buf[i] = probe_alloc_out_buf(variants[i].out_len);
        PROBE_CHECK(out_buf[i] != NULL, "recovery alloc output");
    }
    PROBE_CHECK(litenpu_get_device_info(dev, &info_all) == LITENPU_OK,
          "recovery info all contexts");
    active_full = probe_active_bo_count(dev);
    PROBE_CHECK(active_full > mb &&
          ((active_full - mb) % PROBE_NUM_CONTEXTS) == 0u,
          "recovery per-context workspace BO delta integral");
    ws_bos = (active_full - mb) / PROBE_NUM_CONTEXTS;
    PROBE_CHECK(ws_bos >= PROBE_THREE, "recovery each context owns >=3 workspace BOs");

    /* Baseline sequential 0-ULP for every context. */
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        probe_fill_sentinel(out_buf[i], variants[i].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[i].in, &out_v,
                  out_buf[i]) == PROBE_RESULT_OK, "recovery baseline views");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run(ctx[i], &in_v, PROBE_ONE, &out_v,
                      PROBE_ONE, &stats) == LITENPU_OK, "recovery baseline run");
        PROBE_CHECK(probe_check_output(out_buf[i], variants[i].exp,
                      variants[i].out_len) == PROBE_RESULT_OK,
              "recovery baseline 0-ULP");
    }
    PROBE_CHECK(probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "recovery baseline model BOs unchanged");

    /* Cross-context reset/watchdog APIs preserve live workspace BOs; all
     * contexts remain 0-ULP without recovery churn. */
    PROBE_CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK,
          "recovery soft reset core with live workspaces");
    PROBE_CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_OK,
          "recovery public onchip_reset with live workspaces");
    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK,
          "recovery device reset with live workspaces");
    PROBE_CHECK(probe_active_bo_count(dev) == active_full &&
          probe_count_pinned_bos(dev) == PROBE_ZERO,
          "recovery resets preserve live workspace BOs");

    /* Fault/watchdog reset preserves other contexts' workspace BOs; faulted
     * context retries after workspace recovery. */
    {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        litenpu_device_stats_t dstats;
        uint32_t wd_before = PROBE_ZERO;
        PROBE_CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK,
              "recovery stats before fault");
        wd_before = dstats.watchdog_resets;
        probe_fill_sentinel(out_buf[PROBE_ZERO], variants[PROBE_ZERO].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in,
                  &out_v, out_buf[PROBE_ZERO]) == PROBE_RESULT_OK,
              "recovery fault views");
        dev->ops->reg_write32(dev->bctx, PROBE_CORE_ZERO,
                              LITENPU_MOCK_REG_FAULT_INJECT,
                              LITENPU_STATUS_DMA_ERR);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_context_run(ctx[PROBE_ZERO], &in_v, PROBE_ONE, &out_v,
                                 PROBE_ONE, &stats);
        PROBE_CHECK(rc != LITENPU_OK, "recovery faulted context reports error");
        PROBE_CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK &&
              dstats.watchdog_resets >= wd_before + PROBE_ONE,
              "recovery fault triggers watchdog reset");
        PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO &&
              probe_active_bo_count(dev) == active_full,
              "recovery watchdog reset preserves live workspace BOs");
    }

    /* Multi-round: free every context workspace BO, then concurrent 4-thread
     * recovery + inference must be 0-ULP with exact BO/device accounting. */
    for (round = PROBE_ZERO; round < PROBE_THREE; ++round) {
        uint32_t released = PROBE_ZERO;
        if (round == PROBE_TWO) {
            PROBE_CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK &&
                  litenpu_device_reset(dev) == LITENPU_OK,
                  "recovery inter-round resets");
        }
        PROBE_CHECK(probe_free_all_workspace_bos(dev, model, &freed, &busy) ==
              PROBE_RESULT_OK, "recovery free all workspace BOs");
        released = freed;
        PROBE_CHECK(released == PROBE_NUM_CONTEXTS * ws_bos && busy == PROBE_ZERO &&
              probe_active_bo_count(dev) == mb,
              "recovery invalidation frees exactly workspace BOs");
        for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
            probe_fill_sentinel(out_buf[i], variants[i].out_len);
            memset(&wargs[i], PROBE_ZERO, sizeof(wargs[i]));
            wargs[i].ctx = ctx[i];
            wargs[i].model = model;
            wargs[i].in_buf = variants[i].in;
            wargs[i].exp_buf = variants[i].exp;
            wargs[i].out_len = variants[i].out_len;
            wargs[i].out_buf = out_buf[i];
            wargs[i].rounds = PROBE_ONE;
            wargs[i].barrier = &barrier;
        }
        PROBE_CHECK(pthread_barrier_init(&barrier, NULL, PROBE_NUM_CONTEXTS) == 0,
              "recovery barrier init");
        for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
            PROBE_CHECK(pthread_create(&threads[i], NULL,
                          probe_concurrency_worker, &wargs[i]) == 0,
                  "recovery create worker");
        }
        for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
            PROBE_CHECK(pthread_join(threads[i], NULL) == 0,
                  "recovery join worker");
            PROBE_CHECK(wargs[i].last_rc == LITENPU_OK &&
                  wargs[i].rounds_ok == PROBE_ONE &&
                  wargs[i].mismatches == PROBE_ZERO,
                  "recovery concurrent context 0-ULP after invalidate");
        }
        (void)pthread_barrier_destroy(&barrier);
        PROBE_CHECK(probe_active_bo_count(dev) == active_full &&
              probe_count_pinned_bos(dev) == PROBE_ZERO,
              "recovery concurrent BO count restored");
        PROBE_CHECK(litenpu_get_device_info(dev, &info_rec) == LITENPU_OK &&
              info_rec.mem_free_bytes == info_all.mem_free_bytes,
              "recovery concurrent device free memory restored");
        PROBE_CHECK(probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
              "recovery model BOs unchanged after concurrent recovery");
    }

    /* Async and batch execution paths also recover/refresh runner bindings. */
    {
        litenpu_tensor_view_t in_v;
        litenpu_tensor_view_t out_v;
        litenpu_run_stats_t stats;
        litenpu_async_handle_t h;
        litenpu_batch_item_t item;

        PROBE_CHECK(probe_free_all_workspace_bos(dev, model, &freed, &busy) ==
              PROBE_RESULT_OK && busy == PROBE_ZERO &&
              probe_active_bo_count(dev) == mb,
              "recovery async path invalidate workspace BOs");
        probe_fill_sentinel(out_buf[PROBE_ZERO], variants[PROBE_ZERO].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in,
                  &out_v, out_buf[PROBE_ZERO]) == PROBE_RESULT_OK,
              "recovery async views");
        memset(&h, PROBE_ZERO, sizeof(h));
        PROBE_CHECK(litenpu_context_run_async(
                  ctx[PROBE_ZERO], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
              LITENPU_OK && h.handle_id != PROBE_U64_ZERO,
              "recovery async submit after invalidation");
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_wait(ctx[PROBE_ZERO], h,
                      PROBE_WAIT_OK_TIMEOUT_MS, &stats) == LITENPU_OK,
              "recovery async wait after invalidation");
        PROBE_CHECK(probe_check_output(out_buf[PROBE_ZERO],
                      variants[PROBE_ZERO].exp,
                      variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
              "recovery async 0-ULP after workspace recovery");
        PROBE_CHECK(probe_active_bo_count(dev) == mb + ws_bos &&
              probe_count_pinned_bos(dev) == PROBE_ZERO,
              "recovery async restores workspace BO count/pins");

        PROBE_CHECK(probe_free_all_workspace_bos(dev, model, &freed, &busy) ==
              PROBE_RESULT_OK && busy == PROBE_ZERO &&
              probe_active_bo_count(dev) == mb,
              "recovery batch path invalidate workspace BOs");
        probe_fill_sentinel(out_buf[PROBE_TWO], variants[PROBE_TWO].out_len);
        PROBE_CHECK(probe_make_views_for_model(
                  model, &in_v, (void *)(uintptr_t)variants[PROBE_TWO].in,
                  &out_v, out_buf[PROBE_TWO]) == PROBE_RESULT_OK,
              "recovery batch views");
        memset(&item, PROBE_ZERO, sizeof(item));
        item.inputs = &in_v;
        item.num_in = PROBE_ONE;
        item.outputs = &out_v;
        item.num_out = PROBE_ONE;
        memset(&stats, PROBE_ZERO, sizeof(stats));
        PROBE_CHECK(litenpu_context_run_batch(
                  ctx[PROBE_ZERO], &item, PROBE_ONE,
                  LITENPU_BATCH_FLAG_GROUP_WAIT, &stats) == LITENPU_OK,
              "recovery batch run after invalidation");
        PROBE_CHECK(probe_check_output(out_buf[PROBE_TWO],
                      variants[PROBE_TWO].exp,
                      variants[PROBE_TWO].out_len) == PROBE_RESULT_OK,
              "recovery batch 0-ULP after workspace recovery");
        PROBE_CHECK(probe_active_bo_count(dev) == mb + ws_bos &&
              probe_count_pinned_bos(dev) == PROBE_ZERO,
              "recovery batch restores workspace BO/pin accounting");
    }

    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_context_destroy(ctx[i]);
        ctx[i] = NULL;
        free(out_buf[i]);
        out_buf[i] = NULL;
    }
    PROBE_CHECK(probe_active_bo_count(dev) == mb &&
          probe_verify_model_bos(model, &model_snap) == PROBE_RESULT_OK,
          "recovery context destroy leaves only model BOs");
    litenpu_model_destroy(model);
    model = NULL;
    PROBE_CHECK(litenpu_get_device_info(dev, &info_rec) == LITENPU_OK &&
          info_rec.mem_free_bytes == info_base.mem_free_bytes &&
          probe_active_bo_count(dev) == PROBE_ZERO,
          "recovery destroy restores device baseline");
    litenpu_close(dev);
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    (void)info_model;
    return PROBE_RESULT_OK;
}

/* Test Mode 11: Single Error/Diag Owner Behavior & Isolation ----------------------------------- */

static int probe_err_matches(
    const char *err,
    const char *needle,
    int         rc)
{
    char suffix[32];
    int n;

    if (err == NULL || needle == NULL) {
        return PROBE_RESULT_FAIL;
    }
    if (strstr(err, needle) == NULL) {
        return PROBE_RESULT_FAIL;
    }
    if (rc != LITENPU_OK) {
        n = snprintf(suffix, sizeof(suffix), " (rc=%d)", rc);
        if (n <= 0 || (size_t)n >= sizeof(suffix)) {
            return PROBE_RESULT_FAIL;
        }
        if (strstr(err, suffix) == NULL) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_diag_extra_fields_zero(const litenpu_load_diag_t *d)
{
    return (d != NULL &&
            d->section_id == (uint16_t)PROBE_ZERO &&
            d->reserved0 == (uint16_t)PROBE_ZERO &&
            d->step_index == (uint32_t)PROBE_ZERO &&
            d->tile_index == (uint32_t)PROBE_ZERO &&
            d->field_offset == (uint32_t)PROBE_ZERO &&
            d->expected == PROBE_U64_ZERO &&
            d->actual == PROBE_U64_ZERO &&
            d->required_onchip_bytes == (uint32_t)PROBE_ZERO &&
            d->available_onchip_bytes == (uint32_t)PROBE_ZERO) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

static int probe_diag_cleared_poison(const litenpu_load_diag_t *d)
{
    const uint16_t p16 = (uint16_t)((uint32_t)PROBE_OUT_SENTINEL * 0x0101u);
    const uint32_t p32 = ((uint32_t)PROBE_OUT_SENTINEL * 0x01010101u);
    const uint64_t p64 = ((uint64_t)p32 << 32) | (uint64_t)p32;

    return (d != NULL &&
            d->section_id != p16 &&
            d->reserved0 != p16 &&
            d->step_index != p32 &&
            d->tile_index != p32 &&
            d->field_offset != p32 &&
            d->expected != p64 &&
            d->actual != p64 &&
            d->required_bytes != p64 &&
            d->available_bytes != p64 &&
            d->required_onchip_bytes != p32 &&
            d->available_onchip_bytes != p32) ? PROBE_RESULT_OK : PROBE_RESULT_FAIL;
}

typedef struct {
    litenpu_session_t     *sess;
    const litenpu_model_t *model;
    const uint8_t         *in_buf;
    const uint8_t         *exp_buf;
    size_t                 out_len;
    uint8_t               *out_buf;
    uint32_t               rounds;
    uint32_t               ok;
    uint32_t               bad;
    pthread_barrier_t     *barrier;
} probe_ts_arg_t;

static void *probe_ts_worker(void *arg)
{
    probe_ts_arg_t *a = (probe_ts_arg_t *)arg;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    uint32_t round;

    a->ok = PROBE_ZERO;
    a->bad = PROBE_ZERO;
    if (probe_make_views_for_model(
            a->model, &in_v, (void *)(uintptr_t)a->in_buf, &out_v, a->out_buf) !=
        PROBE_RESULT_OK) {
        a->bad = PROBE_ONE;
        return NULL;
    }
    (void)pthread_barrier_wait(a->barrier);
    for (round = PROBE_ZERO; round < a->rounds; ++round) {
        int rc;
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_session_run(a->sess, NULL, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        if (rc != LITENPU_ERR_NULL_PTR) {
            a->bad += PROBE_ONE;
            continue;
        }
        probe_fill_sentinel(a->out_buf, a->out_len);
        memset(&stats, PROBE_ZERO, sizeof(stats));
        rc = litenpu_session_run(a->sess, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        if (rc == LITENPU_OK && stats.logical_ops > PROBE_U64_ZERO &&
            probe_check_output(a->out_buf, a->exp_buf, a->out_len) == PROBE_RESULT_OK) {
            a->ok += PROBE_ONE;
        } else {
            a->bad += PROBE_ONE;
        }
    }
    return NULL;
}

static int test_error_owner(const char *fixdir)
{
    static const char *const k_ctx_needle[PROBE_NUM_CONTEXTS] = {
        "NULL inputs array",
        "Input tensor count mismatch",
        "Unknown model IO binding name",
        "NULL items array in litenpu_context_run_batch"
    };
    static const char *const k_sess_needle[PROBE_NUM_CONTEXTS] = {
        "NULL inputs/outputs array",
        "Input/output tensor count mismatch",
        "NULL argument in litenpu_session_run_batch",
        "Invalid num_items or flags in litenpu_session_run_batch"
    };
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_t *bad_model = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_t bad_cfg;
    litenpu_session_cfg_t scfg;
    litenpu_context_t *ctxs[PROBE_NUM_CONTEXTS];
    litenpu_session_t *sessions[PROBE_NUM_CONTEXTS];
    litenpu_context_t *tmp_ctx = NULL;
    litenpu_delegate_t *dlg = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_run_stats_t stats;
    litenpu_load_diag_t pdiag;
    const char *cptr[PROBE_NUM_CONTEXTS];
    const char *sptr[PROBE_NUM_CONTEXTS];
    char saved_ctx[PROBE_NUM_CONTEXTS][PROBE_ERR_COPY_CAP];
    char saved_sess[PROBE_NUM_CONTEXTS][PROBE_ERR_COPY_CAP];
    char first_err[PROBE_ERR_COPY_CAP];
    uint8_t *out = NULL;
    uint8_t *pkg = NULL;
    size_t pkg_len = (size_t)PROBE_ZERO;
    uint64_t model_req;
    pthread_barrier_t ts_barrier;
    pthread_t ts_threads[PROBE_TWO];
    probe_ts_arg_t ts_args[PROBE_TWO];
    uint8_t *ts_outs[PROBE_TWO];
    char pkg_path[PROBE_PATH_CAP];
    uint32_t i;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    memset(ts_outs, PROBE_ZERO, sizeof(ts_outs));
    PROBE_CHECK(probe_path_join(pkg_path, sizeof(pkg_path), fixdir, "pkg.bin") == PROBE_RESULT_OK,
          "error owner pkg path");
    pkg = probe_read_file(pkg_path, &pkg_len);
    PROBE_CHECK(pkg != NULL && pkg_len > (size_t)PROBE_ZERO, "read error owner pkg");
    PROBE_CHECK(probe_open_mock_dev(&dev) == LITENPU_OK && dev != NULL,
          "open error owner mock dev");
    PROBE_CHECK(probe_load_model_fixture(dev, fixdir, &model) == LITENPU_OK && model != NULL,
          "load error owner model");
    PROBE_CHECK(probe_get_single_io(model, &in_info, &out_info) == PROBE_RESULT_OK,
          "error owner IO meta");
    PROBE_CHECK(probe_load_variants(
              fixdir, variants, PROBE_NUM_VARIANTS,
              in_info.byte_size, out_info.byte_size) == PROBE_RESULT_OK,
          "load error owner variants");

    /* Model load/admission diagnostics: success, failure before core creation, stale reset. */
    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    PROBE_CHECK(litenpu_model_get_load_diag(model, &pdiag) == LITENPU_OK,
          "get_load_diag success call");
    PROBE_CHECK(pdiag.code == LITENPU_OK &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&
          pdiag.required_bytes > PROBE_U64_ZERO,
          "get_load_diag success fields");
    model_req = pdiag.required_bytes;
    PROBE_CHECK(litenpu_model_get_load_diag(NULL, &pdiag) == LITENPU_ERR_NULL_PTR,
          "get_load_diag NULL model");
    PROBE_CHECK(litenpu_model_get_load_diag(model, NULL) == LITENPU_ERR_NULL_PTR,
          "get_load_diag NULL out");

    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(
        dev, pkg, (size_t)PROBE_FOUR, NULL, &bad_model, &pdiag);
    PROBE_CHECK(rc == LITENPU_ERR_PKG_TRUNCATED && bad_model == NULL,
          "pre-core truncated model load failure");
    PROBE_CHECK(pdiag.code == rc && pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_PACKAGE &&
          litenpu_load_diag_cause_name(pdiag.cause) != NULL,
          "pre-core truncated model diag mapping");
    PROBE_CHECK(probe_diag_cleared_poison(&pdiag) == PROBE_RESULT_OK,
          "pre-core truncated diag cleared sentinel extra fields");

    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, NULL, NULL, &pdiag);
    PROBE_CHECK(rc == LITENPU_ERR_NULL_PTR,
          "pre-core NULL arg model load failure");
    PROBE_CHECK(pdiag.code == LITENPU_ERR_NULL_PTR &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT &&
          pdiag.required_bytes == PROBE_U64_ZERO &&
          pdiag.available_bytes == PROBE_U64_ZERO &&
          probe_diag_extra_fields_zero(&pdiag) == PROBE_RESULT_OK,
          "pre-core NULL arg diag no stale fields");

    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    litenpu_load_diag_init(&pdiag);
    PROBE_CHECK(pdiag.code == LITENPU_OK && pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&
          pdiag.required_bytes == PROBE_U64_ZERO &&
          pdiag.available_bytes == PROBE_U64_ZERO &&
          probe_diag_extra_fields_zero(&pdiag) == PROBE_RESULT_OK,
          "load_diag_init clears sentinel");

    litenpu_context_cfg_init_default(&ccfg);
    bad_cfg = ccfg;
    bad_cfg.preferred_core = PROBE_FOUR;
    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    rc = litenpu_model_create_context_ex(model, &bad_cfg, &tmp_ctx, &pdiag);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG && tmp_ctx == NULL,
          "create_context_ex bad cfg rc");
    PROBE_CHECK(pdiag.code == rc &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT &&
          pdiag.expected == (uint64_t)PROBE_FOUR &&
          pdiag.actual == (uint64_t)PROBE_ONE &&
          pdiag.required_bytes == PROBE_U64_ZERO &&
          pdiag.available_bytes == PROBE_U64_ZERO,
          "create_context_ex bad cfg diag mapping");

    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    rc = litenpu_model_create_context_ex(model, &ccfg, &tmp_ctx, &pdiag);
    PROBE_CHECK(rc == LITENPU_OK && tmp_ctx != NULL,
          "create_context_ex success after bad cfg");
    PROBE_CHECK(pdiag.code == LITENPU_OK &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&
          pdiag.required_bytes > PROBE_U64_ZERO &&
          pdiag.available_bytes > PROBE_U64_ZERO &&
          probe_diag_extra_fields_zero(&pdiag) == PROBE_RESULT_OK,
          "create_context_ex success diag resets stale expected fields");
    litenpu_context_destroy(tmp_ctx);
    tmp_ctx = NULL;

    rc = litenpu_model_create_context_ex(model, &bad_cfg, &tmp_ctx, &pdiag);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG && tmp_ctx == NULL,
          "create_context_ex repeated bad cfg rc");
    PROBE_CHECK(pdiag.code == rc &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT &&
          pdiag.required_bytes == PROBE_U64_ZERO &&
          pdiag.available_bytes == PROBE_U64_ZERO &&
          pdiag.required_onchip_bytes == (uint32_t)PROBE_ZERO &&
          pdiag.available_onchip_bytes == (uint32_t)PROBE_ZERO,
          "create_context_ex failure clears stale success bytes");

    memset(&pdiag, (int)PROBE_OUT_SENTINEL, sizeof(pdiag));
    PROBE_CHECK(litenpu_model_get_load_diag(model, &pdiag) == LITENPU_OK &&
          pdiag.code == LITENPU_OK &&
          pdiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&
          pdiag.required_bytes == model_req,
          "model load diag independent of context diagnostics");

    /* Create N contexts and N sessions sharing the immutable model. */
    litenpu_context_cfg_init_default(&ccfg);
    litenpu_session_cfg_init_default(&scfg);
    PROBE_CHECK(scfg.thread_safe, "session default thread_safe enabled");
    memset(ctxs, PROBE_ZERO, sizeof(ctxs));
    memset(sessions, PROBE_ZERO, sizeof(sessions));
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctxs[i]) == LITENPU_OK &&
              ctxs[i] != NULL, "create error owner context");
        PROBE_CHECK(litenpu_session_create(model, &scfg, &sessions[i]) == LITENPU_OK &&
              sessions[i] != NULL, "create error owner session");
    }
    out = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
    PROBE_CHECK(out != NULL, "alloc error owner out");
    PROBE_CHECK(probe_make_views_for_model(
              model, &in_v, (void *)(uintptr_t)variants[PROBE_ZERO].in, &out_v, out) ==
          PROBE_RESULT_OK, "error owner views");

    /* Per-core error storage must be distinct for every live context/session. */
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        uint32_t j;
        cptr[i] = litenpu_context_last_error(ctxs[i]);
        sptr[i] = litenpu_session_last_error(sessions[i]);
        PROBE_CHECK(cptr[i] != NULL && sptr[i] != NULL,
              "last_error pointers non-null");
        PROBE_CHECK(strlen(cptr[i]) == (size_t)PROBE_ZERO &&
              strlen(sptr[i]) == (size_t)PROBE_ZERO,
              "new context/session errors empty");
        for (j = PROBE_ZERO; j < i; ++j) {
            PROBE_CHECK(cptr[i] != cptr[j] && sptr[i] != sptr[j] &&
                  cptr[i] != sptr[j] && sptr[i] != cptr[j],
                  "per-core error storage pointers distinct");
        }
    }

    /* Trigger distinct failures on each context and session; verify isolation. */
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        memset(&stats, PROBE_ZERO, sizeof(stats));
        if (i == PROBE_ZERO) {
            rc = litenpu_context_run(ctxs[i], NULL, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        } else if (i == PROBE_ONE) {
            rc = litenpu_context_run(ctxs[i], &in_v, PROBE_ZERO, &out_v, PROBE_ONE, &stats);
        } else if (i == PROBE_TWO) {
            rc = litenpu_context_bind_io(ctxs[i], "missing_io_name", &in_v);
        } else {
            rc = litenpu_context_run_batch(ctxs[i], NULL, PROBE_TWO, PROBE_ZERO, &stats);
        }
        PROBE_CHECK(rc != LITENPU_OK, "context failure triggered");
        PROBE_CHECK(litenpu_context_last_error(ctxs[i]) == cptr[i],
              "context error pointer stable after set");
        PROBE_CHECK(probe_err_matches(cptr[i], k_ctx_needle[i], rc) == PROBE_RESULT_OK,
              "context error message/rc format");
        (void)snprintf(saved_ctx[i], sizeof(saved_ctx[i]), "%s", cptr[i]);
    }
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_batch_item_t item;
        memset(&item, PROBE_ZERO, sizeof(item));
        item.inputs = &in_v;
        item.num_in = PROBE_ONE;
        item.outputs = &out_v;
        item.num_out = PROBE_ONE;
        memset(&stats, PROBE_ZERO, sizeof(stats));
        if (i == PROBE_ZERO) {
            rc = litenpu_session_run(sessions[i], NULL, PROBE_ONE, &out_v, PROBE_ONE, &stats);
        } else if (i == PROBE_ONE) {
            rc = litenpu_session_run(sessions[i], &in_v, PROBE_ZERO, &out_v, PROBE_ONE, &stats);
        } else if (i == PROBE_TWO) {
            rc = litenpu_session_run_batch(sessions[i], NULL, PROBE_TWO, PROBE_ZERO, &stats);
        } else {
            rc = litenpu_session_run_batch(sessions[i], &item, PROBE_ZERO, PROBE_ZERO, &stats);
        }
        PROBE_CHECK(rc != LITENPU_OK, "session failure triggered");
        PROBE_CHECK(litenpu_session_last_error(sessions[i]) == sptr[i],
              "session error pointer stable after set");
        PROBE_CHECK(probe_err_matches(sptr[i], k_sess_needle[i], rc) == PROBE_RESULT_OK,
              "session error message/rc format");
        (void)snprintf(saved_sess[i], sizeof(saved_sess[i]), "%s", sptr[i]);
    }
    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        uint32_t j;
        PROBE_CHECK(litenpu_context_last_error(ctxs[i]) == cptr[i] &&
              strcmp(cptr[i], saved_ctx[i]) == 0,
              "context error isolated across N contexts");
        PROBE_CHECK(litenpu_session_last_error(sessions[i]) == sptr[i] &&
              strcmp(sptr[i], saved_sess[i]) == 0,
              "session error isolated across N sessions");
        for (j = PROBE_ZERO; j < PROBE_NUM_CONTEXTS; ++j) {
            if (i != j) {
                PROBE_CHECK(cptr[i] != cptr[j] && sptr[i] != sptr[j],
                      "N-context/session error pointers remain distinct");
            }
        }
    }

    /* Overwrite semantics + pointer lifetime + clear on success (context 0). */
    (void)snprintf(first_err, sizeof(first_err), "%s", litenpu_context_last_error(ctxs[PROBE_ZERO]));
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run(
        ctxs[PROBE_ZERO], &in_v, PROBE_ZERO, &out_v, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "context overwrite failure rc");
    PROBE_CHECK(litenpu_context_last_error(ctxs[PROBE_ZERO]) == cptr[PROBE_ZERO] &&
          strcmp(first_err, cptr[PROBE_ZERO]) != 0 &&
          probe_err_matches(cptr[PROBE_ZERO], "Input tensor count mismatch", rc) ==
              PROBE_RESULT_OK,
          "context error overwrite in place");
    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(litenpu_context_last_error(ctxs[i]) == cptr[i] &&
              strcmp(cptr[i], saved_ctx[i]) == 0,
              "context overwrite isolated");
    }
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_context_run(
              ctxs[PROBE_ZERO], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "context success clears error");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp,
              variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "context post-clear 0-ULP");
    PROBE_CHECK(litenpu_context_last_error(ctxs[PROBE_ZERO]) == cptr[PROBE_ZERO] &&
          strlen(cptr[PROBE_ZERO]) == (size_t)PROBE_ZERO,
          "context clear keeps pointer and empties string");
    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(strcmp(cptr[i], saved_ctx[i]) == 0,
              "context clear isolated");
    }

    /* Overwrite semantics + pointer lifetime + clear on success (session 0). */
    (void)snprintf(first_err, sizeof(first_err), "%s", litenpu_session_last_error(sessions[PROBE_ZERO]));
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_session_run(
        sessions[PROBE_ZERO], &in_v, PROBE_ZERO, &out_v, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "session overwrite failure rc");
    PROBE_CHECK(litenpu_session_last_error(sessions[PROBE_ZERO]) == sptr[PROBE_ZERO] &&
          strcmp(first_err, sptr[PROBE_ZERO]) != 0 &&
          probe_err_matches(sptr[PROBE_ZERO], "Input/output tensor count mismatch", rc) ==
              PROBE_RESULT_OK,
          "session error overwrite in place");
    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(litenpu_session_last_error(sessions[i]) == sptr[i] &&
              strcmp(sptr[i], saved_sess[i]) == 0,
              "session overwrite isolated");
    }
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_session_run(
              sessions[PROBE_ZERO], &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "session success clears error");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp,
              variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK,
          "session post-clear 0-ULP");
    PROBE_CHECK(litenpu_session_last_error(sessions[PROBE_ZERO]) == sptr[PROBE_ZERO] &&
          strlen(sptr[PROBE_ZERO]) == (size_t)PROBE_ZERO,
          "session clear keeps pointer and empties string");
    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(strcmp(sptr[i], saved_sess[i]) == 0,
              "session clear isolated");
    }
    PROBE_CHECK(litenpu_context_last_error(NULL) != NULL &&
          strlen(litenpu_context_last_error(NULL)) > (size_t)PROBE_ZERO,
          "NULL context last_error remains nonempty");
    PROBE_CHECK(litenpu_session_last_error(NULL) != NULL &&
          strlen(litenpu_session_last_error(NULL)) > (size_t)PROBE_ZERO,
          "NULL session last_error remains nonempty");

    /* thread_safe session concurrent calls preserve rc format and clear semantics. */
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        ts_outs[i] = probe_alloc_out_buf(variants[PROBE_ZERO].out_len);
        PROBE_CHECK(ts_outs[i] != NULL, "alloc thread-safe output");
        memset(&ts_args[i], PROBE_ZERO, sizeof(ts_args[i]));
        ts_args[i].sess = sessions[PROBE_ZERO];
        ts_args[i].model = model;
        ts_args[i].in_buf = variants[PROBE_ZERO].in;
        ts_args[i].exp_buf = variants[PROBE_ZERO].exp;
        ts_args[i].out_len = variants[PROBE_ZERO].out_len;
        ts_args[i].out_buf = ts_outs[i];
        ts_args[i].rounds = PROBE_TWO;
    }
    PROBE_CHECK(pthread_barrier_init(&ts_barrier, NULL, PROBE_TWO) == 0,
          "thread-safe barrier init");
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        ts_args[i].barrier = &ts_barrier;
        PROBE_CHECK(pthread_create(&ts_threads[i], NULL, probe_ts_worker, &ts_args[i]) == 0,
              "thread-safe worker create");
    }
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        PROBE_CHECK(pthread_join(ts_threads[i], NULL) == 0, "thread-safe worker join");
        PROBE_CHECK(ts_args[i].bad == PROBE_ZERO &&
              ts_args[i].ok == ts_args[i].rounds,
              "thread-safe session concurrent calls 0-ULP");
    }
    (void)pthread_barrier_destroy(&ts_barrier);
    PROBE_CHECK(litenpu_session_last_error(sessions[PROBE_ZERO]) == sptr[PROBE_ZERO] &&
          strlen(sptr[PROBE_ZERO]) == (size_t)PROBE_ZERO,
          "thread-safe session final success clears error");
    for (i = PROBE_ONE; i < PROBE_NUM_CONTEXTS; ++i) {
        PROBE_CHECK(strcmp(sptr[i], saved_sess[i]) == 0,
              "thread-safe session isolated from other sessions");
    }

    /* Delegate last_error forwards through the shared per-core error owner. */
    rc = litenpu_delegate_init(PROBE_WRAP_MOCK_URI, pkg, pkg_len, NULL, &dlg);
    PROBE_CHECK(rc == LITENPU_OK && dlg != NULL, "delegate init for error owner");
    PROBE_CHECK(litenpu_delegate_last_error(dlg) != NULL &&
          strlen(litenpu_delegate_last_error(dlg)) == (size_t)PROBE_ZERO,
          "delegate initial last_error empty");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_delegate_execute(dlg, NULL, PROBE_ONE, &out_v, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_NULL_PTR &&
          probe_err_matches(litenpu_delegate_last_error(dlg),
                            "NULL inputs/outputs array", rc) == PROBE_RESULT_OK,
          "delegate last_error forwards shared session error");
    probe_fill_sentinel(out, variants[PROBE_ZERO].out_len);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    PROBE_CHECK(litenpu_delegate_execute(
              dlg, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &stats) == LITENPU_OK,
          "delegate executes after failure");
    PROBE_CHECK(probe_check_output(out, variants[PROBE_ZERO].exp,
              variants[PROBE_ZERO].out_len) == PROBE_RESULT_OK &&
          strlen(litenpu_delegate_last_error(dlg)) == (size_t)PROBE_ZERO,
          "delegate success clears shared error");
    litenpu_delegate_destroy(dlg);
    dlg = NULL;

    for (i = PROBE_ZERO; i < PROBE_NUM_CONTEXTS; ++i) {
        litenpu_context_destroy(ctxs[i]);
        ctxs[i] = NULL;
        litenpu_session_destroy(sessions[i]);
        sessions[i] = NULL;
    }
    for (i = PROBE_ZERO; i < PROBE_TWO; ++i) {
        free(ts_outs[i]);
        ts_outs[i] = NULL;
    }
    free(out);
    out = NULL;
    litenpu_model_destroy(model);
    model = NULL;
    litenpu_close(dev);
    dev = NULL;
    free(pkg);
    pkg = NULL;
    probe_free_variants(variants, PROBE_NUM_VARIANTS);
    printf("PASS error_owner\n");
    return PROBE_RESULT_OK;
}

/* Main Dispatch -------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    const char *mode;
    const char *fixdir;

    if (argc != PROBE_ARG_COUNT) {
        fprintf(stderr, "usage: %s <mode> <fixture-dir>\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    mode = argv[1];
    fixdir = argv[2];
    if (strcmp(mode, "concurrency") == 0) {
        if (test_concurrency(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "busy_submit") == 0) {
        if (test_busy_submit(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "async_lifecycle") == 0) {
        if (test_async_lifecycle(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "timeout_inflight") == 0) {
        if (test_timeout_inflight(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "deferred_cancel") == 0) {
        if (test_deferred_cancel(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "destroy_inflight") == 0) {
        if (test_destroy_inflight(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "bind_io") == 0) {
        if (test_bind_io(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "batch_flags") == 0) {
        if (test_batch_flags(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "session_equiv") == 0) {
        if (test_session_equiv(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "workspace_recovery") == 0) {
        if (test_workspace_recovery(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else if (strcmp(mode, "error_owner") == 0) {
        if (test_error_owner(fixdir) != PROBE_RESULT_OK) {
            return PROBE_RESULT_FAIL;
        }
    } else {
        fprintf(stderr, "Unknown probe mode: %s\n", mode);
        return PROBE_RESULT_FAIL;
    }
    printf("PASS %s\n", mode);
    return PROBE_RESULT_OK;
}
"""


def _find_c_compiler() -> str:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if argv:
        if shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
            raise AssertionError(
                f"configured CC {argv[0]!r} not found (host C compiler required, no skip)"
            )
        return argv[0]
    for candidate in ("gcc", "cc", "clang"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise AssertionError(
        "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
        "(this suite must fail, not skip, without a compiler)"
    )


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    """Resolve C source paths listed under ``var_name`` in ``driver/sources.mk``."""
    if not manifest_path.is_file():
        raise AssertionError(f"canonical source manifest missing: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _compile_context_probe(cc: str, work_dir: Path, probe_src: Path) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest_path = _REPO_ROOT / "driver" / "sources.mk"

    # Common sources use the directory glob (same canonical manifest wildcard);
    # backend sources come from the canonical driver/sources.mk manifest.
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = (
        _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    all_srcs = [probe_src, *common_srcs, *backend_srcs]
    for src in all_srcs:
        if not src.is_file():
            raise AssertionError(f"required C source missing: {src}")

    obj_dir = work_dir / "objs_context_probe"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / "context_concurrency_probe"
    env = get_tool_env(include_vivado=False)
    common_base = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent.resolve() == bak_dir.resolve()
        if src == probe_src:
            std = "-std=c99"
        elif is_backend:
            std = "-std=gnu99"
        else:
            std = "-std=c99"
        cmd = [
            cc,
            std,
            *common_base,
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        return obj, subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"context probe compile failed for {src.name}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)

    link_cmd = [cc, "-pthread", *[str(o) for o in objs], "-lm", "-o", str(bin_path)]
    link_proc = subprocess.run(
        link_cmd,
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if link_proc.returncode != 0:
        raise AssertionError(
            f"context probe link failed:\nSTDOUT:\n{link_proc.stdout}\nSTDERR:\n{link_proc.stderr}"
        )
    return bin_path


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(102)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        s = const(f"{tag}_s", np.float32(scale))
        z = const(f"{tag}_z", np.asarray(zp, dtype=np.int8))
        q = f"{tag}_q"
        dq = f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, s, z], [q], name=f"{tag}_ql"))
        nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq], name=f"{tag}_dql"))
        return dq

    def linear(src: str, tag: str, k: int, n: int, *, act: str | None) -> str:
        w_fp = (rng.standard_normal((k, n)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int8)
        wq = np.clip(np.rint(w_fp / sc[None, :]) + zp[None, :], -127, 127).astype(np.int8)
        wqn = const(f"{tag}_wq", np.ascontiguousarray(wq.T))
        wsn = const(f"{tag}_ws", sc)
        wzn = const(f"{tag}_wz", zp)
        wdq = f"{tag}_wdq"
        nodes.append(
            helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq")
        )
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(
            helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0)
        )
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 12, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "param_gemm_m1_k24_n12",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _write_fixtures(fixture_dir: Path) -> None:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    hw = HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=0,
        features=HWFeature.FULL,
    )
    result = pb.compile_onnx_to_v6_package(_build_micro_gemm_onnx(), hw_config=hw)
    (fixture_dir / "pkg.bin").write_bytes(result.pkg_bytes)
    emu = GoldenTileEmulator(result.pkg_bytes, hw_config=hw)
    for idx in range(_NUM_VARIANTS):
        rng = np.random.default_rng(5200 + idx)
        raw = rng.integers(-128, 128, size=_INPUT_BYTES, dtype=np.int8).tobytes()
        arr = np.frombuffer(raw, dtype=np.int8).copy()
        out = np.asarray(emu.run(arr), dtype=np.uint8).reshape(-1).tobytes()
        if len(out) != _OUTPUT_BYTES:
            raise AssertionError(
                f"oracle output length {len(out)} != expected {_OUTPUT_BYTES}"
            )
        (fixture_dir / f"input_{idx}.bin").write_bytes(raw)
        (fixture_dir / f"expected_{idx}.bin").write_bytes(out)


class TestContextConcurrency(unittest.TestCase):
    """Phase 5 public execution-context concurrency/lifecycle verification (host C probe)."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_c_compiler()
        cls.probe_src = _WORK_DIR / "context_concurrency_probe.c"
        cls.probe_src.write_text(_CONTEXT_CONCURRENCY_PROBE_C, encoding="utf-8")
        cls.probe_bin = _compile_context_probe(cls.cc, _WORK_DIR, cls.probe_src)
        _write_fixtures(_FIXTURE_DIR)
        cls.env = get_tool_env(include_vivado=False)

    def _run_mode(self, mode: str) -> str:
        proc = subprocess.run(
            [str(self.probe_bin), mode, str(_FIXTURE_DIR)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"context probe mode '{mode}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS {mode}", proc.stdout)
        return proc.stdout

    def test_01_concurrent_contexts_shared_model_0ulp_isolated_workspaces(self) -> None:
        self._run_mode("concurrency")

    def test_02_same_context_busy_submit_atomic_handshake_no_mutation(self) -> None:
        self._run_mode("busy_submit")

    def test_03_context_sync_async_poll_wait_last_error_lifecycle(self) -> None:
        self._run_mode("async_lifecycle")

    def test_04_context_timeout_keeps_pending_busy_pins_and_inflight_cancel_busy(self) -> None:
        self._run_mode("timeout_inflight")

    def test_05_context_deferred_cancel_succeeds_retires_non_success_then_usable(self) -> None:
        self._run_mode("deferred_cancel")

    def test_06_context_destroy_inflight_waits_retires_and_frees_resources(self) -> None:
        self._run_mode("destroy_inflight")

    def test_07_context_bind_io_valid_and_validation_errors_bound_run(self) -> None:
        self._run_mode("bind_io")

    def test_08_batch_flags_spread_rejected_group_wait_dma_serial_unknown_invalid(self) -> None:
        self._run_mode("batch_flags")

    def test_09_session_sugar_equivalence_and_negative_validation(self) -> None:
        self._run_mode("session_equiv")

    def test_10_context_workspace_recovery_cancel_timeout_watchdog_stress(self) -> None:
        self._run_mode("workspace_recovery")

    def test_11_single_error_diag_owner_isolation_load_diag_and_delegate(self) -> None:
        self._run_mode("error_owner")

    def test_12_error_owner_single_storage_conversion_invariants(self) -> None:
        """Compile/source invariant probe: one per-core error buffer, one converter."""
        driver_common = _REPO_ROOT / "driver" / "common"
        driver_internal = _REPO_ROOT / "driver" / "include" / "internal"
        stripped: dict[str, str] = {}
        for base in (driver_common, driver_internal):
            for path in sorted(base.glob("*")):
                if path.suffix not in (".c", ".h") or path.name.endswith("_gen.h"):
                    continue
                text = path.read_text(encoding="utf-8")
                text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
                text = re.sub(r"//[^\n]*", "", text)
                stripped[path.relative_to(_REPO_ROOT).as_posix()] = text

        last_error_decls = [
            (rel, m.group(0))
            for rel, text in stripped.items()
            for m in re.finditer(r"\bchar\s+last_error\s*\[", text)
        ]
        self.assertEqual(
            [rel for rel, _ in last_error_decls],
            ["driver/include/internal/litenpu_exec_error_internal.h"],
            last_error_decls,
        )
        err_hdr = stripped["driver/include/internal/litenpu_exec_error_internal.h"]
        err_struct = re.search(
            r"struct\s+litenpu_exec_error_state\s*\{(.*?)\}\s*;",
            err_hdr,
            flags=re.S,
        )
        self.assertIsNotNone(err_struct)
        assert err_struct is not None
        self.assertIn("char last_error[", err_struct.group(1))
        self.assertIn("ctx_last_error", err_struct.group(1))
        self.assertIn("err_spin", err_struct.group(1))
        self.assertNotIn("load_diag", err_struct.group(1))

        # No public/internally copied load_diag snapshot fields in any scanned struct body.
        for rel, text in stripped.items():
            bodies = re.findall(r"\bstruct\s+[A-Za-z_][A-Za-z0-9_]*\s*\{(.*?)\}\s*;", text, flags=re.S)
            for body in bodies:
                self.assertIsNone(
                    re.search(r"\blitenpu_load_diag_t\s+[A-Za-z_]", body),
                    f"public litenpu_load_diag_t snapshot field in {rel}",
                )
                if rel != "driver/include/internal/litenpu_runtime.h":
                    self.assertIsNone(
                        re.search(r"\blp_load_diag_t\s+[A-Za-z_]", body),
                        f"internal lp_load_diag_t field outside runtime owner in {rel}",
                    )

        runner_rels = sorted(
            rel for rel in stripped
            if rel.startswith("driver/common/litenpu_runner")
            and rel.endswith(".c")
        )
        self.assertTrue(runner_rels)
        ctx_rel = "driver/common/litenpu_context.c"
        sess_rel = "driver/common/litenpu_session.c"
        err_c_rel = "driver/common/litenpu_exec_error.c"
        core_c_rel = "driver/common/litenpu_exec_core.c"
        model_c_rel = "driver/common/litenpu_model.c"
        core_h_rel = "driver/include/internal/litenpu_exec_core.h"
        for runner_rel in runner_rels:
            self.assertIsNone(
                re.search(r"\bload_diag\b", stripped[runner_rel]),
                f"runner owner module {runner_rel} must not carry load_diag state",
            )
        for rel in (ctx_rel, sess_rel):
            self.assertIsNone(re.search(r"\blast_error\b", stripped[rel]))
            self.assertIsNone(re.search(r"\bload_diag\b", stripped[rel]))

        # Single pure conversion helper defined once in the error owner; no private-header leak.
        conv_defs = [
            rel for rel, text in stripped.items()
            if rel.endswith(".c") and re.search(
                r"\bvoid\s+litenpu_exec_error_load_diag_convert\s*\([^;]*?\)\s*\{",
                text,
                flags=re.S,
            )
        ]
        self.assertEqual(conv_defs, [err_c_rel])
        self.assertIn(
            "void litenpu_exec_error_load_diag_convert(",
            stripped[core_h_rel],
        )
        conv_users = sorted(
            rel for rel, text in stripped.items()
            if re.search(r"\blitenpu_exec_error_load_diag_convert\s*\(", text)
        )
        self.assertEqual(len(conv_users), 4)
        for rel in (core_c_rel, err_c_rel, model_c_rel, core_h_rel):
            self.assertIn(rel, conv_users)
        error_hdr_includers: list[str] = []
        for base in (_REPO_ROOT / "driver" / "common", _REPO_ROOT / "driver" / "include"):
            for path in sorted(base.rglob("*")):
                if path.suffix not in (".c", ".h"):
                    continue
                text = path.read_text(encoding="utf-8")
                if re.search(r'#\s*include\s*"litenpu_exec_error_internal\.h"', text):
                    error_hdr_includers.append(path.relative_to(_REPO_ROOT).as_posix())
        self.assertEqual(error_hdr_includers, ["driver/common/litenpu_exec_error.c"])


if __name__ == "__main__":
    unittest.main()
