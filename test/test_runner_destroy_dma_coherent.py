#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused Phase 5 regressions for B-07 (safe destroy lifetime) and B-10
(DMA_COHERENT_IO semantics).

Compiles a host C probe under ``build/refactor/P5/FIX_B07_B10/test_artifacts``
against the canonical ``driver/sources.mk`` sources and the mock backend.
The probe verifies:

* runner/context destroy with a *progressing* held async job does not return
  while the fence is pending, keeps caller BO pins and workspace memory live,
  and frees resources only after retirement;
* destroy with a *stalled* job drains via bounded wait slices + scheduler
  soft-reset, never frees workspace while DMA may touch it, releases pins only
  after reset/drain, and leaves outputs untouched on terminal error;
* direct runner destroy ignores an oversized configured timeout by using
  bounded wait/poll slices rather than waiting the full configured timeout;
* timeout semantics for normal wait/poll callers stay intact (timeout retains
  pending state/BO pins) and terminal async errors (CORE_RESET) are reported
  deterministically by repeated poll/wait (never stale DONE/OK);
* ``LITENPU_RUNNER_FLAG_DMA_COHERENT_IO`` on runner async and
  ``litenpu_runner_run_batch_bo`` paths skips per-frame external output-BO
  publish sync (observed through wrapper ``mem_sync64`` counts on the external
  output BO address range), preserves required internal workspace sync/copies,
  and remains 0-ULP with stride/guard bytes untouched;
* context/session pure-HW batch flag forwarding reaches the runner coherent
  path (observed external output-BO sync count drops to zero with the flag,
  while non-coherent runs retain it) and both modes are 0-ULP.

All test artifacts remain under the repository ``build/`` directory.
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

from litenpu.common import DType, HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.models import OnnxQDQGraphBuilder

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_B07_B10", "test_artifacts"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_INPUT_BYTES = 24
_OUTPUT_BYTES = 12
_NUM_VARIANTS = 2

_PROBE_C = r"""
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
#include "litenpu_runner.h"

#define PROBE_RESULT_OK             0
#define PROBE_RESULT_FAIL           1
#define PROBE_ARG_COUNT             3
#define PROBE_ZERO                  0u
#define PROBE_ONE                   1u
#define PROBE_TWO                   2u
#define PROBE_THREE                 3u
#define PROBE_FOUR                  4u
#define PROBE_U64_ZERO              0ULL
#define PROBE_PATH_CAP              512u
#define PROBE_REL_CAP               128u
#define PROBE_MOCK_URI              "mock://?cores=1&features=0xf&onchip_kb=0"
#define PROBE_CORE_COUNT            PROBE_ONE
#define PROBE_CORE_ZERO             PROBE_ZERO
#define PROBE_FEATURE_MASK          0xFu
#define PROBE_MODEL_NUM_IO          PROBE_ONE
#define PROBE_OUT_SENTINEL          0xA5u
#define PROBE_BUFFER_GUARD_BYTES    64u
#define PROBE_NUM_VARIANTS          PROBE_TWO
#define PROBE_IO_IN_BYTES           24u
#define PROBE_IO_OUT_BYTES          12u
#define PROBE_BATCH_SIZE            PROBE_TWO
#define PROBE_IN_STRIDE             32u
#define PROBE_OUT_STRIDE            32u
#define PROBE_BO_SIZE_BYTES         4096u
#define PROBE_FAKE_US_STEP          1000ULL
#define PROBE_FAKE_PERF_STEP        10u
#define PROBE_TIMEOUT_MS            5u
#define PROBE_WAIT_OK_TIMEOUT_MS    100u
#define PROBE_LONG_TIMEOUT_MS       600000u
#define PROBE_RING_ORDER            ((uint8_t)LITENPU_CMDQ_MIN_RING_ORDER)
#define PROBE_RING_SIZE             (PROBE_ONE << PROBE_RING_ORDER)
#define PROBE_RING_USABLE_SLOTS     (PROBE_RING_SIZE - PROBE_ONE)
#define PROBE_RAW_DESC_IN_BASE      PROBE_ONE
#define PROBE_HANDSHAKE_TIMEOUT_S   5
#define PROBE_DESTROY_LOOP_THRESHOLD 20u
#define PROBE_DESTROY_BOUNDED_READS 5000u
#define PROBE_CORE_BIT(core_id)     (PROBE_ONE << (core_id))

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

/* File / Byte / Fixture Helpers --------------------------------------------------------------- */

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

static void probe_fill(uint8_t *buf, size_t len, uint8_t val)
{
    memset(buf, (int)val, len);
}

static int probe_is_filled(const uint8_t *buf, size_t len, uint8_t val)
{
    size_t i;
    for (i = (size_t)PROBE_ZERO; i < len; ++i) {
        if (buf[i] != val) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
}

static int probe_bytes_equal(const uint8_t *a, const uint8_t *b, size_t len)
{
    size_t i;
    for (i = (size_t)PROBE_ZERO; i < len; ++i) {
        if (a[i] != b[i]) {
            return PROBE_RESULT_FAIL;
        }
    }
    return PROBE_RESULT_OK;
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

typedef struct {
    uint8_t *in;
    size_t   in_len;
    uint8_t *exp;
    size_t   out_len;
} probe_variant_t;

static int probe_load_variants(
    const char      *fixdir,
    probe_variant_t *variants,
    uint32_t         count,
    uint32_t         in_bytes,
    uint32_t         out_bytes)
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

static void probe_free_variants(probe_variant_t *variants)
{
    uint32_t i;
    if (variants == NULL) {
        return;
    }
    for (i = PROBE_ZERO; i < (uint32_t)PROBE_NUM_VARIANTS; ++i) {
        free(variants[i].in);
        free(variants[i].exp);
        variants[i].in = NULL;
        variants[i].exp = NULL;
        variants[i].in_len = (size_t)PROBE_ZERO;
        variants[i].out_len = (size_t)PROBE_ZERO;
    }
}

static int probe_make_view(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info,
    void                    *data,
    litenpu_bo_t            *bo)
{
    uint32_t d;
    if (view == NULL || info == NULL) {
        return PROBE_RESULT_FAIL;
    }
    litenpu_tensor_view_init(view);
    view->data    = data;
    view->dtype   = info->dtype;
    view->layout  = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim    = (uint32_t)info->ndim;
    view->bo      = bo;
    for (d = PROBE_ZERO; d < (uint32_t)info->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    return PROBE_RESULT_OK;
}

static int probe_model_io(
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

/* Wrapper Mock Backend: Hold Core + Count Syncs/Frees ----------------------------------------- */

typedef struct {
    void           *inner_bctx;
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    uint64_t        fake_now_us;
    uint32_t        hold_mask;
    uint32_t        hold_rptr[LITENPU_MAX_CORES];
    uint32_t        hold_seq[LITENPU_MAX_CORES];
    uint32_t        held_wptr[LITENPU_MAX_CORES];
    uint8_t         has_held_wptr[LITENPU_MAX_CORES];
    uint32_t        prog_perf_mask;
    uint32_t        fake_perf[LITENPU_MAX_CORES];
    uint32_t        held_reads;
    uint32_t        soft_resets;
    uint32_t        free_while_held;
    uint32_t        sync_calls;
    uint32_t        sync_watch_calls;
    uint32_t        sync_watch_to;
    uint32_t        sync_watch_from;
    uint64_t        watch_addr;
    uint64_t        watch_size;
    int             watch_enabled;
} probe_wrap_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

static void probe_wrap_init(probe_wrap_t *w)
{
    memset(w, PROBE_ZERO, sizeof(*w));
    (void)pthread_mutex_init(&w->mtx, NULL);
    (void)pthread_cond_init(&w->cv, NULL);
}

static void probe_wrap_destroy(probe_wrap_t *w)
{
    (void)pthread_cond_destroy(&w->cv);
    (void)pthread_mutex_destroy(&w->mtx);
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

    pthread_mutex_lock(&w->mtx);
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
            w->held_reads += PROBE_ONE;
            pthread_cond_broadcast(&w->cv);
            pthread_mutex_unlock(&w->mtx);
            return out;
        }
    }
    pthread_mutex_unlock(&w->mtx);
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    int stored = 0;

    if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != 0u) ||
        (reg_offset == LITENPU_REG_CMDQ_CTRL && val != 0u)) {
        pthread_mutex_lock(&w->mtx);
        w->hold_mask &= ~PROBE_CORE_BIT(core_id);
        w->prog_perf_mask &= ~PROBE_CORE_BIT(core_id);
        w->has_held_wptr[core_id] = 0u;
        if (reg_offset == LITENPU_REG_CTRL) {
            w->soft_resets += PROBE_ONE;
        }
        pthread_cond_broadcast(&w->cv);
        pthread_mutex_unlock(&w->mtx);
    }
    if (reg_offset == LITENPU_REG_CMDQ_WPTR) {
        pthread_mutex_lock(&w->mtx);
        if ((w->hold_mask & PROBE_CORE_BIT(core_id)) != 0u) {
            w->held_wptr[core_id] = val;
            w->has_held_wptr[core_id] = 1u;
            stored = 1;
        }
        pthread_mutex_unlock(&w->mtx);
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
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align,
                                    dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(
    void *bctx,
    litenpu_dev_addr_t dev_addr,
    void *host_ptr,
    uint64_t size)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    pthread_mutex_lock(&w->mtx);
    if (w->hold_mask != PROBE_ZERO) {
        w->free_while_held += PROBE_ONE;
    }
    pthread_mutex_unlock(&w->mtx);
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
    pthread_mutex_lock(&w->mtx);
    w->sync_calls += PROBE_ONE;
    if (w->watch_enabled && size > 0ULL &&
        dev_addr < (w->watch_addr + w->watch_size) &&
        (dev_addr + size) > w->watch_addr) {
        w->sync_watch_calls += PROBE_ONE;
        if ((dir & (uint32_t)LITENPU_SYNC_TO_DEV) != 0u) {
            w->sync_watch_to += PROBE_ONE;
        }
        if ((dir & (uint32_t)LITENPU_SYNC_FROM_DEV) != 0u) {
            w->sync_watch_from += PROBE_ONE;
        }
    }
    pthread_mutex_unlock(&w->mtx);
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t wrap_now_us(void *bctx)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    uint64_t out;
    pthread_mutex_lock(&w->mtx);
    w->fake_now_us += PROBE_FAKE_US_STEP;
    out = w->fake_now_us;
    pthread_mutex_unlock(&w->mtx);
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

static int probe_open_wrap_dev(litenpu_device_t **dev_out, probe_wrap_t *w)
{
    litenpu_device_cfg_t cfg;
    void *inner = NULL;
    int rc;

    probe_wrap_init(w);
    *dev_out = NULL;
    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(PROBE_MOCK_URI, NULL, &inner);
    if (rc != LITENPU_OK) {
        probe_wrap_destroy(w);
        return rc;
    }
    w->inner_bctx = inner;
    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = false;
    cfg.cmdq_ring_order = PROBE_RING_ORDER;
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(inner);
        probe_wrap_destroy(w);
    }
    return rc;
}

static void probe_close_wrap_dev(litenpu_device_t *dev, probe_wrap_t *w)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (w->inner_bctx != NULL) {
        g_inner_ops->close(w->inner_bctx);
        w->inner_bctx = NULL;
    }
    probe_wrap_destroy(w);
}

static void probe_hold_core(probe_wrap_t *w, uint32_t core_id, int progressing)
{
    uint32_t rptr;
    uint32_t seq;
    uint32_t perf;

    rptr = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    seq = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    perf = g_inner_ops->reg_read32(w->inner_bctx, core_id, LITENPU_REG_PERF_CYCLES);
    pthread_mutex_lock(&w->mtx);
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
    pthread_mutex_unlock(&w->mtx);
}

static void probe_release_core(probe_wrap_t *w, uint32_t core_id)
{
    uint32_t held;
    uint8_t has;
    pthread_mutex_lock(&w->mtx);
    held = w->held_wptr[core_id];
    has = w->has_held_wptr[core_id];
    w->hold_mask &= ~PROBE_CORE_BIT(core_id);
    w->prog_perf_mask &= ~PROBE_CORE_BIT(core_id);
    w->has_held_wptr[core_id] = 0u;
    pthread_mutex_unlock(&w->mtx);
    if (has != 0u) {
        g_inner_ops->reg_write32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_WPTR, held);
    }
}

static uint32_t probe_snapshot_held_reads(probe_wrap_t *w)
{
    uint32_t val;
    pthread_mutex_lock(&w->mtx);
    val = w->held_reads;
    pthread_mutex_unlock(&w->mtx);
    return val;
}

static int probe_timedwait_locked(probe_wrap_t *w)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return -1;
    }
    ts.tv_sec += PROBE_HANDSHAKE_TIMEOUT_S;
    return pthread_cond_timedwait(&w->cv, &w->mtx, &ts);
}

static int probe_wait_held_reads_at_least(probe_wrap_t *w, uint32_t target)
{
    int ok = PROBE_RESULT_OK;
    pthread_mutex_lock(&w->mtx);
    while (w->held_reads < target) {
        if (probe_timedwait_locked(w) != 0) {
            ok = PROBE_RESULT_FAIL;
            break;
        }
    }
    pthread_mutex_unlock(&w->mtx);
    return ok;
}

static void probe_sync_reset_counts(probe_wrap_t *w)
{
    pthread_mutex_lock(&w->mtx);
    w->sync_calls = PROBE_ZERO;
    w->sync_watch_calls = PROBE_ZERO;
    w->sync_watch_to = PROBE_ZERO;
    w->sync_watch_from = PROBE_ZERO;
    pthread_mutex_unlock(&w->mtx);
}

static void probe_watch_set(probe_wrap_t *w, litenpu_bo_t *bo)
{
    pthread_mutex_lock(&w->mtx);
    w->watch_enabled = 1;
    w->watch_addr = bo->dev_addr;
    w->watch_size = bo->size_bytes;
    pthread_mutex_unlock(&w->mtx);
}

static void probe_watch_clear(probe_wrap_t *w)
{
    pthread_mutex_lock(&w->mtx);
    w->watch_enabled = 0;
    w->watch_addr = PROBE_U64_ZERO;
    w->watch_size = PROBE_U64_ZERO;
    pthread_mutex_unlock(&w->mtx);
}

/* Context Destroy Worker ----------------------------------------------------------------------- */

typedef struct {
    litenpu_context_t *ctx;
    probe_wrap_t      *w;
    int                done;
} probe_destroy_arg_t;

static void *probe_destroy_worker(void *arg)
{
    probe_destroy_arg_t *d = (probe_destroy_arg_t *)arg;
    litenpu_context_destroy(d->ctx);
    pthread_mutex_lock(&d->w->mtx);
    d->done = 1;
    pthread_cond_broadcast(&d->w->cv);
    pthread_mutex_unlock(&d->w->mtx);
    return NULL;
}

typedef struct {
    uint32_t in_bytes;
    uint32_t out_bytes;
} probe_dims_t;

static int probe_get_dims(
    const litenpu_io_info_t *in_info,
    const litenpu_io_info_t *out_info,
    probe_dims_t            *dims)
{
    if (in_info == NULL || out_info == NULL || dims == NULL) {
        return PROBE_RESULT_FAIL;
    }
    dims->in_bytes = in_info->byte_size;
    dims->out_bytes = out_info->byte_size;
    if (dims->in_bytes != PROBE_IO_IN_BYTES ||
        dims->out_bytes != PROBE_IO_OUT_BYTES) {
        return PROBE_RESULT_FAIL;
    }
    return PROBE_RESULT_OK;
}

/* Mode 1: Progressing In-Flight Destroy Blocks Until Release/Retirement ------------------------ */

static int test_destroy_progress_hold(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_async_handle_t h;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_ctx;
    litenpu_device_info_t info_now;
    uint8_t *in_host;
    uint8_t *out_host;
    probe_destroy_arg_t darg;
    pthread_t dthread;
    uint32_t snapshot;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info base");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = PROBE_TIMEOUT_MS;
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
                "create context");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_ctx) == LITENPU_OK, "info ctx");

    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &in_bo) == LITENPU_OK &&
                in_bo != NULL, "alloc in BO");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo) == LITENPU_OK &&
                out_bo != NULL, "alloc out BO");
    in_host = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    PROBE_CHECK(in_host != NULL && out_host != NULL, "BO host ptrs");
    probe_fill(in_host, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_ZERO);
    memcpy(in_host, variants[PROBE_ZERO].in, dims.in_bytes);
    probe_fill(out_host, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    PROBE_CHECK(probe_make_view(&in_v, &in_info, in_host, in_bo) == PROBE_RESULT_OK, "in view");
    PROBE_CHECK(probe_make_view(&out_v, &out_info, out_host, out_bo) == PROBE_RESULT_OK, "out view");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_ctx) == LITENPU_OK,
                "info ctx with caller BOs");

    probe_hold_core(&w, PROBE_CORE_ZERO, 1);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
                LITENPU_OK && h.handle_id != PROBE_U64_ZERO, "async submit");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "async pins BOs");
    PROBE_CHECK(in_bo->pin_count > PROBE_ZERO && out_bo->pin_count > PROBE_ZERO,
                "caller input/output BOs pinned");

    snapshot = probe_snapshot_held_reads(&w);
    memset(&darg, PROBE_ZERO, sizeof(darg));
    darg.ctx = ctx;
    darg.w = &w;
    PROBE_CHECK(pthread_create(&dthread, NULL, probe_destroy_worker, &darg) == 0,
                "create destroy thread");
    PROBE_CHECK(probe_wait_held_reads_at_least(&w, snapshot + PROBE_DESTROY_LOOP_THRESHOLD) ==
                PROBE_RESULT_OK, "destroy thread polls held core");
    pthread_mutex_lock(&w.mtx);
    {
        int destroy_done = darg.done;
        uint32_t free_while_held = w.free_while_held;
        pthread_mutex_unlock(&w.mtx);
        PROBE_CHECK(destroy_done == 0, "destroy must not return while fence pending");
        PROBE_CHECK(free_while_held == PROBE_ZERO, "destroy did not free while DMA held");
    }

    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "destroy keeps pins while pending");
    PROBE_CHECK(out_bo->pin_count > PROBE_ZERO, "out BO remains pinned");
    PROBE_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_ERR_BUSY, "out BO free BUSY while pending");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_ctx.mem_free_bytes,
                "workspace not freed while pending");
    PROBE_CHECK(probe_is_filled(out_host, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "output untouched while pending");

    probe_release_core(&w, PROBE_CORE_ZERO);
    PROBE_CHECK(pthread_join(dthread, NULL) == 0, "join destroy thread");
    ctx = NULL;
    PROBE_CHECK(darg.done == 1, "destroy completed after release");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "pins released after retirement");
    PROBE_CHECK(probe_bytes_equal(out_host, variants[PROBE_ZERO].exp,
                                  dims.out_bytes) == PROBE_RESULT_OK,
                "destroy completion output 0-ULP");
    PROBE_CHECK(litenpu_bo_free(dev, in_bo) == LITENPU_OK &&
                litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free caller BOs");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_model.mem_free_bytes,
                "workspace freed after retirement");

    litenpu_model_destroy(model);
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_base.mem_free_bytes,
                "model destroy frees model BOs");
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 2: Stalled Context Destroy Soft-Resets/Drains Before Release -------------------------- */

static int test_destroy_stalled_context(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_bo_t *out_bo = NULL;
    litenpu_tensor_view_t in_v;
    litenpu_tensor_view_t out_v;
    litenpu_async_handle_t h;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_now;
    litenpu_sched_stats_t sched_stats;
    uint8_t *out_host;
    uint32_t soft_resets;
    uint32_t bad_frees;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info base");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = PROBE_TIMEOUT_MS;
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
                "create context");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo) == LITENPU_OK &&
                out_bo != NULL, "alloc out BO");
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    PROBE_CHECK(out_host != NULL, "out BO host");
    probe_fill(out_host, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    PROBE_CHECK(probe_make_view(&in_v, &in_info, variants[PROBE_ZERO].in, NULL) == PROBE_RESULT_OK,
                "in view");
    PROBE_CHECK(probe_make_view(&out_v, &out_info, out_host, out_bo) == PROBE_RESULT_OK,
                "out view");

    probe_hold_core(&w, PROBE_CORE_ZERO, 0);
    memset(&h, PROBE_ZERO, sizeof(h));
    PROBE_CHECK(litenpu_context_run_async(ctx, &in_v, PROBE_ONE, &out_v, PROBE_ONE, &h) ==
                LITENPU_OK && h.handle_id != PROBE_U64_ZERO, "async submit");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "async pins BOs");

    litenpu_context_destroy(ctx);
    ctx = NULL;

    pthread_mutex_lock(&w.mtx);
    soft_resets = w.soft_resets;
    bad_frees = w.free_while_held;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(soft_resets >= PROBE_ONE, "stalled destroy soft-reset/drained core");
    PROBE_CHECK(bad_frees == PROBE_ZERO, "no free before reset/drain");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "pins released after reset");
    PROBE_CHECK(litenpu_get_sched_stats(dev, &sched_stats) == LITENPU_OK &&
                sched_stats.total_watchdog_resets >= PROBE_ONE,
                "watchdog/soft reset stats recorded");
    PROBE_CHECK(probe_is_filled(out_host, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "terminal error destroy leaves output untouched");
    PROBE_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free out BO after destroy");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_model.mem_free_bytes,
                "workspace freed after stalled destroy");

    litenpu_model_destroy(model);
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_base.mem_free_bytes,
                "model destroy frees BOs");
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 3: Direct Runner Destroy Uses Bounded Slices Despite Huge Timeout ---------------------- */

static int test_destroy_runner_long_timeout(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_bo_t *out_bo = NULL;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_now;
    uint8_t *out_host;
    uint32_t held_reads;
    uint32_t soft_resets;
    uint32_t bad_frees;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info base");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model");

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.timeout_ms = PROBE_LONG_TIMEOUT_MS;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    PROBE_CHECK(rc == LITENPU_OK && runner != NULL, "create runner");
    PROBE_CHECK(litenpu_runner_get_input_info(runner, PROBE_ZERO, &in_info) == LITENPU_OK &&
                litenpu_runner_get_output_info(runner, PROBE_ZERO, &out_info) == LITENPU_OK,
                "runner IO");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo) == LITENPU_OK &&
                out_bo != NULL, "alloc out BO");
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    PROBE_CHECK(out_host != NULL, "out host");
    probe_fill(out_host, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);

    memset(&rin, PROBE_ZERO, sizeof(rin));
    memset(&rout, PROBE_ZERO, sizeof(rout));
    rin.data = variants[PROBE_ZERO].in;
    rin.byte_size = dims.in_bytes;
    rout.data = out_host;
    rout.byte_size = dims.out_bytes;
    rout.bo_opt = out_bo;

    probe_hold_core(&w, PROBE_CORE_ZERO, 0);
    memset(&req, PROBE_ZERO, sizeof(req));
    rc = litenpu_runner_submit_async(runner, PROBE_ZERO, &rin, PROBE_ONE,
                                     &rout, PROBE_ONE, PROBE_ZERO, &req);
    PROBE_CHECK(rc == LITENPU_OK && req.active, "runner async submit");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO, "runner async pins");

    litenpu_runner_destroy(runner);
    runner = NULL;

    pthread_mutex_lock(&w.mtx);
    held_reads = w.held_reads;
    soft_resets = w.soft_resets;
    bad_frees = w.free_while_held;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(soft_resets >= PROBE_ONE, "runner destroy reset stalled core");
    PROBE_CHECK(bad_frees == PROBE_ZERO, "runner destroy no free while held");
    PROBE_CHECK(held_reads < PROBE_DESTROY_BOUNDED_READS,
                "destroy used bounded wait slices not full huge timeout");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "runner destroy releases pins");
    PROBE_CHECK(probe_is_filled(out_host, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "terminal error destroy leaves output untouched");
    PROBE_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free out BO");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_model.mem_free_bytes,
                "runner destroy frees workspace");

    litenpu_model_destroy(model);
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_base.mem_free_bytes,
                "model destroy frees BOs");
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 4: Timeout Keeps Pending/Pins; Terminal Error Reported Deterministically --------------- */

static int test_async_timeout_terminal_error(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_run_stats_t stats;
    litenpu_bo_t *out_bo = NULL;
    litenpu_device_info_t info_base;
    litenpu_device_info_t info_model;
    litenpu_device_info_t info_now;
    uint8_t *out_host;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "info base");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model");

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.timeout_ms = PROBE_TIMEOUT_MS;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    PROBE_CHECK(rc == LITENPU_OK && runner != NULL, "create runner");
    PROBE_CHECK(litenpu_runner_get_input_info(runner, PROBE_ZERO, &in_info) == LITENPU_OK &&
                litenpu_runner_get_output_info(runner, PROBE_ZERO, &out_info) == LITENPU_OK,
                "runner IO");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo) == LITENPU_OK &&
                out_bo != NULL, "alloc out BO");
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    PROBE_CHECK(out_host != NULL, "out host");
    probe_fill(out_host, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);

    memset(&rin, PROBE_ZERO, sizeof(rin));
    memset(&rout, PROBE_ZERO, sizeof(rout));
    rin.data = variants[PROBE_ZERO].in;
    rin.byte_size = dims.in_bytes;
    rout.data = out_host;
    rout.byte_size = dims.out_bytes;
    rout.bo_opt = out_bo;

    probe_hold_core(&w, PROBE_CORE_ZERO, 1);
    memset(&req, PROBE_ZERO, sizeof(req));
    rc = litenpu_runner_submit_async(runner, PROBE_ZERO, &rin, PROBE_ONE,
                                     &rout, PROBE_ONE, PROBE_ZERO, &req);
    PROBE_CHECK(rc == LITENPU_OK && req.active, "async submit");

    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_wait_async(runner, &req, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "wait timeout returns HAL_TIMEOUT");
    PROBE_CHECK(req.active, "timeout keeps req active");
    PROBE_CHECK(litenpu_runner_poll_async(runner, &req) == LITENPU_POLL_PENDING,
                "poll pending after timeout");
    PROBE_CHECK(probe_count_pinned_bos(dev) > PROBE_ZERO && out_bo->pin_count > PROBE_ZERO,
                "timeout keeps BO pins");
    PROBE_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_ERR_BUSY,
                "out BO free BUSY after timeout");

    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK, "device reset");
    rc = litenpu_runner_poll_async(runner, &req);
    PROBE_CHECK(rc == LITENPU_ERR_CORE_RESET, "poll reports CORE_RESET terminal error");
    rc = litenpu_runner_poll_async(runner, &req);
    PROBE_CHECK(rc == LITENPU_ERR_CORE_RESET, "repeated poll still reports terminal error");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_wait_async(runner, &req, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_CORE_RESET, "wait reports CORE_RESET terminal error");
    PROBE_CHECK(stats.logical_ops == PROBE_U64_ZERO, "failed wait leaves stats zero");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO,
                "terminal error releases BO pins");
    PROBE_CHECK(probe_is_filled(out_host, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "terminal error does not copy outputs");

    litenpu_runner_destroy(runner);
    runner = NULL;
    PROBE_CHECK(litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free out BO");
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_model.mem_free_bytes,
                "runner destroy frees workspace after terminal error");
    litenpu_model_destroy(model);
    PROBE_CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK &&
                info_now.mem_free_bytes == info_base.mem_free_bytes,
                "model destroy frees BOs");
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 5: DMA_COHERENT_IO Runner Batch/Async/Sync Behavior + 0-ULP ---------------------------- */

static int test_dma_coherent_runner(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_bo_t *in_bo = NULL;
    litenpu_bo_t *out_bo = NULL;
    uint8_t *in_host;
    uint8_t *out_host;
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_runner_async_t req;
    litenpu_run_stats_t stats;
    uint32_t non_total;
    uint32_t non_watch;
    uint32_t coh_total;
    uint32_t coh_watch;
    uint32_t f;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.timeout_ms = PROBE_WAIT_OK_TIMEOUT_MS;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    PROBE_CHECK(rc == LITENPU_OK && runner != NULL, "create runner");
    PROBE_CHECK(litenpu_runner_get_input_info(runner, PROBE_ZERO, &in_info) == LITENPU_OK &&
                litenpu_runner_get_output_info(runner, PROBE_ZERO, &out_info) == LITENPU_OK,
                "runner IO");

    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                (uint64_t)PROBE_BATCH_SIZE * PROBE_IN_STRIDE, &in_bo) == LITENPU_OK &&
                in_bo != NULL, "alloc in batch BO");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT,
                (uint64_t)PROBE_BATCH_SIZE * PROBE_OUT_STRIDE, &out_bo) == LITENPU_OK &&
                out_bo != NULL, "alloc out batch BO");
    in_host = (uint8_t *)litenpu_bo_host_ptr(in_bo);
    out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
    PROBE_CHECK(in_host != NULL && out_host != NULL, "batch BO host ptrs");
    probe_watch_set(&w, out_bo);

    /* batch BO: non-coherent syncs external out BO once per frame; coherent skips them. */
    probe_fill(in_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_IN_STRIDE, (uint8_t)PROBE_ZERO);
    for (f = PROBE_ZERO; f < PROBE_BATCH_SIZE; ++f) {
        memcpy(in_host + (size_t)f * (size_t)PROBE_IN_STRIDE,
               variants[f].in, dims.in_bytes);
    }
    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_batch_bo(runner, in_bo, PROBE_IN_STRIDE,
                                     out_bo, PROBE_OUT_STRIDE, PROBE_BATCH_SIZE,
                                     PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "run_batch_bo non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    non_total = w.sync_calls;
    non_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(non_watch == PROBE_BATCH_SIZE,
                "non-coherent batch syncs external out BO per frame");
    PROBE_CHECK(non_total > non_watch, "non-coherent batch also syncs internal workspace");
    for (f = PROBE_ZERO; f < PROBE_BATCH_SIZE; ++f) {
        const uint8_t *got = out_host + (size_t)f * (size_t)PROBE_OUT_STRIDE;
        PROBE_CHECK(probe_bytes_equal(got, variants[f].exp, dims.out_bytes) == PROBE_RESULT_OK,
                    "non-coherent batch frame 0-ULP");
        PROBE_CHECK(probe_is_filled(got + dims.out_bytes,
                                    (size_t)PROBE_OUT_STRIDE - dims.out_bytes,
                                    (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                    "non-coherent batch stride guard untouched");
    }

    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_batch_bo(runner, in_bo, PROBE_IN_STRIDE,
                                     out_bo, PROBE_OUT_STRIDE, PROBE_BATCH_SIZE,
                                     LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "run_batch_bo coherent OK");
    pthread_mutex_lock(&w.mtx);
    coh_total = w.sync_calls;
    coh_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(coh_watch == PROBE_ZERO, "coherent batch skips external out BO sync");
    PROBE_CHECK(coh_total > PROBE_ZERO, "coherent batch keeps internal workspace sync");
    PROBE_CHECK(coh_total + PROBE_BATCH_SIZE == non_total,
                "coherent batch removes exactly per-frame external syncs");
    for (f = PROBE_ZERO; f < PROBE_BATCH_SIZE; ++f) {
        const uint8_t *got = out_host + (size_t)f * (size_t)PROBE_OUT_STRIDE;
        PROBE_CHECK(probe_bytes_equal(got, variants[f].exp, dims.out_bytes) == PROBE_RESULT_OK,
                    "coherent batch frame 0-ULP");
        PROBE_CHECK(probe_is_filled(got + dims.out_bytes,
                                    (size_t)PROBE_OUT_STRIDE - dims.out_bytes,
                                    (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                    "coherent batch stride guard untouched");
    }

    /* Async path with external output BO: coherent skips output publish sync. */
    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    memset(&rin, PROBE_ZERO, sizeof(rin));
    memset(&rout, PROBE_ZERO, sizeof(rout));
    rin.data = in_host;
    rin.byte_size = dims.in_bytes;
    rin.bo_opt = in_bo;
    rout.data = out_host;
    rout.byte_size = dims.out_bytes;
    rout.bo_opt = out_bo;

    probe_sync_reset_counts(&w);
    memset(&req, PROBE_ZERO, sizeof(req));
    rc = litenpu_runner_submit_async(runner, PROBE_ZERO, &rin, PROBE_ONE,
                                     &rout, PROBE_ONE, PROBE_ZERO, &req);
    PROBE_CHECK(rc == LITENPU_OK && req.active && req.sync_direct_out,
                "non-coherent async submit");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_wait_async(runner, &req, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "non-coherent async wait OK");
    pthread_mutex_lock(&w.mtx);
    non_total = w.sync_calls;
    non_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(non_watch == PROBE_ONE, "non-coherent async syncs external out BO once");
    PROBE_CHECK(non_total > non_watch, "non-coherent async syncs internal workspace");
    PROBE_CHECK(probe_bytes_equal(out_host, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "non-coherent async 0-ULP");

    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&req, PROBE_ZERO, sizeof(req));
    rc = litenpu_runner_submit_async(runner, PROBE_ZERO, &rin, PROBE_ONE,
                                     &rout, PROBE_ONE,
                                     LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &req);
    PROBE_CHECK(rc == LITENPU_OK && req.active && !req.sync_direct_out,
                "coherent async submit");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_wait_async(runner, &req, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "coherent async wait OK");
    pthread_mutex_lock(&w.mtx);
    coh_total = w.sync_calls;
    coh_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(coh_watch == PROBE_ZERO, "coherent async skips external out BO sync");
    PROBE_CHECK(coh_total > PROBE_ZERO, "coherent async keeps internal workspace sync");
    PROBE_CHECK(coh_total + PROBE_TWO == non_total,
                "coherent async removes input boundary and output publish syncs");
    PROBE_CHECK(probe_bytes_equal(out_host, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "coherent async 0-ULP");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "async completion releases pins");

    /* Coherent async via poll/finish path too. */
    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&req, PROBE_ZERO, sizeof(req));
    rc = litenpu_runner_submit_async(runner, PROBE_ZERO, &rin, PROBE_ONE,
                                     &rout, PROBE_ONE,
                                     LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &req);
    PROBE_CHECK(rc == LITENPU_OK, "coherent poll async submit");
    rc = litenpu_runner_poll_async(runner, &req);
    PROBE_CHECK(rc == LITENPU_POLL_DONE, "coherent poll DONE");
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_finish_async(runner, &req, PROBE_U64_ZERO, PROBE_U64_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "coherent finish OK");
    pthread_mutex_lock(&w.mtx);
    coh_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(coh_watch == PROBE_ZERO, "coherent poll/finish skips external sync");
    PROBE_CHECK(probe_bytes_equal(out_host, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "coherent poll/finish 0-ULP");

    /* Synchronous runner_run_multi (no coherent flag) keeps default output BO sync. */
    memset(&rin, PROBE_ZERO, sizeof(rin));
    memset(&rout, PROBE_ZERO, sizeof(rout));
    rin.data = in_host;
    rin.byte_size = dims.in_bytes;
    rin.bo_opt = in_bo;
    rout.data = out_host;
    rout.byte_size = dims.out_bytes;
    rout.bo_opt = out_bo;
    probe_fill(out_host, (size_t)PROBE_BATCH_SIZE * (size_t)PROBE_OUT_STRIDE,
               (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_multi(runner, &rin, PROBE_ONE, &rout, PROBE_ONE, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "run_multi sync OK");
    pthread_mutex_lock(&w.mtx);
    non_watch = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(non_watch == PROBE_ONE, "run_multi keeps default output BO sync");
    PROBE_CHECK(probe_bytes_equal(out_host, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "run_multi 0-ULP");

    probe_watch_clear(&w);
    litenpu_runner_destroy(runner);
    runner = NULL;
    PROBE_CHECK(litenpu_bo_free(dev, in_bo) == LITENPU_OK &&
                litenpu_bo_free(dev, out_bo) == LITENPU_OK, "free batch BOs");
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 6: Context/Session Batch Coherent Flag Forwarding -------------------------------------- */

static int test_dma_coherent_context_session(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_bo_t *out_bo_a = NULL;
    litenpu_bo_t *out_bo_b = NULL;
    uint8_t *out_host_a;
    uint8_t *out_host_b;
    litenpu_tensor_view_t in_a;
    litenpu_tensor_view_t in_b;
    litenpu_tensor_view_t out_a;
    litenpu_tensor_view_t out_b;
    litenpu_tensor_view_t out_c;
    litenpu_tensor_view_t out_d;
    litenpu_batch_item_t items[PROBE_TWO];
    litenpu_run_stats_t stats;
    uint32_t watch_non;
    uint32_t watch_coh;
    uint32_t total_coh;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load variants");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = PROBE_WAIT_OK_TIMEOUT_MS;
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
                "create context");
    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    PROBE_CHECK(rc == LITENPU_OK && sess != NULL, "create session");

    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo_a) ==
                LITENPU_OK && out_bo_a != NULL, "alloc out BO A");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo_b) ==
                LITENPU_OK && out_bo_b != NULL, "alloc out BO B");
    out_host_a = (uint8_t *)litenpu_bo_host_ptr(out_bo_a);
    out_host_b = (uint8_t *)litenpu_bo_host_ptr(out_bo_b);
    PROBE_CHECK(out_host_a != NULL && out_host_b != NULL, "out BO hosts");
    probe_watch_set(&w, out_bo_a);

    PROBE_CHECK(probe_make_view(&in_a, &in_info, variants[PROBE_ZERO].in, NULL) == PROBE_RESULT_OK,
                "in_a view");
    PROBE_CHECK(probe_make_view(&in_b, &in_info, variants[PROBE_ONE].in, NULL) == PROBE_RESULT_OK,
                "in_b view");
    PROBE_CHECK(probe_make_view(&out_a, &out_info, out_host_a, out_bo_a) == PROBE_RESULT_OK,
                "out_a view");
    PROBE_CHECK(probe_make_view(&out_b, &out_info, out_host_b, NULL) == PROBE_RESULT_OK,
                "out_b view");
    PROBE_CHECK(probe_make_view(&out_c, &out_info, out_host_a, out_bo_a) == PROBE_RESULT_OK,
                "out_c view");
    PROBE_CHECK(probe_make_view(&out_d, &out_info, out_host_b, NULL) == PROBE_RESULT_OK,
                "out_d view");
    memset(items, PROBE_ZERO, sizeof(items));
    items[0].inputs = &in_a;
    items[0].num_in = PROBE_ONE;
    items[0].outputs = &out_a;
    items[0].num_out = PROBE_ONE;
    items[1].inputs = &in_b;
    items[1].num_in = PROBE_ONE;
    items[1].outputs = &out_b;
    items[1].num_out = PROBE_ONE;

    /* Context batch: non-coherent syncs external output BO, coherent does not. */
    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "context batch non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_non = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_non == PROBE_ONE,
                "context batch non-coherent forwards default output BO sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "context batch non-coherent 0-ULP");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run_batch(ctx, items, PROBE_TWO,
                                   LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "context batch coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_coh = w.sync_watch_calls;
    total_coh = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_coh == PROBE_ZERO,
                "context batch coherent flag forwarded to skip output BO sync");
    PROBE_CHECK(total_coh > PROBE_ZERO,
                "context batch coherent keeps internal workspace boundary sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "context batch coherent 0-ULP");

    /* Session batch sugar forwards the same flag. */
    items[0].outputs = &out_c;
    items[1].outputs = &out_d;
    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_session_run_batch(sess, items, PROBE_TWO, PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "session batch non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_non = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_non == PROBE_ONE,
                "session batch non-coherent forwards default output BO sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "session batch non-coherent 0-ULP");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_session_run_batch(sess, items, PROBE_TWO,
                                   LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "session batch coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_coh = w.sync_watch_calls;
    total_coh = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_coh == PROBE_ZERO,
                "session batch coherent flag forwarded to skip output BO sync");
    PROBE_CHECK(total_coh > PROBE_ZERO,
                "session batch coherent keeps internal workspace boundary sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "session batch coherent 0-ULP");

    probe_watch_clear(&w);
    litenpu_session_destroy(sess);
    litenpu_context_destroy(ctx);
    PROBE_CHECK(litenpu_bo_free(dev, out_bo_a) == LITENPU_OK &&
                litenpu_bo_free(dev, out_bo_b) == LITENPU_OK, "free output BOs");
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

/* Mode 7: Non-Pure Sync/Async Fallback Coherent Flag Forwarding ------------------------------ */

static int test_dma_coherent_non_pure_fallback(const char *fixdir)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    litenpu_model_t *model = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_session_t *sess = NULL;
    litenpu_io_info_t in_info;
    litenpu_io_info_t out_info;
    probe_dims_t dims;
    probe_variant_t variants[PROBE_NUM_VARIANTS];
    litenpu_bo_t *out_bo_a = NULL;
    litenpu_bo_t *out_bo_b = NULL;
    uint8_t *out_host_a;
    uint8_t *out_host_b;
    litenpu_tensor_view_t in_a;
    litenpu_tensor_view_t in_b;
    litenpu_tensor_view_t out_a;
    litenpu_tensor_view_t out_b;
    litenpu_tensor_view_t out_c;
    litenpu_tensor_view_t out_d;
    litenpu_batch_item_t items[PROBE_TWO];
    litenpu_runner_in_t rin;
    litenpu_runner_out_t rout;
    litenpu_run_stats_t stats;
    uint32_t watch_non;
    uint32_t watch_coh;
    uint32_t total_non;
    uint32_t total_coh;
    uint32_t total_after;
    int rc;

    memset(variants, PROBE_ZERO, sizeof(variants));
    rc = probe_open_wrap_dev(&dev, &w);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrap dev");
    rc = probe_load_model_fixture(dev, fixdir, &model);
    PROBE_CHECK(rc == LITENPU_OK && model != NULL, "load non-pure model");
    PROBE_CHECK(probe_model_io(model, &in_info, &out_info) == PROBE_RESULT_OK, "model IO");
    PROBE_CHECK(probe_get_dims(&in_info, &out_info, &dims) == PROBE_RESULT_OK, "dims");
    PROBE_CHECK(probe_load_variants(fixdir, variants, PROBE_NUM_VARIANTS,
                                    dims.in_bytes, dims.out_bytes) == PROBE_RESULT_OK,
                "load non-pure variants");

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.timeout_ms = PROBE_WAIT_OK_TIMEOUT_MS;
    rc = litenpu_runner_create_from_model(dev, model, &rcfg, &runner);
    PROBE_CHECK(rc == LITENPU_OK && runner != NULL, "create non-pure runner");
    PROBE_CHECK(!litenpu_runner_is_pure_hw_single_seg(runner),
                "non-pure plan must use sync/async fallback path");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.timeout_ms = PROBE_WAIT_OK_TIMEOUT_MS;
    PROBE_CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK && ctx != NULL,
                "create non-pure context");
    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    PROBE_CHECK(rc == LITENPU_OK && sess != NULL, "create non-pure session");

    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo_a) ==
                LITENPU_OK && out_bo_a != NULL, "alloc out BO A");
    PROBE_CHECK(litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, PROBE_BO_SIZE_BYTES, &out_bo_b) ==
                LITENPU_OK && out_bo_b != NULL, "alloc out BO B");
    out_host_a = (uint8_t *)litenpu_bo_host_ptr(out_bo_a);
    out_host_b = (uint8_t *)litenpu_bo_host_ptr(out_bo_b);
    PROBE_CHECK(out_host_a != NULL && out_host_b != NULL, "out BO hosts");
    probe_watch_set(&w, out_bo_a);

    PROBE_CHECK(probe_make_view(&in_a, &in_info, variants[PROBE_ZERO].in, NULL) == PROBE_RESULT_OK,
                "in_a view");
    PROBE_CHECK(probe_make_view(&in_b, &in_info, variants[PROBE_ONE].in, NULL) == PROBE_RESULT_OK,
                "in_b view");
    PROBE_CHECK(probe_make_view(&out_a, &out_info, out_host_a, out_bo_a) == PROBE_RESULT_OK,
                "out_a view");
    PROBE_CHECK(probe_make_view(&out_b, &out_info, out_host_b, NULL) == PROBE_RESULT_OK,
                "out_b view");
    PROBE_CHECK(probe_make_view(&out_c, &out_info, out_host_a, out_bo_a) == PROBE_RESULT_OK,
                "out_c view");
    PROBE_CHECK(probe_make_view(&out_d, &out_info, out_host_b, NULL) == PROBE_RESULT_OK,
                "out_d view");
    memset(items, PROBE_ZERO, sizeof(items));
    items[0].inputs = &in_a;
    items[0].num_in = PROBE_ONE;
    items[0].outputs = &out_a;
    items[0].num_out = PROBE_ONE;
    items[1].inputs = &in_b;
    items[1].num_in = PROBE_ONE;
    items[1].outputs = &out_b;
    items[1].num_out = PROBE_ONE;

    /* Context non-pure batch: sync/async fallback must honor coherent flag. */
    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run_batch(ctx, items, PROBE_TWO, PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "context non-pure batch non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_non = w.sync_watch_calls;
    total_non = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_non == PROBE_ONE,
                "non-pure non-coherent still syncs external output BO");
    PROBE_CHECK(total_non > watch_non,
                "non-pure non-coherent keeps internal workspace sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "context non-pure batch non-coherent 0-ULP");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_context_run_batch(ctx, items, PROBE_TWO,
                                   LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "context non-pure batch coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_coh = w.sync_watch_calls;
    total_coh = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_coh == PROBE_ZERO,
                "non-pure coherent fallback skips external output BO sync");
    PROBE_CHECK(total_coh > PROBE_ZERO,
                "non-pure coherent fallback keeps internal workspace sync");
    PROBE_CHECK(total_coh + PROBE_ONE == total_non,
                "non-pure coherent fallback removes exactly output publish sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "context non-pure batch coherent 0-ULP");

    /* Session non-pure batch sugar forwards the same coherent flag. */
    items[0].outputs = &out_c;
    items[1].outputs = &out_d;
    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_session_run_batch(sess, items, PROBE_TWO, PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "session non-pure batch non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_non = w.sync_watch_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_non == PROBE_ONE,
                "session non-pure non-coherent syncs external output BO");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "session non-pure batch non-coherent 0-ULP");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_fill(out_host_b, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_session_run_batch(sess, items, PROBE_TWO,
                                   LITENPU_BATCH_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "session non-pure batch coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_coh = w.sync_watch_calls;
    total_coh = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_coh == PROBE_ZERO,
                "session non-pure coherent fallback skips external output BO sync");
    PROBE_CHECK(total_coh > PROBE_ZERO,
                "session non-pure coherent fallback keeps internal workspace sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK &&
                probe_bytes_equal(out_host_b, variants[PROBE_ONE].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "session non-pure batch coherent 0-ULP");

    /* Direct runner sync API flags variant: coherent/default + deterministic rejects. */
    memset(&rin, PROBE_ZERO, sizeof(rin));
    memset(&rout, PROBE_ZERO, sizeof(rout));
    rin.data = variants[PROBE_ZERO].in;
    rin.byte_size = dims.in_bytes;
    rout.data = out_host_a;
    rout.byte_size = dims.out_bytes;
    rout.bo_opt = out_bo_a;

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(runner, &rin, PROBE_ONE, &rout, PROBE_ONE,
                                        PROBE_ZERO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "run_multi_flags non-coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_non = w.sync_watch_calls;
    total_non = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_non == PROBE_ONE, "run_multi_flags non-coherent syncs out BO");
    PROBE_CHECK(total_non > watch_non, "run_multi_flags non-coherent workspace syncs");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "run_multi_flags non-coherent 0-ULP");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(runner, &rin, PROBE_ONE, &rout, PROBE_ONE,
                                        LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &stats);
    PROBE_CHECK(rc == LITENPU_OK, "run_multi_flags coherent OK");
    pthread_mutex_lock(&w.mtx);
    watch_coh = w.sync_watch_calls;
    total_coh = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(watch_coh == PROBE_ZERO, "run_multi_flags coherent skips out BO sync");
    PROBE_CHECK(total_coh > PROBE_ZERO, "run_multi_flags coherent workspace syncs");
    PROBE_CHECK(total_coh + PROBE_ONE == total_non,
                "run_multi_flags coherent removes exactly out BO sync");
    PROBE_CHECK(probe_bytes_equal(out_host_a, variants[PROBE_ZERO].exp, dims.out_bytes) ==
                PROBE_RESULT_OK, "run_multi_flags coherent 0-ULP");
    PROBE_CHECK(probe_count_pinned_bos(dev) == PROBE_ZERO, "run_multi_flags pins released");

    probe_fill(out_host_a, PROBE_BO_SIZE_BYTES, (uint8_t)PROBE_OUT_SENTINEL);
    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(runner, &rin, PROBE_ONE, &rout, PROBE_ONE,
                                        LITENPU_BATCH_FLAG_SPREAD, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP, "run_multi_flags rejects SPREAD");
    pthread_mutex_lock(&w.mtx);
    total_after = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(total_after == PROBE_ZERO, "rejected SPREAD performs no sync");
    PROBE_CHECK(stats.logical_ops == PROBE_U64_ZERO, "rejected SPREAD stats zero");
    PROBE_CHECK(probe_is_filled(out_host_a, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "rejected SPREAD leaves output untouched");

    probe_sync_reset_counts(&w);
    memset(&stats, PROBE_ZERO, sizeof(stats));
    rc = litenpu_runner_run_multi_flags(runner, &rin, PROBE_ONE, &rout, PROBE_ONE,
                                        PROBE_ONE << 31, &stats);
    PROBE_CHECK(rc == LITENPU_ERR_INVALID_ARG, "run_multi_flags rejects unknown flags");
    pthread_mutex_lock(&w.mtx);
    total_after = w.sync_calls;
    pthread_mutex_unlock(&w.mtx);
    PROBE_CHECK(total_after == PROBE_ZERO, "rejected unknown flag performs no sync");
    PROBE_CHECK(probe_is_filled(out_host_a, PROBE_BO_SIZE_BYTES,
                                (uint8_t)PROBE_OUT_SENTINEL) == PROBE_RESULT_OK,
                "rejected unknown flag leaves output untouched");

    probe_watch_clear(&w);
    litenpu_runner_destroy(runner);
    runner = NULL;
    litenpu_session_destroy(sess);
    litenpu_context_destroy(ctx);
    PROBE_CHECK(litenpu_bo_free(dev, out_bo_a) == LITENPU_OK &&
                litenpu_bo_free(dev, out_bo_b) == LITENPU_OK, "free output BOs");
    litenpu_model_destroy(model);
    probe_close_wrap_dev(dev, &w);
    probe_free_variants(variants);
    return PROBE_RESULT_OK;
}

int main(int argc, char **argv)
{
    const char *mode;
    const char *fixdir;

    if (argc < 2 || argc > PROBE_ARG_COUNT) {
        fprintf(stderr, "Usage: %s <mode> [fixdir]\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    mode = argv[1];
    fixdir = (argc == PROBE_ARG_COUNT) ? argv[2] : ".";
    if (strcmp(mode, "destroy_progress_hold") == 0) {
        return test_destroy_progress_hold(fixdir);
    }
    if (strcmp(mode, "destroy_stalled_context") == 0) {
        return test_destroy_stalled_context(fixdir);
    }
    if (strcmp(mode, "destroy_runner_long_timeout") == 0) {
        return test_destroy_runner_long_timeout(fixdir);
    }
    if (strcmp(mode, "async_timeout_terminal_error") == 0) {
        return test_async_timeout_terminal_error(fixdir);
    }
    if (strcmp(mode, "dma_coherent_runner") == 0) {
        return test_dma_coherent_runner(fixdir);
    }
    if (strcmp(mode, "dma_coherent_context_session") == 0) {
        return test_dma_coherent_context_session(fixdir);
    }
    if (strcmp(mode, "dma_coherent_non_pure_fallback") == 0) {
        return test_dma_coherent_non_pure_fallback(fixdir);
    }
    fprintf(stderr, "Unknown mode: %s\n", mode);
    return PROBE_RESULT_FAIL;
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


def _compile_probe(cc: str, work_dir: Path, probe_src: Path) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest_path = _REPO_ROOT / "driver" / "sources.mk"

    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = (
        _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    all_srcs = [probe_src, *common_srcs, *backend_srcs]
    for src in all_srcs:
        if not src.is_file():
            raise AssertionError(f"required C source missing: {src}")

    obj_dir = work_dir / "objs_probe"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / "destroy_dma_probe"
    env = get_tool_env(include_vivado=False)
    base_flags = [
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
        std = "-std=gnu99" if is_backend else "-std=c99"
        cmd = [cc, std, *base_flags, "-c", str(src), "-o", str(obj)]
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
                    f"probe compile failed for {src.name}:\n"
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
            f"probe link failed:\nSTDOUT:\n{link_proc.stdout}\nSTDERR:\n{link_proc.stderr}"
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


def _build_layout_only_onnx() -> onnx.ModelProto:
    """GEMM followed by Flatten -> one COMPUTE_HW + COPY_STRIDED (non-pure)."""
    graph_builder = OnnxQDQGraphBuilder("layout_only_gemm_flatten", act_dtype=DType.INT8)
    rng = np.random.default_rng(5300)
    x = graph_builder.qdq("X", "in", 0.03, -6)
    y = graph_builder.linear(
        rng, x, "fc", 24, 12, in_scale=0.03, out_scale=0.045, out_zp=0,
        use_gemm_transb=True,
    )
    graph_builder.nodes.append(helper.make_node("Flatten", [y], ["Y"], axis=1, name="flat"))
    return graph_builder.finalize("X", (1, 24), "Y", (1, 12))


def _compile_fixture_dir(
    fixture_dir: Path,
    model: onnx.ModelProto,
    hw: HardwareConfig,
    seed_base: int,
) -> None:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    result = pb.compile_onnx_to_v6_package(model, hw_config=hw)
    (fixture_dir / "pkg.bin").write_bytes(result.pkg_bytes)
    emu = GoldenTileEmulator(result.pkg_bytes, hw_config=hw)
    for idx in range(_NUM_VARIANTS):
        rng = np.random.default_rng(seed_base + idx)
        raw = rng.integers(-128, 128, size=_INPUT_BYTES, dtype=np.int8).tobytes()
        arr = np.frombuffer(raw, dtype=np.int8).copy()
        out = np.asarray(emu.run(arr), dtype=np.uint8).reshape(-1).tobytes()
        if len(out) != _OUTPUT_BYTES:
            raise AssertionError(
                f"oracle output length {len(out)} != expected {_OUTPUT_BYTES}"
            )
        (fixture_dir / f"input_{idx}.bin").write_bytes(raw)
        (fixture_dir / f"expected_{idx}.bin").write_bytes(out)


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
    _compile_fixture_dir(fixture_dir, _build_micro_gemm_onnx(), hw, 5200)
    _compile_fixture_dir(fixture_dir / "nonpure", _build_layout_only_onnx(), hw, 5400)


class TestRunnerDestroyDmaCoherent(unittest.TestCase):
    """Focused B-07/B-10 runner destroy lifetime and coherent IO behavior suite."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.cc = _find_c_compiler()
        cls.probe_src = _WORK_DIR / "destroy_dma_probe.c"
        cls.probe_src.write_text(_PROBE_C, encoding="utf-8")
        _write_fixtures(_FIXTURE_DIR)
        cls.probe_bin = _compile_probe(cls.cc, _WORK_DIR, cls.probe_src)
        cls.env = get_tool_env(include_vivado=False)

    def _run_mode(self, mode: str, fixdir: Path | None = None) -> str:
        proc = subprocess.run(
            [str(self.probe_bin), mode, str(fixdir or _FIXTURE_DIR)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"probe mode '{mode}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        return proc.stdout

    def test_01_destroy_progressing_job_blocks_until_release_then_frees(self) -> None:
        self._run_mode("destroy_progress_hold")

    def test_02_destroy_stalled_context_resets_drains_before_release(self) -> None:
        self._run_mode("destroy_stalled_context")

    def test_03_runner_destroy_bounded_slices_with_long_timeout(self) -> None:
        self._run_mode("destroy_runner_long_timeout")

    def test_04_wait_timeout_keeps_pending_and_terminal_error_is_deterministic(self) -> None:
        self._run_mode("async_timeout_terminal_error")

    def test_05_dma_coherent_runner_batch_async_sync_skip_and_0ulp(self) -> None:
        self._run_mode("dma_coherent_runner")

    def test_06_dma_coherent_context_session_batch_forwarding_and_0ulp(self) -> None:
        self._run_mode("dma_coherent_context_session")

    def test_07_dma_coherent_non_pure_sync_async_fallback_and_runner_flags(self) -> None:
        self._run_mode("dma_coherent_non_pure_fallback", _FIXTURE_DIR / "nonpure")


if __name__ == "__main__":
    unittest.main()
