#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""In-flight BO pin lifecycle tests (direct BO API + scheduler integration).

Compiles a small C probe under ``build/refactor/P5/TEST_BO_PIN`` against the
minimal driver common/mock backend sources and verifies:

* BO pin/unpin/free ``LITENPU_ERR_BUSY`` semantics, subview root pin coupling,
  multiple pin counts, on-chip reset rejection, and pin/refcount negative cases;
* scheduler submit/completion pin release, submit-failure rollback, deferred
  cancellation with deterministic non-success retirement, in-flight cancel
  ``BUSY`` + timeout pin retention, core reset/device release cleanup, and
  close cleanup;
* a ``LITENPU_PROFILE_BAREMETAL=1`` compile/run static pool profile check.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_BO_PIN_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

#define PROBE_RESULT_OK   0
#define PROBE_RESULT_FAIL 1
#define PROBE_ARGC_WITH_CMD 2

#define PROBE_MOCK_URI       "mock://?cores=1&features=0xf&onchip_kb=64"
#define PROBE_MOCK_URI_2CORE "mock://?cores=2&features=0xf&onchip_kb=64"

#define PROBE_RING_ORDER       ((uint8_t)LITENPU_CMDQ_MIN_RING_ORDER)
#define PROBE_RING_SIZE        (1u << PROBE_RING_ORDER)
#define PROBE_RING_USABLE_SLOTS (PROBE_RING_SIZE - 1u)

#define PROBE_BO_SIZE_BYTES       4096u
#define PROBE_SUB_OFFSET_BYTES    64u
#define PROBE_SUB_SIZE_BYTES      1024u
#define PROBE_ONCHIP_KB           64u
#define PROBE_ONCHIP_SIZE_BYTES   1024u
#define PROBE_BYTES_PER_KB        1024ULL
#define PROBE_ONCHIP_TOTAL_BYTES  ((uint64_t)PROBE_ONCHIP_KB * PROBE_BYTES_PER_KB)
#define PROBE_IMPORTED_DEV_ADDR   0x50000000ULL
#define PROBE_IMPORTED_SIZE       2048u

#define PROBE_WAIT_MS       50u
#define PROBE_TIMEOUT_MS    5u
#define PROBE_FAKE_US_STEP  1000ULL
#define PROBE_PIN_SATURATED UINT32_MAX

#define PROBE_ZERO          0u
#define PROBE_ONE           1u
#define PROBE_TWO           2u
#define PROBE_CORE_ZERO     0u
#define PROBE_CORE_ONE      1u
#define PROBE_BAD_JOB_ID    999999ULL

#define PROBE_SMALL_JOB_SLOTS          1u
#define PROBE_JOB_SLOT_BYTES           48u
#define PROBE_BAREMETAL_MAX_DEVICES    1u
#define PROBE_BAREMETAL_BO_SLOTS       64u
#define PROBE_BAREMETAL_JOB_SLOTS      32u
#define PROBE_BAREMETAL_DEF_QUEUE_CAP  4u
#define PROBE_BAREMETAL_DEF_DESC_CAP   0u
#if defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ <= 4)
#define PROBE_BAREMETAL_POOL_BUDGET    16384u
#else
#define PROBE_BAREMETAL_POOL_BUDGET    18432u
#endif
#define PROBE_EPOCH_MANY_BOS           260u
#define PROBE_EPOCH_SMALL_BO_BYTES     64u
#define PROBE_EPOCH_IMPORT_HOST_BYTES  64u

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#define PROBE_PROFILE_NAME "baremetal"
#else
#define PROBE_PROFILE_NAME "default"
#endif

/* Wrapper Backend: Hold Core Progress to Exercise In-Flight States ----------------------------- */

typedef struct {
    void     *inner_bctx;
    uint64_t  fake_now_us;
    uint32_t  hold_mask;
    uint32_t  hold_rptr[LITENPU_MAX_CORES];
    uint32_t  hold_seq[LITENPU_MAX_CORES];
    uint32_t  held_wptr[LITENPU_MAX_CORES];
    uint8_t   has_held_wptr[LITENPU_MAX_CORES];
    uint32_t  prog_perf_mask;
    uint32_t  fake_perf[LITENPU_MAX_CORES];
    int       fail_next_alloc;
    uint32_t  alloc_calls;
    uint32_t  alloc_epoch_at_entry;
    uint64_t  alloc_used_at_entry;
} probe_wrap_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

/* BO Epoch Publication Hook Probe -------------------------------------------------------------- */

#define PROBE_EPOCH_MODE_NONE      0u
#define PROBE_EPOCH_MODE_ALLOC     1u
#define PROBE_EPOCH_MODE_ROLLBACK  2u
#define PROBE_EPOCH_MODE_SUBVIEW   3u
#define PROBE_EPOCH_MODE_IMPORT    4u
#define PROBE_EPOCH_MODE_FREE      5u
#define PROBE_EPOCH_MODE_RESET     6u
#define PROBE_EPOCH_MODE_CLOSE     7u

#define PROBE_MATCH_SIZE       (1u << 0)
#define PROBE_MATCH_SPACE      (1u << 1)
#define PROBE_MATCH_PARTITION  (1u << 2)
#define PROBE_MATCH_DEV_ADDR   (1u << 3)
#define PROBE_MATCH_SUBVIEW    (1u << 4)
#define PROBE_MATCH_IMPORTED   (1u << 5)
#define PROBE_MATCH_PARENT     (1u << 6)

typedef struct {
    uint32_t      mode;
    uint32_t      match_flags;
    uint32_t      expected_active;
    uint32_t      expected_ref_count;
    litenpu_bo_t *bo;
    litenpu_bo_t *root;
    litenpu_bo_t *match_parent;
    uint64_t      expected_used;
    uint64_t      expected_onchip;
    uint64_t      match_size;
    uint64_t      match_dev_addr;
    uint8_t       match_space;
    uint8_t       match_partition;
    uint8_t       check_used;
    uint8_t       check_onchip;
    uint8_t       check_active;
} probe_epoch_expect_t;

static litenpu_device_t     *g_epoch_dev = NULL;
static probe_epoch_expect_t  g_epoch_exp;
static uint32_t              g_epoch_bumps = 0u;
static int                   g_epoch_violation = 0;

static int probe_epoch_slot_valid(const litenpu_device_t *dev,
                                  const litenpu_bo_t *bo)
{
    return (bo->in_use != 0u &&
            bo->owner_dev == dev &&
            bo->generation != 0u &&
            bo->size_bytes != 0ULL &&
            bo->alloc_bytes != 0ULL &&
            bo->alloc_bytes >= bo->size_bytes &&
            bo->ref_count != 0u);
}

static int probe_epoch_slot_matches(const litenpu_bo_t *bo,
                                    const probe_epoch_expect_t *exp)
{
    if (exp->match_flags == 0u) {
        return 0;
    }
    if ((exp->match_flags & PROBE_MATCH_SIZE) != 0u &&
        bo->size_bytes != exp->match_size) return 0;
    if ((exp->match_flags & PROBE_MATCH_SPACE) != 0u &&
        bo->space_id != exp->match_space) return 0;
    if ((exp->match_flags & PROBE_MATCH_PARTITION) != 0u &&
        bo->partition != exp->match_partition) return 0;
    if ((exp->match_flags & PROBE_MATCH_DEV_ADDR) != 0u &&
        bo->dev_addr != exp->match_dev_addr) return 0;
    if ((exp->match_flags & PROBE_MATCH_SUBVIEW) != 0u &&
        bo->is_subview != 1u) return 0;
    if ((exp->match_flags & PROBE_MATCH_IMPORTED) != 0u &&
        bo->is_imported != 1u) return 0;
    if ((exp->match_flags & PROBE_MATCH_PARENT) != 0u &&
        bo->parent != exp->match_parent) return 0;
    return 1;
}

static void probe_epoch_scan(const litenpu_device_t *dev,
                             const probe_epoch_expect_t *exp,
                             uint32_t *active_out,
                             int *found_out,
                             int *bad_out)
{
    uint32_t active = 0u;
    int found = 0;
    int bad = 0;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            uint32_t i;
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use == 0u) continue;
                active += 1u;
                if (!probe_epoch_slot_valid(dev, bo)) bad = 1;
                if (probe_epoch_slot_matches(bo, exp)) found = 1;
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        uint32_t i;
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use == 0u) continue;
            active += 1u;
            if (!probe_epoch_slot_valid(dev, bo)) bad = 1;
            if (probe_epoch_slot_matches(bo, exp)) found = 1;
        }
    }
    if (active_out != NULL) *active_out = active;
    if (found_out != NULL) *found_out = found;
    if (bad_out != NULL) *bad_out = bad;
}

static uint32_t probe_active_bo_count(const litenpu_device_t *dev)
{
    probe_epoch_expect_t empty;
    uint32_t active = 0u;
    memset(&empty, 0, sizeof(empty));
    probe_epoch_scan(dev, &empty, &active, NULL, NULL);
    return active;
}

static void probe_epoch_bump_cb(litenpu_device_t *dev, uint32_t new_epoch)
{
    const probe_epoch_expect_t *exp = &g_epoch_exp;
    uint32_t active = 0u;
    int found = 0;
    int bad = 0;

    (void)new_epoch;
    g_epoch_bumps += 1u;
    if (dev == NULL || dev != g_epoch_dev) {
        g_epoch_violation = 1;
        return;
    }
    probe_epoch_scan(dev, exp, &active, &found, &bad);
    if (bad != 0) g_epoch_violation = 1;
    if (exp->check_active != 0u && active != exp->expected_active) {
        g_epoch_violation = 1;
    }
    if (exp->match_flags != 0u && found == 0) {
        g_epoch_violation = 1;
    }
    if (exp->check_used != 0u && dev->bo_used_bytes != exp->expected_used) {
        g_epoch_violation = 1;
    }
    if (exp->check_onchip != 0u &&
        dev->cores[0].onchip_bump_off != exp->expected_onchip) {
        g_epoch_violation = 1;
    }
    if (exp->root != NULL &&
        exp->root->ref_count != exp->expected_ref_count) {
        g_epoch_violation = 1;
    }
    switch (exp->mode) {
    case PROBE_EPOCH_MODE_ALLOC:
    case PROBE_EPOCH_MODE_ROLLBACK:
    case PROBE_EPOCH_MODE_SUBVIEW:
    case PROBE_EPOCH_MODE_IMPORT:
        break;
    case PROBE_EPOCH_MODE_FREE:
        if (exp->bo == NULL ||
            exp->bo->in_use != 0u ||
            exp->bo->owner_dev != NULL ||
            exp->bo->dev_addr != 0ULL ||
            exp->bo->host_ptr != NULL ||
            exp->bo->size_bytes != 0ULL ||
            exp->bo->ref_count != 0u ||
            exp->bo->generation == 0u) {
            g_epoch_violation = 1;
        }
        break;
    case PROBE_EPOCH_MODE_RESET:
    case PROBE_EPOCH_MODE_CLOSE:
        if (exp->bo != NULL && exp->bo->in_use != 0u) {
            g_epoch_violation = 1;
        }
        break;
    default:
        break;
    }
}

static void probe_epoch_arm(uint32_t mode)
{
    memset(&g_epoch_exp, 0, sizeof(g_epoch_exp));
    g_epoch_exp.mode = mode;
    g_epoch_bumps = 0u;
    g_epoch_violation = 0;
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
    if ((w->hold_mask & (1u << core_id)) != 0u) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            return w->hold_rptr[core_id];
        }
        if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            return w->hold_seq[core_id];
        }
        if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->prog_perf_mask & (1u << core_id)) != 0u) {
                w->fake_perf[core_id] += 1u;
            }
            return w->fake_perf[core_id];
        }
        if (reg_offset == LITENPU_REG_STATUS) {
            return LITENPU_STATUS_BUSY;
        }
        if (reg_offset == LITENPU_REG_CMDQ_STATUS) {
            return LITENPU_CMDQ_STATUS_BUSY;
        }
    }
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != 0u) ||
        (reg_offset == LITENPU_REG_CMDQ_CTRL && val != 0u)) {
        w->hold_mask      &= ~(1u << core_id);
        w->prog_perf_mask &= ~(1u << core_id);
        w->has_held_wptr[core_id] = 0u;
    }
    if ((w->hold_mask & (1u << core_id)) != 0u && reg_offset == LITENPU_REG_CMDQ_WPTR) {
        w->held_wptr[core_id]     = val;
        w->has_held_wptr[core_id] = 1u;
        return;
    }
    g_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int wrap_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                            litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    w->alloc_calls += 1u;
    w->alloc_epoch_at_entry = (g_epoch_dev != NULL)
        ? litenpu_dev_bo_epoch_load(g_epoch_dev) : 0u;
    w->alloc_used_at_entry = (g_epoch_dev != NULL)
        ? g_epoch_dev->bo_used_bytes : 0ULL;
    if (w->fail_next_alloc != 0) {
        w->fail_next_alloc = 0;
        return LITENPU_ERR_NO_MEM;
    }
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    g_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int wrap_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr,
                           uint64_t size, uint32_t dir)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t wrap_now_us(void *bctx)
{
    probe_wrap_t *w = (probe_wrap_t *)bctx;
    w->fake_now_us += PROBE_FAKE_US_STEP;
    return w->fake_now_us;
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

static void probe_wrap_hold_core(probe_wrap_t *w, uint32_t core_id, int progressing)
{
    w->hold_rptr[core_id] = g_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    w->hold_seq[core_id] = g_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    w->fake_perf[core_id] = g_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_PERF_CYCLES);
    w->has_held_wptr[core_id] = 0u;
    w->hold_mask |= (1u << core_id);
    if (progressing != 0) {
        w->prog_perf_mask |= (1u << core_id);
    } else {
        w->prog_perf_mask &= ~(1u << core_id);
    }
}

static int probe_open_mock(litenpu_device_t **dev_out, const char *uri)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_cfg_init_default(&cfg);
    return litenpu_open_uri(uri, &cfg, dev_out);
}

static void *probe_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *p = NULL;
    (void)user_ctx;
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if (posix_memalign(&p, align, size > 0u ? size : 1u) != 0) {
        return NULL;
    }
    return p;
}

static void probe_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static int probe_open_wrap_dev(
    litenpu_device_t **dev_out,
    probe_wrap_t      *w,
    void             **inner_out,
    const char        *uri,
    const litenpu_pool_cfg_t *pools_opt)
{
    litenpu_device_cfg_t cfg;
    int rc;

    memset(w, 0, sizeof(*w));
    *inner_out = NULL;
    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(uri, NULL, inner_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    w->inner_bctx = *inner_out;
    litenpu_device_cfg_init_default(&cfg);
    cfg.cmdq_ring_order = PROBE_RING_ORDER;
    if (pools_opt != NULL) {
        cfg.pools = *pools_opt;
    }
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(*inner_out);
        *inner_out = NULL;
    }
    return rc;
}

static int probe_open_wrap_dynamic_dev(
    litenpu_device_t **dev_out,
    probe_wrap_t      *w,
    void             **inner_out,
    const char        *uri)
{
    litenpu_device_cfg_t cfg;
    int rc;

    memset(w, 0, sizeof(*w));
    *inner_out = NULL;
    g_inner_ops = litenpu_backend_mock_ops();
    rc = g_inner_ops->open(uri, NULL, inner_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    w->inner_bctx = *inner_out;
    litenpu_device_cfg_init_default(&cfg);
    cfg.cmdq_ring_order = PROBE_RING_ORDER;
    cfg.platform_hooks.host_alloc = probe_host_alloc;
    cfg.platform_hooks.host_free = probe_host_free;
    cfg.platform_hooks.user_ctx = NULL;
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(*inner_out);
        *inner_out = NULL;
    }
    return rc;
}

static void probe_close_wrap_dev(litenpu_device_t *dev, void *inner_bctx)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (inner_bctx != NULL) {
        g_inner_ops->close(inner_bctx);
    }
}

static void probe_make_nop_desc(litenpu_hw_tile_desc_t *desc)
{
    litenpu_hw_desc_make_nop_fence(desc, false);
}

/* Direct BO Pin Lifecycle ---------------------------------------------------------------------- */

static int probe_test_direct(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *root = NULL;
    litenpu_bo_t *sub = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_bo_t *imp = NULL;
    litenpu_bo_t *oc = NULL;
    int rc;

    rc = probe_open_mock(&dev, PROBE_MOCK_URI);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open mock device for direct BO test");

    /* Single pin -> free BUSY -> unpin -> free OK, plus freed/NULL negatives. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &root);
    PROBE_CHECK(rc == LITENPU_OK && root != NULL, "alloc root BO");
    PROBE_CHECK(root->ref_count == PROBE_ONE && root->pin_count == PROBE_ZERO &&
                litenpu_bo_pin_count(root) == PROBE_ZERO, "initial BO counts");
    rc = litenpu_bo_pin(dev, root);
    PROBE_CHECK(rc == LITENPU_OK && root->pin_count == PROBE_ONE, "pin root");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY, "free pinned root BUSY");
    rc = litenpu_bo_unpin(dev, root);
    PROBE_CHECK(rc == LITENPU_OK && root->pin_count == PROBE_ZERO, "unpin root");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_OK, "free unpinned root OK");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_INVALID_ARG, "double free root INVALID_ARG");
    PROBE_CHECK(litenpu_bo_pin(dev, root) == LITENPU_ERR_INVALID_ARG, "pin freed root INVALID_ARG");
    PROBE_CHECK(litenpu_bo_unpin(dev, root) == LITENPU_ERR_INVALID_ARG, "unpin freed root INVALID_ARG");
    PROBE_CHECK(litenpu_bo_pin(dev, NULL) == LITENPU_ERR_NULL_PTR, "pin NULL BO");
    PROBE_CHECK(litenpu_bo_unpin(dev, NULL) == LITENPU_ERR_NULL_PTR, "unpin NULL BO");
    PROBE_CHECK(litenpu_bo_free(dev, NULL) == LITENPU_ERR_NULL_PTR, "free NULL BO");
    PROBE_CHECK(litenpu_bo_pin(NULL, NULL) == LITENPU_ERR_NULL_PTR, "pin NULL dev/BO");
    PROBE_CHECK(litenpu_bo_unpin(NULL, NULL) == LITENPU_ERR_NULL_PTR, "unpin NULL dev/BO");
    PROBE_CHECK(litenpu_bo_free(NULL, NULL) == LITENPU_ERR_NULL_PTR, "free NULL dev/BO");
    PROBE_CHECK(litenpu_bo_pin_count(NULL) == PROBE_ZERO, "pin_count NULL BO");

    /* Multiple pin counts block free until all unpins complete. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc multi-pin BO");
    PROBE_CHECK(litenpu_bo_pin(dev, bo) == LITENPU_OK, "pin multi BO #1");
    PROBE_CHECK(litenpu_bo_pin(dev, bo) == LITENPU_OK, "pin multi BO #2");
    PROBE_CHECK(bo->pin_count == PROBE_TWO, "multi pin count two");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY, "free multi-pinned BO BUSY");
    PROBE_CHECK(litenpu_bo_unpin(dev, bo) == LITENPU_OK && bo->pin_count == PROBE_ONE,
                "unpin multi BO #1");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY, "free still-pinned BO BUSY");
    PROBE_CHECK(litenpu_bo_unpin(dev, bo) == LITENPU_OK && bo->pin_count == PROBE_ZERO,
                "unpin multi BO #2");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free multi-pinned BO OK");

    /* Unpin at zero must not underflow; saturated pin count must reject pin cleanly. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc count-boundary BO");
    PROBE_CHECK(litenpu_bo_unpin(dev, bo) == LITENPU_OK && bo->pin_count == PROBE_ZERO,
                "unpin at zero stays zero");
    bo->pin_count = PROBE_PIN_SATURATED;
    PROBE_CHECK(litenpu_bo_pin(dev, bo) == LITENPU_ERR_POOL_EXHAUSTED,
                "pin saturated BO returns POOL_EXHAUSTED");
    PROBE_CHECK(bo->pin_count == PROBE_PIN_SATURATED, "saturated pin count unchanged");
    bo->pin_count = PROBE_ZERO;
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free boundary BO");

    /* Subview pin pins subview + root; free of either is BUSY until unpinned. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &root);
    PROBE_CHECK(rc == LITENPU_OK && root != NULL, "alloc subview root BO");
    rc = litenpu_bo_subview(dev, root, PROBE_SUB_OFFSET_BYTES, PROBE_SUB_SIZE_BYTES, &sub);
    PROBE_CHECK(rc == LITENPU_OK && sub != NULL, "create subview BO");
    PROBE_CHECK(root->ref_count == PROBE_TWO && sub->ref_count == PROBE_ONE &&
                sub->parent == root && sub->is_subview != 0u, "subview refcount/parent");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY,
                "free root with live subview BUSY");
    PROBE_CHECK(root->ref_count == PROBE_TWO, "root refcount unchanged after BUSY free");
    PROBE_CHECK(litenpu_bo_pin(dev, sub) == LITENPU_OK, "pin subview");
    PROBE_CHECK(sub->pin_count == PROBE_ONE && root->pin_count == PROBE_ONE,
                "subview pin pins subview and root");
    PROBE_CHECK(litenpu_bo_free(dev, sub) == LITENPU_ERR_BUSY, "free pinned subview BUSY");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY,
                "free root with pinned subview BUSY");
    PROBE_CHECK(root->ref_count == PROBE_TWO, "root refcount unchanged while pinned");
    PROBE_CHECK(litenpu_bo_pin(dev, sub) == LITENPU_OK, "pin subview #2");
    PROBE_CHECK(sub->pin_count == PROBE_TWO && root->pin_count == PROBE_TWO,
                "subview multiple pin counts");
    PROBE_CHECK(litenpu_bo_unpin(dev, sub) == LITENPU_OK, "unpin subview #1");
    PROBE_CHECK(sub->pin_count == PROBE_ONE && root->pin_count == PROBE_ONE,
                "subview/root pin count after first unpin");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY,
                "root still BUSY with one subview pin");
    PROBE_CHECK(litenpu_bo_unpin(dev, sub) == LITENPU_OK, "unpin subview #2");
    PROBE_CHECK(sub->pin_count == PROBE_ZERO && root->pin_count == PROBE_ZERO,
                "subview unpin clears both counters");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY,
                "free root with live subview after unpin BUSY");
    PROBE_CHECK(litenpu_bo_free(dev, sub) == LITENPU_OK, "free unpinned subview OK");
    PROBE_CHECK(root->ref_count == PROBE_ONE, "subview free decrements root refcount once");
    PROBE_CHECK(litenpu_bo_free(dev, sub) == LITENPU_ERR_INVALID_ARG,
                "double free subview INVALID_ARG");
    PROBE_CHECK(root->ref_count == PROBE_ONE, "double free subview keeps root refcount");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_OK, "free root after subview OK");

    /* Saturated root pin count rejects subview pin atomically. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &root);
    PROBE_CHECK(rc == LITENPU_OK && root != NULL, "alloc saturated-root BO");
    rc = litenpu_bo_subview(dev, root, PROBE_SUB_OFFSET_BYTES, PROBE_SUB_SIZE_BYTES, &sub);
    PROBE_CHECK(rc == LITENPU_OK && sub != NULL, "create saturated-root subview");
    root->pin_count = PROBE_PIN_SATURATED;
    PROBE_CHECK(litenpu_bo_pin(dev, sub) == LITENPU_ERR_POOL_EXHAUSTED,
                "subview pin with saturated root POOL_EXHAUSTED");
    PROBE_CHECK(sub->pin_count == PROBE_ZERO && root->pin_count == PROBE_PIN_SATURATED,
                "saturated root/subview pin counts unchanged");
    root->pin_count = PROBE_ZERO;
    PROBE_CHECK(litenpu_bo_free(dev, sub) == LITENPU_OK, "free saturated-root subview");
    PROBE_CHECK(litenpu_bo_free(dev, root) == LITENPU_OK, "free saturated-root root");

    /* Imported external BO follows the same pin/free pin rules. */
    rc = litenpu_bo_import_external(dev, LITENPU_BO_RAW, PROBE_IMPORTED_DEV_ADDR, NULL,
                                    PROBE_IMPORTED_SIZE, &imp);
    PROBE_CHECK(rc == LITENPU_OK && imp != NULL, "import external BO");
    PROBE_CHECK(litenpu_bo_pin(dev, imp) == LITENPU_OK && imp->pin_count == PROBE_ONE,
                "pin imported BO");
    PROBE_CHECK(litenpu_bo_free(dev, imp) == LITENPU_ERR_BUSY,
                "free pinned imported BO BUSY");
    PROBE_CHECK(litenpu_bo_unpin(dev, imp) == LITENPU_OK && imp->pin_count == PROBE_ZERO,
                "unpin imported BO");
    PROBE_CHECK(litenpu_bo_free(dev, imp) == LITENPU_OK, "free imported BO");

    /* On-chip BO pin blocks free and on-chip reset until unpinned. */
    rc = litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_ONCHIP_SIZE_BYTES, &oc);
    PROBE_CHECK(rc == LITENPU_OK && oc != NULL, "alloc onchip BO");
    PROBE_CHECK(litenpu_bo_pin(dev, oc) == LITENPU_OK && oc->pin_count == PROBE_ONE,
                "pin onchip BO");
    PROBE_CHECK(litenpu_bo_free(dev, oc) == LITENPU_ERR_BUSY, "free pinned onchip BO BUSY");
    PROBE_CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_ERR_BUSY,
                "onchip reset with pinned BO BUSY");
    PROBE_CHECK(litenpu_bo_unpin(dev, oc) == LITENPU_OK && oc->pin_count == PROBE_ZERO,
                "unpin onchip BO");
    PROBE_CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_OK,
                "onchip reset after unpin OK");
    PROBE_CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_TOTAL_BYTES,
                "onchip avail restored after reset");
    PROBE_CHECK(oc->in_use == 0u, "onchip reset invalidates BO metadata");

    litenpu_close(dev);
    printf("PASS direct\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: Completion Unpin ------------------------------------------------------ */

static int probe_test_sched_complete(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *bo_arena = NULL;
    litenpu_bo_t *bo_input = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    int rc;

    rc = probe_open_mock(&dev, PROBE_MOCK_URI);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open mock device for completion test");
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo_arena);
    PROBE_CHECK(rc == LITENPU_OK && bo_arena != NULL, "alloc arena BO");
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &bo_input);
    PROBE_CHECK(rc == LITENPU_OK && bo_input != NULL, "alloc input BO");

    litenpu_binding_init(&bt);
    PROBE_CHECK(bt.bo_refs[LITENPU_SPACE_ARENA] == NULL &&
                bt.bo_refs[LITENPU_SPACE_INPUT] == NULL, "binding_init clears BO refs");
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo_arena) == LITENPU_OK,
                "bind arena BO via binding_set_bo");
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_INPUT, bo_input) == LITENPU_OK,
                "bind input BO via binding_set_bo");
    PROBE_CHECK(bt.bo_refs[LITENPU_SPACE_ARENA] == bo_arena &&
                bt.bo_refs[LITENPU_SPACE_INPUT] == bo_input &&
                bt.base_addrs[LITENPU_SPACE_ARENA] == bo_arena->dev_addr &&
                bt.base_addrs[LITENPU_SPACE_INPUT] == bo_input->dev_addr,
                "binding table stores BO refs and addresses");
    PROBE_CHECK((bt.valid_mask & (uint8_t)(1u << (uint8_t)LITENPU_SPACE_ARENA)) != 0u &&
                (bt.valid_mask & (uint8_t)(1u << (uint8_t)LITENPU_SPACE_INPUT)) != 0u,
                "binding valid_mask records bound spaces");

    probe_make_nop_desc(&desc);
    litenpu_submit_opts_init_default(&opts);
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt, &opts, &fence);
    PROBE_CHECK(rc == LITENPU_OK, "submit bound job");
    PROBE_CHECK(bo_arena->pin_count == PROBE_ONE && bo_input->pin_count == PROBE_ONE,
                "submit pins both bound BOs");
    PROBE_CHECK(litenpu_bo_free(dev, bo_arena) == LITENPU_ERR_BUSY,
                "free in-flight arena BO BUSY");
    PROBE_CHECK(litenpu_bo_free(dev, bo_input) == LITENPU_ERR_BUSY,
                "free in-flight input BO BUSY");

    rc = litenpu_wait(dev, fence, PROBE_WAIT_MS);
    PROBE_CHECK(rc == LITENPU_OK, "wait completed job OK");
    PROBE_CHECK(bo_arena->pin_count == PROBE_ZERO && bo_input->pin_count == PROBE_ZERO,
                "completion releases BO pins");
    PROBE_CHECK(litenpu_bo_free(dev, bo_arena) == LITENPU_OK, "free arena BO after completion");
    PROBE_CHECK(litenpu_bo_free(dev, bo_input) == LITENPU_OK, "free input BO after completion");

    litenpu_close(dev);
    printf("PASS sched_complete\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: Submit Failure Rollback ----------------------------------------------- */

static int probe_test_sched_rollback(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_sched_job_slot_t slots[PROBE_SMALL_JOB_SLOTS];
    litenpu_pool_cfg_t pools;
    litenpu_bo_t *bo = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t filler_fence;
    litenpu_fence_t fail_fence;
    litenpu_device_stats_t stats;
    int rc;

    memset(&pools, 0, sizeof(pools));
    pools.job_slots = slots;
    pools.job_slot_cap = PROBE_SMALL_JOB_SLOTS;
    rc = probe_open_wrap_dev(&dev, &w, &inner, PROBE_MOCK_URI, &pools);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrapped device with small job pool");
    PROBE_CHECK(dev->job_slot_cap == PROBE_SMALL_JOB_SLOTS, "job slot pool injection applied");

    probe_wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    probe_make_nop_desc(&desc);
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, NULL, &opts, &filler_fence);
    PROBE_CHECK(rc == LITENPU_OK, "submit filler job to occupy sole job slot");

    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc rollback BO");
    litenpu_binding_init(&bt);
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
                "bind rollback BO");
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt, &opts, &fail_fence);
    PROBE_CHECK(rc == LITENPU_ERR_JOB_TABLE_FULL,
                "submit fails JOB_TABLE_FULL on exhausted job pool");
    PROBE_CHECK(bo->pin_count == PROBE_ZERO, "failed submit rolls back BO pin");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK,
                "failed submit leaves BO freeable");

    PROBE_CHECK(litenpu_get_device_stats(dev, &stats) == LITENPU_OK,
                "query device stats after failed submit");
    PROBE_CHECK(stats.submitted_jobs == (uint64_t)PROBE_ONE &&
                stats.active_jobs == PROBE_ONE &&
                stats.failed_jobs == (uint64_t)PROBE_ZERO,
                "failed submit leaves no partial job mutation");

    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK, "reset filler job");
    (void)filler_fence;
    probe_close_wrap_dev(dev, inner);
    printf("PASS sched_rollback\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: Deferred Cancel Releases Pins ----------------------------------------- */

static int probe_test_sched_deferred_cancel(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_submit_opts_t opts;
    litenpu_fence_t filler_fence;
    litenpu_fence_t target_fence;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    uint32_t i;
    int rc;

    rc = probe_open_wrap_dev(&dev, &w, &inner, PROBE_MOCK_URI, NULL);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrapped device for deferred cancel");
    probe_wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    probe_make_nop_desc(&desc);

    for (i = PROBE_ZERO; i < PROBE_RING_USABLE_SLOTS; ++i) {
        rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, NULL, &opts, &filler_fence);
        PROBE_CHECK(rc == LITENPU_OK, "fill command ring with held jobs");
    }
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].sw_wptr == PROBE_RING_USABLE_SLOTS,
                "ring filled to usable capacity");

    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc deferred-cancel BO");
    litenpu_binding_init(&bt);
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
                "bind deferred-cancel BO");
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt, &opts, &target_fence);
    PROBE_CHECK(rc == LITENPU_OK, "submit deferred target job");
    PROBE_CHECK(dev->deferred_job_count == PROBE_ONE, "deferred target queued");
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].queued_descs == PROBE_ONE,
                "deferred descriptor accounting");
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].sw_wptr == PROBE_RING_USABLE_SLOTS,
                "deferred target not emitted to ring");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "deferred target pins BO");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY,
                "free deferred-pinned BO BUSY");

    rc = litenpu_sched_cancel(dev, target_fence);
    PROBE_CHECK(rc == LITENPU_OK, "cancel queued deferred job OK");
    PROBE_CHECK(dev->deferred_job_count == PROBE_ZERO, "deferred queue entry removed");
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].queued_descs == PROBE_ZERO,
                "deferred descriptor accounting cleared");
    PROBE_CHECK(dev->cores[PROBE_CORE_ZERO].sw_wptr == PROBE_RING_USABLE_SLOTS,
                "cancel emits no descriptor");
    PROBE_CHECK(bo->pin_count == PROBE_ZERO, "cancel releases BO pin");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free BO after deferred cancel");

    PROBE_CHECK(litenpu_sched_cancel(dev, target_fence) == LITENPU_ERR_JOB_NOT_FOUND,
                "double cancel returns JOB_NOT_FOUND");
    PROBE_CHECK(litenpu_poll(dev, target_fence) == LITENPU_ERR_BUSY,
                "poll cancelled job returns BUSY");
    PROBE_CHECK(litenpu_wait(dev, target_fence, PROBE_WAIT_MS) == LITENPU_ERR_BUSY,
                "wait cancelled job returns BUSY");
    PROBE_CHECK(litenpu_sched_cancel(NULL, target_fence) == LITENPU_ERR_NULL_PTR,
                "cancel NULL device");
    {
        litenpu_fence_t bad = target_fence;
        bad.job_id = 0ULL;
        PROBE_CHECK(litenpu_sched_cancel(dev, bad) == LITENPU_ERR_INVALID_ARG,
                    "cancel job_id zero INVALID_ARG");
        bad = target_fence;
        bad.core_id = LITENPU_MAX_CORES;
        PROBE_CHECK(litenpu_sched_cancel(dev, bad) == LITENPU_ERR_INVALID_ARG,
                    "cancel bad core INVALID_ARG");
        bad = target_fence;
        bad.job_id = PROBE_BAD_JOB_ID;
        PROBE_CHECK(litenpu_sched_cancel(dev, bad) == LITENPU_ERR_JOB_NOT_FOUND,
                    "cancel unknown job JOB_NOT_FOUND");
    }

    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK, "reset filler jobs");
    (void)filler_fence;
    probe_close_wrap_dev(dev, inner);
    printf("PASS sched_deferred_cancel\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: In-Flight Cancel BUSY + Timeout Retains Pin --------------------------- */

static int probe_test_sched_inflight_timeout(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    litenpu_device_stats_t stats;
    int rc;

    rc = probe_open_wrap_dev(&dev, &w, &inner, PROBE_MOCK_URI, NULL);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrapped device for in-flight test");
    probe_wrap_hold_core(&w, PROBE_CORE_ZERO, 1);

    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc in-flight BO");
    litenpu_binding_init(&bt);
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
                "bind in-flight BO");
    probe_make_nop_desc(&desc);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt, &opts, &fence);
    PROBE_CHECK(rc == LITENPU_OK, "submit in-flight job");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "in-flight submit pins BO");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY,
                "free in-flight BO BUSY");

    PROBE_CHECK(litenpu_sched_cancel(dev, fence) == LITENPU_ERR_BUSY,
                "cancel in-flight job BUSY");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "in-flight cancel BUSY keeps pin");
    rc = litenpu_wait(dev, fence, PROBE_TIMEOUT_MS);
    PROBE_CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "wait timeout returns HAL_TIMEOUT");
    PROBE_CHECK(litenpu_get_device_stats(dev, &stats) == LITENPU_OK,
                "query stats after timeout");
    PROBE_CHECK(stats.watchdog_resets == PROBE_ZERO, "progressing timeout does not reset");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "timeout retains BO pin");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY,
                "free after timeout still BUSY");
    PROBE_CHECK(litenpu_sched_cancel(dev, fence) == LITENPU_ERR_BUSY,
                "cancel in-flight after timeout BUSY");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "cancel after timeout keeps pin");

    PROBE_CHECK(litenpu_device_reset(dev) == LITENPU_OK, "device reset cleanup");
    PROBE_CHECK(bo->pin_count == PROBE_ZERO, "device reset releases BO pin");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free BO after reset OK");
    PROBE_CHECK(litenpu_poll(dev, fence) == LITENPU_ERR_CORE_RESET,
                "reset-failed fence reports CORE_RESET");

    probe_close_wrap_dev(dev, inner);
    printf("PASS sched_inflight_timeout\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: Per-Core Reset Scope Releases Only Affected Pins ---------------------- */

static int probe_test_sched_core_reset(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_bo_t *bo0 = NULL;
    litenpu_bo_t *bo1 = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_binding_table_t bt0;
    litenpu_binding_table_t bt1;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence0;
    litenpu_fence_t fence1;
    int rc;

    rc = probe_open_wrap_dev(&dev, &w, &inner, PROBE_MOCK_URI_2CORE, NULL);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open 2-core wrapped device");
    PROBE_CHECK(litenpu_get_num_cores(dev) == PROBE_TWO, "two cores discovered");
    probe_wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    probe_wrap_hold_core(&w, PROBE_CORE_ONE, 1);

    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo0);
    PROBE_CHECK(rc == LITENPU_OK && bo0 != NULL, "alloc core0 BO");
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo1);
    PROBE_CHECK(rc == LITENPU_OK && bo1 != NULL, "alloc core1 BO");
    litenpu_binding_init(&bt0);
    litenpu_binding_init(&bt1);
    PROBE_CHECK(litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo0) == LITENPU_OK,
                "bind core0 BO");
    PROBE_CHECK(litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK,
                "bind core1 BO");
    probe_make_nop_desc(&desc);

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt0, &opts, &fence0);
    PROBE_CHECK(rc == LITENPU_OK, "submit core0 job");
    opts.preferred_core = PROBE_CORE_ONE;
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt1, &opts, &fence1);
    PROBE_CHECK(rc == LITENPU_OK, "submit core1 job");
    PROBE_CHECK(bo0->pin_count == PROBE_ONE && bo1->pin_count == PROBE_ONE,
                "both cores' jobs pin their BOs");

    PROBE_CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK,
                "soft reset core0");
    PROBE_CHECK(bo0->pin_count == PROBE_ZERO, "core0 reset releases core0 BO pin");
    PROBE_CHECK(bo1->pin_count == PROBE_ONE, "core1 BO pin survives core0 reset");
    PROBE_CHECK(litenpu_bo_free(dev, bo0) == LITENPU_OK, "free core0 BO after reset");
    PROBE_CHECK(litenpu_bo_free(dev, bo1) == LITENPU_ERR_BUSY,
                "core1 BO still pinned after core0 reset");
    PROBE_CHECK(litenpu_poll(dev, fence0) == LITENPU_ERR_CORE_RESET,
                "core0 fence reports CORE_RESET");
    PROBE_CHECK(litenpu_poll(dev, fence1) == LITENPU_POLL_PENDING,
                "core1 fence still pending");

    PROBE_CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ONE) == LITENPU_OK,
                "soft reset core1");
    PROBE_CHECK(bo1->pin_count == PROBE_ZERO, "core1 reset releases core1 BO pin");
    PROBE_CHECK(litenpu_bo_free(dev, bo1) == LITENPU_OK, "free core1 BO after reset");
    PROBE_CHECK(litenpu_poll(dev, fence1) == LITENPU_ERR_CORE_RESET,
                "core1 fence reports CORE_RESET");

    probe_close_wrap_dev(dev, inner);
    printf("PASS sched_core_reset\n");
    return PROBE_RESULT_OK;
}

/* Scheduler Integration: Device Close Cleanup Releases Pins ------------------------------------ */

static int probe_test_sched_close_cleanup(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_hw_tile_desc_t desc;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    int rc;

    rc = probe_open_wrap_dev(&dev, &w, &inner, PROBE_MOCK_URI, NULL);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open wrapped device for close cleanup");
    probe_wrap_hold_core(&w, PROBE_CORE_ZERO, 1);
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc close-cleanup BO");
    litenpu_binding_init(&bt);
    PROBE_CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
                "bind close-cleanup BO");
    probe_make_nop_desc(&desc);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORE_ZERO;
    rc = litenpu_submit_descs(dev, &desc, PROBE_ONE, &bt, &opts, &fence);
    PROBE_CHECK(rc == LITENPU_OK, "submit close-cleanup job");
    PROBE_CHECK(bo->pin_count == PROBE_ONE, "close-cleanup job pins BO");
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY,
                "free in-flight BO before close BUSY");

    litenpu_close(dev);
    PROBE_CHECK(bo->pin_count == PROBE_ZERO, "close cleanup releases pending BO pin");
    PROBE_CHECK(bo->in_use == 0u, "close cleanup releases BO slot");
    if (inner != NULL) {
        g_inner_ops->close(inner);
    }
    (void)fence;
    printf("PASS sched_close_cleanup\n");
    return PROBE_RESULT_OK;
}

/* BO Epoch Publication Ordering & Rollback ------------------------------------------------------ */

static int probe_test_bo_epoch(void)
{
    litenpu_device_t *dev = NULL;
    probe_wrap_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_bo_t *root = NULL;
    litenpu_bo_t *sub = NULL;
    litenpu_bo_t *imp = NULL;
    litenpu_bo_t *oc1 = NULL;
    litenpu_bo_t *oc2 = NULL;
    litenpu_bo_t *many[PROBE_EPOCH_MANY_BOS];
    uint8_t import_host[PROBE_EPOCH_IMPORT_HOST_BYTES];
    uint32_t epoch;
    uint32_t i;
    uint64_t root_alloc;
    uint64_t onchip_end1;
    uint64_t onchip_end2;
    int rc;

    memset(many, 0, sizeof(many));
    memset(import_host, 0, sizeof(import_host));
    rc = probe_open_wrap_dynamic_dev(&dev, &w, &inner, PROBE_MOCK_URI);
    PROBE_CHECK(rc == LITENPU_OK && dev != NULL, "open dynamic wrapped device for epoch test");
    PROBE_CHECK(dev->bo_chunks != NULL && dev->bo_pools_dynamic,
                "dynamic pointer-stable BO chunks active");
    PROBE_CHECK(dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL,
                "host alloc hooks active for dynamic chunks");
    g_epoch_dev = dev;
    litenpu_test_bo_epoch_hook = probe_epoch_bump_cb;
    litenpu_test_bo_epoch_snapshot_hook = NULL;

    /* Failed allocation: callback must run before any bump; rollback publishes after restoring. */
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_ROLLBACK);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = probe_active_bo_count(dev);
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = dev->bo_used_bytes;
    w.fail_next_alloc = 1;
    w.alloc_calls = 0u;
    w.alloc_epoch_at_entry = 0xFFFFFFFFu;
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_ERR_NO_MEM && bo == NULL, "injected mem_alloc64 failure");
    PROBE_CHECK(w.alloc_calls == 1u && w.alloc_epoch_at_entry == epoch,
                "failed allocation callback runs before publication bump");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "allocation failure publishes only after slot/bitmap rollback");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "allocation failure publishes one post-rollback bump");
    PROBE_CHECK(dev->bo_used_bytes == 0ULL && probe_active_bo_count(dev) == 0u,
                "allocation failure rollback leaves no active/accounted BO");

    /* Successful allocation: metadata + bo_used_bytes complete before the single bump. */
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_ALLOC);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 1u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = LITENPU_PAD64((uint64_t)PROBE_BO_SIZE_BYTES);
    g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE | PROBE_MATCH_PARTITION;
    g_epoch_exp.match_size = PROBE_BO_SIZE_BYTES;
    g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_INPUT;
    g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_INPUT;
    w.alloc_calls = 0u;
    w.alloc_epoch_at_entry = 0xFFFFFFFFu;
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &bo);
    PROBE_CHECK(rc == LITENPU_OK && bo != NULL, "alloc success BO");
    PROBE_CHECK(w.alloc_calls == 1u && w.alloc_epoch_at_entry == epoch,
                "successful allocation callback runs before publication bump");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "allocation publishes epoch after full metadata/accounting");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "successful allocation publishes one bump");
    PROBE_CHECK(bo->dev_addr != LITENPU_DEV_ADDR_INVALID && bo->host_ptr != NULL &&
                bo->size_bytes == PROBE_BO_SIZE_BYTES &&
                bo->alloc_bytes == LITENPU_PAD64((uint64_t)PROBE_BO_SIZE_BYTES) &&
                bo->space_id == (uint8_t)LITENPU_SPACE_INPUT &&
                bo->partition == (uint8_t)LITENPU_BO_INPUT &&
                bo->ref_count == 1u && bo->pin_count == 0u &&
                bo->owner_dev == dev && bo->in_use != 0u,
                "BO metadata fully initialized after allocation");

    /* BUSY/failure path without mutation must not bump; successful free publishes once. */
    PROBE_CHECK(litenpu_bo_pin(dev, bo) == LITENPU_OK, "pin BO before BUSY free");
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_NONE);
    PROBE_CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY,
                "free pinned BO returns BUSY");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch && g_epoch_bumps == 0u,
                "BUSY free performs no epoch bump");
    PROBE_CHECK(litenpu_bo_unpin(dev, bo) == LITENPU_OK, "unpin BO before free");
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = bo;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    rc = litenpu_bo_free(dev, bo);
    PROBE_CHECK(rc == LITENPU_OK, "free BO success");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "free publishes epoch after teardown/accounting");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "successful free publishes one bump");
    bo = NULL;

    /* Subview alloc/free ordering: root refcount and sub metadata precede publication. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, PROBE_BO_SIZE_BYTES, &root);
    PROBE_CHECK(rc == LITENPU_OK && root != NULL, "alloc subview root");
    root_alloc = root->alloc_bytes;
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_SUBVIEW);
    g_epoch_exp.root = root;
    g_epoch_exp.expected_ref_count = 2u;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 2u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = root_alloc;
    g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE |
                              PROBE_MATCH_PARTITION | PROBE_MATCH_DEV_ADDR |
                              PROBE_MATCH_SUBVIEW | PROBE_MATCH_PARENT;
    g_epoch_exp.match_size = PROBE_SUB_SIZE_BYTES;
    g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_INPUT;
    g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_INPUT;
    g_epoch_exp.match_dev_addr = root->dev_addr + PROBE_SUB_OFFSET_BYTES;
    g_epoch_exp.match_parent = root;
    rc = litenpu_bo_subview(dev, root, PROBE_SUB_OFFSET_BYTES, PROBE_SUB_SIZE_BYTES, &sub);
    PROBE_CHECK(rc == LITENPU_OK && sub != NULL, "subview alloc success");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "subview alloc publishes after root refcount/sub metadata");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "subview alloc publishes one bump");
    PROBE_CHECK(root->ref_count == 2u && sub->parent == root &&
                sub->dev_addr == root->dev_addr + PROBE_SUB_OFFSET_BYTES &&
                sub->size_bytes == PROBE_SUB_SIZE_BYTES && sub->is_subview != 0u,
                "subview metadata/refcount complete");

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = sub;
    g_epoch_exp.root = root;
    g_epoch_exp.expected_ref_count = 1u;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 1u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = root_alloc;
    rc = litenpu_bo_free(dev, sub);
    PROBE_CHECK(rc == LITENPU_OK, "subview free success");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "subview free publishes after root refcount decrement/slot clear");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "subview free publishes one bump");
    PROBE_CHECK(root->ref_count == 1u && sub->in_use == 0u,
                "subview free restores root refcount");
    sub = NULL;

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = root;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    rc = litenpu_bo_free(dev, root);
    PROBE_CHECK(rc == LITENPU_OK, "root free success");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "root free publishes after accounting/slot clear");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "root free publishes one bump");
    root = NULL;

    /* On-chip alloc/free ordering and F2 high-water rewind-before-bump. */
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_ALLOC);
    onchip_end1 = LITENPU_ALIGN_UP64(dev->cores[0].onchip_bump_off,
                                     (uint64_t)LITENPU_ALIGN_BYTES) +
                  LITENPU_PAD64((uint64_t)PROBE_ONCHIP_SIZE_BYTES);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 1u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    g_epoch_exp.check_onchip = 1u;
    g_epoch_exp.expected_onchip = onchip_end1;
    g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE | PROBE_MATCH_PARTITION;
    g_epoch_exp.match_size = PROBE_ONCHIP_SIZE_BYTES;
    g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_ONCHIP;
    g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_ONCHIP;
    rc = litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_ONCHIP_SIZE_BYTES, &oc1);
    PROBE_CHECK(rc == LITENPU_OK && oc1 != NULL, "onchip alloc #1");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "onchip alloc publishes after metadata/bump-offset update");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "onchip alloc #1 publishes one bump");
    PROBE_CHECK(dev->bo_used_bytes == 0ULL &&
                dev->cores[0].onchip_bump_off == onchip_end1,
                "onchip alloc accounts only bump pointer");

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_ALLOC);
    onchip_end2 = LITENPU_ALIGN_UP64(dev->cores[0].onchip_bump_off,
                                     (uint64_t)LITENPU_ALIGN_BYTES) +
                  LITENPU_PAD64((uint64_t)PROBE_ONCHIP_SIZE_BYTES);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 2u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    g_epoch_exp.check_onchip = 1u;
    g_epoch_exp.expected_onchip = onchip_end2;
    g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE | PROBE_MATCH_PARTITION;
    g_epoch_exp.match_size = PROBE_ONCHIP_SIZE_BYTES;
    g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_ONCHIP;
    g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_ONCHIP;
    rc = litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_ONCHIP_SIZE_BYTES, &oc2);
    PROBE_CHECK(rc == LITENPU_OK && oc2 != NULL, "onchip alloc #2");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "onchip alloc #2 publishes after metadata/bump-offset update");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "onchip alloc #2 publishes one bump");

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = oc1;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 1u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    g_epoch_exp.check_onchip = 1u;
    g_epoch_exp.expected_onchip = onchip_end2;
    rc = litenpu_bo_free(dev, oc1);
    PROBE_CHECK(rc == LITENPU_OK, "free non-high-water onchip BO");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "non-high-water onchip free publishes after teardown");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "non-high-water onchip free publishes one bump");
    PROBE_CHECK(dev->cores[0].onchip_bump_off == onchip_end2,
                "non-high-water free keeps bump pointer");
    oc1 = NULL;

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = oc2;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    g_epoch_exp.check_onchip = 1u;
    g_epoch_exp.expected_onchip = 0ULL;
    rc = litenpu_bo_free(dev, oc2);
    PROBE_CHECK(rc == LITENPU_OK, "free high-water onchip BO");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "high-water onchip free publishes after bump-pointer rewind");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "high-water onchip free publishes one bump");
    PROBE_CHECK(dev->cores[0].onchip_bump_off == 0ULL,
                "high-water onchip free rewinds bump pointer to zero");
    oc2 = NULL;

    /* Onchip reset BUSY no-change path and successful reset ordering. */
    rc = litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_ONCHIP_SIZE_BYTES, &oc1);
    PROBE_CHECK(rc == LITENPU_OK && oc1 != NULL, "onchip alloc for reset test");
    PROBE_CHECK(litenpu_bo_pin(dev, oc1) == LITENPU_OK, "pin onchip BO for reset BUSY");
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_NONE);
    PROBE_CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_ERR_BUSY,
                "onchip reset with pinned BO returns BUSY");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch && g_epoch_bumps == 0u,
                "BUSY onchip reset performs no epoch bump");
    PROBE_CHECK(litenpu_bo_unpin(dev, oc1) == LITENPU_OK, "unpin onchip BO for reset");
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_RESET);
    g_epoch_exp.bo = oc1;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    rc = litenpu_onchip_reset(dev, PROBE_CORE_ZERO);
    PROBE_CHECK(rc == LITENPU_OK, "onchip reset success");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "onchip reset publishes after clearing slots/bump pointer");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "onchip reset publishes one bump");
    PROBE_CHECK(dev->cores[0].onchip_bump_off == 0ULL && oc1->in_use == 0u,
                "onchip reset clears bump pointer and slot metadata");
    oc1 = NULL;

    /* External import ordering (including host_ptr/is_imported) and free. */
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_IMPORT);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 1u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE |
                              PROBE_MATCH_PARTITION | PROBE_MATCH_DEV_ADDR |
                              PROBE_MATCH_IMPORTED;
    g_epoch_exp.match_size = PROBE_IMPORTED_SIZE;
    g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_RAW;
    g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_RAW;
    g_epoch_exp.match_dev_addr = PROBE_IMPORTED_DEV_ADDR;
    rc = litenpu_bo_import_external(dev, LITENPU_BO_RAW, PROBE_IMPORTED_DEV_ADDR,
                                    import_host, PROBE_IMPORTED_SIZE, &imp);
    PROBE_CHECK(rc == LITENPU_OK && imp != NULL, "import external BO");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "import publishes after full BO metadata initialization");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "import publishes one bump");
    PROBE_CHECK(imp->dev_addr == PROBE_IMPORTED_DEV_ADDR &&
                imp->host_ptr == import_host &&
                imp->size_bytes == PROBE_IMPORTED_SIZE &&
                imp->alloc_bytes == PROBE_IMPORTED_SIZE &&
                imp->is_imported != 0u && imp->space_id == (uint8_t)LITENPU_SPACE_RAW &&
                imp->partition == (uint8_t)LITENPU_BO_RAW &&
                imp->ref_count == 1u && imp->in_use != 0u,
                "imported BO metadata complete");

    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
    g_epoch_exp.bo = imp;
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    rc = litenpu_bo_free(dev, imp);
    PROBE_CHECK(rc == LITENPU_OK, "free imported BO");
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "imported free publishes after teardown");
    PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                "imported free publishes one bump");
    imp = NULL;

    /* Dynamic chunk growth (> primary 256 slots) must publish after caller init too. */
    for (i = 0u; i < PROBE_EPOCH_MANY_BOS; ++i) {
        uint64_t expected_used = dev->bo_used_bytes +
            LITENPU_PAD64((uint64_t)PROBE_EPOCH_SMALL_BO_BYTES);
        epoch = litenpu_dev_bo_epoch_load(dev);
        probe_epoch_arm(PROBE_EPOCH_MODE_ALLOC);
        g_epoch_exp.check_active = 1u;
        g_epoch_exp.expected_active = i + 1u;
        g_epoch_exp.check_used = 1u;
        g_epoch_exp.expected_used = expected_used;
        g_epoch_exp.match_flags = PROBE_MATCH_SIZE | PROBE_MATCH_SPACE |
                                  PROBE_MATCH_PARTITION;
        g_epoch_exp.match_size = PROBE_EPOCH_SMALL_BO_BYTES;
        g_epoch_exp.match_space = (uint8_t)LITENPU_SPACE_INPUT;
        g_epoch_exp.match_partition = (uint8_t)LITENPU_BO_INPUT;
        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                              PROBE_EPOCH_SMALL_BO_BYTES, &many[i]);
        PROBE_CHECK(rc == LITENPU_OK && many[i] != NULL, "dynamic chunk BO alloc");
        PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                    "dynamic chunk alloc publishes after caller metadata/accounting");
        PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                    "dynamic chunk alloc publishes one bump");
    }
    PROBE_CHECK(dev->bo_chunks != NULL && dev->bo_chunks->next != NULL,
                "dynamic BO chunk growth path exercised");
    for (i = 0u; i < PROBE_EPOCH_MANY_BOS; ++i) {
        uint32_t idx = i;
        uint64_t expected_used = dev->bo_used_bytes -
            LITENPU_PAD64((uint64_t)PROBE_EPOCH_SMALL_BO_BYTES);
        epoch = litenpu_dev_bo_epoch_load(dev);
        probe_epoch_arm(PROBE_EPOCH_MODE_FREE);
        g_epoch_exp.bo = many[idx];
        g_epoch_exp.check_active = 1u;
        g_epoch_exp.expected_active = PROBE_EPOCH_MANY_BOS - (i + 1u);
        g_epoch_exp.check_used = 1u;
        g_epoch_exp.expected_used = expected_used;
        rc = litenpu_bo_free(dev, many[idx]);
        PROBE_CHECK(rc == LITENPU_OK, "dynamic chunk BO free");
        PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                    "dynamic chunk free publishes after teardown/accounting");
        PROBE_CHECK(litenpu_dev_bo_epoch_load(dev) == epoch + 1u,
                    "dynamic chunk free publishes one bump");
        many[idx] = NULL;
    }

    /* Close cleanup must publish after all remaining slots are cleared. */
    epoch = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm(PROBE_EPOCH_MODE_CLOSE);
    g_epoch_exp.check_active = 1u;
    g_epoch_exp.expected_active = 0u;
    g_epoch_exp.check_used = 1u;
    g_epoch_exp.expected_used = 0ULL;
    litenpu_close(dev);
    dev = NULL;
    PROBE_CHECK(g_epoch_bumps == 1u && g_epoch_violation == 0,
                "close publishes after clearing all BO slots");
    litenpu_test_bo_epoch_hook = NULL;
    g_epoch_dev = NULL;
    if (inner != NULL) {
        g_inner_ops->close(inner);
    }
    (void)epoch;
    printf("PASS bo_epoch\n");
    return PROBE_RESULT_OK;
}

/* Static Pool / Baremetal Profile Check -------------------------------------------------------- */

static int probe_test_static_check(void)
{
    size_t static_bytes = sizeof(struct litenpu_device) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_BO_SLOTS *
         sizeof(litenpu_bo_t)) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_JOB_SLOTS *
         sizeof(litenpu_sched_job_slot_t));

    PROBE_CHECK(sizeof(litenpu_sched_job_slot_t) == PROBE_JOB_SLOT_BYTES,
                "sched job slot size must remain 48 bytes");
#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
    PROBE_CHECK(LITENPU_DEFAULT_MAX_DEVICES == PROBE_BAREMETAL_MAX_DEVICES,
                "baremetal default max devices");
    PROBE_CHECK(LITENPU_DEFAULT_BO_SLOTS == PROBE_BAREMETAL_BO_SLOTS,
                "baremetal default BO slots");
    PROBE_CHECK(LITENPU_DEFAULT_JOB_SLOTS == PROBE_BAREMETAL_JOB_SLOTS,
                "baremetal default job slots");
    PROBE_CHECK(LITENPU_DEFERRED_QUEUE_CAP == PROBE_BAREMETAL_DEF_QUEUE_CAP,
                "baremetal deferred queue cap");
    PROBE_CHECK(LITENPU_DEFERRED_DESC_CAP == PROBE_BAREMETAL_DEF_DESC_CAP,
                "baremetal deferred desc cap");
    PROBE_CHECK(static_bytes <= PROBE_BAREMETAL_POOL_BUDGET,
                "baremetal static scheduler pools fit budget");
#endif
    printf("PASS static_check profile=%s job_slot_bytes=%zu bo_bytes=%zu "
           "device_bytes=%zu static_pool_bytes=%zu\n",
           PROBE_PROFILE_NAME,
           sizeof(litenpu_sched_job_slot_t),
           sizeof(litenpu_bo_t),
           sizeof(struct litenpu_device),
           static_bytes);
    return PROBE_RESULT_OK;
}

int main(int argc, char **argv)
{
    if (argc != PROBE_ARGC_WITH_CMD) {
        fprintf(stderr, "Usage: %s <test-name>\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    if (strcmp(argv[1], "direct") == 0) {
        return probe_test_direct();
    }
    if (strcmp(argv[1], "sched_complete") == 0) {
        return probe_test_sched_complete();
    }
    if (strcmp(argv[1], "sched_rollback") == 0) {
        return probe_test_sched_rollback();
    }
    if (strcmp(argv[1], "sched_deferred_cancel") == 0) {
        return probe_test_sched_deferred_cancel();
    }
    if (strcmp(argv[1], "sched_inflight_timeout") == 0) {
        return probe_test_sched_inflight_timeout();
    }
    if (strcmp(argv[1], "sched_core_reset") == 0) {
        return probe_test_sched_core_reset();
    }
    if (strcmp(argv[1], "sched_close_cleanup") == 0) {
        return probe_test_sched_close_cleanup();
    }
    if (strcmp(argv[1], "bo_epoch") == 0) {
        return probe_test_bo_epoch();
    }
    if (strcmp(argv[1], "static_check") == 0) {
        return probe_test_static_check();
    }
    fprintf(stderr, "Unknown test name: %s\n", argv[1]);
    return PROBE_RESULT_FAIL;
}
"""


def _require_c_compiler() -> str:
    """Return a host C compiler path or fail loudly (never skip silently)."""
    cc_env = os.environ.get("CC", "").strip()
    if cc_env:
        resolved = shutil.which(cc_env)
        if resolved is None and Path(cc_env).is_file():
            resolved = cc_env
    else:
        resolved = None
        for candidate in ("gcc", "cc", "clang"):
            resolved = shutil.which(candidate)
            if resolved is not None:
                break
    if not resolved:
        raise AssertionError(
            "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
            "(this suite must fail, not skip, without a compiler)"
        )
    return resolved


def _sanitizer_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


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


def _compile_probe(cc: str, work_dir: Path, bin_name: str, probe_src: Path,
                   extra_c_flags: list[str], sanitize: bool = True) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    manifest_path = _REPO_ROOT / "driver" / "sources.mk"

    # Minimal scheduler/BO probe sources come from the canonical manifest (no duplicate list).
    common_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_KERNEL_SHARED_SRCS")
    common_srcs.append(com_dir / "litenpu_pool.c")
    backend_srcs = _manifest_source_paths(manifest_path, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    all_srcs = [probe_src, *common_srcs, *backend_srcs]
    for src in all_srcs:
        if not src.is_file():
            raise AssertionError(f"required C source missing: {src}")

    obj_dir = work_dir / f"objs_{bin_name}"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_path = work_dir / bin_name
    sanitizer_flags = ["-fsanitize=address,undefined"] if sanitize else []

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent.resolve() == bak_dir.resolve()
        cmd = [
            cc,
            "-std=gnu99" if is_backend else "-std=c99",
            "-D_DEFAULT_SOURCE",
            "-D_POSIX_C_SOURCE=200809L",
            "-O1",
            "-g",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Werror",
            *sanitizer_flags,
            "-pthread",
            "-DLITENPU_TEST_BO_EPOCH_HOOKS",
            *extra_c_flags,
            f"-I{inc_dir}",
            f"-I{int_dir}",
            f"-I{com_dir}",
            f"-I{bak_dir}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return obj, proc

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"C probe compile failed for {src.name} (flags={extra_c_flags}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)

    link_cmd = [
        cc,
        *sanitizer_flags,
        "-pthread",
        *[str(o) for o in objs],
        "-lm",
        "-o",
        str(bin_path),
    ]
    link_proc = subprocess.run(
        link_cmd,
        cwd=str(_REPO_ROOT),
        env=_sanitizer_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if link_proc.returncode != 0:
        raise AssertionError(
            f"C probe link failed for {bin_name}:\n"
            f"STDOUT:\n{link_proc.stdout}\nSTDERR:\n{link_proc.stderr}"
        )
    return bin_path


class TestBoPinLifecycle(unittest.TestCase):
    """Phase 5 in-flight BO pin lifecycle verification (mock/host C probe)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = get_build_dir("refactor", "P5", "TEST_BO_PIN")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.cc = _require_c_compiler()
        cls.probe_src = cls.work_dir / "bo_pin_probe.c"
        cls.probe_src.write_text(_BO_PIN_PROBE_C, encoding="utf-8")
        cls.probe_bin = _compile_probe(
            cls.cc, cls.work_dir, "bo_pin_probe_default", cls.probe_src, []
        )
        cls.probe_bm_bin = _compile_probe(
            cls.cc, cls.work_dir, "bo_pin_probe_baremetal", cls.probe_src,
            ["-DLITENPU_PROFILE_BAREMETAL=1"], sanitize=False,
        )

    def _run_probe(self, bin_path: Path, test_name: str) -> str:
        proc = subprocess.run(
            [str(bin_path), test_name],
            cwd=str(_REPO_ROOT),
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"C probe '{test_name}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS {test_name}", proc.stdout)
        return proc.stdout

    def test_01_direct_bo_pin_lifecycle(self) -> None:
        self._run_probe(self.probe_bin, "direct")

    def test_02_sched_submit_completion_unpins_bound_bos(self) -> None:
        self._run_probe(self.probe_bin, "sched_complete")

    def test_03_sched_submit_failure_rollback_leaves_bo_freeable(self) -> None:
        self._run_probe(self.probe_bin, "sched_rollback")

    def test_04_sched_deferred_cancel_releases_pins_and_retires_busy(self) -> None:
        self._run_probe(self.probe_bin, "sched_deferred_cancel")

    def test_05_sched_inflight_cancel_busy_and_timeout_retains_pin(self) -> None:
        self._run_probe(self.probe_bin, "sched_inflight_timeout")

    def test_06_sched_core_reset_releases_only_affected_core_pins(self) -> None:
        self._run_probe(self.probe_bin, "sched_core_reset")

    def test_07_sched_device_close_cleanup_releases_pins(self) -> None:
        self._run_probe(self.probe_bin, "sched_close_cleanup")

    def test_08_baremetal_profile_static_pool_compile_and_direct_run(self) -> None:
        default_out = self._run_probe(self.probe_bin, "static_check")
        self.assertIn("profile=default", default_out)
        baremetal_out = self._run_probe(self.probe_bm_bin, "static_check")
        self.assertIn("profile=baremetal", baremetal_out)
        self._run_probe(self.probe_bm_bin, "direct")

    def test_09_bo_epoch_publication_order_and_rollback(self) -> None:
        self._run_probe(self.probe_bin, "bo_epoch")


if __name__ == "__main__":
    unittest.main()
