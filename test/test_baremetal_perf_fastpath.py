#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 8 host counter probes: whole-cache range-plan coalescing & baremetal timer fast path."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from litenpu.common import get_build_dir
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_BACKEND_SRC = Path(get_driver_backends_dir()) / "backend_baremetal.c"
_BO_SRC = Path(get_driver_common_dir()) / "litenpu_bo.c"
_RANGE_SYNC_SRC = Path(get_driver_common_dir()) / "litenpu_range_sync.c"

_GENERATED_MEM_H = """\
#ifndef __GENERATED_MEM_H
#define __GENERATED_MEM_H
#define MAIN_RAM_BASE 0x40000000UL
#define MAIN_RAM_SIZE 0x10000000UL
#endif
"""

_RANGE_DECLS = """\
void flush_cpu_dcache(void);
void clean_cpu_dcache_range(void *start_addr, size_t size);
void flush_cpu_dcache_range(void *start_addr, size_t size);
void invd_cpu_dcache_range(void *start_addr, size_t size);
#define HAS_CLEAN_CPU_DCACHE_RANGE 1
#define HAS_FLUSH_CPU_DCACHE_RANGE 1
#define HAS_INVD_CPU_DCACHE_RANGE 1
"""

_L2_FULL_DECLS = """\
void flush_l2_cache(void);
"""

_RANGE_PLAN_PROFILES = {
    "fallback_l2_off": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0\n",
        "system": "void flush_cpu_dcache(void);\n",
    },
    "fallback_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": "void flush_cpu_dcache(void);\n" + _L2_FULL_DECLS,
    },
    "range_l2_on": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 1\n#define CONFIG_L2_SIZE 0x2000\n",
        "system": _RANGE_DECLS + _L2_FULL_DECLS,
    },
    "nocache": {
        "soc": "#define CONFIG_CPU_HAS_DCACHE 0\n#define CONFIG_L2_SIZE 0\n",
        "system": "",
    },
}

_PLAN_PRE_H = """\
#ifndef __BM_PLAN_PRE_H
#define __BM_PLAN_PRE_H
void test_record_fence(void);
#endif
"""

_PLAN_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_baremetal.h"
#include "litenpu_range_sync.h"

static uint32_t g_flush_dcache;
static uint32_t g_clean_range;
static uint32_t g_flush_range;
static uint32_t g_invd_range;
static uint32_t g_l2_flush;
static uint32_t g_l2_range;
static uint32_t g_fence;

void flush_cpu_dcache(void) { g_flush_dcache += 1u; }
void clean_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_clean_range += 1u;
}
void flush_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_flush_range += 1u;
}
void invd_cpu_dcache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_invd_range += 1u;
}
void flush_l2_cache(void) { g_l2_flush += 1u; }
void flush_l2_cache_range(void *start_addr, size_t size)
{
    (void)start_addr;
    (void)size;
    g_l2_range += 1u;
}
void test_record_fence(void) { g_fence += 1u; }

/* Runtime linkage stubs referenced by `litenpu_range_sync.c`; the probe only
 * drives `plan_execute` on direct BOs and never reaches slot/model lookups, but
 * the stubs keep the object linkable without `driver/common/litenpu_runtime.c`. */
bool litenpu_rt_owner_is_model_owned(uint8_t owner_class)
{
    (void)owner_class;
    return false;
}
uint32_t litenpu_rt_model_slot_count(const litenpu_rt_model_t *rt)
{
    (void)rt;
    return 0u;
}
const litenpu_rt_slot_t *litenpu_rt_model_get_slot(const litenpu_rt_model_t *rt, uint32_t slot)
{
    (void)rt;
    (void)slot;
    return NULL;
}
litenpu_rt_model_t *litenpu_rt_workspace_get_model(const litenpu_rt_workspace_t *ws)
{
    (void)ws;
    return NULL;
}
litenpu_bo_t *litenpu_rt_slot_bo_ex(
    const litenpu_rt_model_t *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t slot,
    const litenpu_rt_slot_overrides_t *overrides)
{
    (void)model;
    (void)ws;
    (void)slot;
    (void)overrides;
    return NULL;
}
litenpu_bo_t *litenpu_rt_slot_bo_ex_checked(
    const litenpu_rt_model_t *model,
    const litenpu_rt_workspace_t *ws,
    uint32_t slot,
    const litenpu_rt_slot_overrides_t *overrides,
    bool ws_ok)
{
    (void)model;
    (void)ws;
    (void)slot;
    (void)overrides;
    (void)ws_ok;
    return NULL;
}

static void reset_counts(void)
{
    g_flush_dcache = g_clean_range = g_flush_range = g_invd_range = 0u;
    g_l2_flush = g_l2_range = g_fence = 0u;
}

int main(void)
{
    static uint8_t host_a[256];
    static uint8_t host_b[256];
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_device_t dev;
    litenpu_bo_t bo_a;
    litenpu_bo_t bo_b;
    litenpu_bo_t bo_null;
    litenpu_range_sync_plan_t plan;
    litenpu_range_sync_metrics_t metrics;
    uint32_t caps;
    int rc;

    if (ops == NULL || ops->mem_sync64 == NULL) {
        printf("FAIL ops\n");
        return 1;
    }
    caps = litenpu_drv_backend_sync_caps(ops);
    printf("CAPS %u\n", (unsigned)caps);

    memset(&dev, 0, sizeof(dev));
    dev.ops = (litenpu_backend_ops_t *)ops;
    memset(&bo_a, 0, sizeof(bo_a));
    memset(&bo_b, 0, sizeof(bo_b));
    memset(&bo_null, 0, sizeof(bo_null));
    bo_a.in_use = 1u;
    bo_a.space_id = (uint8_t)LITENPU_SPACE_ARENA;
    bo_a.dev_addr = 0x1000ULL;
    bo_a.host_ptr = host_a;
    bo_a.size_bytes = 256ULL;
    bo_a.owner_dev = &dev;
    bo_b.in_use = 1u;
    bo_b.space_id = (uint8_t)LITENPU_SPACE_ARENA;
    bo_b.dev_addr = 0x2000ULL;
    bo_b.host_ptr = host_b;
    bo_b.size_bytes = 256ULL;
    bo_b.owner_dev = &dev;
    /* Deliberately sorts between bo_a (0x1000) and bo_b (0x2000) so the
     * NULL-host range is the first carrier in the NULLTO/NULLFROM runs after
     * dev_addr ordering; pre-fix carrier selection would pick bo_null and skip
     * whole-cache maintenance for its host-backed peer. */
    bo_null.in_use = 1u;
    bo_null.space_id = (uint8_t)LITENPU_SPACE_ARENA;
    bo_null.dev_addr = 0x1800ULL;
    bo_null.host_ptr = NULL;
    bo_null.size_bytes = 256ULL;
    bo_null.owner_dev = &dev;

    litenpu_range_sync_plan_init(&plan, &dev, NULL, NULL);
    plan.ranges[0].bo = &bo_a;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;

    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("TO rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u clean=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.bo_sync_calls == 0ULL ||
        metrics.bytes_synced != 192ULL || metrics.range_count_after != 2ULL ||
        g_fence == 0u) {
        printf("FAIL TO\n");
        return 1;
    }

    /* Mixed directions must preserve two directional maintenance barriers. */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_a;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_FROM_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("BOTH rc=%d calls=%llu dcache=%u clean=%u invd=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_invd_range, (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || g_fence < 2u) {
        printf("FAIL BOTH\n");
        return 1;
    }

    /* Negative-host first range must not suppress whole-cache maintenance (TO_DEV). */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_null;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("NULLTO rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u clean=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.bytes_synced != 192ULL ||
        metrics.range_count_after != 2ULL || g_fence == 0u ||
        plan.count != 2u || plan.ranges[0].bo != &bo_null ||
        plan.ranges[1].bo != &bo_b) {
        printf("FAIL NULLTO\n");
        return 1;
    }

    /* Same for FROM_DEV direction with null-host first carrier. */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_null;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_FROM_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_b;
    plan.ranges[1].offset_bytes = 0ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_FROM_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("NULLFROM rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u invd=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_invd_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.bytes_synced != 192ULL ||
        metrics.range_count_after != 2ULL || g_fence == 0u ||
        plan.count != 2u || plan.ranges[0].bo != &bo_null ||
        plan.ranges[1].bo != &bo_b) {
        printf("FAIL NULLFROM\n");
        return 1;
    }

    /* Same-slot all-null-host run coalesces to one range, issues one fence, and skips cache maintenance. */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_null;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_null;
    plan.ranges[1].offset_bytes = 128ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot = 0u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("NULLONLY rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u clean=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.bytes_synced != 192ULL ||
        metrics.range_count_after != 1ULL || g_flush_dcache != 0u ||
        g_clean_range != 0u || g_l2_flush != 0u || g_fence == 0u) {
        printf("FAIL NULLONLY\n");
        return 1;
    }

    /* Cross-slot adjacent ranges on one NULL-host BO must not coalesce (Stage 2A non-aliasing). */
    litenpu_range_sync_plan_reset(&plan);
    plan.ranges[0].bo = &bo_null;
    plan.ranges[0].offset_bytes = 0ULL;
    plan.ranges[0].size_bytes = 128ULL;
    plan.ranges[0].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[0].slot = 0u;
    plan.ranges[1].bo = &bo_null;
    plan.ranges[1].offset_bytes = 128ULL;
    plan.ranges[1].size_bytes = 64ULL;
    plan.ranges[1].dir = (uint32_t)LITENPU_SYNC_TO_DEV;
    plan.ranges[1].slot = 1u;
    plan.range_count_before = 2ULL;
    plan.count = 2u;
    reset_counts();
    rc = litenpu_range_sync_plan_execute(&plan, &metrics);
    printf("NULLXSLOT rc=%d calls=%llu bytes=%llu ranges=%llu dcache=%u clean=%u l2=%u fence=%u\n",
           rc,
           (unsigned long long)metrics.bo_sync_calls,
           (unsigned long long)metrics.bytes_synced,
           (unsigned long long)metrics.range_count_after,
           (unsigned)g_flush_dcache, (unsigned)g_clean_range,
           (unsigned)g_l2_flush, (unsigned)g_fence);
    if (rc != LITENPU_OK || metrics.range_count_after != 2ULL ||
        metrics.bytes_synced != 192ULL || g_flush_dcache != 0u ||
        g_clean_range != 0u || g_l2_flush != 0u || g_fence == 0u) {
        printf("FAIL NULLXSLOT\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
"""

_TIMER_SOC_H = """\
#ifndef __GENERATED_SOC_H
#define __GENERATED_SOC_H
#define CONFIG_CLOCK_FREQUENCY 100000000u
#endif
"""

_TIMER_CSR_ACCESSORS = """\
#define CSR_ACCESSORS_DEFINED 1
static inline uint32_t csr_read_simple(unsigned long addr)
{
    (void)addr;
    return 0u;
}
static inline void csr_write_simple(uint32_t val, unsigned long addr)
{
    (void)val;
    (void)addr;
}
"""

_TIMER_CSR_H = """\
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H
#include <stdint.h>
#define CSR_LITENPU_BASE 0xf0008000UL
#define CSR_TIMER0_BASE 0xf0008800UL
uint32_t timer0_en_read(void);
void timer0_en_write(uint32_t v);
uint32_t timer0_reload_read(void);
void timer0_reload_write(uint32_t v);
void timer0_load_write(uint32_t v);
void timer0_update_value_write(uint32_t v);
uint32_t timer0_value_read(void);
""" + _TIMER_CSR_ACCESSORS + """\
#endif
"""

_SW_TIMER_CSR_H = """\
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H
#include <stdint.h>
#define CSR_LITENPU_BASE 0xf0008000UL
""" + _TIMER_CSR_ACCESSORS + """\
#endif
"""

_TIMER_SYSTEM_H = """\
#ifndef __SYSTEM_H
#define __SYSTEM_H
#include <stddef.h>
#endif
"""

_TIMER_PRE_H = """\
#ifndef __BM_TIMER_PRE_H
#define __BM_TIMER_PRE_H
void test_record_fence(void);
#endif
"""

_TIMER_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_baremetal.h"

static uint32_t g_en_reads;
static uint32_t g_en_writes;
static uint32_t g_reload_reads;
static uint32_t g_reload_writes;
static uint32_t g_load_writes;
static uint32_t g_update_writes;
static uint32_t g_value_reads;
static uint32_t g_down_value = 0xFFFFFFFFu;
static uint32_t g_fences;

void test_record_fence(void) { g_fences += 1u; }

uint32_t timer0_en_read(void) { g_en_reads += 1u; return 1u; }
void timer0_en_write(uint32_t v) { (void)v; g_en_writes += 1u; }
uint32_t timer0_reload_read(void) { g_reload_reads += 1u; return 0xFFFFFFFFu; }
void timer0_reload_write(uint32_t v) { (void)v; g_reload_writes += 1u; }
void timer0_load_write(uint32_t v) { (void)v; g_load_writes += 1u; }
void timer0_update_value_write(uint32_t v) { (void)v; g_update_writes += 1u; }
uint32_t timer0_value_read(void) { g_value_reads += 1u; return g_down_value; }

int main(void)
{
    static uint8_t arena[4096] __attribute__((aligned(64)));
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_baremetal_cfg_t cfg;
    void *bctx = NULL;
    uint64_t us1;
    uint64_t us2;
    int rc;

    memset(&cfg, 0, sizeof(cfg));
    cfg.arena_base = arena;
    cfg.arena_bytes = sizeof(arena);
    cfg.num_cores = 1u;
    cfg.csr_bases[0] = 0xf0008000UL;
    cfg.clock_hz = 100000000u;
    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_OK || bctx == NULL) {
        printf("FAIL open rc=%d\n", rc);
        return 1;
    }

    g_down_value = 0xFFFFFFFFu - 10000u;
    us1 = ops->now_us(bctx);
    if (g_en_reads != 0u || g_reload_reads != 0u ||
        g_en_writes != 2u || g_reload_writes != 1u || g_load_writes != 1u ||
        g_update_writes != 1u || g_value_reads != 1u) {
        printf("FAIL cfg counts en_r=%u rel_r=%u en_w=%u rel_w=%u load=%u upd=%u val=%u\n",
               (unsigned)g_en_reads, (unsigned)g_reload_reads,
               (unsigned)g_en_writes, (unsigned)g_reload_writes,
               (unsigned)g_load_writes, (unsigned)g_update_writes,
               (unsigned)g_value_reads);
        ops->close(bctx);
        return 1;
    }

    g_down_value = 0xFFFFFFFFu - 25000u;
    us2 = ops->now_us(bctx);
    if (g_en_reads != 0u || g_reload_reads != 0u ||
        g_en_writes != 2u || g_reload_writes != 1u || g_load_writes != 1u ||
        g_update_writes != 2u || g_value_reads != 2u) {
        printf("FAIL fast counts en_r=%u rel_r=%u en_w=%u rel_w=%u load=%u upd=%u val=%u\n",
               (unsigned)g_en_reads, (unsigned)g_reload_reads,
               (unsigned)g_en_writes, (unsigned)g_reload_writes,
               (unsigned)g_load_writes, (unsigned)g_update_writes,
               (unsigned)g_value_reads);
        ops->close(bctx);
        return 1;
    }
    printf("US %llu %llu\n", (unsigned long long)us1, (unsigned long long)us2);
    if (us1 != 100ULL || us2 != 250ULL || g_fences != 0u) {
        printf("FAIL us\n");
        ops->close(bctx);
        return 1;
    }

    /* IRQ notify/ack + zero-timeout fallback on the timer0 host shim. */
    {
        uint32_t ready = 0u;
        litenpu_bm_notify_irq(1u);
        rc = ops->wait_irq(bctx, 1u, &ready, 5u);
        if (rc != LITENPU_OK || ready != 1u) {
            printf("FAIL irq notify rc=%d ready=%u\n", rc, (unsigned)ready);
            ops->close(bctx);
            return 1;
        }
        ready = 0u;
        rc = ops->wait_irq(bctx, 1u, &ready, 0u);
        if (rc != LITENPU_ERR_HAL_TIMEOUT || ready != 0u) {
            printf("FAIL irq timeout rc=%d ready=%u\n", rc, (unsigned)ready);
            ops->close(bctx);
            return 1;
        }
    }
    ops->close(bctx);

    /* Reopen at 33 MHz: exercise fixed-point rounding, fractional accumulation,
     * config-once reset, and 32-bit counter wrap. */
    bctx = NULL;
    memset(&cfg, 0, sizeof(cfg));
    cfg.arena_base = arena;
    cfg.arena_bytes = sizeof(arena);
    cfg.num_cores = 1u;
    cfg.csr_bases[0] = 0xf0008000UL;
    cfg.clock_hz = 33000000u;
    g_en_reads = g_en_writes = g_reload_reads = g_reload_writes = 0u;
    g_load_writes = g_update_writes = g_value_reads = 0u;
    g_down_value = 0xFFFFFFFFu;
    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_OK || bctx == NULL) {
        printf("FAIL reopen 33MHz rc=%d\n", rc);
        return 1;
    }
    {
        uint32_t i;
        uint64_t prev = 0ULL;
        uint64_t last_us = 0ULL;
        for (i = 1u; i <= 1000u; ++i) {
            g_down_value = 0xFFFFFFFFu - i;
            last_us = ops->now_us(bctx);
            if (last_us < prev) {
                printf("FAIL monotonic i=%u\n", (unsigned)i);
                ops->close(bctx);
                return 1;
            }
            prev = last_us;
        }
        /* 1000 cycles @ 33 MHz = 30.303... us -> 30 with fraction retained. */
        if (last_us != 30ULL || g_update_writes != 1000u || g_value_reads != 1000u ||
            g_en_reads != 0u || g_en_writes != 2u || g_reload_writes != 1u ||
            g_load_writes != 1u) {
            printf("FAIL 33MHz accumulate us=%llu upd=%u val=%u en_w=%u\n",
                   (unsigned long long)last_us, (unsigned)g_update_writes,
                   (unsigned)g_value_reads, (unsigned)g_en_writes);
            ops->close(bctx);
            return 1;
        }
        /* Wrap: 0xFFFFFFF0 then 0x10 adds 32 cycles across the 32-bit boundary. */
        g_down_value = 0xFFFFFFFFu - 0xFFFFFFF0u;
        (void)ops->now_us(bctx);
        g_down_value = 0xFFFFFFFFu - 0x10u;
        last_us = ops->now_us(bctx);
        /* Total cycles = 1000 (loop) + future delta; recompute exact expectation
         * from the final timer count relative to zero. */
        {
            uint64_t total_cycles = (uint64_t)0xFFFFFFF0u + 0x20ULL;
            uint64_t exact = (total_cycles * 1000000ULL) / 33000000ULL;
            uint64_t diff = (last_us > exact) ? (last_us - exact) : (exact - last_us);
            if (diff > 2ULL || last_us <= 30ULL) {
                printf("FAIL 33MHz wrap us=%llu exact=%llu\n",
                       (unsigned long long)last_us, (unsigned long long)exact);
                ops->close(bctx);
                return 1;
            }
        }
    }
    ops->close(bctx);
    printf("PASS\n");
    return 0;
}
"""

_TIMEBASE_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_bm_timebase.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void)
{
    static const uint32_t hzs[] = {
        100000000u, 50000000u, 75000000u, 33000000u, 33333333u,
        125000000u, 12000000u, 1000000u, 100000u, 1000000000u,
        4294967295u, 1u, 10u, 0u
    };
    size_t i;
    litenpu_bm_timebase_t tb;

    memset(&tb, 0, sizeof(tb));
    litenpu_bm_timebase_init(&tb, 100000000u);
    CHECK(tb.us_mult > 0u && tb.us_mult <= 0xFFFFFFFFu && tb.us_shift <= 32u,
          "init mult bounds");
    CHECK(litenpu_bm_timebase_step(&tb, 10000u) == 100ULL, "100MHz 10000 cycles");
    CHECK(litenpu_bm_timebase_step(&tb, 25000u) == 250ULL, "100MHz 25000 cycles");

    memset(&tb, 0, sizeof(tb));
    litenpu_bm_timebase_init(&tb, 33000000u);
    {
        uint32_t n;
        uint64_t prev = 0ULL;
        for (n = 1u; n <= 1000u; ++n) {
            uint64_t v = litenpu_bm_timebase_step(&tb, n);
            CHECK(v >= prev, "33MHz monotonic");
            prev = v;
        }
        CHECK(prev == 30ULL, "33MHz 1000 one-cycle steps floor 30");
    }

    for (i = 0u; i < sizeof(hzs) / sizeof(hzs[0]); ++i) {
        uint32_t hz = hzs[i];
        uint32_t eff_hz = (hz != 0u) ? hz : 100000000u;
        uint64_t total_cycles = (uint64_t)0xFFFFFFF0u + 0x20ULL;
        uint64_t exact = (total_cycles * 1000000ULL) / (uint64_t)eff_hz;
        uint64_t got;
        uint64_t diff;

        litenpu_bm_timebase_reset(&tb);
        litenpu_bm_timebase_init(&tb, hz);
        CHECK(tb.us_mult > 0u && tb.us_mult <= 0xFFFFFFFFu && tb.us_shift <= 32u,
              "per-hz mult bounds");
        (void)litenpu_bm_timebase_step(&tb, 0xFFFFFFF0u);
        got = litenpu_bm_timebase_step(&tb, 0x10u);
        diff = (got > exact) ? (got - exact) : (exact - got);
        CHECK(diff <= 2ULL, "wrap conversion within 2us of exact floor");
    }

    CHECK(litenpu_bm_timebase_direct_us(1000u, 33000000u) == 30ULL,
          "direct 33MHz 1000 cycles");
    CHECK(litenpu_bm_timebase_direct_us(0xFFFFFFFFu, 100000000u) == 42949672ULL,
          "direct 100MHz max count");
    {
        uint32_t rem = 0u;
        uint64_t q = litenpu_bm_udivmod64_32(0x123456789ABCDEF0ULL, 100000000u, &rem);
        CHECK(q == 0x123456789ABCDEF0ULL / 100000000u &&
              rem == (uint32_t)(0x123456789ABCDEF0ULL % 100000000u),
              "udivmod64_32 large numerator");
    }
    printf("PASS\n");
    return 0;
}
"""

_SW_TIMER_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_baremetal.h"

int main(void)
{
    static uint8_t arena[4096] __attribute__((aligned(64)));
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    litenpu_baremetal_cfg_t cfg;
    void *bctx = NULL;
    uint32_t ready = 0u;
    uint64_t us1, us2;
    int rc;

    memset(&cfg, 0, sizeof(cfg));
    cfg.arena_base = arena;
    cfg.arena_bytes = sizeof(arena);
    cfg.num_cores = 1u;
    cfg.csr_bases[0] = 0xf0008000UL;
    cfg.clock_hz = 100000000u;
    rc = ops->open("baremetal://0", &cfg, &bctx);
    if (rc != LITENPU_OK || bctx == NULL) {
        printf("FAIL open rc=%d\n", rc);
        return 1;
    }
    us1 = ops->now_us(bctx);
    us2 = ops->now_us(bctx);
    if (us1 != 1ULL || us2 != 2ULL || ops->now_us(NULL) != 0ULL) {
        printf("FAIL sw_tick us1=%llu us2=%llu\n",
               (unsigned long long)us1, (unsigned long long)us2);
        ops->close(bctx);
        return 1;
    }
    litenpu_bm_notify_irq(1u);
    rc = ops->wait_irq(bctx, 1u, &ready, 5u);
    if (rc != LITENPU_OK || ready != 1u) {
        printf("FAIL sw irq notify rc=%d ready=%u\n", rc, (unsigned)ready);
        ops->close(bctx);
        return 1;
    }
    ready = 0xFFFFFFFFu;
    rc = ops->wait_irq(bctx, 1u, &ready, 1u);
    if (rc != LITENPU_ERR_HAL_TIMEOUT || ready != 0u) {
        printf("FAIL sw irq timeout rc=%d ready=%u\n", rc, (unsigned)ready);
        ops->close(bctx);
        return 1;
    }
    ops->close(bctx);
    printf("PASS\n");
    return 0;
}
"""


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        return shutil.which(cc) or cc
    found = shutil.which("gcc")
    if found is None:
        raise AssertionError("host gcc is required (no silent skip)")
    return found


class TestBaremetalPerfFastpath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base = get_build_dir("test_baremetal_perf_fastpath")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(base), prefix="run_")
        cls._root = Path(cls._tmp.name)
        cls._cc = _find_cc()
        cls._inc = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _run_plan_profile(self, name: str, profile: dict) -> tuple[int, dict[str, list[str]]]:
        root = self._root / f"plan_{name}"
        shim = root / "shim"
        gen = shim / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "soc.h").write_text(profile["soc"], encoding="utf-8")
        (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (gen / "csr.h").write_text(
            "#ifndef __GENERATED_CSR_H\n#define __GENERATED_CSR_H\n"
            "#include <stdint.h>\n#define CSR_LITENPU_BASE 0xf0008000UL\n#endif\n",
            encoding="utf-8",
        )
        (shim / "system.h").write_text(
            "#ifndef __SYSTEM_H\n#define __SYSTEM_H\n#include <stddef.h>\n"
            + profile["system"]
            + "#endif\n",
            encoding="utf-8",
        )
        pre = shim / "pre.h"
        pre.write_text(_PLAN_PRE_H, encoding="utf-8")
        probe = root / "probe.c"
        probe.write_text(_PLAN_PROBE_C, encoding="utf-8")
        objs = []
        jobs = [
            (
                _BACKEND_SRC,
                root / "backend.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    f"-include{pre}",
                    "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()",
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                _BO_SRC,
                root / "bo.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                _RANGE_SYNC_SRC,
                root / "range_sync.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
            (
                probe,
                root / "probe.o",
                [
                    "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-ffunction-sections", "-fdata-sections",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    f"-I{shim}", *self._inc,
                    "-fsanitize=address,undefined",
                ],
            ),
        ]
        for src, obj, flags in jobs:
            proc = subprocess.run(
                [self._cc, *flags, "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            self.assertEqual(
                proc.returncode, 0,
                f"compile failed {src.name} ({name}):\n{proc.stdout}\n{proc.stderr}",
            )
            objs.append(str(obj))
        binary = root / "probe"
        link = subprocess.run(
            [
                self._cc, "-fsanitize=address,undefined",
                "-Wl,--gc-sections", *objs, "-o", str(binary),
            ],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(
            link.returncode, 0,
            f"link failed ({name}):\n{link.stdout}\n{link.stderr}",
        )
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        run = subprocess.run(
            [str(binary)], env=env, capture_output=True, text=True,
            timeout=20, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"probe failed ({name}):\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS", run.stdout)
        parsed: dict[str, list[str]] = {}
        for line in run.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue
            parsed[parts[0]] = parts[1:]
        return int(parsed["CAPS"][0]), parsed

    def test_range_plan_whole_cache_coalescing_matrix(self) -> None:
        caps, lines = self._run_plan_profile("fallback_l2_off", _RANGE_PLAN_PROFILES["fallback_l2_off"])
        self.assertEqual(caps, 0x3)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["rc"], "0")
        self.assertEqual(to["calls"], "1")
        self.assertEqual(to["bytes"], "192")
        self.assertEqual(to["ranges"], "2")
        self.assertEqual(to["dcache"], "1")
        self.assertEqual(to["l2"], "0")
        self.assertEqual(to["fence"], "1")
        both = dict(x.split("=", 1) for x in lines["BOTH"])
        self.assertEqual(both["calls"], "2")
        self.assertEqual(both["dcache"], "2")
        self.assertEqual(both["fence"], "2")
        null_to = dict(x.split("=", 1) for x in lines["NULLTO"])
        self.assertEqual(null_to["calls"], "1")
        self.assertEqual(null_to["bytes"], "192")
        self.assertEqual(null_to["dcache"], "1")
        self.assertEqual(null_to["l2"], "0")
        self.assertEqual(null_to["fence"], "1")
        null_from = dict(x.split("=", 1) for x in lines["NULLFROM"])
        self.assertEqual(null_from["calls"], "1")
        self.assertEqual(null_from["bytes"], "192")
        self.assertEqual(null_from["dcache"], "1")
        self.assertEqual(null_from["invd"], "0")
        self.assertEqual(null_from["l2"], "0")
        self.assertEqual(null_from["fence"], "1")
        null_only = dict(x.split("=", 1) for x in lines["NULLONLY"])
        self.assertEqual(null_only["calls"], "1")
        self.assertEqual(null_only["bytes"], "192")
        self.assertEqual(null_only["ranges"], "1")
        self.assertEqual(null_only["dcache"], "0")
        self.assertEqual(null_only["l2"], "0")
        self.assertEqual(null_only["fence"], "1")

        caps, lines = self._run_plan_profile("fallback_l2_on", _RANGE_PLAN_PROFILES["fallback_l2_on"])
        self.assertEqual(caps, 0x3)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["calls"], "1")
        self.assertEqual(to["dcache"], "1")
        self.assertEqual(to["l2"], "1")
        self.assertEqual(to["fence"], "1")
        both = dict(x.split("=", 1) for x in lines["BOTH"])
        self.assertEqual(both["calls"], "2")
        self.assertEqual(both["dcache"], "2")
        self.assertEqual(both["l2"], "2")
        self.assertEqual(both["fence"], "2")

        # Null-host leading range must not suppress maintenance for host-backed peer
        # ranges in whole-cache fallback profiles.
        null_to = dict(x.split("=", 1) for x in lines["NULLTO"])
        self.assertEqual(null_to["calls"], "1")
        self.assertEqual(null_to["bytes"], "192")
        self.assertEqual(null_to["ranges"], "2")
        self.assertEqual(null_to["dcache"], "1")
        self.assertEqual(null_to["l2"], "1")
        self.assertEqual(null_to["fence"], "1")
        null_from = dict(x.split("=", 1) for x in lines["NULLFROM"])
        self.assertEqual(null_from["calls"], "1")
        self.assertEqual(null_from["bytes"], "192")
        self.assertEqual(null_from["ranges"], "2")
        self.assertEqual(null_from["dcache"], "1")
        self.assertEqual(null_from["l2"], "1")
        self.assertEqual(null_from["fence"], "1")
        null_only = dict(x.split("=", 1) for x in lines["NULLONLY"])
        self.assertEqual(null_only["calls"], "1")
        self.assertEqual(null_only["bytes"], "192")
        self.assertEqual(null_only["ranges"], "1")
        self.assertEqual(null_only["dcache"], "0")
        self.assertEqual(null_only["l2"], "0")
        self.assertEqual(null_only["fence"], "1")

        caps, lines = self._run_plan_profile("range_l2_on", _RANGE_PLAN_PROFILES["range_l2_on"])
        self.assertEqual(caps, 0x0)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["calls"], "2")
        self.assertEqual(to["clean"], "2")
        self.assertEqual(to["l2"], "2")
        self.assertEqual(to["fence"], "2")
        both = dict(x.split("=", 1) for x in lines["BOTH"])
        self.assertEqual(both["calls"], "2")
        self.assertEqual(both["clean"], "1")
        self.assertEqual(both["invd"], "1")
        self.assertEqual(both["l2"], "2")
        self.assertEqual(both["fence"], "2")
        null_to = dict(x.split("=", 1) for x in lines["NULLTO"])
        self.assertEqual(null_to["calls"], "2")
        self.assertEqual(null_to["clean"], "1")
        self.assertEqual(null_to["l2"], "1")
        self.assertEqual(null_to["fence"], "2")
        null_from = dict(x.split("=", 1) for x in lines["NULLFROM"])
        self.assertEqual(null_from["calls"], "2")
        self.assertEqual(null_from["invd"], "1")
        self.assertEqual(null_from["l2"], "1")
        self.assertEqual(null_from["fence"], "2")
        null_only = dict(x.split("=", 1) for x in lines["NULLONLY"])
        # Adjacent ranges on the same BO coalesce into one exact range first.
        self.assertEqual(null_only["calls"], "1")
        self.assertEqual(null_only["ranges"], "1")
        self.assertEqual(null_only["clean"], "0")
        self.assertEqual(null_only["l2"], "0")
        self.assertEqual(null_only["fence"], "1")

        caps, lines = self._run_plan_profile("nocache", _RANGE_PLAN_PROFILES["nocache"])
        self.assertEqual(caps, 0x0)
        to = dict(x.split("=", 1) for x in lines["TO"])
        self.assertEqual(to["calls"], "2")
        self.assertEqual(to["dcache"], "0")
        self.assertEqual(to["clean"], "0")
        self.assertEqual(to["l2"], "0")
        self.assertEqual(to["fence"], "2")
        both = dict(x.split("=", 1) for x in lines["BOTH"])
        self.assertEqual(both["calls"], "2")
        self.assertEqual(both["dcache"], "0")
        self.assertEqual(both["clean"], "0")
        self.assertEqual(both["invd"], "0")
        self.assertEqual(both["l2"], "0")
        self.assertEqual(both["fence"], "2")
        null_to = dict(x.split("=", 1) for x in lines["NULLTO"])
        self.assertEqual(null_to["calls"], "2")
        self.assertEqual(null_to["dcache"], "0")
        self.assertEqual(null_to["clean"], "0")
        self.assertEqual(null_to["l2"], "0")
        self.assertEqual(null_to["fence"], "2")
        null_from = dict(x.split("=", 1) for x in lines["NULLFROM"])
        self.assertEqual(null_from["calls"], "2")
        self.assertEqual(null_from["dcache"], "0")
        self.assertEqual(null_from["invd"], "0")
        self.assertEqual(null_from["l2"], "0")
        self.assertEqual(null_from["fence"], "2")
        null_only = dict(x.split("=", 1) for x in lines["NULLONLY"])
        self.assertEqual(null_only["calls"], "1")
        self.assertEqual(null_only["dcache"], "0")
        self.assertEqual(null_only["fence"], "1")

    def test_baremetal_timer_fast_path_csr_counts(self) -> None:
        root = self._root / "timer"
        shim = root / "shim"
        gen = shim / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "soc.h").write_text(_TIMER_SOC_H, encoding="utf-8")
        (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (gen / "csr.h").write_text(_TIMER_CSR_H, encoding="utf-8")
        (shim / "system.h").write_text(_TIMER_SYSTEM_H, encoding="utf-8")
        pre = shim / "pre.h"
        pre.write_text(_TIMER_PRE_H, encoding="utf-8")
        probe = root / "probe.c"
        probe.write_text(_TIMER_PROBE_C, encoding="utf-8")
        objs = []
        for src, obj, extra in (
            (_BACKEND_SRC, root / "backend.o", [f"-I{shim}", f"-include{pre}",
                                                "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()"]),
            (probe, root / "probe.o", [f"-I{shim}"]),
        ):
            cmd = [
                self._cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                *self._inc, *extra,
                "-c", str(src), "-o", str(obj),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            self.assertEqual(
                proc.returncode, 0,
                f"timer compile failed:\n{proc.stdout}\n{proc.stderr}",
            )
            objs.append(str(obj))
        binary = root / "probe"
        link = subprocess.run(
            [self._cc, *objs, "-o", str(binary)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(link.returncode, 0, f"timer link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20, check=False)
        self.assertEqual(
            run.returncode, 0,
            f"timer probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("US 100 250", run.stdout)
        self.assertIn("PASS", run.stdout)

    def _compile_and_run_host_probe(
        self,
        name: str,
        probe_source: str,
        *,
        csr_h: str,
        define_fence: bool = False,
        extra_backend_flags: tuple[str, ...] = (),
    ) -> subprocess.CompletedProcess[str]:
        root = self._root / name
        shim = root / "shim"
        gen = shim / "generated"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "soc.h").write_text(_TIMER_SOC_H, encoding="utf-8")
        (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
        (gen / "csr.h").write_text(csr_h, encoding="utf-8")
        (shim / "system.h").write_text(_TIMER_SYSTEM_H, encoding="utf-8")
        pre = shim / "pre.h"
        pre.write_text(_TIMER_PRE_H, encoding="utf-8")
        probe = root / "probe.c"
        probe.write_text(probe_source, encoding="utf-8")
        backend_flags = [
            self._cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            *self._inc, f"-I{shim}", *extra_backend_flags,
        ]
        if define_fence:
            backend_flags += [f"-include{pre}", "-DLITENPU_BM_MEMORY_FENCE()=test_record_fence()"]
        jobs = [
            (_BACKEND_SRC, root / "backend.o", backend_flags),
            (probe, root / "probe.o", [
                self._cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1", *self._inc, f"-I{shim}",
            ]),
        ]
        objs = []
        for src, obj, cmd in jobs:
            proc = subprocess.run(
                [*cmd, "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            self.assertEqual(
                proc.returncode, 0,
                f"{name} compile failed for {src.name}:\n{proc.stdout}\n{proc.stderr}",
            )
            objs.append(str(obj))
        binary = root / "probe"
        link = subprocess.run(
            [self._cc, *objs, "-o", str(binary)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(link.returncode, 0, f"{name} link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20, check=False)
        self.assertEqual(
            run.returncode, 0,
            f"{name} probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS", run.stdout)
        return run

    def test_baremetal_timebase_fixed_point_and_sw_fallback(self) -> None:
        self._compile_and_run_host_probe(
            "timebase_math", _TIMEBASE_PROBE_C, csr_h=_SW_TIMER_CSR_H,
        )
        self._compile_and_run_host_probe(
            "sw_timer_fallback", _SW_TIMER_PROBE_C, csr_h=_SW_TIMER_CSR_H,
        )

    def test_baremetal_riscv_host_probe_executes_timer0_before_rdcycle(self) -> None:
        # Simulate RV32 __riscv selection on host so the generated-CSR timer0 branch must execute
        # and advance; the old rdcycle-first ordering fails to compile/run on this non-advancing path.
        run = self._compile_and_run_host_probe(
            "riscv_timer0_priority",
            _TIMER_PROBE_C,
            csr_h=_TIMER_CSR_H,
            define_fence=True,
            extra_backend_flags=("-D__riscv=1", "-D__riscv_xlen=32"),
        )
        self.assertIn("US 100 250", run.stdout)

    def test_baremetal_timer0_priority_and_rdcycle_fallback(self) -> None:
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc is required (no silent skip)")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm is required (no silent skip)")
        assert rv_gcc is not None and rv_nm is not None
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        forbidden = {
            "__udivdi3", "__umoddi3", "__divdi3", "__moddi3",
            "malloc", "free", "calloc", "realloc",
        }
        timer0_symbols = {
            "timer0_en_write", "timer0_reload_write", "timer0_load_write",
            "timer0_update_value_write", "timer0_value_read",
        }
        cases = (
            ("rv32_timer_csr", "rv32im", "ilp32", _TIMER_CSR_H, "timer0"),
            ("rv32_no_timer0", "rv32im", "ilp32", _SW_TIMER_CSR_H, "rdcycle"),
            ("rv64_timer_csr", "rv64im", "lp64", _TIMER_CSR_H, "timer0"),
            ("rv64_no_timer0", "rv64im", "lp64", _SW_TIMER_CSR_H, "rdcycle"),
        )
        for name, march, mabi, csr_h, expected in cases:
            with self.subTest(profile=name):
                root = self._root / f"timebase_{name}"
                shim = root / "shim"
                gen = shim / "generated"
                gen.mkdir(parents=True, exist_ok=True)
                (gen / "soc.h").write_text(_TIMER_SOC_H, encoding="utf-8")
                (gen / "mem.h").write_text(_GENERATED_MEM_H, encoding="utf-8")
                (gen / "csr.h").write_text(csr_h, encoding="utf-8")
                (shim / "system.h").write_text(_TIMER_SYSTEM_H, encoding="utf-8")
                common = [
                    rv_gcc, "-std=c99", "-ffreestanding", "-fno-builtin",
                    f"-march={march}", f"-mabi={mabi}", "-O2",
                    "-Wall", "-Wextra", "-Werror",
                    "-DLITENPU_PROFILE_BAREMETAL=1", "-DLITENPU_FREESTANDING=1",
                    f"-I{shim}", f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}",
                ]
                asm_path = root / "backend.s"
                obj_path = root / "backend.o"
                asm_proc = subprocess.run(
                    [*common, "-S", str(_BACKEND_SRC), "-o", str(asm_path)],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                self.assertEqual(
                    asm_proc.returncode, 0,
                    f"{name} asm compile failed:\n{asm_proc.stdout}\n{asm_proc.stderr}",
                )
                asm_text = asm_path.read_text(encoding="utf-8")
                comp = subprocess.run(
                    [*common, "-c", str(_BACKEND_SRC), "-o", str(obj_path)],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                self.assertEqual(
                    comp.returncode, 0,
                    f"{name} object compile failed:\n{comp.stdout}\n{comp.stderr}",
                )
                nm_proc = subprocess.run(
                    [rv_nm, "-u", str(obj_path)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
                undef = {
                    line.split()[-1]
                    for line in nm_proc.stdout.splitlines()
                    if len(line.split()) >= 2 and line.split()[0] == "U"
                }
                self.assertEqual(sorted(undef & forbidden), [])
                if expected == "timer0":
                    self.assertNotIn(
                        "rdcycle", asm_text,
                        f"{name}: timer0 CSR must be preferred over rdcycle",
                    )
                    self.assertTrue(
                        timer0_symbols.issubset(undef),
                        f"{name}: timer0 path missing symbols "
                        f"{sorted(timer0_symbols - undef)} (undef={sorted(undef)})",
                    )
                else:
                    self.assertIn("rdcycle", asm_text, f"{name} lacks rdcycle fallback")
                    self.assertFalse(
                        any(sym.startswith("timer0_") for sym in undef),
                        f"{name}: unexpected timer0 symbols: "
                        f"{sorted(sym for sym in undef if sym.startswith('timer0_'))}",
                    )


if __name__ == "__main__":
    unittest.main()
