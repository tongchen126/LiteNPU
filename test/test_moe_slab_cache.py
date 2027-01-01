#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Concurrency, ASAN/UBSAN, TSAN, and `mock://` tests for Stage 6 WP6A:
  - `adapters/common/litenpu_moe_cache.{h,c}` (per-device MoE Slab Cache Engine)
  - `tools/moe_cache_replay.py` (offline Router Trace Replay Simulator)

Compiles `litenpu_moe_cache.c` + a C99 multi-threaded stress harness against
`liblitenpu.a` (with `LITENPU_ENABLE_MOCK_BACKEND=1`) under three toolchains:
  1. Strict release C99: `-std=c99 -Wall -Wextra -Werror -O2`
  2. ASAN + UBSAN: `-fsanitize=address,undefined`
  3. TSAN: `-fsanitize=thread`

Verifies:
  - Dynamic VRAM budgeting (`16 MiB` vs `32 MiB` `mock://2` devices) and
    chunked multi-BO `DEVICE_ONLY` slab pool + chunked `litenpu_bo_write` I/O.
  - Per-layer equal partitioning and O(1) numerically stable decayed-LFU
    (`half=32`) over `1,000,000` simulated steps + topic-shift adaptation.
  - Dual-mode Fiddler balancer (`auto` / `additive` / `npu_first`) and
    per-instance `LITENPU_MOE_SCHED_MODE` / `LITENPU_MOE_NPU_CAP` env overrides.
  - High-concurrency decode pin/unpin + background promotion + eviction storm
    proving in-flight pinned slots are NEVER evicted or corrupted.
  - `begin_prefill` / `end_prefill` whole-card pooling (with in-flight decode
    pin drain) and overflow 2-slot Ping-Pong Staging BO double-buffering.
  - Multi-instance isolation: two independent `litenpu_moe_cache_t*` instances
    on two separate `mock://2` devices running concurrently under ASAN & TSAN
    with zero data races, zero leaks, and zero cross-instance contamination.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir  # noqa: E402
from tools import moe_cache_replay  # noqa: E402

_WORK_DIR = Path(get_build_dir("test_tmp", "wp6a_moe_cache"))

_PROBE_C_SRC = r"""
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu.h"
#include "litenpu_moe_cache.h"

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

typedef struct {
    uint32_t instance_tag;
    uint32_t repack_delay_us;
} test_repack_ctx_t;

static uint8_t expected_byte(uint32_t inst, uint32_t layer, uint32_t expert, uint64_t off)
{
    uint64_t h = ((uint64_t)inst * 1315423911ULL) ^
                 ((uint64_t)layer * 2654435761ULL) ^
                 ((uint64_t)expert * 2246822519ULL) ^
                 (off * 11400714819323198485ULL);
    return (uint8_t)((h ^ (h >> 32) ^ (h >> 17)) & 0xFFu);
}

static uint64_t expected_user_tag(uint32_t inst, uint32_t layer, uint32_t expert)
{
    return (((uint64_t)inst & 0xFFFFULL) << 32) |
           (((uint64_t)layer & 0xFFFFULL) << 16) |
           ((uint64_t)expert & 0xFFFFULL);
}

static void sleep_us(uint32_t us)
{
    struct timespec ts;
    ts.tv_sec  = (time_t)(us / 1000000u);
    ts.tv_nsec = (long)((us % 1000000u) * 1000u);
    (void)nanosleep(&ts, NULL);
}

static int test_repack_cb(
    void                    *user_ctx,
    uint32_t                 layer_id,
    uint32_t                 expert_id,
    void                    *dst_host_buf,
    uint64_t                 slot_stride,
    litenpu_moe_slot_meta_t *meta_inout)
{
    const test_repack_ctx_t *rctx = (const test_repack_ctx_t *)user_ctx;
    uint8_t *dst = (uint8_t *)dst_host_buf;
    uint64_t i;

    if (rctx == NULL || dst == NULL || meta_inout == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (rctx->repack_delay_us > 0u) {
        sleep_us(rctx->repack_delay_us);
    }
    for (i = 0ULL; i < slot_stride; ++i) {
        dst[i] = expected_byte(rctx->instance_tag, layer_id, expert_id, i);
    }

    meta_inout->gate_up_offset = 0ULL;
    meta_inout->gate_up_bytes  = slot_stride / 2ULL;
    meta_inout->down_offset    = slot_stride / 2ULL;
    meta_inout->down_bytes     = slot_stride - meta_inout->down_offset;
    meta_inout->num_shards     = 2u;
    meta_inout->shard_offsets[0] = 0ULL;
    meta_inout->shard_bytes[0]   = meta_inout->gate_up_bytes;
    meta_inout->shard_offsets[1] = meta_inout->down_offset;
    meta_inout->shard_bytes[1]   = meta_inout->down_bytes;
    meta_inout->user_tag       = expected_user_tag(rctx->instance_tag, layer_id, expert_id);

    if (meta_inout->super_scale != NULL && meta_inout->super_scale_cap >= 2u) {
        meta_inout->super_scale[0] = (float)(layer_id * 1000u + expert_id) + 0.25f;
        meta_inout->super_scale[1] = (float)(rctx->instance_tag) + 0.5f;
        meta_inout->super_scale_len = 2u;
    }
    if (meta_inout->subblock_bias != NULL && meta_inout->subblock_bias_cap >= 1u) {
        meta_inout->subblock_bias[0] = -0.125f * (float)(expert_id + 1u);
        meta_inout->subblock_bias_len = 1u;
    }
    return LITENPU_OK;
}

static int verify_pin_exact(
    litenpu_device_t             *dev,
    uint32_t                      inst_tag,
    uint64_t                      slot_stride,
    const litenpu_moe_slot_pin_t *pin,
    uint8_t                      *scratch)
{
    int rc;
    uint64_t i;

    if (pin == NULL || pin->slab_bo == NULL || pin->meta == NULL) {
        return 1;
    }
    if (pin->meta->user_tag != expected_user_tag(inst_tag, pin->layer_id, pin->expert_id)) {
        fprintf(stderr, "meta user_tag mismatch: got=%llu exp=%llu\n",
                (unsigned long long)pin->meta->user_tag,
                (unsigned long long)expected_user_tag(inst_tag, pin->layer_id, pin->expert_id));
        return 1;
    }
    if (pin->meta->super_scale != NULL && pin->meta->super_scale_len >= 2u) {
        float exp0 = (float)(pin->layer_id * 1000u + pin->expert_id) + 0.25f;
        float exp1 = (float)(inst_tag) + 0.5f;
        if (pin->meta->super_scale[0] != exp0 || pin->meta->super_scale[1] != exp1) {
            fprintf(stderr, "super_scale mismatch\n");
            return 1;
        }
    }

    rc = litenpu_moe_cache_bo_read_chunked(
        dev, pin->slab_bo, pin->slot_offset, scratch, slot_stride, 4096ULL);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "bo_read_chunked failed: rc=%d\n", rc);
        return 1;
    }
    for (i = 0ULL; i < slot_stride; ++i) {
        uint8_t exp = expected_byte(inst_tag, pin->layer_id, pin->expert_id, i);
        if (scratch[i] != exp) {
            fprintf(stderr, "payload mismatch inst=%u L=%u E=%u off=%llu got=%u exp=%u\n",
                    inst_tag, pin->layer_id, pin->expert_id,
                    (unsigned long long)i, scratch[i], exp);
            return 1;
        }
    }
    return 0;
}

/* Test 1: Dynamic VRAM sizing, Multi-BO Slab Pool & Chunked BO I/O ----------------------------- */

static int test_dynamic_vram_multi_bo(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_moe_cache_cfg_t cfg;
    litenpu_moe_cache_t *cache = NULL;
    litenpu_moe_cache_info_t info;
    litenpu_moe_cache_stats_t stats;
    test_repack_ctx_t rctx = { 0x11u, 0u };
    uint8_t *scratch = NULL;
    uint32_t l, e;
    int rc;

    rc = litenpu_open_uri("mock://2?vram=16777216", NULL, &dev);
    CHECK(rc == LITENPU_OK && dev != NULL, "open mock://2 16MiB failed");

    litenpu_moe_cache_cfg_init_default(&cfg);
    cfg.num_layers                = 4u;
    cfg.experts_per_layer         = 8u;
    cfg.slot_stride               = 32768ULL; /* 32 KiB */
    cfg.vram_budget_bytes         = 2ULL * 1024ULL * 1024ULL;
    cfg.max_bo_chunk_bytes        = 131072ULL; /* 128 KiB -> 4 slots per BO -> 8 BOs for 32 slots */
    cfg.max_io_chunk_bytes        = 8192ULL;   /* 8 KiB -> 4 write chunks per 32 KiB slot */
    cfg.meta_super_scale_floats   = 4u;
    cfg.meta_subblock_bias_floats = 2u;
    cfg.enable_bg_worker          = false;
    cfg.ignore_env_overrides      = true;
    cfg.repack_fn                 = test_repack_cb;
    cfg.repack_user_ctx           = &rctx;

    rc = litenpu_moe_cache_create(dev, &cfg, &cache);
    CHECK(rc == LITENPU_OK && cache != NULL, "cache create failed");

    rc = litenpu_moe_cache_get_info(cache, &info);
    CHECK(rc == LITENPU_OK, "get_info failed");
    CHECK(info.vram_total_bytes == 16777216ULL, "expected 16 MiB vram_total");
    CHECK(info.num_slab_bos == 8u, "expected 8 chunked slab BOs");
    CHECK(info.slots_per_bo == 4u, "expected 4 slots per BO");
    CHECK(info.total_slots == 32u, "expected 32 total slots");
    CHECK(info.decode_slots_per_layer == 8u, "expected 8 decode slots/layer");
    CHECK(info.ping_pong_slots == 2u, "expected 2 ping-pong staging slots");
    CHECK((info.bo_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u, "expected DEVICE_ONLY BOs");

    scratch = (uint8_t *)malloc((size_t)info.slot_stride);
    CHECK(scratch != NULL, "malloc scratch");

    for (l = 0u; l < 4u; ++l) {
        for (e = 0u; e < 8u; ++e) {
            litenpu_moe_slot_pin_t pin;
            rc = litenpu_moe_cache_load_sync(cache, l, e, NULL, 0ULL, NULL, &pin);
            CHECK(rc == LITENPU_OK, "load_sync failed");
            CHECK(pin.slab_bo_idx < info.num_slab_bos, "slab_bo_idx out of range");
            CHECK(verify_pin_exact(dev, rctx.instance_tag, info.slot_stride, &pin, scratch) == 0,
                  "verify_pin_exact failed across multi-BO pool");
            rc = litenpu_moe_cache_unpin(cache, &pin);
            CHECK(rc == LITENPU_OK, "unpin failed");
        }
    }

    rc = litenpu_moe_cache_get_stats(cache, &stats);
    CHECK(rc == LITENPU_OK, "get_stats failed");
    CHECK(stats.bo_write_chunks == 32ULL * 4ULL, "expected 4 chunked writes per 32KiB slot");
    CHECK(stats.bo_write_bytes == 32ULL * 32768ULL, "unexpected bo_write_bytes");

    free(scratch);
    litenpu_moe_cache_destroy(cache);
    litenpu_close(dev);
    return 0;
}

/* Test 2: Decayed-LFU Numerical Stability (1,000,000 steps) & Topic Shift Adaptation ----------- */

static int test_decayed_lfu_stability_and_shift(void)
{
    double score_hot = 0.0;
    double score_cold = 0.0;
    bool has_hot = false;
    bool has_cold = false;
    uint64_t t;

    /* 1,000,000 steps: must NEVER overflow double or produce NaN/Inf. */
    for (t = 1ULL; t <= 1000000ULL; ++t) {
        score_hot = litenpu_moe_decay_lfu_update(score_hot, has_hot, t, 32.0);
        has_hot = true;
        if ((t % 10ULL) == 0ULL) {
            score_cold = litenpu_moe_decay_lfu_update(score_cold, has_cold, t, 32.0);
            has_cold = true;
        }
    }
    CHECK(isfinite(score_hot) && isfinite(score_cold), "LFU score overflowed at 1M steps");
    CHECK(score_hot > score_cold + 2.0, "hot score must remain strictly ahead of cold");

    /* Topic shift: cold expert becomes hot for 128 tokens and overtakes old hot expert. */
    for (t = 1000001ULL; t <= 1000128ULL; ++t) {
        score_cold = litenpu_moe_decay_lfu_update(score_cold, has_cold, t, 32.0);
    }
    CHECK(isfinite(score_cold) && score_cold > score_hot, "topic shift did not overtake stale hot");

    /* Verify live cache topic-shift replacement with constrained slots (2 slots/layer, 8 experts). */
    {
        litenpu_device_t *dev = NULL;
        litenpu_moe_cache_cfg_t cfg;
        litenpu_moe_cache_t *cache = NULL;
        test_repack_ctx_t rctx = { 0x22u, 0u };
        litenpu_moe_slot_pin_t pin;
        bool hit = false;
        int rc;

        rc = litenpu_open_uri("mock://2?vram=8388608", NULL, &dev);
        CHECK(rc == LITENPU_OK, "open mock failed");

        litenpu_moe_cache_cfg_init_default(&cfg);
        cfg.num_layers           = 1u;
        cfg.experts_per_layer    = 8u;
        cfg.slot_stride          = 4096ULL;
        cfg.vram_budget_bytes    = 4ULL * 4096ULL; /* 2 ping-pong + 2 slab slots */
        cfg.enable_bg_worker     = true;
        cfg.no_promote_throttle  = true;
        cfg.ignore_env_overrides = true;
        cfg.decay_half_life      = 32.0;
        cfg.repack_fn            = test_repack_cb;
        cfg.repack_user_ctx      = &rctx;

        rc = litenpu_moe_cache_create(dev, &cfg, &cache);
        CHECK(rc == LITENPU_OK, "create constrained cache failed");

        /* Topic A: experts 0 & 1 hot for 40 tokens. */
        for (t = 0ULL; t < 40ULL; ++t) {
            (void)litenpu_moe_cache_step_token(cache);
            rc = litenpu_moe_cache_lookup_pin(cache, 0u, (uint32_t)(t & 1u), &hit, &pin);
            CHECK(rc == LITENPU_OK, "lookup Topic A failed");
            if (hit) {
                (void)litenpu_moe_cache_unpin(cache, &pin);
            }
        }
        (void)litenpu_moe_cache_flush_bg(cache);

        rc = litenpu_moe_cache_lookup_pin(cache, 0u, 0u, &hit, &pin);
        CHECK(rc == LITENPU_OK && hit, "expert 0 should be resident after Topic A");
        (void)litenpu_moe_cache_unpin(cache, &pin);
        rc = litenpu_moe_cache_lookup_pin(cache, 0u, 1u, &hit, &pin);
        CHECK(rc == LITENPU_OK && hit, "expert 1 should be resident after Topic A");
        (void)litenpu_moe_cache_unpin(cache, &pin);

        /* Topic B: experts 5 & 6 hot for 128 tokens -> must evict stale Topic A experts. */
        for (t = 0ULL; t < 128ULL; ++t) {
            (void)litenpu_moe_cache_step_token(cache);
            rc = litenpu_moe_cache_lookup_pin(cache, 0u, (t & 1u) ? 6u : 5u, &hit, &pin);
            CHECK(rc == LITENPU_OK, "lookup Topic B failed");
            if (hit) {
                (void)litenpu_moe_cache_unpin(cache, &pin);
            }
            if ((t % 8ULL) == 0ULL) {
                (void)litenpu_moe_cache_flush_bg(cache);
            }
        }
        (void)litenpu_moe_cache_flush_bg(cache);

        rc = litenpu_moe_cache_lookup_pin(cache, 0u, 5u, &hit, &pin);
        CHECK(rc == LITENPU_OK && hit, "expert 5 should be resident after Topic B");
        (void)litenpu_moe_cache_unpin(cache, &pin);
        rc = litenpu_moe_cache_lookup_pin(cache, 0u, 6u, &hit, &pin);
        CHECK(rc == LITENPU_OK && hit, "expert 6 should be resident after Topic B");
        (void)litenpu_moe_cache_unpin(cache, &pin);

        litenpu_moe_cache_destroy(cache);
        litenpu_close(dev);
    }

    return 0;
}

/* Test 3: Fiddler Dual-Mode Balancer & Per-Instance Env Overrides ------------------------------ */

static int test_fiddler_modes_and_env(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_moe_cache_cfg_t cfg;
    litenpu_moe_cache_t *c_auto = NULL;
    litenpu_moe_cache_t *c_env = NULL;
    litenpu_moe_cache_info_t info;
    uint32_t k;
    int rc;

    rc = litenpu_open_uri("mock://2?vram=8388608", NULL, &dev);
    CHECK(rc == LITENPU_OK, "open mock failed");

    /* Instance A: ignore env, AUTO mode. */
    litenpu_moe_cache_cfg_init_default(&cfg);
    cfg.num_layers           = 2u;
    cfg.experts_per_layer    = 4u;
    cfg.slot_stride          = 4096ULL;
    cfg.enable_bg_worker     = false;
    cfg.ignore_env_overrides = true;
    cfg.sched_mode           = LITENPU_MOE_SCHED_AUTO;
    rc = litenpu_moe_cache_create(dev, &cfg, &c_auto);
    CHECK(rc == LITENPU_OK, "create c_auto failed");

    /* Strong host (NPU 15 GB/s, CPU 45 GB/s, top_k=8, hits=8) -> ADDITIVE picks k=2. */
    k = litenpu_moe_cache_compute_npu_cap(c_auto, 8u, 15.0, 45.0, 8u);
    CHECK(k == 2u, "AUTO strong host should pick k=2");

    /* Balanced (NPU 30, CPU 30, top_k=8, hits=8) -> ADDITIVE picks k=4. */
    k = litenpu_moe_cache_compute_npu_cap(c_auto, 8u, 30.0, 30.0, 8u);
    CHECK(k == 4u, "AUTO balanced should pick k=4");

    /* Weak host / HBM (NPU 200, CPU 40, top_k=8, hits=7) -> AUTO selects NPU_FIRST -> k=7. */
    k = litenpu_moe_cache_compute_npu_cap(c_auto, 8u, 200.0, 40.0, 7u);
    CHECK(k == 7u, "AUTO HBM/weak-host should offload all 7 hits");

    /* Explicit NPU_FIRST mode -> all hits even on strong host. */
    CHECK(litenpu_moe_cache_set_sched_mode(c_auto, LITENPU_MOE_SCHED_NPU_FIRST, true) == LITENPU_OK,
          "set_sched_mode failed");
    k = litenpu_moe_cache_compute_npu_cap(c_auto, 8u, 15.0, 45.0, 6u);
    CHECK(k == 6u, "NPU_FIRST should return all 6 hits");

    /* Instance B: env overrides parsed per-instance (must NOT mutate Instance A!). */
    CHECK(setenv("LITENPU_MOE_SCHED_MODE", "additive", 1) == 0, "setenv mode");
    CHECK(setenv("LITENPU_MOE_NPU_CAP", "3", 1) == 0, "setenv cap");
    cfg.ignore_env_overrides = false;
    cfg.sched_mode           = LITENPU_MOE_SCHED_NPU_FIRST;
    rc = litenpu_moe_cache_create(dev, &cfg, &c_env);
    CHECK(rc == LITENPU_OK, "create c_env failed");
    (void)unsetenv("LITENPU_MOE_SCHED_MODE");
    (void)unsetenv("LITENPU_MOE_NPU_CAP");

    CHECK(litenpu_moe_cache_get_info(c_env, &info) == LITENPU_OK, "get_info c_env");
    CHECK(info.sched_mode == LITENPU_MOE_SCHED_ADDITIVE, "env sched_mode override failed");
    CHECK(info.has_npu_cap_override && info.npu_cap_override == 3u, "env cap override failed");
    CHECK(litenpu_moe_cache_compute_npu_cap(c_env, 8u, 200.0, 10.0, 8u) == 3u,
          "env cap=3 should clamp hits=8 to 3");
    CHECK(litenpu_moe_cache_compute_npu_cap(c_env, 8u, 200.0, 10.0, 2u) == 2u,
          "env cap=3 should clamp to actual hits=2");

    /* Verify Instance A remained completely unaffected (zero global state). */
    CHECK(litenpu_moe_cache_compute_npu_cap(c_auto, 8u, 15.0, 45.0, 6u) == 6u,
          "Instance A was mutated by Instance B env parsing");

    litenpu_moe_cache_destroy(c_env);
    litenpu_moe_cache_destroy(c_auto);
    litenpu_close(dev);
    return 0;
}

/* Test 4: High-Concurrency Decode Pin/Unpin + Background Promotion + Eviction Storm ------------ */

typedef struct {
    litenpu_device_t    *dev;
    litenpu_moe_cache_t *cache;
    uint32_t             inst_tag;
    uint64_t             slot_stride;
    uint32_t             num_layers;
    uint32_t             experts_per_layer;
    uint32_t             thread_id;
    uint32_t             iters;
    int                  error_code;
    uint64_t             hits_verified;
} storm_worker_arg_t;

static void *storm_worker_main(void *arg)
{
    storm_worker_arg_t *w = (storm_worker_arg_t *)arg;
    uint8_t *scratch = (uint8_t *)malloc((size_t)w->slot_stride);
    uint32_t seed = 0x9E3779B9u ^ (w->thread_id * 0x85EBCA6Bu) ^ (w->inst_tag * 0xC2B2AE35u);
    uint32_t it;

    if (scratch == NULL) {
        w->error_code = 1;
        return NULL;
    }

    for (it = 0u; it < w->iters; ++it) {
        uint32_t layer;
        uint32_t expert;
        bool hit = false;
        litenpu_moe_slot_pin_t pin;
        int rc;

        seed = seed * 1664525u + 1013904223u;
        layer = (seed >> 16) % w->num_layers;
        /* Skewed mix: 60% hot experts [0..3], 40% cold experts [4..E-1] to drive evictions. */
        if (((seed >> 8) % 10u) < 6u) {
            expert = (seed >> 24) % 4u;
        } else {
            expert = (seed >> 24) % w->experts_per_layer;
        }

        if ((it % 4u) == 0u) {
            (void)litenpu_moe_cache_step_token(w->cache);
        }

        rc = litenpu_moe_cache_lookup_pin(w->cache, layer, expert, &hit, &pin);
        if (rc == LITENPU_ERR_BUSY) {
            /* Mode switch in progress (multi-instance test) */
            sleep_us(100u);
            continue;
        }
        if (rc != LITENPU_OK) {
            fprintf(stderr, "storm lookup_pin err=%d\n", rc);
            w->error_code = 2;
            break;
        }
        if (hit) {
            /* Hold pin briefly while bg worker & peers attempt evictions, then verify bit-exact! */
            if ((it % 16u) == 0u) {
                sleep_us(50u);
            }
            if (verify_pin_exact(w->dev, w->inst_tag, w->slot_stride, &pin, scratch) != 0) {
                (void)litenpu_moe_cache_unpin(w->cache, &pin);
                w->error_code = 3;
                break;
            }
            w->hits_verified += 1ULL;
            if (litenpu_moe_cache_unpin(w->cache, &pin) != LITENPU_OK) {
                w->error_code = 4;
                break;
            }
        } else if ((it % 11u) == 0u) {
            /* Occasionally force synchronous eviction pressure alongside bg promotion. */
            rc = litenpu_moe_cache_load_sync(w->cache, layer, expert, NULL, 0ULL, NULL, &pin);
            if (rc == LITENPU_OK) {
                if (verify_pin_exact(w->dev, w->inst_tag, w->slot_stride, &pin, scratch) != 0) {
                    (void)litenpu_moe_cache_unpin(w->cache, &pin);
                    w->error_code = 5;
                    break;
                }
                w->hits_verified += 1ULL;
                if (litenpu_moe_cache_unpin(w->cache, &pin) != LITENPU_OK) {
                    w->error_code = 6;
                    break;
                }
            } else if (rc != LITENPU_ERR_BUSY) {
                fprintf(stderr, "storm load_sync err=%d\n", rc);
                w->error_code = 7;
                break;
            }
        }
    }

    free(scratch);
    return NULL;
}

static int test_decode_concurrency_storm(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_moe_cache_cfg_t cfg;
    litenpu_moe_cache_t *cache = NULL;
    litenpu_moe_cache_info_t info;
    litenpu_moe_cache_stats_t stats;
    test_repack_ctx_t rctx = { 0x33u, 10u };
    pthread_t threads[4];
    storm_worker_arg_t args[4];
    uint64_t total_verified = 0ULL;
    uint32_t i;
    int rc;

    rc = litenpu_open_uri("mock://2?vram=16777216", NULL, &dev);
    CHECK(rc == LITENPU_OK, "open mock failed");

    litenpu_moe_cache_cfg_init_default(&cfg);
    cfg.num_layers                = 4u;
    cfg.experts_per_layer         = 12u;
    cfg.slot_stride               = 8192ULL; /* 8 KiB */
    cfg.vram_budget_bytes         = (2ULL + 12ULL) * 8192ULL; /* 2 ping-pong + 3 slots/layer */
    cfg.max_bo_chunk_bytes        = 32768ULL; /* 4 slots/BO -> 3 slab BOs */
    cfg.meta_super_scale_floats   = 2u;
    cfg.meta_subblock_bias_floats = 1u;
    cfg.enable_bg_worker          = true;
    cfg.no_promote_throttle       = true;
    cfg.ignore_env_overrides      = true;
    cfg.repack_fn                 = test_repack_cb;
    cfg.repack_user_ctx           = &rctx;

    rc = litenpu_moe_cache_create(dev, &cfg, &cache);
    CHECK(rc == LITENPU_OK, "create storm cache failed");
    CHECK(litenpu_moe_cache_get_info(cache, &info) == LITENPU_OK, "get_info failed");
    CHECK(info.decode_slots_per_layer == 3u && info.num_slab_bos == 3u, "unexpected geometry");

    for (i = 0u; i < 4u; ++i) {
        args[i].dev               = dev;
        args[i].cache             = cache;
        args[i].inst_tag          = rctx.instance_tag;
        args[i].slot_stride       = info.slot_stride;
        args[i].num_layers        = info.num_layers;
        args[i].experts_per_layer = info.experts_per_layer;
        args[i].thread_id         = i;
        args[i].iters             = 350u;
        args[i].error_code        = 0;
        args[i].hits_verified     = 0ULL;
        CHECK(pthread_create(&threads[i], NULL, storm_worker_main, &args[i]) == 0,
              "pthread_create failed");
    }

    for (i = 0u; i < 4u; ++i) {
        (void)pthread_join(threads[i], NULL);
        CHECK(args[i].error_code == 0, "storm worker failed");
        total_verified += args[i].hits_verified;
    }

    CHECK(litenpu_moe_cache_flush_bg(cache) == LITENPU_OK, "flush_bg failed");
    CHECK(litenpu_moe_cache_get_stats(cache, &stats) == LITENPU_OK, "get_stats failed");
    CHECK(total_verified > 100ULL, "expected >100 bit-exact verified pins");
    CHECK(stats.bg_promotions_completed > 0ULL, "expected bg promotions");
    CHECK(stats.evictions > 0ULL, "expected evictions under constrained slots");

    litenpu_moe_cache_destroy(cache);
    litenpu_close(dev);
    return 0;
}

/* Test 5: Prefill Whole-Card Pooling (with Decode Drain) & 2-Slot Ping-Pong Fallback ----------- */

typedef struct {
    litenpu_moe_cache_t    *cache;
    litenpu_moe_slot_pin_t  pin;
    uint32_t                hold_us;
} delayed_unpin_arg_t;

static void *delayed_unpin_main(void *arg)
{
    delayed_unpin_arg_t *a = (delayed_unpin_arg_t *)arg;
    sleep_us(a->hold_us);
    (void)litenpu_moe_cache_unpin(a->cache, &a->pin);
    return NULL;
}

static int test_prefill_pooling_and_ping_pong(void)
{
    /* Part A: Whole-layer prefill pooling fits across card (total_slots=12 >= E=8). */
    {
        litenpu_device_t *dev = NULL;
        litenpu_moe_cache_cfg_t cfg;
        litenpu_moe_cache_t *cache = NULL;
        litenpu_moe_cache_info_t info;
        test_repack_ctx_t rctx = { 0x44u, 0u };
        litenpu_moe_slot_pin_t pins[8];
        litenpu_moe_slot_pin_t held_pin;
        delayed_unpin_arg_t dup_arg;
        pthread_t unpin_thr;
        uint8_t *scratch = NULL;
        bool fits = false;
        bool hit = false;
        uint32_t e;
        int rc;

        rc = litenpu_open_uri("mock://2?vram=16777216", NULL, &dev);
        CHECK(rc == LITENPU_OK, "open mock failed");

        litenpu_moe_cache_cfg_init_default(&cfg);
        cfg.num_layers                = 4u;
        cfg.experts_per_layer         = 8u;
        cfg.slot_stride               = 8192ULL;
        cfg.vram_budget_bytes         = (2ULL + 12ULL) * 8192ULL; /* 2 ping-pong + 12 slab slots (3/L) */
        cfg.max_bo_chunk_bytes        = 32768ULL; /* 3 BOs */
        cfg.meta_super_scale_floats   = 2u;
        cfg.enable_bg_worker          = false;
        cfg.ignore_env_overrides      = true;
        cfg.repack_fn                 = test_repack_cb;
        cfg.repack_user_ctx           = &rctx;

        rc = litenpu_moe_cache_create(dev, &cfg, &cache);
        CHECK(rc == LITENPU_OK, "create prefill cache failed");
        CHECK(litenpu_moe_cache_get_info(cache, &info) == LITENPU_OK, "get_info failed");
        CHECK(info.total_slots == 12u && info.decode_slots_per_layer == 3u, "unexpected slots");

        scratch = (uint8_t *)malloc((size_t)info.slot_stride);
        CHECK(scratch != NULL, "malloc scratch");

        /* Warm Layer 0 (E0, E1) and Layer 3 (E0, E1). Hold a live decode pin on Layer 0 E0. */
        CHECK(litenpu_moe_cache_load_sync(cache, 0u, 0u, NULL, 0ULL, NULL, &held_pin) == LITENPU_OK,
              "load L0 E0");
        CHECK(litenpu_moe_cache_load_sync(cache, 0u, 1u, NULL, 0ULL, NULL, NULL) == LITENPU_OK,
              "load L0 E1");
        CHECK(litenpu_moe_cache_load_sync(cache, 3u, 0u, NULL, 0ULL, NULL, NULL) == LITENPU_OK,
              "load L3 E0");
        CHECK(litenpu_moe_cache_load_sync(cache, 3u, 1u, NULL, 0ULL, NULL, NULL) == LITENPU_OK,
              "load L3 E1");

        /* Release held decode pin asynchronously after 15 ms; begin_prefill MUST wait cleanly! */
        dup_arg.cache   = cache;
        dup_arg.pin     = held_pin;
        dup_arg.hold_us = 15000u;
        CHECK(pthread_create(&unpin_thr, NULL, delayed_unpin_main, &dup_arg) == 0, "spawn unpin thr");

        rc = litenpu_moe_cache_begin_prefill(cache, 0u, &fits);
        (void)pthread_join(unpin_thr, NULL);
        CHECK(rc == LITENPU_OK && fits, "begin_prefill should succeed and fit whole layer");
        CHECK(litenpu_moe_cache_get_mode(cache) == LITENPU_MOE_MODE_PREFILL, "mode != PREFILL");

        /* Decode lookup must return BUSY while in PREFILL mode. */
        CHECK(litenpu_moe_cache_lookup_pin(cache, 0u, 0u, &hit, &held_pin) == LITENPU_ERR_BUSY,
              "decode lookup during prefill should return BUSY");

        /* Acquire and pin ALL 8 experts of Layer 0 simultaneously across the whole card! */
        for (e = 0u; e < 8u; ++e) {
            rc = litenpu_moe_cache_prefill_acquire(cache, e, NULL, 0ULL, NULL, &pins[e]);
            CHECK(rc == LITENPU_OK, "prefill_acquire failed");
            CHECK(!pins[e].is_ping_pong && pins[e].is_prefill, "expected slab prefill pin");
        }
        /* Verify all 8 simultaneously resident slots are bit-exact. */
        for (e = 0u; e < 8u; ++e) {
            CHECK(verify_pin_exact(dev, rctx.instance_tag, info.slot_stride, &pins[e], scratch) == 0,
                  "prefill slot verify failed");
        }
        for (e = 0u; e < 8u; ++e) {
            CHECK(litenpu_moe_cache_unpin(cache, &pins[e]) == LITENPU_OK, "prefill unpin failed");
        }

        CHECK(litenpu_moe_cache_end_prefill(cache) == LITENPU_OK, "end_prefill failed");
        CHECK(litenpu_moe_cache_get_mode(cache) == LITENPU_MOE_MODE_DECODE, "mode != DECODE");

        /* Native Layer 0 experts 0 & 1 must still hit in Decode immediately! */
        CHECK(litenpu_moe_cache_lookup_pin(cache, 0u, 0u, &hit, &held_pin) == LITENPU_OK && hit,
              "L0 E0 should remain warm after end_prefill");
        CHECK(verify_pin_exact(dev, rctx.instance_tag, info.slot_stride, &held_pin, scratch) == 0,
              "L0 E0 verify after end_prefill");
        (void)litenpu_moe_cache_unpin(cache, &held_pin);

        free(scratch);
        litenpu_moe_cache_destroy(cache);
        litenpu_close(dev);
    }

    /* Part B: Overflow layer (E=10 > total_slots=4) -> 2-slot Ping-Pong Staging BO double buffer. */
    {
        litenpu_device_t *dev = NULL;
        litenpu_moe_cache_cfg_t cfg;
        litenpu_moe_cache_t *cache = NULL;
        litenpu_moe_cache_info_t info;
        test_repack_ctx_t rctx = { 0x55u, 0u };
        litenpu_moe_slot_pin_t pp_even, pp_odd, pp_conflict;
        uint8_t *scratch = NULL;
        bool fits = true;
        uint32_t e;
        int rc;

        rc = litenpu_open_uri("mock://2?vram=8388608", NULL, &dev);
        CHECK(rc == LITENPU_OK, "open mock failed");

        litenpu_moe_cache_cfg_init_default(&cfg);
        cfg.num_layers           = 2u;
        cfg.experts_per_layer    = 10u;
        cfg.slot_stride          = 8192ULL;
        cfg.vram_budget_bytes    = (2ULL + 4ULL) * 8192ULL; /* 2 ping-pong + 4 slab slots */
        cfg.meta_super_scale_floats = 2u;
        cfg.enable_bg_worker     = false;
        cfg.ignore_env_overrides = true;
        cfg.repack_fn            = test_repack_cb;
        cfg.repack_user_ctx      = &rctx;

        rc = litenpu_moe_cache_create(dev, &cfg, &cache);
        CHECK(rc == LITENPU_OK, "create overflow cache failed");
        CHECK(litenpu_moe_cache_get_info(cache, &info) == LITENPU_OK, "get_info");
        CHECK(info.total_slots == 4u && info.ping_pong_slots == 2u, "unexpected overflow slots");

        scratch = (uint8_t *)malloc((size_t)info.slot_stride);
        CHECK(scratch != NULL, "malloc scratch");

        rc = litenpu_moe_cache_begin_prefill(cache, 1u, &fits);
        CHECK(rc == LITENPU_OK && !fits, "expected fits == false when E > total_slots");

        /* Double-buffer stream all 10 experts through ping-pong parity 0 & 1! */
        for (e = 0u; e < 10u; e += 2u) {
            rc = litenpu_moe_cache_ping_pong_acquire(cache, e, 1u, e, NULL, 0ULL, NULL, &pp_even);
            CHECK(rc == LITENPU_OK && pp_even.is_ping_pong && pp_even.slot_idx == 0u,
                  "ping-pong even acquire");
            /* Reusing parity 0 while still pinned MUST return BUSY. */
            rc = litenpu_moe_cache_ping_pong_acquire(cache, e + 2u, 1u, e + 1u, NULL, 0ULL, NULL, &pp_conflict);
            CHECK(rc == LITENPU_ERR_BUSY, "busy ping-pong parity must fail with BUSY");

            rc = litenpu_moe_cache_ping_pong_acquire(cache, e + 1u, 1u, e + 1u, NULL, 0ULL, NULL, &pp_odd);
            CHECK(rc == LITENPU_OK && pp_odd.is_ping_pong && pp_odd.slot_idx == 1u,
                  "ping-pong odd acquire");

            CHECK(verify_pin_exact(dev, rctx.instance_tag, info.slot_stride, &pp_even, scratch) == 0,
                  "verify ping-pong even");
            CHECK(verify_pin_exact(dev, rctx.instance_tag, info.slot_stride, &pp_odd, scratch) == 0,
                  "verify ping-pong odd");

            CHECK(litenpu_moe_cache_unpin(cache, &pp_even) == LITENPU_OK, "unpin even");
            CHECK(litenpu_moe_cache_unpin(cache, &pp_odd) == LITENPU_OK, "unpin odd");
        }

        CHECK(litenpu_moe_cache_end_prefill(cache) == LITENPU_OK, "end_prefill overflow");

        free(scratch);
        litenpu_moe_cache_destroy(cache);
        litenpu_close(dev);
    }

    return 0;
}

/* Test 6: Multi-Instance Isolation (2 Concurrent Devices: 16 MiB vs 32 MiB) -------------------- */

typedef struct {
    litenpu_device_t    *dev;
    litenpu_moe_cache_t *cache;
    uint32_t             inst_tag;
    uint64_t             slot_stride;
    uint32_t             num_layers;
    uint32_t             experts_per_layer;
    int                  error_code;
} multi_inst_prefill_arg_t;

static void *multi_inst_prefill_cycle(void *arg)
{
    multi_inst_prefill_arg_t *a = (multi_inst_prefill_arg_t *)arg;
    uint8_t *scratch = (uint8_t *)malloc((size_t)a->slot_stride);
    uint32_t cycle;

    if (scratch == NULL) {
        a->error_code = 1;
        return NULL;
    }

    for (cycle = 0u; cycle < 4u; ++cycle) {
        bool fits = false;
        uint32_t layer = cycle % a->num_layers;
        uint32_t e;
        int rc;

        sleep_us(2000u);
        rc = litenpu_moe_cache_begin_prefill(a->cache, layer, &fits);
        if (rc != LITENPU_OK) {
            a->error_code = 2;
            break;
        }
        for (e = 0u; e < 4u && e < a->experts_per_layer; ++e) {
            litenpu_moe_slot_pin_t pin;
            rc = litenpu_moe_cache_prefill_acquire(a->cache, e, NULL, 0ULL, NULL, &pin);
            if (rc != LITENPU_OK) {
                a->error_code = 3;
                break;
            }
            if (verify_pin_exact(a->dev, a->inst_tag, a->slot_stride, &pin, scratch) != 0) {
                (void)litenpu_moe_cache_unpin(a->cache, &pin);
                a->error_code = 4;
                break;
            }
            if (litenpu_moe_cache_unpin(a->cache, &pin) != LITENPU_OK) {
                a->error_code = 5;
                break;
            }
        }
        if (litenpu_moe_cache_end_prefill(a->cache) != LITENPU_OK) {
            a->error_code = 6;
            break;
        }
        if (a->error_code != 0) {
            break;
        }
    }

    free(scratch);
    return NULL;
}

static int test_multi_instance_isolation(void)
{
    litenpu_device_t *dev0 = NULL;
    litenpu_device_t *dev1 = NULL;
    litenpu_moe_cache_cfg_t cfg0, cfg1;
    litenpu_moe_cache_t *cache0 = NULL;
    litenpu_moe_cache_t *cache1 = NULL;
    litenpu_moe_cache_info_t info0, info1;
    test_repack_ctx_t rctx0 = { 0xA0u, 5u };
    test_repack_ctx_t rctx1 = { 0xB1u, 5u };
    pthread_t workers[4];
    storm_worker_arg_t wargs[4];
    pthread_t pf_thr[2];
    multi_inst_prefill_arg_t pargs[2];
    uint32_t i;
    int rc;

    /* Two completely separate devices with different VRAM capacities (16 MiB vs 32 MiB). */
    rc = litenpu_open_uri("mock://2?vram=16777216", NULL, &dev0);
    CHECK(rc == LITENPU_OK && dev0 != NULL, "open dev0 failed");
    rc = litenpu_open_uri("mock://2?vram=33554432", NULL, &dev1);
    CHECK(rc == LITENPU_OK && dev1 != NULL, "open dev1 failed");

    litenpu_moe_cache_cfg_init_default(&cfg0);
    cfg0.num_layers                = 3u;
    cfg0.experts_per_layer         = 8u;
    cfg0.slot_stride               = 4096ULL;
    cfg0.vram_budget_bytes         = (2ULL + 9ULL) * 4096ULL; /* 3 slots/layer */
    cfg0.max_bo_chunk_bytes        = 16384ULL;
    cfg0.meta_super_scale_floats   = 2u;
    cfg0.enable_bg_worker          = true;
    cfg0.no_promote_throttle       = true;
    cfg0.ignore_env_overrides      = true;
    cfg0.sched_mode                = LITENPU_MOE_SCHED_ADDITIVE;
    cfg0.repack_fn                 = test_repack_cb;
    cfg0.repack_user_ctx           = &rctx0;

    litenpu_moe_cache_cfg_init_default(&cfg1);
    cfg1.num_layers                = 4u;
    cfg1.experts_per_layer         = 10u;
    cfg1.slot_stride               = 8192ULL;
    cfg1.vram_budget_bytes         = (2ULL + 12ULL) * 8192ULL; /* 3 slots/layer */
    cfg1.max_bo_chunk_bytes        = 32768ULL;
    cfg1.meta_super_scale_floats   = 2u;
    cfg1.enable_bg_worker          = true;
    cfg1.no_promote_throttle       = true;
    cfg1.ignore_env_overrides      = true;
    cfg1.sched_mode                = LITENPU_MOE_SCHED_NPU_FIRST;
    cfg1.repack_fn                 = test_repack_cb;
    cfg1.repack_user_ctx           = &rctx1;

    CHECK(litenpu_moe_cache_create(dev0, &cfg0, &cache0) == LITENPU_OK, "create cache0");
    CHECK(litenpu_moe_cache_create(dev1, &cfg1, &cache1) == LITENPU_OK, "create cache1");
    CHECK(litenpu_moe_cache_get_info(cache0, &info0) == LITENPU_OK, "get_info0");
    CHECK(litenpu_moe_cache_get_info(cache1, &info1) == LITENPU_OK, "get_info1");
    CHECK(info0.vram_total_bytes == 16777216ULL && info1.vram_total_bytes == 33554432ULL,
          "device VRAM mismatch");
    CHECK(info0.sched_mode == LITENPU_MOE_SCHED_ADDITIVE &&
          info1.sched_mode == LITENPU_MOE_SCHED_NPU_FIRST,
          "independent sched modes mismatch");

    /* Launch 2 decode storm workers + 1 prefill mode-cycler PER device concurrently! */
    for (i = 0u; i < 4u; ++i) {
        bool is_d1 = (i >= 2u);
        wargs[i].dev               = is_d1 ? dev1 : dev0;
        wargs[i].cache             = is_d1 ? cache1 : cache0;
        wargs[i].inst_tag          = is_d1 ? rctx1.instance_tag : rctx0.instance_tag;
        wargs[i].slot_stride       = is_d1 ? info1.slot_stride : info0.slot_stride;
        wargs[i].num_layers        = is_d1 ? info1.num_layers : info0.num_layers;
        wargs[i].experts_per_layer = is_d1 ? info1.experts_per_layer : info0.experts_per_layer;
        wargs[i].thread_id         = i;
        wargs[i].iters             = 250u;
        wargs[i].error_code        = 0;
        wargs[i].hits_verified     = 0ULL;
        CHECK(pthread_create(&workers[i], NULL, storm_worker_main, &wargs[i]) == 0,
              "spawn multi-inst decode worker");
    }

    pargs[0].dev               = dev0;
    pargs[0].cache             = cache0;
    pargs[0].inst_tag          = rctx0.instance_tag;
    pargs[0].slot_stride       = info0.slot_stride;
    pargs[0].num_layers        = info0.num_layers;
    pargs[0].experts_per_layer = info0.experts_per_layer;
    pargs[0].error_code        = 0;

    pargs[1].dev               = dev1;
    pargs[1].cache             = cache1;
    pargs[1].inst_tag          = rctx1.instance_tag;
    pargs[1].slot_stride       = info1.slot_stride;
    pargs[1].num_layers        = info1.num_layers;
    pargs[1].experts_per_layer = info1.experts_per_layer;
    pargs[1].error_code        = 0;

    CHECK(pthread_create(&pf_thr[0], NULL, multi_inst_prefill_cycle, &pargs[0]) == 0, "spawn pf0");
    CHECK(pthread_create(&pf_thr[1], NULL, multi_inst_prefill_cycle, &pargs[1]) == 0, "spawn pf1");

    for (i = 0u; i < 4u; ++i) {
        (void)pthread_join(workers[i], NULL);
        CHECK(wargs[i].error_code == 0, "multi-inst decode worker failed");
    }
    for (i = 0u; i < 2u; ++i) {
        (void)pthread_join(pf_thr[i], NULL);
        CHECK(pargs[i].error_code == 0, "multi-inst prefill cycler failed");
    }

    CHECK(litenpu_moe_cache_flush_bg(cache0) == LITENPU_OK, "flush0");
    CHECK(litenpu_moe_cache_flush_bg(cache1) == LITENPU_OK, "flush1");

    litenpu_moe_cache_destroy(cache1);
    litenpu_moe_cache_destroy(cache0);
    litenpu_close(dev1);
    litenpu_close(dev0);
    return 0;
}

int main(void)
{
    if (test_dynamic_vram_multi_bo() != 0) {
        fprintf(stderr, "FAILED: test_dynamic_vram_multi_bo\n");
        return 1;
    }
    if (test_decayed_lfu_stability_and_shift() != 0) {
        fprintf(stderr, "FAILED: test_decayed_lfu_stability_and_shift\n");
        return 1;
    }
    if (test_fiddler_modes_and_env() != 0) {
        fprintf(stderr, "FAILED: test_fiddler_modes_and_env\n");
        return 1;
    }
    if (test_decode_concurrency_storm() != 0) {
        fprintf(stderr, "FAILED: test_decode_concurrency_storm\n");
        return 1;
    }
    if (test_prefill_pooling_and_ping_pong() != 0) {
        fprintf(stderr, "FAILED: test_prefill_pooling_and_ping_pong\n");
        return 1;
    }
    if (test_multi_instance_isolation() != 0) {
        fprintf(stderr, "FAILED: test_multi_instance_isolation\n");
        return 1;
    }
    printf("ALL_WP6A_MOE_CACHE_PROBES_OK\n");
    return 0;
}
"""


def _build_and_run_probe(variant: str, extra_cflags: list[str], extra_ldflags: list[str]) -> str:
    variant_dir = _WORK_DIR / variant
    drv_out = variant_dir / "driver"
    variant_dir.mkdir(parents=True, exist_ok=True)

    probe_c = variant_dir / "moe_cache_probe.c"
    probe_c.write_text(_PROBE_C_SRC, encoding="utf-8")
    probe_bin = variant_dir / "moe_cache_probe"

    cc = os.environ.get("CC", "gcc")
    cflags_str = " ".join(extra_cflags)
    ldflags_str = " ".join(extra_ldflags)

    # Build liblitenpu.a with matching sanitizer instrumentation + mock:// backend.
    make_cmd = [
        "make",
        "-C",
        str(_REPO_ROOT / "driver"),
        "-j",
        str(max(2, min(8, os.cpu_count() or 2))),
        f"CC={cc}",
        f"OUT_DIR={drv_out}",
        "LITENPU_ENABLE_MOCK_BACKEND=1",
        f"EXTRA_CFLAGS={cflags_str}",
        f"EXTRA_LDFLAGS={ldflags_str}",
        str(drv_out / "liblitenpu.a"),
    ]
    res = subprocess.run(make_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"driver build ({variant}) failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    # Compile adapters/common/litenpu_moe_cache.c + probe harness with strict -Wall -Wextra -Werror.
    compile_cmd = [
        cc,
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_cflags,
        "-I",
        str(_REPO_ROOT / "driver" / "include"),
        "-I",
        str(_REPO_ROOT / "adapters" / "common"),
        str(_REPO_ROOT / "adapters" / "common" / "litenpu_moe_cache.c"),
        str(probe_c),
        str(drv_out / "liblitenpu.a"),
        "-pthread",
        "-lm",
        *extra_ldflags,
        "-o",
        str(probe_bin),
    ]
    res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"probe compile ({variant}) failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    run_env = os.environ.copy()
    run_env.pop("LITENPU_MOE_SCHED_MODE", None)
    run_env.pop("LITENPU_MOE_NPU_CAP", None)
    if variant == "asan":
        run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=1"
        run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    elif variant == "tsan":
        run_env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"

    run_res = subprocess.run(
        [str(probe_bin)],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if run_res.returncode != 0:
        raise AssertionError(
            f"probe run ({variant}) failed (rc={run_res.returncode}):\n"
            f"STDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
        )
    return run_res.stdout


class TestMoESlabCacheWP6A(unittest.TestCase):
    def test_01_strict_c99_o2_release(self) -> None:
        out = _build_and_run_probe("release_o2", ["-O2"], [])
        self.assertIn("ALL_WP6A_MOE_CACHE_PROBES_OK", out)

    def test_02_asan_ubsan(self) -> None:
        out = _build_and_run_probe(
            "asan",
            ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
            ["-fsanitize=address,undefined"],
        )
        self.assertIn("ALL_WP6A_MOE_CACHE_PROBES_OK", out)

    def test_03_tsan_concurrency(self) -> None:
        out = _build_and_run_probe(
            "tsan",
            ["-O1", "-g", "-fsanitize=thread", "-fno-omit-frame-pointer"],
            ["-fsanitize=thread"],
        )
        self.assertIn("ALL_WP6A_MOE_CACHE_PROBES_OK", out)

    def test_04_offline_replay_simulator(self) -> None:
        # 1. Verify numerical stability at 10,000,000 steps.
        sc = 0.0
        has = False
        for step in (1, 1000, 100000, 10000000):
            sc = moe_cache_replay.stable_decay_lfu_update(sc, has, step, 32.0)
            has = True
        self.assertTrue(sc > 0.0 and sc < 1e9)

        # 2. Verify Per-Layer Decayed LFU (half=32) outperforms Global LRU under low capacity.
        sweep = moe_cache_replay.run_sweep(
            model_name="olmoe-1b-7b",
            num_tokens=160,
            capacities_mib=[256, 2048],
            num_cards=1,
            half_lives=[32.0],
            zipf_alpha=1.25,
            topic_shift=64,
            seed=7,
        )
        low_cap = sweep["capacities"][0]
        self.assertEqual(low_cap["vram_mib_per_card"], 256)
        self.assertGreater(
            low_cap["per_layer_lfu_by_half"]["32"],
            low_cap["global_lru_hit_rate"] + 0.10,
            f"Expected Per-Layer Decayed LFU >> Global LRU at 256 MiB, got {low_cap}",
        )

        # 3. Verify summary JSON generated under $LITENPU_BUILD_DIR.
        summary_path = Path(get_build_dir()) / "moe_cache_replay_summary.json"
        if not summary_path.is_file():
            rc = moe_cache_replay.main(["--models", "olmoe-1b-7b", "--tokens", "128", "--cards", "1"])
            self.assertEqual(rc, 0)
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(data["recommended_defaults"]["decay_half_life"], 32)
        self.assertTrue(len(data["sweeps"]) >= 1)


if __name__ == "__main__":
    unittest.main()
