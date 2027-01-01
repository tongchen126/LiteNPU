/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Framework-agnostic, per-device MoE Slab Cache Engine (Stage 6 / WP6A).
 * Zero global mutable state; includes ONLY public `litenpu.h`, own-directory
 * headers, and standard C/POSIX headers.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#define LITENPU_MOE_HAS_C11_ATOMICS 1
#else
#define LITENPU_MOE_HAS_C11_ATOMICS 0
#endif

#include "litenpu_moe_cache.h"

/* Portable TSAN-Clean Atomic Helpers (C11 `<stdatomic.h>` or GCC/Clang `__atomic_*`) ----------- */

#if LITENPU_MOE_HAS_C11_ATOMICS
typedef _Atomic uint32_t moe_atomic_u32_t;
typedef _Atomic uint64_t moe_atomic_u64_t;

static inline uint32_t moe_a32_load(const moe_atomic_u32_t *p)
{
    return atomic_load_explicit((moe_atomic_u32_t *)p, memory_order_acquire);
}

static inline void moe_a32_store(moe_atomic_u32_t *p, uint32_t v)
{
    atomic_store_explicit(p, v, memory_order_release);
}

static inline uint32_t moe_a32_fetch_add(moe_atomic_u32_t *p, uint32_t v)
{
    return atomic_fetch_add_explicit(p, v, memory_order_acq_rel);
}

static inline uint32_t moe_a32_fetch_sub(moe_atomic_u32_t *p, uint32_t v)
{
    return atomic_fetch_sub_explicit(p, v, memory_order_acq_rel);
}

static inline uint64_t moe_a64_load(const moe_atomic_u64_t *p)
{
    return atomic_load_explicit((moe_atomic_u64_t *)p, memory_order_acquire);
}

static inline void moe_a64_store(moe_atomic_u64_t *p, uint64_t v)
{
    atomic_store_explicit(p, v, memory_order_release);
}

static inline uint64_t moe_a64_fetch_add(moe_atomic_u64_t *p, uint64_t v)
{
    return atomic_fetch_add_explicit(p, v, memory_order_acq_rel);
}
#else
typedef uint32_t moe_atomic_u32_t;
typedef uint64_t moe_atomic_u64_t;

static inline uint32_t moe_a32_load(const moe_atomic_u32_t *p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void moe_a32_store(moe_atomic_u32_t *p, uint32_t v)
{
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

static inline uint32_t moe_a32_fetch_add(moe_atomic_u32_t *p, uint32_t v)
{
    return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
}

static inline uint32_t moe_a32_fetch_sub(moe_atomic_u32_t *p, uint32_t v)
{
    return __atomic_fetch_sub(p, v, __ATOMIC_ACQ_REL);
}

static inline uint64_t moe_a64_load(const moe_atomic_u64_t *p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void moe_a64_store(moe_atomic_u64_t *p, uint64_t v)
{
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

static inline uint64_t moe_a64_fetch_add(moe_atomic_u64_t *p, uint64_t v)
{
    return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
}
#endif

/* Internal Data Structures --------------------------------------------------------------------- */

typedef enum {
    MOE_INT_MODE_DECODE             = 0,
    MOE_INT_MODE_PREFILL_TRANSITION = 1,
    MOE_INT_MODE_PREFILL            = 2,
    MOE_INT_MODE_DECODE_TRANSITION  = 3,
    MOE_INT_MODE_SHUTDOWN           = 4
} moe_internal_mode_t;

typedef enum {
    MOE_SLOT_EMPTY   = 0,
    MOE_SLOT_LOADING = 1,
    MOE_SLOT_READY   = 2
} moe_slot_state_t;

typedef struct {
    uint32_t                slot_idx;
    uint32_t                slab_bo_idx;
    uint64_t                slot_offset;
    int32_t                 home_layer;   /* -1 for remainder slots beyond L * S_layer */
    int32_t                 layer_id;     /* Currently resident layer (-1 if empty) */
    int32_t                 expert_id;    /* Currently resident expert (-1 if empty) */
    moe_slot_state_t        state;
    bool                    borrowed_by_prefill;
    moe_atomic_u32_t        in_flight_refs;
    litenpu_moe_slot_meta_t meta;
} moe_slot_t;

typedef struct {
    pthread_mutex_t lock;
    uint32_t        slot_begin;
    uint32_t        slot_count;
    int32_t        *expert_to_slot; /* length = experts_per_layer, -1 = not resident */
    double         *use_score;      /* length = experts_per_layer */
    uint8_t        *has_use;        /* length = experts_per_layer */
    uint64_t        layer_step;
} moe_layer_state_t;

typedef struct {
    uint32_t layer_id;
    uint32_t expert_id;
} moe_promo_req_t;

typedef struct {
    litenpu_bo_t           *bo;
    int32_t                 layer_id;
    int32_t                 expert_id;
    moe_atomic_u32_t        in_flight_refs;
    litenpu_moe_slot_meta_t meta;
} moe_ping_pong_slot_t;

struct litenpu_moe_cache {
    litenpu_device_t        *dev;

    /* Immutable geometry & capacity metadata */
    uint64_t                 vram_total_bytes;
    uint64_t                 vram_free_at_create;
    uint64_t                 vram_budget_bytes;
    uint64_t                 allocated_slab_bytes;
    uint64_t                 ping_pong_bytes;
    uint64_t                 slot_stride;
    uint64_t                 bo_chunk_bytes;
    uint64_t                 io_chunk_bytes;
    uint32_t                 bo_alloc_flags;
    uint32_t                 num_slab_bos;
    uint32_t                 slots_per_bo;
    uint32_t                 total_slots;
    uint32_t                 num_layers;
    uint32_t                 experts_per_layer;
    uint32_t                 decode_slots_per_layer;
    uint32_t                 ping_pong_slots;
    size_t                   meta_super_scale_floats;
    size_t                   meta_subblock_bias_floats;
    double                   decay_half_life;
    uint32_t                 promote_interval_tokens;
    bool                     no_promote_throttle;

    /* Callback */
    litenpu_moe_repack_fn    repack_fn;
    void                    *repack_user_ctx;

    /* Fiddler per-instance scheduler config (zero globals) */
    pthread_mutex_t          sched_mutex;
    litenpu_moe_sched_mode_t sched_mode;
    bool                     has_npu_cap_override;
    uint32_t                 npu_cap_override;

    /* Multi-BO Slab Pool */
    litenpu_bo_t           **slab_bos;
    moe_slot_t              *slots;

    /* Reserved 2-slot Ping-Pong Staging BOs */
    pthread_mutex_t          ping_pong_mutex;
    moe_ping_pong_slot_t     ping_pong[LITENPU_MOE_PING_PONG_SLOTS];

    /* Per-layer decode partitions */
    moe_layer_state_t       *layers;
    uint32_t                 num_layers_inited;

    /* Mode synchronization & drain signaling (strict lock hierarchy: mode_rwlock -> layer/prefill -> promo -> drain) */
    pthread_rwlock_t         mode_rwlock;
    moe_internal_mode_t      mode;
    uint32_t                 prefill_layer;
    pthread_mutex_t          prefill_mutex;
    int32_t                 *prefill_expert_to_slot; /* length = experts_per_layer */

    moe_atomic_u32_t         total_decode_pins;
    moe_atomic_u32_t         total_prefill_pins;
    moe_atomic_u32_t         bg_in_flight;
    pthread_mutex_t          drain_mutex;
    pthread_cond_t           drain_cond;

    /* Global decode token counter & rate-limit tracker */
    moe_atomic_u64_t         global_token_step;
    moe_atomic_u64_t         last_promoted_token;
    moe_atomic_u32_t         has_promoted_any;

    /* Optional per-device background promotion worker */
    bool                     bg_worker_enabled;
    bool                     bg_worker_started;
    pthread_t                bg_thread;
    pthread_mutex_t          promo_mutex;
    pthread_cond_t           promo_cond;
    pthread_cond_t           promo_idle_cond;
    moe_promo_req_t         *promo_queue;
    uint32_t                 promo_cap;
    uint32_t                 promo_head;
    uint32_t                 promo_tail;
    uint32_t                 promo_count;
    bool                     promo_stop;
    bool                     bg_working;
    void                    *bg_staging_buf;

    /* Per-instance lock-free statistics */
    moe_atomic_u64_t         stat_decode_lookups;
    moe_atomic_u64_t         stat_decode_hits;
    moe_atomic_u64_t         stat_decode_misses;
    moe_atomic_u64_t         stat_prefill_lookups;
    moe_atomic_u64_t         stat_prefill_hits;
    moe_atomic_u64_t         stat_prefill_loads;
    moe_atomic_u64_t         stat_ping_pong_loads;
    moe_atomic_u64_t         stat_bg_enqueued;
    moe_atomic_u64_t         stat_bg_completed;
    moe_atomic_u64_t         stat_bg_dropped;
    moe_atomic_u64_t         stat_evictions;
    moe_atomic_u64_t         stat_evictions_skipped_pinned;
    moe_atomic_u64_t         stat_bo_write_chunks;
    moe_atomic_u64_t         stat_bo_write_bytes;
};

/* Internal Utility Helpers --------------------------------------------------------------------- */

static uint64_t moe_align_up_u64(uint64_t val, uint64_t align)
{
    uint64_t rem;
    if (align <= 1ULL) {
        return val;
    }
    rem = val % align;
    if (rem == 0ULL) {
        return val;
    }
    if (val > (~(uint64_t)0ULL) - (align - rem)) {
        return 0ULL; /* overflow sentinel */
    }
    return val + (align - rem);
}

static uint64_t moe_mul_pct_u64(uint64_t val, uint64_t pct)
{
    return (val / 100ULL) * pct + ((val % 100ULL) * pct) / 100ULL;
}

static int moe_ascii_casecmp(const char *a, const char *b)
{
    while (*a != '\0' && *b != '\0') {
        int ca = tolower((unsigned char)*a);
        int cb = tolower((unsigned char)*b);
        if (ca != cb) {
            return ca - cb;
        }
        ++a;
        ++b;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static bool moe_parse_u32_strict(const char *s, uint32_t *out)
{
    uint64_t val = 0ULL;
    size_t i = 0u;
    if (s == NULL || s[0] == '\0' || out == NULL) {
        return false;
    }
    while (s[i] == ' ' || s[i] == '\t') {
        ++i;
    }
    if (s[i] < '0' || s[i] > '9') {
        return false;
    }
    while (s[i] >= '0' && s[i] <= '9') {
        val = val * 10ULL + (uint64_t)(s[i] - '0');
        if (val > (uint64_t)UINT32_MAX) {
            return false;
        }
        ++i;
    }
    while (s[i] == ' ' || s[i] == '\t') {
        ++i;
    }
    if (s[i] != '\0') {
        return false;
    }
    *out = (uint32_t)val;
    return true;
}

static int moe_init_slot_meta_storage(
    litenpu_moe_slot_meta_t *meta,
    size_t                   super_scale_floats,
    size_t                   subblock_bias_floats)
{
    memset(meta, 0, sizeof(*meta));
    if (super_scale_floats > 0u) {
        meta->super_scale = (float *)calloc(super_scale_floats, sizeof(float));
        if (meta->super_scale == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        meta->super_scale_cap = super_scale_floats;
    }
    if (subblock_bias_floats > 0u) {
        meta->subblock_bias = (float *)calloc(subblock_bias_floats, sizeof(float));
        if (meta->subblock_bias == NULL) {
            free(meta->super_scale);
            meta->super_scale = NULL;
            meta->super_scale_cap = 0u;
            return LITENPU_ERR_NO_MEM;
        }
        meta->subblock_bias_cap = subblock_bias_floats;
    }
    return LITENPU_OK;
}

static void moe_free_slot_meta_storage(litenpu_moe_slot_meta_t *meta)
{
    if (meta == NULL) {
        return;
    }
    free(meta->super_scale);
    free(meta->subblock_bias);
    memset(meta, 0, sizeof(*meta));
}

static void moe_reset_slot_meta_values(litenpu_moe_slot_meta_t *meta)
{
    float *ss = meta->super_scale;
    size_t ss_cap = meta->super_scale_cap;
    float *sb = meta->subblock_bias;
    size_t sb_cap = meta->subblock_bias_cap;

    memset(meta, 0, sizeof(*meta));
    meta->super_scale       = ss;
    meta->super_scale_cap   = ss_cap;
    meta->subblock_bias     = sb;
    meta->subblock_bias_cap = sb_cap;
}

static void moe_copy_meta_into_slot(
    litenpu_moe_slot_meta_t       *dst,
    const litenpu_moe_slot_meta_t *src)
{
    uint32_t i;
    moe_reset_slot_meta_values(dst);
    if (src == NULL) {
        return;
    }
    dst->gate_up_offset = src->gate_up_offset;
    dst->gate_up_bytes  = src->gate_up_bytes;
    dst->down_offset    = src->down_offset;
    dst->down_bytes     = src->down_bytes;
    for (i = 0u; i < LITENPU_MAX_CORES; ++i) {
        dst->shard_offsets[i] = src->shard_offsets[i];
        dst->shard_bytes[i]   = src->shard_bytes[i];
    }
    dst->num_shards = src->num_shards;
    dst->flags      = src->flags;
    dst->user_tag   = src->user_tag;

    if (src->super_scale != NULL && src->super_scale_len > 0u && dst->super_scale != NULL) {
        size_t n = (src->super_scale_len <= dst->super_scale_cap)
                       ? src->super_scale_len
                       : dst->super_scale_cap;
        memcpy(dst->super_scale, src->super_scale, n * sizeof(float));
        dst->super_scale_len = n;
    }
    if (src->subblock_bias != NULL && src->subblock_bias_len > 0u && dst->subblock_bias != NULL) {
        size_t n = (src->subblock_bias_len <= dst->subblock_bias_cap)
                       ? src->subblock_bias_len
                       : dst->subblock_bias_cap;
        memcpy(dst->subblock_bias, src->subblock_bias, n * sizeof(float));
        dst->subblock_bias_len = n;
    }
}

static void moe_signal_drain(litenpu_moe_cache_t *cache)
{
    pthread_mutex_lock(&cache->drain_mutex);
    pthread_cond_broadcast(&cache->drain_cond);
    pthread_mutex_unlock(&cache->drain_mutex);
}

static void moe_fill_pin_from_slab_slot(
    litenpu_moe_cache_t    *cache,
    const moe_slot_t       *slot,
    uint32_t                layer_id,
    uint32_t                expert_id,
    bool                    is_prefill,
    litenpu_moe_slot_pin_t *pin_out)
{
    pin_out->slab_bo      = cache->slab_bos[slot->slab_bo_idx];
    pin_out->slot_offset  = slot->slot_offset;
    pin_out->slab_bo_idx  = slot->slab_bo_idx;
    pin_out->slot_idx     = slot->slot_idx;
    pin_out->layer_id     = layer_id;
    pin_out->expert_id    = expert_id;
    pin_out->meta         = &slot->meta;
    pin_out->is_ping_pong = false;
    pin_out->is_prefill   = is_prefill;
}

/* Chunked BO I/O Helpers ----------------------------------------------------------------------- */

int litenpu_moe_cache_bo_write_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes,
    uint64_t          max_chunk_bytes,
    uint64_t         *chunks_out)
{
    uint64_t chunk_cap;
    uint64_t written = 0ULL;
    uint64_t chunks = 0ULL;
    const uint8_t *src = (const uint8_t *)src_host;

    if (dev == NULL || bo == NULL || src_host == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        if (chunks_out != NULL) {
            *chunks_out = 0ULL;
        }
        return LITENPU_OK;
    }
    if (dst_offset > (~(uint64_t)0ULL) - size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    chunk_cap = (max_chunk_bytes == 0ULL || max_chunk_bytes > LITENPU_MOE_MAX_IO_CHUNK_BYTES)
                    ? LITENPU_MOE_MAX_IO_CHUNK_BYTES
                    : max_chunk_bytes;
    /* Keep chunk boundary 64B-aligned for DMA/kernel BO offset rules. */
    if (chunk_cap > (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES) {
        chunk_cap -= (chunk_cap % (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES);
    }
    if (chunk_cap == 0ULL) {
        chunk_cap = (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES;
    }

    while (written < size_bytes) {
        uint64_t rem = size_bytes - written;
        uint64_t step = (rem < chunk_cap) ? rem : chunk_cap;
        int rc = litenpu_bo_write(dev, bo, dst_offset + written, src + written, step);
        if (rc != LITENPU_OK) {
            return rc;
        }
        written += step;
        ++chunks;
    }

    if (chunks_out != NULL) {
        *chunks_out = chunks;
    }
    return LITENPU_OK;
}

int litenpu_moe_cache_bo_read_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes,
    uint64_t          max_chunk_bytes)
{
    uint64_t chunk_cap;
    uint64_t done = 0ULL;
    uint8_t *dst = (uint8_t *)dst_host;

    if (dev == NULL || bo == NULL || dst_host == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_OK;
    }
    if (src_offset > (~(uint64_t)0ULL) - size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    chunk_cap = (max_chunk_bytes == 0ULL || max_chunk_bytes > LITENPU_MOE_MAX_IO_CHUNK_BYTES)
                    ? LITENPU_MOE_MAX_IO_CHUNK_BYTES
                    : max_chunk_bytes;
    if (chunk_cap > (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES) {
        chunk_cap -= (chunk_cap % (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES);
    }
    if (chunk_cap == 0ULL) {
        chunk_cap = (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES;
    }

    while (done < size_bytes) {
        uint64_t rem = size_bytes - done;
        uint64_t step = (rem < chunk_cap) ? rem : chunk_cap;
        int rc = litenpu_bo_read(dev, bo, src_offset + done, dst + done, step);
        if (rc != LITENPU_OK) {
            return rc;
        }
        done += step;
    }
    return LITENPU_OK;
}

/* Numerically Stable Decayed LFU Update -------------------------------------------------------- */

double litenpu_moe_decay_lfu_update(
    double   prev_score,
    bool     has_prev,
    uint64_t step,
    double   half_life)
{
    double eff_half = (half_life > 0.0) ? half_life : LITENPU_MOE_DEFAULT_DECAY_HALF;
    double y = (double)step / eff_half;
    double hi;
    double diff;

    if (!has_prev) {
        return y;
    }
    hi = (prev_score >= y) ? prev_score : y;
    diff = fabs(prev_score - y);
    if (diff > 54.0) {
        return hi;
    }
    return hi + log2(1.0 + exp2(-diff));
}

static double moe_layer_touch_expert_locked(
    litenpu_moe_cache_t *cache,
    moe_layer_state_t   *layer,
    uint32_t             expert_id)
{
    uint64_t step = moe_a64_load(&cache->global_token_step);
    if (step < layer->layer_step) {
        step = layer->layer_step;
    }
    layer->use_score[expert_id] = litenpu_moe_decay_lfu_update(
        layer->use_score[expert_id],
        layer->has_use[expert_id] != 0u,
        step,
        cache->decay_half_life);
    layer->has_use[expert_id] = 1u;
    return layer->use_score[expert_id];
}

/* Internal Promotion Queue Helpers ------------------------------------------------------------- */

static bool moe_should_enqueue_promotion_locked(
    litenpu_moe_cache_t     *cache,
    const moe_layer_state_t *layer,
    uint32_t                 expert_id)
{
    uint32_t i;
    double cand_score;
    bool has_cold_victim = false;

    if (layer->slot_count == 0u) {
        return false;
    }
    if (layer->expert_to_slot[expert_id] >= 0) {
        return false; /* already READY or LOADING */
    }
    cand_score = (layer->has_use[expert_id] != 0u) ? layer->use_score[expert_id] : -DBL_MAX;

    for (i = 0u; i < layer->slot_count; ++i) {
        const moe_slot_t *s = &cache->slots[layer->slot_begin + i];
        if (s->state == MOE_SLOT_EMPTY) {
            return true;
        }
        if (s->state == MOE_SLOT_READY && moe_a32_load(&s->in_flight_refs) == 0u) {
            double s_score = -DBL_MAX;
            if (s->expert_id >= 0 && (uint32_t)s->expert_id < cache->experts_per_layer &&
                layer->has_use[s->expert_id] != 0u) {
                s_score = layer->use_score[s->expert_id];
            }
            if (cand_score > s_score) {
                has_cold_victim = true;
                break;
            }
        }
    }
    return has_cold_victim;
}

static bool moe_try_enqueue_promotion(
    litenpu_moe_cache_t *cache,
    uint32_t             layer_id,
    uint32_t             expert_id)
{
    uint32_t i;
    uint64_t tok;
    bool enqueued = false;

    if (!cache->bg_worker_started || cache->repack_fn == NULL) {
        return false;
    }

    tok = moe_a64_load(&cache->global_token_step);
    pthread_mutex_lock(&cache->promo_mutex);
    if (cache->promo_stop) {
        pthread_mutex_unlock(&cache->promo_mutex);
        return false;
    }

    /* Rate-limit background promotions to prevent PCIe write contention against DDR reads. */
    if (!cache->no_promote_throttle && moe_a32_load(&cache->has_promoted_any) != 0u) {
        uint64_t last_tok = moe_a64_load(&cache->last_promoted_token);
        if (tok < last_tok || (tok - last_tok) < (uint64_t)cache->promote_interval_tokens) {
            pthread_mutex_unlock(&cache->promo_mutex);
            return false;
        }
    }

    /* Deduplicate against already queued items. */
    for (i = 0u; i < cache->promo_count; ++i) {
        uint32_t idx = (cache->promo_head + i) % cache->promo_cap;
        if (cache->promo_queue[idx].layer_id == layer_id &&
            cache->promo_queue[idx].expert_id == expert_id) {
            pthread_mutex_unlock(&cache->promo_mutex);
            return false;
        }
    }

    if (cache->promo_count < cache->promo_cap) {
        cache->promo_queue[cache->promo_tail].layer_id  = layer_id;
        cache->promo_queue[cache->promo_tail].expert_id = expert_id;
        cache->promo_tail = (cache->promo_tail + 1u) % cache->promo_cap;
        cache->promo_count += 1u;
        moe_a64_store(&cache->last_promoted_token, tok);
        moe_a32_store(&cache->has_promoted_any, 1u);
        moe_a64_fetch_add(&cache->stat_bg_enqueued, 1ULL);
        pthread_cond_signal(&cache->promo_cond);
        enqueued = true;
    } else {
        moe_a64_fetch_add(&cache->stat_bg_dropped, 1ULL);
    }
    pthread_mutex_unlock(&cache->promo_mutex);
    return enqueued;
}

/* Slot Selection & Upload Helper (Decode Partition) -------------------------------------------- */

/*
 * Reserve an empty or coldest unpinned victim slot inside `layer` under `layer->lock`.
 * Returns `slot_idx >= 0` on reservation (slot set to `MOE_SLOT_LOADING` and mapped),
 * or `-1` if no slot can be claimed (`already_ready_slot` / `already_loading` distinguish).
 */
static int32_t moe_reserve_decode_slot_locked(
    litenpu_moe_cache_t *cache,
    moe_layer_state_t   *layer,
    uint32_t             layer_id,
    uint32_t             expert_id,
    bool                 require_hotter,
    int32_t             *already_ready_slot_out,
    bool                *already_loading_out)
{
    int32_t existing;
    int32_t empty_slot = -1;
    int32_t victim_slot = -1;
    double victim_score = DBL_MAX;
    double cand_score;
    uint32_t i;
    bool saw_pinned = false;

    *already_ready_slot_out = -1;
    *already_loading_out    = false;

    if (layer->slot_count == 0u) {
        return -1;
    }

    existing = layer->expert_to_slot[expert_id];
    if (existing >= 0) {
        moe_slot_t *es = &cache->slots[existing];
        if (es->state == MOE_SLOT_READY) {
            *already_ready_slot_out = existing;
            return -1;
        }
        if (es->state == MOE_SLOT_LOADING) {
            *already_loading_out = true;
            return -1;
        }
    }

    cand_score = (layer->has_use[expert_id] != 0u) ? layer->use_score[expert_id] : -DBL_MAX;

    for (i = 0u; i < layer->slot_count; ++i) {
        uint32_t sidx = layer->slot_begin + i;
        moe_slot_t *s = &cache->slots[sidx];
        if (s->state == MOE_SLOT_EMPTY) {
            empty_slot = (int32_t)sidx;
            break;
        }
        if (s->state == MOE_SLOT_READY) {
            if (moe_a32_load(&s->in_flight_refs) > 0u) {
                saw_pinned = true;
                continue;
            }
            double s_score = -DBL_MAX;
            if (s->expert_id >= 0 && (uint32_t)s->expert_id < cache->experts_per_layer &&
                layer->has_use[s->expert_id] != 0u) {
                s_score = layer->use_score[s->expert_id];
            }
            if (victim_slot < 0 || s_score < victim_score) {
                victim_slot  = (int32_t)sidx;
                victim_score = s_score;
            }
        }
    }

    if (empty_slot >= 0) {
        moe_slot_t *s = &cache->slots[empty_slot];
        s->state     = MOE_SLOT_LOADING;
        s->layer_id  = (int32_t)layer_id;
        s->expert_id = (int32_t)expert_id;
        layer->expert_to_slot[expert_id] = empty_slot;
        return empty_slot;
    }

    if (victim_slot < 0) {
        if (saw_pinned) {
            moe_a64_fetch_add(&cache->stat_evictions_skipped_pinned, 1ULL);
        }
        return -1;
    }

    if (require_hotter && !(cand_score > victim_score)) {
        return -1;
    }

    {
        moe_slot_t *v = &cache->slots[victim_slot];
        if (v->expert_id >= 0 && (uint32_t)v->expert_id < cache->experts_per_layer) {
            layer->expert_to_slot[v->expert_id] = -1;
        }
        v->state     = MOE_SLOT_LOADING;
        v->layer_id  = (int32_t)layer_id;
        v->expert_id = (int32_t)expert_id;
        layer->expert_to_slot[expert_id] = victim_slot;
        moe_a64_fetch_add(&cache->stat_evictions, 1ULL);
    }
    return victim_slot;
}

/* Upload packed bytes into a reserved slot (caller owns exclusive LOADING access). */
static int moe_populate_and_upload_slot(
    litenpu_moe_cache_t           *cache,
    litenpu_bo_t                  *target_bo,
    uint64_t                       target_offset,
    uint32_t                       layer_id,
    uint32_t                       expert_id,
    void                          *staging_buf,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_meta_t       *slot_meta)
{
    int rc;
    uint64_t chunks = 0ULL;
    const void *upload_src = NULL;
    uint64_t upload_bytes = cache->slot_stride;

    if (opt_packed_data != NULL) {
        if (opt_packed_bytes == 0ULL || opt_packed_bytes > cache->slot_stride) {
            return LITENPU_ERR_BOUNDS;
        }
        moe_copy_meta_into_slot(slot_meta, opt_meta);
        if (opt_packed_bytes == cache->slot_stride) {
            upload_src = opt_packed_data;
            upload_bytes = cache->slot_stride;
        } else {
            /* Pad trailing bytes to full slot_stride in staging buffer. */
            if (staging_buf == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            memcpy(staging_buf, opt_packed_data, (size_t)opt_packed_bytes);
            memset((uint8_t *)staging_buf + opt_packed_bytes, 0,
                   (size_t)(cache->slot_stride - opt_packed_bytes));
            upload_src = staging_buf;
            upload_bytes = cache->slot_stride;
        }
    } else {
        if (cache->repack_fn == NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (staging_buf == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        moe_reset_slot_meta_values(slot_meta);
        rc = cache->repack_fn(
            cache->repack_user_ctx,
            layer_id,
            expert_id,
            staging_buf,
            cache->slot_stride,
            slot_meta);
        if (rc != LITENPU_OK) {
            return rc;
        }
        upload_src = staging_buf;
        upload_bytes = cache->slot_stride;
    }

    rc = litenpu_moe_cache_bo_write_chunked(
        cache->dev,
        target_bo,
        target_offset,
        upload_src,
        upload_bytes,
        cache->io_chunk_bytes,
        &chunks);
    if (rc == LITENPU_OK) {
        moe_a64_fetch_add(&cache->stat_bo_write_chunks, chunks);
        moe_a64_fetch_add(&cache->stat_bo_write_bytes, upload_bytes);
    }
    return rc;
}

/* Background Promotion Worker Thread ----------------------------------------------------------- */

static void *moe_bg_worker_main(void *arg)
{
    litenpu_moe_cache_t *cache = (litenpu_moe_cache_t *)arg;

    for (;;) {
        moe_promo_req_t req;
        int32_t reserved_slot = -1;
        int32_t already_ready = -1;
        bool already_loading = false;
        int rc;

        pthread_mutex_lock(&cache->promo_mutex);
        while (!cache->promo_stop && cache->promo_count == 0u) {
            cache->bg_working = false;
            pthread_cond_broadcast(&cache->promo_idle_cond);
            pthread_cond_wait(&cache->promo_cond, &cache->promo_mutex);
        }
        if (cache->promo_stop) {
            cache->bg_working = false;
            pthread_cond_broadcast(&cache->promo_idle_cond);
            pthread_mutex_unlock(&cache->promo_mutex);
            break;
        }
        req = cache->promo_queue[cache->promo_head];
        cache->promo_head = (cache->promo_head + 1u) % cache->promo_cap;
        cache->promo_count -= 1u;
        cache->bg_working = true;
        pthread_mutex_unlock(&cache->promo_mutex);

        /* Step 1: Enter DECODE read section and reserve a victim slot. */
        pthread_rwlock_rdlock(&cache->mode_rwlock);
        if (cache->mode != MOE_INT_MODE_DECODE ||
            req.layer_id >= cache->num_layers ||
            req.expert_id >= cache->experts_per_layer) {
            pthread_rwlock_unlock(&cache->mode_rwlock);
            continue;
        }

        moe_a32_fetch_add(&cache->bg_in_flight, 1u);
        {
            moe_layer_state_t *layer = &cache->layers[req.layer_id];
            pthread_mutex_lock(&layer->lock);
            reserved_slot = moe_reserve_decode_slot_locked(
                cache, layer, req.layer_id, req.expert_id,
                true /* require_hotter */,
                &already_ready, &already_loading);
            pthread_mutex_unlock(&layer->lock);
        }
        /* Release mode_rwlock BEFORE slow repack + PCIe BO write; begin_prefill waits on bg_in_flight == 0. */
        pthread_rwlock_unlock(&cache->mode_rwlock);

        if (reserved_slot < 0) {
            if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            continue;
        }

        /* Step 2: Repack + chunked BO upload with exclusive ownership of LOADING slot. */
        {
            moe_slot_t *slot = &cache->slots[reserved_slot];
            rc = moe_populate_and_upload_slot(
                cache,
                cache->slab_bos[slot->slab_bo_idx],
                slot->slot_offset,
                req.layer_id,
                req.expert_id,
                cache->bg_staging_buf,
                NULL, 0ULL, NULL,
                &slot->meta);

            /* Step 3: Publish READY or roll back to EMPTY under layer->lock. */
            {
                moe_layer_state_t *layer = &cache->layers[req.layer_id];
                pthread_mutex_lock(&layer->lock);
                if (rc == LITENPU_OK) {
                    slot->state = MOE_SLOT_READY;
                    moe_a64_fetch_add(&cache->stat_bg_completed, 1ULL);
                } else {
                    if (layer->expert_to_slot[req.expert_id] == reserved_slot) {
                        layer->expert_to_slot[req.expert_id] = -1;
                    }
                    slot->state     = MOE_SLOT_EMPTY;
                    slot->layer_id  = -1;
                    slot->expert_id = -1;
                    moe_a64_fetch_add(&cache->stat_bg_dropped, 1ULL);
                }
                pthread_mutex_unlock(&layer->lock);
            }
        }

        if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
            moe_signal_drain(cache);
        }
    }

    return NULL;
}

/* Public Lifecycle & Query APIs ---------------------------------------------------------------- */

void litenpu_moe_cache_cfg_init_default(litenpu_moe_cache_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->decay_half_life         = LITENPU_MOE_DEFAULT_DECAY_HALF;
    cfg->promote_interval_tokens = LITENPU_MOE_DEFAULT_PROMOTE_INTERVAL;
    cfg->no_promote_throttle     = false;
    cfg->enable_bg_worker        = true;
    cfg->reserve_ping_pong       = true;
    cfg->ignore_env_overrides    = false;
    cfg->promo_queue_cap         = LITENPU_MOE_DEFAULT_PROMO_QUEUE_CAP;
    cfg->sched_mode              = LITENPU_MOE_SCHED_AUTO;
}

static void moe_apply_env_overrides(
    litenpu_moe_cache_t           *cache,
    const litenpu_moe_cache_cfg_t *cfg)
{
    cache->sched_mode           = cfg->sched_mode;
    cache->has_npu_cap_override = false;
    cache->npu_cap_override     = 0u;

    if (cfg->ignore_env_overrides) {
        return;
    }

    {
        const char *mode_env = getenv("LITENPU_MOE_SCHED_MODE");
        if (mode_env != NULL && mode_env[0] != '\0') {
            if (moe_ascii_casecmp(mode_env, "auto") == 0) {
                cache->sched_mode = LITENPU_MOE_SCHED_AUTO;
            } else if (moe_ascii_casecmp(mode_env, "additive") == 0) {
                cache->sched_mode = LITENPU_MOE_SCHED_ADDITIVE;
            } else if (moe_ascii_casecmp(mode_env, "npu_first") == 0 ||
                       moe_ascii_casecmp(mode_env, "npu-first") == 0) {
                cache->sched_mode = LITENPU_MOE_SCHED_NPU_FIRST;
            }
        }
    }

    {
        const char *cap_env = getenv("LITENPU_MOE_NPU_CAP");
        uint32_t cap_val = 0u;
        if (cap_env != NULL && cap_env[0] != '\0' && moe_parse_u32_strict(cap_env, &cap_val)) {
            cache->has_npu_cap_override = true;
            cache->npu_cap_override     = cap_val;
        }
    }
}

int litenpu_moe_cache_create(
    litenpu_device_t              *dev,
    const litenpu_moe_cache_cfg_t *cfg,
    litenpu_moe_cache_t          **cache_out)
{
    litenpu_hw_info_t hw_info;
    litenpu_device_info_t dev_info;
    litenpu_bo_alloc_caps_t bo_caps;
    litenpu_moe_cache_t *c = NULL;
    uint64_t vram_total;
    uint64_t vram_free;
    uint64_t auto_budget;
    uint64_t budget;
    uint64_t align;
    uint64_t slot_stride;
    uint64_t slab_budget;
    uint64_t bo_chunk_bytes;
    uint64_t io_chunk_bytes;
    uint64_t max_needed_slots;
    uint64_t affordable_slots;
    uint64_t slots_per_bo_u64;
    uint32_t bo_flags;
    uint32_t i;
    int rc;

    if (dev == NULL || cfg == NULL || cache_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *cache_out = NULL;

    if (cfg->num_layers == 0u || cfg->experts_per_layer == 0u || cfg->slot_stride == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg->sched_mode != LITENPU_MOE_SCHED_AUTO &&
        cfg->sched_mode != LITENPU_MOE_SCHED_ADDITIVE &&
        cfg->sched_mode != LITENPU_MOE_SCHED_NPU_FIRST) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Dynamic hardware memory & BO capability queries (never hardcode 2 GiB). */
    memset(&hw_info, 0, sizeof(hw_info));
    memset(&dev_info, 0, sizeof(dev_info));
    memset(&bo_caps, 0, sizeof(bo_caps));

    rc = litenpu_get_hw_info(dev, &hw_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_get_device_info(dev, &dev_info);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = litenpu_bo_alloc_caps(dev, &bo_caps);
    if (rc != LITENPU_OK) {
        return rc;
    }

    vram_total = (hw_info.vram_bytes > 0ULL) ? hw_info.vram_bytes : dev_info.mem_total_bytes;
    vram_free  = (dev_info.mem_free_bytes > 0ULL) ? dev_info.mem_free_bytes : vram_total;

    align = (uint64_t)LITENPU_MOE_CACHE_ALIGN_BYTES;
    if ((uint64_t)bo_caps.min_align_bytes > align) {
        align = (uint64_t)bo_caps.min_align_bytes;
    }
    slot_stride = moe_align_up_u64(cfg->slot_stride, align);
    if (slot_stride == 0ULL) {
        return LITENPU_ERR_BOUNDS;
    }

    {
        uint64_t free85 = moe_mul_pct_u64(vram_free, 85ULL);
        uint64_t tot88  = moe_mul_pct_u64(vram_total, 88ULL);
        uint64_t base_auto = (free85 < tot88) ? free85 : tot88;
        auto_budget = (base_auto > cfg->reserved_vram_bytes)
                          ? (base_auto - cfg->reserved_vram_bytes)
                          : 0ULL;
    }

    if (cfg->vram_budget_bytes > 0ULL) {
        uint64_t free_after_res = (vram_free > cfg->reserved_vram_bytes)
                                      ? (vram_free - cfg->reserved_vram_bytes)
                                      : 0ULL;
        uint64_t free92 = moe_mul_pct_u64(vram_free, 92ULL);
        uint64_t safe_cap = (free_after_res < free92) ? free_after_res : free92;
        budget = (cfg->vram_budget_bytes < safe_cap) ? cfg->vram_budget_bytes : safe_cap;
    } else {
        budget = auto_budget;
    }

    bo_chunk_bytes = (cfg->max_bo_chunk_bytes > 0ULL)
                         ? cfg->max_bo_chunk_bytes
                         : LITENPU_MOE_DEFAULT_BO_CHUNK_BYTES;
    if (bo_caps.max_alloc_bytes > 0ULL && bo_chunk_bytes > bo_caps.max_alloc_bytes) {
        bo_chunk_bytes = bo_caps.max_alloc_bytes;
    }
    if (bo_chunk_bytes < slot_stride) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }

    io_chunk_bytes = (cfg->max_io_chunk_bytes > 0ULL &&
                      cfg->max_io_chunk_bytes <= LITENPU_MOE_MAX_IO_CHUNK_BYTES)
                         ? cfg->max_io_chunk_bytes
                         : LITENPU_MOE_MAX_IO_CHUNK_BYTES;
    if (io_chunk_bytes > align) {
        io_chunk_bytes -= (io_chunk_bytes % align);
    }

    bo_flags = ((bo_caps.supported_alloc_flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u)
                   ? (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY
                   : 0u;

    c = (litenpu_moe_cache_t *)calloc(1u, sizeof(*c));
    if (c == NULL) {
        return LITENPU_ERR_NO_MEM;
    }

    c->dev                       = dev;
    c->vram_total_bytes          = vram_total;
    c->vram_free_at_create       = vram_free;
    c->vram_budget_bytes         = budget;
    c->slot_stride               = slot_stride;
    c->bo_chunk_bytes            = bo_chunk_bytes;
    c->io_chunk_bytes            = io_chunk_bytes;
    c->bo_alloc_flags            = bo_flags;
    c->num_layers                = cfg->num_layers;
    c->experts_per_layer         = cfg->experts_per_layer;
    c->meta_super_scale_floats   = cfg->meta_super_scale_floats;
    c->meta_subblock_bias_floats = cfg->meta_subblock_bias_floats;
    c->decay_half_life           = (cfg->decay_half_life > 0.0)
                                       ? cfg->decay_half_life
                                       : LITENPU_MOE_DEFAULT_DECAY_HALF;
    c->no_promote_throttle       = cfg->no_promote_throttle;
    c->promote_interval_tokens   = (cfg->promote_interval_tokens > 0u)
                                       ? cfg->promote_interval_tokens
                                       : LITENPU_MOE_DEFAULT_PROMOTE_INTERVAL;
    c->repack_fn                 = cfg->repack_fn;
    c->repack_user_ctx           = cfg->repack_user_ctx;
    c->mode                      = MOE_INT_MODE_DECODE;
    c->promo_cap                 = (cfg->promo_queue_cap > 0u)
                                       ? cfg->promo_queue_cap
                                       : LITENPU_MOE_DEFAULT_PROMO_QUEUE_CAP;

    moe_apply_env_overrides(c, cfg);

    if (pthread_rwlock_init(&c->mode_rwlock, NULL) != 0 ||
        pthread_mutex_init(&c->sched_mutex, NULL) != 0 ||
        pthread_mutex_init(&c->ping_pong_mutex, NULL) != 0 ||
        pthread_mutex_init(&c->prefill_mutex, NULL) != 0 ||
        pthread_mutex_init(&c->drain_mutex, NULL) != 0 ||
        pthread_cond_init(&c->drain_cond, NULL) != 0 ||
        pthread_mutex_init(&c->promo_mutex, NULL) != 0 ||
        pthread_cond_init(&c->promo_cond, NULL) != 0 ||
        pthread_cond_init(&c->promo_idle_cond, NULL) != 0) {
        free(c);
        return LITENPU_ERR_NO_MEM;
    }

    /* Step 1: Reserve 2-slot Ping-Pong Staging BO pair (if requested and budget allows). */
    slab_budget = budget;
    if (cfg->reserve_ping_pong && slab_budget >= (uint64_t)LITENPU_MOE_PING_PONG_SLOTS * slot_stride) {
        uint32_t allocated_pp = 0u;
        for (i = 0u; i < LITENPU_MOE_PING_PONG_SLOTS; ++i) {
            rc = litenpu_bo_alloc_ex(
                dev, LITENPU_BO_WEIGHTS, slot_stride, align, bo_flags, &c->ping_pong[i].bo);
            if (rc != LITENPU_OK) {
                break;
            }
            rc = moe_init_slot_meta_storage(
                &c->ping_pong[i].meta,
                c->meta_super_scale_floats,
                c->meta_subblock_bias_floats);
            if (rc != LITENPU_OK) {
                (void)litenpu_bo_free(dev, c->ping_pong[i].bo);
                c->ping_pong[i].bo = NULL;
                break;
            }
            c->ping_pong[i].layer_id  = -1;
            c->ping_pong[i].expert_id = -1;
            moe_a32_store(&c->ping_pong[i].in_flight_refs, 0u);
            ++allocated_pp;
        }
        if (allocated_pp == LITENPU_MOE_PING_PONG_SLOTS) {
            c->ping_pong_slots = LITENPU_MOE_PING_PONG_SLOTS;
            c->ping_pong_bytes = (uint64_t)LITENPU_MOE_PING_PONG_SLOTS * slot_stride;
            slab_budget -= c->ping_pong_bytes;
        } else {
            for (i = 0u; i < allocated_pp; ++i) {
                moe_free_slot_meta_storage(&c->ping_pong[i].meta);
                (void)litenpu_bo_free(dev, c->ping_pong[i].bo);
                c->ping_pong[i].bo = NULL;
            }
            c->ping_pong_slots = 0u;
            c->ping_pong_bytes = 0ULL;
        }
    }

    /* Step 2: Allocate chunked multi-BO Slab Pool. */
    slots_per_bo_u64 = bo_chunk_bytes / slot_stride;
    if (slots_per_bo_u64 > (uint64_t)UINT32_MAX) {
        slots_per_bo_u64 = (uint64_t)UINT32_MAX;
    }
    c->slots_per_bo = (uint32_t)slots_per_bo_u64;

    max_needed_slots = (uint64_t)cfg->num_layers * (uint64_t)cfg->experts_per_layer;
    affordable_slots = slab_budget / slot_stride;
    if (affordable_slots > max_needed_slots) {
        affordable_slots = max_needed_slots;
    }
    if (affordable_slots > (uint64_t)UINT32_MAX) {
        affordable_slots = (uint64_t)UINT32_MAX;
    }
    c->total_slots = (uint32_t)affordable_slots;

    if (c->total_slots == 0u && c->ping_pong_slots == 0u) {
        litenpu_moe_cache_destroy(c);
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }

    if (c->total_slots > 0u) {
        uint32_t desired_bos = (c->total_slots + c->slots_per_bo - 1u) / c->slots_per_bo;
        uint32_t actual_slots = 0u;
        uint32_t actual_bos = 0u;

        c->slab_bos = (litenpu_bo_t **)calloc(desired_bos, sizeof(litenpu_bo_t *));
        if (c->slab_bos == NULL) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }

        for (i = 0u; i < desired_bos; ++i) {
            uint32_t rem = c->total_slots - actual_slots;
            uint32_t n_in_bo = (rem < c->slots_per_bo) ? rem : c->slots_per_bo;
            uint64_t bo_bytes = (uint64_t)n_in_bo * slot_stride;
            litenpu_bo_t *bo = NULL;

            rc = litenpu_bo_alloc_ex(dev, LITENPU_BO_WEIGHTS, bo_bytes, align, bo_flags, &bo);
            if (rc != LITENPU_OK) {
                /* Stop cleanly if VRAM is fragmented; keep whatever BOs succeeded. */
                break;
            }
            c->slab_bos[actual_bos] = bo;
            ++actual_bos;
            actual_slots += n_in_bo;
            c->allocated_slab_bytes += bo_bytes;
        }

        c->num_slab_bos = actual_bos;
        c->total_slots  = actual_slots;

        if (c->total_slots == 0u && c->ping_pong_slots == 0u) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }
    }

    c->decode_slots_per_layer = (c->num_layers > 0u) ? (c->total_slots / c->num_layers) : 0u;

    /* Step 3: Initialize per-slot descriptors and pre-allocated host metadata. */
    if (c->total_slots > 0u) {
        c->slots = (moe_slot_t *)calloc(c->total_slots, sizeof(moe_slot_t));
        if (c->slots == NULL) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }
        for (i = 0u; i < c->total_slots; ++i) {
            moe_slot_t *s = &c->slots[i];
            s->slot_idx    = i;
            s->slab_bo_idx = i / c->slots_per_bo;
            s->slot_offset = (uint64_t)(i % c->slots_per_bo) * slot_stride;
            if (c->decode_slots_per_layer > 0u &&
                i < c->num_layers * c->decode_slots_per_layer) {
                s->home_layer = (int32_t)(i / c->decode_slots_per_layer);
            } else {
                s->home_layer = -1;
            }
            s->layer_id  = -1;
            s->expert_id = -1;
            s->state     = MOE_SLOT_EMPTY;
            moe_a32_store(&s->in_flight_refs, 0u);
            rc = moe_init_slot_meta_storage(
                &s->meta,
                c->meta_super_scale_floats,
                c->meta_subblock_bias_floats);
            if (rc != LITENPU_OK) {
                litenpu_moe_cache_destroy(c);
                return rc;
            }
        }
    }

    /* Step 4: Initialize per-layer partitions & prefill map. */
    c->layers = (moe_layer_state_t *)calloc(c->num_layers, sizeof(moe_layer_state_t));
    c->prefill_expert_to_slot = (int32_t *)malloc(c->experts_per_layer * sizeof(int32_t));
    if (c->layers == NULL || c->prefill_expert_to_slot == NULL) {
        litenpu_moe_cache_destroy(c);
        return LITENPU_ERR_NO_MEM;
    }
    for (i = 0u; i < c->experts_per_layer; ++i) {
        c->prefill_expert_to_slot[i] = -1;
    }

    for (i = 0u; i < c->num_layers; ++i) {
        moe_layer_state_t *ls = &c->layers[i];
        uint32_t e;
        if (pthread_mutex_init(&ls->lock, NULL) != 0) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }
        c->num_layers_inited = i + 1u;
        ls->slot_begin     = i * c->decode_slots_per_layer;
        ls->slot_count     = c->decode_slots_per_layer;
        ls->expert_to_slot = (int32_t *)malloc(c->experts_per_layer * sizeof(int32_t));
        ls->use_score      = (double *)malloc(c->experts_per_layer * sizeof(double));
        ls->has_use        = (uint8_t *)calloc(c->experts_per_layer, sizeof(uint8_t));
        if (ls->expert_to_slot == NULL || ls->use_score == NULL || ls->has_use == NULL) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }
        for (e = 0u; e < c->experts_per_layer; ++e) {
            ls->expert_to_slot[e] = -1;
            ls->use_score[e]      = -DBL_MAX;
        }
    }

    /* Step 5: Optional per-device background promotion worker thread. */
    if (cfg->enable_bg_worker && c->repack_fn != NULL && c->decode_slots_per_layer > 0u) {
        c->bg_worker_enabled = true;
        c->promo_queue = (moe_promo_req_t *)calloc(c->promo_cap, sizeof(moe_promo_req_t));
        c->bg_staging_buf = malloc((size_t)slot_stride);
        if (c->promo_queue == NULL || c->bg_staging_buf == NULL) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }
        if (pthread_create(&c->bg_thread, NULL, moe_bg_worker_main, c) != 0) {
            litenpu_moe_cache_destroy(c);
            return LITENPU_ERR_NO_MEM;
        }
        c->bg_worker_started = true;
    }

    *cache_out = c;
    return LITENPU_OK;
}

void litenpu_moe_cache_destroy(litenpu_moe_cache_t *cache)
{
    uint32_t i;
    if (cache == NULL) {
        return;
    }

    /* Stop background promotion worker cleanly before touching any resources. */
    pthread_rwlock_wrlock(&cache->mode_rwlock);
    cache->mode = MOE_INT_MODE_SHUTDOWN;
    pthread_rwlock_unlock(&cache->mode_rwlock);

    if (cache->bg_worker_started) {
        pthread_mutex_lock(&cache->promo_mutex);
        cache->promo_stop = true;
        pthread_cond_broadcast(&cache->promo_cond);
        pthread_mutex_unlock(&cache->promo_mutex);
        (void)pthread_join(cache->bg_thread, NULL);
        cache->bg_worker_started = false;
    }

    free(cache->promo_queue);
    free(cache->bg_staging_buf);
    free(cache->prefill_expert_to_slot);

    if (cache->layers != NULL) {
        for (i = 0u; i < cache->num_layers_inited; ++i) {
            free(cache->layers[i].expert_to_slot);
            free(cache->layers[i].use_score);
            free(cache->layers[i].has_use);
            (void)pthread_mutex_destroy(&cache->layers[i].lock);
        }
        free(cache->layers);
    }

    if (cache->slots != NULL) {
        for (i = 0u; i < cache->total_slots; ++i) {
            moe_free_slot_meta_storage(&cache->slots[i].meta);
        }
        free(cache->slots);
    }

    if (cache->slab_bos != NULL) {
        for (i = 0u; i < cache->num_slab_bos; ++i) {
            if (cache->slab_bos[i] != NULL) {
                (void)litenpu_bo_free(cache->dev, cache->slab_bos[i]);
            }
        }
        free(cache->slab_bos);
    }

    for (i = 0u; i < LITENPU_MOE_PING_PONG_SLOTS; ++i) {
        moe_free_slot_meta_storage(&cache->ping_pong[i].meta);
        if (cache->ping_pong[i].bo != NULL) {
            (void)litenpu_bo_free(cache->dev, cache->ping_pong[i].bo);
            cache->ping_pong[i].bo = NULL;
        }
    }

    (void)pthread_cond_destroy(&cache->promo_idle_cond);
    (void)pthread_cond_destroy(&cache->promo_cond);
    (void)pthread_mutex_destroy(&cache->promo_mutex);
    (void)pthread_cond_destroy(&cache->drain_cond);
    (void)pthread_mutex_destroy(&cache->drain_mutex);
    (void)pthread_mutex_destroy(&cache->prefill_mutex);
    (void)pthread_mutex_destroy(&cache->ping_pong_mutex);
    (void)pthread_mutex_destroy(&cache->sched_mutex);
    (void)pthread_rwlock_destroy(&cache->mode_rwlock);

    free(cache);
}

int litenpu_moe_cache_get_info(
    const litenpu_moe_cache_t *cache,
    litenpu_moe_cache_info_t  *info_out)
{
    litenpu_moe_cache_t *mut_cache = (litenpu_moe_cache_t *)cache;
    if (cache == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(info_out, 0, sizeof(*info_out));
    info_out->vram_total_bytes       = cache->vram_total_bytes;
    info_out->vram_free_at_create    = cache->vram_free_at_create;
    info_out->vram_budget_bytes      = cache->vram_budget_bytes;
    info_out->allocated_slab_bytes   = cache->allocated_slab_bytes;
    info_out->ping_pong_bytes        = cache->ping_pong_bytes;
    info_out->slot_stride            = cache->slot_stride;
    info_out->bo_chunk_bytes         = cache->bo_chunk_bytes;
    info_out->io_chunk_bytes         = cache->io_chunk_bytes;
    info_out->num_slab_bos           = cache->num_slab_bos;
    info_out->slots_per_bo           = cache->slots_per_bo;
    info_out->total_slots            = cache->total_slots;
    info_out->num_layers             = cache->num_layers;
    info_out->experts_per_layer      = cache->experts_per_layer;
    info_out->decode_slots_per_layer = cache->decode_slots_per_layer;
    info_out->ping_pong_slots        = cache->ping_pong_slots;
    info_out->bo_alloc_flags         = cache->bo_alloc_flags;
    info_out->decay_half_life        = cache->decay_half_life;
    info_out->bg_worker_running      = cache->bg_worker_started;

    pthread_mutex_lock(&mut_cache->sched_mutex);
    info_out->sched_mode           = cache->sched_mode;
    info_out->has_npu_cap_override = cache->has_npu_cap_override;
    info_out->npu_cap_override     = cache->npu_cap_override;
    pthread_mutex_unlock(&mut_cache->sched_mutex);
    return LITENPU_OK;
}

int litenpu_moe_cache_get_stats(
    const litenpu_moe_cache_t *cache,
    litenpu_moe_cache_stats_t *stats_out)
{
    if (cache == NULL || stats_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    stats_out->decode_lookups           = moe_a64_load(&cache->stat_decode_lookups);
    stats_out->decode_hits              = moe_a64_load(&cache->stat_decode_hits);
    stats_out->decode_misses            = moe_a64_load(&cache->stat_decode_misses);
    stats_out->prefill_lookups          = moe_a64_load(&cache->stat_prefill_lookups);
    stats_out->prefill_hits             = moe_a64_load(&cache->stat_prefill_hits);
    stats_out->prefill_loads            = moe_a64_load(&cache->stat_prefill_loads);
    stats_out->ping_pong_loads          = moe_a64_load(&cache->stat_ping_pong_loads);
    stats_out->bg_promotions_enqueued   = moe_a64_load(&cache->stat_bg_enqueued);
    stats_out->bg_promotions_completed  = moe_a64_load(&cache->stat_bg_completed);
    stats_out->bg_promotions_dropped    = moe_a64_load(&cache->stat_bg_dropped);
    stats_out->evictions                = moe_a64_load(&cache->stat_evictions);
    stats_out->evictions_skipped_pinned = moe_a64_load(&cache->stat_evictions_skipped_pinned);
    stats_out->bo_write_chunks          = moe_a64_load(&cache->stat_bo_write_chunks);
    stats_out->bo_write_bytes           = moe_a64_load(&cache->stat_bo_write_bytes);
    return LITENPU_OK;
}

litenpu_moe_mode_t litenpu_moe_cache_get_mode(const litenpu_moe_cache_t *cache)
{
    litenpu_moe_cache_t *mut_cache = (litenpu_moe_cache_t *)cache;
    moe_internal_mode_t m;
    if (cache == NULL) {
        return LITENPU_MOE_MODE_DECODE;
    }
    pthread_rwlock_rdlock(&mut_cache->mode_rwlock);
    m = cache->mode;
    pthread_rwlock_unlock(&mut_cache->mode_rwlock);
    return (m == MOE_INT_MODE_PREFILL) ? LITENPU_MOE_MODE_PREFILL : LITENPU_MOE_MODE_DECODE;
}

/* Decode Fast Path: Step / Lookup+Pin / Unpin / Promote / Sync Load ---------------------------- */

uint64_t litenpu_moe_cache_step_token(litenpu_moe_cache_t *cache)
{
    if (cache == NULL) {
        return 0ULL;
    }
    return moe_a64_fetch_add(&cache->global_token_step, 1ULL) + 1ULL;
}

int litenpu_moe_cache_lookup_pin(
    litenpu_moe_cache_t    *cache,
    uint32_t                layer_id,
    uint32_t                expert_id,
    bool                   *hit_out,
    litenpu_moe_slot_pin_t *pin_out)
{
    moe_layer_state_t *layer;
    int32_t slot_idx;
    bool hit = false;
    bool want_promote = false;

    if (cache == NULL || hit_out == NULL || pin_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *hit_out = false;
    memset(pin_out, 0, sizeof(*pin_out));

    if (layer_id >= cache->num_layers || expert_id >= cache->experts_per_layer) {
        return LITENPU_ERR_INVALID_ARG;
    }

    pthread_rwlock_rdlock(&cache->mode_rwlock);
    if (cache->mode != MOE_INT_MODE_DECODE) {
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_BUSY;
    }

    moe_a64_fetch_add(&cache->stat_decode_lookups, 1ULL);
    layer = &cache->layers[layer_id];

    pthread_mutex_lock(&layer->lock);
    (void)moe_layer_touch_expert_locked(cache, layer, expert_id);
    slot_idx = layer->expert_to_slot[expert_id];
    if (slot_idx >= 0) {
        moe_slot_t *slot = &cache->slots[slot_idx];
        if (slot->state == MOE_SLOT_READY &&
            slot->layer_id == (int32_t)layer_id &&
            slot->expert_id == (int32_t)expert_id) {
            moe_a32_fetch_add(&slot->in_flight_refs, 1u);
            moe_a32_fetch_add(&cache->total_decode_pins, 1u);
            moe_fill_pin_from_slab_slot(cache, slot, layer_id, expert_id, false, pin_out);
            hit = true;
        }
    }
    if (!hit && cache->bg_worker_started) {
        want_promote = moe_should_enqueue_promotion_locked(cache, layer, expert_id);
    }
    pthread_mutex_unlock(&layer->lock);
    pthread_rwlock_unlock(&cache->mode_rwlock);

    if (hit) {
        moe_a64_fetch_add(&cache->stat_decode_hits, 1ULL);
        *hit_out = true;
    } else {
        moe_a64_fetch_add(&cache->stat_decode_misses, 1ULL);
        if (want_promote) {
            (void)moe_try_enqueue_promotion(cache, layer_id, expert_id);
        }
    }
    return LITENPU_OK;
}

int litenpu_moe_cache_unpin(
    litenpu_moe_cache_t          *cache,
    const litenpu_moe_slot_pin_t *pin)
{
    if (cache == NULL || pin == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    if (pin->is_ping_pong) {
        uint32_t idx = pin->slot_idx;
        if (idx >= cache->ping_pong_slots) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (moe_a32_load(&cache->ping_pong[idx].in_flight_refs) == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        (void)moe_a32_fetch_sub(&cache->ping_pong[idx].in_flight_refs, 1u);
        return LITENPU_OK;
    }

    if (pin->slot_idx >= cache->total_slots) {
        return LITENPU_ERR_INVALID_ARG;
    }

    {
        moe_slot_t *slot = &cache->slots[pin->slot_idx];
        uint32_t prev_slot_refs = moe_a32_load(&slot->in_flight_refs);
        if (prev_slot_refs == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        /*
         * Note: `unpin` NEVER acquires `mode_rwlock` or `layer->lock`, so it
         * can never deadlock with `begin_prefill()` / `end_prefill()` waiting
         * for pins to drain. Check whether the active mode is prefill or decode
         * via the non-zero total pin counters safely.
         */
        (void)moe_a32_fetch_sub(&slot->in_flight_refs, 1u);
        if (pin->is_prefill) {
            if (moe_a32_fetch_sub(&cache->total_prefill_pins, 1u) == 1u) {
                moe_signal_drain(cache);
            }
        } else {
            if (moe_a32_fetch_sub(&cache->total_decode_pins, 1u) == 1u) {
                moe_signal_drain(cache);
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_moe_cache_request_promote(
    litenpu_moe_cache_t *cache,
    uint32_t             layer_id,
    uint32_t             expert_id)
{
    bool want_promote = false;

    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer_id >= cache->num_layers || expert_id >= cache->experts_per_layer) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (!cache->bg_worker_started) {
        return LITENPU_OK;
    }

    pthread_rwlock_rdlock(&cache->mode_rwlock);
    if (cache->mode != MOE_INT_MODE_DECODE) {
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_BUSY;
    }
    {
        moe_layer_state_t *layer = &cache->layers[layer_id];
        pthread_mutex_lock(&layer->lock);
        want_promote = moe_should_enqueue_promotion_locked(cache, layer, expert_id);
        pthread_mutex_unlock(&layer->lock);
    }
    pthread_rwlock_unlock(&cache->mode_rwlock);

    if (want_promote) {
        (void)moe_try_enqueue_promotion(cache, layer_id, expert_id);
    }
    return LITENPU_OK;
}

int litenpu_moe_cache_flush_bg(litenpu_moe_cache_t *cache)
{
    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!cache->bg_worker_started) {
        return LITENPU_OK;
    }

    pthread_mutex_lock(&cache->promo_mutex);
    while (!cache->promo_stop && (cache->promo_count > 0u || cache->bg_working)) {
        pthread_cond_wait(&cache->promo_idle_cond, &cache->promo_mutex);
    }
    pthread_mutex_unlock(&cache->promo_mutex);

    pthread_mutex_lock(&cache->drain_mutex);
    while (moe_a32_load(&cache->bg_in_flight) > 0u) {
        pthread_cond_wait(&cache->drain_cond, &cache->drain_mutex);
    }
    pthread_mutex_unlock(&cache->drain_mutex);

    return LITENPU_OK;
}

int litenpu_moe_cache_load_sync(
    litenpu_moe_cache_t           *cache,
    uint32_t                       layer_id,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *opt_pin_out)
{
    int attempt;

    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer_id >= cache->num_layers || expert_id >= cache->experts_per_layer) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (opt_packed_data == NULL && cache->repack_fn == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (opt_pin_out != NULL) {
        memset(opt_pin_out, 0, sizeof(*opt_pin_out));
    }

    for (attempt = 0; attempt < 3; ++attempt) {
        moe_layer_state_t *layer;
        int32_t reserved_slot = -1;
        int32_t already_ready = -1;
        bool already_loading = false;
        void *staging = NULL;
        int rc;

        pthread_rwlock_rdlock(&cache->mode_rwlock);
        if (cache->mode == MOE_INT_MODE_PREFILL) {
            uint32_t pf_layer = cache->prefill_layer;
            pthread_rwlock_unlock(&cache->mode_rwlock);
            if (layer_id != pf_layer) {
                return LITENPU_ERR_BUSY;
            }
            if (opt_pin_out != NULL) {
                return litenpu_moe_cache_prefill_acquire(
                    cache, expert_id, opt_packed_data, opt_packed_bytes, opt_meta, opt_pin_out);
            } else {
                litenpu_moe_slot_pin_t tmp_pin;
                rc = litenpu_moe_cache_prefill_acquire(
                    cache, expert_id, opt_packed_data, opt_packed_bytes, opt_meta, &tmp_pin);
                if (rc == LITENPU_OK) {
                    (void)litenpu_moe_cache_unpin(cache, &tmp_pin);
                }
                return rc;
            }
        }
        if (cache->mode != MOE_INT_MODE_DECODE) {
            pthread_rwlock_unlock(&cache->mode_rwlock);
            return LITENPU_ERR_BUSY;
        }

        layer = &cache->layers[layer_id];
        if (layer->slot_count == 0u) {
            pthread_rwlock_unlock(&cache->mode_rwlock);
            return LITENPU_ERR_ARENA_TOO_SMALL;
        }

        moe_a32_fetch_add(&cache->bg_in_flight, 1u);
        pthread_mutex_lock(&layer->lock);
        (void)moe_layer_touch_expert_locked(cache, layer, expert_id);
        reserved_slot = moe_reserve_decode_slot_locked(
            cache, layer, layer_id, expert_id,
            false /* require_hotter: sync load always loads if any unpinned slot exists */,
            &already_ready, &already_loading);

        if (already_ready >= 0) {
            moe_slot_t *s = &cache->slots[already_ready];
            if (opt_pin_out != NULL) {
                moe_a32_fetch_add(&s->in_flight_refs, 1u);
                moe_a32_fetch_add(&cache->total_decode_pins, 1u);
                moe_fill_pin_from_slab_slot(cache, s, layer_id, expert_id, false, opt_pin_out);
            }
            pthread_mutex_unlock(&layer->lock);
            pthread_rwlock_unlock(&cache->mode_rwlock);
            if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            return LITENPU_OK;
        }
        pthread_mutex_unlock(&layer->lock);
        pthread_rwlock_unlock(&cache->mode_rwlock);

        if (already_loading) {
            if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            (void)litenpu_moe_cache_flush_bg(cache);
            continue;
        }

        if (reserved_slot < 0) {
            if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            return LITENPU_ERR_BUSY;
        }

        if (opt_packed_data == NULL || opt_packed_bytes < cache->slot_stride) {
            staging = malloc((size_t)cache->slot_stride);
            if (staging == NULL) {
                pthread_mutex_lock(&layer->lock);
                if (layer->expert_to_slot[expert_id] == reserved_slot) {
                    layer->expert_to_slot[expert_id] = -1;
                }
                cache->slots[reserved_slot].state     = MOE_SLOT_EMPTY;
                cache->slots[reserved_slot].layer_id  = -1;
                cache->slots[reserved_slot].expert_id = -1;
                pthread_mutex_unlock(&layer->lock);
                if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
                    moe_signal_drain(cache);
                }
                return LITENPU_ERR_NO_MEM;
            }
        }

        {
            moe_slot_t *slot = &cache->slots[reserved_slot];
            rc = moe_populate_and_upload_slot(
                cache,
                cache->slab_bos[slot->slab_bo_idx],
                slot->slot_offset,
                layer_id,
                expert_id,
                staging,
                opt_packed_data,
                opt_packed_bytes,
                opt_meta,
                &slot->meta);
            free(staging);

            pthread_mutex_lock(&layer->lock);
            if (rc == LITENPU_OK) {
                slot->state = MOE_SLOT_READY;
                if (opt_pin_out != NULL) {
                    moe_a32_fetch_add(&slot->in_flight_refs, 1u);
                    moe_a32_fetch_add(&cache->total_decode_pins, 1u);
                    moe_fill_pin_from_slab_slot(cache, slot, layer_id, expert_id, false, opt_pin_out);
                }
            } else {
                if (layer->expert_to_slot[expert_id] == reserved_slot) {
                    layer->expert_to_slot[expert_id] = -1;
                }
                slot->state     = MOE_SLOT_EMPTY;
                slot->layer_id  = -1;
                slot->expert_id = -1;
            }
            pthread_mutex_unlock(&layer->lock);
        }

        if (moe_a32_fetch_sub(&cache->bg_in_flight, 1u) == 1u) {
            moe_signal_drain(cache);
        }
        return rc;
    }

    return LITENPU_ERR_BUSY;
}

/* Long Prefill Whole-Card Pooling & Ping-Pong Staging ------------------------------------------ */

int litenpu_moe_cache_begin_prefill(
    litenpu_moe_cache_t *cache,
    uint32_t             layer_id,
    bool                *fits_whole_layer_out)
{
    uint32_t i;

    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (layer_id >= cache->num_layers) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /* Phase 1: Block any new decode pins or background promotions. */
    pthread_rwlock_wrlock(&cache->mode_rwlock);
    if (cache->mode != MOE_INT_MODE_DECODE) {
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_BUSY;
    }
    cache->mode = MOE_INT_MODE_PREFILL_TRANSITION;
    pthread_rwlock_unlock(&cache->mode_rwlock);

    /* Phase 2: Wait for all in-flight decode pins and active bg transfers to drain. */
    pthread_mutex_lock(&cache->drain_mutex);
    while (moe_a32_load(&cache->total_decode_pins) > 0u ||
           moe_a32_load(&cache->bg_in_flight) > 0u) {
        pthread_cond_wait(&cache->drain_cond, &cache->drain_mutex);
    }
    pthread_mutex_unlock(&cache->drain_mutex);

    /* Phase 3: Activate whole-card prefill pool dedicated to `layer_id`. */
    pthread_rwlock_wrlock(&cache->mode_rwlock);
    cache->mode          = MOE_INT_MODE_PREFILL;
    cache->prefill_layer = layer_id;

    for (i = 0u; i < cache->experts_per_layer; ++i) {
        cache->prefill_expert_to_slot[i] = -1;
    }
    /* Preserve already-resident experts of `layer_id` in its native partition for instant hits. */
    {
        moe_layer_state_t *ls = &cache->layers[layer_id];
        for (i = 0u; i < ls->slot_count; ++i) {
            uint32_t sidx = ls->slot_begin + i;
            moe_slot_t *s = &cache->slots[sidx];
            if (s->state == MOE_SLOT_READY &&
                s->layer_id == (int32_t)layer_id &&
                s->expert_id >= 0 &&
                (uint32_t)s->expert_id < cache->experts_per_layer) {
                cache->prefill_expert_to_slot[s->expert_id] = (int32_t)sidx;
            }
        }
    }
    pthread_rwlock_unlock(&cache->mode_rwlock);

    if (fits_whole_layer_out != NULL) {
        *fits_whole_layer_out = (cache->total_slots >= cache->experts_per_layer);
    }
    return LITENPU_OK;
}

int litenpu_moe_cache_prefill_acquire(
    litenpu_moe_cache_t           *cache,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *pin_out)
{
    uint32_t pf_layer;
    int32_t chosen_slot = -1;
    void *staging = NULL;
    int rc;

    if (cache == NULL || pin_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(pin_out, 0, sizeof(*pin_out));

    if (expert_id >= cache->experts_per_layer) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cache->total_slots == 0u) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }

    pthread_rwlock_rdlock(&cache->mode_rwlock);
    if (cache->mode != MOE_INT_MODE_PREFILL) {
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_BUSY;
    }
    pf_layer = cache->prefill_layer;
    moe_a64_fetch_add(&cache->stat_prefill_lookups, 1ULL);

    pthread_mutex_lock(&cache->prefill_mutex);
    /* Update LFU score for this prefill layer expert as well. */
    (void)moe_layer_touch_expert_locked(cache, &cache->layers[pf_layer], expert_id);

    /* Fast path: already resident in whole-card pool (native or borrowed). */
    {
        int32_t existing = cache->prefill_expert_to_slot[expert_id];
        if (existing >= 0) {
            moe_slot_t *s = &cache->slots[existing];
            if (s->state == MOE_SLOT_READY &&
                s->layer_id == (int32_t)pf_layer &&
                s->expert_id == (int32_t)expert_id) {
                moe_a32_fetch_add(&s->in_flight_refs, 1u);
                moe_a32_fetch_add(&cache->total_prefill_pins, 1u);
                moe_fill_pin_from_slab_slot(cache, s, pf_layer, expert_id, true, pin_out);
                moe_a64_fetch_add(&cache->stat_prefill_hits, 1ULL);
                pthread_mutex_unlock(&cache->prefill_mutex);
                pthread_rwlock_unlock(&cache->mode_rwlock);
                return LITENPU_OK;
            }
            if (s->state == MOE_SLOT_LOADING) {
                pthread_mutex_unlock(&cache->prefill_mutex);
                pthread_rwlock_unlock(&cache->mode_rwlock);
                return LITENPU_ERR_BUSY;
            }
        }
    }

    if (opt_packed_data == NULL && cache->repack_fn == NULL) {
        pthread_mutex_unlock(&cache->prefill_mutex);
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_INVALID_ARG;
    }

    /*
     * Whole-card slot victim priority:
     *   Tier 0: EMPTY slot anywhere on the card (preferring pf_layer native or remainder slots)
     *   Tier 1: Coldest unpinned slot belonging to ANOTHER layer (borrowed lazily)
     *   Tier 2: Coldest unpinned slot belonging to pf_layer itself (when layer > total_slots)
     */
    {
        uint32_t i;
        int32_t best_empty = -1;
        int32_t best_other = -1;
        double best_other_score = DBL_MAX;
        int32_t best_same = -1;
        double best_same_score = DBL_MAX;
        bool saw_pinned = false;

        for (i = 0u; i < cache->total_slots; ++i) {
            moe_slot_t *s = &cache->slots[i];
            if (s->state == MOE_SLOT_EMPTY) {
                if (best_empty < 0 || s->home_layer == (int32_t)pf_layer || s->home_layer < 0) {
                    best_empty = (int32_t)i;
                    if (s->home_layer == (int32_t)pf_layer) {
                        break;
                    }
                }
                continue;
            }
            if (s->state == MOE_SLOT_READY) {
                if (moe_a32_load(&s->in_flight_refs) > 0u) {
                    saw_pinned = true;
                    continue;
                }
                if (s->layer_id != (int32_t)pf_layer) {
                    double sc = -DBL_MAX;
                    if (s->layer_id >= 0 && (uint32_t)s->layer_id < cache->num_layers &&
                        s->expert_id >= 0 && (uint32_t)s->expert_id < cache->experts_per_layer) {
                        moe_layer_state_t *ols = &cache->layers[s->layer_id];
                        if (ols->has_use[s->expert_id] != 0u) {
                            sc = ols->use_score[s->expert_id];
                        }
                    }
                    if (best_other < 0 || sc < best_other_score) {
                        best_other       = (int32_t)i;
                        best_other_score = sc;
                    }
                } else {
                    double sc = -DBL_MAX;
                    if (s->expert_id >= 0 && (uint32_t)s->expert_id < cache->experts_per_layer) {
                        moe_layer_state_t *pls = &cache->layers[pf_layer];
                        if (pls->has_use[s->expert_id] != 0u) {
                            sc = pls->use_score[s->expert_id];
                        }
                    }
                    if (best_same < 0 || sc < best_same_score) {
                        best_same       = (int32_t)i;
                        best_same_score = sc;
                    }
                }
            }
        }

        if (best_empty >= 0) {
            chosen_slot = best_empty;
        } else if (best_other >= 0) {
            chosen_slot = best_other;
        } else if (best_same >= 0) {
            chosen_slot = best_same;
        } else {
            if (saw_pinned) {
                moe_a64_fetch_add(&cache->stat_evictions_skipped_pinned, 1ULL);
            }
            pthread_mutex_unlock(&cache->prefill_mutex);
            pthread_rwlock_unlock(&cache->mode_rwlock);
            return LITENPU_ERR_BUSY;
        }
    }

    /* Detach previous occupant & reserve `chosen_slot` as LOADING. */
    {
        moe_slot_t *s = &cache->slots[chosen_slot];
        if (s->state == MOE_SLOT_READY && s->layer_id >= 0 && s->expert_id >= 0) {
            if (s->layer_id == (int32_t)pf_layer) {
                if (cache->prefill_expert_to_slot[s->expert_id] == chosen_slot) {
                    cache->prefill_expert_to_slot[s->expert_id] = -1;
                }
                if (s->home_layer == (int32_t)pf_layer &&
                    cache->layers[pf_layer].expert_to_slot[s->expert_id] == chosen_slot) {
                    cache->layers[pf_layer].expert_to_slot[s->expert_id] = -1;
                }
            } else {
                /* Evicting another layer's warm slot to borrow for prefill. */
                moe_layer_state_t *ols = &cache->layers[s->layer_id];
                if (ols->expert_to_slot[s->expert_id] == chosen_slot) {
                    ols->expert_to_slot[s->expert_id] = -1;
                }
            }
            moe_a64_fetch_add(&cache->stat_evictions, 1ULL);
        }

        s->state               = MOE_SLOT_LOADING;
        s->layer_id            = (int32_t)pf_layer;
        s->expert_id           = (int32_t)expert_id;
        s->borrowed_by_prefill = (s->home_layer != (int32_t)pf_layer);
        cache->prefill_expert_to_slot[expert_id] = chosen_slot;
        if (s->home_layer == (int32_t)pf_layer) {
            cache->layers[pf_layer].expert_to_slot[expert_id] = chosen_slot;
        }
    }
    /* Hold total_prefill_pins +1 during upload so end_prefill waits if called concurrently. */
    moe_a32_fetch_add(&cache->total_prefill_pins, 1u);
    pthread_mutex_unlock(&cache->prefill_mutex);
    pthread_rwlock_unlock(&cache->mode_rwlock);

    if (opt_packed_data == NULL || opt_packed_bytes < cache->slot_stride) {
        staging = malloc((size_t)cache->slot_stride);
        if (staging == NULL) {
            pthread_mutex_lock(&cache->prefill_mutex);
            {
                moe_slot_t *s = &cache->slots[chosen_slot];
                if (cache->prefill_expert_to_slot[expert_id] == chosen_slot) {
                    cache->prefill_expert_to_slot[expert_id] = -1;
                }
                if (s->home_layer == (int32_t)pf_layer &&
                    cache->layers[pf_layer].expert_to_slot[expert_id] == chosen_slot) {
                    cache->layers[pf_layer].expert_to_slot[expert_id] = -1;
                }
                s->state               = MOE_SLOT_EMPTY;
                s->layer_id            = -1;
                s->expert_id           = -1;
                s->borrowed_by_prefill = false;
            }
            pthread_mutex_unlock(&cache->prefill_mutex);
            if (moe_a32_fetch_sub(&cache->total_prefill_pins, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            return LITENPU_ERR_NO_MEM;
        }
    }

    {
        moe_slot_t *s = &cache->slots[chosen_slot];
        rc = moe_populate_and_upload_slot(
            cache,
            cache->slab_bos[s->slab_bo_idx],
            s->slot_offset,
            pf_layer,
            expert_id,
            staging,
            opt_packed_data,
            opt_packed_bytes,
            opt_meta,
            &s->meta);
        free(staging);

        pthread_mutex_lock(&cache->prefill_mutex);
        if (rc == LITENPU_OK) {
            s->state = MOE_SLOT_READY;
            moe_a32_fetch_add(&s->in_flight_refs, 1u);
            moe_fill_pin_from_slab_slot(cache, s, pf_layer, expert_id, true, pin_out);
            moe_a64_fetch_add(&cache->stat_prefill_loads, 1ULL);
            pthread_mutex_unlock(&cache->prefill_mutex);
            return LITENPU_OK;
        } else {
            if (cache->prefill_expert_to_slot[expert_id] == chosen_slot) {
                cache->prefill_expert_to_slot[expert_id] = -1;
            }
            if (s->home_layer == (int32_t)pf_layer &&
                cache->layers[pf_layer].expert_to_slot[expert_id] == chosen_slot) {
                cache->layers[pf_layer].expert_to_slot[expert_id] = -1;
            }
            s->state               = MOE_SLOT_EMPTY;
            s->layer_id            = -1;
            s->expert_id           = -1;
            s->borrowed_by_prefill = false;
            pthread_mutex_unlock(&cache->prefill_mutex);
            if (moe_a32_fetch_sub(&cache->total_prefill_pins, 1u) == 1u) {
                moe_signal_drain(cache);
            }
            return rc;
        }
    }
}

int litenpu_moe_cache_ping_pong_acquire(
    litenpu_moe_cache_t           *cache,
    uint32_t                       parity_idx,
    uint32_t                       layer_id,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *pin_out)
{
    uint32_t pp_idx;
    moe_ping_pong_slot_t *pp;
    void *staging = NULL;
    int rc;

    if (cache == NULL || pin_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(pin_out, 0, sizeof(*pin_out));

    if (layer_id >= cache->num_layers || expert_id >= cache->experts_per_layer) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cache->ping_pong_slots < LITENPU_MOE_PING_PONG_SLOTS) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    if (opt_packed_data == NULL && cache->repack_fn == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    pp_idx = parity_idx & 1u;
    pp = &cache->ping_pong[pp_idx];

    pthread_mutex_lock(&cache->ping_pong_mutex);
    if (moe_a32_load(&pp->in_flight_refs) > 0u) {
        pthread_mutex_unlock(&cache->ping_pong_mutex);
        return LITENPU_ERR_BUSY;
    }
    /* Reserve ping-pong slot by bumping in_flight_refs while unlocked during I/O. */
    moe_a32_store(&pp->in_flight_refs, 1u);
    pp->layer_id  = (int32_t)layer_id;
    pp->expert_id = (int32_t)expert_id;
    pthread_mutex_unlock(&cache->ping_pong_mutex);

    if (opt_packed_data == NULL || opt_packed_bytes < cache->slot_stride) {
        staging = malloc((size_t)cache->slot_stride);
        if (staging == NULL) {
            moe_a32_store(&pp->in_flight_refs, 0u);
            return LITENPU_ERR_NO_MEM;
        }
    }

    rc = moe_populate_and_upload_slot(
        cache,
        pp->bo,
        0ULL,
        layer_id,
        expert_id,
        staging,
        opt_packed_data,
        opt_packed_bytes,
        opt_meta,
        &pp->meta);
    free(staging);

    if (rc != LITENPU_OK) {
        moe_a32_store(&pp->in_flight_refs, 0u);
        return rc;
    }

    pin_out->slab_bo      = pp->bo;
    pin_out->slot_offset  = 0ULL;
    pin_out->slab_bo_idx  = pp_idx;
    pin_out->slot_idx     = pp_idx;
    pin_out->layer_id     = layer_id;
    pin_out->expert_id    = expert_id;
    pin_out->meta         = &pp->meta;
    pin_out->is_ping_pong = true;
    pin_out->is_prefill   = false;
    moe_a64_fetch_add(&cache->stat_ping_pong_loads, 1ULL);
    return LITENPU_OK;
}

int litenpu_moe_cache_end_prefill(litenpu_moe_cache_t *cache)
{
    uint32_t i;

    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    /* Phase 1: Block new prefill_acquire calls. */
    pthread_rwlock_wrlock(&cache->mode_rwlock);
    if (cache->mode != MOE_INT_MODE_PREFILL) {
        pthread_rwlock_unlock(&cache->mode_rwlock);
        return LITENPU_ERR_INVALID_ARG;
    }
    cache->mode = MOE_INT_MODE_DECODE_TRANSITION;
    pthread_rwlock_unlock(&cache->mode_rwlock);

    /* Phase 2: Wait for all prefill pins to drain. */
    pthread_mutex_lock(&cache->drain_mutex);
    while (moe_a32_load(&cache->total_prefill_pins) > 0u) {
        pthread_cond_wait(&cache->drain_cond, &cache->drain_mutex);
    }
    pthread_mutex_unlock(&cache->drain_mutex);

    /* Phase 3: Restore per-layer decode partitions cleanly. */
    pthread_rwlock_wrlock(&cache->mode_rwlock);
    for (i = 0u; i < cache->total_slots; ++i) {
        moe_slot_t *s = &cache->slots[i];
        if (s->borrowed_by_prefill) {
            /* Return borrowed slot cleanly to its home layer as EMPTY. */
            s->state               = MOE_SLOT_EMPTY;
            s->layer_id            = -1;
            s->expert_id           = -1;
            s->borrowed_by_prefill = false;
        }
        /* Native slots of untouched layers AND native slots of prefill_layer stay warm! */
    }
    for (i = 0u; i < cache->experts_per_layer; ++i) {
        cache->prefill_expert_to_slot[i] = -1;
    }
    cache->mode = MOE_INT_MODE_DECODE;
    pthread_rwlock_unlock(&cache->mode_rwlock);

    return LITENPU_OK;
}

/* Dual-Mode Fiddler Bandwidth Balancer --------------------------------------------------------- */

uint32_t litenpu_moe_cache_compute_npu_cap(
    const litenpu_moe_cache_t *cache,
    uint32_t                   top_k,
    double                     bw_npu_gbps,
    double                     bw_cpu_gbps,
    uint32_t                   hit_count)
{
    litenpu_moe_cache_t *mut_cache = (litenpu_moe_cache_t *)cache;
    litenpu_moe_sched_mode_t mode;
    bool has_override;
    uint32_t cap_override;
    uint32_t eff_hits;
    uint32_t best_k;
    uint32_t k;
    double best_time;

    if (cache == NULL || top_k == 0u || hit_count == 0u) {
        return 0u;
    }
    eff_hits = (hit_count < top_k) ? hit_count : top_k;

    pthread_mutex_lock(&mut_cache->sched_mutex);
    mode         = cache->sched_mode;
    has_override = cache->has_npu_cap_override;
    cap_override = cache->npu_cap_override;
    pthread_mutex_unlock(&mut_cache->sched_mutex);

    if (has_override) {
        return (cap_override < eff_hits) ? cap_override : eff_hits;
    }

    if (mode == LITENPU_MOE_SCHED_AUTO) {
        if (bw_cpu_gbps <= 0.0 || (bw_npu_gbps > 0.0 && bw_npu_gbps > bw_cpu_gbps * 2.0)) {
            mode = LITENPU_MOE_SCHED_NPU_FIRST;
        } else {
            mode = LITENPU_MOE_SCHED_ADDITIVE;
        }
    }

    if (mode == LITENPU_MOE_SCHED_NPU_FIRST) {
        return eff_hits;
    }

    /* LITENPU_MOE_SCHED_ADDITIVE: choose k in [0..eff_hits] minimizing max(k/BW_npu, (K-k)/BW_cpu). */
    if (bw_npu_gbps <= 0.0) {
        return 0u;
    }
    if (bw_cpu_gbps <= 0.0) {
        return eff_hits;
    }

    best_k    = 0u;
    best_time = (double)top_k / bw_cpu_gbps;
    for (k = 1u; k <= eff_hits; ++k) {
        double t_npu = (double)k / bw_npu_gbps;
        double t_cpu = (double)(top_k - k) / bw_cpu_gbps;
        double t_max = (t_npu >= t_cpu) ? t_npu : t_cpu;
        if (t_max <= best_time + 1e-12) {
            best_time = t_max;
            best_k    = k;
        }
    }
    return best_k;
}

int litenpu_moe_cache_set_sched_mode(
    litenpu_moe_cache_t     *cache,
    litenpu_moe_sched_mode_t mode,
    bool                     clear_cap_override)
{
    if (cache == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (mode != LITENPU_MOE_SCHED_AUTO &&
        mode != LITENPU_MOE_SCHED_ADDITIVE &&
        mode != LITENPU_MOE_SCHED_NPU_FIRST) {
        return LITENPU_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&cache->sched_mutex);
    cache->sched_mode = mode;
    if (clear_cap_override) {
        cache->has_npu_cap_override = false;
        cache->npu_cap_override     = 0u;
    }
    pthread_mutex_unlock(&cache->sched_mutex);
    return LITENPU_OK;
}
