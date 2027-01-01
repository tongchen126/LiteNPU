/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Framework-agnostic, per-device MoE Slab Cache Engine (Stage 6 / WP6A).
 *
 * Key architectural properties:
 *   - Includes ONLY public `litenpu.h`, own-directory `litenpu_w4_repack.h`,
 *     and standard C99 headers (zero dependency on `ggml.h`, internal driver
 *     headers, kernel headers, `compiler/`, or `core/`).
 *   - Zero global mutable state: every `litenpu_moe_cache_t*` instance is
 *     bound to a single `litenpu_device_t*` and owns its own BO pool, locks,
 *     optional background promotion worker, and Fiddler scheduler config.
 *   - Dynamic VRAM budgeting (`256 MiB` -> `64 GiB+`) via `litenpu_get_hw_info()`,
 *     `litenpu_get_device_info()`, and `litenpu_bo_alloc_caps()`, backed by a
 *     chunked multi-BO `DEVICE_ONLY` slab pool and `<= 256 MiB` chunked BO I/O.
 *   - Decode mode: equal per-layer slot partitioning + O(1) numerically stable
 *     exponential-decay LFU (`half = 32` default) + per-slot atomic pin refs +
 *     restrained rate-limited background promotion (strictly NO router prefetch).
 *   - Prefill mode: `begin_prefill` / `end_prefill` temporary whole-card slab
 *     pooling with automatic 2-slot Ping-Pong Staging BO overflow fallback.
 *   - Dual-mode Fiddler bandwidth balancer (`auto` / `additive` / `npu_first`)
 *     with per-instance env overrides (`LITENPU_MOE_SCHED_MODE`,
 *     `LITENPU_MOE_NPU_CAP`).
 */

#ifndef LITENPU_ADAPTERS_COMMON_LITENPU_MOE_CACHE_H
#define LITENPU_ADAPTERS_COMMON_LITENPU_MOE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"
#include "litenpu_w4_repack.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Constants & Defaults ------------------------------------------------------------------------- */

#define LITENPU_MOE_CACHE_ALIGN_BYTES          64u
#define LITENPU_MOE_MAX_IO_CHUNK_BYTES         (256ULL * 1024ULL * 1024ULL)  /* 256 MiB */
#define LITENPU_MOE_DEFAULT_BO_CHUNK_BYTES     (1024ULL * 1024ULL * 1024ULL) /* 1 GiB */
#define LITENPU_MOE_DEFAULT_DECAY_HALF         32.0
#define LITENPU_MOE_DEFAULT_PROMOTE_INTERVAL   4u
#define LITENPU_MOE_DEFAULT_PROMO_QUEUE_CAP    64u
#define LITENPU_MOE_PING_PONG_SLOTS            2u

/* Opaque Cache Handle & Enumerations ----------------------------------------------------------- */

typedef struct litenpu_moe_cache litenpu_moe_cache_t;

typedef enum {
    LITENPU_MOE_SCHED_AUTO      = 0,
    LITENPU_MOE_SCHED_ADDITIVE  = 1,
    LITENPU_MOE_SCHED_NPU_FIRST = 2
} litenpu_moe_sched_mode_t;

typedef enum {
    LITENPU_MOE_MODE_DECODE  = 0,
    LITENPU_MOE_MODE_PREFILL = 1
} litenpu_moe_mode_t;

/* Per-Slot Host Metadata & Repack Callback ----------------------------------------------------- */

/*
 * Host-side expert metadata owned by a cache slot (or ping-pong staging slot).
 * Buffers `super_scale` and `subblock_bias` are pre-allocated once per slot at
 * cache creation when configured via `meta_*_floats` (zero hot-path malloc).
 * The pointer returned inside `litenpu_moe_slot_pin_t` stays valid and
 * immutable until the matching `litenpu_moe_cache_unpin()` call.
 */
typedef struct {
    uint64_t gate_up_offset;
    uint64_t gate_up_bytes;
    uint64_t down_offset;
    uint64_t down_bytes;
    uint64_t shard_offsets[LITENPU_MAX_CORES];
    uint64_t shard_bytes[LITENPU_MAX_CORES];
    uint32_t num_shards;
    uint32_t flags;
    float   *super_scale;
    size_t   super_scale_cap;
    size_t   super_scale_len;
    float   *subblock_bias;
    size_t   subblock_bias_cap;
    size_t   subblock_bias_len;
    uint64_t user_tag;
} litenpu_moe_slot_meta_t;

/*
 * User-registered repack callback invoked during background promotion,
 * `load_sync` (when `opt_packed_data == NULL`), `prefill_acquire`, or
 * `ping_pong_acquire`.
 *
 * The callback writes packed expert weights into `[dst_host_buf, dst_host_buf +
 * slot_stride)` and updates metadata fields inside `meta_inout` (without
 * replacing `meta_inout->super_scale` or `meta_inout->subblock_bias` pointers).
 * Returns `LITENPU_OK` on success or negative `LITENPU_ERR_*`.
 */
typedef int (*litenpu_moe_repack_fn)(
    void                    *user_ctx,
    uint32_t                 layer_id,
    uint32_t                 expert_id,
    void                    *dst_host_buf,
    uint64_t                 slot_stride,
    litenpu_moe_slot_meta_t *meta_inout);

/* Configuration, Pin Handle, Info & Statistics ------------------------------------------------- */

typedef struct {
    uint32_t                 num_layers;                /* MoE layers assigned to this device (>= 1) */
    uint32_t                 experts_per_layer;         /* Experts per layer (>= 1) */
    uint64_t                 slot_stride;               /* All-in-One slot size in bytes (aligned up to >= 64B) */
    uint64_t                 vram_budget_bytes;         /* 0 = dynamic auto min(85% free, 88% vram) - reserved */
    uint64_t                 reserved_vram_bytes;       /* Headroom reserved for non-MoE tensors */
    uint64_t                 max_bo_chunk_bytes;        /* 0 = min(caps.max_alloc_bytes, 1 GiB) */
    uint64_t                 max_io_chunk_bytes;        /* 0 = 256 MiB */
    size_t                   meta_super_scale_floats;   /* Pre-allocated floats per slot (0 = none) */
    size_t                   meta_subblock_bias_floats; /* Pre-allocated floats per slot (0 = none) */
    double                   decay_half_life;           /* 0.0 = default 32.0 */
    uint32_t                 promote_interval_tokens;   /* 0 = default 4 tokens (use no_promote_throttle for 0) */
    bool                     no_promote_throttle;       /* True = allow promotion on every token */
    bool                     enable_bg_worker;          /* Spawn per-device background promotion thread */
    bool                     reserve_ping_pong;         /* Reserve 2-slot Ping-Pong Staging BO pair */
    bool                     ignore_env_overrides;      /* Skip LITENPU_MOE_SCHED_MODE/NPU_CAP env parsing */
    uint32_t                 promo_queue_cap;           /* 0 = default 64 */
    litenpu_moe_sched_mode_t sched_mode;                /* Default AUTO (overridable via env) */
    litenpu_moe_repack_fn    repack_fn;                 /* Optional repack callback */
    void                    *repack_user_ctx;           /* Opaque user pointer forwarded to repack_fn */
} litenpu_moe_cache_cfg_t;

typedef struct {
    litenpu_bo_t                  *slab_bo;      /* Target BO for OP_SET_BASE */
    uint64_t                       slot_offset;  /* 64B-aligned byte offset inside slab_bo */
    uint32_t                       slab_bo_idx;  /* Chunk index in slab pool (or 0/1 for ping-pong) */
    uint32_t                       slot_idx;     /* Global slot index (or 0/1 for ping-pong) */
    uint32_t                       layer_id;
    uint32_t                       expert_id;
    const litenpu_moe_slot_meta_t *meta;         /* Read-only metadata valid until unpin */
    bool                           is_ping_pong; /* True if backed by reserved 2-slot Ping-Pong BO */
    bool                           is_prefill;   /* True if acquired in Prefill whole-card pool mode */
} litenpu_moe_slot_pin_t;

typedef struct {
    uint64_t                 vram_total_bytes;
    uint64_t                 vram_free_at_create;
    uint64_t                 vram_budget_bytes;
    uint64_t                 allocated_slab_bytes;
    uint64_t                 ping_pong_bytes;
    uint64_t                 slot_stride;
    uint64_t                 bo_chunk_bytes;
    uint64_t                 io_chunk_bytes;
    uint32_t                 num_slab_bos;
    uint32_t                 slots_per_bo;
    uint32_t                 total_slots;
    uint32_t                 num_layers;
    uint32_t                 experts_per_layer;
    uint32_t                 decode_slots_per_layer;
    uint32_t                 ping_pong_slots;
    uint32_t                 bo_alloc_flags;
    double                   decay_half_life;
    litenpu_moe_sched_mode_t sched_mode;
    bool                     has_npu_cap_override;
    uint32_t                 npu_cap_override;
    bool                     bg_worker_running;
} litenpu_moe_cache_info_t;

typedef struct {
    uint64_t decode_lookups;
    uint64_t decode_hits;
    uint64_t decode_misses;
    uint64_t prefill_lookups;
    uint64_t prefill_hits;
    uint64_t prefill_loads;
    uint64_t ping_pong_loads;
    uint64_t bg_promotions_enqueued;
    uint64_t bg_promotions_completed;
    uint64_t bg_promotions_dropped;
    uint64_t evictions;
    uint64_t evictions_skipped_pinned;
    uint64_t bo_write_chunks;
    uint64_t bo_write_bytes;
} litenpu_moe_cache_stats_t;

/* Lifecycle & Query APIs ----------------------------------------------------------------------- */

void litenpu_moe_cache_cfg_init_default(litenpu_moe_cache_cfg_t *cfg);

int litenpu_moe_cache_create(
    litenpu_device_t              *dev,
    const litenpu_moe_cache_cfg_t *cfg,
    litenpu_moe_cache_t          **cache_out);

void litenpu_moe_cache_destroy(litenpu_moe_cache_t *cache);

int litenpu_moe_cache_get_info(
    const litenpu_moe_cache_t *cache,
    litenpu_moe_cache_info_t  *info_out);

int litenpu_moe_cache_get_stats(
    const litenpu_moe_cache_t *cache,
    litenpu_moe_cache_stats_t *stats_out);

litenpu_moe_mode_t litenpu_moe_cache_get_mode(const litenpu_moe_cache_t *cache);

/* Decayed-LFU Score Math ----------------------------------------------------------------------- */

/*
 * Numerically stable O(1) exponential-decay LFU score update:
 *   use[g] = log2(2^(use[g] - step / half_life) + 1) + step / half_life
 *          = max(a, b) + log2(1 + 2^(-|a - b|))
 * Never overflows `double` even for millions/billions of decode tokens.
 */
double litenpu_moe_decay_lfu_update(
    double   prev_score,
    bool     has_prev,
    uint64_t step,
    double   half_life);

/* Decode Pin / Unpin / Promotion / Sync Load APIs ---------------------------------------------- */

/* Advance the cache's decode token clock (used for LFU decay and promotion rate-limiting). */
uint64_t litenpu_moe_cache_step_token(litenpu_moe_cache_t *cache);

/*
 * Look up `(layer_id, expert_id)` in Decode mode and atomically pin it on hit.
 * Always updates the per-layer decayed-LFU score for `(layer_id, expert_id)`.
 * On hit: `*hit_out = true`, `pin_out` is populated with `in_flight_refs` incremented.
 * On miss: `*hit_out = false`, and if background worker is enabled and rate-limit
 * allows, enqueues a restrained promotion request (strictly reactive, NO prefetch).
 * Returns `LITENPU_ERR_BUSY` if the cache is currently in Prefill mode.
 */
int litenpu_moe_cache_lookup_pin(
    litenpu_moe_cache_t    *cache,
    uint32_t                layer_id,
    uint32_t                expert_id,
    bool                   *hit_out,
    litenpu_moe_slot_pin_t *pin_out);

/* Release a pin obtained from `lookup_pin`, `load_sync`, `prefill_acquire`, or `ping_pong_acquire`. */
int litenpu_moe_cache_unpin(
    litenpu_moe_cache_t          *cache,
    const litenpu_moe_slot_pin_t *pin);

/* Explicitly request a rate-limited background promotion for `(layer_id, expert_id)`. */
int litenpu_moe_cache_request_promote(
    litenpu_moe_cache_t *cache,
    uint32_t             layer_id,
    uint32_t             expert_id);

/* Wait until all queued/in-flight background promotions finish (safe in Decode mode). */
int litenpu_moe_cache_flush_bg(litenpu_moe_cache_t *cache);

/*
 * Synchronously load `(layer_id, expert_id)` into a cache slot (Decode layer
 * partition in Decode mode, or whole-card pool in Prefill mode).
 * If `opt_packed_data != NULL`, uploads those bytes directly (zero-padded up to
 * `slot_stride` if smaller); otherwise invokes `cfg->repack_fn`.
 * If `opt_pin_out != NULL`, atomically pins the loaded slot before returning.
 */
int litenpu_moe_cache_load_sync(
    litenpu_moe_cache_t           *cache,
    uint32_t                       layer_id,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *opt_pin_out);

/* Long Prefill Whole-Card Pooling & Ping-Pong Staging APIs ------------------------------------- */

/*
 * Wait for all in-flight decode pins and active background promotions to drain,
 * then temporarily merge all slab slots on this device into a single pool
 * dedicated to `layer_id`.
 * If `fits_whole_layer_out != NULL`, sets it to `(total_slots >= experts_per_layer)`.
 */
int litenpu_moe_cache_begin_prefill(
    litenpu_moe_cache_t *cache,
    uint32_t             layer_id,
    bool                *fits_whole_layer_out);

/*
 * Acquire and pin `expert_id` (of the active prefill layer) from the whole-card
 * slab pool. On hit, pins immediately with zero transfer; on miss, allocates an
 * empty or coldest unpinned slot from the whole-card pool and loads it.
 */
int litenpu_moe_cache_prefill_acquire(
    litenpu_moe_cache_t           *cache,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *pin_out);

/*
 * Acquire and pin Ping-Pong Staging BO slot `parity_idx & 1u` for streaming
 * fallback when `experts_per_layer > total_slots` (or when all slab slots are
 * pinned). Fails with `LITENPU_ERR_BUSY` if that parity slot is still pinned.
 * Release with `litenpu_moe_cache_unpin()`.
 */
int litenpu_moe_cache_ping_pong_acquire(
    litenpu_moe_cache_t           *cache,
    uint32_t                       parity_idx,
    uint32_t                       layer_id,
    uint32_t                       expert_id,
    const void                    *opt_packed_data,
    uint64_t                       opt_packed_bytes,
    const litenpu_moe_slot_meta_t *opt_meta,
    litenpu_moe_slot_pin_t        *pin_out);

/*
 * Drain prefill pins, return borrowed slab slots to their home layers (keeping
 * untouched layers' warm slots and the prefill layer's native slots intact),
 * and restore Decode mode.
 */
int litenpu_moe_cache_end_prefill(litenpu_moe_cache_t *cache);

/* Dual-Mode Fiddler Bandwidth Balancer --------------------------------------------------------- */

/*
 * Compute `K_npu_cap` (number of hit experts to offload to NPU in Decode):
 *   - Honors per-instance `LITENPU_MOE_NPU_CAP` override if present.
 *   - `NPU_FIRST`: returns `min(hit_count, top_k)`.
 *   - `ADDITIVE`: chooses `k in [0..min(hit_count, top_k)]` minimizing
 *     `max(k / bw_npu_gbps, (top_k - k) / bw_cpu_gbps)`.
 *   - `AUTO`: selects `ADDITIVE` on strong hosts (`bw_cpu >= 0.5 * bw_npu`),
 *     and `NPU_FIRST` on weak hosts or high-BW NPU (`bw_npu > 2.0 * bw_cpu`).
 */
uint32_t litenpu_moe_cache_compute_npu_cap(
    const litenpu_moe_cache_t *cache,
    uint32_t                   top_k,
    double                     bw_npu_gbps,
    double                     bw_cpu_gbps,
    uint32_t                   hit_count);

int litenpu_moe_cache_set_sched_mode(
    litenpu_moe_cache_t     *cache,
    litenpu_moe_sched_mode_t mode,
    bool                     clear_cap_override);

/* Chunked BO I/O Helpers (<= 256 MiB per kernel ioctl call) ------------------------------------ */

int litenpu_moe_cache_bo_write_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes,
    uint64_t          max_chunk_bytes,
    uint64_t         *chunks_out);

int litenpu_moe_cache_bo_read_chunked(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes,
    uint64_t          max_chunk_bytes);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_COMMON_LITENPU_MOE_CACHE_H */
