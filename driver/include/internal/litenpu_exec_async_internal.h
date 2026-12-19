/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Owner-private async-slot/batch layout/state for `driver/common/litenpu_exec_async.c`.
 * Included only by the async owner translation unit.
 */

#ifndef LITENPU_DRV_EXEC_ASYNC_INTERNAL_H
#define LITENPU_DRV_EXEC_ASYNC_INTERNAL_H

#include "litenpu_types.h"
#include "litenpu_session.h"
#include "litenpu_runner.h"
#include "litenpu_runtime_config.h"

#ifndef LITENPU_SESSION_MAX_ASYNC_SLOTS
#define LITENPU_SESSION_MAX_ASYNC_SLOTS LITENPU_RUNNER_MAX_ARENA_SLOTS
#endif

typedef struct {
    uint32_t stage_active;
    uint32_t active_slot;
    uint32_t stage_caps_ready;
    uint32_t reserved;
    size_t   in_used;
    size_t   out_used;
    size_t   in_arena_cap;
    size_t   out_arena_cap;
    size_t   in_slot_stride;
    size_t   out_slot_stride;
    size_t   stage_block_bytes;
    uint8_t *stage_block;
    uint8_t *in_base;
    uint8_t *out_base;
} sess_batch_runtime_t;

struct litenpu_exec_async_slot {
    bool                   in_use;
    bool                   waiting;
    bool                   is_sync_fallback;
    bool                   failed_cleanup;
    bool                   poll_completed;
    bool                   has_arena_slot;
    uint32_t               arena_slot_idx;
    uint64_t               handle_id;
    litenpu_runner_async_t runner_req;
    int                    saved_rc;
    litenpu_run_stats_t    saved_stats;
    uint32_t               num_in;
    uint32_t               num_out;
};

struct litenpu_exec_async_state {
    struct litenpu_exec_async_slot *async_slots;
    uint32_t                        async_slot_cap;
    bool                            async_slots_heap;
    uint64_t                        next_async_id;
    uint32_t                        async_rr_cursor;
    sess_batch_runtime_t            batch_runtime;
    void                           *async_heap_block;
    litenpu_batch_item_t           *ctx_batch_items;
    uint32_t                        ctx_batch_items_cap;
    struct litenpu_exec_async_slot  static_async_slots[LITENPU_SESSION_STATIC_ASYNC_SLOTS];
};

#endif /* LITENPU_DRV_EXEC_ASYNC_INTERNAL_H */
