/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Persistent VexRiscv / Host C99/C11 Dynamic Model Job Scheduler & Framed "LXSL"
 * Runtime Control Server (Zero-Malloc).
 */

#include <stddef.h>

#include "litexnn_scheduler.h"

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITEXNN_SCHED_HAS_CSR 1
#    include <generated/csr.h>
#  endif
#  if __has_include(<libbase/uart.h>)
#    define LITEXNN_SCHED_HAS_LIBBASE_UART 1
#    include <libbase/uart.h>
#  endif
#endif

#define LITEXNN_SCHED_MAX_CAPACITY     65536u
#define LITEXNN_SCHED_RX_BLOCK_TIMEOUT 2000000u
#define LITEXNN_SCHED_MAX_READ_MEM     1024u

/* Little-Endian Wire Helpers ------------------------------------------------------------------- */

static inline uint16_t sched_decode_le16(const uint8_t b[2])
{
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static inline uint32_t sched_decode_le32(const uint8_t b[4])
{
    return ((uint32_t)b[0]) |
           (((uint32_t)b[1]) << 8) |
           (((uint32_t)b[2]) << 16) |
           (((uint32_t)b[3]) << 24);
}

static inline void sched_encode_le16(uint8_t dst[2], uint16_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
}

static inline void sched_encode_le32(uint8_t dst[4], uint32_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
}

static inline uint32_t sched_make_status_word(uint8_t busy, uint8_t slot_u8, uint32_t completed)
{
    return ((uint32_t)(busy & 1u)) |
           (((uint32_t)slot_u8) << 8) |
           ((completed & 0xFFFFu) << 16);
}

/* Address Translation Helpers (32-bit Physical RV32 vs 64-bit Host Arena) ---------------------- */

static inline void *sched_resolve_job_ptr(const litexnn_scheduler_t *sched, uint32_t addr32)
{
    if (addr32 == 0u) {
        return NULL;
    }
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u) {
        return (void *)(sched->addr_base + (uintptr_t)addr32);
    }
    return (void *)(uintptr_t)addr32;
}

static inline void *sched_resolve_mem_ptr(const litexnn_scheduler_t *sched, uint32_t addr32)
{
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u) {
        return (void *)(sched->addr_base + (uintptr_t)addr32);
    }
    return (void *)(uintptr_t)addr32;
}

static inline uint32_t sched_encode_table_addr32(const litexnn_scheduler_t *sched)
{
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u && sched->table != NULL &&
        (uintptr_t)sched->table >= sched->addr_base) {
        return (uint32_t)((uintptr_t)sched->table - sched->addr_base);
    }
    return (uint32_t)litexnn_hal_sched_get_table_base();
}

size_t litexnn_sched_sizeof(void)
{
    return sizeof(litexnn_scheduler_t);
}

/* Table Initialization & Attachment ------------------------------------------------------------ */

int litexnn_sched_init_table(
    litexnn_scheduler_t *sched,
    void                *table_mem,
    size_t               mem_bytes,
    uint32_t             capacity,
    uint32_t             default_arena_addr,
    uint32_t             default_arena_bytes)
{
    if (sched == NULL || table_mem == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if ((((uintptr_t)table_mem & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) ||
        (default_arena_addr != 0u && ((default_arena_addr & (LITEXNN_ALIGN_BYTES - 1u)) != 0u))) {
        return LITEXNN_ERR_ALIGNMENT;
    }
    if (capacity == 0u || capacity > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }

    size_t total_bytes = ((size_t)1u + (size_t)capacity) * sizeof(litexnn_job_desc_t);
    if (mem_bytes < total_bytes) {
        return LITEXNN_ERR_BOUNDS;
    }

    uintptr_t saved_base = (sizeof(uintptr_t) > 4u) ? sched->addr_base : (uintptr_t)0u;
    litexnn_memset(sched, 0, sizeof(*sched));
    sched->addr_base = saved_base;

    litexnn_memset(table_mem, 0, total_bytes);
    litexnn_job_table_t *table = (litexnn_job_table_t *)table_mem;
    table->magic               = LITEXNN_JOB_MAGIC;
    table->abi_version         = LITEXNN_JOB_ABI_VERSION;
    table->capacity            = capacity;
    table->boot_pending        = 0;
    table->default_arena_addr  = default_arena_addr;
    table->default_arena_bytes = default_arena_bytes;
    table->active_slot         = -1;
    table->active_job_id       = -1;
    table->next_seq            = 0u;
    table->completed_jobs      = 0u;
    table->failed_jobs         = 0u;
    table->cancelled_jobs      = 0u;
    table->flags               = 0u;

    sched->table = table;
    sched->slots = (litexnn_job_desc_t *)((uint8_t *)table_mem + sizeof(litexnn_job_table_t));

    litexnn_hal_sync_for_device(table_mem, (uint32_t)total_bytes);
    litexnn_hal_sched_set_table_base((uintptr_t)table_mem);
    litexnn_hal_sched_set_pending(0);
    litexnn_hal_sched_set_status(0u);
    return LITEXNN_OK;
}

int litexnn_sched_attach(
    litexnn_scheduler_t *sched,
    void                *table_mem,
    size_t               max_bytes)
{
    if (sched == NULL || table_mem == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (((uintptr_t)table_mem & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) {
        return LITEXNN_ERR_ALIGNMENT;
    }
    if (max_bytes != 0u && max_bytes < sizeof(litexnn_job_table_t)) {
        return LITEXNN_ERR_BOUNDS;
    }

    litexnn_hal_sync_for_cpu(table_mem, (uint32_t)sizeof(litexnn_job_table_t));

    litexnn_job_table_t *table = (litexnn_job_table_t *)table_mem;
    if (table->magic != LITEXNN_JOB_MAGIC) {
        return LITEXNN_ERR_BAD_MAGIC;
    }
    if (table->abi_version != LITEXNN_JOB_ABI_VERSION) {
        return LITEXNN_ERR_BAD_ABI;
    }
    if (table->capacity == 0u || table->capacity > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }

    size_t total_bytes = ((size_t)1u + (size_t)table->capacity) * sizeof(litexnn_job_desc_t);
    if (max_bytes != 0u && total_bytes > max_bytes) {
        return LITEXNN_ERR_BOUNDS;
    }

    litexnn_hal_sync_for_cpu(table_mem, (uint32_t)total_bytes);

    sched->table              = table;
    sched->slots              = (litexnn_job_desc_t *)((uint8_t *)table_mem + sizeof(litexnn_job_table_t));
    sched->cached_pkg_addr    = 0u;
    sched->cached_arena_addr  = 0u;
    sched->cached_arena_bytes = 0u;
    sched->ctx_valid          = 0u;

    litexnn_hal_sched_set_table_base((uintptr_t)table_mem);

    int32_t boot_p = table->boot_pending;
    if (boot_p > 0) {
        (void)litexnn_hal_sched_add_pending(boot_p);
        table->boot_pending = 0;
        litexnn_hal_sync_for_device(table, (uint32_t)sizeof(litexnn_job_table_t));
    } else if (boot_p < 0) {
        table->boot_pending = 0;
        litexnn_hal_sync_for_device(table, (uint32_t)sizeof(litexnn_job_table_t));
    }

    if (litexnn_hal_sched_get_pending() == 0 && boot_p == 0) {
        int32_t actual_pending = 0;
        for (uint32_t i = 0u; i < table->capacity; ++i) {
            if (sched->slots[i].state == (uint8_t)LITEXNN_JOB_PENDING) {
                actual_pending += 1;
            }
        }
        if (actual_pending > 0) {
            litexnn_hal_sched_set_pending(actual_pending);
        }
    }

    litexnn_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, table->completed_jobs));
    return LITEXNN_OK;
}

void litexnn_sched_set_addr_base(litexnn_scheduler_t *sched, uintptr_t addr_base)
{
    if (sched != NULL) {
        sched->addr_base = addr_base;
    }
}

void litexnn_sched_set_running_hook(
    litexnn_scheduler_t  *sched,
    litexnn_sched_hook_fn fn,
    void                 *user_data)
{
    if (sched != NULL) {
        sched->on_running_hook = fn;
        sched->on_running_user = user_data;
    }
}

/* Dynamic Job Addition, Cancellation & Reclamation --------------------------------------------- */

int litexnn_sched_add_job(
    litexnn_scheduler_t      *sched,
    const litexnn_job_desc_t *spec,
    uint32_t                 *slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL || spec == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (spec->pkg_addr == 0u) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (((spec->pkg_addr & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) ||
        (spec->arena_addr != 0u && ((spec->arena_addr & (LITEXNN_ALIGN_BYTES - 1u)) != 0u))) {
        return LITEXNN_ERR_ALIGNMENT;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }
    litexnn_hal_sync_for_cpu(
        sched->table,
        (uint32_t)(((size_t)1u + (size_t)cap) * sizeof(litexnn_job_desc_t))
    );
    cap = sched->table->capacity;

    int32_t chosen = -1;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITEXNN_JOB_FREE) {
            chosen = (int32_t)i;
            break;
        }
    }
    if (chosen < 0) {
        for (uint32_t i = 0u; i < cap; ++i) {
            uint8_t st = sched->slots[i].state;
            if ((st == (uint8_t)LITEXNN_JOB_DONE || st == (uint8_t)LITEXNN_JOB_CANCELLED) &&
                ((sched->slots[i].flags & LITEXNN_JOB_FLAG_AUTO_FREE) != 0u)) {
                chosen = (int32_t)i;
                break;
            }
        }
    }
    if (chosen < 0) {
        return LITEXNN_ERR_JOB_TABLE_FULL;
    }

    litexnn_job_desc_t *slot = &sched->slots[chosen];
    slot->state           = (uint8_t)LITEXNN_JOB_WRITING;
    slot->job_id          = spec->job_id;
    slot->priority        = spec->priority;
    slot->flags           = spec->flags;
    slot->submit_seq      = sched->table->next_seq++;
    slot->pkg_addr        = spec->pkg_addr;
    slot->pkg_bytes       = spec->pkg_bytes;
    slot->input_addr      = spec->input_addr;
    slot->output_addr     = spec->output_addr;
    slot->arena_addr      = spec->arena_addr;
    slot->arena_bytes     = spec->arena_bytes;
    slot->max_k_chunk     = spec->max_k_chunk;
    slot->result_rc       = 0;
    slot->cpu_cycles      = 0u;
    slot->hw_cycles       = 0ULL;
    slot->hw_stall_cycles = 0ULL;
    slot->state           = (uint8_t)LITEXNN_JOB_PENDING;

    litexnn_hal_sync_for_device(slot, (uint32_t)sizeof(litexnn_job_desc_t));
    litexnn_hal_sync_for_device(sched->table, (uint32_t)sizeof(litexnn_job_table_t));
    (void)litexnn_hal_sched_add_pending(1);

    if (slot_out != NULL) {
        *slot_out = (uint32_t)chosen;
    }
    return LITEXNN_OK;
}

int litexnn_sched_remove_job(
    litexnn_scheduler_t *sched,
    uint32_t             job_id,
    uint32_t            *slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }
    litexnn_hal_sync_for_cpu(
        sched->table,
        (uint32_t)(((size_t)1u + (size_t)cap) * sizeof(litexnn_job_desc_t))
    );
    cap = sched->table->capacity;

    /* 1. Never cancel or mutate an actively RUNNING job */
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITEXNN_JOB_RUNNING &&
            sched->slots[i].job_id == job_id) {
            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITEXNN_ERR_JOB_BUSY;
        }
    }

    /* 2. Cancel a queued PENDING job and decrement `sched_pending` */
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITEXNN_JOB_PENDING &&
            sched->slots[i].job_id == job_id) {
            sched->slots[i].state = ((sched->slots[i].flags & LITEXNN_JOB_FLAG_AUTO_FREE) != 0u)
                ? (uint8_t)LITEXNN_JOB_FREE
                : (uint8_t)LITEXNN_JOB_CANCELLED;
            sched->table->cancelled_jobs += 1u;

            litexnn_hal_sync_for_device(&sched->slots[i], (uint32_t)sizeof(litexnn_job_desc_t));
            litexnn_hal_sync_for_device(sched->table, (uint32_t)sizeof(litexnn_job_table_t));
            (void)litexnn_hal_sched_add_pending(-1);

            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITEXNN_OK;
        }
    }

    /* 3. Reclaim a historical DONE / ERROR / CANCELLED slot back to FREE */
    for (uint32_t i = 0u; i < cap; ++i) {
        uint8_t st = sched->slots[i].state;
        if ((st == (uint8_t)LITEXNN_JOB_DONE ||
             st == (uint8_t)LITEXNN_JOB_ERROR ||
             st == (uint8_t)LITEXNN_JOB_CANCELLED) &&
            sched->slots[i].job_id == job_id) {
            litexnn_memset(&sched->slots[i], 0, sizeof(litexnn_job_desc_t));
            litexnn_hal_sync_for_device(&sched->slots[i], (uint32_t)sizeof(litexnn_job_desc_t));
            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITEXNN_OK;
        }
    }

    return LITEXNN_ERR_JOB_NOT_FOUND;
}

int litexnn_sched_reclaim_finished(litexnn_scheduler_t *sched)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }
    litexnn_hal_sync_for_cpu(
        sched->table,
        (uint32_t)(((size_t)1u + (size_t)cap) * sizeof(litexnn_job_desc_t))
    );
    cap = sched->table->capacity;

    int reclaimed = 0;
    for (uint32_t i = 0u; i < cap; ++i) {
        uint8_t st = sched->slots[i].state;
        if (st == (uint8_t)LITEXNN_JOB_DONE ||
            st == (uint8_t)LITEXNN_JOB_ERROR ||
            st == (uint8_t)LITEXNN_JOB_CANCELLED) {
            litexnn_memset(&sched->slots[i], 0, sizeof(litexnn_job_desc_t));
            litexnn_hal_sync_for_device(&sched->slots[i], (uint32_t)sizeof(litexnn_job_desc_t));
            reclaimed += 1;
        }
    }
    return reclaimed;
}

/* Single-Job Dispatch & Persistent Execution Loop ---------------------------------------------- */

int litexnn_sched_step(litexnn_scheduler_t *sched, int *executed_slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (executed_slot_out != NULL) {
        *executed_slot_out = -1;
    }

    int32_t pending = litexnn_hal_sched_get_pending();
    if (pending <= 0) {
        litexnn_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));
        return LITEXNN_OK;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITEXNN_SCHED_MAX_CAPACITY) {
        return LITEXNN_ERR_BOUNDS;
    }
    litexnn_hal_sync_for_cpu(
        sched->table,
        (uint32_t)(((size_t)1u + (size_t)cap) * sizeof(litexnn_job_desc_t))
    );
    cap = sched->table->capacity;

    int32_t best_idx = -1;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state != (uint8_t)LITEXNN_JOB_PENDING) {
            continue;
        }
        if (best_idx < 0) {
            best_idx = (int32_t)i;
        } else {
            const litexnn_job_desc_t *cand = &sched->slots[i];
            const litexnn_job_desc_t *best = &sched->slots[best_idx];
            if (cand->priority > best->priority) {
                best_idx = (int32_t)i;
            } else if (cand->priority == best->priority &&
                       ((int32_t)(cand->submit_seq - best->submit_seq) < 0)) {
                best_idx = (int32_t)i;
            }
        }
    }

    if (best_idx < 0) {
        litexnn_hal_sched_set_pending(0);
        litexnn_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));
        return LITEXNN_OK;
    }

    litexnn_job_desc_t *slot = &sched->slots[best_idx];
    slot->state                 = (uint8_t)LITEXNN_JOB_RUNNING;
    sched->table->active_slot   = best_idx;
    sched->table->active_job_id = (int32_t)slot->job_id;

    litexnn_hal_sync_for_device(slot, (uint32_t)sizeof(litexnn_job_desc_t));
    litexnn_hal_sync_for_device(sched->table, (uint32_t)sizeof(litexnn_job_table_t));
    litexnn_hal_sched_set_status(
        sched_make_status_word(1u, (uint8_t)(best_idx & 0xFF), sched->table->completed_jobs)
    );

    if (sched->on_running_hook != NULL) {
        (void)sched->on_running_hook(sched, sched->on_running_user);
    }

    uint32_t pkg_addr32   = slot->pkg_addr;
    uint32_t pkg_bytes    = slot->pkg_bytes;
    uint32_t in_addr32    = slot->input_addr;
    uint32_t out_addr32   = slot->output_addr;
    uint32_t arena_addr32 = (slot->arena_addr != 0u) ? slot->arena_addr : sched->table->default_arena_addr;
    uint32_t arena_bytes  = (slot->arena_bytes != 0u) ? slot->arena_bytes : sched->table->default_arena_bytes;
    uint32_t max_k_chunk  = slot->max_k_chunk;
    uint16_t job_flags    = slot->flags;

    const void *pkg_ptr = sched_resolve_job_ptr(sched, pkg_addr32);
    void       *arn_ptr = sched_resolve_job_ptr(sched, arena_addr32);
    const void *in_ptr  = sched_resolve_job_ptr(sched, in_addr32);
    void       *out_ptr = sched_resolve_job_ptr(sched, out_addr32);

    int      rc              = LITEXNN_OK;
    uint32_t cpu_elapsed     = 0u;
    uint64_t hw_cycles       = 0ULL;
    uint64_t hw_stall_cycles = 0ULL;

    if (sched->ctx_valid == 0u ||
        sched->cached_pkg_addr != pkg_addr32 ||
        sched->cached_arena_addr != arena_addr32 ||
        sched->cached_arena_bytes != arena_bytes) {
        if (pkg_ptr != NULL) {
            litexnn_hal_sync_for_cpu(
                pkg_ptr,
                (pkg_bytes != 0u) ? pkg_bytes : (uint32_t)sizeof(litexnn_pkg_header_t)
            );
        }
        rc = litexnn_init(
            &sched->model_ctx,
            pkg_ptr,
            (size_t)pkg_bytes,
            arn_ptr,
            (size_t)arena_bytes
        );
        if (rc == LITEXNN_OK) {
            sched->cached_pkg_addr    = pkg_addr32;
            sched->cached_arena_addr  = arena_addr32;
            sched->cached_arena_bytes = arena_bytes;
            sched->ctx_valid          = 1u;
        } else {
            sched->ctx_valid = 0u;
        }
    }

    if (rc == LITEXNN_OK) {
        litexnn_set_max_k_chunk(&sched->model_ctx, max_k_chunk);
        if (in_ptr != NULL && sched->model_ctx.hdr != NULL && sched->model_ctx.hdr->input_bytes > 0u) {
            litexnn_hal_sync_for_cpu(in_ptr, sched->model_ctx.hdr->input_bytes);
        }

        uint32_t t0 = litexnn_hal_read_cycles32();
        rc = litexnn_run(&sched->model_ctx, in_ptr, out_ptr);
        uint32_t t1 = litexnn_hal_read_cycles32();
        cpu_elapsed = t1 - t0;

        litexnn_run_stats_t stats;
        litexnn_get_last_stats(&sched->model_ctx, &stats);
        hw_cycles       = stats.hw_cycles;
        hw_stall_cycles = stats.hw_stall_cycles;

        if (rc == LITEXNN_OK && out_ptr != NULL &&
            sched->model_ctx.hdr != NULL && sched->model_ctx.hdr->output_bytes > 0u) {
            litexnn_hal_sync_for_device(out_ptr, sched->model_ctx.hdr->output_bytes);
        }
    }

    if (rc != LITEXNN_OK) {
        sched->ctx_valid = 0u;
    }

    slot->result_rc       = (int32_t)rc;
    slot->cpu_cycles      = cpu_elapsed;
    slot->hw_cycles       = hw_cycles;
    slot->hw_stall_cycles = hw_stall_cycles;

    sched->table->active_slot   = -1;
    sched->table->active_job_id = -1;
    if (rc == LITEXNN_OK) {
        sched->table->completed_jobs += 1u;
        slot->state = ((job_flags & LITEXNN_JOB_FLAG_AUTO_FREE) != 0u)
            ? (uint8_t)LITEXNN_JOB_FREE
            : (uint8_t)LITEXNN_JOB_DONE;
    } else {
        sched->table->failed_jobs += 1u;
        slot->state = (uint8_t)LITEXNN_JOB_ERROR;
    }

    litexnn_hal_sync_for_device(slot, (uint32_t)sizeof(litexnn_job_desc_t));
    litexnn_hal_sync_for_device(sched->table, (uint32_t)sizeof(litexnn_job_table_t));

    (void)litexnn_hal_sched_add_pending(-1);
    litexnn_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));

    if (executed_slot_out != NULL) {
        *executed_slot_out = (int)best_idx;
    }
    return rc;
}

int litexnn_sched_run_forever(
    litexnn_scheduler_t  *sched,
    litexnn_sched_hook_fn idle_or_poll_hook,
    void                 *user_data)
{
    if (sched == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    for (;;) {
        if (idle_or_poll_hook != NULL) {
            int hrc = idle_or_poll_hook(sched, user_data);
            if (hrc != 0) {
                return hrc;
            }
        }
        if (sched->table != NULL && litexnn_hal_sched_get_pending() > 0) {
            (void)litexnn_sched_step(sched, NULL);
        }
    }
}

/* Framed "LXSL" Runtime Serial Control Server -------------------------------------------------- */

static int sched_read_exact(
    litexnn_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *dst,
    size_t               len)
{
    for (size_t i = 0u; i < len; ++i) {
        if (getc_fn(&dst[i], timeout_loops) != LITEXNN_OK) {
            return LITEXNN_ERR_IO;
        }
    }
    return LITEXNN_OK;
}

static void sched_drain_rx(
    litexnn_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    size_t               len)
{
    uint8_t dummy = 0u;
    for (size_t i = 0u; i < len; ++i) {
        if (getc_fn(&dummy, timeout_loops) != LITEXNN_OK) {
            break;
        }
    }
}

static void sched_send_reply_frame(
    litexnn_uart_putc_fn tx_putc,
    const uint8_t       *payload,
    uint32_t             len)
{
    uint8_t hdr[15];
    sched_encode_le32(&hdr[0], LITEXNN_SERIAL_SYNC);
    hdr[4] = (uint8_t)LITEXNN_SERIAL_CMD_REPLY;
    sched_encode_le16(&hdr[5], 0u);
    sched_encode_le32(&hdr[7], len);
    sched_encode_le32(&hdr[11], len);

    for (size_t i = 0u; i < sizeof(hdr); ++i) {
        tx_putc(hdr[i]);
    }
    for (uint32_t i = 0u; i < len; ++i) {
        tx_putc(payload[i]);
    }

    uint32_t crc = litexnn_crc32(payload, (size_t)len);
    uint8_t  crc_bytes[4];
    sched_encode_le32(crc_bytes, crc);
    for (size_t i = 0u; i < sizeof(crc_bytes); ++i) {
        tx_putc(crc_bytes[i]);
    }
}

int litexnn_sched_service_serial_once(
    litexnn_scheduler_t *sched,
    litexnn_uart_getc_fn rx_poll_getc,
    litexnn_uart_getc_fn rx_blocking_getc,
    litexnn_uart_putc_fn tx_putc)
{
    if (sched == NULL || rx_poll_getc == NULL || rx_blocking_getc == NULL || tx_putc == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint8_t ch      = 0u;
    uint8_t matched = 0u;
    while (rx_poll_getc(&ch, 0u) == LITEXNN_OK) {
        sched->sync_win = (sched->sync_win >> 8) | (((uint32_t)ch) << 24);
        if (sched->sync_cnt < 4u) {
            sched->sync_cnt += 1u;
        }
        if (sched->sync_cnt >= 4u && sched->sync_win == LITEXNN_SERIAL_SYNC) {
            sched->sync_win = 0u;
            sched->sync_cnt = 0u;
            matched         = 1u;
            break;
        }
    }

    if (matched == 0u) {
        return LITEXNN_OK;
    }

    uint8_t meta[11];
    if (sched_read_exact(rx_blocking_getc, LITEXNN_SCHED_RX_BLOCK_TIMEOUT, meta, sizeof(meta)) != LITEXNN_OK) {
        tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
        return LITEXNN_OK;
    }

    uint8_t  cmd         = meta[0];
    uint16_t seq         = sched_decode_le16(&meta[1]);
    uint32_t chunk_len   = sched_decode_le32(&meta[3]);
    uint32_t total_bytes = sched_decode_le32(&meta[7]);
    (void)seq;
    (void)total_bytes;

    if (chunk_len > (uint32_t)sizeof(sched->rx_scratch)) {
        if (chunk_len <= (64u * 1024u)) {
            sched_drain_rx(rx_blocking_getc, LITEXNN_SCHED_RX_BLOCK_TIMEOUT, (size_t)chunk_len + 4u);
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
        return LITEXNN_OK;
    }

    if (chunk_len > 0u) {
        if (sched_read_exact(
                rx_blocking_getc,
                LITEXNN_SCHED_RX_BLOCK_TIMEOUT,
                sched->rx_scratch,
                (size_t)chunk_len) != LITEXNN_OK) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
    }

    uint8_t crc_raw[4];
    if (sched_read_exact(
            rx_blocking_getc,
            LITEXNN_SCHED_RX_BLOCK_TIMEOUT,
            crc_raw,
            sizeof(crc_raw)) != LITEXNN_OK) {
        tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
        return LITEXNN_OK;
    }

    uint32_t rx_crc   = sched_decode_le32(crc_raw);
    uint32_t calc_crc = litexnn_crc32(sched->rx_scratch, (size_t)chunk_len);
    if (calc_crc != rx_crc) {
        tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
        return LITEXNN_OK;
    }

    switch (cmd) {
    case LITEXNN_SERIAL_CMD_PING: {
        static const uint8_t k_pong[4] = { 'P', 'O', 'N', 'G' };
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        sched_send_reply_frame(tx_putc, k_pong, 4u);
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_WRITE_MEM: {
        if (chunk_len < 4u) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        uint32_t dst_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t write_len  = chunk_len - 4u;
        void    *dst_ptr    = sched_resolve_mem_ptr(sched, dst_addr32);
        if (write_len > 0u && dst_ptr != NULL) {
            litexnn_memcpy(dst_ptr, &sched->rx_scratch[4], (size_t)write_len);
            litexnn_hal_sync_for_device(dst_ptr, write_len);
        }
        if (sched->ctx_valid != 0u) {
            uint32_t pkg_start = sched->cached_pkg_addr;
            uint32_t pkg_end   = pkg_start + sched->model_ctx.pkg_total_bytes;
            uint32_t wr_end    = dst_addr32 + write_len;
            if (dst_addr32 == pkg_start || (dst_addr32 < pkg_end && wr_end > pkg_start)) {
                sched->ctx_valid = 0u;
            }
        }
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_READ_MEM: {
        if (chunk_len != 8u) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        uint32_t src_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t read_len   = sched_decode_le32(&sched->rx_scratch[4]);
        if (read_len > LITEXNN_SCHED_MAX_READ_MEM) {
            read_len = LITEXNN_SCHED_MAX_READ_MEM;
        }
        const void *src_ptr = sched_resolve_mem_ptr(sched, src_addr32);
        if (read_len > 0u && src_ptr != NULL) {
            litexnn_hal_sync_for_cpu(src_ptr, read_len);
            sched_send_reply_frame(tx_putc, (const uint8_t *)src_ptr, read_len);
        } else {
            sched_send_reply_frame(tx_putc, sched->rx_scratch, 0u);
        }
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_ADD_JOB: {
        if (chunk_len != (uint32_t)sizeof(litexnn_job_desc_t)) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        litexnn_job_desc_t spec;
        litexnn_memcpy(&spec, sched->rx_scratch, sizeof(spec));
        uint32_t slot_idx = 0xFFFFFFFFu;
        int      rc       = litexnn_sched_add_job(sched, &spec, &slot_idx);
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], slot_idx);
        sched_encode_le32(&reply[8], (uint32_t)litexnn_hal_sched_get_pending());
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_REMOVE_JOB: {
        if (chunk_len != 4u) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        uint32_t job_id   = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t slot_idx = 0xFFFFFFFFu;
        int      rc       = litexnn_sched_remove_job(sched, job_id, &slot_idx);
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], slot_idx);
        sched_encode_le32(&reply[8], (uint32_t)litexnn_hal_sched_get_pending());
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_QUERY_STATUS: {
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        if (sched->table != NULL) {
            litexnn_hal_sync_for_cpu(sched->table, (uint32_t)sizeof(litexnn_job_table_t));
        }
        int32_t  pending        = litexnn_hal_sched_get_pending();
        int32_t  active_slot    = (sched->table != NULL) ? sched->table->active_slot : -1;
        int32_t  active_job_id  = (sched->table != NULL) ? sched->table->active_job_id : -1;
        uint32_t completed_jobs = (sched->table != NULL) ? sched->table->completed_jobs : 0u;
        uint32_t failed_jobs    = (sched->table != NULL) ? sched->table->failed_jobs : 0u;
        uint32_t cancelled_jobs = (sched->table != NULL) ? sched->table->cancelled_jobs : 0u;
        uint32_t table_base32   = sched_encode_table_addr32(sched);

        uint8_t reply[28];
        sched_encode_le32(&reply[0],  (uint32_t)pending);
        sched_encode_le32(&reply[4],  (uint32_t)active_slot);
        sched_encode_le32(&reply[8],  (uint32_t)active_job_id);
        sched_encode_le32(&reply[12], completed_jobs);
        sched_encode_le32(&reply[16], failed_jobs);
        sched_encode_le32(&reply[20], cancelled_jobs);
        sched_encode_le32(&reply[24], table_base32);
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_SET_TABLE: {
        if (chunk_len != 8u) {
            tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
            return LITEXNN_OK;
        }
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        uint32_t table_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t max_bytes    = sched_decode_le32(&sched->rx_scratch[4]);
        int      rc           = litexnn_sched_attach(
            sched,
            sched_resolve_mem_ptr(sched, table_addr32),
            (size_t)max_bytes
        );
        uint32_t cap = (rc == LITEXNN_OK && sched->table != NULL) ? sched->table->capacity : 0u;
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], cap);
        sched_encode_le32(&reply[8], (uint32_t)litexnn_hal_sched_get_pending());
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        return LITEXNN_OK;
    }

    case LITEXNN_SERIAL_CMD_REBOOT:
        tx_putc((uint8_t)LITEXNN_SERIAL_ACK);
        return 1;

    default:
        tx_putc((uint8_t)LITEXNN_SERIAL_NAK);
        return LITEXNN_OK;
    }
}

/* LiteX Hardware UART Non-Blocking Poll Hook --------------------------------------------------- */

#if defined(LITEXNN_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
static int sched_litex_uart_poll_getc(uint8_t *ch, uint32_t timeout_loops)
{
    (void)timeout_loops;
#if defined(LITEXNN_SCHED_HAS_LIBBASE_UART)
    if (!uart_read_nonblock()) {
        return LITEXNN_ERR_IO;
    }
    *ch = (uint8_t)uart_read();
    return LITEXNN_OK;
#else
    if (uart_rxempty_read()) {
        return LITEXNN_ERR_IO;
    }
    *ch = (uint8_t)uart_rxtx_read();
    uart_ev_pending_write(1u);
    return LITEXNN_OK;
#endif
}

static int sched_litex_uart_blocking_getc(uint8_t *ch, uint32_t timeout_loops)
{
    uint32_t loops = 0u;
#if defined(LITEXNN_SCHED_HAS_LIBBASE_UART)
    while (!uart_read_nonblock()) {
        if (timeout_loops != 0u && ++loops >= timeout_loops) {
            return LITEXNN_ERR_IO;
        }
    }
    *ch = (uint8_t)uart_read();
    return LITEXNN_OK;
#else
    while (uart_rxempty_read()) {
        if (timeout_loops != 0u && ++loops >= timeout_loops) {
            return LITEXNN_ERR_IO;
        }
    }
    *ch = (uint8_t)uart_rxtx_read();
    uart_ev_pending_write(1u);
    return LITEXNN_OK;
#endif
}

static void sched_litex_uart_putc(uint8_t ch)
{
#if defined(LITEXNN_SCHED_HAS_LIBBASE_UART)
    uart_write((char)ch);
#else
    while (uart_txfull_read()) {
    }
    uart_rxtx_write((uint32_t)ch);
#endif
}
#endif /* LITEXNN_SCHED_HAS_CSR && CSR_UART_BASE */

int litexnn_sched_poll_litex_uart(litexnn_scheduler_t *sched, void *user_data)
{
    (void)user_data;
#if defined(LITEXNN_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
    return litexnn_sched_service_serial_once(
        sched,
        sched_litex_uart_poll_getc,
        sched_litex_uart_blocking_getc,
        sched_litex_uart_putc
    );
#else
    (void)sched;
    return LITEXNN_OK;
#endif
}
