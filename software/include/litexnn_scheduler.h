/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Persistent VexRiscv / Host C99/C11 Dynamic Model Job Scheduler & Framed "LXSL"
 * Runtime Control Server (Zero-Malloc).
 */

#ifndef LITEXNN_SCHEDULER_H
#define LITEXNN_SCHEDULER_H

#include <stddef.h>
#include <stdint.h>

#include "litexnn_abi.h"
#include "litexnn_hal.h"
#include "litexnn_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Scratch buffer size for framed "LXSL" control commands (supports 1024B WRITE_MEM chunks) */
#define LITEXNN_SCHED_RX_SCRATCH_BYTES 1088u

/* Persistent LRU context cache slots for zero-reinit multi-model switching */
#define LITEXNN_SCHED_CTX_CACHE_SLOTS  4u

typedef struct {
    litexnn_context_t ctx;
    uint32_t          pkg_addr;
    uint32_t          arena_addr;
    uint32_t          arena_bytes;
    uint32_t          last_used_tick;
    uint8_t           valid;
    uint8_t           reserved[3];
} litexnn_sched_ctx_slot_t;

struct litexnn_scheduler;
typedef int (*litexnn_sched_hook_fn)(struct litexnn_scheduler *sched, void *user_data);

/* Zero-malloc persistent job scheduler state */
typedef struct litexnn_scheduler {
    litexnn_job_table_t      *table;
    litexnn_job_desc_t       *slots;
    uintptr_t                 addr_base;
    litexnn_context_t         model_ctx;
    litexnn_sched_ctx_slot_t  ctx_cache[LITEXNN_SCHED_CTX_CACHE_SLOTS];
    uint32_t                  ctx_lru_tick;
    uint32_t                  cached_pkg_addr;
    uint32_t                  cached_arena_addr;
    uint32_t                  cached_arena_bytes;
    uint8_t                   ctx_valid;
    uint8_t               sync_cnt;
    uint16_t              reserved_u16;
    uint32_t              sync_win;
    uint32_t              batch_jobs_ok;
    uint32_t              batch_jobs_fail;
    uint64_t              batch_e2e_cycles;
    uint64_t              batch_init_cycles;
    uint64_t              batch_hw_cycles;
    uint64_t              batch_stall_cycles;
    uint64_t              batch_im2col_cycles;
    uint64_t              batch_cpu_op_cycles;
    uint64_t              batch_compact_cycles;
    uint64_t              batch_sync_cycles;
    uint64_t              batch_io_cycles;
    uint64_t              batch_mmio_cycles;
    uint32_t              batch_tiles;
    uint32_t              batch_syncs;
    litexnn_layer_prof_t  layer_prof[LITEXNN_MAX_LAYER_PROF];
    uint8_t               rx_scratch[LITEXNN_SCHED_RX_SCRATCH_BYTES] __attribute__((aligned(64)));
    litexnn_sched_hook_fn on_running_hook;
    void                 *on_running_user;
    litexnn_uart_putc_fn  log_putc;
} litexnn_scheduler_t;

/* Query sizeof(litexnn_scheduler_t) for FFI / ctypes callers */
size_t litexnn_sched_sizeof(void);

/* Query compiled `LITEXNN_SCHED_DEBUG` level (`LITEXNN_SCHED_DEBUG_SILENT` / `INFO` / `PROFILE`) */
int litexnn_sched_debug_level(void);

/* Configure optional character sink for `[SCHED]` debug logs (`NULL` = default UART / stdout) */
void litexnn_sched_set_log_putc(litexnn_scheduler_t *sched, litexnn_uart_putc_fn log_putc);

/* Initialize a fresh 64B-aligned DDR JobTable + `capacity` empty slots */
int litexnn_sched_init_table(
    litexnn_scheduler_t *sched,
    void                *table_mem,
    size_t               mem_bytes,
    uint32_t             capacity,
    uint32_t             default_arena_addr,
    uint32_t             default_arena_bytes);

/* Attach to a pre-staged DDR JobTable (e.g. loaded via serialboot, SFL, or SDCard) */
int litexnn_sched_attach(
    litexnn_scheduler_t *sched,
    void                *table_mem,
    size_t               max_bytes);

/* Configure optional 64-bit host simulated DDR base address (`0` on 32-bit RV32) */
void litexnn_sched_set_addr_base(litexnn_scheduler_t *sched, uintptr_t addr_base);

/* Configure optional hook invoked while the selected slot is in `LITEXNN_JOB_RUNNING` */
void litexnn_sched_set_running_hook(
    litexnn_scheduler_t  *sched,
    litexnn_sched_hook_fn fn,
    void                 *user_data);

/* Dynamically enqueue a new job into a FREE (or AUTO_FREE finished) slot */
int litexnn_sched_add_job(
    litexnn_scheduler_t      *sched,
    const litexnn_job_desc_t *spec,
    uint32_t                 *slot_out);

/* Cancel a PENDING job (`-1` pending) or reclaim a finished slot; refuses RUNNING (`ERR_JOB_BUSY`) */
int litexnn_sched_remove_job(
    litexnn_scheduler_t *sched,
    uint32_t             job_id,
    uint32_t            *slot_out);

/* Reclaim all DONE / ERROR / CANCELLED slots back to FREE; returns count reclaimed (>= 0) */
int litexnn_sched_reclaim_finished(litexnn_scheduler_t *sched);

/* Execute at most one highest-priority FIFO-tie-broken PENDING job */
int litexnn_sched_step(litexnn_scheduler_t *sched, int *executed_slot_out);

/* Persistent polling daemon loop (`idle_or_poll_hook` returning non-zero exits cleanly) */
int litexnn_sched_run_forever(
    litexnn_scheduler_t  *sched,
    litexnn_sched_hook_fn idle_or_poll_hook,
    void                 *user_data);

/* Non-blocking framed "LXSL" runtime serial command server (returns 1 on CMD_REBOOT) */
int litexnn_sched_service_serial_once(
    litexnn_scheduler_t *sched,
    litexnn_uart_getc_fn rx_poll_getc,
    litexnn_uart_getc_fn rx_blocking_getc,
    litexnn_uart_putc_fn tx_putc);

/* LiteX hardware UART poll hook compatible with `litexnn_sched_run_forever` */
int litexnn_sched_poll_litex_uart(litexnn_scheduler_t *sched, void *user_data);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_SCHEDULER_H */
