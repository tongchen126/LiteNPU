/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Generic Persistent LiteXNN Dynamic Model Scheduler Firmware (`litexnn_scheduler_fw.bin`).
 *
 * Attaches to a pre-staged DDR JobTable (e.g. uploaded via BIOS `serialboot` or SDCard `boot.json`)
 * or initializes a fresh 64-slot JobTable at `MAIN_RAM_BASE + 0x00040000`, then continuously polls
 * `sched_pending` and services live framed "LXSL" control commands over UART without model-specific
 * recompilation or FPGA bitstream re-synthesis.
 */

#include <stdint.h>

#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <irq.h>
#include <libbase/uart.h>
#include <system.h>

#include "litexnn_scheduler.h"

#if LITEXNN_SCHED_DEBUG >= LITEXNN_SCHED_DEBUG_INFO
#include <stdio.h>
#endif

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

#ifndef LITEXNN_DEFAULT_TABLE_OFFSET
#define LITEXNN_DEFAULT_TABLE_OFFSET 0x00040000UL
#endif

#ifndef LITEXNN_DEFAULT_TABLE_SLOTS
#define LITEXNN_DEFAULT_TABLE_SLOTS 64u
#endif

#ifndef LITEXNN_DEFAULT_ARENA_OFFSET
#define LITEXNN_DEFAULT_ARENA_OFFSET 0x00080000UL
#endif

#ifndef LITEXNN_DEFAULT_ARENA_BYTES
#define LITEXNN_DEFAULT_ARENA_BYTES 0x00080000UL
#endif

static litexnn_scheduler_t g_sched __attribute__((aligned(64)));

int main(void)
{
#ifdef CONFIG_CPU_HAS_INTERRUPT
    irq_setmask(0);
    irq_setie(1);
#endif
    uart_init();

#if LITEXNN_SCHED_DEBUG >= LITEXNN_SCHED_DEBUG_INFO
    printf("\n[LITEXNN_SCHED_BOOT]\n");

    litexnn_hw_caps_t caps;
    int caps_rc = litexnn_hal_read_caps(&caps);

#if defined(CSR_LITEXNN_CAPS0_ADDR)
    uint32_t raw_caps0 = litexnn_caps0_read();
    uint32_t raw_caps1 = litexnn_caps1_read();
    uint32_t raw_dmask = litexnn_dtype_mask_read();
#elif defined(CSR_LITEXNN_ENGINE_CAPS0_ADDR)
    uint32_t raw_caps0 = litexnn_engine_caps0_read();
    uint32_t raw_caps1 = litexnn_engine_caps1_read();
    uint32_t raw_dmask = litexnn_engine_dtype_mask_read();
#else
    uint32_t raw_caps0 = 0u;
    uint32_t raw_caps1 = 0u;
    uint32_t raw_dmask = caps.dtype_mask;
#endif

    printf("[HW_CAPS] {\"rc\":%d,\"caps0\":\"0x%08lx\",\"caps1\":\"0x%08lx\","
           "\"dtype_mask\":\"0x%08lx\",\"feature_mask\":\"0x%08lx\",\"abi\":%u,\"tile_m\":%u,\"tile_n\":%u,"
           "\"tile_k\":%u,\"simd_k\":%u,\"lanes_n\":%u,\"dma_bytes\":%u,\"num_engines\":%u,"
           "\"onchip_arena_bytes\":%lu}\n",
           caps_rc,
           (unsigned long)raw_caps0,
           (unsigned long)raw_caps1,
           (unsigned long)raw_dmask,
           (unsigned long)caps.feature_mask,
           (unsigned)caps.abi_version,
           (unsigned)caps.tile_m,
           (unsigned)caps.tile_n,
           (unsigned)caps.tile_k,
           (unsigned)caps.simd_k,
           (unsigned)caps.lanes_n,
           (unsigned)caps.dma_bytes,
           (unsigned)caps.num_engines,
           (unsigned long)caps.onchip_arena_bytes);
#endif /* LITEXNN_SCHED_DEBUG >= LITEXNN_SCHED_DEBUG_INFO */

    uintptr_t csr_tbl_base = litexnn_hal_sched_get_table_base();
    void *table_addr;
    if (csr_tbl_base >= (uintptr_t)MAIN_RAM_BASE &&
        ((csr_tbl_base & (LITEXNN_ALIGN_BYTES - 1u)) == 0u)) {
        table_addr = (void *)csr_tbl_base;
    } else {
        table_addr = (void *)((uintptr_t)MAIN_RAM_BASE + (uintptr_t)LITEXNN_DEFAULT_TABLE_OFFSET);
    }

    int attach_rc = litexnn_sched_attach(&g_sched, table_addr, 0u);
    if (attach_rc != LITEXNN_OK) {
        (void)litexnn_sched_init_table(
            &g_sched,
            table_addr,
            ((size_t)1u + (size_t)LITEXNN_DEFAULT_TABLE_SLOTS) * sizeof(litexnn_job_desc_t),
            LITEXNN_DEFAULT_TABLE_SLOTS,
            (uint32_t)((uintptr_t)MAIN_RAM_BASE + (uintptr_t)LITEXNN_DEFAULT_ARENA_OFFSET),
            (uint32_t)LITEXNN_DEFAULT_ARENA_BYTES
        );
    }

#if LITEXNN_SCHED_DEBUG >= LITEXNN_SCHED_DEBUG_INFO
    printf("[LITEXNN_SCHED_READY] {\"table_base\":\"0x%08lx\",\"capacity\":%lu,"
           "\"pending\":%ld,\"default_arena\":\"0x%08lx\",\"default_arena_bytes\":%lu,"
           "\"debug\":%d}\n",
           (unsigned long)(uintptr_t)g_sched.table,
           (unsigned long)((g_sched.table != NULL) ? g_sched.table->capacity : 0u),
           (long)litexnn_hal_sched_get_pending(),
           (unsigned long)((g_sched.table != NULL) ? g_sched.table->default_arena_addr : 0u),
           (unsigned long)((g_sched.table != NULL) ? g_sched.table->default_arena_bytes : 0u),
           (int)LITEXNN_SCHED_DEBUG);
    uart_sync();
#endif /* LITEXNN_SCHED_DEBUG >= LITEXNN_SCHED_DEBUG_INFO */

    (void)litexnn_sched_run_forever(&g_sched, litexnn_sched_poll_litex_uart, NULL);

    uart_sync();
#ifdef CSR_UART_TXEMPTY_ADDR
    while (!uart_txempty_read()) {
    }
#endif
#ifdef CSR_CTRL_RESET_ADDR
    ctrl_reset_write(1u);
#endif
    for (;;) {
    }
}
