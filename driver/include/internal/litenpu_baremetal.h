/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Optional bare-metal LiteX SoC backend configuration and entrypoint.
 */

#ifndef LITENPU_DRV_BAREMETAL_H
#define LITENPU_DRV_BAREMETAL_H

#include "litenpu_types.h"

#include "litenpu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void              *arena_base;            /* Optional static DDR arena base (NULL = auto) */
    size_t             arena_bytes;           /* Byte size of arena_base (0 = auto) */
    uint32_t           num_cores;             /* Optional override (0 = auto-discover 1..8 cores) */
    uintptr_t          csr_bases[LITENPU_MAX_CORES]; /* Custom CSR bases when num_cores > 0 */
    litenpu_dev_addr_t dma_phys_offset;       /* Custom CPU->DMA offset when use_custom_dma_offset != 0 */
    uint8_t            use_custom_dma_offset; /* Non-zero to override soc.h / MAIN_RAM_BASE offset */
    uint32_t           clock_hz;              /* CPU/timer clock Hz (0 = CONFIG_CLOCK_FREQUENCY or 100MHz) */
} litenpu_baremetal_cfg_t;

const litenpu_backend_ops_t *litenpu_backend_baremetal_ops(void);

/* Notify the bare-metal backend from an interrupt service routine that cores in `core_mask`
 * signaled completion or error (`LITENPU_REG_IRQ_STATUS`). */
void litenpu_bm_notify_irq(uint32_t core_mask);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_BAREMETAL_H */
