/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Optional bare-metal LiteX SoC backend configuration and entrypoint.
 */

#ifndef LITEXNN_DRV_BAREMETAL_H
#define LITEXNN_DRV_BAREMETAL_H

#include <stddef.h>
#include <stdint.h>

#include "litexnn_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void              *arena_base;            /* Optional static DDR arena base (NULL = auto) */
    size_t             arena_bytes;           /* Byte size of arena_base (0 = auto) */
    uint32_t           num_cores;             /* Optional override (0 = auto-discover 1..8 cores) */
    uintptr_t          csr_bases[LITEXNN_MAX_CORES]; /* Custom CSR bases when num_cores > 0 */
    litexnn_dev_addr_t dma_phys_offset;       /* Custom CPU->DMA offset when use_custom_dma_offset != 0 */
    uint8_t            use_custom_dma_offset; /* Non-zero to override soc.h / MAIN_RAM_BASE offset */
    uint32_t           clock_hz;              /* CPU/timer clock Hz (0 = CONFIG_CLOCK_FREQUENCY or 100MHz) */
} litexnn_baremetal_cfg_t;

const litexnn_backend_ops_t *litexnn_backend_baremetal_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DRV_BAREMETAL_H */
