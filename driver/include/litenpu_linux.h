/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux host / RISC-V Linux platform hooks (`posix_memalign` / `pthread_mutex_t`)
 * and backend factories (`linux_uio`, `pcie`).
 */

#ifndef LITENPU_DRV_LINUX_H
#define LITENPU_DRV_LINUX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Register all Linux backends (`uio`, `linux_uio`, `devmem`, `pcie`, `pcie_linux`, `mock`). */
int litenpu_linux_init(void);

/* Populate `out` with Linux allocator and `pthread_mutex_t` platform hooks. */
int litenpu_linux_get_platform_hooks(litenpu_platform_hooks_t *out);

/* Weak-linked default platform hook provider resolved automatically when `linux_platform.c` is linked. */
int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out);

/* Linux UIO / `/dev/mem` SoC backend (`uio://`, `linux_uio://`, `devmem://`). */
const litenpu_backend_ops_t *litenpu_backend_linux_uio_ops(void);

/* Linux PCIe BAR0 MMIO + `VRAMDMABridge` backend (`pcie://`, `pcie_linux://`). */
const litenpu_backend_ops_t *litenpu_backend_pcie_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LINUX_H */
