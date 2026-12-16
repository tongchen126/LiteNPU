/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux host / RISC-V Linux platform hooks (`posix_memalign` / `pthread_mutex_t`)
 * and the production NPU character-device kernel-driver backend factory.
 */

#ifndef LITENPU_DRV_LINUX_H
#define LITENPU_DRV_LINUX_H

#include "litenpu_types.h"

#include "litenpu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Register Linux production backends (`npu`, `npu_dev`), plus `mock` when the
 * library is built with `-DLITENPU_ENABLE_MOCK_BACKEND=1`.
 *
 * Internal-only declaration: the exported symbol is retained in the ABI map for
 * legacy compatibility, but public callers must rely on automatic registration
 * inside `litenpu_open()` / `litenpu_open_uri()`.
 */
LITENPU_API int litenpu_linux_init(void);

/* Populate `out` with Linux allocator and `pthread_mutex_t` platform hooks. */
int litenpu_linux_get_platform_hooks(litenpu_platform_hooks_t *out);

/* Weak-linked default platform hook provider resolved automatically when `linux_platform.c` is linked. */
int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out);

/* Linux resident NPU character-device ioctl backend (`npu://`, `npu_dev://`). */
const litenpu_backend_ops_t        *litenpu_backend_npu_dev_ops(void);
const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LINUX_H */
