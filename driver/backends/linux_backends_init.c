/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux backend auto-registration (`litenpu_linux_init`) pulling all Linux
 * backends (`uio://`, `pcie://`, `mock://`) into `liblitenpu.so` and static
 * `liblitenpu.a` executables without exposing `litenpu_internal.h`.
 */

#include <stddef.h>
#include <stdint.h>

#include "litenpu_internal.h"
#include "litenpu_linux.h"

int litenpu_linux_init(void)
{
    static const struct {
        const char *scheme;
        const litenpu_backend_ops_t *(*ops_fn)(void);
    } k_linux_backends[] = {
        { "npu",        litenpu_backend_npu_dev_ops },
        { "npu_dev",    litenpu_backend_npu_dev_ops },
        { "uio",        litenpu_backend_linux_uio_ops },
        { "linux_uio",  litenpu_backend_linux_uio_ops },
        { "devmem",     litenpu_backend_linux_uio_ops },
        { "pcie",       litenpu_backend_pcie_ops },
        { "pcie_linux", litenpu_backend_pcie_ops },
        { "mock",       litenpu_backend_mock_ops }
    };
    size_t i;
    int first_err = LITENPU_OK;
    litenpu_platform_hooks_t hooks_probe;

    /* Strongly reference `linux_platform.o` so static `liblitenpu.a` links pull it in. */
    (void)litenpu_get_default_platform_hooks(&hooks_probe);

    for (i = 0u; i < sizeof(k_linux_backends) / sizeof(k_linux_backends[0]); ++i) {
        const litenpu_backend_ops_t *ops = k_linux_backends[i].ops_fn();
        if (ops != NULL) {
            int rc = litenpu_register_backend(k_linux_backends[i].scheme, ops);
            if (rc != LITENPU_OK && first_err == LITENPU_OK) {
                first_err = rc;
            }
        }
    }
    return first_err;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
static void litenpu_linux_auto_init(void)
{
    (void)litenpu_linux_init();
}
#endif
