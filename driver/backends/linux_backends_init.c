/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux production backend auto-registration (`litenpu_linux_init`) pulling the
 * NPU character-device kernel-driver backend (`npu://`) into `liblitenpu.so`
 * and static `liblitenpu.a` executables without exposing
 * `litenpu_internal.h`.
 * `mock://` is registered only in opt-in host/test builds compiled with
 * `-DLITENPU_ENABLE_MOCK_BACKEND=1`.
 */

#include <stddef.h>
#include <stdint.h>

#include "litenpu_internal.h"
#include "litenpu_linux.h"

LITENPU_API int litenpu_linux_init(void)
{
    static const struct {
        const char *scheme;
        const litenpu_backend_ops_t *(*ops_fn)(void);
    } k_linux_backends[] = {
        { "npu",        litenpu_backend_npu_dev_ops },
#if defined(LITENPU_ENABLE_MOCK_BACKEND) && (LITENPU_ENABLE_MOCK_BACKEND)
        { "mock",       litenpu_backend_mock_ops }
#endif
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

/* Explicit link-time init hook referenced by `driver/common` when building the Linux library. */
int litenpu_platform_register_defaults(void)
{
    return litenpu_linux_init();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
static void litenpu_linux_auto_init(void)
{
    (void)litenpu_linux_init();
}
#endif
