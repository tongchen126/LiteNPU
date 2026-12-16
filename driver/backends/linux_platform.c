/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux platform hooks (`posix_memalign`/`free` + `pthread_mutex_t`) and
 * environment-backed platform policy, published through the explicit link-time
 * registry sections consumed by `driver/common`.
 */

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"

static void *linux_host_alloc(void *user_ctx, size_t size, size_t align)
{
    size_t eff_align = sizeof(void *);
    void *ptr = NULL;

    (void)user_ctx;
    if (size == 0u) {
        return NULL;
    }

    if (align > eff_align) {
        while (eff_align < align && eff_align <= ((size_t)1u << 20)) {
            eff_align <<= 1u;
        }
        if (eff_align < align) {
            return NULL;
        }
    }

    if (posix_memalign(&ptr, eff_align, size) != 0) {
        return NULL;
    }
    return ptr;
}

static void linux_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static int linux_mutex_init(void *user_ctx, void **mtx_out)
{
    pthread_mutex_t *mtx;

    (void)user_ctx;
    if (mtx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *mtx_out = NULL;

    mtx = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
    if (mtx == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    if (pthread_mutex_init(mtx, NULL) != 0) {
        free(mtx);
        return LITENPU_ERR_BACKEND;
    }
    *mtx_out = (void *)mtx;
    return LITENPU_OK;
}

static void linux_mutex_lock(void *user_ctx, void *mtx)
{
    (void)user_ctx;
    if (mtx != NULL) {
        (void)pthread_mutex_lock((pthread_mutex_t *)mtx);
    }
}

static void linux_mutex_unlock(void *user_ctx, void *mtx)
{
    (void)user_ctx;
    if (mtx != NULL) {
        (void)pthread_mutex_unlock((pthread_mutex_t *)mtx);
    }
}

static void linux_mutex_destroy(void *user_ctx, void *mtx)
{
    (void)user_ctx;
    if (mtx != NULL) {
        (void)pthread_mutex_destroy((pthread_mutex_t *)mtx);
        free(mtx);
    }
}

int litenpu_linux_get_platform_hooks(litenpu_platform_hooks_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->user_ctx      = NULL;
    out->host_alloc    = linux_host_alloc;
    out->host_free     = linux_host_free;
    out->mutex_init    = linux_mutex_init;
    out->mutex_lock    = linux_mutex_lock;
    out->mutex_unlock  = linux_mutex_unlock;
    out->mutex_destroy = linux_mutex_destroy;
    return LITENPU_OK;
}

int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out)
{
    return litenpu_linux_get_platform_hooks(out);
}

static const char *linux_platform_get_device_uri_env(void)
{
    const char *env_uri = getenv("LITENPU_DEVICE_URI");
    if (env_uri != NULL && env_uri[0] != '\0') {
        return env_uri;
    }
    return NULL;
}

static int linux_platform_allow_mock_fallback_env(void)
{
    const char *allow_mock = getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != NULL && allow_mock[0] == '1' && allow_mock[1] == '\0') {
        return 1;
    }
    return 0;
}

static const litenpu_platform_hooks_provider_t g_linux_platform_hooks_provider
    LITENPU_LINK_SECTION_ENTRY(LITENPU_PLATFORM_HOOK_SECTION) = {
        litenpu_get_default_platform_hooks
    };

static const litenpu_platform_policy_t g_linux_platform_policy
    LITENPU_LINK_SECTION_ENTRY(LITENPU_PLATFORM_POLICY_SECTION) = {
        linux_platform_get_device_uri_env,
        linux_platform_allow_mock_fallback_env
    };
