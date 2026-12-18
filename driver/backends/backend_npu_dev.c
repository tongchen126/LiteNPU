/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Userspace backend for the resident Linux NPU character-device kernel driver
 * (`npu://`). Delegates BO allocation, descriptor graph validation,
 * CommandRing submission/batching, cache maintenance, and PLIC/MSI IRQ waiting
 * to kernel ioctls without mmap'ing hardware CSRs or exposing physical DMA
 * addresses.
 */

#if !defined(_XOPEN_SOURCE) && !defined(_DEFAULT_SOURCE)
#define _XOPEN_SOURCE 700
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "linux_bdf.h"
#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

#ifndef NPU_DEV_SYS_CLASS_DIR
#define NPU_DEV_SYS_CLASS_DIR      "/sys/class/npu"
#endif
#define NPU_DEV_MAX_DEFAULT_PATH   "/dev/npu"
#define NPU_DEV_MAX_DEVICES        16u
#define NPU_DEV_TOKEN_OFFSET_BITS  36u
#define NPU_DEV_TOKEN_OFFSET_MASK  ((1ULL << NPU_DEV_TOKEN_OFFSET_BITS) - 1ULL)

typedef struct {
    uint32_t handle;
    void    *host_ptr;
    size_t   mmap_len;
    uint64_t bo_size;
    bool     in_use;
    uint32_t hash_next; /* active hash chain link (index + 1, 0 = end) */
    uint32_t free_next; /* free slot list link (index + 1, 0 = end) */
} npu_dev_bo_rec_t;

typedef struct {
    uint32_t fence_id;
    int      rc;
    uint64_t hw_cycles;
    uint64_t stall_cycles;
    bool     valid;
} npu_dev_fence_cache_t;

typedef struct {
    int                        fd;
    pthread_mutex_t            lock;
    bool                       lock_init;
    pthread_mutex_t            batch_lock;
    bool                       batch_lock_init;
    struct npu_ioc_device_info dev_info;
    npu_dev_bo_rec_t          *bos;
    uint32_t                   bos_cap;
    uint32_t                   bos_high;
    uint32_t                   bos_active;
    uint32_t                   bos_free_head;
    uint32_t                  *bo_buckets;
    uint32_t                   bo_bucket_cap;
    uint64_t                   bo_lookup_calls;
    uint64_t                   bo_lookup_probes;
    void                      *batch_scratch;
    uint32_t                   batch_scratch_cap;
    npu_dev_fence_cache_t     *fence_cache;
    uint32_t                   fence_cache_cap;
} npu_dev_ctx_t;

/* Error Mapping & Handle Token Encoding Helpers ------------------------------------------------ */

static int npu_dev_errno_to_litenpu(int err)
{
    switch (err) {
    case 0:
        return LITENPU_OK;
    case EAGAIN:
    case EBUSY:
        return LITENPU_ERR_BUSY;
    case ENOMEM:
    case ENOSPC:
        return LITENPU_ERR_NO_MEM;
    case ETIMEDOUT:
        return LITENPU_ERR_HAL_TIMEOUT;
    case EPROTO:
        return LITENPU_ERR_BAD_ABI;
    case EOPNOTSUPP:
        return LITENPU_ERR_UNSUPPORTED_OP;
    case ENOENT:
        return LITENPU_ERR_JOB_NOT_FOUND;
    case EPERM:
    case EACCES:
    case EINVAL:
    case EFAULT:
        return LITENPU_ERR_INVALID_ARG;
    case EIO:
    default:
        return LITENPU_ERR_IO;
    }
}

static uint64_t npu_dev_encode_token(uint32_t handle, uint64_t offset)
{
    return (((uint64_t)handle) << NPU_DEV_TOKEN_OFFSET_BITS) |
           (offset & NPU_DEV_TOKEN_OFFSET_MASK);
}

static uint32_t npu_dev_token_handle(uint64_t token)
{
    return (uint32_t)(token >> NPU_DEV_TOKEN_OFFSET_BITS);
}

static uint64_t npu_dev_token_offset(uint64_t token)
{
    return token & NPU_DEV_TOKEN_OFFSET_MASK;
}

/* URI Parser (`npu://`, `npu://0`, `npu://1`, `npu://0000:1f:00.0`, explicit device-node suffix) */

static bool npu_dev_is_class_entry(const char *name)
{
    size_t i;

    if (name == NULL) {
        return false;
    }
    if (strcmp(name, "npu") == 0) {
        return true;
    }
    if (strncmp(name, "npu", 3u) != 0 || name[3] == '\0') {
        return false;
    }
    for (i = 3u; name[i] != '\0'; ++i) {
        if (!isdigit((unsigned char)name[i])) {
            return false;
        }
    }
    return true;
}

static bool npu_dev_find_query_param(
    const char  *query,
    const char  *key,
    const char **val_out,
    size_t      *val_len_out)
{
    const char *cur = query;
    size_t key_len;

    if (query == NULL || key == NULL) {
        return false;
    }
    key_len = strlen(key);
    while (*cur != '\0') {
        const char *amp = strchr(cur, '&');
        size_t pair_len = (amp != NULL) ? (size_t)(amp - cur) : strlen(cur);
        const char *eq  = (const char *)memchr(cur, '=', pair_len);
        if (eq != NULL) {
            size_t klen = (size_t)(eq - cur);
            if (klen == key_len && strncmp(cur, key, key_len) == 0) {
                *val_out     = eq + 1;
                *val_len_out = pair_len - klen - 1u;
                return true;
            }
        }
        if (amp == NULL) {
            break;
        }
        cur = amp + 1;
    }
    return false;
}

static int npu_dev_resolve_bdf_to_dev_path(const char *norm_bdf, char *dev_path_out, size_t cap)
{
    DIR *d;
    struct dirent *ent;
    size_t bdf_len;
    int rc = LITENPU_ERR_NOT_FOUND;
    char matched_name[256];
    bool matched = false;

    if (norm_bdf == NULL || dev_path_out == NULL || cap == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    bdf_len = strlen(norm_bdf);

    d = opendir(NPU_DEV_SYS_CLASS_DIR);
    if (d == NULL) {
        return LITENPU_ERR_NOT_FOUND;
    }

    matched_name[0] = '\0';
    while ((ent = readdir(d)) != NULL) {
        char sysfs_dev_path[1024];
        char *resolved;
        size_t rlen;
        int sn;

        if (!npu_dev_is_class_entry(ent->d_name)) {
            continue;
        }
        sn = snprintf(sysfs_dev_path, sizeof(sysfs_dev_path),
                      "%s/%s/device", NPU_DEV_SYS_CLASS_DIR, ent->d_name);
        if (sn < 0 || (size_t)sn >= sizeof(sysfs_dev_path)) {
            continue;
        }
        resolved = realpath(sysfs_dev_path, NULL);
        if (resolved == NULL) {
            continue;
        }
        rlen = strlen(resolved);
        if (rlen > bdf_len &&
            resolved[rlen - bdf_len - 1u] == '/' &&
            strcmp(resolved + rlen - bdf_len, norm_bdf) == 0) {
            /* Pick lexicographically smallest entry if multiple names somehow match. */
            if (!matched || strcmp(ent->d_name, matched_name) < 0) {
                snprintf(matched_name, sizeof(matched_name), "%s", ent->d_name);
                matched = true;
            }
        }
        free(resolved);
    }
    closedir(d);

    if (matched) {
        int dn = snprintf(dev_path_out, cap, "/dev/%s", matched_name);
        if (dn < 0 || (size_t)dn >= cap) {
            rc = LITENPU_ERR_INVALID_ARG;
        } else {
            rc = LITENPU_OK;
        }
    }
    return rc;
}

static bool npu_dev_parse_u32_idx(const char *s, size_t len, unsigned long *idx_out)
{
    char num_buf[32];
    char *endp = NULL;
    unsigned long idx;
    size_t i;

    if (s == NULL || len == 0u || len >= sizeof(num_buf)) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        if (!isdigit((unsigned char)s[i])) {
            return false;
        }
    }
    memcpy(num_buf, s, len);
    num_buf[len] = '\0';
    errno = 0;
    idx = strtoul(num_buf, &endp, 10);
    if (errno != 0 || endp == num_buf || *endp != '\0' || idx >= (unsigned long)NPU_DEV_MAX_DEVICES) {
        return false;
    }
    *idx_out = idx;
    return true;
}

static int npu_dev_parse_uri_ex(
    const char *uri,
    char       *dev_path_out,
    size_t      cap,
    bool       *is_bare_default_out)
{
    const char *p;
    const char *q;
    const char *query;
    const char *bdf_val = NULL;
    size_t bdf_val_len = 0u;
    size_t len;
    unsigned long idx = 0ul;

    if (is_bare_default_out != NULL) {
        *is_bare_default_out = false;
    }
    if (uri == NULL || dev_path_out == NULL || cap == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (strncasecmp(uri, "npu://", 6u) != 0) {
        return LITENPU_ERR_NOT_FOUND;
    }

    p = uri + 6u;
    q = strchr(p, '?');
    len = (q != NULL) ? (size_t)(q - p) : strlen(p);
    query = (q != NULL) ? (q + 1) : NULL;

    if (npu_dev_find_query_param(query, "bdf", &bdf_val, &bdf_val_len)) {
        char norm_bdf[32];
        if (len != 0u || bdf_val_len == 0u ||
            !litenpu_linux_normalize_bdf(bdf_val, bdf_val_len, norm_bdf, sizeof(norm_bdf))) {
            return LITENPU_ERR_INVALID_ARG;
        }
        return npu_dev_resolve_bdf_to_dev_path(norm_bdf, dev_path_out, cap);
    }

    if (len == 0u) {
        int n = snprintf(dev_path_out, cap, "%s", NPU_DEV_MAX_DEFAULT_PATH);
        if (n < 0 || (size_t)n >= cap) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (is_bare_default_out != NULL) {
            *is_bare_default_out = true;
        }
        return LITENPU_OK;
    }

    if (p[0] == '/') {
        if (len >= cap) {
            return LITENPU_ERR_INVALID_ARG;
        }
        memcpy(dev_path_out, p, len);
        dev_path_out[len] = '\0';
        return LITENPU_OK;
    }

    if (len >= 4u && strncasecmp(p, "bdf=", 4u) == 0) {
        char norm_bdf[32];
        if (!litenpu_linux_normalize_bdf(p + 4, len - 4u, norm_bdf, sizeof(norm_bdf))) {
            return LITENPU_ERR_INVALID_ARG;
        }
        return npu_dev_resolve_bdf_to_dev_path(norm_bdf, dev_path_out, cap);
    }

    if (npu_dev_parse_u32_idx(p, len, &idx)) {
        int n;
        if (idx == 0ul) {
            n = snprintf(dev_path_out, cap, "%s", NPU_DEV_MAX_DEFAULT_PATH);
        } else {
            n = snprintf(dev_path_out, cap, "/dev/npu%lu", idx);
        }
        return (n < 0 || (size_t)n >= cap) ? LITENPU_ERR_INVALID_ARG : LITENPU_OK;
    }

    if (len == 3u && strncmp(p, "npu", 3u) == 0) {
        int n = snprintf(dev_path_out, cap, "%s", NPU_DEV_MAX_DEFAULT_PATH);
        return (n < 0 || (size_t)n >= cap) ? LITENPU_ERR_INVALID_ARG : LITENPU_OK;
    }

    if (len > 3u && strncmp(p, "npu", 3u) == 0 && npu_dev_parse_u32_idx(p + 3, len - 3u, &idx)) {
        int n = snprintf(dev_path_out, cap, "/dev/npu%lu", idx);
        return (n < 0 || (size_t)n >= cap) ? LITENPU_ERR_INVALID_ARG : LITENPU_OK;
    }

    if (memchr(p, ':', len) != NULL && memchr(p, '.', len) != NULL) {
        char norm_bdf[32];
        if (!litenpu_linux_normalize_bdf(p, len, norm_bdf, sizeof(norm_bdf))) {
            return LITENPU_ERR_INVALID_ARG;
        }
        return npu_dev_resolve_bdf_to_dev_path(norm_bdf, dev_path_out, cap);
    }

    return LITENPU_ERR_INVALID_ARG;
}

static inline int npu_dev_parse_uri(const char *uri, char *dev_path_out, size_t cap)
{
    return npu_dev_parse_uri_ex(uri, dev_path_out, cap, NULL);
}

/* Backend Lifecycle & Topology Ops ------------------------------------------------------------- */

static int npu_dev_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    char dev_path[512];
    bool is_bare_default = false;
    int fd;
    npu_dev_ctx_t *ctx;
    int rc;

    (void)backend_cfg;
    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bctx_out = NULL;

    rc = npu_dev_parse_uri_ex(uri, dev_path, sizeof(dev_path), &is_bare_default);
    if (rc != LITENPU_OK) {
        return rc;
    }

    fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0 && is_bare_default) {
        if (errno == ENOENT || errno == ENXIO || errno == ENODEV) {
            fd = open("/dev/npu0", O_RDWR | O_CLOEXEC);
        }
        if (fd < 0 && (errno == ENOENT || errno == ENXIO || errno == ENODEV)) {
            uint32_t idx;
            for (idx = 1u; idx < NPU_DEV_MAX_DEVICES; ++idx) {
                char cand[32];
                snprintf(cand, sizeof(cand), "/dev/npu%u", idx);
                fd = open(cand, O_RDWR | O_CLOEXEC);
                if (fd >= 0 || (errno != ENOENT && errno != ENXIO && errno != ENODEV)) {
                    break;
                }
            }
        }
    } else if (fd < 0 && errno == ENOENT) {
        if (strcmp(dev_path, NPU_DEV_MAX_DEFAULT_PATH) == 0) {
            fd = open("/dev/npu0", O_RDWR | O_CLOEXEC);
        } else if (strcmp(dev_path, "/dev/npu0") == 0) {
            fd = open(NPU_DEV_MAX_DEFAULT_PATH, O_RDWR | O_CLOEXEC);
        }
    }
    if (fd < 0) {
        if (errno == ENOENT || errno == ENXIO || errno == ENODEV) {
            return LITENPU_ERR_NOT_FOUND;
        }
        return npu_dev_errno_to_litenpu(errno);
    }

    ctx = (npu_dev_ctx_t *)calloc(1u, sizeof(*ctx));
    if (ctx == NULL) {
        close(fd);
        return LITENPU_ERR_NO_MEM;
    }
    ctx->fd = fd;
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) {
        free(ctx);
        close(fd);
        return LITENPU_ERR_BACKEND;
    }
    ctx->lock_init = true;
    if (pthread_mutex_init(&ctx->batch_lock, NULL) != 0) {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        close(fd);
        return LITENPU_ERR_BACKEND;
    }
    ctx->batch_lock_init = true;

    memset(&ctx->dev_info, 0, sizeof(ctx->dev_info));
    if (ioctl(fd, NPU_IOC_QUERY_DEVICE, &ctx->dev_info) != 0) {
        rc = npu_dev_errno_to_litenpu(errno);
        pthread_mutex_destroy(&ctx->batch_lock);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        close(fd);
        return rc;
    }
    if (ctx->dev_info.abi_version != NPU_UAPI_ABI_VERSION ||
        ctx->dev_info.num_cores == 0u ||
        ctx->dev_info.num_cores > LITENPU_MAX_CORES) {
        pthread_mutex_destroy(&ctx->batch_lock);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        close(fd);
        return LITENPU_ERR_BAD_ABI;
    }

    *bctx_out = ctx;
    return LITENPU_OK;
}

static void npu_dev_close(void *bctx)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    uint32_t i;

    if (ctx == NULL) {
        return;
    }
    if (ctx->bos != NULL) {
        for (i = 0u; i < ctx->bos_cap; ++i) {
            if (ctx->bos[i].in_use) {
                struct npu_ioc_bo_destroy d;
                if (ctx->bos[i].host_ptr != NULL && ctx->bos[i].mmap_len > 0u) {
                    (void)munmap(ctx->bos[i].host_ptr, ctx->bos[i].mmap_len);
                }
                memset(&d, 0, sizeof(d));
                d.handle = ctx->bos[i].handle;
                (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &d);
                ctx->bos[i].in_use = false;
            }
        }
        free(ctx->bos);
        ctx->bos = NULL;
    }
    if (ctx->bo_buckets != NULL) {
        free(ctx->bo_buckets);
        ctx->bo_buckets = NULL;
        ctx->bo_bucket_cap = 0u;
    }
    if (ctx->batch_scratch != NULL) {
        free(ctx->batch_scratch);
        ctx->batch_scratch = NULL;
        ctx->batch_scratch_cap = 0u;
    }
    if (ctx->fence_cache != NULL) {
        free(ctx->fence_cache);
        ctx->fence_cache = NULL;
        ctx->fence_cache_cap = 0u;
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
        ctx->fd = -1;
    }
    if (ctx->batch_lock_init) {
        pthread_mutex_destroy(&ctx->batch_lock);
        ctx->batch_lock_init = false;
    }
    if (ctx->lock_init) {
        pthread_mutex_destroy(&ctx->lock);
        ctx->lock_init = false;
    }
    free(ctx);
}

static uint32_t npu_dev_get_num_cores(void *bctx)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    if (ctx == NULL) {
        return 0u;
    }
    return ctx->dev_info.num_cores;
}

static int npu_dev_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    uint64_t per_core_oc;

    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= ctx->dev_info.num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }

    memset(out, 0, sizeof(*out));
    per_core_oc = (ctx->dev_info.num_cores > 0u)
        ? (ctx->dev_info.onchip_total_bytes / (uint64_t)ctx->dev_info.num_cores)
        : 0ULL;

    out->core_id             = core_id;
    out->abi_version         = (ctx->dev_info.hw_abi_version <= 0xFFu)
        ? (uint8_t)ctx->dev_info.hw_abi_version : 0u;
    out->simd_k              = (uint8_t)ctx->dev_info.simd_k;
    out->lanes_n             = (uint8_t)ctx->dev_info.lanes_n;
    out->dma_bytes           = (uint8_t)ctx->dev_info.dma_bytes;
    out->tile_m              = (uint8_t)ctx->dev_info.tile_m;
    out->tile_n              = (uint8_t)ctx->dev_info.tile_n;
    out->tile_k              = (uint8_t)ctx->dev_info.tile_k;
    out->num_engines         = (uint8_t)ctx->dev_info.num_cores;
    out->dtype_mask          = ctx->dev_info.dtype_mask;
    out->feature_mask        = ctx->dev_info.feature_mask;
    out->mem_is_device_local = ctx->dev_info.mem_is_device_local;
    out->phys_addr_bits      = ctx->dev_info.phys_addr_bits ? ctx->dev_info.phys_addr_bits : (uint8_t)LITENPU_PHYS_ADDR_BITS;
    out->cmdq_fifo_depth     = 32u;
    out->max_ring_order      = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_bytes        = per_core_oc;
    out->onchip_kb           = (uint32_t)(per_core_oc / 1024ULL);
    out->vram_bytes          = ctx->dev_info.mem_total_bytes;
    out->dma_phys_offset     = 0ULL;
    return LITENPU_OK;
}

/* Buffer Object Memory Ops (`NPU_IOC_BO_*` + `mmap`) ------------------------------------------- */

/* Indexed BO table: open-addressed bucket chains keep binding lookups O(1). */
static uint32_t npu_dev_bo_hash(uint32_t handle)
{
    uint32_t h = handle * 2654435761u;
    h ^= h >> 16;
    return h;
}

static int npu_dev_bo_rehash_locked(npu_dev_ctx_t *ctx, uint32_t need_active)
{
    uint32_t new_cap;
    uint32_t i;
    uint32_t *nb;

    if (ctx->bo_bucket_cap != 0u &&
        ((uint64_t)need_active * 2ULL) <= (uint64_t)ctx->bo_bucket_cap) {
        return LITENPU_OK;
    }
    new_cap = (ctx->bo_bucket_cap == 0u) ? 64u : (ctx->bo_bucket_cap * 2u);
    while ((uint64_t)need_active * 2ULL > (uint64_t)new_cap) {
        if (new_cap > (UINT32_MAX >> 1)) {
            return LITENPU_ERR_NO_MEM;
        }
        new_cap *= 2u;
    }
    nb = (uint32_t *)calloc((size_t)new_cap, sizeof(*nb));
    if (nb == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    if (ctx->bos != NULL && ctx->bo_buckets != NULL) {
        for (i = 0u; i < ctx->bos_high; ++i) {
            npu_dev_bo_rec_t *rec = &ctx->bos[i];
            uint32_t b;
            if (!rec->in_use) {
                continue;
            }
            b = npu_dev_bo_hash(rec->handle) & (new_cap - 1u);
            rec->hash_next = nb[b];
            nb[b] = i + 1u;
        }
    }
    if (ctx->bo_buckets != NULL) {
        free(ctx->bo_buckets);
    }
    ctx->bo_buckets = nb;
    ctx->bo_bucket_cap = new_cap;
    return LITENPU_OK;
}

static bool npu_dev_bo_find_locked(npu_dev_ctx_t *ctx, uint32_t handle,
                                   uint32_t *idx_out)
{
    uint32_t slot;
    uint32_t b;

    if (ctx->bo_buckets == NULL || ctx->bo_bucket_cap == 0u || ctx->bos == NULL) {
        return false;
    }
    b = npu_dev_bo_hash(handle) & (ctx->bo_bucket_cap - 1u);
    slot = ctx->bo_buckets[b];
    while (slot != 0u) {
        uint32_t idx = slot - 1u;
        npu_dev_bo_rec_t *rec = &ctx->bos[idx];
        ctx->bo_lookup_probes++;
        if (rec->in_use && rec->handle == handle) {
            if (idx_out != NULL) {
                *idx_out = idx;
            }
            return true;
        }
        slot = rec->hash_next;
    }
    return false;
}

static int npu_dev_track_bo(
    npu_dev_ctx_t *ctx,
    uint32_t       handle,
    void          *host_ptr,
    size_t         mmap_len,
    uint64_t       bo_size)
{
    uint32_t idx;
    uint32_t b;
    npu_dev_bo_rec_t *rec;
    int rc;

    rc = npu_dev_bo_rehash_locked(ctx, ctx->bos_active + 1u);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (ctx->bos_free_head != 0u) {
        idx = ctx->bos_free_head - 1u;
        ctx->bos_free_head = ctx->bos[idx].free_next;
    } else {
        if (ctx->bos_high >= ctx->bos_cap) {
            uint32_t new_cap = (ctx->bos_cap == 0u) ? 64u : (ctx->bos_cap * 2u);
            npu_dev_bo_rec_t *nb;
            if (ctx->bos_cap > (UINT32_MAX >> 1) || new_cap > (1u << 26)) {
                return LITENPU_ERR_NO_MEM;
            }
            nb = (npu_dev_bo_rec_t *)realloc(ctx->bos,
                                             (size_t)new_cap * sizeof(*nb));
            if (nb == NULL) {
                return LITENPU_ERR_NO_MEM;
            }
            memset(&nb[ctx->bos_cap], 0,
                   (size_t)(new_cap - ctx->bos_cap) * sizeof(*nb));
            ctx->bos = nb;
            ctx->bos_cap = new_cap;
        }
        idx = ctx->bos_high;
        ctx->bos_high += 1u;
    }

    rec = &ctx->bos[idx];
    rec->handle   = handle;
    rec->host_ptr = host_ptr;
    rec->mmap_len = mmap_len;
    rec->bo_size  = bo_size;
    rec->in_use   = true;
    rec->free_next = 0u;
    b = npu_dev_bo_hash(handle) & (ctx->bo_bucket_cap - 1u);
    rec->hash_next = ctx->bo_buckets[b];
    ctx->bo_buckets[b] = idx + 1u;
    ctx->bos_active += 1u;
    return LITENPU_OK;
}

static bool npu_dev_untrack_bo_locked(npu_dev_ctx_t *ctx, uint32_t handle,
                                      npu_dev_bo_rec_t *rec_out)
{
    uint32_t b;
    uint32_t prev = 0u;
    uint32_t slot;

    if (ctx->bo_buckets == NULL || ctx->bo_bucket_cap == 0u || ctx->bos == NULL) {
        return false;
    }
    b = npu_dev_bo_hash(handle) & (ctx->bo_bucket_cap - 1u);
    slot = ctx->bo_buckets[b];
    while (slot != 0u) {
        uint32_t idx = slot - 1u;
        npu_dev_bo_rec_t *rec = &ctx->bos[idx];
        ctx->bo_lookup_probes++;
        if (rec->in_use && rec->handle == handle) {
            if (prev == 0u) {
                ctx->bo_buckets[b] = rec->hash_next;
            } else {
                ctx->bos[prev - 1u].hash_next = rec->hash_next;
            }
            if (rec_out != NULL) {
                *rec_out = *rec;
            }
            rec->in_use    = false;
            rec->handle    = 0u;
            rec->host_ptr  = NULL;
            rec->mmap_len  = 0u;
            rec->bo_size   = 0ULL;
            rec->hash_next = 0u;
            rec->free_next = ctx->bos_free_head;
            ctx->bos_free_head = idx + 1u;
            ctx->bos_active -= 1u;
            return true;
        }
        prev = slot;
        slot = rec->hash_next;
    }
    return false;
}

static bool npu_dev_lookup_bo_size_locked(
    npu_dev_ctx_t *ctx,
    uint32_t       handle,
    uint64_t      *size_out)
{
    uint32_t idx;

    ctx->bo_lookup_calls++;
    if (!npu_dev_bo_find_locked(ctx, handle, &idx)) {
        return false;
    }
    if (size_out != NULL) {
        *size_out = ctx->bos[idx].bo_size;
    }
    return true;
}

static int npu_dev_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    struct npu_ioc_bo_create create_ioc;
    struct npu_ioc_bo_map map_ioc;
    struct npu_ioc_bo_destroy destroy_ioc;
    void *mapped;
    int rc;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_addr_out = LITENPU_DEV_ADDR_INVALID;
    *host_ptr_out = NULL;

    if (size > NPU_DEV_TOKEN_OFFSET_MASK) {
        return LITENPU_ERR_BOUNDS;
    }

    memset(&create_ioc, 0, sizeof(create_ioc));
    create_ioc.size  = size;
    create_ioc.align = align;
    create_ioc.flags = NPU_BO_FLAG_HOST_RW;
    if (ioctl(ctx->fd, NPU_IOC_BO_CREATE, &create_ioc) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }

    memset(&map_ioc, 0, sizeof(map_ioc));
    map_ioc.handle = create_ioc.handle;
    if (ioctl(ctx->fd, NPU_IOC_BO_MAP, &map_ioc) != 0) {
        rc = npu_dev_errno_to_litenpu(errno);
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = create_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    if (map_ioc.size > (uint64_t)(~(size_t)0u)) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = create_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return LITENPU_ERR_NO_MEM;
    }

    mapped = mmap(NULL, (size_t)map_ioc.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                  ctx->fd, (off_t)map_ioc.mmap_offset);
    if (mapped == MAP_FAILED) {
        rc = npu_dev_errno_to_litenpu(errno);
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = create_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    pthread_mutex_lock(&ctx->lock);
    rc = npu_dev_track_bo(ctx, create_ioc.handle, mapped, (size_t)map_ioc.size, size);
    pthread_mutex_unlock(&ctx->lock);
    if (rc != LITENPU_OK) {
        (void)munmap(mapped, (size_t)map_ioc.size);
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = create_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    *dev_addr_out = npu_dev_encode_token(create_ioc.handle, 0ULL);
    *host_ptr_out = mapped;
    return LITENPU_OK;
}

static void npu_dev_mem_free64(
    void              *bctx,
    litenpu_dev_addr_t dev_addr,
    void              *host_ptr,
    uint64_t           size)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    uint32_t handle = npu_dev_token_handle(dev_addr);
    struct npu_ioc_bo_destroy d;
    void *unmap_ptr = host_ptr;
    size_t unmap_len = (size_t)size;

    (void)size;
    if (ctx == NULL || handle == 0u) {
        return;
    }

    pthread_mutex_lock(&ctx->lock);
    {
        npu_dev_bo_rec_t rec;
        memset(&rec, 0, sizeof(rec));
        if (npu_dev_untrack_bo_locked(ctx, handle, &rec)) {
            unmap_ptr = rec.host_ptr;
            unmap_len = rec.mmap_len;
        }
    }
    pthread_mutex_unlock(&ctx->lock);

    if (unmap_ptr != NULL && unmap_len > 0u) {
        (void)munmap(unmap_ptr, unmap_len);
    }
    memset(&d, 0, sizeof(d));
    d.handle = handle;
    (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &d);
}

static int npu_dev_mem_sync64(
    void              *bctx,
    litenpu_dev_addr_t dev_addr,
    void              *host_ptr,
    uint64_t           size,
    uint32_t           dir)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    struct npu_ioc_bo_sync ioc;
    uint32_t handle;
    uint64_t bo_size = 0ULL;
    uint64_t off;
    bool known_bo;

    (void)host_ptr;
    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    handle = npu_dev_token_handle(dev_addr);
    if (handle == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    off = npu_dev_token_offset(dev_addr);
    pthread_mutex_lock(&ctx->lock);
    known_bo = npu_dev_lookup_bo_size_locked(ctx, handle, &bo_size);
    pthread_mutex_unlock(&ctx->lock);
    if (!known_bo) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (off > bo_size || size > (bo_size - off)) {
        return LITENPU_ERR_BOUNDS;
    }

    memset(&ioc, 0, sizeof(ioc));
    ioc.handle = handle;
    ioc.offset = off;
    ioc.size   = size;
    if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
        ioc.dir |= NPU_BO_SYNC_TO_DEVICE;
    }
    if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
        ioc.dir |= NPU_BO_SYNC_FROM_DEVICE;
    }
    if (ioc.dir == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /*
     * UAPI `npu_ioc_bo_sync.size == 0` means "full remaining BO". Never emit a
     * full-BO sentinel from the backend: zero-length syncs are no-ops and the
     * exact caller-provided range is forwarded verbatim otherwise.
     */
    if (size == 0ULL) {
        return LITENPU_OK;
    }

    if (ioctl(ctx->fd, NPU_IOC_BO_SYNC, &ioc) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }
    return LITENPU_OK;
}

static uint64_t npu_dev_now_us(void *bctx)
{
    struct timespec ts;
    (void)bctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000ULL) + ((uint64_t)ts.tv_nsec / 1000ULL);
}

/* Kernel-Managed Device Query, Graph, Submit & Wait Delegation --------------------------------- */

static int npu_dev_query_device_info(void *bctx, void *info_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    struct npu_ioc_device_info kinfo;

    if (ctx == NULL || info == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(&kinfo, 0, sizeof(kinfo));
    if (ioctl(ctx->fd, NPU_IOC_QUERY_DEVICE, &kinfo) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }

    pthread_mutex_lock(&ctx->lock);
    ctx->dev_info = kinfo;
    pthread_mutex_unlock(&ctx->lock);

    memset(info, 0, sizeof(*info));
    info->abi_version         = kinfo.hw_abi_version;
    info->drv_version         = kinfo.drv_version ? kinfo.drv_version : LITENPU_DRV_VERSION;
    info->num_cores           = kinfo.num_cores;
    info->tile_m              = kinfo.tile_m;
    info->tile_n              = kinfo.tile_n;
    info->tile_k              = kinfo.tile_k;
    info->simd_k              = kinfo.simd_k;
    info->lanes_n             = kinfo.lanes_n;
    info->dma_bytes           = kinfo.dma_bytes;
    info->feature_mask        = kinfo.feature_mask;
    info->feature_mask_any    = kinfo.feature_mask_any;
    info->dtype_mask          = kinfo.dtype_mask;
    info->mem_is_device_local = kinfo.mem_is_device_local;
    info->phys_addr_bits      = kinfo.phys_addr_bits;
    info->mem_total_bytes     = kinfo.mem_total_bytes;
    info->mem_free_bytes      = kinfo.mem_free_bytes;
    info->onchip_total_bytes  = kinfo.onchip_total_bytes;
    snprintf(info->name, sizeof(info->name), "%s", kinfo.name[0] ? kinfo.name : "npu-dev");
    return LITENPU_OK;
}

static int npu_dev_query_device_stats(void *bctx, void *stats_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    litenpu_device_stats_t *st = (litenpu_device_stats_t *)stats_out;
    struct npu_ioc_device_stats kst;
    uint32_t c;

    if (ctx == NULL || st == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(&kst, 0, sizeof(kst));
    if (ioctl(ctx->fd, NPU_IOC_QUERY_STATS, &kst) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }

    memset(st, 0, sizeof(*st));
    st->num_cores          = kst.num_cores;
    st->watchdog_resets    = kst.watchdog_resets;
    st->submitted_jobs     = kst.submitted_jobs;
    st->completed_jobs     = kst.completed_jobs;
    st->failed_jobs        = kst.failed_jobs;
    st->active_jobs        = kst.active_jobs;
    st->peak_qdepth        = kst.peak_qdepth;
    st->total_hw_cycles    = kst.total_hw_cycles;
    st->total_stall_cycles = kst.total_stall_cycles;
    for (c = 0u; c < LITENPU_MAX_CORES && c < NPU_UAPI_MAX_CORES; ++c) {
        st->per_core_completed[c] = kst.per_core_completed[c];
    }
    return LITENPU_OK;
}

static int npu_dev_graph_create(void *bctx, const void *cmd_graph_ptr, uint32_t *handle_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    const litenpu_cmd_graph_t *cg = (const litenpu_cmd_graph_t *)cmd_graph_ptr;
    struct npu_ioc_graph_create_v2 ioc;
    litenpu_hw_tile_desc_t *descs_copy = NULL;
    struct npu_graph_reloc_v2 *v2_relocs = NULL;
    uint8_t *reloc_seen = NULL;
    uint8_t *reloc_space = NULL;
    uint8_t *reloc_irq = NULL;
    uint64_t *reloc_delta = NULL;
    uint32_t num_v2_relocs = 0u;
    uint32_t nbytes;
    uint32_t i;
    int rc = LITENPU_OK;

    if (ctx == NULL || cg == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = 0u;
    if (cg->descs == NULL || cg->num_descs == 0u ||
        cg->num_descs > NPU_UAPI_MAX_DESCS ||
        cg->num_relocs > NPU_UAPI_MAX_RELOCS) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cg->num_relocs > 0u && cg->relocs == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    nbytes = cg->num_descs * (uint32_t)sizeof(litenpu_hw_tile_desc_t);
    descs_copy = (litenpu_hw_tile_desc_t *)malloc((size_t)nbytes);
    reloc_seen = (uint8_t *)calloc((size_t)cg->num_descs, 1u);
    reloc_space = (uint8_t *)calloc((size_t)cg->num_descs, 1u);
    reloc_irq = (uint8_t *)calloc((size_t)cg->num_descs, 1u);
    reloc_delta = (uint64_t *)calloc((size_t)cg->num_descs, sizeof(uint64_t));
    if (descs_copy == NULL || reloc_seen == NULL || reloc_space == NULL ||
        reloc_irq == NULL || reloc_delta == NULL) {
        rc = LITENPU_ERR_NO_MEM;
        goto out;
    }
    memcpy(descs_copy, cg->descs, (size_t)nbytes);

    /*
     * Translate runtime `litenpu_graph_reloc_t` OP_SET_BASE fixups into
     * structural width-64 v2 relocations. No user-space token/absolute base
     * address is forwarded: descriptor payload words are kept/zeroed
     * address-free and the kernel resolves the base from validated bindings.
     */
    for (i = 0u; i < cg->num_relocs; ++i) {
        const litenpu_graph_reloc_t *r = &cg->relocs[i];
        if (r->desc_index >= cg->num_descs ||
            r->space_id < 1u ||
            r->space_id > (uint8_t)LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX ||
            r->reserved != 0u ||
            reloc_seen[r->desc_index] != 0u) {
            rc = LITENPU_ERR_INVALID_ARG;
            goto out;
        }
        reloc_seen[r->desc_index] = 1u;
        reloc_space[r->desc_index] = r->space_id;
        reloc_irq[r->desc_index] = r->irq_fence ? 1u : 0u;
        reloc_delta[r->desc_index] = r->base_delta;
    }

    for (i = 0u; i < cg->num_descs; ++i) {
        uint32_t words[LP_HWD_FIELD_COUNT];
        uint32_t w15;
        uint32_t opcode;

        lp_hwd_desc_unpack((const uint8_t *)&descs_copy[i], words);
        w15 = lp_hwd_get_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
        opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (reloc_seen[i] != 0u &&
            opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            /* Match scheduler fixup semantics: explicit reloc target becomes OP_SET_BASE. */
            lp_hwd_desc_make_set_base(words, reloc_space[i], 0ULL, reloc_irq[i]);
            w15 = lp_hwd_get_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
            opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        } else if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            if (reloc_seen[i] != 0u) {
                w15 = lp_hwd_set_addr_space_cfg_op_space_id(w15, reloc_space[i]);
                w15 = lp_hwd_set_addr_space_cfg_irq_fence(w15, reloc_irq[i]);
                lp_hwd_set_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD, w15);
            }
            /* Compiler templates are address-free; strip any runtime-patched token/base. */
            lp_hwd_set_field_word(words, LP_HWD_FIELD_IN_BASE_WORD, 0u);
            lp_hwd_set_field_word(words, LP_HWD_FIELD_WEIGHT_BASE_WORD, 0u);
        }
        lp_hwd_desc_pack(words, (uint8_t *)&descs_copy[i]);
        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            num_v2_relocs += 1u;
            if (num_v2_relocs > NPU_UAPI_MAX_RELOCS) {
                rc = LITENPU_ERR_INVALID_ARG;
                goto out;
            }
        }
    }

    if (num_v2_relocs > 0u) {
        v2_relocs = (struct npu_graph_reloc_v2 *)calloc(
            (size_t)num_v2_relocs, sizeof(*v2_relocs));
        if (v2_relocs == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto out;
        }
        {
            uint32_t ri = 0u;
            for (i = 0u; i < cg->num_descs; ++i) {
                uint32_t words[LP_HWD_FIELD_COUNT];
                uint32_t w15;
                uint32_t opcode;
                uint64_t delta;
                uint8_t kind;

                lp_hwd_desc_unpack((const uint8_t *)&descs_copy[i], words);
                w15 = lp_hwd_get_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
                opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
                if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
                    continue;
                }
                delta = (reloc_seen[i] != 0u) ? reloc_delta[i] : 0ULL;
                kind = (reloc_seen[i] != 0u && delta != 0ULL)
                    ? (uint8_t)NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET
                    : (uint8_t)NPU_GRAPH_RELOC_KIND_ABS_BASE;
                v2_relocs[ri].template_index = i;
                v2_relocs[ri].field_offset = (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET;
                v2_relocs[ri].offset = (kind == (uint8_t)NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET)
                    ? delta : 0ULL;
                v2_relocs[ri].width = (uint8_t)NPU_GRAPH_RELOC_WIDTH_64;
                v2_relocs[ri].kind = kind;
                v2_relocs[ri].space_id = (uint8_t)lp_hwd_get_addr_space_cfg_op_space_id(w15);
                v2_relocs[ri].flags = 0u;
                v2_relocs[ri].reserved = 0u;
                ri += 1u;
            }
        }
    }

    memset(&ioc, 0, sizeof(ioc));
    ioc.descs_ptr         = (uint64_t)(uintptr_t)descs_copy;
    ioc.relocs_ptr        = (num_v2_relocs > 0u) ? (uint64_t)(uintptr_t)v2_relocs : 0ULL;
    ioc.num_descs         = cg->num_descs;
    ioc.num_relocs        = num_v2_relocs;
    ioc.required_features = cg->required_features;
    ioc.flags             = 0u;
    ioc.abi_version       = NPU_UAPI_ABI_VERSION;
    ioc.struct_size       = (uint32_t)sizeof(ioc);
    ioc.reserved0         = 0u;
    ioc.reserved1         = 0u;
    if (ioctl(ctx->fd, NPU_IOC_GRAPH_CREATE_V2, &ioc) != 0) {
        rc = npu_dev_errno_to_litenpu(errno);
        goto out;
    }
    *handle_out = ioc.graph_handle;
    rc = LITENPU_OK;

out:
    free(v2_relocs);
    free(reloc_delta);
    free(reloc_irq);
    free(reloc_space);
    free(reloc_seen);
    free(descs_copy);
    return rc;
}

static void npu_dev_graph_destroy(void *bctx, uint32_t handle)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    struct npu_ioc_graph_destroy ioc;

    if (ctx == NULL || ctx->fd < 0 || handle == 0u) {
        return;
    }
    memset(&ioc, 0, sizeof(ioc));
    ioc.graph_handle = handle;
    (void)ioctl(ctx->fd, NPU_IOC_GRAPH_DESTROY, &ioc);
}

/* Reusable `submit_batch_ext` scratch storage (protected by `ctx->batch_lock`). */
static int npu_dev_batch_scratch_locked(
    npu_dev_ctx_t             *ctx,
    uint32_t                   num_items,
    struct npu_ioc_submit    **subs_out,
    struct npu_space_binding **binds_out)
{
    size_t subs_bytes;
    size_t binds_bytes;
    void *p;

    if (ctx->batch_scratch == NULL || ctx->batch_scratch_cap < num_items) {
        uint32_t new_cap = (ctx->batch_scratch_cap == 0u) ? 8u : ctx->batch_scratch_cap;
        while (new_cap < num_items) {
            if (new_cap > (NPU_UAPI_MAX_BATCH >> 1)) {
                new_cap = num_items;
                break;
            }
            new_cap <<= 1;
        }
        if (new_cap < num_items) {
            new_cap = num_items;
        }
        subs_bytes  = (size_t)new_cap * sizeof(struct npu_ioc_submit);
        binds_bytes = (size_t)new_cap * (size_t)NPU_UAPI_MAX_BINDINGS *
                      sizeof(struct npu_space_binding);
        if (subs_bytes > ((size_t)-1) - binds_bytes) {
            return LITENPU_ERR_NO_MEM;
        }
        p = realloc(ctx->batch_scratch, subs_bytes + binds_bytes);
        if (p == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        ctx->batch_scratch = p;
        ctx->batch_scratch_cap = new_cap;
    }

    subs_bytes = (size_t)ctx->batch_scratch_cap * sizeof(struct npu_ioc_submit);
    *subs_out = (struct npu_ioc_submit *)ctx->batch_scratch;
    *binds_out = (struct npu_space_binding *)((uint8_t *)ctx->batch_scratch + subs_bytes);
    return LITENPU_OK;
}

static uint32_t npu_dev_pack_bindings(
    npu_dev_ctx_t                 *ctx,
    const litenpu_binding_table_t *bt,
    struct npu_space_binding       out_binds[NPU_UAPI_MAX_BINDINGS],
    uint32_t                      *num_binds_out)
{
    uint32_t count = 0u;
    uint32_t sp;

    *num_binds_out = 0u;
    if (bt == NULL) {
        return LITENPU_OK;
    }

    pthread_mutex_lock(&ctx->lock);
    /*
     * Only `BASE_REG` spaces `1..6` use kernel BO bindings. `SPACE_ONCHIP`
     * (space `7`) is a per-core raw BRAM offset managed entirely in userspace
     * runtime state: it has no `base_addrs[7]` slot and no kernel BO handle,
     * and the kernel validates descriptor offsets against the core's on-chip
     * capacity in graph creation. Iterate over the base-register space count
     * (never `LITENPU_NUM_BINDABLE_SPACES`, which would read past
     * `base_addrs[6]`).
     */
    for (sp = 1u; sp < LITENPU_NUM_BASE_REG_SPACES; ++sp) {
        uint64_t token;
        uint32_t handle;
        uint64_t off;
        uint64_t bo_size = 0ULL;
        uint32_t bflags;

        if ((bt->valid_mask & (1u << sp)) == 0u) {
            continue;
        }
        token  = bt->base_addrs[sp];
        handle = npu_dev_token_handle(token);
        off    = npu_dev_token_offset(token);
        if (handle == 0u || !npu_dev_lookup_bo_size_locked(ctx, handle, &bo_size)) {
            pthread_mutex_unlock(&ctx->lock);
            return (uint32_t)LITENPU_ERR_INVALID_ARG;
        }
        if (off >= bo_size) {
            pthread_mutex_unlock(&ctx->lock);
            return (uint32_t)LITENPU_ERR_BOUNDS;
        }

        if (sp == NPU_SPACE_OUTPUT) {
            bflags = NPU_BIND_WRITE;
        } else if (sp == NPU_SPACE_ARENA || sp == NPU_SPACE_AUX_KV) {
            bflags = NPU_BIND_READ | NPU_BIND_WRITE;
        } else {
            bflags = NPU_BIND_READ;
        }
        if (ctx->dev_info.mem_is_device_local != 0u) {
            bflags |= NPU_BIND_NO_SYNC;
        }

        if (count >= NPU_UAPI_MAX_BINDINGS) {
            pthread_mutex_unlock(&ctx->lock);
            return (uint32_t)LITENPU_ERR_INVALID_ARG;
        }
        memset(&out_binds[count], 0, sizeof(out_binds[count]));
        out_binds[count].space_id  = sp;
        out_binds[count].bo_handle = handle;
        out_binds[count].offset    = off;
        out_binds[count].flags     = bflags;
        count += 1u;
    }
    pthread_mutex_unlock(&ctx->lock);

    *num_binds_out = count;
    return LITENPU_OK;
}

static int npu_dev_submit_graph_ext(
    void       *bctx,
    uint32_t    graph_handle,
    const void *bindings_ptr,
    const void *submit_opts_ptr,
    void       *fence_out_ptr)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    const litenpu_binding_table_t *bt = (const litenpu_binding_table_t *)bindings_ptr;
    const litenpu_submit_opts_t *opts = (const litenpu_submit_opts_t *)submit_opts_ptr;
    litenpu_fence_t *fence_out = (litenpu_fence_t *)fence_out_ptr;
    struct npu_space_binding binds[NPU_UAPI_MAX_BINDINGS];
    struct npu_ioc_submit ioc;
    uint32_t nbinds = 0u;
    int rc;

    if (ctx == NULL || fence_out == NULL || graph_handle == 0u) {
        return LITENPU_ERR_NULL_PTR;
    }

    rc = (int)npu_dev_pack_bindings(ctx, bt, binds, &nbinds);
    if (rc != LITENPU_OK) {
        return rc;
    }

    memset(&ioc, 0, sizeof(ioc));
    ioc.graph_handle = graph_handle;
    ioc.bindings_ptr = (uint64_t)(uintptr_t)binds;
    ioc.num_bindings = nbinds;
    ioc.priority     = (opts != NULL) ? (uint32_t)opts->priority : NPU_PRIO_NORMAL;
    ioc.flags        = 0u;
    if (opts != NULL) {
        if ((opts->flags & LITENPU_SUBMIT_FLAG_SINGLE_TILE) != 0u) {
            ioc.flags |= NPU_SUBMIT_FLAG_SINGLE_TILE;
        }
        if ((opts->flags & LITENPU_SUBMIT_FLAG_KEEP_BASES) != 0u) {
            ioc.flags |= NPU_SUBMIT_FLAG_KEEP_BASES;
        }
    }
    ioc.repeat = 1u;

    if (ioctl(ctx->fd, NPU_IOC_SUBMIT, &ioc) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }

    memset(fence_out, 0, sizeof(*fence_out));
    fence_out->core_id    = 0u;
    fence_out->target_seq = ioc.fence_id;
    fence_out->job_id     = (uint64_t)ioc.fence_id;
    return LITENPU_OK;
}

static int npu_dev_submit_batch_ext(
    void              *bctx,
    const uint32_t    *graph_handles,
    const void *const *bindings_arr,
    uint32_t           num_items,
    uint32_t           flags,
    void              *group_fence_out_ptr)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    litenpu_fence_t *fence_out = (litenpu_fence_t *)group_fence_out_ptr;
    struct npu_ioc_submit *subs;
    struct npu_space_binding *all_binds;
    struct npu_ioc_submit_batch batch_ioc;
    uint32_t i;
    int rc = LITENPU_OK;

    if (ctx == NULL || graph_handles == NULL || bindings_arr == NULL || fence_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u || num_items > NPU_UAPI_MAX_BATCH) {
        return LITENPU_ERR_INVALID_ARG;
    }

    /*
     * Validate public batch flags before any allocation/ioctl: unknown bits
     * are rejected with `LITENPU_ERR_INVALID_ARG` (precedence), and the removed
     * `LITENPU_BATCH_FLAG_SPREAD` bit is rejected with
     * `LITENPU_ERR_UNSUPPORTED_OP` (UAPI ABI v3 removed NPU_BATCH_SPREAD).
     */
    {
        const uint32_t allowed_flags =
            (uint32_t)LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
            (uint32_t)LITENPU_BATCH_FLAG_SPREAD |
            (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT;
        if ((flags & ~allowed_flags) != 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((flags & (uint32_t)LITENPU_BATCH_FLAG_SPREAD) != 0u) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
    }

    if (pthread_mutex_lock(&ctx->batch_lock) != 0) {
        return LITENPU_ERR_BACKEND;
    }
    rc = npu_dev_batch_scratch_locked(ctx, num_items, &subs, &all_binds);
    if (rc != LITENPU_OK) {
        pthread_mutex_unlock(&ctx->batch_lock);
        return rc;
    }

    for (i = 0u; i < num_items; ++i) {
        struct npu_space_binding *cur_binds = &all_binds[(size_t)i * NPU_UAPI_MAX_BINDINGS];
        const litenpu_binding_table_t *bt = (const litenpu_binding_table_t *)bindings_arr[i];
        uint32_t nbinds = 0u;

        rc = (int)npu_dev_pack_bindings(ctx, bt, cur_binds, &nbinds);
        if (rc != LITENPU_OK) {
            pthread_mutex_unlock(&ctx->batch_lock);
            return rc;
        }
        memset(&subs[i], 0, sizeof(subs[i]));
        subs[i].graph_handle = graph_handles[i];
        subs[i].bindings_ptr = (uint64_t)(uintptr_t)cur_binds;
        subs[i].num_bindings = nbinds;
        subs[i].priority     = NPU_PRIO_NORMAL;
        subs[i].flags        = NPU_SUBMIT_FLAG_KEEP_BASES;
        subs[i].repeat       = 1u;
    }

    memset(&batch_ioc, 0, sizeof(batch_ioc));
    batch_ioc.submits_ptr    = (uint64_t)(uintptr_t)subs;
    batch_ioc.fences_out_ptr = 0ULL;
    batch_ioc.num_submits    = num_items;
    /*
     * Map `LITENPU_BATCH_FLAG_GROUP_WAIT` deterministically to the kernel
     * `NPU_BATCH_GROUP_FENCE` request. `fences_out_ptr` stays 0, so the kernel
     * returns `group_fence` as the sole batch handle (also without GROUP_WAIT)
     * and the session kernel batch path waits once on that returned fence.
     */
    batch_ioc.flags = 0u;
    if ((flags & (uint32_t)LITENPU_BATCH_FLAG_GROUP_WAIT) != 0u) {
        batch_ioc.flags |= NPU_BATCH_GROUP_FENCE;
    }

    if (ioctl(ctx->fd, NPU_IOC_SUBMIT_BATCH, &batch_ioc) != 0) {
        rc = npu_dev_errno_to_litenpu(errno);
        pthread_mutex_unlock(&ctx->batch_lock);
        return rc;
    }

    memset(fence_out, 0, sizeof(*fence_out));
    fence_out->core_id    = 0u;
    fence_out->target_seq = batch_ioc.group_fence;
    fence_out->job_id     = (uint64_t)batch_ioc.group_fence;

    pthread_mutex_unlock(&ctx->batch_lock);
    return LITENPU_OK;
}

static int npu_dev_ensure_fence_cache_slot_locked(npu_dev_ctx_t *ctx)
{
    uint32_t i;
    uint32_t new_cap;
    npu_dev_fence_cache_t *nc;

    for (i = 0u; i < ctx->fence_cache_cap; ++i) {
        if (!ctx->fence_cache[i].valid) {
            return LITENPU_OK;
        }
    }
    new_cap = (ctx->fence_cache_cap == 0u) ? 64u : (ctx->fence_cache_cap * 2u);
    nc = (npu_dev_fence_cache_t *)realloc(ctx->fence_cache, (size_t)new_cap * sizeof(*nc));
    if (nc == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    memset(&nc[ctx->fence_cache_cap], 0, (size_t)(new_cap - ctx->fence_cache_cap) * sizeof(*nc));
    ctx->fence_cache     = nc;
    ctx->fence_cache_cap = new_cap;
    return LITENPU_OK;
}

static int npu_dev_cache_fence(
    npu_dev_ctx_t *ctx,
    uint32_t       fence_id,
    int            rc,
    uint64_t       hw_cycles,
    uint64_t       stall_cycles)
{
    uint32_t i;
    uint32_t slot_idx;
    int prep_rc;

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->fence_cache_cap; ++i) {
        if (ctx->fence_cache[i].valid && ctx->fence_cache[i].fence_id == fence_id) {
            ctx->fence_cache[i].rc           = rc;
            ctx->fence_cache[i].hw_cycles    = hw_cycles;
            ctx->fence_cache[i].stall_cycles = stall_cycles;
            pthread_mutex_unlock(&ctx->lock);
            return LITENPU_OK;
        }
    }
    slot_idx = ctx->fence_cache_cap;
    prep_rc  = npu_dev_ensure_fence_cache_slot_locked(ctx);
    if (prep_rc != LITENPU_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return prep_rc;
    }
    for (i = 0u; i < ctx->fence_cache_cap; ++i) {
        if (!ctx->fence_cache[i].valid) {
            slot_idx = i;
            break;
        }
    }
    ctx->fence_cache[slot_idx].fence_id     = fence_id;
    ctx->fence_cache[slot_idx].rc           = rc;
    ctx->fence_cache[slot_idx].hw_cycles    = hw_cycles;
    ctx->fence_cache[slot_idx].stall_cycles = stall_cycles;
    ctx->fence_cache[slot_idx].valid        = true;
    pthread_mutex_unlock(&ctx->lock);
    return LITENPU_OK;
}

static bool npu_dev_take_cached_fence(
    npu_dev_ctx_t *ctx,
    uint32_t       fence_id,
    bool           remove,
    int           *rc_out,
    uint64_t      *hw_cycles_out,
    uint64_t      *stall_cycles_out)
{
    uint32_t i;
    bool found = false;

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->fence_cache_cap; ++i) {
        if (ctx->fence_cache[i].valid && ctx->fence_cache[i].fence_id == fence_id) {
            if (rc_out != NULL) {
                *rc_out = ctx->fence_cache[i].rc;
            }
            if (hw_cycles_out != NULL) {
                *hw_cycles_out = ctx->fence_cache[i].hw_cycles;
            }
            if (stall_cycles_out != NULL) {
                *stall_cycles_out = ctx->fence_cache[i].stall_cycles;
            }
            if (remove) {
                ctx->fence_cache[i].valid = false;
            }
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return found;
}

static int npu_dev_poll_fence_ext(void *bctx, const void *fence_ptr)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    const litenpu_fence_t *fence = (const litenpu_fence_t *)fence_ptr;
    struct pollfd pfd;
    struct npu_ioc_wait wait_ioc;
    uint32_t fence_id;
    int cached_rc = LITENPU_OK;
    int prc;
    int slot_rc;

    if (ctx == NULL || fence == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fence_id = (uint32_t)fence->job_id;
    if (fence_id == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (npu_dev_take_cached_fence(ctx, fence_id, false, &cached_rc, NULL, NULL)) {
        return (cached_rc == LITENPU_OK) ? LITENPU_POLL_DONE : cached_rc;
    }

    memset(&pfd, 0, sizeof(pfd));
    pfd.fd     = ctx->fd;
    pfd.events = POLLIN;
    prc        = poll(&pfd, 1, 0);
    if (prc <= 0 || (pfd.revents & POLLIN) == 0) {
        return LITENPU_POLL_PENDING;
    }

    /* Pre-ensure cache capacity before `NPU_IOC_WAIT`, which unregisters the kernel fence on completion. */
    pthread_mutex_lock(&ctx->lock);
    slot_rc = npu_dev_ensure_fence_cache_slot_locked(ctx);
    pthread_mutex_unlock(&ctx->lock);
    if (slot_rc != LITENPU_OK) {
        return slot_rc;
    }

    memset(&wait_ioc, 0, sizeof(wait_ioc));
    wait_ioc.fence_id   = fence_id;
    /* UAPI `NPU_IOC_WAIT` treats `timeout_ms == 0` as the 5000 ms default timeout, so keep 1 ms minimum. */
    wait_ioc.timeout_ms = 1u;
    if (ioctl(ctx->fd, NPU_IOC_WAIT, &wait_ioc) != 0) {
        int err = errno;
        if (err == ETIMEDOUT || err == EINTR) {
            return LITENPU_POLL_PENDING;
        }
        return npu_dev_errno_to_litenpu(err);
    }

    {
        int mapped = (wait_ioc.status < 0)
            ? npu_dev_errno_to_litenpu(-wait_ioc.status)
            : LITENPU_OK;
        int cache_rc = npu_dev_cache_fence(ctx, fence_id, mapped, wait_ioc.hw_cycles, wait_ioc.stall_cycles);
        if (cache_rc != LITENPU_OK) {
            return cache_rc;
        }
        return (mapped == LITENPU_OK) ? LITENPU_POLL_DONE : mapped;
    }
}

static int npu_dev_wait_fence_ext(
    void       *bctx,
    const void *fence_ptr,
    uint32_t    timeout_ms,
    uint64_t   *hw_cycles_out,
    uint64_t   *stall_cycles_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    const litenpu_fence_t *fence = (const litenpu_fence_t *)fence_ptr;
    struct npu_ioc_wait wait_ioc;
    uint32_t fence_id;
    int cached_rc = LITENPU_OK;
    int rc;

    if (ctx == NULL || fence == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    fence_id = (uint32_t)fence->job_id;
    if (fence_id == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (npu_dev_take_cached_fence(ctx, fence_id, true, &cached_rc,
                                  hw_cycles_out, stall_cycles_out)) {
        return cached_rc;
    }

    memset(&wait_ioc, 0, sizeof(wait_ioc));
    wait_ioc.fence_id   = fence_id;
    wait_ioc.timeout_ms = timeout_ms;
    do {
        rc = ioctl(ctx->fd, NPU_IOC_WAIT, &wait_ioc);
    } while (rc != 0 && errno == EINTR);

    if (rc != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }
    if (wait_ioc.status < 0) {
        return npu_dev_errno_to_litenpu(-wait_ioc.status);
    }

    if (hw_cycles_out != NULL) {
        *hw_cycles_out = wait_ioc.hw_cycles;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = wait_ioc.stall_cycles;
    }
    return LITENPU_OK;
}

static const litenpu_backend_ops_t g_npu_dev_ops = {
    "npu",
    npu_dev_open,
    npu_dev_close,
    npu_dev_get_num_cores,
    npu_dev_get_core_topology,
    NULL, /* reg_read32: kernel-managed */
    NULL, /* reg_write32: kernel-managed */
    npu_dev_mem_alloc64,
    npu_dev_mem_free64,
    npu_dev_mem_sync64,
    NULL, /* wait_irq: handled inside NPU_IOC_WAIT */
    npu_dev_now_us
};

static const litenpu_kernel_backend_ops_t g_npu_dev_kernel_ops = {
    npu_dev_query_device_info,
    npu_dev_query_device_stats,
    npu_dev_graph_create,
    npu_dev_graph_destroy,
    npu_dev_submit_graph_ext,
    npu_dev_submit_batch_ext,
    npu_dev_poll_fence_ext,
    npu_dev_wait_fence_ext
};

const litenpu_backend_ops_t *litenpu_backend_npu_dev_ops(void)
{
    return &g_npu_dev_ops;
}

const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_npu_dev_ops) ? &g_npu_dev_kernel_ops : NULL;
}

static const litenpu_backend_registration_t g_litenpu_npu_dev_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "npu",
        litenpu_backend_npu_dev_ops,
        litenpu_npu_dev_match_kernel_ops
    };
