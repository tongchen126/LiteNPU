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
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "linux_bdf.h"
#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_monitor.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_scheduler.h"
#include "uapi/litenpu.h"

#if NPU_UAPI_MAX_CORES < LITENPU_MONITOR_MAX_CORES
#error "NPU UAPI supports fewer cores than the public monitor API"
#endif

LITENPU_STATIC_ASSERT(NPU_UAPI_ABI_VERSION == 4u, npu_dev_uapi_abi_v4);
LITENPU_STATIC_ASSERT(LITENPU_BO_FLAG_DEVICE_ONLY != NPU_BO_FLAG_DEVICE_ONLY,
                      npu_dev_pub_uapi_device_only_disjoint);
LITENPU_STATIC_ASSERT(LITENPU_BO_IMPORT_FLAG_WRITE != NPU_BO_USERPTR_FLAG_WRITE,
                      npu_dev_pub_uapi_userptr_write_disjoint);
LITENPU_STATIC_ASSERT(sizeof(struct npu_ioc_bo_rw) == 48u, npu_dev_bo_rw_size_48);
LITENPU_STATIC_ASSERT(sizeof(struct npu_ioc_bo_query) == 64u, npu_dev_bo_query_size_64);
LITENPU_STATIC_ASSERT(sizeof(struct npu_ioc_bo_import_userptr) == 40u,
                      npu_dev_bo_import_userptr_size_40);
LITENPU_STATIC_ASSERT(sizeof(struct npu_ioc_bo_dmabuf) == 16u,
                      npu_dev_bo_dmabuf_size_16);

static const litenpu_backend_ops_t         g_npu_dev_ops;
static const litenpu_backend_mem_ext_ops_t g_npu_dev_mem_ext_ops;

#ifndef NPU_DEV_SYS_CLASS_DIR
#define NPU_DEV_SYS_CLASS_DIR      "/sys/class/npu"
#endif
#define NPU_DEV_MAX_DEFAULT_PATH   "/dev/npu"
#define NPU_DEV_MAX_DEVICES        16u
#define NPU_DEV_TOKEN_OFFSET_BITS  36u
#define NPU_DEV_TOKEN_OFFSET_MASK  ((1ULL << NPU_DEV_TOKEN_OFFSET_BITS) - 1ULL)

typedef struct {
    uint32_t           handle;
    uint32_t           mem_id;      /* Non-zero monotonic opaque ID for mem_ext `mem_handle` */
    void              *host_ptr;
    size_t             mmap_len;
    uint64_t           bo_size;
    uint64_t           alloc_size;
    uint64_t           align;
    litenpu_mem_kind_t memory_kind;
    uint32_t           uapi_flags;
    bool               in_use;
    uint32_t           hash_next;   /* active handle hash chain link (index + 1, 0 = end) */
    uint32_t           mem_id_next; /* active mem_id hash chain link (index + 1, 0 = end) */
    uint32_t           free_next;   /* free slot list link (index + 1, 0 = end) */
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
    struct npu_ioc_hw_info     hw_info;
    bool                       hw_info_valid;
    litenpu_sync_model_t       sync_model;
    uint32_t                   sync_caps;
    npu_dev_bo_rec_t          *bos;
    uint32_t                   bos_cap;
    uint32_t                   bos_high;
    uint32_t                   bos_active;
    uint32_t                   bos_free_head;
    uint32_t                  *bo_buckets;
    uint32_t                  *mem_id_buckets;
    uint32_t                   bo_bucket_cap;
    uint32_t                   next_mem_id;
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
    case ENOTTY:
    case ENOSYS:
    case EOPNOTSUPP:
        return LITENPU_ERR_UNSUPPORTED_OP;
    case ENOENT:
        return LITENPU_ERR_JOB_NOT_FOUND;
    case EOVERFLOW:
        return LITENPU_ERR_BOUNDS;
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

static int npu_dev_bo_errno_to_litenpu(int err)
{
    if (err == ENOENT) {
        return LITENPU_ERR_NOT_FOUND;
    }
    return npu_dev_errno_to_litenpu(err);
}

/*
 * Single explicit public-to-UAPI BO allocation flag mapper (ADR-0016 §1 / ADR-0017 §3).
 * Public BO flags (`LITENPU_BO_FLAG_*`, bits 8..15) occupy an independent numeric
 * namespace from UAPI flags (`NPU_BO_FLAG_*`, bits 0..2). Never pass public flags
 * verbatim and never map `DEVICE_ONLY` to `HOST_RW`.
 */
static int npu_dev_map_bo_flags(uint32_t pub_flags, uint32_t *uapi_flags_out)
{
    if (uapi_flags_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *uapi_flags_out = 0u;

    if ((pub_flags & ~((uint32_t)LITENPU_BO_ALLOC_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (pub_flags == 0u) {
        *uapi_flags_out = (uint32_t)NPU_BO_FLAG_HOST_RW;
        return LITENPU_OK;
    }
    if (pub_flags == (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) {
        *uapi_flags_out = (uint32_t)NPU_BO_FLAG_DEVICE_ONLY;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int npu_dev_map_import_flags(uint32_t pub_flags, uint32_t *uapi_flags_out)
{
    if (uapi_flags_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *uapi_flags_out = 0u;

    if ((pub_flags & ~((uint32_t)LITENPU_BO_IMPORT_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (pub_flags == 0u) {
        *uapi_flags_out = 0u;
        return LITENPU_OK;
    }
    if (pub_flags == (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) {
        *uapi_flags_out = (uint32_t)NPU_BO_USERPTR_FLAG_WRITE;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
}

static int npu_dev_map_usage_to_space_hint(uint32_t usage, uint32_t *space_hint_out)
{
    if (space_hint_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (usage < (uint32_t)LITENPU_NUM_BASE_REG_SPACES) {
        *space_hint_out = usage;
        return LITENPU_OK;
    }
    if (usage == (uint32_t)LITENPU_BO_CMDQ_RING) {
        *space_hint_out = 0u;
        return LITENPU_OK;
    }
    return LITENPU_ERR_INVALID_ARG;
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

/* Hardware Info UAPI Query & Public Record Translation Helpers -------------------------------- */

static int npu_monitor_errno_to_litenpu(int err);

#define NPU_DEV_HW_INFO_OK       0
#define NPU_DEV_HW_INFO_FALLBACK 1
#define NPU_DEV_HW_INFO_BAD_ABI  2
#define NPU_DEV_HW_INFO_ERRNO    3

static int npu_dev_query_hw_info_ioc(
    int                      fd,
    struct npu_ioc_hw_info  *out,
    int                     *errno_out)
{
    if (errno_out != NULL) {
        *errno_out = 0;
    }
    if (out == NULL) {
        return NPU_DEV_HW_INFO_ERRNO;
    }
    memset(out, 0, sizeof(*out));
    out->abi_version = NPU_UAPI_ABI_VERSION;
    out->struct_size = (uint32_t)sizeof(*out);
    if (ioctl(fd, NPU_IOC_QUERY_HW_INFO, out) != 0) {
        int err = errno;
        if (errno_out != NULL) {
            *errno_out = err;
        }
        if (err == ENOTTY || err == EOPNOTSUPP || err == ENOSYS) {
            memset(out, 0, sizeof(*out));
            return NPU_DEV_HW_INFO_FALLBACK;
        }
        return NPU_DEV_HW_INFO_ERRNO;
    }
    if (out->abi_version != NPU_UAPI_ABI_VERSION ||
        out->struct_size != (uint32_t)sizeof(*out) ||
        out->num_cores == 0u ||
        out->num_cores > (uint32_t)LITENPU_MAX_CORES) {
        return NPU_DEV_HW_INFO_BAD_ABI;
    }
    return NPU_DEV_HW_INFO_OK;
}

static void npu_dev_hw_info_from_uapi(
    const struct npu_ioc_hw_info *src,
    litenpu_hw_info_t            *dst)
{
    memset(dst, 0, sizeof(*dst));
    dst->abi_version          = LITENPU_HW_INFO_ABI_VERSION;
    dst->struct_size          = (uint32_t)sizeof(*dst);
    dst->info_flags           = src->info_flags & (uint32_t)LITENPU_HW_INFO_FLAG_MASK;
    dst->num_cores            = src->num_cores;
    dst->hw_abi_version       = src->hw_abi_version;
    dst->drv_version          = src->drv_version;
    dst->tile_m               = src->tile_m;
    dst->tile_n               = src->tile_n;
    dst->tile_k               = src->tile_k;
    dst->simd_k               = src->simd_k;
    dst->lanes_n              = src->lanes_n;
    dst->dma_bytes            = src->dma_bytes;
    dst->feature_mask         = src->feature_mask;
    dst->feature_mask_any     = src->feature_mask_any;
    dst->dtype_mask           = src->dtype_mask;
    dst->cmdq_fifo_depth      = src->cmdq_fifo_depth;
    dst->max_ring_order       = src->max_ring_order;
    dst->mem_is_device_local  = src->mem_is_device_local;
    dst->phys_addr_bits       = src->phys_addr_bits;
    dst->hw_config_id         = src->hw_config_id;
    dst->sys_clk_hz           = src->sys_clk_hz;
    dst->npu_clk_hz           = src->npu_clk_hz;
    dst->vram_bytes           = src->vram_bytes;
    dst->onchip_per_core_bytes = src->onchip_per_core_bytes;
    dst->onchip_total_bytes   = src->onchip_total_bytes;
    dst->mem_total_bytes      = src->mem_total_bytes;
}

static void npu_dev_hw_info_legacy(
    const struct npu_ioc_device_info *di,
    litenpu_hw_info_t                *dst)
{
    memset(dst, 0, sizeof(*dst));
    dst->abi_version          = LITENPU_HW_INFO_ABI_VERSION;
    dst->struct_size          = (uint32_t)sizeof(*dst);
    dst->info_flags           = 0u;
    dst->num_cores            = di->num_cores;
    dst->hw_abi_version       = di->hw_abi_version;
    dst->drv_version          = di->drv_version ? di->drv_version : LITENPU_DRV_VERSION;
    dst->tile_m               = di->tile_m;
    dst->tile_n               = di->tile_n;
    dst->tile_k               = di->tile_k;
    dst->simd_k               = di->simd_k;
    dst->lanes_n              = di->lanes_n;
    dst->dma_bytes            = di->dma_bytes;
    dst->feature_mask         = di->feature_mask;
    dst->feature_mask_any     = di->feature_mask_any;
    dst->dtype_mask           = di->dtype_mask;
    dst->cmdq_fifo_depth      = 32u;
    dst->max_ring_order       = (uint32_t)LITENPU_CMDQ_MAX_RING_ORDER;
    dst->mem_is_device_local  = (uint32_t)di->mem_is_device_local;
    dst->phys_addr_bits       = di->phys_addr_bits ? (uint32_t)di->phys_addr_bits
                                                   : (uint32_t)LITENPU_PHYS_ADDR_BITS;
    dst->hw_config_id         = 0u;
    dst->sys_clk_hz           = 0ULL;
    dst->npu_clk_hz           = 0ULL;
    dst->vram_bytes           = di->mem_total_bytes;
    dst->onchip_per_core_bytes = (di->num_cores != 0u)
        ? (di->onchip_total_bytes / (uint64_t)di->num_cores) : 0ULL;
    dst->onchip_total_bytes   = di->onchip_total_bytes;
    dst->mem_total_bytes      = di->mem_total_bytes;
}

static int npu_dev_map_hw_info_err(int err, bool monitor_err)
{
    if (err == EINVAL || err == EPROTO) {
        return LITENPU_ERR_BAD_ABI;
    }
    return monitor_err ? npu_monitor_errno_to_litenpu(err)
                       : npu_dev_errno_to_litenpu(err);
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

/* URI Open Helper & Public Monitor API ---------------------------------------------------------- */

static int npu_dev_open_uri_fd(
    const char *uri,
    int        *fd_out,
    char       *opened_path_out,
    size_t      opened_path_cap,
    int        *open_errno_out)
{
    char dev_path[512];
    bool is_bare_default = false;
    int fd;
    int rc;

    if (fd_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *fd_out = -1;
    if (open_errno_out != NULL) {
        *open_errno_out = 0;
    }

    rc = npu_dev_parse_uri_ex(uri, dev_path, sizeof(dev_path), &is_bare_default);
    if (rc != LITENPU_OK) {
        return rc;
    }

    fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd < 0 && is_bare_default) {
        if (errno == ENOENT || errno == ENXIO || errno == ENODEV) {
            fd = open("/dev/npu0", O_RDWR | O_CLOEXEC);
            if (fd >= 0) {
                (void)snprintf(dev_path, sizeof(dev_path), "%s%c",
                               NPU_DEV_MAX_DEFAULT_PATH, '0');
            }
        }
        if (fd < 0 && (errno == ENOENT || errno == ENXIO || errno == ENODEV)) {
            uint32_t idx;
            for (idx = 1u; idx < NPU_DEV_MAX_DEVICES; ++idx) {
                char cand[32];
                snprintf(cand, sizeof(cand), "/dev/npu%u", idx);
                fd = open(cand, O_RDWR | O_CLOEXEC);
                if (fd >= 0 || (errno != ENOENT && errno != ENXIO && errno != ENODEV)) {
                    if (fd >= 0) {
                        (void)snprintf(dev_path, sizeof(dev_path), "%s", cand);
                    }
                    break;
                }
            }
        }
    } else if (fd < 0 && errno == ENOENT) {
        if (strcmp(dev_path, NPU_DEV_MAX_DEFAULT_PATH) == 0) {
            fd = open("/dev/npu0", O_RDWR | O_CLOEXEC);
            if (fd >= 0) {
                (void)snprintf(dev_path, sizeof(dev_path), "%s%c",
                               NPU_DEV_MAX_DEFAULT_PATH, '0');
            }
        } else if (strcmp(dev_path, "/dev/npu0") == 0) {
            fd = open(NPU_DEV_MAX_DEFAULT_PATH, O_RDWR | O_CLOEXEC);
            if (fd >= 0) {
                (void)snprintf(dev_path, sizeof(dev_path), "%s",
                               NPU_DEV_MAX_DEFAULT_PATH);
            }
        }
    }
    if (fd < 0) {
        if (open_errno_out != NULL) {
            *open_errno_out = errno;
        }
        return LITENPU_ERR_BACKEND;
    }

    *fd_out = fd;
    if (opened_path_out != NULL && opened_path_cap > 0u) {
        (void)snprintf(opened_path_out, opened_path_cap, "%s", dev_path);
    }
    return LITENPU_OK;
}

struct litenpu_monitor {
    int                         fd;
    struct npu_ioc_device_info  dev_info;
    litenpu_monitor_info_t      info;
    litenpu_hw_info_t           hw_info;
};

static void npu_monitor_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;

    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    while ((i + 1u) < cap && src[i] != '\0') {
        dst[i] = src[i];
        i += 1u;
    }
    dst[i] = '\0';
}

static void npu_monitor_copy_buf(
    char       *dst,
    size_t      cap,
    const char *src,
    size_t      src_cap)
{
    size_t i = 0u;

    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    while ((i + 1u) < cap && i < src_cap && src[i] != '\0') {
        dst[i] = src[i];
        i += 1u;
    }
    dst[i] = '\0';
}

static int npu_monitor_errno_to_litenpu(int err)
{
    switch (err) {
    case ENOTTY:
    case EOPNOTSUPP:
        return LITENPU_ERR_UNSUPPORTED_OP;
    case ENOENT:
    case ENODEV:
        return LITENPU_ERR_NOT_FOUND;
    case ENOMEM:
    case ENOSPC:
        return LITENPU_ERR_NO_MEM;
    case EINVAL:
    case EBADF:
    case EFAULT:
    case EPERM:
    case EACCES:
        return LITENPU_ERR_INVALID_ARG;
    case EIO:
        return LITENPU_ERR_IO;
    default:
        return LITENPU_ERR_BACKEND;
    }
}

static uint32_t npu_monitor_bus_from_uapi(uint32_t bus_type)
{
    switch (bus_type) {
    case NPU_BUS_TYPE_PCI:
        return (uint32_t)LITENPU_MONITOR_BUS_PCI;
    case NPU_BUS_TYPE_PLATFORM:
        return (uint32_t)LITENPU_MONITOR_BUS_PLATFORM;
    case NPU_BUS_TYPE_UNKNOWN:
    default:
        return (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
    }
}

static bool npu_monitor_parse_entry_index(const char *entry, uint32_t *idx_out)
{
    unsigned long idx = 0ul;
    size_t suffix_len;

    if (entry == NULL || idx_out == NULL) {
        return false;
    }
    if (strcmp(entry, "npu") == 0) {
        *idx_out = 0u;
        return true;
    }
    if (strncmp(entry, "npu", 3u) != 0 || entry[3] == '\0') {
        return false;
    }
    suffix_len = strlen(entry + 3u);
    if (!npu_dev_parse_u32_idx(entry + 3u, suffix_len, &idx)) {
        return false;
    }
    *idx_out = (uint32_t)idx;
    return true;
}

static bool npu_monitor_read_sysfs_file(
    const char *entry,
    const char *leaf,
    char       *buf,
    size_t      cap)
{
    char path[1024];
    FILE *fp;
    size_t n;
    int sn;

    if (entry == NULL || leaf == NULL || buf == NULL || cap == 0u) {
        return false;
    }
    sn = snprintf(path, sizeof(path), "%s/%s/%s",
                  NPU_DEV_SYS_CLASS_DIR, entry, leaf);
    if (sn < 0 || (size_t)sn >= sizeof(path)) {
        return false;
    }
    fp = fopen(path, "r");
    if (fp == NULL) {
        return false;
    }
    if (fgets(buf, (int)cap, fp) == NULL) {
        (void)fclose(fp);
        return false;
    }
    (void)fclose(fp);
    n = strlen(buf);
    while (n > 0u) {
        char c = buf[n - 1u];
        if (c != '\n' && c != '\r' && c != ' ' && c != '\t') {
            break;
        }
        buf[--n] = '\0';
    }
    return true;
}

static bool npu_monitor_read_class_dev(
    const char   *entry,
    unsigned int *major_out,
    unsigned int *minor_out)
{
    char buf[64];
    char *colon;
    char *endp;
    unsigned long maj;
    unsigned long min;

    if (major_out == NULL || minor_out == NULL) {
        return false;
    }
    if (!npu_monitor_read_sysfs_file(entry, "dev", buf, sizeof(buf))) {
        return false;
    }
    colon = strchr(buf, ':');
    if (colon == NULL) {
        return false;
    }
    *colon = '\0';
    errno = 0;
    maj = strtoul(buf, &endp, 10);
    if (errno != 0 || endp == buf || *endp != '\0' || maj > UINT_MAX) {
        return false;
    }
    errno = 0;
    min = strtoul(colon + 1, &endp, 10);
    if (errno != 0 || endp == colon + 1 || *endp != '\0' || min > UINT_MAX) {
        return false;
    }
    *major_out = (unsigned int)maj;
    *minor_out = (unsigned int)min;
    return true;
}

static uint32_t npu_monitor_parse_link_speed(const char *raw)
{
    const char *p = raw;
    char *endp = NULL;
    double val;
    double scaled;

    if (p == NULL) {
        return 0u;
    }
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
        p += 1;
    }
    errno = 0;
    val = strtod(p, &endp);
    if (errno != 0 || endp == p || !(val > 0.0) || val > 1000000.0) {
        return 0u;
    }
    while (*endp == ' ' || *endp == '\t') {
        endp += 1;
    }
    if (strncmp(endp, "GT/s", 4u) == 0) {
        scaled = val * 1000.0;
        if (scaled > 4294967295.0) {
            return 0u;
        }
        return (uint32_t)(scaled + 0.5);
    }
    if (strncmp(endp, "MT/s", 4u) == 0) {
        if (val > 4294967295.0) {
            return 0u;
        }
        return (uint32_t)(val + 0.5);
    }
    return 0u;
}

static uint32_t npu_monitor_read_link_speed(const char *entry, const char *leaf)
{
    char buf[64];

    if (!npu_monitor_read_sysfs_file(entry, leaf, buf, sizeof(buf))) {
        return 0u;
    }
    return npu_monitor_parse_link_speed(buf);
}

static uint32_t npu_monitor_read_link_width(const char *entry, const char *leaf)
{
    char buf[64];
    const char *p;
    char *endp = NULL;
    unsigned long val;

    if (!npu_monitor_read_sysfs_file(entry, leaf, buf, sizeof(buf))) {
        return 0u;
    }
    p = buf;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
        p += 1;
    }
    errno = 0;
    val = strtoul(p, &endp, 10);
    if (errno != 0 || endp == p || *endp != '\0' || val > UINT32_MAX) {
        return 0u;
    }
    return (uint32_t)val;
}

static uint32_t npu_monitor_resolve_entry_bus(
    const char *entry,
    char       *bdf_out,
    size_t      bdf_cap)
{
    char path[1024];
    char *resolved;
    const char *base;
    const char *slash;
    int sn;

    if (bdf_out != NULL && bdf_cap > 0u) {
        bdf_out[0] = '\0';
    }
    if (entry == NULL) {
        return (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
    }
    sn = snprintf(path, sizeof(path), "%s/%s/device", NPU_DEV_SYS_CLASS_DIR, entry);
    if (sn < 0 || (size_t)sn >= sizeof(path)) {
        return (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
    }
    resolved = realpath(path, NULL);
    if (resolved == NULL) {
        return (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
    }
    slash = strrchr(resolved, '/');
    base = (slash != NULL) ? (slash + 1) : resolved;
    if (bdf_out != NULL && bdf_cap > 0u &&
        litenpu_linux_normalize_bdf(base, strlen(base), bdf_out, bdf_cap)) {
        free(resolved);
        return (uint32_t)LITENPU_MONITOR_BUS_PCI;
    }
    free(resolved);
    return (uint32_t)LITENPU_MONITOR_BUS_PLATFORM;
}

typedef struct {
    char     sysfs_name[16];
    char     pci_bdf[16];
    uint32_t dev_index;
    uint32_t bus_type;
    uint32_t link_speed;
    uint32_t link_width;
    uint32_t max_link_speed;
    uint32_t max_link_width;
} npu_monitor_sysfs_t;

static bool npu_monitor_enrich_entry(const char *entry, npu_monitor_sysfs_t *out)
{
    uint32_t idx = 0u;

    if (entry == NULL || out == NULL) {
        return false;
    }
    if (!npu_monitor_parse_entry_index(entry, &idx)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    npu_monitor_copy_str(out->sysfs_name, sizeof(out->sysfs_name), entry);
    out->dev_index = idx;
    out->bus_type = npu_monitor_resolve_entry_bus(entry, out->pci_bdf,
                                                  sizeof(out->pci_bdf));
    out->link_speed = npu_monitor_read_link_speed(entry, "device/current_link_speed");
    out->link_width = npu_monitor_read_link_width(entry, "device/current_link_width");
    out->max_link_speed = npu_monitor_read_link_speed(entry, "device/max_link_speed");
    out->max_link_width = npu_monitor_read_link_width(entry, "device/max_link_width");
    return true;
}

static bool npu_monitor_find_class_entry(
    int         fd,
    const char *dev_path,
    char       *entry_out,
    size_t      entry_cap)
{
    DIR *d;
    struct dirent *ent;
    struct stat st;
    bool have_rdev = false;
    bool have_base = false;
    bool base_found = false;
    unsigned int want_major = 0u;
    unsigned int want_minor = 0u;
    char base_name[256];
    char best_rdev[256];

    if (entry_out == NULL || entry_cap == 0u) {
        return false;
    }
    entry_out[0] = '\0';
    base_name[0] = '\0';
    best_rdev[0] = '\0';

    if (fstat(fd, &st) == 0) {
        want_major = (unsigned int)major(st.st_rdev);
        want_minor = (unsigned int)minor(st.st_rdev);
        have_rdev = true;
    }
    if (dev_path != NULL) {
        const char *slash = strrchr(dev_path, '/');
        const char *base = (slash != NULL) ? (slash + 1) : dev_path;
        if (npu_dev_is_class_entry(base)) {
            npu_monitor_copy_str(base_name, sizeof(base_name), base);
            have_base = true;
        }
    }

    d = opendir(NPU_DEV_SYS_CLASS_DIR);
    if (d == NULL) {
        return false;
    }
    while ((ent = readdir(d)) != NULL) {
        if (!npu_dev_is_class_entry(ent->d_name)) {
            continue;
        }
        if (have_rdev) {
            unsigned int emaj = 0u;
            unsigned int emin = 0u;
            if (npu_monitor_read_class_dev(ent->d_name, &emaj, &emin) &&
                emaj == want_major && emin == want_minor) {
                if (best_rdev[0] == '\0' || strcmp(ent->d_name, best_rdev) < 0) {
                    npu_monitor_copy_str(best_rdev, sizeof(best_rdev), ent->d_name);
                }
            }
        }
        if (have_base && strcmp(ent->d_name, base_name) == 0) {
            base_found = true;
        }
    }
    closedir(d);

    if (best_rdev[0] != '\0') {
        npu_monitor_copy_str(entry_out, entry_cap, best_rdev);
        return true;
    }
    if (have_base && base_found) {
        npu_monitor_copy_str(entry_out, entry_cap, base_name);
        return true;
    }
    return false;
}

static void npu_monitor_fill_info(
    const char                   *uri,
    const struct npu_ioc_device_info *di,
    int                           fd,
    const char                   *dev_path,
    litenpu_monitor_info_t       *info)
{
    char entry[256];
    npu_monitor_sysfs_t en;

    memset(info, 0, sizeof(*info));
    npu_monitor_copy_str(info->uri, sizeof(info->uri), uri);
    npu_monitor_copy_buf(info->name, sizeof(info->name), di->name, sizeof(di->name));
    info->bus_type = (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
    info->dev_index = 0u;
    info->num_cores = di->num_cores;
    info->tile_m = di->tile_m;
    info->tile_n = di->tile_n;
    info->tile_k = di->tile_k;
    info->simd_k = di->simd_k;
    info->lanes_n = di->lanes_n;
    info->dma_bytes = di->dma_bytes;
    info->feature_mask = di->feature_mask;
    info->feature_mask_any = di->feature_mask_any;
    info->dtype_mask = di->dtype_mask;
    info->mem_is_device_local = (uint32_t)di->mem_is_device_local;
    info->mem_total_bytes = di->mem_total_bytes;
    info->onchip_total_bytes = di->onchip_total_bytes;

    if (npu_monitor_find_class_entry(fd, dev_path, entry, sizeof(entry)) &&
        npu_monitor_enrich_entry(entry, &en)) {
        npu_monitor_copy_str(info->pci_bdf, sizeof(info->pci_bdf), en.pci_bdf);
        info->bus_type = en.bus_type;
        info->dev_index = en.dev_index;
        info->pci_link_speed_mts = en.link_speed;
        info->pci_link_width = en.link_width;
        info->pci_max_link_speed_mts = en.max_link_speed;
        info->pci_max_link_width = en.max_link_width;
    }
}

static int npu_monitor_dev_cmp(const void *a, const void *b)
{
    const litenpu_monitor_device_desc_t *da =
        (const litenpu_monitor_device_desc_t *)a;
    const litenpu_monitor_device_desc_t *db =
        (const litenpu_monitor_device_desc_t *)b;

    if (da->dev_index < db->dev_index) {
        return -1;
    }
    if (da->dev_index > db->dev_index) {
        return 1;
    }
    return strcmp(da->sysfs_name, db->sysfs_name);
}

static int npu_monitor_client_cmp(const void *a, const void *b)
{
    const litenpu_monitor_client_t *ca = (const litenpu_monitor_client_t *)a;
    const litenpu_monitor_client_t *cb = (const litenpu_monitor_client_t *)b;

    if (ca->pid < cb->pid) {
        return -1;
    }
    if (ca->pid > cb->pid) {
        return 1;
    }
    return 0;
}

LITENPU_API int litenpu_monitor_list_devices(
    litenpu_monitor_device_desc_t *devices_out,
    uint32_t                       max_devices,
    uint32_t                      *count_out)
{
    DIR *d;
    struct dirent *ent;
    litenpu_monitor_device_desc_t *found = NULL;
    uint32_t found_cnt = 0u;
    uint32_t found_cap = 0u;
    uint32_t copy_cnt;

    if (count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *count_out = 0u;
    if (max_devices > 0u && devices_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    d = opendir(NPU_DEV_SYS_CLASS_DIR);
    if (d == NULL) {
        return LITENPU_ERR_NOT_FOUND;
    }
    while ((ent = readdir(d)) != NULL) {
        npu_monitor_sysfs_t en;
        litenpu_monitor_device_desc_t *desc;

        if (!npu_dev_is_class_entry(ent->d_name)) {
            continue;
        }
        if (!npu_monitor_enrich_entry(ent->d_name, &en)) {
            continue;
        }
        if (found_cnt == found_cap) {
            uint32_t new_cap = (found_cap == 0u) ? 4u : (found_cap * 2u);
            litenpu_monitor_device_desc_t *grown;
            if (new_cap < found_cap) {
                closedir(d);
                free(found);
                return LITENPU_ERR_NO_MEM;
            }
            grown = (litenpu_monitor_device_desc_t *)realloc(
                found, (size_t)new_cap * sizeof(*grown));
            if (grown == NULL) {
                closedir(d);
                free(found);
                return LITENPU_ERR_NO_MEM;
            }
            found = grown;
            found_cap = new_cap;
        }
        desc = &found[found_cnt];
        memset(desc, 0, sizeof(*desc));
        (void)snprintf(desc->uri, sizeof(desc->uri), "npu://%u", en.dev_index);
        npu_monitor_copy_str(desc->sysfs_name, sizeof(desc->sysfs_name),
                             en.sysfs_name);
        npu_monitor_copy_str(desc->pci_bdf, sizeof(desc->pci_bdf), en.pci_bdf);
        desc->dev_index = en.dev_index;
        desc->bus_type = en.bus_type;
        found_cnt += 1u;
    }
    closedir(d);

    if (found_cnt > 1u) {
        qsort(found, (size_t)found_cnt, sizeof(*found), npu_monitor_dev_cmp);
    }
    copy_cnt = found_cnt;
    if (copy_cnt > max_devices) {
        copy_cnt = max_devices;
    }
    if (devices_out != NULL && copy_cnt > 0u) {
        memcpy(devices_out, found, (size_t)copy_cnt * sizeof(*found));
    }
    *count_out = found_cnt;
    free(found);
    return LITENPU_OK;
}

LITENPU_API int litenpu_monitor_open(const char *uri, litenpu_monitor_t **mon_out)
{
    char dev_path[512];
    int fd = -1;
    int open_errno = 0;
    int rc;
    struct npu_ioc_device_info di;
    struct litenpu_monitor *mon;

    if (mon_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *mon_out = NULL;
    if (uri == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (uri[0] == '\0') {
        return LITENPU_ERR_INVALID_ARG;
    }

    rc = npu_dev_open_uri_fd(uri, &fd, dev_path, sizeof(dev_path), &open_errno);
    if (rc != LITENPU_OK) {
        if (rc == LITENPU_ERR_BACKEND && open_errno != 0) {
            if (open_errno == ENOENT || open_errno == ENXIO ||
                open_errno == ENODEV) {
                return LITENPU_ERR_NOT_FOUND;
            }
            return npu_monitor_errno_to_litenpu(open_errno);
        }
        return rc;
    }

    memset(&di, 0, sizeof(di));
    if (ioctl(fd, NPU_IOC_QUERY_DEVICE, &di) != 0) {
        int err = errno;
        (void)close(fd);
        return npu_monitor_errno_to_litenpu(err);
    }
    if (di.abi_version != NPU_UAPI_ABI_VERSION ||
        di.num_cores == 0u ||
        di.num_cores > (uint32_t)LITENPU_MONITOR_MAX_CORES) {
        (void)close(fd);
        return LITENPU_ERR_BAD_ABI;
    }

    {
        struct npu_ioc_hw_info hi_ioc;
        litenpu_hw_info_t hi_pub;
        int hi_errno = 0;
        int hi_rc;

        hi_rc = npu_dev_query_hw_info_ioc(fd, &hi_ioc, &hi_errno);
        if (hi_rc == NPU_DEV_HW_INFO_BAD_ABI) {
            (void)close(fd);
            return LITENPU_ERR_BAD_ABI;
        }
        if (hi_rc == NPU_DEV_HW_INFO_ERRNO) {
            (void)close(fd);
            return npu_dev_map_hw_info_err(hi_errno, true);
        }
        if (hi_rc == NPU_DEV_HW_INFO_OK) {
            npu_dev_hw_info_from_uapi(&hi_ioc, &hi_pub);
        } else {
            npu_dev_hw_info_legacy(&di, &hi_pub);
        }

        mon = (struct litenpu_monitor *)calloc(1u, sizeof(*mon));
        if (mon == NULL) {
            (void)close(fd);
            return LITENPU_ERR_NO_MEM;
        }
        mon->fd = fd;
        mon->dev_info = di;
        mon->hw_info = hi_pub;
    }
    npu_monitor_fill_info(uri, &di, fd, dev_path, &mon->info);
    *mon_out = mon;
    return LITENPU_OK;
}

LITENPU_API void litenpu_monitor_close(litenpu_monitor_t *mon)
{
    if (mon == NULL) {
        return;
    }
    if (mon->fd >= 0) {
        (void)close(mon->fd);
        mon->fd = -1;
    }
    free(mon);
}

LITENPU_API int litenpu_monitor_get_info(
    litenpu_monitor_t       *mon,
    litenpu_monitor_info_t  *info_out)
{
    if (mon == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *info_out = mon->info;
    return LITENPU_OK;
}

LITENPU_API int litenpu_monitor_get_hw_info(
    litenpu_monitor_t *mon,
    litenpu_hw_info_t *out)
{
    if (mon == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = mon->hw_info;
    return LITENPU_OK;
}

LITENPU_API int litenpu_monitor_query(
    litenpu_monitor_t        *mon,
    litenpu_monitor_snapshot_t *snapshot_out)
{
    struct npu_ioc_telemetry raw;
    uint32_t i;
    uint32_t bus_type;

    if (mon == NULL || snapshot_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(&raw, 0, sizeof(raw));
    raw.abi_version = NPU_UAPI_ABI_VERSION;
    raw.struct_size = (uint32_t)sizeof(raw);
    if (ioctl(mon->fd, NPU_IOC_QUERY_TELEMETRY, &raw) != 0) {
        return npu_monitor_errno_to_litenpu(errno);
    }
    if (raw.abi_version != NPU_UAPI_ABI_VERSION ||
        raw.struct_size != (uint32_t)sizeof(raw) ||
        raw.num_cores == 0u ||
        raw.num_cores > (uint32_t)LITENPU_MONITOR_MAX_CORES) {
        return LITENPU_ERR_BAD_ABI;
    }

    memset(snapshot_out, 0, sizeof(*snapshot_out));
    bus_type = npu_monitor_bus_from_uapi(raw.bus_type);
    snapshot_out->timestamp_ns = raw.timestamp_ns;
    snapshot_out->num_cores = raw.num_cores;
    snapshot_out->bus_type = bus_type;
    snapshot_out->mem_total_bytes = raw.mem_total_bytes;
    snapshot_out->mem_free_bytes = raw.mem_free_bytes;
    snapshot_out->mem_used_bytes = (raw.mem_total_bytes > raw.mem_free_bytes)
        ? (raw.mem_total_bytes - raw.mem_free_bytes) : 0ULL;
    snapshot_out->h2c_bytes = raw.h2c_bytes;
    snapshot_out->c2h_bytes = raw.c2h_bytes;
    snapshot_out->submitted_jobs = raw.submitted_jobs;
    snapshot_out->completed_jobs = raw.completed_jobs;
    snapshot_out->failed_jobs = raw.failed_jobs;
    snapshot_out->active_jobs = raw.active_jobs;
    snapshot_out->peak_qdepth = raw.peak_qdepth;
    snapshot_out->watchdog_resets = raw.watchdog_resets;
    snapshot_out->reserved = 0u;

    for (i = 0u; i < raw.num_cores; ++i) {
        const struct npu_ioc_core_telemetry *src = &raw.cores[i];
        litenpu_monitor_core_t *dst = &snapshot_out->cores[i];
        dst->busy_cycles = src->busy_cycles;
        dst->stall_cycles = src->stall_cycles;
        dst->completed_jobs = src->completed_jobs;
        dst->active_jobs = src->active_jobs;
        dst->in_flight_descs = src->in_flight_descs;
        dst->queued_descs = src->queued_descs;
        dst->watchdog_resets = src->watchdog_resets;
        dst->reset_epoch = src->reset_epoch;
    }

    if (mon->info.bus_type == (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN &&
        snapshot_out->bus_type != (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN) {
        mon->info.bus_type = snapshot_out->bus_type;
    }
    return LITENPU_OK;
}

LITENPU_API int litenpu_monitor_query_clients(
    litenpu_monitor_t           *mon,
    litenpu_monitor_client_t    *clients_out,
    uint32_t                     max_clients,
    uint32_t                    *count_out)
{
    struct npu_ioc_clients_query q;
    struct npu_ioc_client_telemetry *raw = NULL;
    litenpu_monitor_client_t *agg = NULL;
    uint32_t cap;
    uint32_t filled;
    uint32_t n_agg = 0u;
    uint32_t i;
    uint32_t j;

    if (mon == NULL || count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *count_out = 0u;
    if (max_clients > 0u && clients_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (uint32_t)sizeof(q);
    q.clients_ptr = 0ULL;
    q.max_clients = 0u;
    if (ioctl(mon->fd, NPU_IOC_QUERY_CLIENTS, &q) != 0) {
        return npu_monitor_errno_to_litenpu(errno);
    }
    if (q.num_clients == 0u) {
        return LITENPU_OK;
    }

    cap = q.num_clients;
    if (cap > NPU_UAPI_MAX_CLIENTS) {
        cap = NPU_UAPI_MAX_CLIENTS;
    }
    raw = (struct npu_ioc_client_telemetry *)calloc((size_t)cap, sizeof(*raw));
    if (raw == NULL) {
        return LITENPU_ERR_NO_MEM;
    }

    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (uint32_t)sizeof(q);
    q.clients_ptr = (uint64_t)(uintptr_t)raw;
    q.max_clients = cap;
    if (ioctl(mon->fd, NPU_IOC_QUERY_CLIENTS, &q) != 0) {
        int rc = npu_monitor_errno_to_litenpu(errno);
        free(raw);
        return rc;
    }
    filled = q.num_clients;
    if (filled > cap) {
        filled = cap;
    }
    if (filled == 0u) {
        free(raw);
        return LITENPU_OK;
    }

    agg = (litenpu_monitor_client_t *)calloc(
        (size_t)filled, sizeof(*agg));
    if (agg == NULL) {
        free(raw);
        return LITENPU_ERR_NO_MEM;
    }

    for (i = 0u; i < filled; ++i) {
        const struct npu_ioc_client_telemetry *rec = &raw[i];
        litenpu_monitor_client_t *dst = NULL;
        uint32_t core;

        for (j = 0u; j < n_agg; ++j) {
            if (agg[j].pid == rec->tgid) {
                dst = &agg[j];
                break;
            }
        }
        if (dst == NULL) {
            dst = &agg[n_agg];
            n_agg += 1u;
            memset(dst, 0, sizeof(*dst));
            dst->pid = rec->tgid;
        }
        dst->open_fds += 1u;
        if (dst->comm[0] == '\0' && rec->comm[0] != '\0') {
            npu_monitor_copy_buf(dst->comm, sizeof(dst->comm),
                                 rec->comm, sizeof(rec->comm));
        }
        dst->memory_bytes += rec->memory_bytes;
        dst->bo_count += rec->bo_count;
        dst->submitted_jobs += rec->submitted_jobs;
        dst->completed_jobs += rec->completed_jobs;
        dst->failed_jobs += rec->failed_jobs;
        dst->active_jobs += rec->active_jobs;
        for (core = 0u; core < (uint32_t)LITENPU_MONITOR_MAX_CORES; ++core) {
            dst->per_core_busy_cycles[core] += rec->per_core_busy_cycles[core];
            dst->per_core_active_jobs[core] += rec->per_core_active_jobs[core];
        }
    }

    for (i = 0u; i < n_agg; ++i) {
        if (agg[i].comm[0] == '\0') {
            agg[i].comm[0] = '?';
            agg[i].comm[1] = '\0';
        }
    }
    if (n_agg > 1u) {
        qsort(agg, (size_t)n_agg, sizeof(*agg), npu_monitor_client_cmp);
    }

    *count_out = n_agg;
    if (clients_out != NULL && max_clients > 0u) {
        uint32_t copy_cnt = n_agg;
        if (copy_cnt > max_clients) {
            copy_cnt = max_clients;
        }
        if (copy_cnt > 0u) {
            memcpy(clients_out, agg, (size_t)copy_cnt * sizeof(*agg));
        }
    }
    free(agg);
    free(raw);
    return LITENPU_OK;
}

/* Backend Lifecycle & Topology Ops ------------------------------------------------------------- */

static void npu_dev_refresh_sync_caps_locked(npu_dev_ctx_t *ctx)
{
    char safe_name[sizeof(ctx->dev_info.name) + 1u];

    if (ctx == NULL) {
        return;
    }
    if (ctx->dev_info.mem_is_device_local != 0u) {
        /* Discrete PCIe VRAM always requires exact per-BO H2C/C2H DMA sync. */
        ctx->sync_model = LITENPU_SYNC_MODEL_PER_BO;
        ctx->sync_caps  = 0u;
        return;
    }

    memcpy(safe_name, ctx->dev_info.name, sizeof(ctx->dev_info.name));
    safe_name[sizeof(ctx->dev_info.name)] = '\0';

    if (strstr(safe_name, "[wc]") != NULL) {
        /*
         * Kernel driver guarantees 2-point whole-cache coalescing (D2B.5b):
         *   Point 1: 1x TO_DEV whole-cache flush after CommandRing write, before doorbell.
         *   Point 2: 1x FROM_DEV whole-cache flush after HW fence completion.
         */
        ctx->sync_model = LITENPU_SYNC_MODEL_WHOLE_CACHE;
        ctx->sync_caps  = (uint32_t)(LITENPU_SYNC_CAP_TO_FULL_CACHE |
                                     LITENPU_SYNC_CAP_FROM_FULL_CACHE |
                                     LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL |
                                     LITENPU_SYNC_CAP_KERNEL_WAIT_FROM_FULL);
    } else if (strstr(safe_name, "[uc]") != NULL) {
        /* Reserved for future Stage R2 uncached control/data aliases. */
        ctx->sync_model = LITENPU_SYNC_MODEL_UNCACHED;
        ctx->sync_caps  = (uint32_t)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH;
    } else if (strstr(safe_name, "[coh]") != NULL) {
        ctx->sync_model = LITENPU_SYNC_MODEL_COHERENT;
        ctx->sync_caps  = (uint32_t)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH;
    } else {
        ctx->sync_model = LITENPU_SYNC_MODEL_PER_BO;
        ctx->sync_caps  = 0u;
    }
}

static uint32_t npu_dev_query_sync_caps(
    void                 *bctx,
    litenpu_sync_model_t *model_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;
    uint32_t caps = 0u;
    litenpu_sync_model_t model = LITENPU_SYNC_MODEL_PER_BO;

    if (ctx != NULL) {
        pthread_mutex_lock(&ctx->lock);
        caps  = ctx->sync_caps;
        model = ctx->sync_model;
        pthread_mutex_unlock(&ctx->lock);
    }
    if (model_out != NULL) {
        *model_out = model;
    }
    return caps;
}

static int npu_dev_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    int fd = -1;
    int open_errno = 0;
    npu_dev_ctx_t *ctx;
    int rc;

    (void)backend_cfg;
    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bctx_out = NULL;

    rc = npu_dev_open_uri_fd(uri, &fd, NULL, 0u, &open_errno);
    if (rc != LITENPU_OK) {
        if (rc == LITENPU_ERR_BACKEND && open_errno != 0) {
            if (open_errno == ENOENT || open_errno == ENXIO ||
                open_errno == ENODEV) {
                return LITENPU_ERR_NOT_FOUND;
            }
            return npu_dev_errno_to_litenpu(open_errno);
        }
        return rc;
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
    npu_dev_refresh_sync_caps_locked(ctx);

    {
        int hi_errno = 0;
        int hi_rc = npu_dev_query_hw_info_ioc(fd, &ctx->hw_info, &hi_errno);
        if (hi_rc == NPU_DEV_HW_INFO_BAD_ABI) {
            rc = LITENPU_ERR_BAD_ABI;
        } else if (hi_rc == NPU_DEV_HW_INFO_ERRNO) {
            rc = npu_dev_map_hw_info_err(hi_errno, false);
        } else {
            ctx->hw_info_valid = (hi_rc == NPU_DEV_HW_INFO_OK);
            if (!ctx->hw_info_valid) {
                memset(&ctx->hw_info, 0, sizeof(ctx->hw_info));
            }
            rc = LITENPU_OK;
        }
    }
    if (rc != LITENPU_OK) {
        pthread_mutex_destroy(&ctx->batch_lock);
        pthread_mutex_destroy(&ctx->lock);
        free(ctx);
        close(fd);
        return rc;
    }

#if !LITENPU_BACKEND_MEM_EXT_USE_SECTION
    (void)litenpu_backend_mem_ext_register_explicit(
        &g_npu_dev_ops, &g_npu_dev_mem_ext_ops);
#endif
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
                if (ctx->bos[i].memory_kind == LITENPU_MEM_KIND_HOST_VISIBLE &&
                    ctx->bos[i].host_ptr != NULL &&
                    ctx->bos[i].mmap_len > 0u) {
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
    }
    if (ctx->mem_id_buckets != NULL) {
        free(ctx->mem_id_buckets);
        ctx->mem_id_buckets = NULL;
    }
    ctx->bo_bucket_cap = 0u;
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
    if (ctx->hw_info_valid && ctx->hw_info.onchip_per_core_bytes != 0ULL) {
        per_core_oc = ctx->hw_info.onchip_per_core_bytes;
    }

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
    if (ctx->hw_info_valid && ctx->hw_info.phys_addr_bits != 0u) {
        out->phys_addr_bits = (uint8_t)ctx->hw_info.phys_addr_bits;
    } else {
        out->phys_addr_bits = ctx->dev_info.phys_addr_bits
            ? ctx->dev_info.phys_addr_bits : (uint8_t)LITENPU_PHYS_ADDR_BITS;
    }
    out->cmdq_fifo_depth = (ctx->hw_info_valid && ctx->hw_info.cmdq_fifo_depth != 0u)
        ? (uint8_t)ctx->hw_info.cmdq_fifo_depth : 32u;
    out->max_ring_order  = (ctx->hw_info_valid && ctx->hw_info.max_ring_order != 0u)
        ? (uint8_t)ctx->hw_info.max_ring_order : (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->onchip_bytes    = per_core_oc;
    out->onchip_kb       = (uint32_t)(per_core_oc / 1024ULL);
    out->vram_bytes      = (ctx->hw_info_valid && ctx->hw_info.vram_bytes != 0ULL)
        ? ctx->hw_info.vram_bytes : ctx->dev_info.mem_total_bytes;
    out->dma_phys_offset = 0ULL;
    if (ctx->hw_info_valid) {
        out->info_flags   = ctx->hw_info.info_flags & (uint32_t)LITENPU_HW_INFO_FLAG_MASK;
        out->npu_clk_hz   = ctx->hw_info.npu_clk_hz;
        out->sys_clk_hz   = ctx->hw_info.sys_clk_hz;
        out->hw_config_id = ctx->hw_info.hw_config_id;
    }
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
    uint32_t *nmb;

    if (ctx->bo_bucket_cap != 0u &&
        ctx->bo_buckets != NULL &&
        ctx->mem_id_buckets != NULL &&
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
    nmb = (uint32_t *)calloc((size_t)new_cap, sizeof(*nmb));
    if (nmb == NULL) {
        free(nb);
        return LITENPU_ERR_NO_MEM;
    }
    if (ctx->bos != NULL) {
        for (i = 0u; i < ctx->bos_high; ++i) {
            npu_dev_bo_rec_t *rec = &ctx->bos[i];
            uint32_t b;
            uint32_t mb;
            if (!rec->in_use) {
                continue;
            }
            b = npu_dev_bo_hash(rec->handle) & (new_cap - 1u);
            rec->hash_next = nb[b];
            nb[b] = i + 1u;

            mb = npu_dev_bo_hash(rec->mem_id) & (new_cap - 1u);
            rec->mem_id_next = nmb[mb];
            nmb[mb] = i + 1u;
        }
    }
    if (ctx->bo_buckets != NULL) {
        free(ctx->bo_buckets);
    }
    if (ctx->mem_id_buckets != NULL) {
        free(ctx->mem_id_buckets);
    }
    ctx->bo_buckets     = nb;
    ctx->mem_id_buckets = nmb;
    ctx->bo_bucket_cap  = new_cap;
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

static bool npu_dev_bo_find_by_mem_id_locked(
    npu_dev_ctx_t *ctx,
    uint32_t       mem_id,
    uint32_t      *idx_out)
{
    uint32_t slot;
    uint32_t mb;

    if (mem_id == 0u || ctx->mem_id_buckets == NULL ||
        ctx->bo_bucket_cap == 0u || ctx->bos == NULL) {
        return false;
    }
    mb = npu_dev_bo_hash(mem_id) & (ctx->bo_bucket_cap - 1u);
    slot = ctx->mem_id_buckets[mb];
    while (slot != 0u) {
        uint32_t idx = slot - 1u;
        npu_dev_bo_rec_t *rec = &ctx->bos[idx];
        if (rec->in_use && rec->mem_id == mem_id) {
            if (idx_out != NULL) {
                *idx_out = idx;
            }
            return true;
        }
        slot = rec->mem_id_next;
    }
    return false;
}

static uint32_t npu_dev_alloc_mem_id_locked(npu_dev_ctx_t *ctx)
{
    uint32_t cand = ctx->next_mem_id;

    for (;;) {
        cand += 1u;
        if (cand == 0u) {
            cand = 1u;
        }
        if (!npu_dev_bo_find_by_mem_id_locked(ctx, cand, NULL)) {
            ctx->next_mem_id = cand;
            return cand;
        }
    }
}

static int npu_dev_track_bo_ex(
    npu_dev_ctx_t      *ctx,
    uint32_t            handle,
    void               *host_ptr,
    size_t              mmap_len,
    uint64_t            bo_size,
    litenpu_mem_kind_t  memory_kind,
    uint32_t            uapi_flags,
    uint32_t           *mem_id_out)
{
    uint32_t idx;
    uint32_t b;
    uint32_t mb;
    uint32_t mem_id;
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

    mem_id = npu_dev_alloc_mem_id_locked(ctx);

    rec = &ctx->bos[idx];
    rec->handle      = handle;
    rec->mem_id      = mem_id;
    rec->host_ptr    = host_ptr;
    rec->mmap_len    = mmap_len;
    rec->bo_size     = bo_size;
    rec->alloc_size  = LITENPU_PAD64(bo_size);
    rec->align       = (uint64_t)LITENPU_ALIGN_BYTES;
    rec->memory_kind = memory_kind;
    rec->uapi_flags  = uapi_flags;
    rec->in_use      = true;
    rec->free_next   = 0u;

    b = npu_dev_bo_hash(handle) & (ctx->bo_bucket_cap - 1u);
    rec->hash_next = ctx->bo_buckets[b];
    ctx->bo_buckets[b] = idx + 1u;

    mb = npu_dev_bo_hash(mem_id) & (ctx->bo_bucket_cap - 1u);
    rec->mem_id_next = ctx->mem_id_buckets[mb];
    ctx->mem_id_buckets[mb] = idx + 1u;

    ctx->bos_active += 1u;
    if (mem_id_out != NULL) {
        *mem_id_out = mem_id;
    }
    return LITENPU_OK;
}

static void npu_dev_unlink_bo_slot_locked(
    npu_dev_ctx_t    *ctx,
    uint32_t          idx,
    npu_dev_bo_rec_t *rec_out)
{
    npu_dev_bo_rec_t *rec = &ctx->bos[idx];
    uint32_t target_slot = idx + 1u;
    uint32_t mask = ctx->bo_bucket_cap - 1u;
    uint32_t b = npu_dev_bo_hash(rec->handle) & mask;
    uint32_t mb = npu_dev_bo_hash(rec->mem_id) & mask;
    uint32_t prev = 0u;
    uint32_t slot = ctx->bo_buckets[b];

    while (slot != 0u) {
        if (slot == target_slot) {
            if (prev == 0u) {
                ctx->bo_buckets[b] = rec->hash_next;
            } else {
                ctx->bos[prev - 1u].hash_next = rec->hash_next;
            }
            break;
        }
        prev = slot;
        slot = ctx->bos[slot - 1u].hash_next;
    }

    prev = 0u;
    slot = ctx->mem_id_buckets[mb];
    while (slot != 0u) {
        if (slot == target_slot) {
            if (prev == 0u) {
                ctx->mem_id_buckets[mb] = rec->mem_id_next;
            } else {
                ctx->bos[prev - 1u].mem_id_next = rec->mem_id_next;
            }
            break;
        }
        prev = slot;
        slot = ctx->bos[slot - 1u].mem_id_next;
    }

    if (rec_out != NULL) {
        *rec_out = *rec;
    }
    rec->in_use      = false;
    rec->handle      = 0u;
    rec->mem_id      = 0u;
    rec->host_ptr    = NULL;
    rec->mmap_len    = 0u;
    rec->bo_size     = 0ULL;
    rec->alloc_size  = 0ULL;
    rec->align       = 0ULL;
    rec->memory_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    rec->uapi_flags  = 0u;
    rec->hash_next   = 0u;
    rec->mem_id_next = 0u;
    rec->free_next   = ctx->bos_free_head;
    ctx->bos_free_head = target_slot;
    ctx->bos_active -= 1u;
}

static bool npu_dev_untrack_bo_locked(npu_dev_ctx_t *ctx, uint32_t handle,
                                      npu_dev_bo_rec_t *rec_out)
{
    uint32_t idx = 0u;

    if (!npu_dev_bo_find_locked(ctx, handle, &idx)) {
        return false;
    }
    npu_dev_unlink_bo_slot_locked(ctx, idx, rec_out);
    return true;
}

static bool npu_dev_untrack_bo_by_mem_id_locked(
    npu_dev_ctx_t    *ctx,
    uint32_t          mem_id,
    npu_dev_bo_rec_t *rec_out)
{
    uint32_t idx = 0u;

    if (!npu_dev_bo_find_by_mem_id_locked(ctx, mem_id, &idx)) {
        return false;
    }
    npu_dev_unlink_bo_slot_locked(ctx, idx, rec_out);
    return true;
}

static bool npu_dev_lookup_bo_info_locked(
    npu_dev_ctx_t      *ctx,
    uint32_t            handle,
    uint64_t           *size_out,
    litenpu_mem_kind_t *kind_out)
{
    uint32_t idx;

    ctx->bo_lookup_calls++;
    if (!npu_dev_bo_find_locked(ctx, handle, &idx)) {
        return false;
    }
    if (size_out != NULL) {
        *size_out = ctx->bos[idx].bo_size;
    }
    if (kind_out != NULL) {
        *kind_out = ctx->bos[idx].memory_kind;
    }
    return true;
}

static bool npu_dev_lookup_bo_size_locked(
    npu_dev_ctx_t *ctx,
    uint32_t       handle,
    uint64_t      *size_out)
{
    return npu_dev_lookup_bo_info_locked(ctx, handle, size_out, NULL);
}

static int npu_dev_bo_query_ioc(
    npu_dev_ctx_t           *ctx,
    uint32_t                 bo_handle,
    struct npu_ioc_bo_query *out)
{
    struct npu_ioc_bo_query q;

    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    memset(out, 0, sizeof(*out));
    if (bo_handle == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (uint32_t)sizeof(q);
    q.bo_handle   = bo_handle;
    q.flags       = 0u;
    q.reserved[0] = 0u;
    q.reserved[1] = 0u;
    if (ioctl(ctx->fd, NPU_IOC_BO_QUERY, &q) != 0) {
        return npu_dev_bo_errno_to_litenpu(errno);
    }
    if (q.abi_version != NPU_UAPI_ABI_VERSION ||
        q.struct_size != (uint32_t)sizeof(q) ||
        q.bo_handle != bo_handle ||
        q.reserved[0] != 0u ||
        q.reserved[1] != 0u) {
        return LITENPU_ERR_BAD_ABI;
    }
    *out = q;
    return LITENPU_OK;
}

static int npu_dev_alloc_bo_internal(
    npu_dev_ctx_t      *ctx,
    uint64_t            size,
    uint64_t            align,
    uint32_t            usage,
    uint32_t            pub_flags,
    litenpu_mem_kind_t *kind_out,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out,
    void              **mem_handle_out)
{
    struct npu_ioc_bo_create create_ioc;
    struct npu_ioc_bo_map map_ioc;
    struct npu_ioc_bo_destroy destroy_ioc;
    uint32_t uapi_flags = 0u;
    uint32_t space_hint = 0u;
    uint32_t mem_id = 0u;
    litenpu_mem_kind_t kind;
    void *mapped = NULL;
    size_t mmap_len = 0u;
    int rc;

    if (size == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size > NPU_DEV_TOKEN_OFFSET_MASK) {
        return LITENPU_ERR_BOUNDS;
    }
    if (align != 0ULL && (align & (align - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }

    rc = npu_dev_map_usage_to_space_hint(usage, &space_hint);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = npu_dev_map_bo_flags(pub_flags, &uapi_flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    kind = (uapi_flags == (uint32_t)NPU_BO_FLAG_DEVICE_ONLY)
               ? LITENPU_MEM_KIND_DEVICE_ONLY
               : LITENPU_MEM_KIND_HOST_VISIBLE;

    memset(&create_ioc, 0, sizeof(create_ioc));
    create_ioc.size       = size;
    create_ioc.align      = align;
    create_ioc.flags      = uapi_flags;
    create_ioc.space_hint = space_hint;
    if (ioctl(ctx->fd, NPU_IOC_BO_CREATE, &create_ioc) != 0) {
        return npu_dev_bo_errno_to_litenpu(errno);
    }
    if (create_ioc.handle == 0u) {
        return LITENPU_ERR_BAD_ABI;
    }

    /*
     * ADR-0016 §3 / ADR-0017 §3: `DEVICE_ONLY` BOs MUST NEVER call `NPU_IOC_BO_MAP`
     * or `mmap()`; `host_ptr_out` stays `NULL` as a normal resident-BO state.
     */
    if (kind == LITENPU_MEM_KIND_HOST_VISIBLE) {
        memset(&map_ioc, 0, sizeof(map_ioc));
        map_ioc.handle = create_ioc.handle;
        if (ioctl(ctx->fd, NPU_IOC_BO_MAP, &map_ioc) != 0) {
            rc = npu_dev_bo_errno_to_litenpu(errno);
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
            rc = npu_dev_bo_errno_to_litenpu(errno);
            memset(&destroy_ioc, 0, sizeof(destroy_ioc));
            destroy_ioc.handle = create_ioc.handle;
            (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
            return rc;
        }
        mmap_len = (size_t)map_ioc.size;
    }

    pthread_mutex_lock(&ctx->lock);
    rc = npu_dev_track_bo_ex(
        ctx, create_ioc.handle, mapped, mmap_len, size, kind, uapi_flags, &mem_id);
    pthread_mutex_unlock(&ctx->lock);
    if (rc != LITENPU_OK) {
        if (mapped != NULL && mmap_len > 0u) {
            (void)munmap(mapped, mmap_len);
        }
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = create_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    if (kind_out != NULL) {
        *kind_out = kind;
    }
    *dev_addr_out = npu_dev_encode_token(create_ioc.handle, 0ULL);
    *host_ptr_out = mapped;
    if (mem_handle_out != NULL) {
        *mem_handle_out = (void *)(uintptr_t)mem_id;
    }
    return LITENPU_OK;
}

static int npu_dev_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)bctx;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_addr_out = LITENPU_DEV_ADDR_INVALID;
    *host_ptr_out = NULL;

    return npu_dev_alloc_bo_internal(
        ctx, size, align, 0u, 0u, NULL, dev_addr_out, host_ptr_out, NULL);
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
    bool tracked = false;
    npu_dev_bo_rec_t rec;

    (void)size;
    if (ctx == NULL || handle == 0u) {
        return;
    }

    memset(&rec, 0, sizeof(rec));
    pthread_mutex_lock(&ctx->lock);
    tracked = npu_dev_untrack_bo_locked(ctx, handle, &rec);
    pthread_mutex_unlock(&ctx->lock);

    if (tracked) {
        if (rec.memory_kind == LITENPU_MEM_KIND_HOST_VISIBLE) {
            unmap_ptr = rec.host_ptr;
            unmap_len = rec.mmap_len;
        } else {
            unmap_ptr = NULL;
            unmap_len = 0u;
        }
    }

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
    litenpu_mem_kind_t bo_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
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
    known_bo = npu_dev_lookup_bo_info_locked(ctx, handle, &bo_size, &bo_kind);
    pthread_mutex_unlock(&ctx->lock);
    if (!known_bo) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /* ADR-0016 §3 / ADR-0017 §3: syncing a DEVICE_ONLY BO is unsupported (never a no-op). */
    if (bo_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!lp_reloc_binding_range_fits(off, size, bo_size)) {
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

/* Versioned Backend Memory Extension (`litenpu_backend_mem_ext_ops_t`, ADR-0016/0017) ---------- */

static int npu_dev_get_alloc_caps(
    void                    *backend_ctx,
    litenpu_bo_alloc_caps_t *caps_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;
    uint32_t is_local;
    uint64_t max_alloc;
    uint32_t caps_bits;
    uint32_t import_flags;
    uint32_t userptr_align;

    if (ctx == NULL || caps_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    pthread_mutex_lock(&ctx->lock);
    is_local  = (ctx->dev_info.mem_is_device_local != 0u) ? 1u : 0u;
    max_alloc = (ctx->hw_info_valid && ctx->hw_info.vram_bytes != 0ULL)
        ? ctx->hw_info.vram_bytes : ctx->dev_info.mem_total_bytes;
    pthread_mutex_unlock(&ctx->lock);

    /*
     * Advertise `LITENPU_BO_CAP_IMPORT_USERPTR` ONLY on shared-memory platforms
     * (`mem_is_device_local == 0`). Discrete PCIe VRAM (`mem_is_device_local == 1`)
     * keeps `IMPORT_USERPTR` clear with `supported_import_flags = 0` and
     * `userptr_align_bytes = 0`.
     */
    caps_bits = (uint32_t)(LITENPU_BO_CAP_HOST_VISIBLE |
                           LITENPU_BO_CAP_DEVICE_ONLY |
                           LITENPU_BO_CAP_SUBVIEW |
                           LITENPU_BO_CAP_BO_RW |
                           LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO);
    if (is_local == 0u) {
        caps_bits    |= (uint32_t)LITENPU_BO_CAP_IMPORT_USERPTR;
        import_flags  = (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE;
        userptr_align = (uint32_t)LITENPU_ALIGN_BYTES;
    } else {
        import_flags  = 0u;
        userptr_align = 0u;
    }

    memset(caps_out, 0, sizeof(*caps_out));
    caps_out->abi_version            = (uint32_t)LITENPU_BO_ALLOC_CAPS_ABI_VERSION;
    caps_out->struct_size            = (uint32_t)sizeof(litenpu_bo_alloc_caps_t);
    caps_out->caps                   = caps_bits;
    caps_out->supported_alloc_flags  = (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY;
    caps_out->supported_import_flags = import_flags;
    caps_out->min_align_bytes        = (uint32_t)LITENPU_ALIGN_BYTES;
    caps_out->userptr_align_bytes    = userptr_align;
    caps_out->mem_is_device_local    = is_local;
    caps_out->max_alloc_bytes        = max_alloc;
    return LITENPU_OK;
}

static int npu_dev_mem_alloc_ex(
    void               *backend_ctx,
    uint64_t            size,
    uint64_t            align,
    uint32_t            usage,
    uint32_t            flags,
    litenpu_mem_kind_t *kind_out,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out,
    void              **mem_handle_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;

    if (ctx == NULL || kind_out == NULL || dev_addr_out == NULL ||
        host_ptr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *kind_out       = LITENPU_MEM_KIND_HOST_VISIBLE;
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *host_ptr_out   = NULL;
    *mem_handle_out = NULL;

    return npu_dev_alloc_bo_internal(
        ctx, size, align, usage, flags, kind_out, dev_addr_out, host_ptr_out, mem_handle_out);
}

static void npu_dev_mem_free_ex(
    void               *backend_ctx,
    void               *mem_handle,
    litenpu_mem_kind_t  kind)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;
    uintptr_t raw_id;
    npu_dev_bo_rec_t rec;
    struct npu_ioc_bo_destroy d;
    bool found;

    (void)kind;
    if (ctx == NULL || mem_handle == NULL) {
        return;
    }
    raw_id = (uintptr_t)mem_handle;
    if (raw_id == 0u || raw_id > (uintptr_t)UINT32_MAX) {
        return;
    }

    memset(&rec, 0, sizeof(rec));
    pthread_mutex_lock(&ctx->lock);
    found = npu_dev_untrack_bo_by_mem_id_locked(ctx, (uint32_t)raw_id, &rec);
    pthread_mutex_unlock(&ctx->lock);
    if (!found) {
        return;
    }

    if (rec.memory_kind == LITENPU_MEM_KIND_HOST_VISIBLE &&
        rec.host_ptr != NULL &&
        rec.mmap_len > 0u) {
        (void)munmap(rec.host_ptr, rec.mmap_len);
    }
    memset(&d, 0, sizeof(d));
    d.handle = rec.handle;
    (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &d);
}

static int npu_dev_mem_rw_common(
    npu_dev_ctx_t *ctx,
    void          *mem_handle,
    uint64_t       bo_offset,
    uint64_t       host_addr,
    uint64_t       size_bytes,
    bool           is_write)
{
    uintptr_t raw_id;
    uintptr_t u_base;
    size_t u_size;
    uint32_t idx = 0u;
    uint32_t bo_handle = 0u;
    uint64_t bo_size = 0ULL;
    litenpu_mem_kind_t bo_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    bool found;
    struct npu_ioc_bo_rw rw_ioc;
    unsigned long req;

    if (ctx == NULL || mem_handle == NULL || host_addr == 0ULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }
    u_base = (uintptr_t)host_addr;
    u_size = (size_t)size_bytes;
    if ((uint64_t)u_base != host_addr || (u_base + u_size) < u_base) {
        return LITENPU_ERR_BOUNDS;
    }
    if (bo_offset > (UINT64_MAX - size_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }

    raw_id = (uintptr_t)mem_handle;
    if (raw_id == 0u || raw_id > (uintptr_t)UINT32_MAX) {
        return LITENPU_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&ctx->lock);
    found = npu_dev_bo_find_by_mem_id_locked(ctx, (uint32_t)raw_id, &idx);
    if (found) {
        bo_handle = ctx->bos[idx].handle;
        bo_size   = ctx->bos[idx].bo_size;
        bo_kind   = ctx->bos[idx].memory_kind;
    }
    pthread_mutex_unlock(&ctx->lock);
    if (!found) {
        return LITENPU_ERR_NOT_FOUND;
    }
    if (bo_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (bo_offset > bo_size || size_bytes > (bo_size - bo_offset)) {
        return LITENPU_ERR_BOUNDS;
    }

    memset(&rw_ioc, 0, sizeof(rw_ioc));
    rw_ioc.abi_version = NPU_UAPI_ABI_VERSION;
    rw_ioc.struct_size = (uint32_t)sizeof(rw_ioc);
    rw_ioc.bo_handle   = bo_handle;
    rw_ioc.flags       = 0u;
    rw_ioc.bo_offset   = bo_offset;
    rw_ioc.user_ptr    = host_addr;
    rw_ioc.size        = size_bytes;
    rw_ioc.reserved[0] = 0u;
    rw_ioc.reserved[1] = 0u;

    req = is_write ? (unsigned long)NPU_IOC_BO_WRITE : (unsigned long)NPU_IOC_BO_READ;
    if (ioctl(ctx->fd, req, &rw_ioc) != 0) {
        return npu_dev_bo_errno_to_litenpu(errno);
    }
    return LITENPU_OK;
}

static int npu_dev_mem_write(
    void       *backend_ctx,
    void       *mem_handle,
    uint64_t    dst_offset,
    const void *src_host,
    uint64_t    size_bytes)
{
    return npu_dev_mem_rw_common(
        (npu_dev_ctx_t *)backend_ctx,
        mem_handle,
        dst_offset,
        (uint64_t)(uintptr_t)src_host,
        size_bytes,
        true);
}

static int npu_dev_mem_read(
    void     *backend_ctx,
    void     *mem_handle,
    uint64_t  src_offset,
    void     *dst_host,
    uint64_t  size_bytes)
{
    return npu_dev_mem_rw_common(
        (npu_dev_ctx_t *)backend_ctx,
        mem_handle,
        src_offset,
        (uint64_t)(uintptr_t)dst_host,
        size_bytes,
        false);
}

static int npu_dev_mem_import_userptr(
    void               *backend_ctx,
    uint32_t            usage,
    void               *host_ptr,
    uint64_t            size_bytes,
    uint32_t            flags,
    litenpu_dev_addr_t *dev_addr_out,
    void              **mem_handle_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;
    struct npu_ioc_bo_import_userptr imp_ioc;
    struct npu_ioc_bo_query q_ioc;
    struct npu_ioc_bo_destroy destroy_ioc;
    uint32_t uapi_flags = 0u;
    uint32_t space_hint = 0u;
    uint32_t mem_id = 0u;
    uint8_t is_local;
    uintptr_t u_base;
    size_t u_size;
    int rc;

    if (ctx == NULL || host_ptr == NULL || dev_addr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *mem_handle_out = NULL;

    rc = npu_dev_map_import_flags(flags, &uapi_flags);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = npu_dev_map_usage_to_space_hint(usage, &space_hint);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes > NPU_DEV_TOKEN_OFFSET_MASK || size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }
    u_base = (uintptr_t)host_ptr;
    u_size = (size_t)size_bytes;
    if ((u_base & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if ((u_base + u_size) < u_base) {
        return LITENPU_ERR_BOUNDS;
    }

    pthread_mutex_lock(&ctx->lock);
    is_local = ctx->dev_info.mem_is_device_local;
    pthread_mutex_unlock(&ctx->lock);
    if (is_local != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    memset(&imp_ioc, 0, sizeof(imp_ioc));
    imp_ioc.abi_version = NPU_UAPI_ABI_VERSION;
    imp_ioc.struct_size = (uint32_t)sizeof(imp_ioc);
    imp_ioc.user_ptr    = (uint64_t)u_base;
    imp_ioc.size        = size_bytes;
    imp_ioc.usage       = space_hint;
    imp_ioc.flags       = uapi_flags;
    imp_ioc.bo_handle   = 0u;
    imp_ioc.reserved    = 0u;
    if (ioctl(ctx->fd, NPU_IOC_BO_IMPORT_USERPTR, &imp_ioc) != 0) {
        return npu_dev_bo_errno_to_litenpu(errno);
    }
    if (imp_ioc.bo_handle == 0u || imp_ioc.reserved != 0u) {
        return LITENPU_ERR_BAD_ABI;
    }

    memset(&q_ioc, 0, sizeof(q_ioc));
    rc = npu_dev_bo_query_ioc(ctx, imp_ioc.bo_handle, &q_ioc);
    if (rc != LITENPU_OK) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.bo_handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }
    if (q_ioc.size < size_bytes ||
        q_ioc.size > NPU_DEV_TOKEN_OFFSET_MASK ||
        q_ioc.memory_kind != NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
        q_ioc.can_mmap != 0u) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.bo_handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return LITENPU_ERR_BAD_ABI;
    }

    pthread_mutex_lock(&ctx->lock);
    rc = npu_dev_track_bo_ex(
        ctx,
        imp_ioc.bo_handle,
        NULL,
        0u,
        q_ioc.size,
        LITENPU_MEM_KIND_IMPORTED_USERPTR,
        q_ioc.flags,
        &mem_id);
    pthread_mutex_unlock(&ctx->lock);
    if (rc != LITENPU_OK) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.bo_handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    *dev_addr_out   = npu_dev_encode_token(imp_ioc.bo_handle, 0ULL);
    *mem_handle_out = (void *)(uintptr_t)mem_id;
    return LITENPU_OK;
}

static int npu_dev_mem_import_dmabuf(
    void               *backend_ctx,
    int                 fd,
    uint32_t            flags,
    uint64_t           *size_out,
    litenpu_dev_addr_t *dev_addr_out,
    void              **mem_handle_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;
    struct npu_ioc_bo_dmabuf imp_ioc;
    struct npu_ioc_bo_query q_ioc;
    struct npu_ioc_bo_destroy destroy_ioc;
    uint32_t mem_id = 0u;
    uint32_t rec_idx = 0u;
    uint8_t is_local;
    int rc;

    if (ctx == NULL || size_out == NULL || dev_addr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *size_out       = 0ULL;
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *mem_handle_out = NULL;

    if (fd < 0 || flags != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&ctx->lock);
    is_local = ctx->dev_info.mem_is_device_local;
    pthread_mutex_unlock(&ctx->lock);
    if (is_local != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    memset(&imp_ioc, 0, sizeof(imp_ioc));
    imp_ioc.handle    = 0u;
    imp_ioc.dmabuf_fd = (int32_t)fd;
    imp_ioc.flags     = 0u;
    imp_ioc.reserved  = 0u;
    if (ioctl(ctx->fd, NPU_IOC_BO_IMPORT_DMABUF, &imp_ioc) != 0) {
        int err = errno;
        if (err == EBADF) {
            return LITENPU_ERR_INVALID_ARG;
        }
        return npu_dev_bo_errno_to_litenpu(err);
    }
    if (imp_ioc.handle == 0u || imp_ioc.reserved != 0u) {
        return LITENPU_ERR_BAD_ABI;
    }

    /*
     * ADR-0019: Mandatory `NPU_IOC_BO_QUERY` (`0x18`) after `0x14` import to
     * populate authoritative size, alloc_size, align, flags, and memory_kind.
     * Imported DMA-BUF BOs NEVER call `NPU_IOC_BO_MAP` or `mmap()`.
     */
    memset(&q_ioc, 0, sizeof(q_ioc));
    rc = npu_dev_bo_query_ioc(ctx, imp_ioc.handle, &q_ioc);
    if (rc != LITENPU_OK) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }
    if (q_ioc.size == 0ULL ||
        q_ioc.size > NPU_DEV_TOKEN_OFFSET_MASK ||
        q_ioc.alloc_size < q_ioc.size ||
        q_ioc.alloc_size > NPU_DEV_TOKEN_OFFSET_MASK ||
        (q_ioc.alloc_size & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        q_ioc.align < (uint64_t)LITENPU_ALIGN_BYTES ||
        (q_ioc.align & (q_ioc.align - 1ULL)) != 0ULL ||
        q_ioc.memory_kind != NPU_BO_MEM_KIND_IMPORTED_DMABUF ||
        q_ioc.can_mmap != 0u ||
        q_ioc.can_sync == 0u) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return LITENPU_ERR_BAD_ABI;
    }

    pthread_mutex_lock(&ctx->lock);
    rc = npu_dev_track_bo_ex(
        ctx,
        imp_ioc.handle,
        NULL,
        0u,
        q_ioc.size,
        LITENPU_MEM_KIND_IMPORTED_DMABUF,
        q_ioc.flags,
        &mem_id);
    if (rc == LITENPU_OK && npu_dev_bo_find_by_mem_id_locked(ctx, mem_id, &rec_idx)) {
        ctx->bos[rec_idx].alloc_size = q_ioc.alloc_size;
        ctx->bos[rec_idx].align      = q_ioc.align;
    }
    pthread_mutex_unlock(&ctx->lock);
    if (rc != LITENPU_OK) {
        memset(&destroy_ioc, 0, sizeof(destroy_ioc));
        destroy_ioc.handle = imp_ioc.handle;
        (void)ioctl(ctx->fd, NPU_IOC_BO_DESTROY, &destroy_ioc);
        return rc;
    }

    *size_out       = q_ioc.size;
    *dev_addr_out   = npu_dev_encode_token(imp_ioc.handle, 0ULL);
    *mem_handle_out = (void *)(uintptr_t)mem_id;
    return LITENPU_OK;
}

static int npu_dev_mem_export_dmabuf(
    void     *backend_ctx,
    void     *mem_handle,
    uint32_t  flags,
    int      *fd_out)
{
    npu_dev_ctx_t *ctx = (npu_dev_ctx_t *)backend_ctx;
    struct npu_ioc_bo_dmabuf exp_ioc;
    uintptr_t raw_id;
    uint32_t idx = 0u;
    uint32_t bo_handle = 0u;
    litenpu_mem_kind_t bo_kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    uint8_t is_local;
    bool found;

    if (ctx == NULL || mem_handle == NULL || fd_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *fd_out = -1;

    if (flags != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    raw_id = (uintptr_t)mem_handle;
    if (raw_id == 0u || raw_id > (uintptr_t)UINT32_MAX) {
        return LITENPU_ERR_NOT_FOUND;
    }

    pthread_mutex_lock(&ctx->lock);
    is_local = ctx->dev_info.mem_is_device_local;
    found = npu_dev_bo_find_by_mem_id_locked(ctx, (uint32_t)raw_id, &idx);
    if (found) {
        bo_handle = ctx->bos[idx].handle;
        bo_kind   = ctx->bos[idx].memory_kind;
    }
    pthread_mutex_unlock(&ctx->lock);

    if (is_local != 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (!found) {
        return LITENPU_ERR_NOT_FOUND;
    }
    if (bo_kind != LITENPU_MEM_KIND_HOST_VISIBLE) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    memset(&exp_ioc, 0, sizeof(exp_ioc));
    exp_ioc.handle    = bo_handle;
    exp_ioc.dmabuf_fd = -1;
    exp_ioc.flags     = 0u;
    exp_ioc.reserved  = 0u;
    if (ioctl(ctx->fd, NPU_IOC_BO_EXPORT_DMABUF, &exp_ioc) != 0) {
        return npu_dev_bo_errno_to_litenpu(errno);
    }
    if (exp_ioc.dmabuf_fd < 0 || exp_ioc.reserved != 0u) {
        if (exp_ioc.dmabuf_fd >= 0) {
            (void)close((int)exp_ioc.dmabuf_fd);
        }
        return LITENPU_ERR_BAD_ABI;
    }
    *fd_out = (int)exp_ioc.dmabuf_fd;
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
    npu_dev_refresh_sync_caps_locked(ctx);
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
    uint32_t nbytes;

    if (ctx == NULL || cg == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = 0u;
    if (cg->descs == NULL || cg->num_descs == 0u ||
        cg->num_descs > NPU_UAPI_MAX_DESCS ||
        cg->num_uapi_relocs > NPU_UAPI_MAX_RELOCS ||
        (cg->num_uapi_relocs > 0u && cg->uapi_relocs == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    /*
     * The kernel backend forwards canonical UAPI `npu_graph_reloc_v2`-layout
     * relocations and descriptors verbatim; the legacy runtime scheduler
     * fixup dialect is never translated here. The kernel independently
     * validates every descriptor and relocation.
     */
    if (cg->num_relocs > 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    nbytes = cg->num_descs * (uint32_t)LP_HWD_BYTES;
    if (cg->num_uapi_relocs > 0u &&
        lp_reloc_binding_validate_reloc_table(
            cg->uapi_relocs, cg->num_uapi_relocs, cg->num_descs,
            (const uint8_t *)(const void *)cg->descs, nbytes,
            LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
            LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD,
            NULL) != LP_RELOC_BINDING_OK) {
        return LITENPU_ERR_INVALID_ARG;
    }

    memset(&ioc, 0, sizeof(ioc));
    ioc.descs_ptr         = (uint64_t)(uintptr_t)cg->descs;
    ioc.relocs_ptr        = (cg->num_uapi_relocs > 0u)
        ? (uint64_t)(uintptr_t)cg->uapi_relocs : 0ULL;
    ioc.num_descs         = cg->num_descs;
    ioc.num_relocs        = cg->num_uapi_relocs;
    ioc.required_features = cg->required_features;
    ioc.flags             = 0u;
    ioc.abi_version       = NPU_UAPI_ABI_VERSION;
    ioc.struct_size       = (uint32_t)sizeof(ioc);
    ioc.reserved0         = 0u;
    ioc.reserved1         = 0u;
    if (ioctl(ctx->fd, NPU_IOC_GRAPH_CREATE_V2, &ioc) != 0) {
        return npu_dev_errno_to_litenpu(errno);
    }
    *handle_out = ioc.graph_handle;
    return LITENPU_OK;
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
        if (lp_reloc_binding_bounds_check(off, bo_size, 0ULL, 0ULL) !=
            LP_RELOC_BINDING_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return (uint32_t)LITENPU_ERR_BOUNDS;
        }

        if (count >= NPU_UAPI_MAX_BINDINGS) {
            pthread_mutex_unlock(&ctx->lock);
            return (uint32_t)LITENPU_ERR_INVALID_ARG;
        }
        memset(&out_binds[count], 0, sizeof(out_binds[count]));
        out_binds[count].space_id  = sp;
        out_binds[count].bo_handle = handle;
        out_binds[count].offset    = off;
        /* Kernel derives READ/WRITE/NO_SYNC from validated descriptor access;
         * userspace forwards BO identity/offset only (no flag synthesis). */
        out_binds[count].flags     = 0u;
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

static const litenpu_backend_mem_ext_ops_t g_npu_dev_mem_ext_ops = {
    (uint32_t)LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    (uint32_t)LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    (uint32_t)(LITENPU_BO_CAP_HOST_VISIBLE |
               LITENPU_BO_CAP_DEVICE_ONLY |
               LITENPU_BO_CAP_SUBVIEW |
               LITENPU_BO_CAP_BO_RW |
               LITENPU_BO_CAP_IMPORT_USERPTR |
               LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO),
    0u,
    npu_dev_get_alloc_caps,
    npu_dev_mem_alloc_ex,
    npu_dev_mem_free_ex,
    npu_dev_mem_write,
    npu_dev_mem_read,
    npu_dev_mem_import_userptr,
    npu_dev_mem_import_dmabuf,
    npu_dev_mem_export_dmabuf
};

const litenpu_backend_mem_ext_ops_t *litenpu_backend_npu_dev_mem_ext_ops(void);

const litenpu_backend_ops_t *litenpu_backend_npu_dev_ops(void)
{
#if !LITENPU_BACKEND_MEM_EXT_USE_SECTION
    (void)litenpu_backend_mem_ext_register_explicit(
        &g_npu_dev_ops, &g_npu_dev_mem_ext_ops);
#endif
    return &g_npu_dev_ops;
}

const litenpu_backend_mem_ext_ops_t *litenpu_backend_npu_dev_mem_ext_ops(void)
{
    return &g_npu_dev_mem_ext_ops;
}

const litenpu_kernel_backend_ops_t *litenpu_npu_dev_match_kernel_ops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_npu_dev_ops) ? &g_npu_dev_kernel_ops : NULL;
}

LITENPU_REGISTER_BACKEND_MEM_EXT(
    g_litenpu_npu_dev_mem_ext_registration,
    &g_npu_dev_ops,
    &g_npu_dev_mem_ext_ops);

static const litenpu_backend_sync_caps_registration_t g_litenpu_npu_dev_sync_caps_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_CAPS_SECTION) = {
        &g_npu_dev_ops,
        (uint32_t)LITENPU_SYNC_CAP_DYNAMIC_QUERY
    };

static const litenpu_backend_sync_query_registration_t g_litenpu_npu_dev_sync_query_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_QUERY_SECTION) = {
        &g_npu_dev_ops,
        npu_dev_query_sync_caps
    };

static const litenpu_backend_registration_t g_litenpu_npu_dev_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "npu",
        litenpu_backend_npu_dev_ops,
        litenpu_npu_dev_match_kernel_ops
    };
