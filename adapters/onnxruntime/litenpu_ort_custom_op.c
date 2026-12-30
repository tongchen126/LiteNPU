/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime CustomOp plugin (`com.litenpu::LiteNPUSubgraph`) executing
 * compiled `.pkg.bin` subgraphs through the public `litenpu.h` API only:
 * one immutable shared `litenpu_model_t` plus a pool of `litenpu_context_t`
 * request contexts (one context per active infer request/thread).
 */

#include "litenpu_ort_custom_op.h"
#include "litenpu_ort_shared_core.h"
#include "litenpu_ort_simd.h"
#include "../common/litenpu_adapter_io.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define LITENPU_ORT_STACK_IO           16u
#define LITENPU_ORT_ERR_CAP            256u
/* LITENPU_ORT_MAX_SHARDS, LITENPU_ORT_MAX_BATCH_ITEMS, LITENPU_ORT_OUT_MAP_*,
 * LITENPU_ORT_MAX_IDLE_SLOTS, and LITENPU_ORT_*_M_TIERS are defined in `litenpu_ort_custom_op.h`. */

/* Frozen G-04 wrapper fusion attribute contract constants (A4.1b, default-off). */
#define LITENPU_ORT_WF_VERSION            1
#define LITENPU_ORT_WF_CAST_MIXED        -1
#define LITENPU_ORT_WF_CAST_NONE          0
#define LITENPU_ORT_WF_CAST_FLOAT16      10
#define LITENPU_ORT_WF_NORM_NONE          0
#define LITENPU_ORT_WF_NORM_ABSMAX_UNIT   1
#define LITENPU_ORT_WF_DENORM_NONE        0
#define LITENPU_ORT_WF_DENORM_ALPHA_MUL   1
#define LITENPU_ORT_WF_BIAS_NONE          0
#define LITENPU_ORT_WF_BIAS_BEFORE_F32    1
#define LITENPU_ORT_WF_BIAS_AFTER_NATIVE  2

#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_ORT_TLS __thread
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define LITENPU_ORT_TLS _Thread_local
#else
#define LITENPU_ORT_TLS
#endif

/* Per-thread snapshot returned by litenpu_ort_custom_op_last_error (no allocation). */
static LITENPU_ORT_TLS char g_ort_last_error_snapshot[LITENPU_ORT_ERR_CAP];

typedef struct litenpu_ort_out_shape {
    int64_t dims[4];
    uint8_t ndim;
} litenpu_ort_out_shape_t;

typedef struct ort_dev_entry {
    char                  uri[256];
    litenpu_device_t     *dev;
    uint32_t              refcount;
    struct ort_dev_entry *next;
} ort_dev_entry_t;

/*
 * Thread-safe refcounted read-only package backing (`mmap` for file-backed `.pkg.bin`
 * with `mcfg.copy_pkg_blob = false`, or owned heap buffer fallback).
 *
 * Shared-weight borrower models retain a reference to their donor's `ort_pkg_mmap_t`
 * so `donor->loaded.constants_raw` remains valid across `rt_bytes_equal` and across
 * arbitrary donor/borrower destruction orders without UAF or `mmap`/FD leaks.
 */
typedef struct ort_pkg_mmap {
    const uint8_t *data;
    size_t         size;
    bool           is_mmap;
    uint32_t       refcount;
} ort_pkg_mmap_t;

typedef struct ort_tier_entry {
    uint32_t           rows;
    char              *open_path;
    litenpu_model_t   *model;
    ort_pkg_mmap_t    *pkg_mmap;
    ort_pkg_mmap_t    *donor_mmap;
    litenpu_io_info_t *in_infos;
    litenpu_io_info_t *out_infos;
    uint64_t           model_bo_bytes;
    bool               loaded;
    bool               verify_epc_hash;
    uint64_t           expected_pkg_bytes;
    uint32_t           expected_pkg_crc32;
    bool               has_expected_sha256;
    uint8_t            expected_pkg_sha256[32];
} ort_tier_entry_t;

typedef struct ort_shard_out_binding {
    uint32_t node_out_idx;
    int32_t  map_mode;
    int32_t  axis;
    int64_t  slice_offset;
    int64_t  slice_extent;
} ort_shard_out_binding_t;

typedef struct ort_shard_desc {
    litenpu_model_t         *model;
    ort_pkg_mmap_t          *model_mmap;
    uint64_t                 base_model_bo_bytes;
    uint32_t                 num_inputs;
    uint32_t                 num_outputs;
    litenpu_io_info_t       *in_infos;
    litenpu_io_info_t       *out_infos;
    uint32_t                *in_node_indices;
    ort_shard_out_binding_t *out_bindings;
    ort_tier_entry_t         tiers[LITENPU_ORT_MAX_PREFILL_TIERS];
} ort_shard_desc_t;

typedef struct ort_wf_out_bias {
    int32_t   order;
    size_t    len;
    float    *f32_data;
    uint16_t *f16_data;
} ort_wf_out_bias_t;

typedef struct ort_wrapper_fusion_cfg {
    bool               enabled;
    int32_t            in_cast;
    int32_t            in_norm_mode;
    float              in_norm_eps;
    bool               has_in_scale;
    float              in_scale;
    float             *in_bias_f32;
    size_t             in_bias_len;
    int32_t            out_denorm_mode;
    bool               has_out_scales;
    float             *out_scales;
    int32_t           *out_casts;
    ort_wf_out_bias_t *out_biases;
    uint32_t           num_outputs;
    bool               needs_in_transform;
} ort_wrapper_fusion_cfg_t;

typedef struct litenpu_ort_ctx_slot {
    litenpu_context_t        *ctx;
    litenpu_context_t        *tier_ctxs[LITENPU_ORT_MAX_PREFILL_TIERS];
    litenpu_context_t        *shard_ctxs[LITENPU_ORT_MAX_SHARDS];
    litenpu_context_t        *shard_tier_ctxs[LITENPU_ORT_MAX_PREFILL_TIERS][LITENPU_ORT_MAX_SHARDS];
    uint32_t                  core_base;
    litenpu_tensor_view_t    *in_views;
    litenpu_tensor_view_t    *out_views;
    uint8_t                  *tail_in_buf;
    size_t                    tail_in_cap;
    uint8_t                  *tail_out_buf;
    size_t                    tail_out_cap;
    uint8_t                  *shard_scratch_buf;
    size_t                    shard_scratch_cap;
    litenpu_bo_t             *shard_shared_in_bo;
    uint64_t                  shard_shared_in_bo_cap;
    litenpu_device_t         *shard_shared_in_bo_dev;
    uint8_t                  *shard_shared_q_buf;
    size_t                    shard_shared_q_cap;
    uint8_t                  *q_in_buf;
    size_t                    q_in_cap;
    uint8_t                  *q_out_buf;
    size_t                    q_out_cap;
    float                    *wf_in_f32;
    size_t                    wf_in_f32_cap;
    float                    *wf_alpha_f32;
    size_t                    wf_alpha_f32_cap;
    float                    *wf_out_f32;
    size_t                    wf_out_f32_cap;
    bool                      in_use;
    struct litenpu_ort_ctx_slot *next;
    struct litenpu_ort_ctx_slot *prev;
    struct litenpu_ort_ctx_slot *next_free;
} litenpu_ort_ctx_slot_t;

struct litenpu_ort_kernel {
    const OrtApi              *ort_api;
    ort_dev_entry_t           *dev_entry;
    litenpu_device_t          *dev;
    litenpu_model_t           *model;
    ort_pkg_mmap_t            *model_mmap;
    ort_pkg_mmap_t            *donor_mmap;
    uint64_t                   base_model_bo_bytes;
    litenpu_fallback_policy_t  fallback_policy;
    uint32_t                   timeout_ms;
    bool                       enable_hw_baking;
    uint32_t                   num_inputs;
    uint32_t                   num_outputs;
    uint32_t                   num_prefill_tiers;
    ort_tier_entry_t           prefill_tiers[LITENPU_ORT_MAX_PREFILL_TIERS];
    uint32_t                   tier_rows[LITENPU_ORT_MAX_PREFILL_TIERS];
    bool                       tier_loaded[LITENPU_ORT_MAX_PREFILL_TIERS];
    bool                       dynamic_row_eligible;
    bool                       batch_split_enable;
    uint32_t                   batch_split_max_chunk;
    bool                       strip_batch_enable;
    uint32_t                   num_shards;
    uint32_t                   engine_mask;
    uint32_t                   next_core_cursor;
    bool                       supports_device_only_bo;
    bool                       shard_shared_in_disabled_base;
    bool                       shard_shared_in_disabled_tier[LITENPU_ORT_MAX_PREFILL_TIERS];
    ort_shard_desc_t           shards[LITENPU_ORT_MAX_SHARDS];
    ort_wrapper_fusion_cfg_t   wf;
    pthread_mutex_t            mu;
    pthread_cond_t             cond;
    pthread_mutex_t            tier_mu;
    bool                       mu_init;
    bool                       cond_init;
    bool                       tier_mu_init;
    bool                       shutting_down;
    uint32_t                   active_computes;
    uint32_t                   waiters;
    litenpu_ort_ctx_slot_t    *slots;
    litenpu_ort_ctx_slot_t    *free_slots;
    uint32_t                   idle_slots;
    uint32_t                   pending_cleanups;
    litenpu_ort_out_shape_t   *out_shapes;
    litenpu_io_info_t         *in_infos;
    litenpu_io_info_t         *out_infos;
    char                       last_error[LITENPU_ORT_ERR_CAP];
};

typedef struct ort_domain_entry {
    const OrtApi                   *api;
    OrtCustomOpDomain              *domain;
    void             (ORT_API_CALL *release_fn)(OrtCustomOpDomain *);
    char                            domain_name[64];
    struct ort_domain_entry        *next;
} ort_domain_entry_t;

static pthread_mutex_t    g_ort_domain_mu   = PTHREAD_MUTEX_INITIALIZER;
static ort_domain_entry_t *g_ort_domain_list = NULL;
static pthread_mutex_t    g_ort_dev_mu      = PTHREAD_MUTEX_INITIALIZER;
static ort_dev_entry_t   *g_ort_dev_list    = NULL;
static pthread_mutex_t    g_ort_mmap_mu     = PTHREAD_MUTEX_INITIALIZER;

/* Refcounted Read-Only File mmap & Relative Path Helpers --------------------------------------- */

static ort_pkg_mmap_t *ort_pkg_mmap_retain(ort_pkg_mmap_t *m)
{
    if (m == NULL) {
        return NULL;
    }
    pthread_mutex_lock(&g_ort_mmap_mu);
    m->refcount += 1u;
    pthread_mutex_unlock(&g_ort_mmap_mu);
    return m;
}

static void ort_pkg_mmap_release(ort_pkg_mmap_t *m)
{
    bool do_free = false;

    if (m == NULL) {
        return;
    }
    pthread_mutex_lock(&g_ort_mmap_mu);
    if (m->refcount > 0u) {
        m->refcount -= 1u;
    }
    if (m->refcount == 0u) {
        do_free = true;
    }
    pthread_mutex_unlock(&g_ort_mmap_mu);
    if (do_free) {
        if (m->data != NULL && m->size > 0u) {
            if (m->is_mmap) {
                (void)munmap((void *)(uintptr_t)m->data, m->size);
            } else {
                free((void *)(uintptr_t)m->data);
            }
        }
        m->data = NULL;
        m->size = 0u;
        free(m);
    }
}

static ort_pkg_mmap_t *ort_pkg_mmap_from_owned_heap(uint8_t *buf, size_t size)
{
    ort_pkg_mmap_t *m;

    if (buf == NULL || size == 0u) {
        return NULL;
    }
    m = (ort_pkg_mmap_t *)calloc(1u, sizeof(*m));
    if (m == NULL) {
        return NULL;
    }
    m->data     = buf;
    m->size     = size;
    m->is_mmap  = false;
    m->refcount = 1u;
    return m;
}

static int ort_pkg_mmap_open_file(
    const char      *open_path,
    ort_pkg_mmap_t **out,
    char            *err_buf,
    size_t           err_cap)
{
    int fd;
    struct stat st;
    uint64_t fsz;
    size_t sz;
    void *mapped;
    ort_pkg_mmap_t *m;
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif

    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = NULL;
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (open_path == NULL || open_path[0] == '\0') {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "empty package file path");
        }
        return LITENPU_ERR_INVALID_ARG;
    }

    fd = open(open_path, flags);
    if (fd < 0) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to open package file '%.180s'", open_path);
        }
        return LITENPU_ERR_IO;
    }
    if (fstat(fd, &st) != 0) {
        close(fd);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "failed to stat package file '%.180s'", open_path);
        }
        return LITENPU_ERR_IO;
    }
    if (!S_ISREG(st.st_mode)) {
        close(fd);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "package path is not a regular file '%.160s'", open_path);
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (st.st_size <= 0) {
        close(fd);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "invalid package file size (%lld) for '%.160s'",
                     (long long)st.st_size, open_path);
        }
        return LITENPU_ERR_BAD_PACKAGE;
    }
    fsz = (uint64_t)st.st_size;
    if (fsz > 0xFFFFFFFFULL || fsz > (uint64_t)SIZE_MAX) {
        close(fd);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "package file size (%llu) exceeds 4 GiB limit for '%.140s'",
                     (unsigned long long)fsz, open_path);
        }
        return LITENPU_ERR_BOUNDS;
    }
    sz = (size_t)fsz;

    m = (ort_pkg_mmap_t *)calloc(1u, sizeof(*m));
    if (m == NULL) {
        close(fd);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "out of memory allocating package mmap descriptor");
        }
        return LITENPU_ERR_NO_MEM;
    }

    mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped != MAP_FAILED) {
        close(fd);
        m->data     = (const uint8_t *)mapped;
        m->size     = sz;
        m->is_mmap  = true;
        m->refcount = 1u;
        *out = m;
        return LITENPU_OK;
    }

    /* Safe fallback if filesystem does not support mmap: single heap buffer owned by
     * ort_pkg_mmap_t (still loaded with copy_pkg_blob = false so runtime never duplicates it). */
    {
        uint8_t *buf = (uint8_t *)malloc(sz);
        size_t off = 0u;
        if (buf == NULL) {
            close(fd);
            free(m);
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "out of memory reading package file '%.180s'", open_path);
            }
            return LITENPU_ERR_NO_MEM;
        }
        while (off < sz) {
            ssize_t got = read(fd, buf + off, sz - off);
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                free(buf);
                close(fd);
                free(m);
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "read error on package file '%.180s'", open_path);
                }
                return LITENPU_ERR_IO;
            }
            if (got == 0) {
                free(buf);
                close(fd);
                free(m);
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "short read on package file '%.180s'", open_path);
                }
                return LITENPU_ERR_IO;
            }
            off += (size_t)got;
        }
        close(fd);
        m->data     = buf;
        m->size     = sz;
        m->is_mmap  = false;
        m->refcount = 1u;
        *out = m;
        return LITENPU_OK;
    }
}

static bool ort_validate_relative_pkg_path(const char *path)
{
    const char *p;
    const char *seg_start;
    bool has_non_space = false;

    if (path == NULL || path[0] == '\0') {
        return false;
    }
    for (p = path; *p != '\0'; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20u || c == 0x7Fu || c == '\\') {
            return false;
        }
        if (c != ' ' && c != '\t') {
            has_non_space = true;
        }
    }
    if (!has_non_space) {
        return false;
    }
    if (path[0] == ' ' || path[0] == '\t') {
        return false;
    }
    if (p > path && (p[-1] == ' ' || p[-1] == '\t')) {
        return false;
    }
    if (path[0] == '/') {
        return false;
    }
    if (path[1] == ':' &&
        ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'))) {
        return false;
    }
    seg_start = path;
    for (p = path; ; ++p) {
        if (*p == '/' || *p == '\0') {
            size_t seg_len = (size_t)(p - seg_start);
            if (seg_len == 0u) {
                return false;
            }
            if (seg_len == 2u && seg_start[0] == '.' && seg_start[1] == '.') {
                return false;
            }
            if (seg_len == 1u && seg_start[0] == '.' && *p == '\0' && seg_start == path) {
                return false;
            }
            if (*p == '\0') {
                break;
            }
            seg_start = p + 1;
        }
    }
    return true;
}

static char *ort_resolve_pkg_path(
    const char *pkg_dir,
    const char *raw_path,
    bool        require_relative,
    char       *err_buf,
    size_t      err_cap)
{
    size_t need;
    char *out;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (raw_path == NULL || raw_path[0] == '\0') {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "empty package file path");
        }
        return NULL;
    }
    if (require_relative && !ort_validate_relative_pkg_path(raw_path)) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "invalid relative package path '%.160s' (absolute/backslash/traversal rejected)",
                     raw_path);
        }
        return NULL;
    }
    if (raw_path[0] != '/' && pkg_dir != NULL && pkg_dir[0] != '\0') {
        size_t dlen = strlen(pkg_dir);
        while (dlen > 1u && pkg_dir[dlen - 1u] == '/') {
            dlen -= 1u;
        }
        need = dlen + 1u + strlen(raw_path) + 1u;
        if (need > 4096u) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "resolved package path too long");
            }
            return NULL;
        }
        out = (char *)malloc(need);
        if (out == NULL) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "out of memory resolving package path");
            }
            return NULL;
        }
        memcpy(out, pkg_dir, dlen);
        out[dlen] = '/';
        strcpy(out + dlen + 1u, raw_path);
        return out;
    }
    need = strlen(raw_path) + 1u;
    if (need > 4096u) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "package path too long");
        }
        return NULL;
    }
    out = (char *)malloc(need);
    if (out == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "out of memory duplicating package path");
        }
        return NULL;
    }
    memcpy(out, raw_path, need);
    return out;
}

static int ort_validate_prefill_m_tiers(
    const int64_t *raw_tiers,
    size_t         count,
    uint32_t       out_rows[LITENPU_ORT_MAX_PREFILL_TIERS],
    char          *err_buf,
    size_t         err_cap)
{
    size_t t;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (count == 0u || raw_tiers == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "prefill_m_tiers must be non-empty");
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (count > (size_t)LITENPU_ORT_MAX_PREFILL_TIERS) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "prefill_m_tiers length %zu exceeds hard max %u (total tiers <= %u)",
                     count, (unsigned)LITENPU_ORT_MAX_PREFILL_TIERS,
                     (unsigned)LITENPU_ORT_HARD_MAX_M_TIERS);
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    for (t = 0u; t < count; ++t) {
        int64_t v = raw_tiers[t];
        if (v < 2 || v > 0xFFFFFFFFLL) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill_m_tiers[%zu]=%lld must be >= 2 and <= UINT32_MAX",
                         t, (long long)v);
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        if (t > 0u && v <= raw_tiers[t - 1u]) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill_m_tiers must be strictly ascending unique ints (idx %zu: %lld <= %lld)",
                         t, (long long)v, (long long)raw_tiers[t - 1u]);
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        out_rows[t] = (uint32_t)v;
    }
    return LITENPU_OK;
}

static void ort_tier_entry_destroy(ort_tier_entry_t *te)
{
    if (te == NULL) {
        return;
    }
    free(te->open_path);
    te->open_path = NULL;
    free(te->in_infos);
    te->in_infos = NULL;
    free(te->out_infos);
    te->out_infos = NULL;
    if (te->model != NULL) {
        litenpu_model_destroy(te->model);
        te->model = NULL;
    }
    /* Release mmaps ONLY AFTER litenpu_model_destroy(te->model) finishes. */
    if (te->pkg_mmap != NULL) {
        ort_pkg_mmap_release(te->pkg_mmap);
        te->pkg_mmap = NULL;
    }
    if (te->donor_mmap != NULL) {
        ort_pkg_mmap_release(te->donor_mmap);
        te->donor_mmap = NULL;
    }
    te->rows = 0u;
    te->model_bo_bytes = 0ULL;
    te->loaded = false;
    te->verify_epc_hash = false;
    te->expected_pkg_bytes = 0ULL;
    te->expected_pkg_crc32 = 0u;
    te->has_expected_sha256 = false;
    memset(te->expected_pkg_sha256, 0, sizeof(te->expected_pkg_sha256));
}

/*
 * Plugin-owned bookkeeping teardown.
 *
 * The process-exit destructor must NEVER call into ONNX Runtime: hosts commonly `dlclose()` / unload
 * `libonnxruntime` before this plugin (or ORT's own static destructors have already run), so any call
 * through the saved `OrtApi::ReleaseCustomOpDomain` would jump into unmapped text. It therefore frees only
 * the plugin's own list nodes and intentionally leaks the (tiny) `OrtCustomOpDomain` objects.
 * Hosts that want the domains released cleanly call `litenpu_ort_custom_op_release_domains()` while ORT is
 * still loaded and no session / `OrtSessionOptions` that references the domain is alive.
 */
static ort_domain_entry_t *ort_detach_domain_list(void)
{
    ort_domain_entry_t *cur;

    pthread_mutex_lock(&g_ort_domain_mu);
    cur = g_ort_domain_list;
    g_ort_domain_list = NULL;
    pthread_mutex_unlock(&g_ort_domain_mu);
    return cur;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
#endif
static void ort_free_domain_bookkeeping(void)
{
    ort_domain_entry_t *cur = ort_detach_domain_list();

    while (cur != NULL) {
        ort_domain_entry_t *nxt = cur->next;
        free(cur);
        cur = nxt;
    }
}

void litenpu_ort_custom_op_release_domains(void)
{
    ort_domain_entry_t *cur = ort_detach_domain_list();

    while (cur != NULL) {
        ort_domain_entry_t *nxt = cur->next;
        if (cur->domain != NULL && cur->release_fn != NULL) {
            cur->release_fn(cur->domain);
        }
        free(cur);
        cur = nxt;
    }
}

static int ort_acquire_device_by_uri(
    const char        *uri,
    litenpu_device_t **dev_out,
    ort_dev_entry_t  **entry_out)
{
    ort_dev_entry_t *cur;
    litenpu_device_t *opened = NULL;
    ort_dev_entry_t *entry;
    int rc;

    if (uri == NULL || uri[0] == '\0' || dev_out == NULL || entry_out == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    *dev_out = NULL;
    *entry_out = NULL;

    if (strlen(uri) >= sizeof(entry->uri)) {
        return litenpu_open_uri(uri, NULL, dev_out);
    }

    pthread_mutex_lock(&g_ort_dev_mu);
    for (cur = g_ort_dev_list; cur != NULL; cur = cur->next) {
        if (strcmp(cur->uri, uri) == 0 && cur->dev != NULL) {
            cur->refcount += 1u;
            *dev_out = cur->dev;
            *entry_out = cur;
            pthread_mutex_unlock(&g_ort_dev_mu);
            return LITENPU_OK;
        }
    }

    rc = litenpu_open_uri(uri, NULL, &opened);
    if (rc != LITENPU_OK || opened == NULL) {
        pthread_mutex_unlock(&g_ort_dev_mu);
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
    }

    entry = (ort_dev_entry_t *)calloc(1u, sizeof(*entry));
    if (entry == NULL) {
        pthread_mutex_unlock(&g_ort_dev_mu);
        litenpu_close(opened);
        return LITENPU_ERR_NO_MEM;
    }
    snprintf(entry->uri, sizeof(entry->uri), "%s", uri);
    entry->dev = opened;
    entry->refcount = 1u;
    entry->next = g_ort_dev_list;
    g_ort_dev_list = entry;
    *dev_out = opened;
    *entry_out = entry;
    pthread_mutex_unlock(&g_ort_dev_mu);
    return LITENPU_OK;
}

static int ort_acquire_device(
    const char        *device_uri,
    litenpu_device_t **dev_out,
    ort_dev_entry_t  **entry_out)
{
    const char *env_uri;
    const char *allow_mock;
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return ort_acquire_device_by_uri(device_uri, dev_out, entry_out);
    }

    env_uri = getenv("LITENPU_DEVICE_URI");
    if (env_uri != NULL && env_uri[0] != '\0') {
        return ort_acquire_device_by_uri(env_uri, dev_out, entry_out);
    }

    /* Reuse an already-open hardware device before probing fresh URIs. */
    pthread_mutex_lock(&g_ort_dev_mu);
    for (i = 0u; i < litenpu_adapter_hw_uri_count(); ++i) {
        const char *uri = litenpu_adapter_hw_uri(i);
        ort_dev_entry_t *cur;
        if (uri == NULL) {
            continue;
        }
        for (cur = g_ort_dev_list; cur != NULL; cur = cur->next) {
            if (strcmp(cur->uri, uri) == 0 && cur->dev != NULL) {
                cur->refcount += 1u;
                *dev_out = cur->dev;
                *entry_out = cur;
                pthread_mutex_unlock(&g_ort_dev_mu);
                return LITENPU_OK;
            }
        }
    }
    pthread_mutex_unlock(&g_ort_dev_mu);

    for (i = 0u; i < litenpu_adapter_hw_uri_count(); ++i) {
        const char *uri = litenpu_adapter_hw_uri(i);
        if (uri == NULL) {
            continue;
        }
        rc = ort_acquire_device_by_uri(uri, dev_out, entry_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }

    allow_mock = getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != NULL && strcmp(allow_mock, "1") == 0) {
        return ort_acquire_device_by_uri("mock://", dev_out, entry_out);
    }

    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
}

static void ort_release_device(litenpu_device_t *dev, ort_dev_entry_t *entry)
{
    litenpu_device_t *to_close = NULL;

    if (entry == NULL) {
        if (dev != NULL) {
            litenpu_close(dev);
        }
        return;
    }

    pthread_mutex_lock(&g_ort_dev_mu);
    if (entry->refcount > 0u) {
        entry->refcount -= 1u;
    }
    if (entry->refcount == 0u) {
        ort_dev_entry_t **pp = &g_ort_dev_list;
        while (*pp != NULL) {
            if (*pp == entry) {
                *pp = entry->next;
                break;
            }
            pp = &(*pp)->next;
        }
        to_close = entry->dev;
        entry->dev = NULL;
    } else {
        entry = NULL;
    }
    if (to_close != NULL) {
        litenpu_close(to_close);
    }
    pthread_mutex_unlock(&g_ort_dev_mu);

    free(entry);
}

static uint8_t map_onnx_elem_type(ONNXTensorElementDataType et)
{
    switch (et) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:     return (uint8_t)LITENPU_DTYPE_INT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:    return (uint8_t)LITENPU_DTYPE_UINT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:    return (uint8_t)LITENPU_DTYPE_INT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:    return (uint8_t)LITENPU_DTYPE_INT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:  return (uint8_t)LITENPU_DTYPE_FP16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return (uint8_t)LITENPU_DTYPE_BF16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:    return (uint8_t)LITENPU_DTYPE_FP32;
    default:                                     return 0u;
    }
}

static OrtStatus *ort_make_status(const OrtApi *api, OrtErrorCode code, const char *msg)
{
    if (api == NULL || api->CreateStatus == NULL) {
        return NULL;
    }
    return api->CreateStatus(code, (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU ORT error");
}

static void ort_release_status(const OrtApi *api, OrtStatus *st)
{
    if (st != NULL && api != NULL && api->ReleaseStatus != NULL) {
        api->ReleaseStatus(st);
    }
}

/* Direct C Kernel API -------------------------------------------------------------------------- */

static const char *ort_rc_text(int rc)
{
    const char *s = litenpu_strerror(rc);
    return (s != NULL && s[0] != '\0') ? s : "LiteNPU runtime error";
}

static const char *ort_fallback_policy_name(litenpu_fallback_policy_t policy)
{
    switch (policy) {
    case LITENPU_FALLBACK_AUTO_CPU:  return "auto_cpu";
    case LITENPU_FALLBACK_DISABLED:  return "disabled";
    case LITENPU_FALLBACK_FORCE_CPU: return "force_cpu";
    default:                         return "invalid";
    }
}

static void ort_store_kernel_error_locked(litenpu_ort_kernel_t *kernel, const char *msg)
{
    snprintf(
        kernel->last_error,
        sizeof(kernel->last_error),
        "%s",
        (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU ORT error"
    );
}

static void ort_write_kernel_error(litenpu_ort_kernel_t *kernel, const char *msg)
{
    pthread_mutex_lock(&kernel->mu);
    ort_store_kernel_error_locked(kernel, msg);
    pthread_mutex_unlock(&kernel->mu);
}

static int ort_create_context_for_model_on_core(
    litenpu_ort_kernel_t  *kernel,
    const litenpu_model_t *model,
    uint32_t               preferred_core,
    litenpu_context_t    **ctx_out,
    char                  *err_buf,
    size_t                 err_cap)
{
    litenpu_context_cfg_t ccfg;
    litenpu_load_diag_t   diag;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy  = kernel->fallback_policy;
    ccfg.preferred_core   = preferred_core;
    ccfg.timeout_ms       = kernel->timeout_ms;
    ccfg.enable_hw_baking = kernel->enable_hw_baking;

    rc = litenpu_model_create_context_ex(model, &ccfg, ctx_out, &diag);
    if (rc != LITENPU_OK && err_buf != NULL && err_cap > 0u) {
        const char *cause = litenpu_load_diag_cause_name(diag.cause);
        snprintf(
            err_buf,
            err_cap,
            "context create failed (rc=%d: %s; fallback_policy=%s, cause=%s, "
            "required=%llu, available=%llu, onchip_required=%u, onchip_available=%u)",
            rc,
            ort_rc_text(rc),
            ort_fallback_policy_name(kernel->fallback_policy),
            (cause != NULL && cause[0] != '\0') ? cause : "unknown",
            (unsigned long long)diag.required_bytes,
            (unsigned long long)diag.available_bytes,
            (unsigned)diag.required_onchip_bytes,
            (unsigned)diag.available_onchip_bytes
        );
    }
    return rc;
}

static int ort_validate_engine_mask(
    litenpu_device_t *dev,
    uint32_t          engine_mask,
    char             *err_buf,
    size_t            err_cap)
{
    uint32_t ncores;
    uint32_t valid_mask;

    if (engine_mask == 0u || dev == NULL) {
        return LITENPU_OK;
    }
    ncores = litenpu_get_num_cores(dev);
    if (ncores == 0u) {
        return LITENPU_OK;
    }
    valid_mask = (ncores >= 32u) ? 0xFFFFFFFFu : ((1u << ncores) - 1u);
    if ((engine_mask & valid_mask) == 0u) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "engine_mask 0x%x selects no available cores (device has %u core(s))",
                engine_mask, ncores);
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

static uint32_t ort_select_core_from_mask(
    uint32_t engine_mask,
    uint32_t ncores,
    uint32_t ordinal)
{
    uint32_t valid_mask;
    uint32_t eff;
    uint32_t cnt = 0u;
    uint32_t target;
    uint32_t c;

    if (engine_mask == 0u || ncores == 0u) {
        return LITENPU_CORE_ANY;
    }
    valid_mask = (ncores >= 32u) ? 0xFFFFFFFFu : ((1u << ncores) - 1u);
    eff = engine_mask & valid_mask;
    if (eff == 0u || eff == valid_mask) {
        return LITENPU_CORE_ANY;
    }
    for (c = 0u; c < ncores && c < 32u; ++c) {
        if ((eff & (1u << c)) != 0u) {
            cnt += 1u;
        }
    }
    if (cnt == 0u) {
        return LITENPU_CORE_ANY;
    }
    target = ordinal % cnt;
    cnt = 0u;
    for (c = 0u; c < ncores && c < 32u; ++c) {
        if ((eff & (1u << c)) != 0u) {
            if (cnt == target) {
                return c;
            }
            cnt += 1u;
        }
    }
    return LITENPU_CORE_ANY;
}

static int ort_create_context_for_model(
    litenpu_ort_kernel_t  *kernel,
    const litenpu_model_t *model,
    litenpu_context_t    **ctx_out,
    char                  *err_buf,
    size_t                 err_cap)
{
    uint32_t pref_core = LITENPU_CORE_ANY;
    if (kernel != NULL && kernel->engine_mask != 0u && kernel->dev != NULL) {
        uint32_t ncores = litenpu_get_num_cores(kernel->dev);
        pref_core = ort_select_core_from_mask(kernel->engine_mask, ncores, 0u);
    }
    return ort_create_context_for_model_on_core(
        kernel, model, pref_core, ctx_out, err_buf, err_cap);
}

static uint32_t ort_shard_preferred_core(
    const litenpu_ort_kernel_t   *kernel,
    const litenpu_ort_ctx_slot_t *slot,
    uint32_t                      shard_idx)
{
    uint32_t ncores = (kernel != NULL && kernel->dev != NULL)
                          ? litenpu_get_num_cores(kernel->dev) : 1u;
    if (kernel != NULL && kernel->engine_mask != 0u && ncores > 0u) {
        uint32_t base = (slot != NULL) ? slot->core_base : 0u;
        uint32_t masked = ort_select_core_from_mask(kernel->engine_mask, ncores, base + shard_idx);
        if (masked != LITENPU_CORE_ANY) {
            return masked;
        }
    }
    if (ncores > 1u && kernel != NULL && kernel->num_shards > 1u) {
        uint32_t base = (slot != NULL) ? slot->core_base : 0u;
        return (base + shard_idx) % ncores;
    }
    return LITENPU_CORE_ANY;
}

static int ort_create_context_for_kernel(
    litenpu_ort_kernel_t *kernel,
    litenpu_context_t   **ctx_out,
    char                 *err_buf,
    size_t                err_cap)
{
    return ort_create_context_for_model(kernel, kernel->model, ctx_out, err_buf, err_cap);
}

static void ort_destroy_single_slot(litenpu_ort_ctx_slot_t *slot)
{
    uint32_t t, s;
    if (slot == NULL) {
        return;
    }
    for (t = 0u; t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
        for (s = 0u; s < LITENPU_ORT_MAX_SHARDS; ++s) {
            if (slot->shard_tier_ctxs[t][s] != NULL) {
                litenpu_context_destroy(slot->shard_tier_ctxs[t][s]);
                slot->shard_tier_ctxs[t][s] = NULL;
            }
        }
        if (slot->tier_ctxs[t] != NULL) {
            litenpu_context_destroy(slot->tier_ctxs[t]);
            slot->tier_ctxs[t] = NULL;
        }
    }
    for (s = 0u; s < LITENPU_ORT_MAX_SHARDS; ++s) {
        if (slot->shard_ctxs[s] != NULL) {
            litenpu_context_destroy(slot->shard_ctxs[s]);
            slot->shard_ctxs[s] = NULL;
        }
    }
    if (slot->ctx != NULL) {
        litenpu_context_destroy(slot->ctx);
        slot->ctx = NULL;
    }
    if (slot->shard_shared_in_bo != NULL) {
        if (slot->shard_shared_in_bo_dev != NULL) {
            (void)litenpu_bo_free(slot->shard_shared_in_bo_dev, slot->shard_shared_in_bo);
        }
        slot->shard_shared_in_bo     = NULL;
        slot->shard_shared_in_bo_cap = 0ULL;
        slot->shard_shared_in_bo_dev = NULL;
    }
    free(slot->shard_shared_q_buf);
    slot->shard_shared_q_buf = NULL;
    slot->shard_shared_q_cap = 0u;
    free(slot->q_in_buf);
    slot->q_in_buf = NULL;
    slot->q_in_cap = 0u;
    free(slot->q_out_buf);
    slot->q_out_buf = NULL;
    slot->q_out_cap = 0u;
    free(slot->tail_in_buf);
    free(slot->tail_out_buf);
    free(slot->shard_scratch_buf);
    free(slot->wf_in_f32);
    free(slot->wf_alpha_f32);
    free(slot->wf_out_f32);
    free(slot->in_views);
    free(slot->out_views);
    free(slot);
}

static int ort_alloc_slot(
    litenpu_ort_kernel_t       *kernel,
    litenpu_ort_ctx_slot_t    **slot_out,
    char                       *err_buf,
    size_t                      err_cap)
{
    litenpu_ort_ctx_slot_t *slot;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    slot = (litenpu_ort_ctx_slot_t *)calloc(1u, sizeof(*slot));
    if (slot == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Out of memory allocating ORT request context slot");
        }
        return LITENPU_ERR_NO_MEM;
    }

    if (kernel->num_shards >= 2u) {
        uint32_t s;
        uint32_t ncores = (kernel->dev != NULL) ? litenpu_get_num_cores(kernel->dev) : 1u;
        uint32_t step = (ncores > 1u && (kernel->num_shards % ncores) != 0u)
                            ? kernel->num_shards : 1u;
#if defined(__GNUC__) || defined(__clang__)
        slot->core_base = __atomic_fetch_add(&kernel->next_core_cursor, step, __ATOMIC_RELAXED);
#else
        slot->core_base = kernel->next_core_cursor;
        kernel->next_core_cursor += step;
#endif
        for (s = 0u; s < kernel->num_shards; ++s) {
            uint32_t pref_core = ort_shard_preferred_core(kernel, slot, s);
            rc = ort_create_context_for_model_on_core(
                kernel, kernel->shards[s].model, pref_core,
                &slot->shard_ctxs[s], err_buf, err_cap);
            if (rc != LITENPU_OK) {
                ort_destroy_single_slot(slot);
                return rc;
            }
        }
    } else {
        rc = ort_create_context_for_kernel(kernel, &slot->ctx, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            free(slot);
            return rc;
        }
    }

    if (kernel->num_inputs > LITENPU_ORT_STACK_IO) {
        slot->in_views = (litenpu_tensor_view_t *)calloc(
            (size_t)kernel->num_inputs, sizeof(*slot->in_views));
        if (slot->in_views == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_alloc;
        }
    }
    if (kernel->num_outputs > LITENPU_ORT_STACK_IO) {
        slot->out_views = (litenpu_tensor_view_t *)calloc(
            (size_t)kernel->num_outputs, sizeof(*slot->out_views));
        if (slot->out_views == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_alloc;
        }
    }

    *slot_out = slot;
    return LITENPU_OK;

fail_alloc:
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "Out of memory allocating ORT request tensor views");
    }
    ort_destroy_single_slot(slot);
    return rc;
}

static void ort_destroy_slot_chain(litenpu_ort_ctx_slot_t *slot)
{
    while (slot != NULL) {
        litenpu_ort_ctx_slot_t *nxt = slot->next_free;
        ort_destroy_single_slot(slot);
        slot = nxt;
    }
}

static void ort_unlink_slot_locked(
    litenpu_ort_kernel_t   *kernel,
    litenpu_ort_ctx_slot_t *slot)
{
    if (slot->prev != NULL) {
        slot->prev->next = slot->next;
    } else if (kernel->slots == slot) {
        kernel->slots = slot->next;
    }
    if (slot->next != NULL) {
        slot->next->prev = slot->prev;
    }
    slot->next = NULL;
    slot->prev = NULL;
}

static litenpu_ort_ctx_slot_t *ort_checkout_slot(
    litenpu_ort_kernel_t *kernel,
    int                  *rc_out,
    char                 *err_buf,
    size_t                err_cap)
{
    litenpu_ort_ctx_slot_t *slot;
    int rc;

    *rc_out = LITENPU_OK;
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }

    pthread_mutex_lock(&kernel->mu);
    if (kernel->shutting_down) {
        *rc_out = LITENPU_ERR_BUSY;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "ORT kernel is shutting down");
        }
        ort_store_kernel_error_locked(kernel, "ORT kernel is shutting down");
        pthread_mutex_unlock(&kernel->mu);
        return NULL;
    }

    if (kernel->free_slots != NULL) {
        slot = kernel->free_slots;
        kernel->free_slots = slot->next_free;
        slot->next_free = NULL;
        if (kernel->idle_slots > 0u) {
            kernel->idle_slots -= 1u;
        }
        slot->in_use = true;
        kernel->active_computes += 1u;
        pthread_mutex_unlock(&kernel->mu);
        return slot;
    }

    rc = ort_alloc_slot(kernel, &slot, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        *rc_out = rc;
        ort_store_kernel_error_locked(
            kernel,
            (err_buf != NULL && err_buf[0] != '\0') ? err_buf : ort_rc_text(rc)
        );
        pthread_mutex_unlock(&kernel->mu);
        return NULL;
    }
    slot->next = kernel->slots;
    slot->prev = NULL;
    if (kernel->slots != NULL) {
        kernel->slots->prev = slot;
    }
    kernel->slots = slot;
    slot->next_free = NULL;
    slot->in_use = true;
    kernel->active_computes += 1u;
    pthread_mutex_unlock(&kernel->mu);
    return slot;
}

static void ort_return_slot(
    litenpu_ort_kernel_t    *kernel,
    litenpu_ort_ctx_slot_t  *slot,
    const char              *err_msg)
{
    litenpu_ort_ctx_slot_t *victims = NULL;

    pthread_mutex_lock(&kernel->mu);
    slot->in_use = false;
    if (err_msg != NULL) {
        ort_store_kernel_error_locked(kernel, err_msg);
    } else {
        kernel->last_error[0] = '\0';
    }
    if (kernel->active_computes > 0u) {
        kernel->active_computes -= 1u;
    }
    /* Trim older idle slots before retaining this one; active computes are never
     * in the free list and never reclaimed. */
    while (kernel->idle_slots >= LITENPU_ORT_MAX_IDLE_SLOTS &&
           kernel->free_slots != NULL) {
        litenpu_ort_ctx_slot_t *victim = kernel->free_slots;
        kernel->free_slots = victim->next_free;
        if (kernel->idle_slots > 0u) {
            kernel->idle_slots -= 1u;
        }
        victim->next_free = NULL;
        ort_unlink_slot_locked(kernel, victim);
        victim->next_free = victims;
        victims = victim;
    }
    slot->next_free = kernel->free_slots;
    kernel->free_slots = slot;
    kernel->idle_slots += 1u;
    if (victims != NULL) {
        kernel->pending_cleanups += 1u;
    } else if (kernel->active_computes == 0u &&
               kernel->pending_cleanups == 0u &&
               kernel->waiters > 0u && kernel->cond_init) {
        pthread_cond_broadcast(&kernel->cond);
    }
    pthread_mutex_unlock(&kernel->mu);

    if (victims != NULL) {
        ort_destroy_slot_chain(victims);
        pthread_mutex_lock(&kernel->mu);
        if (kernel->pending_cleanups > 0u) {
            kernel->pending_cleanups -= 1u;
        }
        if (kernel->active_computes == 0u && kernel->pending_cleanups == 0u &&
            kernel->waiters > 0u && kernel->cond_init) {
            pthread_cond_broadcast(&kernel->cond);
        }
        pthread_mutex_unlock(&kernel->mu);
    }
}

static int ort_run_in_slot(
    litenpu_ort_ctx_slot_t      *slot,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }

    rc = litenpu_context_run(
        slot->ctx, inputs, num_in, outputs, num_out, stats_out);
    if (rc != LITENPU_OK && err_out != NULL && err_out_cap > 0u) {
        const char *err = litenpu_context_last_error(slot->ctx);
        snprintf(
            err_out,
            err_out_cap,
            "%s",
            (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc)
        );
    }
    return rc;
}

static int ort_run_batch_in_slot(
    litenpu_ort_ctx_slot_t     *slot,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out,
    char                       *err_out,
    size_t                      err_out_cap)
{
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }

    rc = litenpu_context_run_batch(slot->ctx, items, num_items, flags, stats_out);
    if (rc != LITENPU_OK && err_out != NULL && err_out_cap > 0u) {
        const char *err = litenpu_context_last_error(slot->ctx);
        snprintf(
            err_out,
            err_out_cap,
            "%s",
            (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc)
        );
    }
    return rc;
}

static bool ort_io_row_geom(
    const litenpu_io_info_t *info,
    uint64_t                *rows_out,
    uint64_t                *cols_out)
{
    uint32_t elem_bytes;
    uint64_t rows = 1ULL;
    uint64_t cols;
    uint32_t d;

    if (info == NULL || rows_out == NULL || cols_out == NULL) {
        return false;
    }
    if (info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        info->ndim < 2u || info->ndim > 4u) {
        return false;
    }
    elem_bytes = litenpu_adapter_dtype_elem_bytes(info->dtype);
    if (elem_bytes == 0u) {
        return false;
    }
    cols = (uint64_t)info->shape[info->ndim - 1u];
    if (cols == 0ULL) {
        return false;
    }
    for (d = 0u; d + 1u < (uint32_t)info->ndim; ++d) {
        uint64_t dim = (uint64_t)info->shape[d];
        if (dim == 0ULL || rows > UINT64_MAX / dim) {
            return false;
        }
        rows *= dim;
    }
    if (rows > UINT64_MAX / cols ||
        (rows * cols) > UINT64_MAX / (uint64_t)elem_bytes ||
        rows * cols * (uint64_t)elem_bytes != (uint64_t)info->byte_size) {
        return false;
    }
    *rows_out = rows;
    *cols_out = cols;
    return true;
}

static bool ort_io_quant_compatible(
    const litenpu_io_info_t *base,
    const litenpu_io_info_t *pre)
{
    float diff;
    float base_abs;

    if (base == NULL || pre == NULL) {
        return false;
    }
    if (base->dtype != pre->dtype || base->zp != pre->zp ||
        base->prepack_kind != pre->prepack_kind) {
        return false;
    }
    diff = base->scale - pre->scale;
    if (diff < 0.0f) {
        diff = -diff;
    }
    base_abs = (base->scale >= 0.0f) ? base->scale : -base->scale;
    return diff <= 1e-6f * (1.0f + base_abs);
}

static size_t ort_align64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static void ort_fill_out_shape(
    litenpu_ort_out_shape_t *dst,
    const litenpu_io_info_t *info)
{
    size_t nd = (info->ndim >= 1u && info->ndim <= 4u) ? (size_t)info->ndim : 1u;
    size_t d;

    dst->ndim = (uint8_t)nd;
    for (d = 0u; d < 4u; ++d) {
        dst->dims[d] = (d < nd) ? (int64_t)info->shape[d] : 1;
    }
}

static void ort_copy_and_repeat_row0(
    uint8_t       *dst,
    const uint8_t *src,
    size_t         row_bytes,
    int64_t        valid_rows,
    int64_t        chunk_rows)
{
    int64_t r;

    memcpy(dst, src, (size_t)valid_rows * row_bytes);
    /* Repeat row 0 into padded tail slots to avoid degenerate all-zero RMSNorm rows. */
    for (r = valid_rows; r < chunk_rows; ++r) {
        memcpy(dst + (size_t)r * row_bytes, dst, row_bytes);
    }
}

static int ort_run_dynamic_rows_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      total_rows,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out,
    char                        *err_out,
    size_t                       err_out_cap);

typedef struct ort_model_pair_bundle {
    litenpu_model_t   *model;
    ort_pkg_mmap_t    *model_mmap;
    ort_pkg_mmap_t    *donor_mmap;
    uint64_t           base_model_bo_bytes;
    uint32_t           num_inputs;
    uint32_t           num_outputs;
    bool               dynamic_row_eligible;
    litenpu_io_info_t *in_infos;
    litenpu_io_info_t *out_infos;
    bool               has_eager_prefill;
    ort_tier_entry_t   eager_prefill;
} ort_model_pair_bundle_t;

static void ort_model_pair_bundle_free(ort_model_pair_bundle_t *b)
{
    if (b == NULL) {
        return;
    }
    ort_tier_entry_destroy(&b->eager_prefill);
    free(b->in_infos);
    free(b->out_infos);
    if (b->model != NULL) {
        litenpu_model_destroy(b->model);
    }
    if (b->model_mmap != NULL) {
        ort_pkg_mmap_release(b->model_mmap);
    }
    if (b->donor_mmap != NULL) {
        ort_pkg_mmap_release(b->donor_mmap);
    }
    memset(b, 0, sizeof(*b));
}

/* Shared loader/validator for an eager legacy prefill package or a lazy multi-M tier.
 * Always passes base_model as shared_weights_donor to litenpu_model_load_buffer_shared()
 * and uses mcfg.copy_pkg_blob = false whenever backed by ort_pkg_mmap_t. */
static int ort_load_and_validate_tier_model(
    litenpu_device_t          *dev,
    const litenpu_model_cfg_t *mcfg,
    const litenpu_model_t     *base_model,
    ort_pkg_mmap_t            *base_mmap,
    uint32_t                   base_num_inputs,
    uint32_t                   base_num_outputs,
    const litenpu_io_info_t   *base_in_infos,
    const litenpu_io_info_t   *base_out_infos,
    ort_pkg_mmap_t            *tier_mmap,
    const void                *raw_blob,
    size_t                     raw_bytes,
    uint32_t                   expected_rows,
    ort_tier_entry_t          *tier_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_model_cfg_t eff_mcfg;
    litenpu_load_diag_t diag;
    litenpu_model_t *model = NULL;
    litenpu_io_info_t *pre_in_infos = NULL;
    litenpu_io_info_t *pre_out_infos = NULL;
    const void *blob_ptr;
    size_t blob_len;
    uint64_t pre_rows = 0ULL;
    uint32_t idx;
    int rc;

    memset(tier_out, 0, sizeof(*tier_out));
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (dev == NULL || mcfg == NULL || base_model == NULL ||
        (tier_mmap == NULL && (raw_blob == NULL || raw_bytes == 0u))) {
        return LITENPU_ERR_NULL_PTR;
    }

    eff_mcfg = *mcfg;
    if (tier_mmap != NULL) {
        blob_ptr = tier_mmap->data;
        blob_len = tier_mmap->size;
        eff_mcfg.copy_pkg_blob = false;
    } else {
        blob_ptr = raw_blob;
        blob_len = raw_bytes;
    }

    litenpu_load_diag_init(&diag);
    rc = litenpu_model_load_buffer_shared(
        dev, blob_ptr, blob_len, &eff_mcfg, base_model, &model, &diag);
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            const char *cause = litenpu_load_diag_cause_name(diag.cause);
            snprintf(
                err_buf,
                err_cap,
                "prefill tier model load failed (rc=%d: %s; cause=%s, required=%llu, available=%llu)",
                rc,
                ort_rc_text(rc),
                (cause != NULL && cause[0] != '\0') ? cause : "unknown",
                (unsigned long long)diag.required_bytes,
                (unsigned long long)diag.available_bytes
            );
        }
        goto fail;
    }

    if (litenpu_model_num_inputs(model) != base_num_inputs ||
        litenpu_model_num_outputs(model) != base_num_outputs) {
        rc = LITENPU_ERR_INVALID_ARG;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "prefill package IO count does not match base package");
        }
        goto fail;
    }

    if (base_num_inputs > 0u) {
        pre_in_infos = (litenpu_io_info_t *)calloc(
            (size_t)base_num_inputs, sizeof(*pre_in_infos));
        if (pre_in_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
    }
    if (base_num_outputs > 0u) {
        pre_out_infos = (litenpu_io_info_t *)calloc(
            (size_t)base_num_outputs, sizeof(*pre_out_infos));
        if (pre_out_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
    }

    for (idx = 0u; idx < base_num_inputs; ++idx) {
        uint64_t b_rows = 0ULL, b_cols = 0ULL, p_rows = 0ULL, p_cols = 0ULL;
        rc = litenpu_model_get_input_info(model, idx, &pre_in_infos[idx]);
        if (rc != LITENPU_OK ||
            pre_in_infos[idx].ndim != base_in_infos[idx].ndim ||
            !ort_io_row_geom(&base_in_infos[idx], &b_rows, &b_cols) ||
            !ort_io_row_geom(&pre_in_infos[idx], &p_rows, &p_cols) ||
            !ort_io_quant_compatible(&base_in_infos[idx], &pre_in_infos[idx]) ||
            p_cols != b_cols || p_rows < 2ULL || p_rows > 0xFFFFFFFFULL) {
            rc = (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill package input %u geometry/rank/quant incompatible", idx);
            }
            goto fail;
        }
        if (idx == 0u) {
            pre_rows = p_rows;
        } else if (p_rows != pre_rows) {
            rc = LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "prefill package input %u row count mismatch", idx);
            }
            goto fail;
        }
    }
    if (expected_rows != 0u && pre_rows != (uint64_t)expected_rows) {
        rc = LITENPU_ERR_INVALID_ARG;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "prefill tier row count mismatch: package has M=%llu, expected M=%u",
                     (unsigned long long)pre_rows, expected_rows);
        }
        goto fail;
    }
    for (idx = 0u; idx < base_num_outputs; ++idx) {
        uint64_t b_rows = 0ULL, b_cols = 0ULL, p_rows = 0ULL, p_cols = 0ULL;
        rc = litenpu_model_get_output_info(model, idx, &pre_out_infos[idx]);
        if (rc != LITENPU_OK ||
            pre_out_infos[idx].ndim != base_out_infos[idx].ndim ||
            !ort_io_row_geom(&base_out_infos[idx], &b_rows, &b_cols) ||
            !ort_io_row_geom(&pre_out_infos[idx], &p_rows, &p_cols) ||
            !ort_io_quant_compatible(&base_out_infos[idx], &pre_out_infos[idx]) ||
            p_cols != b_cols || p_rows != pre_rows) {
            rc = (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill package output %u geometry/rank/quant incompatible", idx);
            }
            goto fail;
        }
    }

    tier_out->rows           = (uint32_t)pre_rows;
    tier_out->model          = model;
    tier_out->pkg_mmap       = ort_pkg_mmap_retain(tier_mmap);
    tier_out->donor_mmap     = ort_pkg_mmap_retain(base_mmap);
    tier_out->in_infos       = pre_in_infos;
    tier_out->out_infos      = pre_out_infos;
    tier_out->model_bo_bytes = diag.required_bytes;
    return LITENPU_OK;

fail_oom:
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "Out of memory allocating ORT prefill tier IO metadata");
    }
fail:
    free(pre_in_infos);
    free(pre_out_infos);
    if (model != NULL) {
        litenpu_model_destroy(model);
    }
    memset(tier_out, 0, sizeof(*tier_out));
    return rc;
}

/* Shared loader/validator for single-model and per-shard base (+ optional eager legacy
 * shared-weights prefill sibling) packages. Uses mcfg.copy_pkg_blob = false whenever
 * backed by ort_pkg_mmap_t. */
static int ort_load_and_validate_model_pair(
    litenpu_device_t          *dev,
    const litenpu_model_cfg_t *mcfg,
    ort_pkg_mmap_t            *pkg_mmap,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    ort_pkg_mmap_t            *prefill_mmap,
    const void                *prefill_blob,
    size_t                     prefill_bytes,
    const litenpu_model_t     *external_donor_model,
    ort_pkg_mmap_t            *external_donor_mmap,
    bool                       require_non_empty_io,
    ort_model_pair_bundle_t   *out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_model_cfg_t eff_mcfg;
    litenpu_load_diag_t diag;
    const void *base_ptr;
    size_t base_len;
    uint32_t idx;
    int rc;

    memset(out, 0, sizeof(*out));
    eff_mcfg = *mcfg;
    if (pkg_mmap != NULL) {
        base_ptr = pkg_mmap->data;
        base_len = pkg_mmap->size;
        eff_mcfg.copy_pkg_blob = false;
    } else {
        base_ptr = pkg_blob;
        base_len = pkg_bytes;
    }

    litenpu_load_diag_init(&diag);
    if (external_donor_model != NULL) {
        rc = litenpu_model_load_buffer_shared(
            dev, base_ptr, base_len, &eff_mcfg, external_donor_model, &out->model, &diag);
    } else {
        rc = litenpu_model_load_buffer_ex(
            dev, base_ptr, base_len, &eff_mcfg, &out->model, &diag);
    }
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            const char *cause = litenpu_load_diag_cause_name(diag.cause);
            snprintf(
                err_buf,
                err_cap,
                "model load failed (rc=%d: %s; fallback_policy=%s, cause=%s, "
                "required=%llu, available=%llu)",
                rc,
                ort_rc_text(rc),
                ort_fallback_policy_name(mcfg->fallback_policy),
                (cause != NULL && cause[0] != '\0') ? cause : "unknown",
                (unsigned long long)diag.required_bytes,
                (unsigned long long)diag.available_bytes
            );
        }
        goto fail;
    }

    out->model_mmap          = ort_pkg_mmap_retain(pkg_mmap);
    out->donor_mmap          = (external_donor_model != NULL)
                                   ? ort_pkg_mmap_retain(external_donor_mmap)
                                   : NULL;
    out->base_model_bo_bytes = diag.required_bytes;
    out->num_inputs          = litenpu_model_num_inputs(out->model);
    out->num_outputs         = litenpu_model_num_outputs(out->model);
    out->dynamic_row_eligible = (out->num_inputs > 0u && out->num_outputs > 0u);
    if (require_non_empty_io && !out->dynamic_row_eligible) {
        rc = LITENPU_ERR_INVALID_ARG;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Model has zero inputs or outputs");
        }
        goto fail;
    }

    if (out->num_inputs > 0u) {
        if ((uint64_t)out->num_inputs * (uint64_t)sizeof(*out->in_infos) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        out->in_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_inputs, sizeof(*out->in_infos));
        if (out->in_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        for (idx = 0u; idx < out->num_inputs; ++idx) {
            uint64_t rows = 0ULL, cols = 0ULL;
            rc = litenpu_model_get_input_info(out->model, idx, &out->in_infos[idx]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query input metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
            if (!ort_io_row_geom(&out->in_infos[idx], &rows, &cols) || rows != 1ULL) {
                out->dynamic_row_eligible = false;
            }
        }
    }

    if (out->num_outputs > 0u) {
        if ((uint64_t)out->num_outputs * (uint64_t)sizeof(*out->out_infos) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        out->out_infos = (litenpu_io_info_t *)calloc(
            (size_t)out->num_outputs, sizeof(*out->out_infos));
        if (out->out_infos == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail_oom;
        }
        for (idx = 0u; idx < out->num_outputs; ++idx) {
            uint64_t rows = 0ULL, cols = 0ULL;
            rc = litenpu_model_get_output_info(out->model, idx, &out->out_infos[idx]);
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "Failed to query output metadata (rc=%d: %s)",
                             rc, ort_rc_text(rc));
                }
                goto fail;
            }
            if (!ort_io_row_geom(&out->out_infos[idx], &rows, &cols) || rows != 1ULL) {
                out->dynamic_row_eligible = false;
            }
        }
    }

    if (prefill_mmap != NULL || (prefill_blob != NULL && prefill_bytes > 0u)) {
        if (!out->dynamic_row_eligible) {
            rc = LITENPU_ERR_INVALID_ARG;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "prefill sibling package requires row-independent M=1 base package");
            }
            goto fail;
        }
        rc = ort_load_and_validate_tier_model(
            dev, mcfg, out->model, out->model_mmap,
            out->num_inputs, out->num_outputs, out->in_infos, out->out_infos,
            prefill_mmap, prefill_blob, prefill_bytes, 0u,
            &out->eager_prefill, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        out->eager_prefill.loaded = true;
        out->has_eager_prefill = true;
    }
    return LITENPU_OK;

fail_oom:
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "Out of memory allocating ORT model IO metadata");
    }
fail:
    ort_model_pair_bundle_free(out);
    return rc;
}

static bool ort_tier_is_loaded_acquire(
    const litenpu_ort_kernel_t *k,
    uint32_t                    tier_idx)
{
    if (k == NULL || tier_idx >= k->num_prefill_tiers) {
        return false;
    }
    if (k->num_shards >= 2u) {
#if defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(&k->tier_loaded[tier_idx], __ATOMIC_ACQUIRE);
#else
        return false;
#endif
    }
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&k->prefill_tiers[tier_idx].loaded, __ATOMIC_ACQUIRE);
#else
    return false;
#endif
}

static int32_t ort_select_prefill_tier_index(
    const litenpu_ort_kernel_t *k,
    int64_t                     total_rows)
{
    uint32_t t;

    if (k == NULL || total_rows <= 1 || k->num_prefill_tiers == 0u) {
        return -1;
    }
    for (t = 0u; t < k->num_prefill_tiers; ++t) {
        uint32_t tr = (k->num_shards >= 2u)
                          ? k->tier_rows[t]
                          : k->prefill_tiers[t].rows;
        if ((int64_t)tr >= total_rows) {
            return (int32_t)t;
        }
    }
    /* M > max_tier: select largest tier for strip-mining. */
    return (int32_t)(k->num_prefill_tiers - 1u);
}

#ifdef LITENPU_ORT_BUILD_PLUGIN_EP
static int ort_epc_verify_pkg_mmap_integrity(
    const ort_pkg_mmap_t *pkg_mmap,
    uint64_t              expected_bytes,
    uint32_t              expected_crc32,
    bool                  has_expected_sha256,
    const uint8_t         expected_sha256[LP_EPC_SHA256_BYTES],
    char                 *err_buf,
    size_t                err_cap)
{
    uint32_t actual_crc;

    if (pkg_mmap == NULL || pkg_mmap->data == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (expected_bytes > 0ULL && (uint64_t)pkg_mmap->size != expected_bytes) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "EPContext sidecar size mismatch: got %zu, expected %llu",
                pkg_mmap->size, (unsigned long long)expected_bytes);
        }
        return LITENPU_ERR_BAD_PACKAGE;
    }
    actual_crc = litenpu_epc_crc32(pkg_mmap->data, pkg_mmap->size);
    if (expected_crc32 != 0u && actual_crc != expected_crc32) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "EPContext sidecar CRC32 mismatch: got 0x%08x, expected 0x%08x",
                actual_crc, expected_crc32);
        }
        return LITENPU_ERR_CRC_MISMATCH;
    }
    if (has_expected_sha256 && expected_sha256 != NULL) {
        uint8_t actual_sha[LP_EPC_SHA256_BYTES];
        litenpu_epc_sha256(pkg_mmap->data, pkg_mmap->size, actual_sha);
        if (memcmp(actual_sha, expected_sha256, LP_EPC_SHA256_BYTES) != 0) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "EPContext sidecar SHA-256 mismatch");
            }
            return LITENPU_ERR_CRC_MISMATCH;
        }
    }
    return LITENPU_OK;
}
#endif /* LITENPU_ORT_BUILD_PLUGIN_EP */

static int ort_ensure_single_tier_loaded(
    litenpu_ort_kernel_t *k,
    uint32_t              tier_idx,
    char                 *err_buf,
    size_t                err_cap)
{
    ort_tier_entry_t *te;
    ort_pkg_mmap_t *tier_mmap = NULL;
    ort_pkg_mmap_t *prev_staged_mmap = NULL;
    ort_tier_entry_t loaded_entry;
    litenpu_model_cfg_t mcfg;
    char io_err[256];
    int rc;

    if (k == NULL || tier_idx >= k->num_prefill_tiers) {
        return LITENPU_ERR_INVALID_ARG;
    }
    te = &k->prefill_tiers[tier_idx];
    if (ort_tier_is_loaded_acquire(k, tier_idx)) {
        return LITENPU_OK;
    }

    pthread_mutex_lock(&k->tier_mu);
    if (te->loaded) {
        pthread_mutex_unlock(&k->tier_mu);
        return LITENPU_OK;
    }
    if (te->pkg_mmap != NULL) {
        tier_mmap = ort_pkg_mmap_retain(te->pkg_mmap);
        prev_staged_mmap = te->pkg_mmap;
    } else if (te->open_path != NULL && te->open_path[0] != '\0') {
        io_err[0] = '\0';
        rc = ort_pkg_mmap_open_file(te->open_path, &tier_mmap, io_err, sizeof(io_err));
        if (rc != LITENPU_OK) {
            pthread_mutex_unlock(&k->tier_mu);
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "lazy tier %u (M=%u) open failed: %.180s",
                         tier_idx, te->rows, io_err);
            }
            return rc;
        }
#ifdef LITENPU_ORT_BUILD_PLUGIN_EP
        if (te->verify_epc_hash) {
            rc = ort_epc_verify_pkg_mmap_integrity(
                tier_mmap,
                te->expected_pkg_bytes,
                te->expected_pkg_crc32,
                te->has_expected_sha256,
                te->expected_pkg_sha256,
                err_buf,
                err_cap);
            if (rc != LITENPU_OK) {
                ort_pkg_mmap_release(tier_mmap);
                pthread_mutex_unlock(&k->tier_mu);
                return rc;
            }
        }
#endif
    } else {
        pthread_mutex_unlock(&k->tier_mu);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "missing package source for lazy prefill tier %u", tier_idx);
        }
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy  = k->fallback_policy;
    mcfg.timeout_ms       = k->timeout_ms;
    mcfg.enable_hw_baking = k->enable_hw_baking;
    mcfg.copy_pkg_blob    = false;

    memset(&loaded_entry, 0, sizeof(loaded_entry));
    rc = ort_load_and_validate_tier_model(
        k->dev, &mcfg, k->model, k->model_mmap,
        k->num_inputs, k->num_outputs, k->in_infos, k->out_infos,
        tier_mmap, NULL, 0u, te->rows, &loaded_entry, err_buf, err_cap);
    ort_pkg_mmap_release(tier_mmap);
    if (rc != LITENPU_OK) {
        pthread_mutex_unlock(&k->tier_mu);
        return rc;
    }

    if (prev_staged_mmap != NULL) {
        ort_pkg_mmap_release(prev_staged_mmap);
    }
    te->model          = loaded_entry.model;
    te->pkg_mmap       = loaded_entry.pkg_mmap;
    te->donor_mmap     = loaded_entry.donor_mmap;
    te->in_infos       = loaded_entry.in_infos;
    te->out_infos      = loaded_entry.out_infos;
    te->model_bo_bytes = loaded_entry.model_bo_bytes;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&te->loaded, true, __ATOMIC_RELEASE);
#else
    te->loaded = true;
#endif
    pthread_mutex_unlock(&k->tier_mu);
    return LITENPU_OK;
}

static int ort_ensure_sharded_tier_loaded(
    litenpu_ort_kernel_t *k,
    uint32_t              tier_idx,
    char                 *err_buf,
    size_t                err_cap)
{
    ort_tier_entry_t staged[LITENPU_ORT_MAX_SHARDS];
    ort_pkg_mmap_t *prev_staged[LITENPU_ORT_MAX_SHARDS];
    litenpu_model_cfg_t mcfg;
    uint32_t s;
    int rc = LITENPU_OK;

    if (k == NULL || k->num_shards < 2u || tier_idx >= k->num_prefill_tiers) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (ort_tier_is_loaded_acquire(k, tier_idx)) {
        return LITENPU_OK;
    }

    pthread_mutex_lock(&k->tier_mu);
    if (k->tier_loaded[tier_idx]) {
        pthread_mutex_unlock(&k->tier_mu);
        return LITENPU_OK;
    }

    memset(staged, 0, sizeof(staged));
    memset(prev_staged, 0, sizeof(prev_staged));
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy  = k->fallback_policy;
    mcfg.timeout_ms       = k->timeout_ms;
    mcfg.enable_hw_baking = k->enable_hw_baking;
    mcfg.copy_pkg_blob    = false;

    for (s = 0u; s < k->num_shards; ++s) {
        ort_shard_desc_t *sd = &k->shards[s];
        ort_tier_entry_t *te = &sd->tiers[tier_idx];
        ort_pkg_mmap_t *tier_mmap = NULL;
        char io_err[256];
        char detail[256];

        if (te->pkg_mmap != NULL) {
            tier_mmap = ort_pkg_mmap_retain(te->pkg_mmap);
            prev_staged[s] = te->pkg_mmap;
        } else if (te->open_path != NULL && te->open_path[0] != '\0') {
            io_err[0] = '\0';
            rc = ort_pkg_mmap_open_file(te->open_path, &tier_mmap, io_err, sizeof(io_err));
            if (rc != LITENPU_OK) {
                if (err_buf != NULL && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "shard %u lazy tier %u (M=%u) open failed: %.180s",
                             s, tier_idx, k->tier_rows[tier_idx], io_err);
                }
                goto fail_rollback;
            }
#ifdef LITENPU_ORT_BUILD_PLUGIN_EP
            if (te->verify_epc_hash) {
                rc = ort_epc_verify_pkg_mmap_integrity(
                    tier_mmap,
                    te->expected_pkg_bytes,
                    te->expected_pkg_crc32,
                    te->has_expected_sha256,
                    te->expected_pkg_sha256,
                    err_buf,
                    err_cap);
                if (rc != LITENPU_OK) {
                    ort_pkg_mmap_release(tier_mmap);
                    goto fail_rollback;
                }
            }
#endif
        } else {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "missing package source for shard %u lazy tier %u", s, tier_idx);
            }
            rc = LITENPU_ERR_INVALID_ARG;
            goto fail_rollback;
        }
        detail[0] = '\0';
        rc = ort_load_and_validate_tier_model(
            k->dev, &mcfg, sd->model, sd->model_mmap,
            sd->num_inputs, sd->num_outputs, sd->in_infos, sd->out_infos,
            tier_mmap, NULL, 0u, k->tier_rows[tier_idx],
            &staged[s], detail, sizeof(detail));
        ort_pkg_mmap_release(tier_mmap);
        if (rc != LITENPU_OK) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "shard %u lazy tier %u (M=%u) load failed: %.180s",
                         s, tier_idx, k->tier_rows[tier_idx],
                         (detail[0] != '\0') ? detail : ort_rc_text(rc));
            }
            goto fail_rollback;
        }
    }

    for (s = 0u; s < k->num_shards; ++s) {
        ort_tier_entry_t *te = &k->shards[s].tiers[tier_idx];
        if (prev_staged[s] != NULL) {
            ort_pkg_mmap_release(prev_staged[s]);
        }
        te->model          = staged[s].model;
        te->pkg_mmap       = staged[s].pkg_mmap;
        te->donor_mmap     = staged[s].donor_mmap;
        te->in_infos       = staged[s].in_infos;
        te->out_infos      = staged[s].out_infos;
        te->model_bo_bytes = staged[s].model_bo_bytes;
        te->loaded         = true;
    }
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&k->tier_loaded[tier_idx], true, __ATOMIC_RELEASE);
#else
    k->tier_loaded[tier_idx] = true;
#endif
    pthread_mutex_unlock(&k->tier_mu);
    return LITENPU_OK;

fail_rollback:
    for (s = 0u; s < k->num_shards; ++s) {
        ort_tier_entry_destroy(&staged[s]);
    }
    pthread_mutex_unlock(&k->tier_mu);
    return rc;
}

static int ort_kernel_create_common(
    const char                *device_uri,
    ort_pkg_mmap_t            *pkg_mmap,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    ort_pkg_mmap_t            *prefill_mmap,
    const void                *prefill_blob,
    size_t                     prefill_bytes,
    const uint32_t            *lazy_tier_rows,
    char                     **lazy_tier_open_paths,
    uint32_t                   num_lazy_tiers,
    const litenpu_model_t     *external_donor_model,
    ort_pkg_mmap_t            *external_donor_mmap,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    litenpu_ort_kernel_t *k;
    litenpu_model_cfg_t mcfg;
    ort_model_pair_bundle_t pair;
    litenpu_ort_ctx_slot_t *slot = NULL;
    uint32_t oi, t;
    int rc;

    memset(&pair, 0, sizeof(pair));
    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if ((pkg_mmap == NULL && pkg_blob == NULL) || kernel_out == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "NULL package blob or kernel output pointer");
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_lazy_tiers > LITENPU_ORT_MAX_PREFILL_TIERS) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "num_lazy_tiers exceeds LITENPU_ORT_MAX_PREFILL_TIERS");
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    *kernel_out = NULL;

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Out of memory allocating ORT kernel");
        }
        return LITENPU_ERR_NO_MEM;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        free(k);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Failed to initialize ORT kernel mutex");
        }
        return LITENPU_ERR_NO_MEM;
    }
    k->mu_init = true;
    if (pthread_cond_init(&k->cond, NULL) != 0) {
        pthread_mutex_destroy(&k->mu);
        free(k);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Failed to initialize ORT kernel condition variable");
        }
        return LITENPU_ERR_NO_MEM;
    }
    k->cond_init = true;
    if (pthread_mutex_init(&k->tier_mu, NULL) != 0) {
        pthread_cond_destroy(&k->cond);
        pthread_mutex_destroy(&k->mu);
        free(k);
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "Failed to initialize ORT kernel tier mutex");
        }
        return LITENPU_ERR_NO_MEM;
    }
    k->tier_mu_init = true;

    rc = ort_acquire_device(device_uri, &k->dev, &k->dev_entry);
    if (rc != LITENPU_OK) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "device open failed (rc=%d: %s)", rc, ort_rc_text(rc));
        }
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = fallback_policy;
    mcfg.copy_pkg_blob   = (pkg_mmap == NULL);

    rc = ort_load_and_validate_model_pair(
        k->dev, &mcfg,
        pkg_mmap, pkg_blob, pkg_bytes,
        prefill_mmap, prefill_blob, prefill_bytes,
        external_donor_model, external_donor_mmap,
        false, &pair, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        goto fail;
    }

    if (num_lazy_tiers > 0u && !pair.dynamic_row_eligible) {
        rc = LITENPU_ERR_INVALID_ARG;
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "prefill_m_tiers requires row-independent M=1 base package");
        }
        goto fail;
    }

    k->fallback_policy       = fallback_policy;
    k->timeout_ms            = mcfg.timeout_ms;
    k->enable_hw_baking      = mcfg.enable_hw_baking;
    k->batch_split_enable    = true;
    k->batch_split_max_chunk = LITENPU_ORT_MAX_BATCH_ITEMS;
    k->strip_batch_enable    = true;
    k->model                 = pair.model;
    k->model_mmap            = pair.model_mmap;
    k->donor_mmap            = pair.donor_mmap;
    k->base_model_bo_bytes   = pair.base_model_bo_bytes;
    k->num_inputs            = pair.num_inputs;
    k->num_outputs           = pair.num_outputs;
    k->dynamic_row_eligible  = pair.dynamic_row_eligible;
    k->in_infos              = pair.in_infos;
    k->out_infos             = pair.out_infos;
    if (num_lazy_tiers > 0u) {
        k->num_prefill_tiers = num_lazy_tiers;
        for (t = 0u; t < num_lazy_tiers; ++t) {
            k->prefill_tiers[t].rows   = lazy_tier_rows[t];
            k->prefill_tiers[t].loaded = false;
            if (lazy_tier_open_paths != NULL) {
                k->prefill_tiers[t].open_path = lazy_tier_open_paths[t];
                lazy_tier_open_paths[t]       = NULL;
            }
        }
    } else if (pair.has_eager_prefill) {
        k->num_prefill_tiers = 1u;
        k->prefill_tiers[0]  = pair.eager_prefill;
    }
    memset(&pair, 0, sizeof(pair));

    if (k->num_outputs > 0u) {
        if ((uint64_t)k->num_outputs * (uint64_t)sizeof(*k->out_shapes) > (uint64_t)SIZE_MAX) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output shape cache");
            }
            goto fail;
        }
        k->out_shapes = (litenpu_ort_out_shape_t *)calloc(
            (size_t)k->num_outputs, sizeof(*k->out_shapes));
        if (k->out_shapes == NULL) {
            rc = LITENPU_ERR_NO_MEM;
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Out of memory allocating ORT output shape cache");
            }
            goto fail;
        }
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            ort_fill_out_shape(&k->out_shapes[oi], &k->out_infos[oi]);
        }
    }

    rc = ort_alloc_slot(k, &slot, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    slot->next = NULL;
    slot->prev = NULL;
    slot->next_free = NULL;
    slot->in_use = false;
    k->slots = slot;
    k->free_slots = slot;
    k->idle_slots = 1u;
    *kernel_out = k;
    return LITENPU_OK;

fail:
    ort_model_pair_bundle_free(&pair);
    litenpu_ort_custom_op_destroy(k);
    return rc;
}

static int ort_kernel_create_with_prefill(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const void                *prefill_blob,
    size_t                     prefill_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    return ort_kernel_create_common(
        device_uri,
        NULL, pkg_blob, pkg_bytes,
        NULL, prefill_blob, prefill_bytes,
        NULL, NULL, 0u,
        NULL, NULL,
        fallback_policy, kernel_out, err_buf, err_cap);
}

static int ort_kernel_create_internal(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out,
    char                      *err_buf,
    size_t                     err_cap)
{
    return ort_kernel_create_with_prefill(
        device_uri, pkg_blob, pkg_bytes, NULL, 0u, fallback_policy,
        kernel_out, err_buf, err_cap);
}

int litenpu_ort_custom_op_create(
    const char                *device_uri,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out)
{
    return ort_kernel_create_internal(
        device_uri, pkg_blob, pkg_bytes, fallback_policy, kernel_out, NULL, 0u);
}

int litenpu_ort_custom_op_create_from_file_shared(
    const char                 *device_uri,
    const char                 *pkg_path,
    litenpu_fallback_policy_t   fallback_policy,
    const litenpu_ort_kernel_t *donor_kernel,
    litenpu_ort_kernel_t      **kernel_out)
{
    ort_pkg_mmap_t *pkg_mmap = NULL;
    ort_pkg_mmap_t *donor_mmap_ref = NULL;
    const litenpu_model_t *donor_model = NULL;
    litenpu_ort_kernel_t *dk = (litenpu_ort_kernel_t *)(uintptr_t)donor_kernel;
    bool donor_pinned = false;
    char *open_path = NULL;
    char io_err[256];
    char detail[256];
    int rc;

    if (pkg_path == NULL || kernel_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *kernel_out = NULL;

    open_path = ort_resolve_pkg_path(
        getenv("LITENPU_ORT_PKG_DIR"), pkg_path, false, io_err, sizeof(io_err));
    if (open_path == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = ort_pkg_mmap_open_file(open_path, &pkg_mmap, io_err, sizeof(io_err));
    free(open_path);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (dk != NULL) {
        if (!dk->mu_init) {
            ort_pkg_mmap_release(pkg_mmap);
            return LITENPU_ERR_INVALID_ARG;
        }
        pthread_mutex_lock(&dk->mu);
        if (dk->shutting_down) {
            pthread_mutex_unlock(&dk->mu);
            ort_pkg_mmap_release(pkg_mmap);
            return LITENPU_ERR_BUSY;
        }
        if (dk->num_shards >= 2u || dk->model == NULL) {
            pthread_mutex_unlock(&dk->mu);
            ort_pkg_mmap_release(pkg_mmap);
            return LITENPU_ERR_INVALID_ARG;
        }
        dk->active_computes += 1u;
        donor_pinned = true;
        donor_model = dk->model;
        donor_mmap_ref = ort_pkg_mmap_retain(dk->model_mmap);
        pthread_mutex_unlock(&dk->mu);
    }

    detail[0] = '\0';
    rc = ort_kernel_create_common(
        device_uri,
        pkg_mmap, NULL, 0u,
        NULL, NULL, 0u,
        NULL, NULL, 0u,
        donor_model, donor_mmap_ref,
        fallback_policy, kernel_out, detail, sizeof(detail));

    if (donor_pinned) {
        pthread_mutex_lock(&dk->mu);
        if (dk->active_computes > 0u) {
            dk->active_computes -= 1u;
        }
        if (dk->active_computes == 0u && dk->pending_cleanups == 0u &&
            dk->waiters > 0u && dk->cond_init) {
            pthread_cond_broadcast(&dk->cond);
        }
        pthread_mutex_unlock(&dk->mu);
    }
    ort_pkg_mmap_release(donor_mmap_ref);
    ort_pkg_mmap_release(pkg_mmap);
    return rc;
}

int litenpu_ort_custom_op_create_mtier_files(
    const char                *device_uri,
    const char                *pkg_dir,
    const char                *base_pkg_path,
    const int64_t             *prefill_tier_rows,
    const char *const         *prefill_tier_paths,
    uint32_t                   num_prefill_tiers,
    litenpu_fallback_policy_t  fallback_policy,
    litenpu_ort_kernel_t     **kernel_out)
{
    const char *eff_dir;
    uint32_t parsed_rows[LITENPU_ORT_MAX_PREFILL_TIERS];
    char *tier_open_paths[LITENPU_ORT_MAX_PREFILL_TIERS];
    char *base_open_path = NULL;
    ort_pkg_mmap_t *base_mmap = NULL;
    char io_err[256];
    char detail[256];
    uint32_t t;
    int rc;

    memset(parsed_rows, 0, sizeof(parsed_rows));
    memset(tier_open_paths, 0, sizeof(tier_open_paths));
    if (base_pkg_path == NULL || kernel_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *kernel_out = NULL;
    eff_dir = (pkg_dir != NULL && pkg_dir[0] != '\0') ? pkg_dir : getenv("LITENPU_ORT_PKG_DIR");

    if (num_prefill_tiers > 0u) {
        if (prefill_tier_rows == NULL || prefill_tier_paths == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        rc = ort_validate_prefill_m_tiers(
            prefill_tier_rows, (size_t)num_prefill_tiers, parsed_rows, detail, sizeof(detail));
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (t = 0u; t < num_prefill_tiers; ++t) {
            tier_open_paths[t] = ort_resolve_pkg_path(
                eff_dir, prefill_tier_paths[t], true, io_err, sizeof(io_err));
            if (tier_open_paths[t] == NULL) {
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
        }
    }

    base_open_path = ort_resolve_pkg_path(
        eff_dir, base_pkg_path, (num_prefill_tiers > 0u), io_err, sizeof(io_err));
    if (base_open_path == NULL) {
        rc = LITENPU_ERR_INVALID_ARG;
        goto fail;
    }
    rc = ort_pkg_mmap_open_file(base_open_path, &base_mmap, io_err, sizeof(io_err));
    free(base_open_path);
    base_open_path = NULL;
    if (rc != LITENPU_OK) {
        goto fail;
    }

    detail[0] = '\0';
    rc = ort_kernel_create_common(
        device_uri,
        base_mmap, NULL, 0u,
        NULL, NULL, 0u,
        (num_prefill_tiers > 0u) ? parsed_rows : NULL,
        (num_prefill_tiers > 0u) ? tier_open_paths : NULL,
        num_prefill_tiers,
        NULL, NULL,
        fallback_policy, kernel_out, detail, sizeof(detail));
    ort_pkg_mmap_release(base_mmap);
    base_mmap = NULL;
    if (rc != LITENPU_OK) {
        goto fail;
    }
    return LITENPU_OK;

fail:
    free(base_open_path);
    ort_pkg_mmap_release(base_mmap);
    for (t = 0u; t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
        free(tier_open_paths[t]);
    }
    return rc;
}

static bool ort_direct_compute_match_dynamic_rows(
    const litenpu_ort_kernel_t  *k,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    const litenpu_tensor_view_t *outputs,
    uint32_t                     num_out,
    int64_t                     *dyn_rows_out)
{
    uint64_t r0 = 0ULL, c0 = 0ULL;
    bool exact_static;
    uint32_t lead_ndim;
    int64_t lead_dims[LITENPU_TENSOR_MAX_DIMS];
    int64_t m_rows = 1;
    uint32_t i, d;

    if (k == NULL || inputs == NULL || outputs == NULL || dyn_rows_out == NULL ||
        k->num_shards >= 2u || !k->dynamic_row_eligible ||
        num_in == 0u || num_in != k->num_inputs || num_out != k->num_outputs ||
        k->in_infos == NULL || k->out_infos == NULL) {
        return false;
    }
    for (i = 0u; i < num_in; ++i) {
        if (inputs[i].bo != NULL || inputs[i].data == NULL ||
            inputs[i].ndim < 2u || inputs[i].ndim > LITENPU_TENSOR_MAX_DIMS) {
            return false;
        }
    }
    for (i = 0u; i < num_out; ++i) {
        if (outputs[i].bo != NULL || outputs[i].data == NULL ||
            outputs[i].ndim < 2u || outputs[i].ndim > LITENPU_TENSOR_MAX_DIMS) {
            return false;
        }
    }

    exact_static = (inputs[0].ndim == (uint32_t)k->in_infos[0].ndim);
    if (exact_static) {
        for (d = 0u; d < inputs[0].ndim; ++d) {
            if (inputs[0].shape[d] != (int64_t)k->in_infos[0].shape[d]) {
                exact_static = false;
                break;
            }
        }
    }
    if (exact_static) {
        return false;
    }
    if (!ort_io_row_geom(&k->in_infos[0], &r0, &c0) ||
        (uint64_t)inputs[0].shape[inputs[0].ndim - 1u] != c0) {
        return false;
    }

    lead_ndim = inputs[0].ndim - 1u;
    for (d = 0u; d < lead_ndim; ++d) {
        if (inputs[0].shape[d] <= 0 || m_rows > INT64_MAX / inputs[0].shape[d]) {
            return false;
        }
        lead_dims[d] = inputs[0].shape[d];
        m_rows *= lead_dims[d];
    }
    if (m_rows < 1) {
        return false;
    }
    for (i = 1u; i < num_in; ++i) {
        uint64_t ri = 0ULL, ci = 0ULL;
        if (!ort_io_row_geom(&k->in_infos[i], &ri, &ci) ||
            inputs[i].ndim != inputs[0].ndim ||
            (uint64_t)inputs[i].shape[inputs[i].ndim - 1u] != ci) {
            return false;
        }
        for (d = 0u; d < lead_ndim; ++d) {
            if (inputs[i].shape[d] != lead_dims[d]) {
                return false;
            }
        }
    }
    for (i = 0u; i < num_out; ++i) {
        uint64_t ro = 0ULL, co = 0ULL;
        if (!ort_io_row_geom(&k->out_infos[i], &ro, &co) ||
            outputs[i].ndim != inputs[0].ndim ||
            (uint64_t)outputs[i].shape[outputs[i].ndim - 1u] != co) {
            return false;
        }
        for (d = 0u; d < lead_ndim; ++d) {
            if (outputs[i].shape[d] != lead_dims[d]) {
                return false;
            }
        }
    }
    *dyn_rows_out = m_rows;
    return true;
}

int litenpu_ort_custom_op_compute(
    litenpu_ort_kernel_t        *kernel,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    litenpu_ort_ctx_slot_t *slot;
    char detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    int64_t dyn_rows = 0;
    int rc;

    if (kernel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    slot = ort_checkout_slot(kernel, &rc, detail, sizeof(detail));
    if (slot == NULL) {
        return rc;
    }
    if (ort_direct_compute_match_dynamic_rows(
            kernel, inputs, num_in, outputs, num_out, &dyn_rows)) {
        rc = ort_run_dynamic_rows_in_slot(
            kernel, slot, dyn_rows, inputs, num_in, outputs, num_out,
            stats_out, err_msg, sizeof(err_msg));
    } else {
        rc = ort_run_in_slot(
            slot, inputs, num_in, outputs, num_out, stats_out, err_msg, sizeof(err_msg));
    }
    ort_return_slot(kernel, slot, (rc != LITENPU_OK) ? err_msg : NULL);
    return rc;
}

int litenpu_ort_custom_op_compute_batch(
    litenpu_ort_kernel_t       *kernel,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_ort_ctx_slot_t *slot;
    char detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    int rc;

    if (kernel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    slot = ort_checkout_slot(kernel, &rc, detail, sizeof(detail));
    if (slot == NULL) {
        return rc;
    }
    rc = ort_run_batch_in_slot(
        slot, items, num_items, flags, stats_out, err_msg, sizeof(err_msg));
    ort_return_slot(kernel, slot, (rc != LITENPU_OK) ? err_msg : NULL);
    return rc;
}

static void ort_wrapper_fusion_cfg_destroy(ort_wrapper_fusion_cfg_t *wf)
{
    uint32_t j;

    if (wf == NULL) {
        return;
    }
    free(wf->in_bias_f32);
    free(wf->out_scales);
    free(wf->out_casts);
    if (wf->out_biases != NULL) {
        for (j = 0u; j < wf->num_outputs; ++j) {
            free(wf->out_biases[j].f32_data);
            free(wf->out_biases[j].f16_data);
        }
        free(wf->out_biases);
    }
    memset(wf, 0, sizeof(*wf));
}

void litenpu_ort_custom_op_destroy(litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_ctx_slot_t *slot;
    uint32_t s, t;

    if (kernel == NULL) {
        return;
    }
    if (kernel->mu_init) {
        pthread_mutex_lock(&kernel->mu);
        kernel->shutting_down = true;
        if (kernel->cond_init &&
            (kernel->active_computes > 0u || kernel->pending_cleanups > 0u)) {
            kernel->waiters += 1u;
            while (kernel->active_computes > 0u ||
                   kernel->pending_cleanups > 0u) {
                (void)pthread_cond_wait(&kernel->cond, &kernel->mu);
            }
            kernel->waiters -= 1u;
        }
        slot = kernel->slots;
        kernel->slots = NULL;
        kernel->free_slots = NULL;
        kernel->idle_slots = 0u;
        pthread_mutex_unlock(&kernel->mu);
    } else {
        slot = kernel->slots;
        kernel->slots = NULL;
        kernel->free_slots = NULL;
        kernel->idle_slots = 0u;
    }
    while (slot != NULL) {
        litenpu_ort_ctx_slot_t *nxt = slot->next;
        ort_destroy_single_slot(slot);
        slot = nxt;
    }
    for (s = 0u; s < LITENPU_ORT_MAX_SHARDS; ++s) {
        for (t = 0u; t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
            ort_tier_entry_destroy(&kernel->shards[s].tiers[t]);
        }
        free(kernel->shards[s].in_infos);
        free(kernel->shards[s].out_infos);
        free(kernel->shards[s].in_node_indices);
        free(kernel->shards[s].out_bindings);
        if (kernel->shards[s].model != NULL) {
            litenpu_model_destroy(kernel->shards[s].model);
            kernel->shards[s].model = NULL;
        }
        if (kernel->shards[s].model_mmap != NULL) {
            ort_pkg_mmap_release(kernel->shards[s].model_mmap);
            kernel->shards[s].model_mmap = NULL;
        }
    }
    for (t = 0u; t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
        ort_tier_entry_destroy(&kernel->prefill_tiers[t]);
    }
    ort_wrapper_fusion_cfg_destroy(&kernel->wf);
    free(kernel->out_shapes);
    kernel->out_shapes = NULL;
    free(kernel->in_infos);
    kernel->in_infos = NULL;
    free(kernel->out_infos);
    kernel->out_infos = NULL;
    if (kernel->model != NULL) {
        litenpu_model_destroy(kernel->model);
        kernel->model = NULL;
    }
    /* Release model & donor mmaps ONLY AFTER litenpu_model_destroy(kernel->model) returns. */
    if (kernel->model_mmap != NULL) {
        ort_pkg_mmap_release(kernel->model_mmap);
        kernel->model_mmap = NULL;
    }
    if (kernel->donor_mmap != NULL) {
        ort_pkg_mmap_release(kernel->donor_mmap);
        kernel->donor_mmap = NULL;
    }
    if (kernel->dev != NULL || kernel->dev_entry != NULL) {
        ort_release_device(kernel->dev, kernel->dev_entry);
        kernel->dev = NULL;
        kernel->dev_entry = NULL;
    }
    if (kernel->tier_mu_init) {
        pthread_mutex_destroy(&kernel->tier_mu);
        kernel->tier_mu_init = false;
    }
    if (kernel->cond_init) {
        pthread_cond_destroy(&kernel->cond);
        kernel->cond_init = false;
    }
    if (kernel->mu_init) {
        pthread_mutex_destroy(&kernel->mu);
        kernel->mu_init = false;
    }
    free(kernel);
}

const char *litenpu_ort_custom_op_last_error(const litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;

    if (kernel == NULL) {
        return "NULL ORT kernel";
    }
    if (k->mu_init) {
        pthread_mutex_lock(&k->mu);
        memcpy(g_ort_last_error_snapshot, k->last_error, sizeof(g_ort_last_error_snapshot));
        g_ort_last_error_snapshot[sizeof(g_ort_last_error_snapshot) - 1u] = '\0';
        pthread_mutex_unlock(&k->mu);
    } else {
        memcpy(g_ort_last_error_snapshot, k->last_error, sizeof(g_ort_last_error_snapshot));
        g_ort_last_error_snapshot[sizeof(g_ort_last_error_snapshot) - 1u] = '\0';
    }
    return g_ort_last_error_snapshot;
}

uint32_t litenpu_ort_custom_op_num_inputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_inputs : 0u;
}

uint32_t litenpu_ort_custom_op_num_outputs(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_outputs : 0u;
}

uint32_t litenpu_ort_custom_op_idle_slots(const litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;
    uint32_t idle;

    if (kernel == NULL || !k->mu_init) {
        return 0u;
    }
    pthread_mutex_lock(&k->mu);
    idle = k->idle_slots;
    pthread_mutex_unlock(&k->mu);
    return idle;
}

uint32_t litenpu_ort_custom_op_num_prefill_tiers(const litenpu_ort_kernel_t *kernel)
{
    return (kernel != NULL) ? kernel->num_prefill_tiers : 0u;
}

uint32_t litenpu_ort_custom_op_loaded_tiers_mask(const litenpu_ort_kernel_t *kernel)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;
    uint32_t mask = 0u;
    uint32_t t;

    if (kernel == NULL || !k->tier_mu_init) {
        return 0u;
    }
    pthread_mutex_lock(&k->tier_mu);
    for (t = 0u; t < k->num_prefill_tiers && t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
        bool is_loaded = (k->num_shards >= 2u)
                             ? k->tier_loaded[t]
                             : k->prefill_tiers[t].loaded;
        if (is_loaded) {
            mask |= (1u << t);
        }
    }
    pthread_mutex_unlock(&k->tier_mu);
    return mask;
}

uint32_t litenpu_ort_custom_op_tier_rows(
    const litenpu_ort_kernel_t *kernel,
    uint32_t                    tier_idx)
{
    if (kernel == NULL || tier_idx >= kernel->num_prefill_tiers ||
        tier_idx >= LITENPU_ORT_MAX_PREFILL_TIERS) {
        return 0u;
    }
    return (kernel->num_shards >= 2u)
               ? kernel->tier_rows[tier_idx]
               : kernel->prefill_tiers[tier_idx].rows;
}

uint64_t litenpu_ort_custom_op_model_bo_bytes(const litenpu_ort_kernel_t *kernel)
{
    uint64_t total = 0ULL;
    uint32_t s;

    if (kernel == NULL) {
        return 0ULL;
    }
    if (kernel->num_shards >= 2u) {
        for (s = 0u; s < kernel->num_shards; ++s) {
            total += kernel->shards[s].base_model_bo_bytes;
        }
        return total;
    }
    return kernel->base_model_bo_bytes;
}

uint64_t litenpu_ort_custom_op_tier_model_bo_bytes(
    const litenpu_ort_kernel_t *kernel,
    uint32_t                    tier_idx)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)(uintptr_t)kernel;
    uint64_t total = 0ULL;
    uint32_t s;

    if (kernel == NULL || !k->tier_mu_init ||
        tier_idx >= k->num_prefill_tiers || tier_idx >= LITENPU_ORT_MAX_PREFILL_TIERS) {
        return 0ULL;
    }
    pthread_mutex_lock(&k->tier_mu);
    if (k->num_shards >= 2u) {
        if (k->tier_loaded[tier_idx]) {
            for (s = 0u; s < k->num_shards; ++s) {
                total += k->shards[s].tiers[tier_idx].model_bo_bytes;
            }
        }
    } else if (k->prefill_tiers[tier_idx].loaded) {
        total = k->prefill_tiers[tier_idx].model_bo_bytes;
    }
    pthread_mutex_unlock(&k->tier_mu);
    return total;
}

int litenpu_ort_custom_op_get_device_info(
    const litenpu_ort_kernel_t *kernel,
    litenpu_device_info_t      *info_out)
{
    if (kernel == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (kernel->dev == NULL) {
        return LITENPU_ERR_NOT_FOUND;
    }
    return litenpu_get_device_info(kernel->dev, info_out);
}

/* ORT C API CustomOp Descriptor & Registration ------------------------------------------------- */

static char *ort_read_attr_bytes(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    size_t              *len_out)
{
    size_t len = 0u;
    OrtStatus *st;
    char *buf;

    *len_out = 0u;
    if (api == NULL || api->KernelInfoGetAttribute_string == NULL || info == NULL) {
        return NULL;
    }
    st = api->KernelInfoGetAttribute_string(info, attr_name, NULL, &len);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (len == 0u) {
        return NULL;
    }
    buf = (char *)malloc(len + 1u);
    if (buf == NULL) {
        return NULL;
    }
    st = api->KernelInfoGetAttribute_string(info, attr_name, buf, &len);
    if (st != NULL) {
        ort_release_status(api, st);
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    *len_out = len;
    return buf;
}

static char *ort_read_attr_cstr(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name)
{
    size_t len = 0u;
    char *s = ort_read_attr_bytes(api, info, attr_name, &len);

    if (s == NULL) {
        return NULL;
    }
    while (len > 0u && s[len - 1u] == '\0') {
        len -= 1u;
    }
    s[len] = '\0';
    if (len == 0u) {
        free(s);
        return NULL;
    }
    return s;
}

static int ort_parse_fallback_policy(
    const char                *val,
    litenpu_fallback_policy_t *policy_out)
{
    if (val == NULL || val[0] == '\0' ||
        strcmp(val, "disabled") == 0 || strcmp(val, "DISABLED") == 0) {
        *policy_out = LITENPU_FALLBACK_DISABLED;
        return 0;
    }
    if (strcmp(val, "auto_cpu") == 0 || strcmp(val, "auto") == 0 ||
        strcmp(val, "AUTO_CPU") == 0) {
        *policy_out = LITENPU_FALLBACK_AUTO_CPU;
        return 0;
    }
    if (strcmp(val, "force_cpu") == 0 || strcmp(val, "FORCE_CPU") == 0) {
        *policy_out = LITENPU_FALLBACK_FORCE_CPU;
        return 0;
    }
    return -1;
}

static bool ort_read_attr_i64(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    int64_t             *val_out)
{
    int64_t v = 0;
    OrtStatus *st;

    if (api == NULL || api->KernelInfoGetAttribute_int64 == NULL ||
        info == NULL || val_out == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttribute_int64(info, attr_name, &v);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    *val_out = v;
    return true;
}

static bool ort_read_attr_i64_array(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    int64_t            **vals_out,
    size_t              *count_out)
{
    size_t cnt = 0u;
    int64_t *buf;
    OrtStatus *st;

    *vals_out = NULL;
    *count_out = 0u;
    if (api == NULL || api->KernelInfoGetAttributeArray_int64 == NULL || info == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_int64(info, attr_name, NULL, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    if (cnt == 0u) {
        return true;
    }
    buf = (int64_t *)malloc(cnt * sizeof(int64_t));
    if (buf == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_int64(info, attr_name, buf, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        free(buf);
        return false;
    }
    *vals_out = buf;
    *count_out = cnt;
    return true;
}

static bool ort_read_attr_f32(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    float               *val_out)
{
#if defined(LITENPU_TEST_MOCK_ONNXRUNTIME_C_API_H)
    (void)api;
    (void)info;
    (void)attr_name;
    (void)val_out;
    return false;
#else
    float v = 0.0f;
    OrtStatus *st;

    if (api == NULL || api->KernelInfoGetAttribute_float == NULL ||
        info == NULL || val_out == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttribute_float(info, attr_name, &v);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    *val_out = v;
    return true;
#endif
}

static bool ort_read_attr_f32_array(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    float              **vals_out,
    size_t              *count_out)
{
#if defined(LITENPU_TEST_MOCK_ONNXRUNTIME_C_API_H)
    (void)api;
    (void)info;
    (void)attr_name;
    if (vals_out != NULL) {
        *vals_out = NULL;
    }
    if (count_out != NULL) {
        *count_out = 0u;
    }
    return false;
#else
    size_t cnt = 0u;
    float *buf;
    OrtStatus *st;

    *vals_out = NULL;
    *count_out = 0u;
    if (api == NULL || api->KernelInfoGetAttributeArray_float == NULL || info == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_float(info, attr_name, NULL, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        return false;
    }
    if (cnt == 0u) {
        return true;
    }
    if (cnt > SIZE_MAX / sizeof(float)) {
        return false;
    }
    buf = (float *)malloc(cnt * sizeof(float));
    if (buf == NULL) {
        return false;
    }
    st = api->KernelInfoGetAttributeArray_float(info, attr_name, buf, &cnt);
    if (st != NULL) {
        ort_release_status(api, st);
        free(buf);
        return false;
    }
    *vals_out = buf;
    *count_out = cnt;
    return true;
#endif
}

/* Adapter-Local Bit-Exact IEEE-754 FP16 <-> FP32 & G-04 Wrapper Fusion Kernels (A4.1b) --------- */

static inline uint32_t ort_f32_to_bits(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float ort_bits_to_f32(uint32_t u)
{
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline bool ort_f32_isfinite(float v)
{
    return (ort_f32_to_bits(v) & 0x7F800000u) != 0x7F800000u;
}

static inline float ort_f32_fabs(float v)
{
    return ort_simd_f32_fabs(v);
}

static inline bool ort_f16_isfinite(uint16_t h)
{
    return (h & 0x7C00u) != 0x7C00u;
}

/* Exact IEEE-754 binary16 -> binary32 matching ONNX Runtime / NumPy bit-for-bit
 * (including subnormals, +/-0, +/-Inf, and quiet NaN payload preservation). */
static inline float ort_fp16_to_fp32(uint16_t h)
{
    return ort_simd_fp16_to_fp32(h);
}

/* Exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching ONNX Runtime / NumPy
 * bit-for-bit (including subnormals, tie-to-even, overflow to +/-Inf, underflow to +/-0, NaN). */
static inline uint16_t ort_fp32_to_fp16(float f)
{
    return ort_simd_fp32_to_fp16(f);
}

static OrtStatus *ort_read_attr_wf_bias_tensor(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *attr_name,
    ONNXTensorElementDataType  expected_dtype,
    size_t                     expected_cols,
    void                     **buf_out,
    size_t                    *len_out,
    bool                      *found_out)
{
    OrtAllocator *alloc = NULL;
    OrtValue *tval = NULL;
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0u;
    size_t elem_count = 0u;
    int64_t dims[LITENPU_TENSOR_MAX_DIMS];
    void *data_ptr = NULL;
    size_t elem_bytes;
    void *copy = NULL;
    OrtStatus *st;
    char msg[256];

    *buf_out = NULL;
    *len_out = 0u;
    *found_out = false;
    if (api == NULL || info == NULL || attr_name == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid wrapper bias tensor arguments");
    }
    if (api->GetAllocatorWithDefaultOptions == NULL ||
        api->KernelInfoGetAttribute_tensor == NULL ||
        api->GetTensorTypeAndShape == NULL ||
        api->GetTensorElementType == NULL ||
        api->GetDimensionsCount == NULL ||
        api->GetDimensions == NULL ||
        api->GetTensorShapeElementCount == NULL ||
        api->GetTensorMutableData == NULL ||
        api->ReleaseTensorTypeAndShapeInfo == NULL ||
        api->ReleaseValue == NULL) {
        return ort_make_status(
            api, ORT_FAIL, "Required ORT tensor attribute APIs missing for wrapper fusion");
    }
    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (st != NULL || alloc == NULL) {
        return (st != NULL) ? st : ort_make_status(api, ORT_FAIL, "Failed to get default ORT allocator");
    }
    st = api->KernelInfoGetAttribute_tensor(info, attr_name, alloc, &tval);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (tval == NULL) {
        return NULL;
    }
    *found_out = true;

    st = api->GetTensorTypeAndShape(tval, &tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }
    st = api->GetTensorElementType(tsi, &et);
    if (st == NULL) {
        st = api->GetDimensionsCount(tsi, &ndim);
    }
    if (st == NULL) {
        st = api->GetTensorShapeElementCount(tsi, &elem_count);
    }
    if (st == NULL && ndim > 0u) {
        if (ndim > LITENPU_TENSOR_MAX_DIMS) {
            api->ReleaseTensorTypeAndShapeInfo(tsi);
            api->ReleaseValue(tval);
            snprintf(msg, sizeof(msg), "Wrapper bias tensor '%s' rank %zu exceeds limit", attr_name, ndim);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
        }
        st = api->GetDimensions(tsi, dims, ndim);
    }
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }

    if (et != expected_dtype) {
        api->ReleaseValue(tval);
        snprintf(msg, sizeof(msg),
                 "Wrapper bias tensor '%s' dtype mismatch: got %d, expected %d",
                 attr_name, (int)et, (int)expected_dtype);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    if (elem_count == 0u) {
        api->ReleaseValue(tval);
        snprintf(msg, sizeof(msg), "Wrapper bias tensor '%s' must be non-empty", attr_name);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    if (ndim == 0u) {
        if (elem_count != 1u) {
            api->ReleaseValue(tval);
            snprintf(msg, sizeof(msg), "Wrapper scalar bias tensor '%s' has invalid element count %zu",
                     attr_name, elem_count);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
        }
    } else {
        size_t d;
        for (d = 0u; d + 1u < ndim; ++d) {
            if (dims[d] != 1) {
                api->ReleaseValue(tval);
                snprintf(msg, sizeof(msg),
                         "Wrapper bias tensor '%s' must be scalar or 1D broadcastable on last axis",
                         attr_name);
                return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            }
        }
        if (dims[ndim - 1u] <= 0 || (uint64_t)dims[ndim - 1u] != (uint64_t)elem_count) {
            api->ReleaseValue(tval);
            snprintf(msg, sizeof(msg), "Wrapper bias tensor '%s' has malformed shape", attr_name);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
        }
    }
    if (expected_cols > 0u && elem_count != 1u && elem_count != expected_cols) {
        api->ReleaseValue(tval);
        snprintf(msg, sizeof(msg),
                 "Wrapper bias tensor '%s' length %zu incompatible with channel dim %zu (expected 1 or %zu)",
                 attr_name, elem_count, expected_cols, expected_cols);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    st = api->GetTensorMutableData(tval, &data_ptr);
    if (st != NULL || data_ptr == NULL) {
        api->ReleaseValue(tval);
        return (st != NULL) ? st : ort_make_status(api, ORT_FAIL, "Wrapper bias tensor data is NULL");
    }

    elem_bytes = (expected_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                     ? sizeof(float) : sizeof(uint16_t);
    if (elem_count > SIZE_MAX / elem_bytes) {
        api->ReleaseValue(tval);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "Wrapper bias tensor size overflow");
    }
    if (expected_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        size_t i;
        for (i = 0u; i < elem_count; ++i) {
            float v;
            memcpy(&v, (const uint8_t *)data_ptr + i * sizeof(float), sizeof(float));
            if (!ort_f32_isfinite(v)) {
                api->ReleaseValue(tval);
                snprintf(msg, sizeof(msg), "Non-finite value in wrapper FP32 bias tensor '%s'", attr_name);
                return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            }
        }
    } else {
        size_t i;
        for (i = 0u; i < elem_count; ++i) {
            uint16_t h;
            memcpy(&h, (const uint8_t *)data_ptr + i * sizeof(uint16_t), sizeof(uint16_t));
            if (!ort_f16_isfinite(h)) {
                api->ReleaseValue(tval);
                snprintf(msg, sizeof(msg), "Non-finite value in wrapper FP16 bias tensor '%s'", attr_name);
                return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            }
        }
    }

    copy = malloc(elem_count * elem_bytes);
    if (copy == NULL) {
        api->ReleaseValue(tval);
        return ort_make_status(api, ORT_FAIL, "Out of memory copying wrapper bias tensor");
    }
    memcpy(copy, data_ptr, elem_count * elem_bytes);
    api->ReleaseValue(tval);
    *buf_out = copy;
    *len_out = elem_count;
    return NULL;
}

static OrtStatus *ort_parse_wrapper_fusion_attrs(
    const OrtApi         *api,
    const OrtKernelInfo  *info,
    litenpu_ort_kernel_t *k)
{
    ort_wrapper_fusion_cfg_t *wf;
    int64_t wf_ver = 0;
    int64_t in_cast = 0;
    int64_t in_norm_mode = 0;
    int64_t out_denorm_mode = 0;
    int64_t out_cast = 0;
    bool has_in_norm = false;
    bool has_out_denorm = false;
    bool has_out_casts = false;
    bool has_out_scale_scalar = false;
    bool has_out_scales_arr = false;
    bool has_bias_order = false;
    float in_scale_val = 1.0f;
    float out_scale_scalar = 1.0f;
    int64_t *out_casts_arr = NULL;
    size_t out_casts_cnt = 0u;
    float *out_scales_arr = NULL;
    size_t out_scales_cnt = 0u;
    int64_t *bias_order_arr = NULL;
    size_t bias_order_cnt = 0u;
    char *in_bias_init = NULL;
    void *in_bias_raw = NULL;
    size_t in_bias_len = 0u;
    bool in_bias_found = false;
    size_t in_cols = 0u;
    uint32_t j;
    char msg[256];
    OrtStatus *st = NULL;

    if (k == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL kernel in wrapper fusion parser");
    }
    wf = &k->wf;
    memset(wf, 0, sizeof(*wf));

    /* Default-off: when `wrapper_fusion_version` is absent, skip all wrapper fusion work. */
    if (!ort_read_attr_i64(api, info, "wrapper_fusion_version", &wf_ver)) {
        return NULL;
    }
    if (wf_ver != (int64_t)LITENPU_ORT_WF_VERSION) {
        snprintf(msg, sizeof(msg),
                 "Unsupported wrapper_fusion_version=%lld (expected %d)",
                 (long long)wf_ver, LITENPU_ORT_WF_VERSION);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    if (k->num_inputs != 1u || k->num_outputs == 0u ||
        k->in_infos == NULL || k->out_infos == NULL) {
        return ort_make_status(
            api, ORT_INVALID_ARGUMENT,
            "Wrapper fusion requires single-input, >=1-output LiteNPUSubgraph");
    }
    if (k->in_infos[0].ndim >= 1u && k->in_infos[0].ndim <= 4u) {
        in_cols = (size_t)k->in_infos[0].shape[k->in_infos[0].ndim - 1u];
    }

    if (!ort_read_attr_i64(api, info, "wrapper_in_cast", &in_cast)) {
        return ort_make_status(
            api, ORT_INVALID_ARGUMENT, "Missing required attribute 'wrapper_in_cast'");
    }
    if (in_cast != (int64_t)LITENPU_ORT_WF_CAST_NONE &&
        in_cast != (int64_t)LITENPU_ORT_WF_CAST_FLOAT16) {
        snprintf(msg, sizeof(msg),
                 "Unsupported wrapper_in_cast=%lld (supported: 0=NONE, 10=FLOAT16)",
                 (long long)in_cast);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    has_in_norm = ort_read_attr_i64(api, info, "wrapper_in_norm_mode", &in_norm_mode);
    has_out_denorm = ort_read_attr_i64(api, info, "wrapper_out_denorm_mode", &out_denorm_mode);
    if (has_in_norm &&
        in_norm_mode != (int64_t)LITENPU_ORT_WF_NORM_NONE &&
        in_norm_mode != (int64_t)LITENPU_ORT_WF_NORM_ABSMAX_UNIT) {
        snprintf(msg, sizeof(msg),
                 "Unsupported wrapper_in_norm_mode=%lld (supported: 0=NONE, 1=PER_TOKEN_ABSMAX_UNIT)",
                 (long long)in_norm_mode);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    if (has_out_denorm &&
        out_denorm_mode != (int64_t)LITENPU_ORT_WF_DENORM_NONE &&
        out_denorm_mode != (int64_t)LITENPU_ORT_WF_DENORM_ALPHA_MUL) {
        snprintf(msg, sizeof(msg),
                 "Unsupported wrapper_out_denorm_mode=%lld (supported: 0=NONE, 1=PER_TOKEN_ALPHA_MUL)",
                 (long long)out_denorm_mode);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    if (out_denorm_mode != in_norm_mode) {
        snprintf(msg, sizeof(msg),
                 "wrapper_out_denorm_mode=%lld must match wrapper_in_norm_mode=%lld",
                 (long long)out_denorm_mode, (long long)in_norm_mode);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    if (in_norm_mode == (int64_t)LITENPU_ORT_WF_NORM_ABSMAX_UNIT) {
        float eps = 0.0f;
        if (!has_out_denorm ||
            !ort_read_attr_f32(api, info, "wrapper_in_norm_eps", &eps) ||
            !ort_f32_isfinite(eps) || !(eps > 0.0f)) {
            return ort_make_status(
                api, ORT_INVALID_ARGUMENT,
                "wrapper_in_norm_mode=1 requires positive finite wrapper_in_norm_eps and wrapper_out_denorm_mode=1");
        }
        wf->in_norm_eps = eps;
    }

    if (ort_read_attr_f32(api, info, "wrapper_in_scale", &in_scale_val)) {
        if (!ort_f32_isfinite(in_scale_val)) {
            return ort_make_status(api, ORT_INVALID_ARGUMENT, "Non-finite wrapper_in_scale");
        }
        wf->has_in_scale = true;
        wf->in_scale = in_scale_val;
    }

    in_bias_init = ort_read_attr_cstr(api, info, "wrapper_in_bias_init");
    st = ort_read_attr_wf_bias_tensor(
        api, info, "wrapper_in_bias_tensor",
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, in_cols,
        &in_bias_raw, &in_bias_len, &in_bias_found);
    if (st != NULL) {
        free(in_bias_init);
        goto fail;
    }
    if (in_bias_init != NULL && !in_bias_found) {
        free(in_bias_init);
        st = ort_make_status(
            api, ORT_INVALID_ARGUMENT,
            "wrapper_in_bias_init requires valid wrapper_in_bias_tensor");
        goto fail;
    }
    free(in_bias_init);
    in_bias_init = NULL;
    if (in_bias_found) {
        wf->in_bias_f32 = (float *)in_bias_raw;
        wf->in_bias_len = in_bias_len;
        in_bias_raw = NULL;
    }

    wf->num_outputs = k->num_outputs;
    wf->out_casts = (int32_t *)calloc((size_t)k->num_outputs, sizeof(*wf->out_casts));
    wf->out_biases = (ort_wf_out_bias_t *)calloc((size_t)k->num_outputs, sizeof(*wf->out_biases));
    if (wf->out_casts == NULL || wf->out_biases == NULL) {
        st = ort_make_status(api, ORT_FAIL, "Out of memory allocating wrapper fusion output config");
        goto fail;
    }

    if (!ort_read_attr_i64(api, info, "wrapper_out_cast", &out_cast)) {
        st = ort_make_status(
            api, ORT_INVALID_ARGUMENT, "Missing required attribute 'wrapper_out_cast'");
        goto fail;
    }
    if (out_cast != (int64_t)LITENPU_ORT_WF_CAST_MIXED &&
        out_cast != (int64_t)LITENPU_ORT_WF_CAST_NONE &&
        out_cast != (int64_t)LITENPU_ORT_WF_CAST_FLOAT16) {
        snprintf(msg, sizeof(msg),
                 "Unsupported wrapper_out_cast=%lld (supported: -1=MIXED, 0=NONE, 10=FLOAT16)",
                 (long long)out_cast);
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
        goto fail;
    }
    has_out_casts = ort_read_attr_i64_array(
        api, info, "wrapper_out_casts", &out_casts_arr, &out_casts_cnt);
    if (out_cast == (int64_t)LITENPU_ORT_WF_CAST_MIXED && !has_out_casts) {
        st = ort_make_status(
            api, ORT_INVALID_ARGUMENT,
            "wrapper_out_cast=-1 (MIXED) requires wrapper_out_casts array");
        goto fail;
    }
    if (has_out_casts) {
        if (out_casts_cnt != (size_t)k->num_outputs) {
            snprintf(msg, sizeof(msg),
                     "wrapper_out_casts length %zu != num_outputs %u",
                     out_casts_cnt, k->num_outputs);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            goto fail;
        }
        for (j = 0u; j < k->num_outputs; ++j) {
            int64_t cj = out_casts_arr[j];
            if (cj != (int64_t)LITENPU_ORT_WF_CAST_NONE &&
                cj != (int64_t)LITENPU_ORT_WF_CAST_FLOAT16) {
                snprintf(msg, sizeof(msg),
                         "Unsupported wrapper_out_casts[%u]=%lld (supported: 0=NONE, 10=FLOAT16)",
                         j, (long long)cj);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            if (out_cast != (int64_t)LITENPU_ORT_WF_CAST_MIXED && cj != out_cast) {
                snprintf(msg, sizeof(msg),
                         "wrapper_out_casts[%u]=%lld conflicts with uniform wrapper_out_cast=%lld",
                         j, (long long)cj, (long long)out_cast);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            wf->out_casts[j] = (int32_t)cj;
        }
    } else {
        for (j = 0u; j < k->num_outputs; ++j) {
            wf->out_casts[j] = (int32_t)out_cast;
        }
    }

    has_out_scale_scalar = ort_read_attr_f32(api, info, "wrapper_out_scale", &out_scale_scalar);
    if (has_out_scale_scalar && !ort_f32_isfinite(out_scale_scalar)) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Non-finite wrapper_out_scale");
        goto fail;
    }
    has_out_scales_arr = ort_read_attr_f32_array(
        api, info, "wrapper_out_scales", &out_scales_arr, &out_scales_cnt);
    if (has_out_scales_arr) {
        if (out_scales_cnt != (size_t)k->num_outputs) {
            snprintf(msg, sizeof(msg),
                     "wrapper_out_scales length %zu != num_outputs %u",
                     out_scales_cnt, k->num_outputs);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            goto fail;
        }
        wf->out_scales = (float *)calloc((size_t)k->num_outputs, sizeof(float));
        if (wf->out_scales == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Out of memory allocating wrapper_out_scales");
            goto fail;
        }
        for (j = 0u; j < k->num_outputs; ++j) {
            if (!ort_f32_isfinite(out_scales_arr[j])) {
                snprintf(msg, sizeof(msg), "Non-finite wrapper_out_scales[%u]", j);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            if (has_out_scale_scalar && out_scales_arr[j] != out_scale_scalar) {
                snprintf(msg, sizeof(msg),
                         "wrapper_out_scales[%u] conflicts with uniform wrapper_out_scale", j);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            wf->out_scales[j] = out_scales_arr[j];
        }
        wf->has_out_scales = true;
    } else if (has_out_scale_scalar) {
        wf->out_scales = (float *)calloc((size_t)k->num_outputs, sizeof(float));
        if (wf->out_scales == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Out of memory allocating wrapper_out_scales");
            goto fail;
        }
        for (j = 0u; j < k->num_outputs; ++j) {
            wf->out_scales[j] = out_scale_scalar;
        }
        wf->has_out_scales = true;
    }

    has_bias_order = ort_read_attr_i64_array(
        api, info, "wrapper_out_bias_order", &bias_order_arr, &bias_order_cnt);
    if (has_bias_order) {
        if (bias_order_cnt != (size_t)k->num_outputs) {
            snprintf(msg, sizeof(msg),
                     "wrapper_out_bias_order length %zu != num_outputs %u",
                     bias_order_cnt, k->num_outputs);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            goto fail;
        }
        for (j = 0u; j < k->num_outputs; ++j) {
            int64_t ord = bias_order_arr[j];
            if (ord != (int64_t)LITENPU_ORT_WF_BIAS_NONE &&
                ord != (int64_t)LITENPU_ORT_WF_BIAS_BEFORE_F32 &&
                ord != (int64_t)LITENPU_ORT_WF_BIAS_AFTER_NATIVE) {
                snprintf(msg, sizeof(msg),
                         "Unsupported wrapper_out_bias_order[%u]=%lld (supported: 0, 1, 2)",
                         j, (long long)ord);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            if (ord == (int64_t)LITENPU_ORT_WF_BIAS_AFTER_NATIVE &&
                wf->out_casts[j] == LITENPU_ORT_WF_CAST_NONE) {
                snprintf(msg, sizeof(msg),
                         "wrapper_out_bias_order[%u]=2 (AFTER_CAST_NATIVE) invalid when output %u cast is 0",
                         j, j);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            wf->out_biases[j].order = (int32_t)ord;
            if (ord != (int64_t)LITENPU_ORT_WF_BIAS_NONE) {
                char attr_t[64];
                void *braw = NULL;
                size_t blen = 0u;
                bool bfound = false;
                size_t out_cols_j = (k->out_infos[j].ndim >= 1u && k->out_infos[j].ndim <= 4u)
                                        ? (size_t)k->out_infos[j].shape[k->out_infos[j].ndim - 1u]
                                        : 0u;
                ONNXTensorElementDataType req_dt =
                    (ord == (int64_t)LITENPU_ORT_WF_BIAS_BEFORE_F32)
                        ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                        : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                snprintf(attr_t, sizeof(attr_t), "wrapper_out_bias_%u_tensor", j);
                st = ort_read_attr_wf_bias_tensor(
                    api, info, attr_t, req_dt, out_cols_j, &braw, &blen, &bfound);
                if (st != NULL) {
                    goto fail;
                }
                if (!bfound) {
                    snprintf(msg, sizeof(msg),
                             "Missing required bias tensor attribute '%s' for wrapper_out_bias_order[%u]=%lld",
                             attr_t, j, (long long)ord);
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                    goto fail;
                }
                wf->out_biases[j].len = blen;
                if (ord == (int64_t)LITENPU_ORT_WF_BIAS_BEFORE_F32) {
                    wf->out_biases[j].f32_data = (float *)braw;
                } else {
                    wf->out_biases[j].f16_data = (uint16_t *)braw;
                }
            }
        }
    } else {
        char *stray_init = ort_read_attr_cstr(api, info, "wrapper_out_bias_init");
        if (stray_init != NULL) {
            free(stray_init);
            st = ort_make_status(
                api, ORT_INVALID_ARGUMENT,
                "wrapper_out_bias_init requires wrapper_out_bias_order");
            goto fail;
        }
    }

    wf->in_cast            = (int32_t)in_cast;
    wf->in_norm_mode       = (int32_t)in_norm_mode;
    wf->out_denorm_mode    = (int32_t)out_denorm_mode;
    wf->needs_in_transform = (wf->in_cast != LITENPU_ORT_WF_CAST_NONE) ||
                             wf->has_in_scale ||
                             (wf->in_bias_f32 != NULL) ||
                             (wf->in_norm_mode != LITENPU_ORT_WF_NORM_NONE);
    wf->enabled            = true;

    free(out_casts_arr);
    free(out_scales_arr);
    free(bias_order_arr);
    return NULL;

fail:
    free(out_casts_arr);
    free(out_scales_arr);
    free(bias_order_arr);
    free(in_bias_raw);
    ort_wrapper_fusion_cfg_destroy(wf);
    return st;
}

static bool ort_ensure_f32_buf(float **buf, size_t *cap, size_t need)
{
    float *p;

    if (need == 0u || (*buf != NULL && *cap >= need)) {
        return true;
    }
    if (need > SIZE_MAX / sizeof(float)) {
        return false;
    }
    p = (float *)realloc(*buf, need * sizeof(float));
    if (p == NULL) {
        return false;
    }
    *buf = p;
    *cap = need;
    return true;
}

static size_t ort_align16_elems(size_t n)
{
    return (n + 15u) & ~(size_t)15u;
}

static bool ort_compute_row_col_geom(
    const litenpu_tensor_view_t *v,
    size_t                      *rows_out,
    size_t                      *cols_out)
{
    size_t rows = 1u;
    size_t cols;
    uint32_t d;

    if (v == NULL || rows_out == NULL || cols_out == NULL ||
        v->ndim == 0u || v->ndim > LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    if (v->shape[v->ndim - 1u] <= 0 ||
        (uint64_t)v->shape[v->ndim - 1u] > (uint64_t)SIZE_MAX) {
        return false;
    }
    cols = (size_t)v->shape[v->ndim - 1u];
    for (d = 0u; d + 1u < v->ndim; ++d) {
        int64_t dv = v->shape[d];
        if (dv <= 0 || (uint64_t)dv > (uint64_t)SIZE_MAX ||
            rows > SIZE_MAX / (size_t)dv) {
            return false;
        }
        rows *= (size_t)dv;
    }
    if (rows > SIZE_MAX / cols) {
        return false;
    }
    *rows_out = rows;
    *cols_out = cols;
    return true;
}

static void ort_wf_apply_input(
    const ort_wrapper_fusion_cfg_t *wf,
    bool                            src_is_fp16,
    const void                     *src_raw,
    float                          *dst_f32,
    float                          *alpha_f32,
    size_t                          rows,
    size_t                          cols)
{
    ort_simd_wf_apply_input(
        src_is_fp16,
        src_raw,
        dst_f32,
        alpha_f32,
        rows,
        cols,
        wf->has_in_scale,
        wf->in_scale,
        wf->in_bias_f32,
        wf->in_bias_len,
        (wf->in_norm_mode == LITENPU_ORT_WF_NORM_ABSMAX_UNIT),
        wf->in_norm_eps);
}

static void ort_wf_apply_output(
    const ort_wrapper_fusion_cfg_t *wf,
    uint32_t                        out_idx,
    bool                            dst_is_fp16,
    const float                    *src_f32,
    void                           *dst_ort,
    const float                    *alpha_f32,
    size_t                          rows,
    size_t                          cols)
{
    const bool do_denorm  = (wf->out_denorm_mode == LITENPU_ORT_WF_DENORM_ALPHA_MUL);
    const float out_scale = wf->has_out_scales ? wf->out_scales[out_idx] : 1.0f;
    const bool do_scale   = wf->has_out_scales && (out_scale != 1.0f);

    ort_simd_wf_apply_output(
        dst_is_fp16,
        src_f32,
        dst_ort,
        alpha_f32,
        rows,
        cols,
        do_denorm,
        do_scale,
        out_scale,
        wf->out_biases[out_idx].order,
        wf->out_biases[out_idx].len,
        wf->out_biases[out_idx].f32_data,
        wf->out_biases[out_idx].f16_data);
}

static OrtStatus *ort_read_attr_tensor_bytes(
    const OrtApi        *api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    uint8_t            **buf_out,
    size_t              *len_out,
    bool                *found_out)
{
    OrtAllocator *alloc = NULL;
    OrtValue *tval = NULL;
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t elem_count = 0u;
    void *data_ptr = NULL;
    uint8_t *copy = NULL;
    OrtStatus *st;

    *buf_out = NULL;
    *len_out = 0u;
    *found_out = false;
    if (api->GetAllocatorWithDefaultOptions == NULL ||
        api->KernelInfoGetAttribute_tensor == NULL ||
        api->GetTensorTypeAndShape == NULL ||
        api->GetTensorElementType == NULL ||
        api->GetTensorShapeElementCount == NULL ||
        api->GetTensorMutableData == NULL ||
        api->ReleaseTensorTypeAndShapeInfo == NULL ||
        api->ReleaseValue == NULL) {
        return NULL;
    }
    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (st != NULL || alloc == NULL) {
        return st;
    }
    st = api->KernelInfoGetAttribute_tensor(info, attr_name, alloc, &tval);
    if (st != NULL) {
        ort_release_status(api, st);
        return NULL;
    }
    if (tval == NULL) {
        return NULL;
    }
    *found_out = true;
    st = api->GetTensorTypeAndShape(tval, &tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }
    st = api->GetTensorElementType(tsi, &et);
    if (st == NULL) {
        st = api->GetTensorShapeElementCount(tsi, &elem_count);
    }
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        api->ReleaseValue(tval);
        return st;
    }
    if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || elem_count == 0u) {
        api->ReleaseValue(tval);
        return ort_make_status(
            api, ORT_INVALID_ARGUMENT,
            "LiteNPUSubgraph tensor package attribute must be a non-empty UINT8 tensor");
    }
    st = api->GetTensorMutableData(tval, &data_ptr);
    if (st != NULL || data_ptr == NULL) {
        api->ReleaseValue(tval);
        return (st != NULL) ? st : ort_make_status(api, ORT_FAIL, "Package tensor data is NULL");
    }
    copy = (uint8_t *)malloc(elem_count);
    if (copy == NULL) {
        api->ReleaseValue(tval);
        return ort_make_status(api, ORT_FAIL, "Out of memory copying package tensor");
    }
    memcpy(copy, data_ptr, elem_count);
    api->ReleaseValue(tval);
    *buf_out = copy;
    *len_out = elem_count;
    return NULL;
}

static OrtStatus *ort_try_create_from_tensor_attr(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *uri,
    litenpu_fallback_policy_t  policy,
    litenpu_ort_kernel_t     **kernel_out,
    bool                      *attr_found_out)
{
    uint8_t *base_buf = NULL;
    size_t base_len = 0u;
    uint8_t *pre_buf = NULL;
    size_t pre_len = 0u;
    bool pre_found = false;
    ort_pkg_mmap_t *base_mmap = NULL;
    ort_pkg_mmap_t *pre_mmap = NULL;
    OrtStatus *st;
    int rc;

    *attr_found_out = false;
    st = ort_read_attr_tensor_bytes(
        api, info, "litenpu_pkg_tensor", &base_buf, &base_len, attr_found_out);
    if (st != NULL || !(*attr_found_out)) {
        free(base_buf);
        return st;
    }
    st = ort_read_attr_tensor_bytes(
        api, info, "litenpu_pkg_prefill_tensor", &pre_buf, &pre_len, &pre_found);
    if (st != NULL) {
        free(base_buf);
        free(pre_buf);
        return st;
    }
    base_mmap = ort_pkg_mmap_from_owned_heap(base_buf, base_len);
    if (base_mmap == NULL) {
        free(pre_buf);
        free(base_buf);
        return ort_make_status(api, ORT_FAIL, "Out of memory wrapping package tensor");
    }
    base_buf = NULL;
    if (pre_found) {
        pre_mmap = ort_pkg_mmap_from_owned_heap(pre_buf, pre_len);
        if (pre_mmap == NULL) {
            free(pre_buf);
            ort_pkg_mmap_release(base_mmap);
            return ort_make_status(api, ORT_FAIL, "Out of memory wrapping prefill package tensor");
        }
        pre_buf = NULL;
    }
    {
        char detail[256];
        detail[0] = '\0';
        rc = ort_kernel_create_common(
            uri,
            base_mmap, NULL, 0u,
            pre_mmap, NULL, 0u,
            NULL, NULL, 0u,
            NULL, NULL,
            policy, kernel_out, detail, sizeof(detail));
        ort_pkg_mmap_release(pre_mmap);
        ort_pkg_mmap_release(base_mmap);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc), detail);
            } else {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc));
            }
            return ort_make_status(api, ORT_FAIL, msg);
        }
    }
    return NULL;
}

static bool ort_query_supports_device_only_bo(litenpu_device_t *dev)
{
    litenpu_bo_alloc_caps_t caps;

    if (dev == NULL) {
        return false;
    }
    memset(&caps, 0, sizeof(caps));
    if (litenpu_bo_alloc_caps(dev, &caps) != LITENPU_OK) {
        return false;
    }
    return ((caps.supported_alloc_flags & (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) &&
           ((caps.caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u) &&
           ((caps.caps & (uint32_t)LITENPU_BO_CAP_BO_RW) != 0u);
}

static OrtStatus *ort_create_sharded_kernel_v2(
    const OrtApi              *api,
    const OrtKernelInfo       *info,
    const char                *uri,
    litenpu_fallback_policy_t  policy,
    uint32_t                   num_shards,
    bool                       batch_split_enable,
    uint32_t                   batch_split_max_chunk,
    bool                       strip_batch_enable,
    litenpu_ort_kernel_t     **kernel_out)
{
    int64_t *in_offsets = NULL;
    int64_t *in_indices = NULL;
    int64_t *out_offsets = NULL;
    int64_t *out_map = NULL;
    int64_t *mtier_vals = NULL;
    size_t in_off_cnt = 0u, in_idx_cnt = 0u, out_off_cnt = 0u, out_map_cnt = 0u;
    size_t mtier_cnt = 0u;
    bool has_mtiers = false;
    uint32_t parsed_tier_rows[LITENPU_ORT_MAX_PREFILL_TIERS];
    const char *pkg_dir = getenv("LITENPU_ORT_PKG_DIR");
    litenpu_ort_kernel_t *k = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_ort_ctx_slot_t *slot = NULL;
    uint32_t max_node_in = 0u;
    uint32_t max_node_out = 0u;
    uint32_t s, t;
    bool has_any_prefill = false;
    uint32_t common_pre_rows = 0u;
    char detail[256];
    OrtStatus *st = NULL;
    int rc = LITENPU_OK;

    *kernel_out = NULL;
    detail[0] = '\0';
    memset(parsed_tier_rows, 0, sizeof(parsed_tier_rows));

    if (num_shards < 2u || num_shards > LITENPU_ORT_MAX_SHARDS) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "num_shards out of range [2, 8]");
    }
    if (!ort_read_attr_i64_array(api, info, "shard_in_offsets", &in_offsets, &in_off_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_in_indices", &in_indices, &in_idx_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_out_offsets", &out_offsets, &out_off_cnt) ||
        !ort_read_attr_i64_array(api, info, "shard_out_map", &out_map, &out_map_cnt)) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Missing shard IO map attributes");
        goto fail;
    }
    if (in_off_cnt != (size_t)num_shards + 1u ||
        out_off_cnt != (size_t)num_shards + 1u ||
        in_offsets[0] != 0 || out_offsets[0] != 0 ||
        in_offsets[num_shards] < 0 || out_offsets[num_shards] < 0 ||
        (out_map_cnt % (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN) != 0u ||
        (size_t)in_offsets[num_shards] != in_idx_cnt ||
        (size_t)out_offsets[num_shards] != (out_map_cnt / (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN)) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Malformed shard IO offset arrays");
        goto fail;
    }

    has_mtiers = ort_read_attr_i64_array(api, info, "prefill_m_tiers", &mtier_vals, &mtier_cnt);
    if (has_mtiers) {
        rc = ort_validate_prefill_m_tiers(
            mtier_vals, mtier_cnt, parsed_tier_rows, detail, sizeof(detail));
        if (rc != LITENPU_OK) {
            st = ort_make_status(
                api, ORT_INVALID_ARGUMENT,
                (detail[0] != '\0') ? detail : "Invalid prefill_m_tiers attribute");
            goto fail;
        }
    }

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        st = ort_make_status(api, ORT_FAIL, "Out of memory allocating sharded ORT kernel");
        goto fail;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        st = ort_make_status(api, ORT_FAIL, "Failed to initialize ORT kernel mutex");
        goto fail;
    }
    k->mu_init = true;
    if (pthread_cond_init(&k->cond, NULL) != 0) {
        st = ort_make_status(api, ORT_FAIL, "Failed to initialize ORT kernel condvar");
        goto fail;
    }
    k->cond_init = true;
    if (pthread_mutex_init(&k->tier_mu, NULL) != 0) {
        st = ort_make_status(api, ORT_FAIL, "Failed to initialize ORT kernel tier mutex");
        goto fail;
    }
    k->tier_mu_init = true;

    rc = ort_acquire_device(uri, &k->dev, &k->dev_entry);
    if (rc != LITENPU_OK) {
        char msg[256];
        snprintf(msg, sizeof(msg), "sharded device open failed (rc=%d: %s)", rc, ort_rc_text(rc));
        st = ort_make_status(api, ORT_FAIL, msg);
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy     = policy;
    mcfg.copy_pkg_blob       = false;
    k->fallback_policy       = policy;
    k->timeout_ms            = mcfg.timeout_ms;
    k->enable_hw_baking      = mcfg.enable_hw_baking;
    k->batch_split_enable    = batch_split_enable;
    k->batch_split_max_chunk = batch_split_max_chunk;
    k->strip_batch_enable    = strip_batch_enable;
    k->num_shards            = num_shards;
    k->supports_device_only_bo = ort_query_supports_device_only_bo(k->dev);
    k->dynamic_row_eligible  = true;

    for (s = 0u; s < num_shards; ++s) {
        ort_shard_desc_t *sd = &k->shards[s];
        ort_model_pair_bundle_t pair;
        char attr_t[64], attr_p[64], attr_pt[64], attr_pp[64];
        uint8_t *pkg_buf = NULL, *pre_buf = NULL;
        size_t pkg_len = 0u, pre_len = 0u;
        ort_pkg_mmap_t *pkg_mmap = NULL;
        ort_pkg_mmap_t *pre_mmap = NULL;
        bool pkg_found = false, pre_found = false;
        int64_t in_b = in_offsets[s], in_e = in_offsets[s + 1u];
        int64_t out_b = out_offsets[s], out_e = out_offsets[s + 1u];
        uint32_t j;

        if (in_b < 0 || in_e < in_b || out_b < 0 || out_e < out_b) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid monotonic shard IO offsets");
            goto fail;
        }
        snprintf(attr_t,  sizeof(attr_t),  "shard_%u_pkg_tensor", s);
        snprintf(attr_p,  sizeof(attr_p),  "shard_%u_pkg_path", s);
        snprintf(attr_pt, sizeof(attr_pt), "shard_%u_prefill_tensor", s);
        snprintf(attr_pp, sizeof(attr_pp), "shard_%u_prefill_path", s);

        st = ort_read_attr_tensor_bytes(api, info, attr_t, &pkg_buf, &pkg_len, &pkg_found);
        if (st != NULL) {
            free(pkg_buf);
            goto fail;
        }
        if (pkg_found) {
            pkg_mmap = ort_pkg_mmap_from_owned_heap(pkg_buf, pkg_len);
            if (pkg_mmap == NULL) {
                free(pkg_buf);
                st = ort_make_status(api, ORT_FAIL, "Out of memory wrapping shard package tensor");
                goto fail;
            }
            pkg_buf = NULL;
        } else {
            char *pstr = ort_read_attr_cstr(api, info, attr_p);
            char *open_p = NULL;
            char io_err[256];
            if (pstr == NULL) {
                char msg[160];
                snprintf(msg, sizeof(msg), "Missing shard %u package attribute", s);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            open_p = ort_resolve_pkg_path(pkg_dir, pstr, has_mtiers, io_err, sizeof(io_err));
            free(pstr);
            if (open_p == NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg), "shard %u pkg path invalid: %s", s, io_err);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
            rc = ort_pkg_mmap_open_file(open_p, &pkg_mmap, io_err, sizeof(io_err));
            free(open_p);
            if (rc != LITENPU_OK) {
                char msg[512];
                snprintf(msg, sizeof(msg), "shard %u pkg load failed: %s", s, io_err);
                st = ort_make_status(api, ORT_FAIL, msg);
                goto fail;
            }
        }

        if (has_mtiers) {
            /* Lazy on-demand multi-M tiers: validate & store resolved relative paths ONLY;
             * do NOT eagerly open shard_{s}_prefill_path or shard_{s}_tier_{t}_path! */
            char extra_attr[64];
            char *extra_val;
            for (t = 0u; t < (uint32_t)mtier_cnt; ++t) {
                char attr_tier[64];
                char *tstr;
                char *topen;
                char io_err[256];
                snprintf(attr_tier, sizeof(attr_tier), "shard_%u_tier_%u_path", s, t);
                tstr = ort_read_attr_cstr(api, info, attr_tier);
                if (tstr == NULL) {
                    char msg[192];
                    snprintf(msg, sizeof(msg), "Missing required multi-M attribute '%s'", attr_tier);
                    ort_pkg_mmap_release(pkg_mmap);
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                    goto fail;
                }
                topen = ort_resolve_pkg_path(pkg_dir, tstr, true, io_err, sizeof(io_err));
                free(tstr);
                if (topen == NULL) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "Invalid '%s': %s", attr_tier, io_err);
                    ort_pkg_mmap_release(pkg_mmap);
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                    goto fail;
                }
                sd->tiers[t].rows      = parsed_tier_rows[t];
                sd->tiers[t].open_path = topen;
                sd->tiers[t].loaded    = false;
            }
            snprintf(extra_attr, sizeof(extra_attr), "shard_%u_tier_%zu_path", s, mtier_cnt);
            extra_val = ort_read_attr_cstr(api, info, extra_attr);
            if (extra_val != NULL) {
                char msg[192];
                free(extra_val);
                snprintf(msg, sizeof(msg),
                         "Unexpected extra tier path '%s' exceeds prefill_m_tiers length %zu",
                         extra_attr, mtier_cnt);
                ort_pkg_mmap_release(pkg_mmap);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail;
            }
        } else {
            /* Legacy single-prefill path: eager load + validation via mmap + copy_pkg_blob=false. */
            st = ort_read_attr_tensor_bytes(api, info, attr_pt, &pre_buf, &pre_len, &pre_found);
            if (st != NULL) {
                ort_pkg_mmap_release(pkg_mmap);
                free(pre_buf);
                goto fail;
            }
            if (pre_found) {
                pre_mmap = ort_pkg_mmap_from_owned_heap(pre_buf, pre_len);
                if (pre_mmap == NULL) {
                    free(pre_buf);
                    ort_pkg_mmap_release(pkg_mmap);
                    st = ort_make_status(api, ORT_FAIL, "Out of memory wrapping shard prefill tensor");
                    goto fail;
                }
                pre_buf = NULL;
            } else {
                char *ppstr = ort_read_attr_cstr(api, info, attr_pp);
                if (ppstr != NULL) {
                    char io_err[256];
                    char *open_pp = ort_resolve_pkg_path(pkg_dir, ppstr, false, io_err, sizeof(io_err));
                    free(ppstr);
                    if (open_pp == NULL) {
                        char msg[512];
                        snprintf(msg, sizeof(msg), "shard %u prefill path invalid: %s", s, io_err);
                        ort_pkg_mmap_release(pkg_mmap);
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                        goto fail;
                    }
                    rc = ort_pkg_mmap_open_file(open_pp, &pre_mmap, io_err, sizeof(io_err));
                    free(open_pp);
                    if (rc != LITENPU_OK) {
                        char msg[512];
                        snprintf(msg, sizeof(msg), "shard %u prefill load failed: %s", s, io_err);
                        ort_pkg_mmap_release(pkg_mmap);
                        st = ort_make_status(api, ORT_FAIL, msg);
                        goto fail;
                    }
                    pre_found = true;
                }
            }

            if (s == 0u) {
                has_any_prefill = pre_found;
            } else if (pre_found != has_any_prefill) {
                ort_pkg_mmap_release(pkg_mmap);
                ort_pkg_mmap_release(pre_mmap);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "All shards must match prefill presence");
                goto fail;
            }
        }

        detail[0] = '\0';
        rc = ort_load_and_validate_model_pair(
            k->dev, &mcfg,
            pkg_mmap, NULL, 0u,
            pre_mmap, NULL, 0u,
            NULL, NULL,
            true, &pair, detail, sizeof(detail));
        ort_pkg_mmap_release(pkg_mmap);
        ort_pkg_mmap_release(pre_mmap);
        if (rc != LITENPU_OK) {
            char msg[384];
            OrtErrorCode code = (rc == LITENPU_ERR_INVALID_ARG) ? ORT_INVALID_ARGUMENT : ORT_FAIL;
            snprintf(msg, sizeof(msg), "shard %u load failed: %s",
                     s, (detail[0] != '\0') ? detail : ort_rc_text(rc));
            st = ort_make_status(api, code, msg);
            goto fail;
        }

        sd->model               = pair.model;
        sd->model_mmap          = pair.model_mmap;
        sd->base_model_bo_bytes = pair.base_model_bo_bytes;
        sd->num_inputs          = pair.num_inputs;
        sd->num_outputs         = pair.num_outputs;
        sd->in_infos            = pair.in_infos;
        sd->out_infos           = pair.out_infos;
        if (!has_mtiers && pair.has_eager_prefill) {
            sd->tiers[0] = pair.eager_prefill;
        }
        if (!pair.dynamic_row_eligible) {
            k->dynamic_row_eligible = false;
        }
        memset(&pair, 0, sizeof(pair));

        if ((int64_t)sd->num_inputs != (in_e - in_b) ||
            (int64_t)sd->num_outputs != (out_e - out_b)) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Shard model IO count mismatches shard map");
            goto fail;
        }
        sd->in_node_indices = (uint32_t *)calloc(sd->num_inputs, sizeof(*sd->in_node_indices));
        sd->out_bindings    = (ort_shard_out_binding_t *)calloc(sd->num_outputs, sizeof(*sd->out_bindings));
        if (!sd->in_node_indices || !sd->out_bindings) {
            st = ort_make_status(api, ORT_FAIL, "Out of memory allocating shard IO bindings");
            goto fail;
        }
        for (j = 0u; j < sd->num_inputs; ++j) {
            int64_t ni = in_indices[(size_t)in_b + j];
            if (ni < 0 || ni > 1024) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard input index");
                goto fail;
            }
            sd->in_node_indices[j] = (uint32_t)ni;
            if ((uint32_t)ni + 1u > max_node_in) {
                max_node_in = (uint32_t)ni + 1u;
            }
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            size_t base_m = ((size_t)out_b + j) * (size_t)LITENPU_ORT_OUT_MAP_TUPLE_LEN;
            ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            if (out_map[base_m + 0u] < 0 || out_map[base_m + 0u] > 1024) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard node_out_idx");
                goto fail;
            }
            ob->node_out_idx = (uint32_t)out_map[base_m + 0u];
            ob->map_mode     = (int32_t)out_map[base_m + 1u];
            ob->axis         = (int32_t)out_map[base_m + 2u];
            ob->slice_offset = out_map[base_m + 3u];
            ob->slice_extent = out_map[base_m + 4u];
            if (ob->map_mode != LITENPU_ORT_OUT_MAP_WHOLE &&
                ob->map_mode != LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unsupported shard map_mode");
                goto fail;
            }
            if (ob->node_out_idx + 1u > max_node_out) {
                max_node_out = ob->node_out_idx + 1u;
            }
            if (ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                int32_t ax = (ob->axis < 0) ? ((int32_t)sd->out_infos[j].ndim + ob->axis) : ob->axis;
                if (ax < 0 || ax >= (int32_t)sd->out_infos[j].ndim ||
                    ax != (int32_t)sd->out_infos[j].ndim - 1) {
                    k->dynamic_row_eligible = false;
                }
            }
        }
        if (!has_mtiers && pre_found) {
            if (s == 0u) {
                common_pre_rows = sd->tiers[0].rows;
            } else if (sd->tiers[0].rows != common_pre_rows) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "shard prefill_rows mismatch across shards");
                goto fail;
            }
        }
    }

    if (max_node_in == 0u || max_node_out == 0u) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sharded kernel has zero inputs or outputs");
        goto fail;
    }
    if ((has_any_prefill || has_mtiers) && !k->dynamic_row_eligible) {
        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sharded prefill requires M=1 row-independent shards");
        goto fail;
    }
    k->num_inputs  = max_node_in;
    k->num_outputs = max_node_out;
    if (has_mtiers) {
        k->num_prefill_tiers = (uint32_t)mtier_cnt;
        for (t = 0u; t < (uint32_t)mtier_cnt; ++t) {
            k->tier_rows[t]   = parsed_tier_rows[t];
            k->tier_loaded[t] = false;
        }
    } else if (has_any_prefill) {
        k->num_prefill_tiers = 1u;
        k->tier_rows[0]      = common_pre_rows;
        k->tier_loaded[0]    = true;
    }
    k->in_infos     = (litenpu_io_info_t *)calloc(k->num_inputs, sizeof(*k->in_infos));
    k->out_infos    = (litenpu_io_info_t *)calloc(k->num_outputs, sizeof(*k->out_infos));
    k->out_shapes   = (litenpu_ort_out_shape_t *)calloc(k->num_outputs, sizeof(*k->out_shapes));
    if (!k->in_infos || !k->out_infos || !k->out_shapes) {
        st = ort_make_status(api, ORT_FAIL, "Out of memory allocating sharded node IO metadata");
        goto fail;
    }

    /* Populate node-level input infos and validate shared inputs are geometry/quant compatible. */
    {
        uint32_t ni;
        for (ni = 0u; ni < k->num_inputs; ++ni) {
            bool seen = false;
            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_inputs; ++j) {
                    if (sd->in_node_indices[j] != ni) {
                        continue;
                    }
                    if (!seen) {
                        k->in_infos[ni] = sd->in_infos[j];
                        seen = true;
                    } else if (sd->in_infos[j].ndim != k->in_infos[ni].ndim ||
                               sd->in_infos[j].byte_size != k->in_infos[ni].byte_size) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Shared shard input shape mismatch");
                        goto fail;
                    }
                }
            }
            if (!seen) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unmapped node input in shard_in_indices");
                goto fail;
            }
        }
    }

    /* Populate node-level output infos/shapes and verify exact contiguous slice coverage. */
    {
        uint32_t oi;
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            bool have_any = false;
            int32_t oi_mode = -1;
            int32_t oi_axis = -1;
            uint32_t whole_cnt = 0u;
            int64_t iv_off[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            int64_t iv_end[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            uint32_t iv_cnt = 0u;

            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_outputs; ++j) {
                    const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
                    const litenpu_io_info_t *info_j = &sd->out_infos[j];
                    if (ob->node_out_idx != oi) {
                        continue;
                    }
                    if (!have_any) {
                        k->out_infos[oi] = *info_j;
                        oi_mode = ob->map_mode;
                        have_any = true;
                    } else if (ob->map_mode != oi_mode) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Mixed WHOLE and SLICE_AXIS on same output");
                        goto fail;
                    }
                    if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                        whole_cnt += 1u;
                    } else {
                        int32_t ax = (ob->axis < 0) ? ((int32_t)info_j->ndim + ob->axis) : ob->axis;
                        uint32_t d;
                        if (ax < 0 || ax >= (int32_t)info_j->ndim ||
                            ob->slice_offset < 0 || ob->slice_extent <= 0 ||
                            ob->slice_offset > (INT64_MAX - ob->slice_extent) ||
                            (int64_t)info_j->shape[ax] != ob->slice_extent ||
                            iv_cnt >= (uint32_t)(LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO)) {
                            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid shard output slice bounds");
                            goto fail;
                        }
                        if (oi_axis < 0) {
                            oi_axis = ax;
                        } else if (ax != oi_axis || info_j->ndim != k->out_infos[oi].ndim ||
                                   !ort_io_quant_compatible(&k->out_infos[oi], info_j)) {
                            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Incompatible sliced shard outputs");
                            goto fail;
                        }
                        for (d = 0u; d < info_j->ndim; ++d) {
                            if ((int32_t)d != ax && info_j->shape[d] != k->out_infos[oi].shape[d]) {
                                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output non-axis dim mismatch");
                                goto fail;
                            }
                        }
                        iv_off[iv_cnt] = ob->slice_offset;
                        iv_end[iv_cnt] = ob->slice_offset + ob->slice_extent;
                        iv_cnt += 1u;
                    }
                }
            }
            if (!have_any) {
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Unmapped node output in shard_out_map");
                goto fail;
            }
            if (oi_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                if (whole_cnt != 1u) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "WHOLE output mapped by != 1 shard");
                    goto fail;
                }
            } else {
                uint32_t eb = litenpu_adapter_dtype_elem_bytes(k->out_infos[oi].dtype);
                uint64_t elems = 1ULL;
                int64_t cursor = 0;
                uint32_t a, b, d;
                /* Sort slice intervals and verify exact [0 .. total) partition (no gap/overlap). */
                for (a = 0u; a < iv_cnt; ++a) {
                    for (b = a + 1u; b < iv_cnt; ++b) {
                        if (iv_off[b] < iv_off[a]) {
                            int64_t to = iv_off[a], te = iv_end[a];
                            iv_off[a] = iv_off[b]; iv_end[a] = iv_end[b];
                            iv_off[b] = to;        iv_end[b] = te;
                        }
                    }
                }
                for (a = 0u; a < iv_cnt; ++a) {
                    if (iv_off[a] != cursor || iv_end[a] <= cursor) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Output slices have gap or overlap");
                        goto fail;
                    }
                    cursor = iv_end[a];
                }
                if (eb == 0u || cursor <= 0 || cursor > 0xFFFFFFFFLL) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid sliced output extent");
                    goto fail;
                }
                k->out_infos[oi].shape[oi_axis] = (uint32_t)cursor;
                for (d = 0u; d < k->out_infos[oi].ndim; ++d) {
                    uint64_t dim_v = (uint64_t)k->out_infos[oi].shape[d];
                    if (dim_v == 0ULL || elems > (0xFFFFFFFFULL / dim_v)) {
                        st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output element count overflow");
                        goto fail;
                    }
                    elems *= dim_v;
                }
                if (elems > (0xFFFFFFFFULL / (uint64_t)eb)) {
                    st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Sliced output byte_size overflow");
                    goto fail;
                }
                k->out_infos[oi].byte_size = (uint32_t)(elems * (uint64_t)eb);
            }
            ort_fill_out_shape(&k->out_shapes[oi], &k->out_infos[oi]);
        }
    }

    rc = ort_alloc_slot(k, &slot, detail, sizeof(detail));
    if (rc != LITENPU_OK) {
        char msg[384];
        snprintf(msg, sizeof(msg), "sharded slot alloc failed: %s",
                 (detail[0] != '\0') ? detail : ort_rc_text(rc));
        st = ort_make_status(api, ORT_FAIL, msg);
        goto fail;
    }
    k->slots = slot;
    k->free_slots = slot;
    k->idle_slots = 1u;
    k->ort_api = api;
    *kernel_out = k;
    free(mtier_vals);
    free(in_offsets);
    free(in_indices);
    free(out_offsets);
    free(out_map);
    return NULL;

fail:
    free(mtier_vals);
    free(in_offsets);
    free(in_indices);
    free(out_offsets);
    free(out_map);
    if (k != NULL) {
        litenpu_ort_custom_op_destroy(k);
    }
    return st;
}

static OrtStatus *ORT_API_CALL ort_create_kernel_v2(
    const OrtCustomOp   *op,
    const OrtApi        *api,
    const OrtKernelInfo *info,
    void               **kernel_out)
{
    char *uri = NULL;
    char *policy_str = NULL;
    char *blob = NULL;
    char *pkg_path = NULL;
    char *prefill_path = NULL;
    int64_t *mtier_vals = NULL;
    size_t mtier_cnt = 0u;
    bool has_mtiers = false;
    uint32_t parsed_tier_rows[LITENPU_ORT_MAX_PREFILL_TIERS];
    char *tier_open_paths[LITENPU_ORT_MAX_PREFILL_TIERS];
    size_t blob_len = 0u;
    litenpu_fallback_policy_t policy = LITENPU_FALLBACK_DISABLED;
    litenpu_ort_kernel_t *k = NULL;
    bool tensor_attr_found = false;
    bool batch_split_enable = true;
    uint32_t batch_split_max_chunk = LITENPU_ORT_MAX_BATCH_ITEMS;
    bool strip_batch_enable = true;
    int64_t attr_i64 = 0;
    OrtStatus *st = NULL;
    uint32_t t;
    int rc;

    (void)op;
    memset(parsed_tier_rows, 0, sizeof(parsed_tier_rows));
    memset(tier_open_paths, 0, sizeof(tier_open_paths));
    if (api == NULL || info == NULL || kernel_out == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "Invalid ORT kernel creation arguments");
    }
    *kernel_out = NULL;

    uri = ort_read_attr_cstr(api, info, "device_uri");
    policy_str = ort_read_attr_cstr(api, info, "fallback_policy");
    if (ort_parse_fallback_policy(policy_str, &policy) != 0) {
        char msg[160];
        snprintf(msg, sizeof(msg), "Unsupported LiteNPUSubgraph fallback_policy: '%s'", policy_str);
        free(policy_str);
        free(uri);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }
    free(policy_str);

    if (ort_read_attr_i64(api, info, "batch_split_enable", &attr_i64)) {
        batch_split_enable = (attr_i64 != 0);
    }
    if (ort_read_attr_i64(api, info, "batch_split_max_chunk", &attr_i64)) {
        if (attr_i64 <= 0) {
            free(uri);
            return ort_make_status(api, ORT_INVALID_ARGUMENT,
                                   "batch_split_max_chunk must be >= 1");
        }
        batch_split_max_chunk = (attr_i64 > (int64_t)LITENPU_ORT_MAX_BATCH_ITEMS)
                                    ? (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS
                                    : (uint32_t)attr_i64;
    }
    if (ort_read_attr_i64(api, info, "strip_batch_enable", &attr_i64)) {
        strip_batch_enable = (attr_i64 != 0);
    }
    if (ort_read_attr_i64(api, info, "num_shards", &attr_i64) && attr_i64 >= 2) {
        if (attr_i64 > (int64_t)LITENPU_ORT_MAX_SHARDS) {
            free(uri);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, "num_shards exceeds LITENPU_ORT_MAX_SHARDS");
        }
        st = ort_create_sharded_kernel_v2(
            api, info, uri, policy, (uint32_t)attr_i64,
            batch_split_enable, batch_split_max_chunk, strip_batch_enable, &k);
        free(uri);
        if (st != NULL) {
            return st;
        }
        goto finalize_kernel;
    }

    has_mtiers = ort_read_attr_i64_array(api, info, "prefill_m_tiers", &mtier_vals, &mtier_cnt);
    if (has_mtiers) {
        const char *pkg_dir = getenv("LITENPU_ORT_PKG_DIR");
        char detail[256];
        char io_err[256];
        char extra_attr[64];
        char *extra_val;
        char *base_open_path = NULL;
        ort_pkg_mmap_t *base_mmap = NULL;

        detail[0] = '\0';
        rc = ort_validate_prefill_m_tiers(
            mtier_vals, mtier_cnt, parsed_tier_rows, detail, sizeof(detail));
        free(mtier_vals);
        mtier_vals = NULL;
        if (rc != LITENPU_OK) {
            free(uri);
            return ort_make_status(
                api, ORT_INVALID_ARGUMENT,
                (detail[0] != '\0') ? detail : "Invalid prefill_m_tiers attribute");
        }

        for (t = 0u; t < (uint32_t)mtier_cnt; ++t) {
            char attr_tier[64];
            char *tstr;
            snprintf(attr_tier, sizeof(attr_tier), "litenpu_pkg_tier_%u_path", t);
            tstr = ort_read_attr_cstr(api, info, attr_tier);
            if (tstr == NULL) {
                char msg[192];
                snprintf(msg, sizeof(msg), "Missing required multi-M attribute '%s'", attr_tier);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail_mtier_single;
            }
            tier_open_paths[t] = ort_resolve_pkg_path(pkg_dir, tstr, true, io_err, sizeof(io_err));
            free(tstr);
            if (tier_open_paths[t] == NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg), "Invalid '%s': %s", attr_tier, io_err);
                st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
                goto fail_mtier_single;
            }
        }
        snprintf(extra_attr, sizeof(extra_attr), "litenpu_pkg_tier_%zu_path", mtier_cnt);
        extra_val = ort_read_attr_cstr(api, info, extra_attr);
        if (extra_val != NULL) {
            char msg[192];
            free(extra_val);
            snprintf(msg, sizeof(msg),
                     "Unexpected extra tier path '%s' exceeds prefill_m_tiers length %zu",
                     extra_attr, mtier_cnt);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            goto fail_mtier_single;
        }

        pkg_path = ort_read_attr_cstr(api, info, "litenpu_pkg_path");
        if (pkg_path == NULL) {
            st = ort_make_status(
                api, ORT_INVALID_ARGUMENT,
                "prefill_m_tiers requires external base litenpu_pkg_path attribute");
            goto fail_mtier_single;
        }
        base_open_path = ort_resolve_pkg_path(pkg_dir, pkg_path, true, io_err, sizeof(io_err));
        free(pkg_path);
        pkg_path = NULL;
        if (base_open_path == NULL) {
            char msg[512];
            snprintf(msg, sizeof(msg), "Invalid litenpu_pkg_path: %s", io_err);
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            goto fail_mtier_single;
        }
        rc = ort_pkg_mmap_open_file(base_open_path, &base_mmap, io_err, sizeof(io_err));
        free(base_open_path);
        base_open_path = NULL;
        if (rc != LITENPU_OK) {
            char msg[512];
            snprintf(msg, sizeof(msg), "LiteNPUSubgraph litenpu_pkg_path load failed: %s", io_err);
            st = ort_make_status(api, ORT_FAIL, msg);
            goto fail_mtier_single;
        }

        detail[0] = '\0';
        rc = ort_kernel_create_common(
            uri,
            base_mmap, NULL, 0u,
            NULL, NULL, 0u,
            parsed_tier_rows, tier_open_paths, (uint32_t)mtier_cnt,
            NULL, NULL,
            policy, &k, detail, sizeof(detail));
        ort_pkg_mmap_release(base_mmap);
        base_mmap = NULL;
        if (rc != LITENPU_OK) {
            char msg[512];
            OrtErrorCode code = (rc == LITENPU_ERR_INVALID_ARG) ? ORT_INVALID_ARGUMENT : ORT_FAIL;
            if (detail[0] != '\0') {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc), detail);
            } else {
                snprintf(
                    msg, sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc, ort_rc_text(rc));
            }
            st = ort_make_status(api, code, msg);
            goto fail_mtier_single;
        }

        free(uri);
        goto finalize_kernel;

    fail_mtier_single:
        for (t = 0u; t < LITENPU_ORT_MAX_PREFILL_TIERS; ++t) {
            free(tier_open_paths[t]);
        }
        free(pkg_path);
        free(uri);
        return st;
    }

    st = ort_try_create_from_tensor_attr(
        api, info, uri, policy, &k, &tensor_attr_found);
    if (st != NULL) {
        free(uri);
        return st;
    }
    if (tensor_attr_found) {
        free(uri);
        goto finalize_kernel;
    }

    blob = ort_read_attr_bytes(api, info, "litenpu_pkg_blob", &blob_len);
    if (blob != NULL && blob_len > 0u) {
        /* Real ORT KernelInfoGetAttribute_string appends a trailing NUL byte to size. */
        char detail[192];
        detail[0] = '\0';
        if (blob_len > 1u && blob[blob_len - 1u] == '\0') {
            rc = ort_kernel_create_internal(
                uri, blob, blob_len - 1u, policy, &k, detail, sizeof(detail));
            if (rc == LITENPU_ERR_PKG_TRUNCATED) {
                detail[0] = '\0';
                rc = ort_kernel_create_internal(
                    uri, blob, blob_len, policy, &k, detail, sizeof(detail));
            }
        } else {
            rc = ort_kernel_create_internal(
                uri, blob, blob_len, policy, &k, detail, sizeof(detail));
        }

        free(blob);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc),
                    detail
                );
            } else {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc)
                );
            }
            free(uri);
            return ort_make_status(api, ORT_FAIL, msg);
        }
        free(uri);
        goto finalize_kernel;
    }
    free(blob);

    /* Legacy external .pkg.bin path (+ optional shared-weights sibling prefill package),
     * loaded via read-only mmap + copy_pkg_blob = false (zero host heap-copy explosion). */
    pkg_path = ort_read_attr_cstr(api, info, "litenpu_pkg_path");
    if (pkg_path == NULL) {
        free(uri);
        return ort_make_status(
            api,
            ORT_FAIL,
            "Missing LiteNPUSubgraph package attribute (litenpu_pkg_tensor / litenpu_pkg_blob / litenpu_pkg_path)"
        );
    }
    prefill_path = ort_read_attr_cstr(api, info, "litenpu_pkg_prefill_path");
    {
        const char *pkg_dir = getenv("LITENPU_ORT_PKG_DIR");
        char io_err[256];
        char detail[256];
        char *open_base = NULL;
        char *open_pre = NULL;
        ort_pkg_mmap_t *pkg_mmap = NULL;
        ort_pkg_mmap_t *prefill_mmap = NULL;

        open_base = ort_resolve_pkg_path(pkg_dir, pkg_path, false, io_err, sizeof(io_err));
        if (open_base == NULL) {
            char msg[512];
            snprintf(msg, sizeof(msg), "LiteNPUSubgraph litenpu_pkg_path invalid: %s", io_err);
            free(prefill_path);
            free(pkg_path);
            free(uri);
            return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
        }
        rc = ort_pkg_mmap_open_file(open_base, &pkg_mmap, io_err, sizeof(io_err));
        free(open_base);
        if (rc != LITENPU_OK) {
            char msg[512];
            snprintf(msg, sizeof(msg), "LiteNPUSubgraph litenpu_pkg_path load failed: %s", io_err);
            free(prefill_path);
            free(pkg_path);
            free(uri);
            return ort_make_status(api, ORT_FAIL, msg);
        }
        if (prefill_path != NULL) {
            open_pre = ort_resolve_pkg_path(pkg_dir, prefill_path, false, io_err, sizeof(io_err));
            if (open_pre == NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg),
                         "LiteNPUSubgraph litenpu_pkg_prefill_path invalid: %s", io_err);
                ort_pkg_mmap_release(pkg_mmap);
                free(prefill_path);
                free(pkg_path);
                free(uri);
                return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
            }
            rc = ort_pkg_mmap_open_file(open_pre, &prefill_mmap, io_err, sizeof(io_err));
            free(open_pre);
            if (rc != LITENPU_OK) {
                char msg[512];
                snprintf(msg, sizeof(msg),
                         "LiteNPUSubgraph litenpu_pkg_prefill_path load failed: %s", io_err);
                ort_pkg_mmap_release(pkg_mmap);
                free(prefill_path);
                free(pkg_path);
                free(uri);
                return ort_make_status(api, ORT_FAIL, msg);
            }
        }
        detail[0] = '\0';
        rc = ort_kernel_create_common(
            uri,
            pkg_mmap, NULL, 0u,
            prefill_mmap, NULL, 0u,
            NULL, NULL, 0u,
            NULL, NULL,
            policy, &k, detail, sizeof(detail));
        ort_pkg_mmap_release(prefill_mmap);
        ort_pkg_mmap_release(pkg_mmap);
        free(prefill_path);
        free(pkg_path);
        if (rc != LITENPU_OK) {
            char msg[512];
            if (detail[0] != '\0') {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s) [%s]",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc),
                    detail
                );
            } else {
                snprintf(
                    msg,
                    sizeof(msg),
                    "LiteNPUSubgraph kernel init failed (uri=%s, rc=%d: %s)",
                    (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                    rc,
                    ort_rc_text(rc)
                );
            }
            free(uri);
            return ort_make_status(api, ORT_FAIL, msg);
        }
    }

    free(uri);

finalize_kernel:
    if (k == NULL) {
        return ort_make_status(api, ORT_FAIL, "LiteNPUSubgraph kernel init failed");
    }
    k->batch_split_enable = batch_split_enable;
    k->batch_split_max_chunk = batch_split_max_chunk;
    k->strip_batch_enable = strip_batch_enable;
    k->ort_api = api;
    st = ort_parse_wrapper_fusion_attrs(api, info, k);
    if (st != NULL) {
        litenpu_ort_custom_op_destroy(k);
        return st;
    }
    *kernel_out = k;
    return NULL;
}

static const char *ORT_API_CALL ort_get_name(const OrtCustomOp *op)
{
    (void)op;
    return LITENPU_ORT_OP_NAME;
}

static const char *ORT_API_CALL ort_get_ep_type(const OrtCustomOp *op)
{
    (void)op;
    return "CPUExecutionProvider";
}

static ONNXTensorElementDataType ORT_API_CALL ort_get_input_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ORT_API_CALL ort_get_input_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static ONNXTensorElementDataType ORT_API_CALL ort_get_output_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

static size_t ORT_API_CALL ort_get_output_type_count(const OrtCustomOp *op)
{
    (void)op;
    return 1u;
}

static OrtCustomOpInputOutputCharacteristic ORT_API_CALL ort_get_io_characteristic(
    const OrtCustomOp *op,
    size_t             index)
{
    (void)op;
    (void)index;
    return INPUT_OUTPUT_VARIADIC;
}

static OrtMemType ORT_API_CALL ort_get_input_mem_type(const OrtCustomOp *op, size_t index)
{
    (void)op;
    (void)index;
    return OrtMemTypeDefault;
}

static int ORT_API_CALL ort_get_variadic_min_arity(const OrtCustomOp *op)
{
    (void)op;
    return 1;
}

static int ORT_API_CALL ort_get_variadic_homogeneity(const OrtCustomOp *op)
{
    (void)op;
    return 0; /* Heterogeneous dtypes allowed across inputs and outputs */
}

static OrtStatus *ort_fill_tensor_view(
    const OrtApi            *api,
    const OrtValue          *val,
    const litenpu_io_info_t *info,
    litenpu_tensor_view_t   *view)
{
    OrtTensorTypeAndShapeInfo *tsi = NULL;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0u;
    void *data_ptr = NULL;
    OrtStatus *st;
    uint8_t mapped;

    litenpu_tensor_view_init(view);
    st = api->GetTensorTypeAndShape(val, &tsi);
    if (st != NULL) {
        return st;
    }

    st = api->GetTensorElementType(tsi, &et);
    if (st != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return st;
    }
    mapped = map_onnx_elem_type(et);
    if (mapped == 0u) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return ort_make_status(
            api,
            ORT_INVALID_ARGUMENT,
            "Unsupported ORT tensor element type for LiteNPUSubgraph"
        );
    }

    st = api->GetDimensionsCount(tsi, &ndim);
    if (st != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return st;
    }
    if (ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS) {
        api->ReleaseTensorTypeAndShapeInfo(tsi);
        return ort_make_status(
            api,
            ORT_INVALID_ARGUMENT,
            "LiteNPUSubgraph tensor rank must be between 1 and 6"
        );
    }

    st = api->GetDimensions(tsi, view->shape, ndim);
    api->ReleaseTensorTypeAndShapeInfo(tsi);
    if (st != NULL) {
        return st;
    }

    st = api->GetTensorMutableData((OrtValue *)(uintptr_t)val, &data_ptr);
    if (st != NULL) {
        return st;
    }

    view->data   = data_ptr;
    view->dtype  = mapped;
    /* ORT C API exposes no strides; NULL selects the framework-dense shared path. */
    {
        const litenpu_adapter_view_layout_t choice = litenpu_adapter_select_view_layout(
            info, mapped, (uint32_t)ndim, view->shape, NULL, NULL);
        view->layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                           ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                           : (uint8_t)LITENPU_IO_LAYOUT_RAW;
    }
    view->ndim   = (uint32_t)ndim;
    return NULL;
}

static void ort_configure_strip_view(
    litenpu_tensor_view_t   *dst,
    const litenpu_io_info_t *info,
    uint8_t                  dtype,
    void                    *data_ptr)
{
    uint32_t d;
    litenpu_adapter_view_layout_t choice;

    litenpu_tensor_view_init(dst);
    dst->data  = data_ptr;
    dst->dtype = dtype;
    dst->ndim  = (uint32_t)info->ndim;
    for (d = 0u; d < dst->ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        dst->shape[d] = (int64_t)info->shape[d];
    }
    choice = litenpu_adapter_select_view_layout(
        info, dtype, dst->ndim, dst->shape, NULL, NULL);
    dst->layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                      ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                      : (uint8_t)LITENPU_IO_LAYOUT_RAW;
}

static bool ort_ensure_tail_buf(uint8_t **buf, size_t *cap, size_t need)
{
    uint8_t *p;

    if (need == 0u || (*buf != NULL && *cap >= need)) {
        return true;
    }
    p = (uint8_t *)realloc(*buf, need);
    if (p == NULL) {
        return false;
    }
    *buf = p;
    *cap = need;
    return true;
}

static void ort_accumulate_run_stats(
    litenpu_run_stats_t       *dst,
    const litenpu_run_stats_t *src)
{
    if (dst == NULL || src == NULL) {
        return;
    }
    dst->elapsed_us          += src->elapsed_us;
    dst->hw_cycles           += src->hw_cycles;
    dst->stall_cycles        += src->stall_cycles;
    dst->logical_ops         += src->logical_ops;
    dst->padded_ops          += src->padded_ops;
    dst->total_layers        += src->total_layers;
    dst->hw_layers           += src->hw_layers;
    dst->cpu_fallback_layers += src->cpu_fallback_layers;
}

static int ort_run_dynamic_rows_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      total_rows,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t stack_out[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *strip_in = stack_in;
    litenpu_tensor_view_t *strip_out = stack_out;
    litenpu_tensor_view_t *heap_views = NULL;
    litenpu_context_t *run_ctx;
    const litenpu_io_info_t *target_in;
    const litenpu_io_info_t *target_out;
    int32_t tier_idx;
    int64_t chunk_rows;
    int64_t row0;
    size_t in_row_bytes_stack[LITENPU_ORT_STACK_IO];
    size_t out_row_bytes_stack[LITENPU_ORT_STACK_IO];
    size_t *in_row_bytes = in_row_bytes_stack;
    size_t *out_row_bytes = out_row_bytes_stack;
    size_t *heap_row_bytes = NULL;
    uint32_t i;
    int rc = LITENPU_OK;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (stats_out != NULL) {
        memset(stats_out, 0, sizeof(*stats_out));
    }
    tier_idx = ort_select_prefill_tier_index(k, total_rows);
    if (tier_idx < 0) {
        run_ctx    = slot->ctx;
        target_in  = k->in_infos;
        target_out = k->out_infos;
        chunk_rows = 1;
    } else {
        ort_tier_entry_t *te = &k->prefill_tiers[tier_idx];
        rc = ort_ensure_single_tier_loaded(k, (uint32_t)tier_idx, err_out, err_out_cap);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (slot->tier_ctxs[tier_idx] == NULL) {
            rc = ort_create_context_for_model(
                k, te->model, &slot->tier_ctxs[tier_idx], err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        run_ctx    = slot->tier_ctxs[tier_idx];
        target_in  = te->in_infos;
        target_out = te->out_infos;
        chunk_rows = (int64_t)te->rows;
    }

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        heap_views = (litenpu_tensor_view_t *)calloc(
            (size_t)num_in + (size_t)num_out, sizeof(*heap_views));
        heap_row_bytes = (size_t *)calloc(
            (size_t)num_in + (size_t)num_out, sizeof(*heap_row_bytes));
        if (heap_views == NULL || heap_row_bytes == NULL) {
            free(heap_views);
            free(heap_row_bytes);
            if (err_out != NULL && err_out_cap > 0u) {
                snprintf(err_out, err_out_cap, "Out of memory allocating strip views");
            }
            return LITENPU_ERR_NO_MEM;
        }
        strip_in = heap_views;
        strip_out = heap_views + num_in;
        in_row_bytes = heap_row_bytes;
        out_row_bytes = heap_row_bytes + num_in;
    }

    for (i = 0u; i < num_in; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(in_views[i].dtype);
        if (!ort_io_row_geom(&k->in_infos[i], &r, &cols) || eb == 0u) {
            rc = LITENPU_ERR_INVALID_ARG;
            goto done;
        }
        in_row_bytes[i] = (size_t)(cols * (uint64_t)eb);
    }
    for (i = 0u; i < num_out; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(out_views[i].dtype);
        if (!ort_io_row_geom(&k->out_infos[i], &r, &cols) || eb == 0u) {
            rc = LITENPU_ERR_INVALID_ARG;
            goto done;
        }
        out_row_bytes[i] = (size_t)(cols * (uint64_t)eb);
    }

    for (row0 = 0; row0 < total_rows; ) {
        const int64_t rem = total_rows - row0;
        const uint32_t max_chunk = (k->batch_split_max_chunk >= 1u &&
                                    k->batch_split_max_chunk <= LITENPU_ORT_MAX_BATCH_ITEMS)
                                       ? k->batch_split_max_chunk
                                       : (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS;
        litenpu_run_stats_t step_stats;
        if (rem >= chunk_rows && chunk_rows >= 2 && k->strip_batch_enable &&
            max_chunk >= 2u &&
            num_in <= LITENPU_ORT_STACK_IO && num_out <= LITENPU_ORT_STACK_IO) {
            int64_t full_strips = rem / chunk_rows;
            int64_t rem_after_full = rem - full_strips * chunk_rows;
            bool fold_tail = (full_strips < (int64_t)max_chunk) &&
                             (rem_after_full > 1);
            if (full_strips >= 2 || (full_strips == 1 && fold_tail)) {
                /* ROW_STRIP multi-core batch dispatch: submit up to `max_chunk` strips
                 * (including a padded >1-row tail strip when it fits) in ONE multi-core ioctl! */
                uint32_t batch_full = (uint32_t)((full_strips > (int64_t)max_chunk)
                                                     ? (int64_t)max_chunk
                                                     : full_strips);
                uint32_t batch_total = batch_full + (fold_tail ? 1u : 0u);
                litenpu_tensor_view_t b_in[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
                litenpu_tensor_view_t b_out[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
                litenpu_batch_item_t b_items[LITENPU_ORT_MAX_BATCH_ITEMS];
                uint32_t bi;

                for (bi = 0u; bi < batch_full; ++bi) {
                    int64_t r_off = row0 + (int64_t)bi * chunk_rows;
                    for (i = 0u; i < num_in; ++i) {
                        uint8_t *src = (uint8_t *)in_views[i].data + (size_t)r_off * in_row_bytes[i];
                        ort_configure_strip_view(&b_in[bi][i], &target_in[i], in_views[i].dtype, src);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)r_off * out_row_bytes[i];
                        ort_configure_strip_view(&b_out[bi][i], &target_out[i], out_views[i].dtype, dst);
                    }
                    b_items[bi].inputs  = b_in[bi];
                    b_items[bi].num_in  = num_in;
                    b_items[bi].outputs = b_out[bi];
                    b_items[bi].num_out = num_out;
                }
                if (fold_tail) {
                    int64_t tail_row0 = row0 + (int64_t)batch_full * chunk_rows;
                    size_t need_in = 0u, need_out = 0u, off_in = 0u, off_out = 0u;
                    for (i = 0u; i < num_in; ++i) {
                        need_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        need_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in) ||
                        !ort_ensure_tail_buf(&slot->tail_out_buf, &slot->tail_out_cap, need_out)) {
                        rc = LITENPU_ERR_NO_MEM;
                        if (err_out != NULL && err_out_cap > 0u) {
                            snprintf(err_out, err_out_cap, "Out of memory allocating tail strip scratch");
                        }
                        goto done;
                    }
                    for (i = 0u; i < num_in; ++i) {
                        uint8_t *dst = slot->tail_in_buf + off_in;
                        const uint8_t *src = (const uint8_t *)in_views[i].data +
                                             (size_t)tail_row0 * in_row_bytes[i];
                        ort_copy_and_repeat_row0(dst, src, in_row_bytes[i], rem_after_full, chunk_rows);
                        ort_configure_strip_view(&b_in[batch_full][i], &target_in[i], in_views[i].dtype, dst);
                        off_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
                    }
                    for (i = 0u; i < num_out; ++i) {
                        uint8_t *dst = slot->tail_out_buf + off_out;
                        ort_configure_strip_view(&b_out[batch_full][i], &target_out[i], out_views[i].dtype, dst);
                        off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    b_items[batch_full].inputs  = b_in[batch_full];
                    b_items[batch_full].num_in  = num_in;
                    b_items[batch_full].outputs = b_out[batch_full];
                    b_items[batch_full].num_out = num_out;
                }
                memset(&step_stats, 0, sizeof(step_stats));
                rc = litenpu_context_run_batch(
                    run_ctx, b_items, batch_total, 0u, (stats_out != NULL) ? &step_stats : NULL);
                if (rc != LITENPU_OK) {
                    const char *err = litenpu_context_last_error(run_ctx);
                    if (err_out != NULL && err_out_cap > 0u) {
                        snprintf(err_out, err_out_cap, "%s",
                                 (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                    }
                    goto done;
                }
                ort_accumulate_run_stats(stats_out, &step_stats);
                if (fold_tail) {
                    int64_t tail_row0 = row0 + (int64_t)batch_full * chunk_rows;
                    size_t off_out = 0u;
                    for (i = 0u; i < num_out; ++i) {
                        const uint8_t *src = slot->tail_out_buf + off_out;
                        uint8_t *dst = (uint8_t *)out_views[i].data +
                                       (size_t)tail_row0 * out_row_bytes[i];
                        memcpy(dst, src, (size_t)rem_after_full * out_row_bytes[i]);
                        off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
                    }
                    row0 += (int64_t)batch_full * chunk_rows + rem_after_full;
                } else {
                    row0 += (int64_t)batch_full * chunk_rows;
                }
                continue;
            }
        }
        if (rem >= chunk_rows) {
            for (i = 0u; i < num_in; ++i) {
                uint8_t *src = (uint8_t *)in_views[i].data + (size_t)row0 * in_row_bytes[i];
                ort_configure_strip_view(&strip_in[i], &target_in[i], in_views[i].dtype, src);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)row0 * out_row_bytes[i];
                ort_configure_strip_view(&strip_out[i], &target_out[i], out_views[i].dtype, dst);
            }
            memset(&step_stats, 0, sizeof(step_stats));
            rc = litenpu_context_run(
                run_ctx, strip_in, num_in, strip_out, num_out,
                (stats_out != NULL) ? &step_stats : NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(run_ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            ort_accumulate_run_stats(stats_out, &step_stats);
            row0 += chunk_rows;
        } else if (rem == 1) {
            /* Avoid padding chunk_rows-1 dummy rows when a strip-mined tail has exactly 1 row. */
            for (i = 0u; i < num_in; ++i) {
                uint8_t *src = (uint8_t *)in_views[i].data + (size_t)row0 * in_row_bytes[i];
                ort_configure_strip_view(&strip_in[i], &k->in_infos[i], in_views[i].dtype, src);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)row0 * out_row_bytes[i];
                ort_configure_strip_view(&strip_out[i], &k->out_infos[i], out_views[i].dtype, dst);
            }
            memset(&step_stats, 0, sizeof(step_stats));
            rc = litenpu_context_run(
                slot->ctx, strip_in, num_in, strip_out, num_out,
                (stats_out != NULL) ? &step_stats : NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(slot->ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            ort_accumulate_run_stats(stats_out, &step_stats);
            row0 += 1;
        } else {
            size_t need_in = 0u;
            size_t need_out = 0u;
            size_t off_in = 0u;
            size_t off_out = 0u;
            for (i = 0u; i < num_in; ++i) {
                need_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
            }
            for (i = 0u; i < num_out; ++i) {
                need_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in) ||
                !ort_ensure_tail_buf(&slot->tail_out_buf, &slot->tail_out_cap, need_out)) {
                rc = LITENPU_ERR_NO_MEM;
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "Out of memory allocating tail strip scratch");
                }
                goto done;
            }
            for (i = 0u; i < num_in; ++i) {
                uint8_t *dst = slot->tail_in_buf + off_in;
                const uint8_t *src = (const uint8_t *)in_views[i].data +
                                     (size_t)row0 * in_row_bytes[i];
                ort_copy_and_repeat_row0(dst, src, in_row_bytes[i], rem, chunk_rows);
                ort_configure_strip_view(&strip_in[i], &target_in[i], in_views[i].dtype, dst);
                off_in += ort_align64((size_t)chunk_rows * in_row_bytes[i]);
            }
            for (i = 0u; i < num_out; ++i) {
                uint8_t *dst = slot->tail_out_buf + off_out;
                ort_configure_strip_view(&strip_out[i], &target_out[i], out_views[i].dtype, dst);
                off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            memset(&step_stats, 0, sizeof(step_stats));
            rc = litenpu_context_run(
                run_ctx, strip_in, num_in, strip_out, num_out,
                (stats_out != NULL) ? &step_stats : NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(run_ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                goto done;
            }
            ort_accumulate_run_stats(stats_out, &step_stats);
            off_out = 0u;
            for (i = 0u; i < num_out; ++i) {
                const uint8_t *src = slot->tail_out_buf + off_out;
                uint8_t *dst = (uint8_t *)out_views[i].data +
                               (size_t)row0 * out_row_bytes[i];
                memcpy(dst, src, (size_t)rem * out_row_bytes[i]);
                off_out += ort_align64((size_t)chunk_rows * out_row_bytes[i]);
            }
            row0 += rem;
        }
    }

done:
    free(heap_views);
    free(heap_row_bytes);
    return rc;
}

static size_t ort_view_sample_bytes(const litenpu_io_info_t *info, uint8_t view_dtype)
{
    uint32_t eb = litenpu_adapter_dtype_elem_bytes(view_dtype);
    uint64_t elems = 1ULL;
    uint32_t d;

    if (info == NULL || eb == 0u) {
        return 0u;
    }
    for (d = 0u; d < info->ndim; ++d) {
        elems *= (uint64_t)info->shape[d];
    }
    return (size_t)(elems * (uint64_t)eb);
}

static int ort_run_batch_split_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      batch_b,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    char                        *err_out,
    size_t                       err_out_cap)
{
    int64_t b0;
    size_t in_sb[LITENPU_ORT_STACK_IO];
    size_t out_sb[LITENPU_ORT_STACK_IO];
    uint32_t i;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < num_in; ++i) {
        in_sb[i] = ort_view_sample_bytes(&k->in_infos[i], in_views[i].dtype);
    }
    for (i = 0u; i < num_out; ++i) {
        out_sb[i] = ort_view_sample_bytes(&k->out_infos[i], out_views[i].dtype);
    }

    {
        uint32_t max_chunk = (k->batch_split_max_chunk >= 1u &&
                              k->batch_split_max_chunk <= LITENPU_ORT_MAX_BATCH_ITEMS)
                                 ? k->batch_split_max_chunk
                                 : (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS;
        for (b0 = 0; b0 < batch_b; ) {
            litenpu_tensor_view_t b_in[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
            litenpu_tensor_view_t b_out[LITENPU_ORT_MAX_BATCH_ITEMS][LITENPU_ORT_STACK_IO];
            litenpu_batch_item_t b_items[LITENPU_ORT_MAX_BATCH_ITEMS];
            uint32_t chunk = (uint32_t)((batch_b - b0 > (int64_t)max_chunk)
                                            ? (int64_t)max_chunk
                                            : (batch_b - b0));
            uint32_t bi;
            int rc;

            for (bi = 0u; bi < chunk; ++bi) {
                int64_t idx = b0 + (int64_t)bi;
                for (i = 0u; i < num_in; ++i) {
                    uint8_t *src = (uint8_t *)in_views[i].data + (size_t)idx * in_sb[i];
                    ort_configure_strip_view(&b_in[bi][i], &k->in_infos[i], in_views[i].dtype, src);
                }
                for (i = 0u; i < num_out; ++i) {
                    uint8_t *dst = (uint8_t *)out_views[i].data + (size_t)idx * out_sb[i];
                    ort_configure_strip_view(&b_out[bi][i], &k->out_infos[i], out_views[i].dtype, dst);
                }
                b_items[bi].inputs  = b_in[bi];
                b_items[bi].num_in  = num_in;
                b_items[bi].outputs = b_out[bi];
                b_items[bi].num_out = num_out;
            }
            rc = litenpu_context_run_batch(slot->ctx, b_items, chunk, 0u, NULL);
            if (rc != LITENPU_OK) {
                const char *err = litenpu_context_last_error(slot->ctx);
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                return rc;
            }
            b0 += (int64_t)chunk;
        }
    }
    return LITENPU_OK;
}

typedef struct ort_shard_scatter_op {
    uint8_t       *dst_base;
    const uint8_t *src_base;
    size_t         outer_rows;
    size_t         copy_rows;
    size_t         full_row_bytes;
    size_t         slice_off_bytes;
    size_t         slice_row_bytes;
    /* OPT-SW2 direct-INT8 fused dequant + wrapper + scatter fields: */
    bool           is_direct_q8;
    bool           src_is_uint8;
    bool           dst_is_fp16;
    float          q_scale;
    int32_t        q_zp;
    size_t         full_row_elems;
    size_t         slice_col_offset;
    size_t         slice_cols;
    uint32_t       node_out_idx;
    bool           apply_wf;
    size_t         bias_col_offset;
} ort_shard_scatter_op_t;

typedef struct ort_wf_exec_ctx {
    const ort_wrapper_fusion_cfg_t *wf;
    bool                            in_is_fp16;
    bool                            in_direct_fused;
    bool                            out_direct_fused[LITENPU_ORT_STACK_IO];
    float                          *alpha_f32;
} ort_wf_exec_ctx_t;

static bool ort_ensure_aligned64_buf(uint8_t **buf, size_t *cap, size_t need)
{
    void *p = NULL;
    size_t alloc_sz;

    if (need == 0u || (*buf != NULL && *cap >= need)) {
        return true;
    }
    if (need > SIZE_MAX - 63u) {
        return false;
    }
    alloc_sz = (need + 63u) & ~(size_t)63u;
    if (posix_memalign(&p, 64u, alloc_sz) != 0 || p == NULL) {
        return false;
    }
    free(*buf);
    *buf = (uint8_t *)p;
    *cap = alloc_sz;
    return true;
}

/* Exact IEEE-754 ties-to-even FP32 -> INT8/UINT8 quantization matching
 * `lp_layout_quantize_f32_scalar` bit-for-bit (including NaN, +/-Inf, -0.0f,
 * ties-to-even halfway rounding, zero-point addition, and saturation clamp). */
static bool ort_f32_scale_valid(float scale)
{
    union {
        uint32_t u;
        float    f;
    } v;
    uint32_t sign;
    uint32_t exp_raw;

    v.f     = scale;
    sign    = (v.u >> 31u) & 1u;
    exp_raw = (v.u >> 23u) & 0xFFu;
    if (exp_raw == 0xFFu || (v.u & 0x7FFFFFFFu) == 0u || sign != 0u) {
        return false;
    }
    return true;
}

static inline int32_t ort_io_effective_zp(const litenpu_io_info_t *info)
{
    return (info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)
               ? (int32_t)((uint8_t)info->zp)
               : (int32_t)info->zp;
}

static bool ort_io_direct_q8_eligible(const litenpu_io_info_t *info, uint8_t req_dir)
{
    int64_t raw_shape[4];

    if (info == NULL) {
        return false;
    }
    if (info->direction != req_dir ||
        (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
         info->dtype != (uint8_t)LITENPU_DTYPE_UINT8) ||
        info->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
        info->byte_size == 0u ||
        info->ndim == 0u || info->ndim > 4u ||
        !ort_f32_scale_valid(info->scale)) {
        return false;
    }
    return litenpu_adapter_io_raw_shape(info, (uint32_t)info->ndim, raw_shape);
}

static bool ort_io_quant_exact_match(
    const litenpu_io_info_t *a,
    const litenpu_io_info_t *b)
{
    if (a == NULL || b == NULL) {
        return false;
    }
    return (a->dtype == b->dtype &&
            a->zp == b->zp &&
            a->scale == b->scale &&
            a->layout == b->layout &&
            a->prepack_kind == b->prepack_kind);
}

static bool ort_view_total_elems(
    const litenpu_tensor_view_t *v,
    size_t                      *elems_out)
{
    size_t total = 1u;
    uint32_t d;

    if (v == NULL || elems_out == NULL ||
        v->ndim == 0u || v->ndim > LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    for (d = 0u; d < v->ndim; ++d) {
        int64_t dv = v->shape[d];
        if (dv <= 0 || (uint64_t)dv > (uint64_t)SIZE_MAX ||
            total > SIZE_MAX / (size_t)dv) {
            return false;
        }
        total *= (size_t)dv;
    }
    *elems_out = total;
    return true;
}

static void ort_quantize_f32_to_q8_ties_even(
    const uint8_t *src_f32_bytes,
    uint8_t       *dst_q,
    size_t         num_elems,
    float          scale,
    int32_t        zero_point,
    uint8_t        dst_dtype)
{
    ort_simd_quantize_f32_to_q8(
        src_f32_bytes,
        dst_q,
        num_elems,
        scale,
        zero_point,
        (dst_dtype == (uint8_t)LITENPU_DTYPE_UINT8));
}

static bool ort_shard_shared_in_is_disabled(
    const litenpu_ort_kernel_t *k,
    int32_t                     tier_idx)
{
    const bool *flag = (tier_idx >= 0)
                           ? &k->shard_shared_in_disabled_tier[(uint32_t)tier_idx]
                           : &k->shard_shared_in_disabled_base;
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
#else
    return *flag;
#endif
}

static void ort_shard_shared_in_mark_disabled(
    litenpu_ort_kernel_t *k,
    int32_t               tier_idx)
{
    bool *flag = (tier_idx >= 0)
                     ? &k->shard_shared_in_disabled_tier[(uint32_t)tier_idx]
                     : &k->shard_shared_in_disabled_base;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(flag, true, __ATOMIC_RELEASE);
#else
    *flag = true;
#endif
}

static bool ort_shard_all_inputs_same_q8(
    const litenpu_ort_kernel_t *k,
    int32_t                     tier_idx,
    const litenpu_io_info_t   **ref_in_out)
{
    const bool use_tier = (tier_idx >= 0);
    const litenpu_io_info_t *ref_in = NULL;
    uint32_t s;

    if (k == NULL || ref_in_out == NULL || k->num_shards < 2u) {
        return false;
    }
    *ref_in_out = NULL;

    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *in_infos =
            use_tier ? sd->tiers[tier_idx].in_infos : sd->in_infos;
        const litenpu_io_info_t *info;

        if (sd->num_inputs != 1u || sd->in_node_indices == NULL ||
            sd->in_node_indices[0] != 0u || in_infos == NULL) {
            return false;
        }
        info = &in_infos[0];
        if (s == 0u) {
            ref_in = info;
            if (ref_in->arena_offset != 0u ||
                !ort_io_direct_q8_eligible(ref_in, (uint8_t)LITENPU_IO_DIR_INPUT)) {
                return false;
            }
        } else {
            uint32_t d;
            if (info->direction        != ref_in->direction ||
                info->dtype            != ref_in->dtype ||
                info->layout           != ref_in->layout ||
                info->prepack_kind     != ref_in->prepack_kind ||
                info->arena_offset     != ref_in->arena_offset ||
                info->byte_size        != ref_in->byte_size ||
                info->ndim             != ref_in->ndim ||
                info->row_stride_bytes != ref_in->row_stride_bytes ||
                info->zp               != ref_in->zp ||
                info->scale            != ref_in->scale) {
                return false;
            }
            for (d = 0u; d < (uint32_t)ref_in->ndim; ++d) {
                if (info->shape[d] != ref_in->shape[d]) {
                    return false;
                }
            }
        }
    }

    *ref_in_out = ref_in;
    return true;
}

static bool ort_shard_wf_output_direct_eligible(
    const litenpu_ort_kernel_t *k,
    int32_t                     tier_idx,
    uint32_t                    noi)
{
    uint32_t s, j;
    bool found_any = false;

    if (k == NULL || k->num_shards < 2u || noi >= LITENPU_ORT_STACK_IO) {
        return false;
    }
    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *base_out = sd->out_infos;
        const litenpu_io_info_t *tier_out =
            (tier_idx >= 0) ? sd->tiers[tier_idx].out_infos : NULL;
        if (base_out == NULL || sd->out_bindings == NULL ||
            (tier_idx >= 0 && tier_out == NULL)) {
            return false;
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            const litenpu_io_info_t *bo;
            if (ob->node_out_idx != noi) {
                continue;
            }
            found_any = true;
            bo = &base_out[j];
            if (!ort_io_direct_q8_eligible(bo, (uint8_t)LITENPU_IO_DIR_OUTPUT)) {
                return false;
            }
            if (ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                int32_t ax = (ob->axis < 0) ? ((int32_t)bo->ndim + ob->axis) : ob->axis;
                if (ax != (int32_t)bo->ndim - 1) {
                    return false;
                }
            }
            if (tier_idx >= 0) {
                const litenpu_io_info_t *to = &tier_out[j];
                if (!ort_io_direct_q8_eligible(to, (uint8_t)LITENPU_IO_DIR_OUTPUT)) {
                    return false;
                }
                if (ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                    int32_t ax = (ob->axis < 0) ? ((int32_t)to->ndim + ob->axis) : ob->axis;
                    if (ax != (int32_t)to->ndim - 1) {
                        return false;
                    }
                }
            }
        }
    }
    return found_any;
}

static bool ort_shard_shared_input_eligible(
    const litenpu_ort_kernel_t *k,
    int32_t                     tier_idx,
    uint8_t *const             *node_in_ptrs,
    const uint8_t              *node_in_dtypes,
    const litenpu_io_info_t   **ref_in_out)
{
    const litenpu_io_info_t *ref_in = NULL;

    if (k == NULL || node_in_ptrs == NULL || node_in_dtypes == NULL || ref_in_out == NULL) {
        return false;
    }
    *ref_in_out = NULL;
    if (k->num_shards < 2u || k->dev == NULL || !k->supports_device_only_bo ||
        k->fallback_policy == LITENPU_FALLBACK_FORCE_CPU ||
        ort_shard_shared_in_is_disabled(k, tier_idx)) {
        return false;
    }
    if (node_in_ptrs[0] == NULL) {
        return false;
    }
    if (!ort_shard_all_inputs_same_q8(k, tier_idx, &ref_in)) {
        return false;
    }
    if (node_in_dtypes[0] != (uint8_t)LITENPU_DTYPE_FP32 &&
        node_in_dtypes[0] != ref_in->dtype) {
        return false;
    }
    *ref_in_out = ref_in;
    return true;
}

static int ort_run_sharded_group_once(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int32_t                      tier_idx,
    int64_t                      active_rows,
    int64_t                      copy_rows,
    uint8_t *const              *node_in_ptrs,
    const uint8_t               *node_in_dtypes,
    uint8_t *const              *node_out_ptrs,
    const uint8_t               *node_out_dtypes,
    const ort_wf_exec_ctx_t     *wf_ctx,
    int64_t                      row_offset,
    char                        *err_out,
    size_t                       err_out_cap)
{
    litenpu_tensor_view_t s_in[LITENPU_ORT_MAX_SHARDS][LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t s_out[LITENPU_ORT_MAX_SHARDS][LITENPU_ORT_STACK_IO];
    litenpu_parallel_item_t p_items[LITENPU_ORT_MAX_SHARDS];
    ort_shard_scatter_op_t scatters[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
    uint32_t num_scatters = 0u;
    size_t need_scratch = 0u;
    size_t scratch_off = 0u;
    const bool use_tier = (tier_idx >= 0);
    const bool wf_direct_in = (wf_ctx != NULL && wf_ctx->in_direct_fused && wf_ctx->wf != NULL);
    bool use_shared_in_bo = false;
    bool use_shared_q_host = false;
    const void *shared_q_src = NULL;
    const litenpu_io_info_t *shared_ref_in = NULL;
    uint32_t s, j;
    int rc;

    if (err_out != NULL && err_out_cap > 0u) {
        err_out[0] = '\0';
    }
    if (use_tier) {
        if ((uint32_t)tier_idx >= k->num_prefill_tiers ||
            (uint32_t)tier_idx >= LITENPU_ORT_MAX_PREFILL_TIERS) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (s = 0u; s < k->num_shards; ++s) {
            if (slot->shard_tier_ctxs[tier_idx][s] == NULL) {
                uint32_t pref_core = ort_shard_preferred_core(k, slot, s);
                rc = ort_create_context_for_model_on_core(
                    k, k->shards[s].tiers[tier_idx].model, pref_core,
                    &slot->shard_tier_ctxs[tier_idx][s], err_out, err_out_cap);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }

    /* Pass 1: measure required scratch bytes for direct-INT8, multi-row sliced, or padded outputs. */
    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *out_infos =
            use_tier ? sd->tiers[tier_idx].out_infos : sd->out_infos;
        if (sd->num_inputs > LITENPU_ORT_STACK_IO || sd->num_outputs > LITENPU_ORT_STACK_IO) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            const uint32_t noi = ob->node_out_idx;
            const litenpu_io_info_t *oinfo = &out_infos[j];
            const bool dst_is_fp = (node_out_dtypes[noi] == (uint8_t)LITENPU_DTYPE_FP32 ||
                                    node_out_dtypes[noi] == (uint8_t)LITENPU_DTYPE_FP16);
            const bool use_direct_q8 = (node_out_ptrs[noi] != NULL) && dst_is_fp &&
                                       ort_io_direct_q8_eligible(oinfo, (uint8_t)LITENPU_IO_DIR_OUTPUT);
            if (use_direct_q8) {
                need_scratch += ort_align64((size_t)oinfo->byte_size);
            } else {
                uint32_t eb = litenpu_adapter_dtype_elem_bytes(node_out_dtypes[noi]);
                bool need_buf = (copy_rows < active_rows);
                if (!need_buf && ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                    int32_t ax = (ob->axis < 0) ? ((int32_t)oinfo->ndim + ob->axis) : ob->axis;
                    uint64_t outer = 1ULL;
                    int32_t d;
                    for (d = 0; d < ax; ++d) {
                        outer *= (uint64_t)oinfo->shape[d];
                    }
                    if (outer > 1ULL) {
                        need_buf = true;
                    }
                }
                if (need_buf) {
                    uint64_t elems = 1ULL;
                    uint32_t d;
                    for (d = 0u; d < oinfo->ndim; ++d) {
                        elems *= (uint64_t)oinfo->shape[d];
                    }
                    need_scratch += ort_align64((size_t)(elems * (uint64_t)eb));
                }
            }
        }
    }
    if (need_scratch > 0u &&
        !ort_ensure_aligned64_buf(&slot->shard_scratch_buf, &slot->shard_scratch_cap, need_scratch)) {
        if (err_out != NULL && err_out_cap > 0u) {
            snprintf(err_out, err_out_cap, "Out of memory allocating shard output scratch");
        }
        return LITENPU_ERR_NO_MEM;
    }

    /* SW1.2 + OPT-SW2 input fastpath: fused wrapper+SIMD quantize into 64B-aligned Q8 buffer
     * and single DEVICE_ONLY input BO upload shared across all shards. */
    if (wf_direct_in) {
        size_t in_bytes;
        size_t cols;
        size_t in_outer;
        size_t in_copy_rows;
        uint64_t alloc_bytes;
        const ort_wrapper_fusion_cfg_t *wf = wf_ctx->wf;

        if (!ort_shard_all_inputs_same_q8(k, tier_idx, &shared_ref_in) ||
            node_in_ptrs[0] == NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        in_bytes     = (size_t)shared_ref_in->byte_size;
        cols         = (size_t)shared_ref_in->shape[shared_ref_in->ndim - 1u];
        in_outer     = (cols > 0u) ? (in_bytes / cols) : 1u;
        in_copy_rows = (copy_rows < active_rows) ? (size_t)copy_rows : in_outer;
        alloc_bytes  = ((uint64_t)shared_ref_in->byte_size + 63ULL) & ~63ULL;

        if (!ort_ensure_aligned64_buf(&slot->shard_shared_q_buf, &slot->shard_shared_q_cap, in_bytes)) {
            if (err_out != NULL && err_out_cap > 0u) {
                snprintf(err_out, err_out_cap, "Out of memory allocating shared shard quant buffer");
            }
            return LITENPU_ERR_NO_MEM;
        }
        ort_simd_wf_input_to_q8(
            wf_ctx->in_is_fp16,
            node_in_ptrs[0],
            slot->shard_shared_q_buf,
            (wf_ctx->alpha_f32 != NULL) ? (wf_ctx->alpha_f32 + row_offset) : NULL,
            in_copy_rows,
            cols,
            wf->has_in_scale,
            wf->in_scale,
            wf->in_bias_f32,
            wf->in_bias_len,
            (wf->in_norm_mode == LITENPU_ORT_WF_NORM_ABSMAX_UNIT),
            wf->in_norm_eps,
            shared_ref_in->scale,
            ort_io_effective_zp(shared_ref_in),
            (shared_ref_in->dtype == (uint8_t)LITENPU_DTYPE_UINT8));
        if (in_copy_rows < in_outer && in_copy_rows > 0u) {
            size_t rr;
            for (rr = in_copy_rows; rr < in_outer; ++rr) {
                memcpy(slot->shard_shared_q_buf + rr * cols, slot->shard_shared_q_buf, cols);
            }
        }
        shared_q_src = slot->shard_shared_q_buf;
        use_shared_q_host = true;

        if (k->dev != NULL && k->supports_device_only_bo &&
            k->fallback_policy != LITENPU_FALLBACK_FORCE_CPU &&
            !ort_shard_shared_in_is_disabled(k, tier_idx)) {
            if (slot->shard_shared_in_bo == NULL ||
                slot->shard_shared_in_bo_dev != k->dev ||
                slot->shard_shared_in_bo_cap < alloc_bytes) {
                litenpu_bo_t *new_bo = NULL;
                if (slot->shard_shared_in_bo != NULL) {
                    if (slot->shard_shared_in_bo_dev != NULL) {
                        (void)litenpu_bo_free(slot->shard_shared_in_bo_dev, slot->shard_shared_in_bo);
                    }
                    slot->shard_shared_in_bo     = NULL;
                    slot->shard_shared_in_bo_cap = 0ULL;
                    slot->shard_shared_in_bo_dev = NULL;
                }
                rc = litenpu_bo_alloc_ex(
                    k->dev, LITENPU_BO_INPUT, alloc_bytes, 64ULL,
                    (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY, &new_bo);
                if (rc == LITENPU_OK && new_bo != NULL) {
                    slot->shard_shared_in_bo     = new_bo;
                    slot->shard_shared_in_bo_cap = alloc_bytes;
                    slot->shard_shared_in_bo_dev = k->dev;
                } else if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
                    ort_shard_shared_in_mark_disabled(k, tier_idx);
                }
            }
            if (slot->shard_shared_in_bo != NULL &&
                slot->shard_shared_in_bo_dev == k->dev &&
                slot->shard_shared_in_bo_cap >= alloc_bytes) {
                rc = litenpu_bo_write(
                    k->dev, slot->shard_shared_in_bo, 0ULL, shared_q_src,
                    (uint64_t)shared_ref_in->byte_size);
                if (rc == LITENPU_OK) {
                    use_shared_in_bo = true;
                } else if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
                    ort_shard_shared_in_mark_disabled(k, tier_idx);
                } else {
                    if (err_out != NULL && err_out_cap > 0u) {
                        snprintf(err_out, err_out_cap, "shared shard input BO write failed: %s",
                                 ort_rc_text(rc));
                    }
                    return rc;
                }
            }
        }
    } else if (ort_shard_shared_input_eligible(
                   k, tier_idx, node_in_ptrs, node_in_dtypes, &shared_ref_in)) {
        const size_t in_bytes = (size_t)shared_ref_in->byte_size;
        const uint64_t alloc_bytes = ((uint64_t)shared_ref_in->byte_size + 63ULL) & ~63ULL;

        if (slot->shard_shared_in_bo == NULL ||
            slot->shard_shared_in_bo_dev != k->dev ||
            slot->shard_shared_in_bo_cap < alloc_bytes) {
            litenpu_bo_t *new_bo = NULL;
            if (slot->shard_shared_in_bo != NULL) {
                if (slot->shard_shared_in_bo_dev != NULL) {
                    (void)litenpu_bo_free(slot->shard_shared_in_bo_dev, slot->shard_shared_in_bo);
                }
                slot->shard_shared_in_bo     = NULL;
                slot->shard_shared_in_bo_cap = 0ULL;
                slot->shard_shared_in_bo_dev = NULL;
            }
            rc = litenpu_bo_alloc_ex(
                k->dev, LITENPU_BO_INPUT, alloc_bytes, 64ULL,
                (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY, &new_bo);
            if (rc == LITENPU_OK && new_bo != NULL) {
                slot->shard_shared_in_bo     = new_bo;
                slot->shard_shared_in_bo_cap = alloc_bytes;
                slot->shard_shared_in_bo_dev = k->dev;
            } else if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
                ort_shard_shared_in_mark_disabled(k, tier_idx);
            }
        }

        if (slot->shard_shared_in_bo != NULL &&
            slot->shard_shared_in_bo_dev == k->dev &&
            slot->shard_shared_in_bo_cap >= alloc_bytes) {
            const void *q_src = node_in_ptrs[0];
            if (node_in_dtypes[0] == (uint8_t)LITENPU_DTYPE_FP32) {
                const int32_t eff_zp = ort_io_effective_zp(shared_ref_in);
                if (!ort_ensure_aligned64_buf(
                        &slot->shard_shared_q_buf, &slot->shard_shared_q_cap, in_bytes)) {
                    if (err_out != NULL && err_out_cap > 0u) {
                        snprintf(err_out, err_out_cap, "Out of memory allocating shared shard quant buffer");
                    }
                    return LITENPU_ERR_NO_MEM;
                }
                ort_quantize_f32_to_q8_ties_even(
                    node_in_ptrs[0],
                    slot->shard_shared_q_buf,
                    in_bytes,
                    shared_ref_in->scale,
                    eff_zp,
                    shared_ref_in->dtype);
                q_src = slot->shard_shared_q_buf;
            }
            rc = litenpu_bo_write(
                k->dev, slot->shard_shared_in_bo, 0ULL, q_src, (uint64_t)shared_ref_in->byte_size);
            if (rc == LITENPU_OK) {
                use_shared_in_bo = true;
                shared_q_src = q_src;
            } else if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
                ort_shard_shared_in_mark_disabled(k, tier_idx);
            } else {
                if (err_out != NULL && err_out_cap > 0u) {
                    snprintf(err_out, err_out_cap, "shared shard input BO write failed: %s",
                             ort_rc_text(rc));
                }
                return rc;
            }
        }
    }

    /* Pass 2: configure per-shard input/output views. */
    for (s = 0u; s < k->num_shards; ++s) {
        const ort_shard_desc_t *sd = &k->shards[s];
        const litenpu_io_info_t *in_infos  =
            use_tier ? sd->tiers[tier_idx].in_infos  : sd->in_infos;
        const litenpu_io_info_t *out_infos =
            use_tier ? sd->tiers[tier_idx].out_infos : sd->out_infos;

        if (use_shared_in_bo) {
            uint32_t d;
            litenpu_tensor_view_init(&s_in[s][0]);
            s_in[s][0].data      = NULL;
            s_in[s][0].bo        = slot->shard_shared_in_bo;
            s_in[s][0].bo_offset = 0ULL;
            s_in[s][0].dtype     = shared_ref_in->dtype;
            s_in[s][0].layout    = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            s_in[s][0].ndim      = (uint32_t)shared_ref_in->ndim;
            for (d = 0u; d < s_in[s][0].ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
                s_in[s][0].shape[d] = (int64_t)shared_ref_in->shape[d];
            }
        } else if (use_shared_q_host) {
            ort_configure_strip_view(
                &s_in[s][0], &in_infos[0], shared_ref_in->dtype,
                (void *)(uintptr_t)shared_q_src);
        } else {
            for (j = 0u; j < sd->num_inputs; ++j) {
                uint32_t nii = sd->in_node_indices[j];
                ort_configure_strip_view(
                    &s_in[s][j], &in_infos[j], node_in_dtypes[nii], node_in_ptrs[nii]);
            }
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            const uint32_t noi = ob->node_out_idx;
            const litenpu_io_info_t *oinfo = &out_infos[j];
            const bool apply_wf = (wf_ctx != NULL && noi < LITENPU_ORT_STACK_IO &&
                                   wf_ctx->out_direct_fused[noi]);
            const bool dst_is_fp = (node_out_dtypes[noi] == (uint8_t)LITENPU_DTYPE_FP32 ||
                                    node_out_dtypes[noi] == (uint8_t)LITENPU_DTYPE_FP16);
            const bool use_direct_q8 = (node_out_ptrs[noi] != NULL) && dst_is_fp &&
                                       ort_io_direct_q8_eligible(oinfo, (uint8_t)LITENPU_IO_DIR_OUTPUT);

            if (use_direct_q8) {
                uint8_t *sbuf = slot->shard_scratch_buf + scratch_off;
                ort_shard_scatter_op_t *op = &scatters[num_scatters];
                memset(op, 0, sizeof(*op));
                ort_configure_strip_view(&s_out[s][j], oinfo, oinfo->dtype, sbuf);
                op->dst_base     = node_out_ptrs[noi];
                op->src_base     = sbuf;
                op->is_direct_q8 = true;
                op->src_is_uint8 = (oinfo->dtype == (uint8_t)LITENPU_DTYPE_UINT8);
                op->dst_is_fp16  = (node_out_dtypes[noi] == (uint8_t)LITENPU_DTYPE_FP16);
                op->q_scale      = oinfo->scale;
                op->q_zp         = ort_io_effective_zp(oinfo);
                op->node_out_idx = noi;
                op->apply_wf     = apply_wf;

                if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                    const size_t total_elems = (size_t)oinfo->byte_size;
                    const size_t cols_eff = (size_t)oinfo->shape[oinfo->ndim - 1u];
                    const size_t outer = (cols_eff > 0u) ? (total_elems / cols_eff) : 1u;
                    if (apply_wf || copy_rows < active_rows) {
                        op->outer_rows       = outer;
                        op->copy_rows        = (copy_rows < active_rows) ? (size_t)copy_rows : outer;
                        op->full_row_elems   = cols_eff;
                        op->slice_col_offset = 0u;
                        op->slice_cols       = cols_eff;
                        op->bias_col_offset  = 0u;
                    } else {
                        op->outer_rows       = 1u;
                        op->copy_rows        = 1u;
                        op->full_row_elems   = total_elems;
                        op->slice_col_offset = 0u;
                        op->slice_cols       = total_elems;
                        op->bias_col_offset  = 0u;
                    }
                } else {
                    int32_t ax = (ob->axis < 0) ? ((int32_t)oinfo->ndim + ob->axis) : ob->axis;
                    uint64_t outer = 1ULL;
                    uint64_t inner = 1ULL;
                    uint32_t d;
                    for (d = 0u; d < (uint32_t)ax; ++d) {
                        outer *= (uint64_t)oinfo->shape[d];
                    }
                    for (d = (uint32_t)ax + 1u; d < oinfo->ndim; ++d) {
                        inner *= (uint64_t)oinfo->shape[d];
                    }
                    op->outer_rows       = (size_t)outer;
                    op->copy_rows        = (copy_rows < active_rows)
                                               ? (size_t)copy_rows : (size_t)outer;
                    op->full_row_elems   = (size_t)((uint64_t)k->out_infos[noi].shape[ax] * inner);
                    op->slice_col_offset = (size_t)((uint64_t)ob->slice_offset * inner);
                    op->slice_cols       = (size_t)((uint64_t)ob->slice_extent * inner);
                    op->bias_col_offset  = apply_wf ? (size_t)ob->slice_offset : 0u;
                }
                num_scatters += 1u;
                scratch_off += ort_align64((size_t)oinfo->byte_size);
            } else {
                uint32_t eb = litenpu_adapter_dtype_elem_bytes(node_out_dtypes[noi]);
                if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                    if (copy_rows == active_rows) {
                        ort_configure_strip_view(
                            &s_out[s][j], oinfo, node_out_dtypes[noi], node_out_ptrs[noi]);
                    } else {
                        uint64_t elems = 1ULL;
                        uint32_t d;
                        uint8_t *sbuf = slot->shard_scratch_buf + scratch_off;
                        size_t row_bytes = (size_t)((uint64_t)oinfo->shape[oinfo->ndim - 1u] * (uint64_t)eb);
                        ort_shard_scatter_op_t *op = &scatters[num_scatters];
                        for (d = 0u; d < oinfo->ndim; ++d) {
                            elems *= (uint64_t)oinfo->shape[d];
                        }
                        memset(op, 0, sizeof(*op));
                        ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], sbuf);
                        op->dst_base        = node_out_ptrs[noi];
                        op->src_base        = sbuf;
                        op->outer_rows      = (size_t)active_rows;
                        op->copy_rows       = (size_t)copy_rows;
                        op->full_row_bytes  = row_bytes;
                        op->slice_off_bytes = 0u;
                        op->slice_row_bytes = row_bytes;
                        num_scatters += 1u;
                        scratch_off += ort_align64((size_t)(elems * (uint64_t)eb));
                    }
                } else {
                    int32_t ax = (ob->axis < 0) ? ((int32_t)oinfo->ndim + ob->axis) : ob->axis;
                    uint64_t outer = 1ULL;
                    uint64_t inner = 1ULL;
                    uint32_t d;
                    size_t slice_off_bytes;
                    size_t slice_row_bytes;
                    size_t full_row_bytes;

                    for (d = 0u; d < (uint32_t)ax; ++d) {
                        outer *= (uint64_t)oinfo->shape[d];
                    }
                    for (d = (uint32_t)ax + 1u; d < oinfo->ndim; ++d) {
                        inner *= (uint64_t)oinfo->shape[d];
                    }
                    slice_off_bytes = (size_t)((uint64_t)ob->slice_offset * inner * (uint64_t)eb);
                    slice_row_bytes = (size_t)((uint64_t)ob->slice_extent * inner * (uint64_t)eb);
                    full_row_bytes  = (size_t)((uint64_t)k->out_infos[noi].shape[ax] * inner * (uint64_t)eb);

                    if (outer == 1ULL && copy_rows == active_rows) {
                        /* ZERO-COPY fast path: M=1 native/NCHW CNN [1,C,H,W]! */
                        uint8_t *dst = node_out_ptrs[noi] + slice_off_bytes;
                        ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], dst);
                    } else {
                        uint8_t *sbuf = slot->shard_scratch_buf + scratch_off;
                        size_t total_b = (size_t)(outer * (uint64_t)slice_row_bytes);
                        ort_shard_scatter_op_t *op = &scatters[num_scatters];
                        memset(op, 0, sizeof(*op));
                        ort_configure_strip_view(&s_out[s][j], oinfo, node_out_dtypes[noi], sbuf);
                        op->dst_base        = node_out_ptrs[noi];
                        op->src_base        = sbuf;
                        op->outer_rows      = (size_t)outer;
                        op->copy_rows       = (copy_rows < active_rows)
                                                  ? (size_t)copy_rows : (size_t)outer;
                        op->full_row_bytes  = full_row_bytes;
                        op->slice_off_bytes = slice_off_bytes;
                        op->slice_row_bytes = slice_row_bytes;
                        num_scatters += 1u;
                        scratch_off += ort_align64(total_b);
                    }
                }
            }
        }
        p_items[s].ctx     = use_tier ? slot->shard_tier_ctxs[tier_idx][s] : slot->shard_ctxs[s];
        p_items[s].inputs  = s_in[s];
        p_items[s].num_in  = sd->num_inputs;
        p_items[s].outputs = s_out[s];
        p_items[s].num_out = sd->num_outputs;
    }

    {
        uint32_t ncores = (k->dev != NULL) ? litenpu_get_num_cores(k->dev) : 1u;
        uint32_t wave_cap = (ncores >= 2u) ? ncores : 1u;
        uint32_t w0 = 0u;

        rc = LITENPU_OK;
        while (w0 < k->num_shards) {
            uint32_t wave_n = k->num_shards - w0;
            if (wave_n > wave_cap) {
                wave_n = wave_cap;
            }
            if (wave_n >= 2u) {
                rc = litenpu_run_parallel_group(&p_items[w0], wave_n, 0u, NULL);
            } else {
                rc = litenpu_context_run(
                    p_items[w0].ctx,
                    p_items[w0].inputs, p_items[w0].num_in,
                    p_items[w0].outputs, p_items[w0].num_out,
                    NULL);
            }
            if (rc == LITENPU_ERR_UNSUPPORTED_OP && use_shared_in_bo) {
                ort_shard_shared_in_mark_disabled(k, tier_idx);
                use_shared_in_bo = false;
                for (s = w0; s < k->num_shards; ++s) {
                    const ort_shard_desc_t *sd = &k->shards[s];
                    const litenpu_io_info_t *in_infos =
                        use_tier ? sd->tiers[tier_idx].in_infos : sd->in_infos;
                    if (wf_direct_in && shared_q_src != NULL) {
                        ort_configure_strip_view(
                            &s_in[s][0], &in_infos[0], shared_ref_in->dtype,
                            (void *)(uintptr_t)shared_q_src);
                    } else {
                        ort_configure_strip_view(
                            &s_in[s][0], &in_infos[0], node_in_dtypes[0], node_in_ptrs[0]);
                    }
                }
                continue;
            }
            if (rc != LITENPU_OK) {
                if (err_out != NULL && err_out_cap > 0u) {
                    const char *err = NULL;
                    for (s = w0; s < w0 + wave_n; ++s) {
                        const char *cand = litenpu_context_last_error(p_items[s].ctx);
                        if (cand != NULL && cand[0] != '\0') {
                            err = cand;
                            break;
                        }
                    }
                    snprintf(err_out, err_out_cap, "%s",
                             (err != NULL && err[0] != '\0') ? err : ort_rc_text(rc));
                }
                return rc;
            }
            w0 += wave_n;
        }
    }

    for (j = 0u; j < num_scatters; ++j) {
        const ort_shard_scatter_op_t *op = &scatters[j];
        if (op->is_direct_q8) {
            bool do_denorm = false;
            bool do_wf_scale = false;
            float wf_out_scale = 1.0f;
            int32_t bias_order = ORT_SIMD_BIAS_NONE;
            size_t bias_len = 0u;
            const float *bias_f32 = NULL;
            const uint16_t *bias_f16 = NULL;
            const float *alpha_ptr = NULL;

            if (op->apply_wf && wf_ctx != NULL && wf_ctx->wf != NULL) {
                const ort_wrapper_fusion_cfg_t *wf = wf_ctx->wf;
                const uint32_t noi = op->node_out_idx;
                do_denorm    = (wf->out_denorm_mode == LITENPU_ORT_WF_DENORM_ALPHA_MUL);
                wf_out_scale = wf->has_out_scales ? wf->out_scales[noi] : 1.0f;
                do_wf_scale  = wf->has_out_scales && (wf_out_scale != 1.0f);
                bias_order   = wf->out_biases[noi].order;
                bias_len     = wf->out_biases[noi].len;
                bias_f32     = wf->out_biases[noi].f32_data;
                bias_f16     = wf->out_biases[noi].f16_data;
                alpha_ptr    = (do_denorm && wf_ctx->alpha_f32 != NULL)
                                   ? (wf_ctx->alpha_f32 + row_offset)
                                   : NULL;
            }
            ort_simd_dequant_scatter_q8_to_fp(
                op->src_base,
                op->src_is_uint8,
                op->q_scale,
                op->q_zp,
                op->dst_base,
                op->dst_is_fp16,
                op->copy_rows,
                op->slice_cols,
                op->full_row_elems,
                op->slice_col_offset,
                alpha_ptr,
                do_denorm,
                do_wf_scale,
                wf_out_scale,
                bias_order,
                bias_len,
                op->bias_col_offset,
                bias_f32,
                bias_f16);
        } else {
            size_t r;
            for (r = 0u; r < op->copy_rows; ++r) {
                memcpy(op->dst_base + r * op->full_row_bytes + op->slice_off_bytes,
                       op->src_base + r * op->slice_row_bytes,
                       op->slice_row_bytes);
            }
        }
    }
    return LITENPU_OK;
}

static int ort_run_sharded_dynamic_rows_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      total_rows,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    const ort_wf_exec_ctx_t     *wf_ctx,
    char                        *err_out,
    size_t                       err_out_cap)
{
    size_t in_rb[LITENPU_ORT_STACK_IO];
    size_t out_rb[LITENPU_ORT_STACK_IO];
    uint8_t in_dt[LITENPU_ORT_STACK_IO];
    uint8_t out_dt[LITENPU_ORT_STACK_IO];
    uint8_t *in_ptrs[LITENPU_ORT_STACK_IO];
    uint8_t *out_ptrs[LITENPU_ORT_STACK_IO];
    int32_t tier_idx = ort_select_prefill_tier_index(k, total_rows);
    int64_t chunk_rows = 1;
    int64_t row0;
    uint32_t i;

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (tier_idx >= 0) {
        int rc = ort_ensure_sharded_tier_loaded(k, (uint32_t)tier_idx, err_out, err_out_cap);
        if (rc != LITENPU_OK) {
            return rc;
        }
        chunk_rows = (int64_t)k->tier_rows[tier_idx];
    }
    for (i = 0u; i < num_in; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(in_views[i].dtype);
        if (!ort_io_row_geom(&k->in_infos[i], &r, &cols) || eb == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        in_rb[i] = (size_t)(cols * (uint64_t)eb);
        in_dt[i] = in_views[i].dtype;
    }
    for (i = 0u; i < num_out; ++i) {
        uint64_t r = 0ULL, cols = 0ULL;
        uint32_t eb = litenpu_adapter_dtype_elem_bytes(out_views[i].dtype);
        if (!ort_io_row_geom(&k->out_infos[i], &r, &cols) || eb == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        out_rb[i] = (size_t)(cols * (uint64_t)eb);
        out_dt[i] = out_views[i].dtype;
    }

    for (row0 = 0; row0 < total_rows; ) {
        int64_t rem = total_rows - row0;
        int rc;
        if (rem >= chunk_rows) {
            for (i = 0u; i < num_in; ++i) {
                in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, (chunk_rows > 1) ? tier_idx : -1, chunk_rows, chunk_rows,
                in_ptrs, in_dt, out_ptrs, out_dt, wf_ctx, row0, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += chunk_rows;
        } else if (rem == 1) {
            for (i = 0u; i < num_in; ++i) {
                in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, -1, 1, 1,
                in_ptrs, in_dt, out_ptrs, out_dt, wf_ctx, row0, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += 1;
        } else {
            if (wf_ctx != NULL && wf_ctx->in_direct_fused) {
                in_ptrs[0] = (uint8_t *)in_views[0].data + (size_t)row0 * in_rb[0];
            } else {
                size_t need_in = 0u;
                size_t off_in = 0u;
                for (i = 0u; i < num_in; ++i) {
                    need_in += ort_align64((size_t)chunk_rows * in_rb[i]);
                }
                if (!ort_ensure_tail_buf(&slot->tail_in_buf, &slot->tail_in_cap, need_in)) {
                    return LITENPU_ERR_NO_MEM;
                }
                for (i = 0u; i < num_in; ++i) {
                    uint8_t *dst = slot->tail_in_buf + off_in;
                    const uint8_t *src = (const uint8_t *)in_views[i].data + (size_t)row0 * in_rb[i];
                    ort_copy_and_repeat_row0(dst, src, in_rb[i], rem, chunk_rows);
                    in_ptrs[i] = dst;
                    off_in += ort_align64((size_t)chunk_rows * in_rb[i]);
                }
            }
            for (i = 0u; i < num_out; ++i) {
                out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)row0 * out_rb[i];
            }
            rc = ort_run_sharded_group_once(
                k, slot, tier_idx, chunk_rows, rem,
                in_ptrs, in_dt, out_ptrs, out_dt, wf_ctx, row0, err_out, err_out_cap);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row0 += rem;
        }
    }
    return LITENPU_OK;
}

static int ort_run_sharded_batch_in_slot(
    litenpu_ort_kernel_t        *k,
    litenpu_ort_ctx_slot_t      *slot,
    int64_t                      batch_b,
    const litenpu_tensor_view_t *in_views,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *out_views,
    uint32_t                     num_out,
    const ort_wf_exec_ctx_t     *wf_ctx,
    char                        *err_out,
    size_t                       err_out_cap)
{
    size_t in_sb[LITENPU_ORT_STACK_IO];
    size_t out_sb[LITENPU_ORT_STACK_IO];
    uint8_t in_dt[LITENPU_ORT_STACK_IO];
    uint8_t out_dt[LITENPU_ORT_STACK_IO];
    uint8_t *in_ptrs[LITENPU_ORT_STACK_IO];
    uint8_t *out_ptrs[LITENPU_ORT_STACK_IO];
    int64_t sample_rows = 1;
    int64_t b;
    uint32_t i;

    if (num_in > LITENPU_ORT_STACK_IO || num_out > LITENPU_ORT_STACK_IO) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (wf_ctx != NULL && wf_ctx->wf != NULL && num_in > 0u) {
        uint64_t r0 = 1ULL, c0 = 1ULL;
        if (ort_io_row_geom(&k->in_infos[0], &r0, &c0) && r0 > 0ULL) {
            sample_rows = (int64_t)r0;
        }
    }
    for (i = 0u; i < num_in; ++i) {
        in_sb[i] = ort_view_sample_bytes(&k->in_infos[i], in_views[i].dtype);
        in_dt[i] = in_views[i].dtype;
    }
    for (i = 0u; i < num_out; ++i) {
        out_sb[i] = ort_view_sample_bytes(&k->out_infos[i], out_views[i].dtype);
        out_dt[i] = out_views[i].dtype;
    }
    for (b = 0; b < batch_b; ++b) {
        int rc;
        for (i = 0u; i < num_in; ++i) {
            in_ptrs[i] = (uint8_t *)in_views[i].data + (size_t)b * in_sb[i];
        }
        for (i = 0u; i < num_out; ++i) {
            out_ptrs[i] = (uint8_t *)out_views[i].data + (size_t)b * out_sb[i];
        }
        rc = ort_run_sharded_group_once(
            k, slot, -1, 1, 1,
            in_ptrs, in_dt, out_ptrs, out_dt, wf_ctx, b * sample_rows, err_out, err_out_cap);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

typedef struct ort_wf_out_run_meta {
    void   *ort_ptr;
    size_t  rows;
    size_t  cols;
    size_t  f32_off;
    bool    dst_is_fp16;
    bool    direct_q8;
    size_t  q_off;
} ort_wf_out_run_meta_t;

/* Unified host-pointer execution engine shared by BOTH CustomOp (`ort_kernel_compute_v2`)
 * and Plugin EP (`litenpu_ort_core_compute_ext`):
 *   - Validates G-04 wrapper fusion runtime dtypes/shapes/biases.
 *   - Enables OPT-SW2 Direct-INT8 adapter IO + multi-arch SIMD for both sharded
 *     (`num_shards >= 2`) and single-shard (`num_shards < 2`) RAW PREPACK_NONE models,
 *     bypassing `wf_in_f32`, `wf_out_f32`, and `liblitenpu.so` scalar quant/dequant loops.
 *   - Falls back cleanly to vectorized `wf_in_f32`/`wf_out_f32` for non-RAW (`NCHW`/`NCL`),
 *     `PREPACK`, or native-FP32 models. */
static int ort_execute_host_compute_in_slot(
    litenpu_ort_kernel_t   *k,
    litenpu_ort_ctx_slot_t *slot,
    litenpu_tensor_view_t  *in_views,
    size_t                  num_in,
    litenpu_tensor_view_t  *out_views,
    size_t                  num_out,
    bool                    use_dynamic_rows,
    int64_t                 dyn_rows,
    bool                    use_batch_split,
    int64_t                 batch_b,
    char                   *err_msg,
    size_t                  err_msg_cap)
{
    ort_wf_out_run_meta_t wf_out_stack[LITENPU_ORT_STACK_IO];
    ort_wf_out_run_meta_t *wf_out_meta = wf_out_stack;
    ort_wf_out_run_meta_t *wf_out_heap = NULL;
    ort_wf_exec_ctx_t wf_ctx;
    bool single_in_direct_q8[LITENPU_ORT_STACK_IO];
    size_t single_in_elems[LITENPU_ORT_STACK_IO];
    size_t single_in_q_off[LITENPU_ORT_STACK_IO];
    bool single_out_direct_q8[LITENPU_ORT_STACK_IO];
    void *single_out_orig_ptr[LITENPU_ORT_STACK_IO];
    bool single_out_is_fp16[LITENPU_ORT_STACK_IO];
    size_t single_out_elems[LITENPU_ORT_STACK_IO];
    size_t single_out_q_off[LITENPU_ORT_STACK_IO];
    int32_t active_tier_idx = -1;
    bool runtime_in_is_fp16 = false;
    size_t in_rows = 0u, in_cols = 0u;
    size_t i;
    int rc = LITENPU_OK;

    memset(&wf_ctx, 0, sizeof(wf_ctx));
    memset(single_in_direct_q8, 0, sizeof(single_in_direct_q8));
    memset(single_in_elems, 0, sizeof(single_in_elems));
    memset(single_in_q_off, 0, sizeof(single_in_q_off));
    memset(single_out_direct_q8, 0, sizeof(single_out_direct_q8));
    memset(single_out_orig_ptr, 0, sizeof(single_out_orig_ptr));
    memset(single_out_is_fp16, 0, sizeof(single_out_is_fp16));
    memset(single_out_elems, 0, sizeof(single_out_elems));
    memset(single_out_q_off, 0, sizeof(single_out_q_off));

    if (use_dynamic_rows) {
        active_tier_idx = ort_select_prefill_tier_index(k, dyn_rows);
        if (active_tier_idx >= 0) {
            if (k->num_shards >= 2u) {
                rc = ort_ensure_sharded_tier_loaded(
                    k, (uint32_t)active_tier_idx, err_msg, err_msg_cap);
            } else {
                rc = ort_ensure_single_tier_loaded(
                    k, (uint32_t)active_tier_idx, err_msg, err_msg_cap);
            }
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    if (k->wf.enabled) {
        const ort_wrapper_fusion_cfg_t *wf = &k->wf;
        const bool in_allow_fp16 = (wf->in_cast == LITENPU_ORT_WF_CAST_FLOAT16);
        size_t total_out_f32 = 0u;
        size_t total_single_out_q = 0u;
        bool in_direct_ok = false;

        if (num_in != 1u || in_views[0].data == NULL) {
            snprintf(err_msg, err_msg_cap, "Wrapper fusion requires 1 valid input");
            return LITENPU_ERR_INVALID_ARG;
        }
        /* Accept FP32 when ORT CPU EP InsertCastTransformer promotes an interior FP16 edge
         * (`InsertedPrecisionFreeCast_*`), while strictly rejecting FP16 on FP32-only wrappers
         * and rejecting any non-{FP16,FP32} dtype. */
        if (in_views[0].dtype == (uint8_t)LITENPU_DTYPE_FP16) {
            if (!in_allow_fp16) {
                snprintf(err_msg, err_msg_cap,
                         "Wrapper fusion input dtype mismatch: got FP16 when wrapper_in_cast=0 (FP32)");
                return LITENPU_ERR_INVALID_ARG;
            }
            runtime_in_is_fp16 = true;
        } else if (in_views[0].dtype == (uint8_t)LITENPU_DTYPE_FP32) {
            runtime_in_is_fp16 = false;
        } else {
            snprintf(err_msg, err_msg_cap,
                     "Wrapper fusion unsupported runtime input dtype %u (expected FP32%s)",
                     (unsigned)in_views[0].dtype, in_allow_fp16 ? " or FP16" : "");
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        if (!ort_compute_row_col_geom(&in_views[0], &in_rows, &in_cols)) {
            snprintf(err_msg, err_msg_cap, "Invalid input shape for wrapper fusion");
            return LITENPU_ERR_INVALID_ARG;
        }
        if (wf->in_bias_f32 != NULL && wf->in_bias_len != 1u && wf->in_bias_len != in_cols) {
            snprintf(err_msg, err_msg_cap,
                     "Wrapper input bias length mismatch with runtime input dim");
            return LITENPU_ERR_INVALID_ARG;
        }

        if (num_out > LITENPU_ORT_STACK_IO) {
            wf_out_heap = (ort_wf_out_run_meta_t *)calloc(num_out, sizeof(*wf_out_heap));
            if (wf_out_heap == NULL) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating wrapper output metadata");
                return LITENPU_ERR_NO_MEM;
            }
            wf_out_meta = wf_out_heap;
        }

        wf_ctx.wf         = wf;
        wf_ctx.in_is_fp16 = runtime_in_is_fp16;

        for (i = 0u; i < num_out; ++i) {
            const bool out_allow_fp16 = (wf->out_casts[i] == LITENPU_ORT_WF_CAST_FLOAT16);
            bool runtime_out_is_fp16 = false;
            size_t o_rows = 0u, o_cols = 0u;
            bool out_direct_ok = false;

            if (out_views[i].data == NULL) {
                snprintf(err_msg, err_msg_cap, "NULL ORT output tensor data");
                rc = LITENPU_ERR_NULL_PTR;
                goto done;
            }
            if (out_views[i].dtype == (uint8_t)LITENPU_DTYPE_FP16) {
                if (!out_allow_fp16) {
                    snprintf(err_msg, err_msg_cap,
                             "Wrapper fusion output %zu dtype mismatch: got FP16 when wrapper_out_casts[%zu]=0",
                             i, i);
                    rc = LITENPU_ERR_INVALID_ARG;
                    goto done;
                }
                runtime_out_is_fp16 = true;
            } else if (out_views[i].dtype == (uint8_t)LITENPU_DTYPE_FP32) {
                runtime_out_is_fp16 = false;
            } else {
                snprintf(err_msg, err_msg_cap,
                         "Wrapper fusion unsupported runtime output %zu dtype %u (expected FP32%s)",
                         i, (unsigned)out_views[i].dtype, out_allow_fp16 ? " or FP16" : "");
                rc = LITENPU_ERR_UNSUPPORTED_DTYPE;
                goto done;
            }
            if (!ort_compute_row_col_geom(&out_views[i], &o_rows, &o_cols)) {
                snprintf(err_msg, err_msg_cap, "Invalid output shape for wrapper fusion");
                rc = LITENPU_ERR_INVALID_ARG;
                goto done;
            }
            if (wf->out_denorm_mode == LITENPU_ORT_WF_DENORM_ALPHA_MUL && o_rows != in_rows) {
                snprintf(err_msg, err_msg_cap,
                         "Wrapper fusion per-token denorm output row count mismatch");
                rc = LITENPU_ERR_INVALID_ARG;
                goto done;
            }
            if (wf->out_biases[i].order != LITENPU_ORT_WF_BIAS_NONE &&
                wf->out_biases[i].len != 1u && wf->out_biases[i].len != o_cols) {
                snprintf(err_msg, err_msg_cap,
                         "Wrapper output bias length mismatch with runtime output dim");
                rc = LITENPU_ERR_INVALID_ARG;
                goto done;
            }

            if (num_out <= LITENPU_ORT_STACK_IO && out_views[i].bo == NULL) {
                if (k->num_shards >= 2u) {
                    out_direct_ok = ort_shard_wf_output_direct_eligible(
                        k, active_tier_idx, (uint32_t)i);
                } else if (k->out_infos != NULL &&
                           ort_io_direct_q8_eligible(&k->out_infos[i], (uint8_t)LITENPU_IO_DIR_OUTPUT)) {
                    out_direct_ok = true;
                    if (active_tier_idx >= 0) {
                        const litenpu_io_info_t *ti = &k->prefill_tiers[active_tier_idx].out_infos[i];
                        if (!ort_io_direct_q8_eligible(ti, (uint8_t)LITENPU_IO_DIR_OUTPUT) ||
                            !ort_io_quant_exact_match(&k->out_infos[i], ti)) {
                            out_direct_ok = false;
                        }
                    }
                }
            }

            wf_out_meta[i].ort_ptr     = out_views[i].data;
            wf_out_meta[i].rows        = o_rows;
            wf_out_meta[i].cols        = o_cols;
            wf_out_meta[i].f32_off     = 0u;
            wf_out_meta[i].dst_is_fp16 = runtime_out_is_fp16;
            wf_out_meta[i].direct_q8   = out_direct_ok;
            wf_out_meta[i].q_off       = 0u;

            if (out_direct_ok) {
                if (k->num_shards >= 2u) {
                    wf_ctx.out_direct_fused[i] = true;
                } else {
                    size_t elems = o_rows * o_cols;
                    size_t aligned;
                    if (elems > SIZE_MAX - 63u) {
                        snprintf(err_msg, err_msg_cap, "Wrapper Q8 output scratch size overflow");
                        rc = LITENPU_ERR_BOUNDS;
                        goto done;
                    }
                    aligned = ort_align64(elems);
                    if (total_single_out_q > SIZE_MAX - aligned) {
                        snprintf(err_msg, err_msg_cap, "Wrapper Q8 output scratch total overflow");
                        rc = LITENPU_ERR_BOUNDS;
                        goto done;
                    }
                    wf_out_meta[i].q_off = total_single_out_q;
                    total_single_out_q += aligned;
                    single_out_direct_q8[i] = true;
                    single_out_orig_ptr[i]  = out_views[i].data;
                    single_out_is_fp16[i]   = runtime_out_is_fp16;
                    single_out_elems[i]     = elems;
                    single_out_q_off[i]     = wf_out_meta[i].q_off;
                }
            } else if (runtime_out_is_fp16) {
                size_t elems = o_rows * o_cols;
                size_t aligned;
                if (elems > SIZE_MAX - 15u) {
                    snprintf(err_msg, err_msg_cap, "Wrapper output scratch size overflow");
                    rc = LITENPU_ERR_BOUNDS;
                    goto done;
                }
                aligned = ort_align16_elems(elems);
                if (total_out_f32 > SIZE_MAX - aligned) {
                    snprintf(err_msg, err_msg_cap, "Wrapper output scratch total overflow");
                    rc = LITENPU_ERR_BOUNDS;
                    goto done;
                }
                wf_out_meta[i].f32_off = total_out_f32;
                total_out_f32 += aligned;
            }
        }

        if (total_single_out_q > 0u) {
            if (!ort_ensure_aligned64_buf(&slot->q_out_buf, &slot->q_out_cap, total_single_out_q)) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating direct-Q8 output scratch");
                rc = LITENPU_ERR_NO_MEM;
                goto done;
            }
            for (i = 0u; i < num_out; ++i) {
                if (single_out_direct_q8[i]) {
                    out_views[i].data   = slot->q_out_buf + single_out_q_off[i];
                    out_views[i].dtype  = k->out_infos[i].dtype;
                    out_views[i].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
                }
            }
        }

        if (total_out_f32 > 0u) {
            if (!ort_ensure_f32_buf(&slot->wf_out_f32, &slot->wf_out_f32_cap, total_out_f32)) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating wrapper output scratch");
                rc = LITENPU_ERR_NO_MEM;
                goto done;
            }
            for (i = 0u; i < num_out; ++i) {
                if (!wf_out_meta[i].direct_q8 && wf_out_meta[i].dst_is_fp16) {
                    const litenpu_adapter_view_layout_t choice = litenpu_adapter_select_view_layout(
                        (k->out_infos != NULL) ? &k->out_infos[i] : NULL,
                        (uint8_t)LITENPU_DTYPE_FP32,
                        out_views[i].ndim,
                        out_views[i].shape,
                        NULL,
                        NULL);
                    out_views[i].data   = slot->wf_out_f32 + wf_out_meta[i].f32_off;
                    out_views[i].dtype  = (uint8_t)LITENPU_DTYPE_FP32;
                    out_views[i].layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                                              ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                                              : (uint8_t)LITENPU_IO_LAYOUT_RAW;
                }
            }
        }

        if (wf->in_norm_mode == LITENPU_ORT_WF_NORM_ABSMAX_UNIT) {
            if (!ort_ensure_f32_buf(&slot->wf_alpha_f32, &slot->wf_alpha_f32_cap, in_rows)) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating wrapper alpha scratch");
                rc = LITENPU_ERR_NO_MEM;
                goto done;
            }
            wf_ctx.alpha_f32 = slot->wf_alpha_f32;
        }

        if (in_views[0].bo == NULL) {
            if (k->num_shards >= 2u) {
                const litenpu_io_info_t *ref_base = NULL;
                const litenpu_io_info_t *ref_tier = NULL;
                if (ort_shard_all_inputs_same_q8(k, -1, &ref_base) &&
                    (active_tier_idx < 0 ||
                     ort_shard_all_inputs_same_q8(k, active_tier_idx, &ref_tier))) {
                    in_direct_ok = true;
                }
            } else if (k->in_infos != NULL &&
                       ort_io_direct_q8_eligible(&k->in_infos[0], (uint8_t)LITENPU_IO_DIR_INPUT)) {
                in_direct_ok = true;
                if (active_tier_idx >= 0) {
                    const litenpu_io_info_t *ti = &k->prefill_tiers[active_tier_idx].in_infos[0];
                    if (!ort_io_direct_q8_eligible(ti, (uint8_t)LITENPU_IO_DIR_INPUT) ||
                        !ort_io_quant_exact_match(&k->in_infos[0], ti)) {
                        in_direct_ok = false;
                    }
                }
            }
        }

        if (in_direct_ok) {
            if (k->num_shards >= 2u) {
                /* Fused per-strip inside ort_run_sharded_group_once directly into
                 * 64B-aligned slot->shard_shared_q_buf (ZERO wf_in_f32 buffer!). */
                wf_ctx.in_direct_fused = true;
            } else {
                const size_t in_elems = in_rows * in_cols;
                const litenpu_io_info_t *iinfo = &k->in_infos[0];
                if (!ort_ensure_aligned64_buf(&slot->q_in_buf, &slot->q_in_cap, in_elems)) {
                    snprintf(err_msg, err_msg_cap, "Out of memory allocating direct-Q8 input scratch");
                    rc = LITENPU_ERR_NO_MEM;
                    goto done;
                }
                ort_simd_wf_input_to_q8(
                    runtime_in_is_fp16,
                    in_views[0].data,
                    slot->q_in_buf,
                    slot->wf_alpha_f32,
                    in_rows,
                    in_cols,
                    wf->has_in_scale,
                    wf->in_scale,
                    wf->in_bias_f32,
                    wf->in_bias_len,
                    (wf->in_norm_mode == LITENPU_ORT_WF_NORM_ABSMAX_UNIT),
                    wf->in_norm_eps,
                    iinfo->scale,
                    ort_io_effective_zp(iinfo),
                    (iinfo->dtype == (uint8_t)LITENPU_DTYPE_UINT8));
                in_views[0].data   = slot->q_in_buf;
                in_views[0].dtype  = iinfo->dtype;
                in_views[0].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            }
        } else {
            const bool runtime_needs_in_transform =
                runtime_in_is_fp16 ||
                wf->has_in_scale ||
                (wf->in_bias_f32 != NULL) ||
                (wf->in_norm_mode != LITENPU_ORT_WF_NORM_NONE);
            if (runtime_needs_in_transform) {
                const size_t in_elems = in_rows * in_cols;
                const litenpu_adapter_view_layout_t choice = litenpu_adapter_select_view_layout(
                    (k->in_infos != NULL) ? &k->in_infos[0] : NULL,
                    (uint8_t)LITENPU_DTYPE_FP32,
                    in_views[0].ndim,
                    in_views[0].shape,
                    NULL,
                    NULL);
                if (!ort_ensure_f32_buf(&slot->wf_in_f32, &slot->wf_in_f32_cap, in_elems)) {
                    snprintf(err_msg, err_msg_cap, "Out of memory allocating wrapper input scratch");
                    rc = LITENPU_ERR_NO_MEM;
                    goto done;
                }
                ort_wf_apply_input(
                    wf, runtime_in_is_fp16, in_views[0].data,
                    slot->wf_in_f32, slot->wf_alpha_f32, in_rows, in_cols);
                in_views[0].data   = slot->wf_in_f32;
                in_views[0].dtype  = (uint8_t)LITENPU_DTYPE_FP32;
                in_views[0].layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                                         ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                                         : (uint8_t)LITENPU_IO_LAYOUT_RAW;
            }
        }
    } else if (k->num_shards < 2u &&
               num_in <= LITENPU_ORT_STACK_IO &&
               num_out <= LITENPU_ORT_STACK_IO &&
               k->in_infos != NULL && k->out_infos != NULL) {
        /* OPT-SW2 Single-shard non-WF Direct-INT8 adapter IO:
         * Vectorized FP32->Q8 input quant and Q8->FP32 output dequant in 64B-aligned
         * slot scratch buffers for RAW PREPACK_NONE INT8/UINT8 models. */
        size_t total_in_q = 0u;
        size_t total_out_q = 0u;

        for (i = 0u; i < num_in; ++i) {
            if (in_views[i].bo == NULL && in_views[i].data != NULL &&
                in_views[i].dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
                ort_io_direct_q8_eligible(&k->in_infos[i], (uint8_t)LITENPU_IO_DIR_INPUT)) {
                bool ok = true;
                size_t elems = 0u;
                if (active_tier_idx >= 0) {
                    const litenpu_io_info_t *ti = &k->prefill_tiers[active_tier_idx].in_infos[i];
                    if (!ort_io_direct_q8_eligible(ti, (uint8_t)LITENPU_IO_DIR_INPUT) ||
                        !ort_io_quant_exact_match(&k->in_infos[i], ti)) {
                        ok = false;
                    }
                }
                if (ok && ort_view_total_elems(&in_views[i], &elems) &&
                    elems > 0u && elems <= SIZE_MAX - 63u) {
                    size_t aligned = ort_align64(elems);
                    if (total_in_q <= SIZE_MAX - aligned) {
                        single_in_direct_q8[i] = true;
                        single_in_elems[i]     = elems;
                        single_in_q_off[i]     = total_in_q;
                        total_in_q += aligned;
                    }
                }
            }
        }
        if (total_in_q > 0u) {
            if (!ort_ensure_aligned64_buf(&slot->q_in_buf, &slot->q_in_cap, total_in_q)) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating direct-Q8 input scratch");
                rc = LITENPU_ERR_NO_MEM;
                goto done;
            }
            for (i = 0u; i < num_in; ++i) {
                if (single_in_direct_q8[i]) {
                    const litenpu_io_info_t *iinfo = &k->in_infos[i];
                    uint8_t *dst = slot->q_in_buf + single_in_q_off[i];
                    ort_simd_quantize_f32_to_q8(
                        in_views[i].data,
                        dst,
                        single_in_elems[i],
                        iinfo->scale,
                        ort_io_effective_zp(iinfo),
                        (iinfo->dtype == (uint8_t)LITENPU_DTYPE_UINT8));
                    in_views[i].data   = dst;
                    in_views[i].dtype  = iinfo->dtype;
                    in_views[i].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
                }
            }
        }

        for (i = 0u; i < num_out; ++i) {
            if (out_views[i].bo == NULL && out_views[i].data != NULL &&
                out_views[i].dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
                ort_io_direct_q8_eligible(&k->out_infos[i], (uint8_t)LITENPU_IO_DIR_OUTPUT)) {
                bool ok = true;
                size_t elems = 0u;
                if (active_tier_idx >= 0) {
                    const litenpu_io_info_t *ti = &k->prefill_tiers[active_tier_idx].out_infos[i];
                    if (!ort_io_direct_q8_eligible(ti, (uint8_t)LITENPU_IO_DIR_OUTPUT) ||
                        !ort_io_quant_exact_match(&k->out_infos[i], ti)) {
                        ok = false;
                    }
                }
                if (ok && ort_view_total_elems(&out_views[i], &elems) &&
                    elems > 0u && elems <= SIZE_MAX - 63u) {
                    size_t aligned = ort_align64(elems);
                    if (total_out_q <= SIZE_MAX - aligned) {
                        single_out_direct_q8[i] = true;
                        single_out_orig_ptr[i]  = out_views[i].data;
                        single_out_is_fp16[i]   = false;
                        single_out_elems[i]     = elems;
                        single_out_q_off[i]     = total_out_q;
                        total_out_q += aligned;
                    }
                }
            }
        }
        if (total_out_q > 0u) {
            if (!ort_ensure_aligned64_buf(&slot->q_out_buf, &slot->q_out_cap, total_out_q)) {
                snprintf(err_msg, err_msg_cap, "Out of memory allocating direct-Q8 output scratch");
                rc = LITENPU_ERR_NO_MEM;
                goto done;
            }
            for (i = 0u; i < num_out; ++i) {
                if (single_out_direct_q8[i]) {
                    out_views[i].data   = slot->q_out_buf + single_out_q_off[i];
                    out_views[i].dtype  = k->out_infos[i].dtype;
                    out_views[i].layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
                }
            }
        }
    }

    if (k->num_shards >= 2u) {
        const ort_wf_exec_ctx_t *wf_arg = k->wf.enabled ? &wf_ctx : NULL;
        if (use_dynamic_rows) {
            rc = ort_run_sharded_dynamic_rows_in_slot(
                k, slot, dyn_rows, in_views, (uint32_t)num_in,
                out_views, (uint32_t)num_out, wf_arg, err_msg, err_msg_cap);
        } else {
            rc = ort_run_sharded_batch_in_slot(
                k, slot, use_batch_split ? batch_b : 1,
                in_views, (uint32_t)num_in,
                out_views, (uint32_t)num_out, wf_arg, err_msg, err_msg_cap);
        }
    } else if (use_dynamic_rows) {
        rc = ort_run_dynamic_rows_in_slot(
            k, slot, dyn_rows, in_views, (uint32_t)num_in,
            out_views, (uint32_t)num_out, NULL, err_msg, err_msg_cap);
    } else if (use_batch_split) {
        rc = ort_run_batch_split_in_slot(
            k, slot, batch_b, in_views, (uint32_t)num_in,
            out_views, (uint32_t)num_out, err_msg, err_msg_cap);
    } else {
        rc = ort_run_in_slot(
            slot, in_views, (uint32_t)num_in, out_views, (uint32_t)num_out,
            NULL, err_msg, err_msg_cap);
    }

    if (rc == LITENPU_OK) {
        if (k->wf.enabled) {
            const ort_wrapper_fusion_cfg_t *wf = &k->wf;
            const bool do_denorm = (wf->out_denorm_mode == LITENPU_ORT_WF_DENORM_ALPHA_MUL);
            for (i = 0u; i < num_out; ++i) {
                if (k->num_shards >= 2u && i < LITENPU_ORT_STACK_IO && wf_ctx.out_direct_fused[i]) {
                    continue;
                }
                if (k->num_shards < 2u && i < LITENPU_ORT_STACK_IO && single_out_direct_q8[i]) {
                    const litenpu_io_info_t *oinfo = &k->out_infos[i];
                    const float wf_out_scale = wf->has_out_scales ? wf->out_scales[i] : 1.0f;
                    const bool do_wf_scale   = wf->has_out_scales && (wf_out_scale != 1.0f);
                    ort_simd_dequant_scatter_q8_to_fp(
                        (const uint8_t *)out_views[i].data,
                        (oinfo->dtype == (uint8_t)LITENPU_DTYPE_UINT8),
                        oinfo->scale,
                        ort_io_effective_zp(oinfo),
                        wf_out_meta[i].ort_ptr,
                        wf_out_meta[i].dst_is_fp16,
                        wf_out_meta[i].rows,
                        wf_out_meta[i].cols,
                        wf_out_meta[i].cols,
                        0u,
                        do_denorm ? slot->wf_alpha_f32 : NULL,
                        do_denorm,
                        do_wf_scale,
                        wf_out_scale,
                        wf->out_biases[i].order,
                        wf->out_biases[i].len,
                        0u,
                        wf->out_biases[i].f32_data,
                        wf->out_biases[i].f16_data);
                } else {
                    ort_wf_apply_output(
                        wf,
                        (uint32_t)i,
                        wf_out_meta[i].dst_is_fp16,
                        (const float *)out_views[i].data,
                        wf_out_meta[i].ort_ptr,
                        slot->wf_alpha_f32,
                        wf_out_meta[i].rows,
                        wf_out_meta[i].cols);
                }
            }
        } else if (k->num_shards < 2u && num_out <= LITENPU_ORT_STACK_IO) {
            for (i = 0u; i < num_out; ++i) {
                if (single_out_direct_q8[i]) {
                    const litenpu_io_info_t *oinfo = &k->out_infos[i];
                    ort_simd_dequant_scatter_q8_to_fp(
                        (const uint8_t *)out_views[i].data,
                        (oinfo->dtype == (uint8_t)LITENPU_DTYPE_UINT8),
                        oinfo->scale,
                        ort_io_effective_zp(oinfo),
                        single_out_orig_ptr[i],
                        single_out_is_fp16[i],
                        1u,
                        single_out_elems[i],
                        single_out_elems[i],
                        0u,
                        NULL,
                        false,
                        false,
                        1.0f,
                        ORT_SIMD_BIAS_NONE,
                        0u,
                        0u,
                        NULL,
                        NULL);
                }
            }
        }
    }

done:
    free(wf_out_heap);
    return rc;
}

static OrtStatus *ORT_API_CALL ort_kernel_compute_v2(
    void             *op_kernel,
    OrtKernelContext *context)
{
    litenpu_ort_kernel_t *k = (litenpu_ort_kernel_t *)op_kernel;
    const OrtApi *api;
    size_t num_in = 0u;
    size_t num_out = 0u;
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t stack_out[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *in_views = stack_in;
    litenpu_tensor_view_t *out_views = stack_out;
    litenpu_ort_ctx_slot_t *slot = NULL;
    char pool_detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    OrtStatus *st = NULL;
    bool use_dynamic_rows = false;
    bool use_batch_split = false;
    int64_t dyn_rows = 0;
    int64_t batch_b = 1;
    uint32_t dyn_lead_ndim = 0u;
    int64_t dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS];
    size_t i;
    int rc;

    if (k == NULL || k->ort_api == NULL) {
        return NULL;
    }
    api = k->ort_api;
    if (context == NULL) {
        ort_write_kernel_error(k, "NULL OrtKernelContext");
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL OrtKernelContext");
    }
    err_msg[0] = '\0';

    st = api->KernelContext_GetInputCount(context, &num_in);
    if (st != NULL) {
        const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
        ort_write_kernel_error(
            k,
            (api_msg != NULL && api_msg[0] != '\0')
                ? api_msg
                : "KernelContext_GetInputCount failed");
        return st;
    }
    if (api->KernelContext_GetOutputCount != NULL) {
        st = api->KernelContext_GetOutputCount(context, &num_out);
        if (st != NULL) {
            const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
            ort_write_kernel_error(
                k,
                (api_msg != NULL && api_msg[0] != '\0')
                    ? api_msg
                    : "KernelContext_GetOutputCount failed");
            return st;
        }
    } else {
        num_out = k->num_outputs;
    }

    if (num_in != k->num_inputs || num_out != k->num_outputs) {
        char msg[256];
        snprintf(
            msg,
            sizeof(msg),
            "ORT kernel IO count mismatch: got (%zu, %zu), expected (%u, %u)",
            num_in,
            num_out,
            k->num_inputs,
            k->num_outputs
        );
        ort_write_kernel_error(k, msg);
        return ort_make_status(api, ORT_INVALID_ARGUMENT, msg);
    }

    slot = ort_checkout_slot(k, &rc, pool_detail, sizeof(pool_detail));
    if (slot == NULL) {
        const char *msg = (pool_detail[0] != '\0') ? pool_detail : ort_rc_text(rc);
        return ort_make_status(api, ORT_FAIL, msg);
    }

    if (num_in > LITENPU_ORT_STACK_IO) {
        if (slot->in_views == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Missing ORT input view buffer");
            goto cleanup;
        }
        in_views = slot->in_views;
    }
    if (num_out > LITENPU_ORT_STACK_IO) {
        if (slot->out_views == NULL) {
            st = ort_make_status(api, ORT_FAIL, "Missing ORT output view buffer");
            goto cleanup;
        }
        out_views = slot->out_views;
    }

    for (i = 0u; i < num_in; ++i) {
        const OrtValue *in_val = NULL;
        st = api->KernelContext_GetInput(context, i, &in_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (in_val == NULL) {
            st = ort_make_status(api, ORT_INVALID_ARGUMENT, "Missing required input tensor");
            goto cleanup;
        }
        st = ort_fill_tensor_view(
            api,
            in_val,
            (k->in_infos != NULL) ? &k->in_infos[i] : NULL,
            &in_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    if (num_out > 0u && k->out_shapes == NULL) {
        st = ort_make_status(api, ORT_FAIL, "Missing ORT output metadata cache");
        goto cleanup;
    }

    /* Detect dynamic-M row-independent execution ([M, D] / [B, S, D]) when either
     * a prefill package is attached or runtime token rows/rank differ from static M=1. */
    if (k->dynamic_row_eligible && num_in > 0u && in_views[0].ndim >= 2u) {
        uint64_t r0 = 0ULL, c0 = 0ULL;
        bool exact_static = (in_views[0].ndim == (uint32_t)k->in_infos[0].ndim);
        if (exact_static) {
            uint32_t d;
            for (d = 0u; d < in_views[0].ndim; ++d) {
                if (in_views[0].shape[d] != (int64_t)k->in_infos[0].shape[d]) {
                    exact_static = false;
                    break;
                }
            }
        }
        if ((!exact_static || k->num_prefill_tiers > 0u) &&
            ort_io_row_geom(&k->in_infos[0], &r0, &c0) &&
            (uint64_t)in_views[0].shape[in_views[0].ndim - 1u] == c0) {
            int64_t m_rows = 1;
            bool ok = true;
            uint32_t d;
            dyn_lead_ndim = in_views[0].ndim - 1u;
            for (d = 0u; d < dyn_lead_ndim; ++d) {
                if (in_views[0].shape[d] <= 0 ||
                    m_rows > INT64_MAX / in_views[0].shape[d]) {
                    ok = false;
                    break;
                }
                dyn_lead_dims[d] = in_views[0].shape[d];
                m_rows *= dyn_lead_dims[d];
            }
            if (ok && m_rows >= 1) {
                for (i = 1u; i < num_in && ok; ++i) {
                    uint64_t ri = 0ULL, ci = 0ULL;
                    if (!ort_io_row_geom(&k->in_infos[i], &ri, &ci) ||
                        in_views[i].ndim != in_views[0].ndim ||
                        (uint64_t)in_views[i].shape[in_views[i].ndim - 1u] != ci) {
                        ok = false;
                        break;
                    }
                    for (d = 0u; d < dyn_lead_ndim; ++d) {
                        if (in_views[i].shape[d] != dyn_lead_dims[d]) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    use_dynamic_rows = true;
                    dyn_rows = m_rows;
                }
            }
        }
    }

    /* Detect BATCH_SPLIT on B=1 static packages (e.g. 4D CNN [B, C, H, W] with B > 1). */
    if (!use_dynamic_rows && k->batch_split_enable &&
        num_in > 0u && num_out > 0u &&
        num_in <= LITENPU_ORT_STACK_IO && num_out <= LITENPU_ORT_STACK_IO &&
        in_views[0].ndim >= 2u && in_views[0].shape[0] > 1) {
        int64_t cand_b = in_views[0].shape[0];
        bool ok = true;
        for (i = 0u; i < num_in && ok; ++i) {
            uint32_t d;
            if (k->in_infos[i].ndim < 2u || k->in_infos[i].shape[0] != 1u ||
                in_views[i].ndim != (uint32_t)k->in_infos[i].ndim ||
                in_views[i].shape[0] != cand_b) {
                ok = false;
                break;
            }
            for (d = 1u; d < in_views[i].ndim; ++d) {
                if (in_views[i].shape[d] != (int64_t)k->in_infos[i].shape[d]) {
                    ok = false;
                    break;
                }
            }
        }
        for (i = 0u; i < num_out && ok; ++i) {
            if (k->out_shapes[i].ndim < 2u || k->out_shapes[i].dims[0] != 1) {
                ok = false;
                break;
            }
        }
        if (ok) {
            use_batch_split = true;
            batch_b = cand_b;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        OrtValue *out_val = NULL;
        if (use_dynamic_rows) {
            int64_t out_dims[LITENPU_TENSOR_MAX_DIMS];
            uint64_t ro = 0ULL, co = 0ULL;
            uint32_t d;
            if (!ort_io_row_geom(&k->out_infos[i], &ro, &co)) {
                st = ort_make_status(api, ORT_FAIL, "Invalid dynamic output metadata");
                goto cleanup;
            }
            for (d = 0u; d < dyn_lead_ndim; ++d) {
                out_dims[d] = dyn_lead_dims[d];
            }
            out_dims[dyn_lead_ndim] = (int64_t)co;
            st = api->KernelContext_GetOutput(
                context, i, out_dims, (size_t)(dyn_lead_ndim + 1u), &out_val);
        } else if (use_batch_split) {
            int64_t out_dims[4];
            size_t d;
            const litenpu_ort_out_shape_t *shape = &k->out_shapes[i];
            out_dims[0] = batch_b;
            for (d = 1u; d < (size_t)shape->ndim && d < 4u; ++d) {
                out_dims[d] = shape->dims[d];
            }
            st = api->KernelContext_GetOutput(
                context, i, out_dims, (size_t)shape->ndim, &out_val);
        } else {
            const litenpu_ort_out_shape_t *shape = &k->out_shapes[i];
            st = api->KernelContext_GetOutput(
                context, i, shape->dims, (size_t)shape->ndim, &out_val);
        }
        if (st != NULL) {
            goto cleanup;
        }
        if (out_val == NULL) {
            st = ort_make_status(api, ORT_FAIL, "KernelContext_GetOutput returned NULL");
            goto cleanup;
        }
        st = ort_fill_tensor_view(
            api,
            out_val,
            (k->out_infos != NULL) ? &k->out_infos[i] : NULL,
            &out_views[i]);
        if (st != NULL) {
            goto cleanup;
        }
    }

    rc = ort_execute_host_compute_in_slot(
        k, slot, in_views, num_in, out_views, num_out,
        use_dynamic_rows, dyn_rows, use_batch_split, batch_b,
        err_msg, sizeof(err_msg));
    if (rc != LITENPU_OK) {
        OrtErrorCode ec = (rc == LITENPU_ERR_INVALID_ARG || rc == LITENPU_ERR_UNSUPPORTED_DTYPE)
                              ? ORT_INVALID_ARGUMENT
                              : ORT_FAIL;
        st = ort_make_status(
            api,
            ec,
            (err_msg[0] != '\0') ? err_msg : ort_rc_text(rc)
        );
    }

cleanup:
    if (st != NULL && err_msg[0] == '\0') {
        const char *api_msg = (api->GetErrorMessage != NULL) ? api->GetErrorMessage(st) : NULL;
        snprintf(
            err_msg,
            sizeof(err_msg),
            "%s",
            (api_msg != NULL && api_msg[0] != '\0')
                ? api_msg
                : "ORT kernel compute failed"
        );
    }
    ort_return_slot(k, slot, (st != NULL) ? err_msg : NULL);
    return st;
}

static void ORT_API_CALL ort_kernel_destroy(void *op_kernel)
{
    litenpu_ort_custom_op_destroy((litenpu_ort_kernel_t *)op_kernel);
}

static const OrtCustomOp g_litenpu_ort_custom_op = {
    .version                      = LITENPU_ORT_API_VERSION,
    .CreateKernel                 = NULL,
    .GetName                      = ort_get_name,
    .GetExecutionProviderType     = ort_get_ep_type,
    .GetInputType                 = ort_get_input_type,
    .GetInputTypeCount            = ort_get_input_type_count,
    .GetOutputType                = ort_get_output_type,
    .GetOutputTypeCount           = ort_get_output_type_count,
    .KernelCompute                = NULL,
    .KernelDestroy                = ort_kernel_destroy,
    .GetInputCharacteristic       = ort_get_io_characteristic,
    .GetOutputCharacteristic      = ort_get_io_characteristic,
    .GetInputMemoryType           = ort_get_input_mem_type,
    .GetVariadicInputMinArity     = ort_get_variadic_min_arity,
    .GetVariadicInputHomogeneity  = ort_get_variadic_homogeneity,
    .GetVariadicOutputMinArity    = ort_get_variadic_min_arity,
    .GetVariadicOutputHomogeneity = ort_get_variadic_homogeneity,
    .CreateKernelV2               = ort_create_kernel_v2,
    .KernelComputeV2              = ort_kernel_compute_v2,
    .InferOutputShapeFn           = NULL,
    .GetStartVersion              = NULL,
    .GetEndVersion                = NULL,
    .GetMayInplace                = NULL,
    .ReleaseMayInplace            = NULL,
    .GetAliasMap                  = NULL,
    .ReleaseAliasMap              = NULL
};

const OrtCustomOp *litenpu_ort_get_custom_op_descriptor(void)
{
    return &g_litenpu_ort_custom_op;
}

OrtStatus *ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions *options,
    const OrtApiBase  *api_base)
{
    const OrtApi *api;
    OrtCustomOpDomain *domain = NULL;
    OrtStatus *st = NULL;
    ort_domain_entry_t *entry;

    if (api_base == NULL || api_base->GetApi == NULL) {
        return NULL;
    }
    api = api_base->GetApi(LITENPU_ORT_API_VERSION);
    if (api == NULL) {
        api = api_base->GetApi(ORT_API_VERSION);
    }
    if (api == NULL) {
        api = api_base->GetApi(1u);
        if (api != NULL) {
            return ort_make_status(api, ORT_FAIL, "Unsupported ONNX Runtime C API version");
        }
        return NULL;
    }
    if (options == NULL) {
        return ort_make_status(api, ORT_INVALID_ARGUMENT, "NULL OrtSessionOptions in RegisterCustomOps");
    }
    if (api->CreateCustomOpDomain == NULL ||
        api->CustomOpDomain_Add == NULL ||
        api->AddCustomOpDomain == NULL) {
        return ort_make_status(api, ORT_FAIL, "Required ORT CustomOp domain APIs are missing");
    }

    pthread_mutex_lock(&g_ort_domain_mu);
    for (entry = g_ort_domain_list; entry != NULL; entry = entry->next) {
        if (entry->api == api &&
            entry->release_fn == api->ReleaseCustomOpDomain &&
            strcmp(entry->domain_name, LITENPU_ORT_OP_DOMAIN) == 0) {
            domain = entry->domain;
            break;
        }
    }
    if (domain == NULL) {
        st = api->CreateCustomOpDomain(LITENPU_ORT_OP_DOMAIN, &domain);
        if (st != NULL) {
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }
        if (domain == NULL) {
            pthread_mutex_unlock(&g_ort_domain_mu);
            return ort_make_status(api, ORT_FAIL, "CreateCustomOpDomain returned NULL");
        }

        st = api->CustomOpDomain_Add(domain, &g_litenpu_ort_custom_op);
        if (st != NULL) {
            if (api->ReleaseCustomOpDomain != NULL) {
                api->ReleaseCustomOpDomain(domain);
            }
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }

        st = api->AddCustomOpDomain(options, domain);
        if (st != NULL) {
            if (api->ReleaseCustomOpDomain != NULL) {
                api->ReleaseCustomOpDomain(domain);
            }
            pthread_mutex_unlock(&g_ort_domain_mu);
            return st;
        }

        entry = (ort_domain_entry_t *)calloc(1u, sizeof(*entry));
        if (entry != NULL) {
            entry->api        = api;
            entry->domain     = domain;
            entry->release_fn = api->ReleaseCustomOpDomain;
            snprintf(entry->domain_name, sizeof(entry->domain_name), "%s", LITENPU_ORT_OP_DOMAIN);
            entry->next       = g_ort_domain_list;
            g_ort_domain_list = entry;
        }
        pthread_mutex_unlock(&g_ort_domain_mu);
        return NULL;
    }
    pthread_mutex_unlock(&g_ort_domain_mu);

    return api->AddCustomOpDomain(options, domain);
}

/* Shared Framework-Agnostic Core Implementation (Stage 3B — A6.1 / L4.3b) ---------------------- */

static void ort_core_set_err(char *err_buf, size_t err_cap, const char *msg)
{
    if (err_buf != NULL && err_cap > 0u) {
        snprintf(err_buf, err_cap, "%s", (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU core error");
    }
}

litenpu_status_t litenpu_ort_core_device_acquire(
    const char        *uri,
    uint32_t           engine_mask,
    litenpu_device_t **out_dev,
    char              *err_buf,
    size_t             err_cap)
{
    litenpu_device_t *dev = NULL;
    ort_dev_entry_t *entry = NULL;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (out_dev == NULL) {
        ort_core_set_err(err_buf, err_cap, "NULL device output pointer");
        return LITENPU_ERR_NULL_PTR;
    }
    *out_dev = NULL;

    rc = ort_acquire_device(uri, &dev, &entry);
    if (rc != LITENPU_OK || dev == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "device open failed (uri=%s, rc=%d: %s)",
                (uri != NULL && uri[0] != '\0') ? uri : "<auto>",
                rc, ort_rc_text(rc));
        }
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
    }

    rc = ort_validate_engine_mask(dev, engine_mask, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        ort_release_device(dev, entry);
        return rc;
    }

    *out_dev = dev;
    return LITENPU_OK;
}

void litenpu_ort_core_device_release(litenpu_device_t *dev)
{
    ort_dev_entry_t **pp;
    ort_dev_entry_t *victim = NULL;
    litenpu_device_t *to_close = NULL;

    if (dev == NULL) {
        return;
    }

    pthread_mutex_lock(&g_ort_dev_mu);
    for (pp = &g_ort_dev_list; *pp != NULL; pp = &(*pp)->next) {
        if ((*pp)->dev == dev) {
            ort_dev_entry_t *entry = *pp;
            if (entry->refcount > 0u) {
                entry->refcount -= 1u;
            }
            if (entry->refcount == 0u) {
                *pp = entry->next;
                to_close = entry->dev;
                entry->dev = NULL;
                victim = entry;
            }
            if (to_close != NULL) {
                litenpu_close(to_close);
            }
            pthread_mutex_unlock(&g_ort_dev_mu);
            free(victim);
            return;
        }
    }
    pthread_mutex_unlock(&g_ort_dev_mu);

    /* Unpooled fallback (e.g., URI exceeded entry->uri buffer). */
    litenpu_close(dev);
}

size_t litenpu_ort_core_device_open_count(void)
{
    size_t count = 0u;
    ort_dev_entry_t *cur;

    pthread_mutex_lock(&g_ort_dev_mu);
    for (cur = g_ort_dev_list; cur != NULL; cur = cur->next) {
        if (cur->dev != NULL && cur->refcount > 0u) {
            count += 1u;
        }
    }
    pthread_mutex_unlock(&g_ort_dev_mu);
    return count;
}

litenpu_status_t litenpu_ort_core_get_io_counts(
    const litenpu_ort_custom_op_t *kernel,
    size_t                        *out_num_inputs,
    size_t                        *out_num_outputs)
{
    if (kernel == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (out_num_inputs != NULL) {
        *out_num_inputs = (size_t)kernel->num_inputs;
    }
    if (out_num_outputs != NULL) {
        *out_num_outputs = (size_t)kernel->num_outputs;
    }
    return LITENPU_OK;
}

litenpu_status_t litenpu_ort_core_get_io_info(
    const litenpu_ort_custom_op_t *kernel,
    bool                           is_output,
    size_t                         index,
    litenpu_io_info_t             *info_out)
{
    if (kernel == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (is_output) {
        if (index >= (size_t)kernel->num_outputs || kernel->out_infos == NULL) {
            return LITENPU_ERR_BOUNDS;
        }
        *info_out = kernel->out_infos[index];
    } else {
        if (index >= (size_t)kernel->num_inputs || kernel->in_infos == NULL) {
            return LITENPU_ERR_BOUNDS;
        }
        *info_out = kernel->in_infos[index];
    }
    return LITENPU_OK;
}

litenpu_device_t *litenpu_ort_core_kernel_device(const litenpu_ort_custom_op_t *kernel)
{
    return (kernel != NULL) ? kernel->dev : NULL;
}

void litenpu_ort_core_destroy(litenpu_ort_custom_op_t *kernel)
{
    litenpu_ort_custom_op_destroy(kernel);
}

static void ort_core_detect_exec_mode(
    const litenpu_ort_kernel_t  *k,
    const litenpu_tensor_view_t *in_views,
    size_t                       num_in,
    size_t                       num_out,
    bool                        *use_dynamic_rows_out,
    int64_t                     *dyn_rows_out,
    uint32_t                    *dyn_lead_ndim_out,
    int64_t                      dyn_lead_dims_out[LITENPU_TENSOR_MAX_DIMS],
    bool                        *use_batch_split_out,
    int64_t                     *batch_b_out)
{
    size_t i;

    *use_dynamic_rows_out = false;
    *dyn_rows_out         = 0;
    *dyn_lead_ndim_out    = 0u;
    *use_batch_split_out  = false;
    *batch_b_out          = 1;

    if (k == NULL || in_views == NULL || num_in == 0u ||
        k->in_infos == NULL || k->out_infos == NULL) {
        return;
    }

    if (k->dynamic_row_eligible && in_views[0].ndim >= 2u) {
        uint64_t r0 = 0ULL, c0 = 0ULL;
        bool exact_static = (in_views[0].ndim == (uint32_t)k->in_infos[0].ndim);
        if (exact_static) {
            uint32_t d;
            for (d = 0u; d < in_views[0].ndim; ++d) {
                if (in_views[0].shape[d] != (int64_t)k->in_infos[0].shape[d]) {
                    exact_static = false;
                    break;
                }
            }
        }
        if ((!exact_static || k->num_prefill_tiers > 0u) &&
            ort_io_row_geom(&k->in_infos[0], &r0, &c0) &&
            (uint64_t)in_views[0].shape[in_views[0].ndim - 1u] == c0) {
            int64_t m_rows = 1;
            bool ok = true;
            uint32_t lead_nd = in_views[0].ndim - 1u;
            uint32_t d;
            for (d = 0u; d < lead_nd; ++d) {
                if (in_views[0].shape[d] <= 0 ||
                    m_rows > INT64_MAX / in_views[0].shape[d]) {
                    ok = false;
                    break;
                }
                dyn_lead_dims_out[d] = in_views[0].shape[d];
                m_rows *= dyn_lead_dims_out[d];
            }
            if (ok && m_rows >= 1) {
                for (i = 1u; i < num_in && ok; ++i) {
                    uint64_t ri = 0ULL, ci = 0ULL;
                    if (!ort_io_row_geom(&k->in_infos[i], &ri, &ci) ||
                        in_views[i].ndim != in_views[0].ndim ||
                        (uint64_t)in_views[i].shape[in_views[i].ndim - 1u] != ci) {
                        ok = false;
                        break;
                    }
                    for (d = 0u; d < lead_nd; ++d) {
                        if (in_views[i].shape[d] != dyn_lead_dims_out[d]) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    *use_dynamic_rows_out = true;
                    *dyn_rows_out         = m_rows;
                    *dyn_lead_ndim_out    = lead_nd;
                    return;
                }
            }
        }
    }

    if (k->batch_split_enable &&
        num_in > 0u && num_out > 0u &&
        num_in <= LITENPU_ORT_STACK_IO && num_out <= LITENPU_ORT_STACK_IO &&
        k->out_shapes != NULL &&
        in_views[0].ndim >= 2u && in_views[0].shape[0] > 1) {
        int64_t cand_b = in_views[0].shape[0];
        bool ok = true;
        for (i = 0u; i < num_in && ok; ++i) {
            uint32_t d;
            if (k->in_infos[i].ndim < 2u || k->in_infos[i].shape[0] != 1u ||
                in_views[i].ndim != (uint32_t)k->in_infos[i].ndim ||
                in_views[i].shape[0] != cand_b) {
                ok = false;
                break;
            }
            for (d = 1u; d < in_views[i].ndim; ++d) {
                if (in_views[i].shape[d] != (int64_t)k->in_infos[i].shape[d]) {
                    ok = false;
                    break;
                }
            }
        }
        for (i = 0u; i < num_out && ok; ++i) {
            if (k->out_shapes[i].ndim < 2u || k->out_shapes[i].dims[0] != 1) {
                ok = false;
                break;
            }
        }
        if (ok) {
            *use_batch_split_out = true;
            *batch_b_out         = cand_b;
        }
    }
}

static litenpu_status_t ort_core_fill_output_shape(
    const litenpu_ort_custom_op_t *kernel,
    size_t                         output_index,
    bool                           use_dynamic_rows,
    uint32_t                       dyn_lead_ndim,
    const int64_t                  dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS],
    bool                           use_batch_split,
    int64_t                        batch_b,
    int64_t                        dims_out[LITENPU_TENSOR_MAX_DIMS],
    uint32_t                      *ndim_out,
    uint8_t                       *dtype_out)
{
    uint32_t d;

    for (d = 0u; d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        dims_out[d] = 0;
    }
    if (use_dynamic_rows) {
        uint64_t ro = 0ULL, co = 0ULL;
        if (!ort_io_row_geom(&kernel->out_infos[output_index], &ro, &co) ||
            dyn_lead_ndim + 1u > LITENPU_TENSOR_MAX_DIMS) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (d = 0u; d < dyn_lead_ndim; ++d) {
            dims_out[d] = dyn_lead_dims[d];
        }
        dims_out[dyn_lead_ndim] = (int64_t)co;
        *ndim_out = dyn_lead_ndim + 1u;
    } else if (use_batch_split) {
        const litenpu_ort_out_shape_t *sh = &kernel->out_shapes[output_index];
        dims_out[0] = batch_b;
        for (d = 1u; d < (uint32_t)sh->ndim && d < 4u; ++d) {
            dims_out[d] = sh->dims[d];
        }
        *ndim_out = (uint32_t)sh->ndim;
    } else {
        const litenpu_ort_out_shape_t *sh = &kernel->out_shapes[output_index];
        for (d = 0u; d < (uint32_t)sh->ndim && d < 4u; ++d) {
            dims_out[d] = sh->dims[d];
        }
        *ndim_out = (uint32_t)sh->ndim;
    }

    if (dtype_out != NULL) {
        if (kernel->wf.enabled && kernel->wf.out_casts != NULL) {
            *dtype_out = (kernel->wf.out_casts[output_index] == LITENPU_ORT_WF_CAST_FLOAT16)
                             ? (uint8_t)LITENPU_DTYPE_FP16
                             : (uint8_t)LITENPU_DTYPE_FP32;
        } else {
            *dtype_out = kernel->out_infos[output_index].dtype;
        }
    }
    return LITENPU_OK;
}

litenpu_status_t litenpu_ort_core_infer_output_shapes(
    const litenpu_ort_custom_op_t    *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    litenpu_ort_core_shape_info_t    *outputs_out,
    size_t                            num_outputs)
{
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *in_views = stack_in;
    litenpu_tensor_view_t *heap_in = NULL;
    bool use_dynamic_rows = false;
    bool use_batch_split = false;
    int64_t dyn_rows = 0;
    int64_t batch_b = 1;
    uint32_t dyn_lead_ndim = 0u;
    int64_t dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS];
    size_t i;
    uint32_t d;

    if (kernel == NULL || (num_outputs > 0u && outputs_out == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_outputs != (size_t)kernel->num_outputs ||
        kernel->out_infos == NULL || kernel->out_shapes == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (num_inputs != (size_t)kernel->num_inputs ||
        (num_inputs > 0u && inputs == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (num_inputs > LITENPU_ORT_STACK_IO) {
        heap_in = (litenpu_tensor_view_t *)calloc(num_inputs, sizeof(*heap_in));
        if (heap_in == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        in_views = heap_in;
    }
    for (i = 0u; i < num_inputs; ++i) {
        litenpu_tensor_view_init(&in_views[i]);
        in_views[i].ndim  = inputs[i].ndim;
        in_views[i].dtype = inputs[i].dtype;
        for (d = 0u; d < inputs[i].ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            in_views[i].shape[d] = inputs[i].dims[d];
        }
    }

    ort_core_detect_exec_mode(
        kernel, in_views, num_inputs, num_outputs,
        &use_dynamic_rows, &dyn_rows, &dyn_lead_ndim, dyn_lead_dims,
        &use_batch_split, &batch_b);
    free(heap_in);

    for (i = 0u; i < num_outputs; ++i) {
        litenpu_status_t st;
        memset(&outputs_out[i], 0, sizeof(outputs_out[i]));
        st = ort_core_fill_output_shape(
            kernel, i,
            use_dynamic_rows, dyn_lead_ndim, dyn_lead_dims,
            use_batch_split, batch_b,
            outputs_out[i].dims, &outputs_out[i].ndim, &outputs_out[i].dtype);
        if (st != LITENPU_OK) {
            return st;
        }
    }
    return LITENPU_OK;
}

litenpu_status_t litenpu_ort_core_infer_output_shape(
    const litenpu_ort_custom_op_t    *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    size_t                            output_index,
    int64_t                           dims_out[LITENPU_TENSOR_MAX_DIMS],
    uint32_t                         *ndim_out,
    uint8_t                          *dtype_out)
{
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *in_views = stack_in;
    litenpu_tensor_view_t *heap_in = NULL;
    bool use_dynamic_rows = false;
    bool use_batch_split = false;
    int64_t dyn_rows = 0;
    int64_t batch_b = 1;
    uint32_t dyn_lead_ndim = 0u;
    int64_t dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS];
    size_t i;
    uint32_t d;

    if (kernel == NULL || dims_out == NULL || ndim_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (output_index >= (size_t)kernel->num_outputs ||
        kernel->out_infos == NULL || kernel->out_shapes == NULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if (num_inputs != (size_t)kernel->num_inputs ||
        (num_inputs > 0u && inputs == NULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (num_inputs > LITENPU_ORT_STACK_IO) {
        heap_in = (litenpu_tensor_view_t *)calloc(num_inputs, sizeof(*heap_in));
        if (heap_in == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        in_views = heap_in;
    }
    for (i = 0u; i < num_inputs; ++i) {
        litenpu_tensor_view_init(&in_views[i]);
        in_views[i].ndim  = inputs[i].ndim;
        in_views[i].dtype = inputs[i].dtype;
        for (d = 0u; d < inputs[i].ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            in_views[i].shape[d] = inputs[i].dims[d];
        }
    }

    ort_core_detect_exec_mode(
        kernel, in_views, num_inputs, (size_t)kernel->num_outputs,
        &use_dynamic_rows, &dyn_rows, &dyn_lead_ndim, dyn_lead_dims,
        &use_batch_split, &batch_b);
    free(heap_in);

    return ort_core_fill_output_shape(
        kernel, output_index,
        use_dynamic_rows, dyn_lead_ndim, dyn_lead_dims,
        use_batch_split, batch_b,
        dims_out, ndim_out, dtype_out);
}

static int ort_core_populate_view(
    const litenpu_ort_core_io_view_t *src,
    const litenpu_io_info_t          *info,
    litenpu_tensor_view_t            *dst,
    bool                             *is_device_bo_out,
    char                             *err_buf,
    size_t                            err_cap)
{
    uint32_t d;

    if (src == NULL || dst == NULL) {
        ort_core_set_err(err_buf, err_cap, "NULL tensor view");
        return LITENPU_ERR_NULL_PTR;
    }
    if (src->ndim == 0u || src->ndim > LITENPU_TENSOR_MAX_DIMS) {
        ort_core_set_err(err_buf, err_cap, "tensor rank must be in 1..6");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (src->dtype == 0u) {
        ort_core_set_err(err_buf, err_cap, "invalid tensor dtype 0");
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    for (d = 0u; d < src->ndim; ++d) {
        if (src->dims[d] <= 0) {
            ort_core_set_err(err_buf, err_cap, "tensor dimension must be > 0");
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    litenpu_tensor_view_init(dst);
    dst->dtype = src->dtype;
    dst->ndim  = src->ndim;
    for (d = 0u; d < src->ndim; ++d) {
        dst->shape[d] = src->dims[d];
    }

    if (src->is_device_bo != 0u) {
        uint64_t bo_sz;
        if (src->bo == NULL) {
            ort_core_set_err(err_buf, err_cap, "device BO tensor view has NULL bo");
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((src->bo_offset & 63ULL) != 0ULL) {
            ort_core_set_err(err_buf, err_cap, "device BO bo_offset must be 64-byte aligned");
            return LITENPU_ERR_ALIGNMENT;
        }
        bo_sz = litenpu_bo_size(src->bo);
        if (src->bo_offset > bo_sz ||
            (src->bo_size_bytes > 0ULL && src->bo_size_bytes > (bo_sz - src->bo_offset))) {
            ort_core_set_err(err_buf, err_cap, "device BO offset + size exceeds BO allocation");
            return LITENPU_ERR_BOUNDS;
        }
        /* DEVICE_ONLY BO direct IO requires data = NULL and native RAW layout. */
        dst->data      = NULL;
        dst->bo        = src->bo;
        dst->bo_offset = src->bo_offset;
        if (src->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW ||
            (src->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL &&
             info != NULL && info->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW)) {
            dst->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        } else {
            dst->layout = src->layout;
        }
        if (is_device_bo_out != NULL) {
            *is_device_bo_out = true;
        }
        return LITENPU_OK;
    }

    if (src->data == NULL && src->bo == NULL) {
        ort_core_set_err(err_buf, err_cap, "host tensor view has NULL data and NULL bo");
        return LITENPU_ERR_NULL_PTR;
    }
    dst->data      = src->data;
    dst->bo        = src->bo;
    dst->bo_offset = src->bo_offset;
    if (src->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        const litenpu_adapter_view_layout_t choice = litenpu_adapter_select_view_layout(
            info, dst->dtype, dst->ndim, dst->shape, NULL, NULL);
        dst->layout = (choice == LITENPU_ADAPTER_VIEW_LAYOUT_LOGICAL)
                          ? (uint8_t)LITENPU_IO_LAYOUT_LOGICAL
                          : (uint8_t)LITENPU_IO_LAYOUT_RAW;
    } else {
        dst->layout = src->layout;
    }
    return LITENPU_OK;
}

static bool ort_core_views_match_infos(
    const litenpu_tensor_view_t *views,
    const litenpu_io_info_t     *infos,
    size_t                       count)
{
    size_t i;
    if (views == NULL || infos == NULL) {
        return false;
    }
    for (i = 0u; i < count; ++i) {
        uint32_t d;
        if (views[i].ndim != (uint32_t)infos[i].ndim) {
            return false;
        }
        for (d = 0u; d < views[i].ndim; ++d) {
            if (views[i].shape[d] != (int64_t)infos[i].shape[d]) {
                return false;
            }
        }
    }
    return true;
}

litenpu_status_t litenpu_ort_core_compute_ext(
    litenpu_ort_custom_op_t          *kernel,
    const litenpu_ort_core_io_view_t *inputs,
    size_t                            num_inputs,
    const litenpu_ort_core_io_view_t *outputs,
    size_t                            num_outputs,
    char                             *err_buf,
    size_t                            err_cap)
{
    litenpu_tensor_view_t stack_in[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t stack_out[LITENPU_ORT_STACK_IO];
    litenpu_tensor_view_t *in_views = stack_in;
    litenpu_tensor_view_t *out_views = stack_out;
    litenpu_ort_ctx_slot_t *slot = NULL;
    char pool_detail[LITENPU_ORT_ERR_CAP];
    char err_msg[LITENPU_ORT_ERR_CAP];
    bool any_device_bo = false;
    bool use_dynamic_rows = false;
    bool use_batch_split = false;
    int64_t dyn_rows = 0;
    int64_t batch_b = 1;
    uint32_t dyn_lead_ndim = 0u;
    int64_t dyn_lead_dims[LITENPU_TENSOR_MAX_DIMS];
    size_t i;
    int rc = LITENPU_OK;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    err_msg[0] = '\0';

    if (kernel == NULL) {
        ort_core_set_err(err_buf, err_cap, "NULL kernel in litenpu_ort_core_compute_ext");
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_inputs != (size_t)kernel->num_inputs ||
        num_outputs != (size_t)kernel->num_outputs) {
        snprintf(
            err_msg, sizeof(err_msg),
            "kernel IO count mismatch: got (%zu, %zu), expected (%u, %u)",
            num_inputs, num_outputs, kernel->num_inputs, kernel->num_outputs);
        ort_write_kernel_error(kernel, err_msg);
        ort_core_set_err(err_buf, err_cap, err_msg);
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((num_inputs > 0u && inputs == NULL) || (num_outputs > 0u && outputs == NULL)) {
        ort_core_set_err(err_buf, err_cap, "NULL input or output view array");
        ort_write_kernel_error(kernel, "NULL input or output view array");
        return LITENPU_ERR_NULL_PTR;
    }

    slot = ort_checkout_slot(kernel, &rc, pool_detail, sizeof(pool_detail));
    if (slot == NULL) {
        const char *msg = (pool_detail[0] != '\0') ? pool_detail : ort_rc_text(rc);
        ort_core_set_err(err_buf, err_cap, msg);
        return rc;
    }

    if (num_inputs > LITENPU_ORT_STACK_IO) {
        if (slot->in_views == NULL) {
            snprintf(err_msg, sizeof(err_msg), "Missing pooled input view buffer");
            rc = LITENPU_ERR_NO_MEM;
            goto cleanup;
        }
        in_views = slot->in_views;
    }
    if (num_outputs > LITENPU_ORT_STACK_IO) {
        if (slot->out_views == NULL) {
            snprintf(err_msg, sizeof(err_msg), "Missing pooled output view buffer");
            rc = LITENPU_ERR_NO_MEM;
            goto cleanup;
        }
        out_views = slot->out_views;
    }

    for (i = 0u; i < num_inputs; ++i) {
        rc = ort_core_populate_view(
            &inputs[i],
            (kernel->in_infos != NULL) ? &kernel->in_infos[i] : NULL,
            &in_views[i],
            &any_device_bo,
            err_msg,
            sizeof(err_msg));
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }
    for (i = 0u; i < num_outputs; ++i) {
        rc = ort_core_populate_view(
            &outputs[i],
            (kernel->out_infos != NULL) ? &kernel->out_infos[i] : NULL,
            &out_views[i],
            &any_device_bo,
            err_msg,
            sizeof(err_msg));
        if (rc != LITENPU_OK) {
            goto cleanup;
        }
    }

    if (any_device_bo) {
        /* Zero-staging direct-BO path: host-only transforms are explicitly rejected. */
        if (kernel->wf.enabled) {
            snprintf(err_msg, sizeof(err_msg),
                     "G-04 host wrapper fusion is unsupported on device-BO tensors");
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto cleanup;
        }
        if (kernel->num_shards >= 2u) {
            snprintf(err_msg, sizeof(err_msg),
                     "multi-shard execution is unsupported on device-BO tensors");
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto cleanup;
        }
        if (kernel->dynamic_row_eligible && kernel->num_prefill_tiers > 0u &&
            !ort_core_views_match_infos(in_views, kernel->in_infos, num_inputs)) {
            bool matched_tier = false;
            uint32_t t;
            ort_core_detect_exec_mode(
                kernel, in_views, num_inputs, num_outputs,
                &use_dynamic_rows, &dyn_rows, &dyn_lead_ndim, dyn_lead_dims,
                &use_batch_split, &batch_b);
            if (use_dynamic_rows && dyn_rows > 1) {
                for (t = 0u; t < kernel->num_prefill_tiers; ++t) {
                    if ((int64_t)kernel->prefill_tiers[t].rows == dyn_rows) {
                        ort_tier_entry_t *te = &kernel->prefill_tiers[t];
                        rc = ort_ensure_single_tier_loaded(kernel, t, err_msg, sizeof(err_msg));
                        if (rc != LITENPU_OK) {
                            goto cleanup;
                        }
                        if (slot->tier_ctxs[t] == NULL) {
                            rc = ort_create_context_for_model(
                                kernel, te->model, &slot->tier_ctxs[t], err_msg, sizeof(err_msg));
                            if (rc != LITENPU_OK) {
                                goto cleanup;
                            }
                        }
                        rc = litenpu_context_run(
                            slot->tier_ctxs[t], in_views, (uint32_t)num_inputs,
                            out_views, (uint32_t)num_outputs, NULL);
                        if (rc != LITENPU_OK) {
                            const char *cerr = litenpu_context_last_error(slot->tier_ctxs[t]);
                            snprintf(err_msg, sizeof(err_msg), "%s",
                                     (cerr != NULL && cerr[0] != '\0') ? cerr : ort_rc_text(rc));
                        }
                        matched_tier = true;
                        break;
                    }
                }
            }
            if (matched_tier) {
                goto cleanup;
            }
            snprintf(err_msg, sizeof(err_msg),
                     "dynamic row strip-mining requires host-accessible tensors (no exact M-tier match for device BO)");
            rc = LITENPU_ERR_UNSUPPORTED_OP;
            goto cleanup;
        }
        rc = ort_run_in_slot(
            slot, in_views, (uint32_t)num_inputs, out_views, (uint32_t)num_outputs,
            NULL, err_msg, sizeof(err_msg));
        goto cleanup;
    }

    /* Host pointer path: full feature parity with CustomOp (M-tiers, TP2, batch-split, G-04, OPT-SW2). */
    ort_core_detect_exec_mode(
        kernel, in_views, num_inputs, num_outputs,
        &use_dynamic_rows, &dyn_rows, &dyn_lead_ndim, dyn_lead_dims,
        &use_batch_split, &batch_b);

    rc = ort_execute_host_compute_in_slot(
        kernel, slot, in_views, num_inputs, out_views, num_outputs,
        use_dynamic_rows, dyn_rows, use_batch_split, batch_b,
        err_msg, sizeof(err_msg));

cleanup:
    if (rc != LITENPU_OK) {
        if (err_msg[0] == '\0') {
            snprintf(err_msg, sizeof(err_msg), "%s", ort_rc_text(rc));
        }
        ort_core_set_err(err_buf, err_cap, err_msg);
    }
    ort_return_slot(kernel, slot, (rc != LITENPU_OK) ? err_msg : NULL);
    return rc;
}

#ifdef LITENPU_ORT_BUILD_PLUGIN_EP

static uint16_t ort_epc_rd_u16_le(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8));
}

static uint32_t ort_epc_rd_u32_le(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int ort_epc_resolve_fallback_policy(
    const litenpu_epc_parsed_t *epc,
    int                         fallback_policy_override,
    litenpu_fallback_policy_t  *out_policy,
    char                       *err_buf,
    size_t                      err_cap)
{
    int eff;

    if (fallback_policy_override >= 0) {
        eff = fallback_policy_override;
    } else {
        switch (epc->variant_table.fallback_policy) {
        case LP_EPC_FALLBACK_POLICY_AUTO_CPU:  eff = (int)LITENPU_FALLBACK_AUTO_CPU; break;
        case LP_EPC_FALLBACK_POLICY_DISABLED:  eff = (int)LITENPU_FALLBACK_DISABLED; break;
        case LP_EPC_FALLBACK_POLICY_FORCE_CPU: eff = (int)LITENPU_FALLBACK_FORCE_CPU; break;
        default:
            ort_core_set_err(err_buf, err_cap, "invalid EPContext fallback_policy");
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (eff != (int)LITENPU_FALLBACK_AUTO_CPU &&
        eff != (int)LITENPU_FALLBACK_DISABLED &&
        eff != (int)LITENPU_FALLBACK_FORCE_CPU) {
        ort_core_set_err(err_buf, err_cap, "unsupported fallback_policy override");
        return LITENPU_ERR_INVALID_ARG;
    }
    *out_policy = (litenpu_fallback_policy_t)eff;
    return LITENPU_OK;
}

static int ort_epc_load_variant_mmap(
    const litenpu_epc_parsed_t  *epc,
    const litenpu_epc_variant_t *v,
    const char                  *base_dir,
    ort_pkg_mmap_t             **out_mmap,
    char                        *err_buf,
    size_t                       err_cap)
{
    *out_mmap = NULL;
    if ((v->flags & LP_EPC_VARIANT_FLAG_EMBEDDED) != 0u) {
        const uint8_t *blob_ptr = NULL;
        size_t blob_len = 0u;
        uint8_t *copy;
        ort_pkg_mmap_t *m;
        int erc = litenpu_epc_get_variant_blob(epc, v->variant_index, &blob_ptr, &blob_len);
        if (erc != LP_EPC_OK || blob_ptr == NULL || blob_len == 0u) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "EPContext variant %u missing embedded blob (%s)",
                         (unsigned)v->variant_index, litenpu_epc_status_str(erc));
            }
            return LITENPU_ERR_BAD_PACKAGE;
        }
        copy = (uint8_t *)malloc(blob_len);
        if (copy == NULL) {
            ort_core_set_err(err_buf, err_cap, "out of memory copying embedded EPContext v6 blob");
            return LITENPU_ERR_NO_MEM;
        }
        memcpy(copy, blob_ptr, blob_len);
        m = ort_pkg_mmap_from_owned_heap(copy, blob_len);
        if (m == NULL) {
            free(copy);
            ort_core_set_err(err_buf, err_cap, "out of memory wrapping embedded EPContext v6 blob");
            return LITENPU_ERR_NO_MEM;
        }
        *out_mmap = m;
        return LITENPU_OK;
    }

    if ((v->flags & LP_EPC_VARIANT_FLAG_EXTERNAL) != 0u) {
        char rel[LP_EPC_MAX_REL_PATH_BYTES + 1u];
        char io_err[256];
        char *open_path;
        ort_pkg_mmap_t *m = NULL;
        int rc;

        if (v->sidecar_path == NULL || v->sidecar_path_bytes == 0u ||
            v->sidecar_path_bytes > LP_EPC_MAX_REL_PATH_BYTES ||
            litenpu_epc_validate_sidecar_relpath(
                v->sidecar_path, (size_t)v->sidecar_path_bytes) != LP_EPC_OK) {
            ort_core_set_err(err_buf, err_cap, "invalid EPContext external sidecar relative path");
            return LITENPU_ERR_INVALID_ARG;
        }
        memcpy(rel, v->sidecar_path, (size_t)v->sidecar_path_bytes);
        rel[v->sidecar_path_bytes] = '\0';

        open_path = ort_resolve_pkg_path(base_dir, rel, true, io_err, sizeof(io_err));
        if (open_path == NULL) {
            ort_core_set_err(err_buf, err_cap, io_err);
            return LITENPU_ERR_INVALID_ARG;
        }
        rc = ort_pkg_mmap_open_file(open_path, &m, io_err, sizeof(io_err));
        free(open_path);
        if (rc != LITENPU_OK) {
            ort_core_set_err(err_buf, err_cap, io_err);
            return rc;
        }
        rc = ort_epc_verify_pkg_mmap_integrity(
            m,
            v->pkg_byte_length,
            v->pkg_crc32,
            (epc->header.flags & LP_EPC_FLAG_HAS_SHA256) != 0u,
            v->pkg_sha256,
            err_buf,
            err_cap);
        if (rc != LITENPU_OK) {
            ort_pkg_mmap_release(m);
            return rc;
        }
        *out_mmap = m;
        return LITENPU_OK;
    }

    ort_core_set_err(err_buf, err_cap, "EPContext variant neither EMBEDDED nor EXTERNAL");
    return LITENPU_ERR_BAD_PACKAGE;
}

static int ort_epc_stage_lazy_tier_entry(
    const litenpu_epc_parsed_t  *epc,
    const litenpu_epc_variant_t *v,
    const char                  *base_dir,
    ort_tier_entry_t            *te_out,
    char                        *err_buf,
    size_t                       err_cap)
{
    te_out->rows   = v->m_val;
    te_out->loaded = false;

    if ((v->flags & LP_EPC_VARIANT_FLAG_EMBEDDED) != 0u) {
        ort_pkg_mmap_t *m = NULL;
        int rc = ort_epc_load_variant_mmap(epc, v, base_dir, &m, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            return rc;
        }
        te_out->pkg_mmap = m;
        return LITENPU_OK;
    }

    if ((v->flags & LP_EPC_VARIANT_FLAG_EXTERNAL) != 0u) {
        char rel[LP_EPC_MAX_REL_PATH_BYTES + 1u];
        char io_err[256];
        char *open_path;

        if (v->sidecar_path == NULL || v->sidecar_path_bytes == 0u ||
            v->sidecar_path_bytes > LP_EPC_MAX_REL_PATH_BYTES ||
            litenpu_epc_validate_sidecar_relpath(
                v->sidecar_path, (size_t)v->sidecar_path_bytes) != LP_EPC_OK) {
            ort_core_set_err(err_buf, err_cap, "invalid EPContext tier sidecar relative path");
            return LITENPU_ERR_INVALID_ARG;
        }
        memcpy(rel, v->sidecar_path, (size_t)v->sidecar_path_bytes);
        rel[v->sidecar_path_bytes] = '\0';
        open_path = ort_resolve_pkg_path(base_dir, rel, true, io_err, sizeof(io_err));
        if (open_path == NULL) {
            ort_core_set_err(err_buf, err_cap, io_err);
            return LITENPU_ERR_INVALID_ARG;
        }
        te_out->open_path          = open_path;
        te_out->verify_epc_hash    = true;
        te_out->expected_pkg_bytes = v->pkg_byte_length;
        te_out->expected_pkg_crc32 = v->pkg_crc32;
        te_out->has_expected_sha256 = (epc->header.flags & LP_EPC_FLAG_HAS_SHA256) != 0u;
        memcpy(te_out->expected_pkg_sha256, v->pkg_sha256, LP_EPC_SHA256_BYTES);
        return LITENPU_OK;
    }

    ort_core_set_err(err_buf, err_cap, "EPContext tier variant neither EMBEDDED nor EXTERNAL");
    return LITENPU_ERR_BAD_PACKAGE;
}

static int ort_epc_verify_io_counts(
    const litenpu_epc_parsed_t *epc,
    const litenpu_ort_kernel_t *k,
    char                       *err_buf,
    size_t                      err_cap)
{
    uint32_t epc_in = 0u;
    uint32_t epc_out = 0u;
    uint16_t i;

    for (i = 0u; i < epc->io_count; ++i) {
        const litenpu_epc_io_desc_t *io = &epc->ios[i];
        if (io->direction == LP_EPC_IO_DIR_INPUT) {
            epc_in += 1u;
        } else if (io->direction == LP_EPC_IO_DIR_OUTPUT) {
            epc_out += 1u;
        } else if (io->direction == LP_EPC_IO_DIR_STATE_INOUT) {
            if ((io->flags & LP_EPC_IO_FLAG_STATE_INPUT) != 0u) {
                epc_in += 1u;
            } else if ((io->flags & LP_EPC_IO_FLAG_STATE_OUTPUT) != 0u) {
                epc_out += 1u;
            } else {
                epc_in += 1u;
                epc_out += 1u;
            }
        }
    }
    if (epc_in != k->num_inputs || epc_out != k->num_outputs) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(
                err_buf, err_cap,
                "EPContext IO count (%u in, %u out) mismatches loaded package (%u in, %u out)",
                epc_in, epc_out, k->num_inputs, k->num_outputs);
        }
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

static const litenpu_epc_io_desc_t *ort_epc_find_output_io_desc(
    const litenpu_epc_parsed_t *epc,
    uint32_t                    out_ord)
{
    uint32_t seen = 0u;
    uint16_t i;

    if (epc == NULL) {
        return NULL;
    }
    for (i = 0u; i < epc->io_count; ++i) {
        const litenpu_epc_io_desc_t *io = &epc->ios[i];
        if (io->direction == LP_EPC_IO_DIR_OUTPUT ||
            (io->direction == LP_EPC_IO_DIR_STATE_INOUT &&
             (io->flags & LP_EPC_IO_FLAG_STATE_OUTPUT) != 0u)) {
            if (seen == out_ord) {
                return io;
            }
            seen += 1u;
        }
    }
    return NULL;
}

static int ort_epc_apply_wrapper_fusion(
    const litenpu_epc_parsed_t *epc,
    litenpu_ort_kernel_t       *k,
    char                       *err_buf,
    size_t                      err_cap)
{
    const litenpu_epc_wrapper_fusion_t *src;
    ort_wrapper_fusion_cfg_t *wf;
    uint32_t j;
    size_t in_cols = 0u;

    if (!epc->has_wrapper_fusion) {
        return LITENPU_OK;
    }
    src = &epc->wrapper_fusion;
    wf  = &k->wf;
    memset(wf, 0, sizeof(*wf));

    if (src->fusion_version != LP_EPC_WRAPPER_FUSION_VERSION) {
        ort_core_set_err(err_buf, err_cap, "unsupported EPContext wrapper fusion version");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (k->num_inputs != 1u || k->num_outputs == 0u ||
        (uint32_t)src->num_outputs != k->num_outputs ||
        k->in_infos == NULL || k->out_infos == NULL) {
        ort_core_set_err(err_buf, err_cap,
                         "EPContext wrapper fusion IO count mismatch with loaded package");
        return LITENPU_ERR_INVALID_ARG;
    }
    if (k->in_infos[0].ndim >= 1u && k->in_infos[0].ndim <= 4u) {
        in_cols = (size_t)k->in_infos[0].shape[k->in_infos[0].ndim - 1u];
    }

    wf->in_cast         = (int32_t)src->in_cast;
    wf->in_norm_mode    = (int32_t)src->in_norm_mode;
    wf->out_denorm_mode = (int32_t)src->out_denorm_mode;
    if (wf->in_norm_mode == LITENPU_ORT_WF_NORM_ABSMAX_UNIT) {
        wf->in_norm_eps = ort_bits_to_f32(src->in_norm_eps_bits);
    }
    if ((src->flags & LP_EPC_WRAPPER_FLAG_HAS_IN_SCALE) != 0u) {
        wf->has_in_scale = true;
        wf->in_scale     = ort_bits_to_f32(src->in_scale_bits);
    }

    if ((src->flags & LP_EPC_WRAPPER_FLAG_HAS_IN_BIAS) != 0u) {
        uint32_t bi;
        if (src->in_bias_data_raw == NULL || src->in_bias_elem_count == 0u ||
            (in_cols > 0u && src->in_bias_elem_count != 1u &&
             (size_t)src->in_bias_elem_count != in_cols)) {
            ort_core_set_err(err_buf, err_cap, "EPContext wrapper in_bias length mismatch");
            goto fail;
        }
        wf->in_bias_f32 = (float *)malloc((size_t)src->in_bias_elem_count * sizeof(float));
        if (wf->in_bias_f32 == NULL) {
            ort_core_set_err(err_buf, err_cap, "out of memory allocating EPContext wrapper in_bias");
            goto fail_oom;
        }
        for (bi = 0u; bi < src->in_bias_elem_count; ++bi) {
            wf->in_bias_f32[bi] = ort_bits_to_f32(
                ort_epc_rd_u32_le(src->in_bias_data_raw + ((size_t)bi * sizeof(uint32_t))));
        }
        wf->in_bias_len = (size_t)src->in_bias_elem_count;
    }

    wf->num_outputs = k->num_outputs;
    wf->out_casts   = (int32_t *)calloc((size_t)k->num_outputs, sizeof(*wf->out_casts));
    wf->out_biases  = (ort_wf_out_bias_t *)calloc((size_t)k->num_outputs, sizeof(*wf->out_biases));
    if (wf->out_casts == NULL || wf->out_biases == NULL) {
        ort_core_set_err(err_buf, err_cap, "out of memory allocating EPContext wrapper outputs");
        goto fail_oom;
    }

    for (j = 0u; j < k->num_outputs; ++j) {
        int16_t cj = 0;
        if (litenpu_epc_get_wrapper_out_cast(epc, (uint16_t)j, &cj) != LP_EPC_OK) {
            ort_core_set_err(err_buf, err_cap, "failed to read EPContext wrapper out_cast");
            goto fail;
        }
        wf->out_casts[j] = (int32_t)cj;
    }

    if ((src->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_SCALES) != 0u) {
        wf->out_scales = (float *)calloc((size_t)k->num_outputs, sizeof(float));
        if (wf->out_scales == NULL) {
            ort_core_set_err(err_buf, err_cap, "out of memory allocating EPContext wrapper out_scales");
            goto fail_oom;
        }
        for (j = 0u; j < k->num_outputs; ++j) {
            uint32_t sc_bits = 0u;
            if (litenpu_epc_get_wrapper_out_scale_bits(epc, (uint16_t)j, &sc_bits) != LP_EPC_OK) {
                ort_core_set_err(err_buf, err_cap, "failed to read EPContext wrapper out_scale");
                goto fail;
            }
            wf->out_scales[j] = ort_bits_to_f32(sc_bits);
        }
        wf->has_out_scales = true;
    }

    if ((src->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_BIAS) != 0u) {
        uint16_t b_i;
        for (j = 0u; j < k->num_outputs; ++j) {
            uint8_t ord = 0u;
            if (litenpu_epc_get_wrapper_out_bias_order(epc, (uint16_t)j, &ord) != LP_EPC_OK) {
                ort_core_set_err(err_buf, err_cap, "failed to read EPContext wrapper out_bias_order");
                goto fail;
            }
            wf->out_biases[j].order = (int32_t)ord;
        }
        for (b_i = 0u; b_i < src->out_bias_count; ++b_i) {
            litenpu_epc_wrapper_out_bias_t b;
            size_t out_cols_j = 0u;
            uint32_t ei;
            if (litenpu_epc_get_wrapper_out_bias(epc, b_i, &b) != LP_EPC_OK ||
                (uint32_t)b.output_index >= k->num_outputs) {
                ort_core_set_err(err_buf, err_cap, "failed to read EPContext wrapper out_bias record");
                goto fail;
            }
            if (k->out_infos[b.output_index].ndim >= 1u &&
                k->out_infos[b.output_index].ndim <= 4u) {
                out_cols_j = (size_t)k->out_infos[b.output_index].shape[
                    k->out_infos[b.output_index].ndim - 1u];
            }
            if (out_cols_j > 0u && b.elem_count != 1u && (size_t)b.elem_count != out_cols_j) {
                ort_core_set_err(err_buf, err_cap, "EPContext wrapper out_bias length mismatch");
                goto fail;
            }
            wf->out_biases[b.output_index].len = (size_t)b.elem_count;
            if (b.bias_order == LP_EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32) {
                float *dst_f32 = (float *)malloc((size_t)b.elem_count * sizeof(float));
                if (dst_f32 == NULL) {
                    ort_core_set_err(err_buf, err_cap, "out of memory copying EPContext f32 out_bias");
                    goto fail_oom;
                }
                for (ei = 0u; ei < b.elem_count; ++ei) {
                    dst_f32[ei] = ort_bits_to_f32(
                        ort_epc_rd_u32_le(b.data_ptr + ((size_t)ei * sizeof(uint32_t))));
                }
                wf->out_biases[b.output_index].f32_data = dst_f32;
            } else {
                uint16_t *dst_f16 = (uint16_t *)malloc((size_t)b.elem_count * sizeof(uint16_t));
                if (dst_f16 == NULL) {
                    ort_core_set_err(err_buf, err_cap, "out of memory copying EPContext f16 out_bias");
                    goto fail_oom;
                }
                for (ei = 0u; ei < b.elem_count; ++ei) {
                    dst_f16[ei] = ort_epc_rd_u16_le(
                        b.data_ptr + ((size_t)ei * sizeof(uint16_t)));
                }
                wf->out_biases[b.output_index].f16_data = dst_f16;
            }
        }
    }

    wf->needs_in_transform = (wf->in_cast != LITENPU_ORT_WF_CAST_NONE) ||
                             wf->has_in_scale ||
                             (wf->in_bias_f32 != NULL) ||
                             (wf->in_norm_mode != LITENPU_ORT_WF_NORM_NONE);
    wf->enabled            = true;
    return LITENPU_OK;

fail_oom:
    ort_wrapper_fusion_cfg_destroy(wf);
    return LITENPU_ERR_NO_MEM;
fail:
    ort_wrapper_fusion_cfg_destroy(wf);
    return LITENPU_ERR_INVALID_ARG;
}

static int ort_epc_create_sharded_kernel(
    const litenpu_epc_parsed_t *epc,
    const char                 *base_dir,
    const char                 *device_uri_override,
    uint32_t                    eff_engine_mask,
    litenpu_fallback_policy_t   policy,
    litenpu_ort_kernel_t      **out_kernel,
    char                       *err_buf,
    size_t                      err_cap)
{
    const litenpu_epc_variant_table_t *vt = &epc->variant_table;
    const uint32_t num_shards = (uint32_t)vt->num_shards;
    litenpu_ort_kernel_t *k = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_ort_ctx_slot_t *slot = NULL;
    const litenpu_epc_variant_t *base_v[LITENPU_ORT_MAX_SHARDS];
    const litenpu_epc_variant_t *eager_pre_v[LITENPU_ORT_MAX_SHARDS];
    const litenpu_epc_variant_t *tier_v[LITENPU_ORT_MAX_SHARDS][LITENPU_ORT_MAX_PREFILL_TIERS];
    uint32_t tier_cnt[LITENPU_ORT_MAX_SHARDS];
    uint32_t max_node_in = 0u;
    uint32_t max_node_out = 0u;
    uint32_t common_pre_rows = 0u;
    bool has_any_eager_prefill = false;
    uint32_t s, t;
    uint16_t vi;
    int rc = LITENPU_OK;

    memset(base_v, 0, sizeof(base_v));
    memset(eager_pre_v, 0, sizeof(eager_pre_v));
    memset(tier_v, 0, sizeof(tier_v));
    memset(tier_cnt, 0, sizeof(tier_cnt));

    if (num_shards < 2u || num_shards > LITENPU_ORT_MAX_SHARDS) {
        ort_core_set_err(err_buf, err_cap, "EPContext num_shards out of range [2, 8]");
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((uint32_t)vt->shard_in_offset_count != num_shards + 1u ||
        (uint32_t)vt->shard_out_offset_count != num_shards + 1u) {
        ort_core_set_err(err_buf, err_cap, "EPContext shard IO offset array size mismatch");
        return LITENPU_ERR_BAD_PACKAGE;
    }

    /* Group variants by shard and role. */
    for (vi = 0u; vi < vt->variant_count; ++vi) {
        const litenpu_epc_variant_t *v = &epc->variants[vi];
        if ((uint32_t)v->shard_index >= num_shards) {
            ort_core_set_err(err_buf, err_cap, "EPContext variant shard_index out of range");
            return LITENPU_ERR_BAD_PACKAGE;
        }
        s = (uint32_t)v->shard_index;
        if (v->role == LP_EPC_VARIANT_ROLE_DEFAULT || v->role == LP_EPC_VARIANT_ROLE_DECODE) {
            if (base_v[s] != NULL) {
                ort_core_set_err(err_buf, err_cap, "duplicate base variant for shard");
                return LITENPU_ERR_BAD_PACKAGE;
            }
            base_v[s] = v;
        } else if (v->role == LP_EPC_VARIANT_ROLE_PREFILL) {
            if (eager_pre_v[s] != NULL) {
                ort_core_set_err(err_buf, err_cap, "duplicate eager prefill variant for shard");
                return LITENPU_ERR_BAD_PACKAGE;
            }
            eager_pre_v[s] = v;
        } else if (v->role == LP_EPC_VARIANT_ROLE_PREFILL_TIER) {
            if (tier_cnt[s] >= LITENPU_ORT_MAX_PREFILL_TIERS) {
                ort_core_set_err(err_buf, err_cap, "shard prefill tiers exceed hard max");
                return LITENPU_ERR_INVALID_ARG;
            }
            tier_v[s][tier_cnt[s]++] = v;
        } else {
            ort_core_set_err(err_buf, err_cap, "unknown EPContext variant role");
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }

    /* Sort per-shard M-tiers ascending by m_val and verify uniformity across shards. */
    for (s = 0u; s < num_shards; ++s) {
        uint32_t a, b;
        if (base_v[s] == NULL) {
            ort_core_set_err(err_buf, err_cap, "missing base variant for shard");
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (tier_cnt[s] > 0u && eager_pre_v[s] != NULL) {
            ort_core_set_err(err_buf, err_cap, "cannot mix eager PREFILL and PREFILL_TIER variants");
            return LITENPU_ERR_INVALID_ARG;
        }
        for (a = 0u; a < tier_cnt[s]; ++a) {
            for (b = a + 1u; b < tier_cnt[s]; ++b) {
                if (tier_v[s][b]->m_val < tier_v[s][a]->m_val) {
                    const litenpu_epc_variant_t *tmp = tier_v[s][a];
                    tier_v[s][a] = tier_v[s][b];
                    tier_v[s][b] = tmp;
                }
            }
        }
        for (a = 0u; a < tier_cnt[s]; ++a) {
            if (tier_v[s][a]->m_val < 2u ||
                (a > 0u && tier_v[s][a]->m_val <= tier_v[s][a - 1u]->m_val)) {
                ort_core_set_err(err_buf, err_cap, "invalid or duplicate shard M-tier m_val");
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        if (s == 0u) {
            has_any_eager_prefill = (eager_pre_v[0] != NULL);
        } else {
            if ((eager_pre_v[s] != NULL) != has_any_eager_prefill ||
                tier_cnt[s] != tier_cnt[0]) {
                ort_core_set_err(err_buf, err_cap, "shard prefill/tier configuration mismatch");
                return LITENPU_ERR_INVALID_ARG;
            }
            for (t = 0u; t < tier_cnt[0]; ++t) {
                if (tier_v[s][t]->m_val != tier_v[0][t]->m_val) {
                    ort_core_set_err(err_buf, err_cap, "shard M-tier m_val mismatch across shards");
                    return LITENPU_ERR_INVALID_ARG;
                }
            }
        }
    }

    k = (litenpu_ort_kernel_t *)calloc(1u, sizeof(*k));
    if (k == NULL) {
        ort_core_set_err(err_buf, err_cap, "out of memory allocating sharded kernel");
        return LITENPU_ERR_NO_MEM;
    }
    if (pthread_mutex_init(&k->mu, NULL) != 0) {
        free(k);
        return LITENPU_ERR_NO_MEM;
    }
    k->mu_init = true;
    if (pthread_cond_init(&k->cond, NULL) != 0) {
        rc = LITENPU_ERR_NO_MEM;
        goto fail;
    }
    k->cond_init = true;
    if (pthread_mutex_init(&k->tier_mu, NULL) != 0) {
        rc = LITENPU_ERR_NO_MEM;
        goto fail;
    }
    k->tier_mu_init = true;

    rc = ort_acquire_device(device_uri_override, &k->dev, &k->dev_entry);
    if (rc != LITENPU_OK) {
        ort_core_set_err(err_buf, err_cap, "sharded device open failed");
        goto fail;
    }

    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy     = policy;
    mcfg.copy_pkg_blob       = false;
    k->fallback_policy       = policy;
    k->timeout_ms            = mcfg.timeout_ms;
    k->enable_hw_baking      = mcfg.enable_hw_baking;
    k->batch_split_enable    = true;
    k->batch_split_max_chunk = (vt->batch_split_max_chunk > 0u &&
                                vt->batch_split_max_chunk <= LITENPU_ORT_MAX_BATCH_ITEMS)
                                   ? vt->batch_split_max_chunk
                                   : (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS;
    k->strip_batch_enable    = (vt->strip_batch_enable != 0u);
    k->num_shards            = num_shards;
    k->engine_mask           = eff_engine_mask;
    k->supports_device_only_bo = ort_query_supports_device_only_bo(k->dev);
    k->dynamic_row_eligible  = true;

    for (s = 0u; s < num_shards; ++s) {
        ort_shard_desc_t *sd = &k->shards[s];
        ort_model_pair_bundle_t pair;
        ort_pkg_mmap_t *pkg_mmap = NULL;
        ort_pkg_mmap_t *pre_mmap = NULL;
        uint32_t in_b = 0u, in_e = 0u, out_b = 0u, out_e = 0u;
        uint32_t j;

        if (litenpu_epc_get_shard_in_offset(epc, (uint16_t)s, &in_b) != LP_EPC_OK ||
            litenpu_epc_get_shard_in_offset(epc, (uint16_t)(s + 1u), &in_e) != LP_EPC_OK ||
            litenpu_epc_get_shard_out_offset(epc, (uint16_t)s, &out_b) != LP_EPC_OK ||
            litenpu_epc_get_shard_out_offset(epc, (uint16_t)(s + 1u), &out_e) != LP_EPC_OK ||
            in_e < in_b || out_e < out_b) {
            ort_core_set_err(err_buf, err_cap, "invalid EPContext shard IO offsets");
            rc = LITENPU_ERR_BAD_PACKAGE;
            goto fail;
        }

        rc = ort_epc_load_variant_mmap(epc, base_v[s], base_dir, &pkg_mmap, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            goto fail;
        }
        if (eager_pre_v[s] != NULL) {
            rc = ort_epc_load_variant_mmap(epc, eager_pre_v[s], base_dir, &pre_mmap, err_buf, err_cap);
            if (rc != LITENPU_OK) {
                ort_pkg_mmap_release(pkg_mmap);
                goto fail;
            }
        }
        for (t = 0u; t < tier_cnt[s]; ++t) {
            rc = ort_epc_stage_lazy_tier_entry(
                epc, tier_v[s][t], base_dir, &sd->tiers[t], err_buf, err_cap);
            if (rc != LITENPU_OK) {
                ort_pkg_mmap_release(pre_mmap);
                ort_pkg_mmap_release(pkg_mmap);
                goto fail;
            }
        }

        rc = ort_load_and_validate_model_pair(
            k->dev, &mcfg,
            pkg_mmap, NULL, 0u,
            pre_mmap, NULL, 0u,
            NULL, NULL,
            true, &pair, err_buf, err_cap);
        ort_pkg_mmap_release(pre_mmap);
        ort_pkg_mmap_release(pkg_mmap);
        if (rc != LITENPU_OK) {
            goto fail;
        }

        sd->model               = pair.model;
        sd->model_mmap          = pair.model_mmap;
        sd->base_model_bo_bytes = pair.base_model_bo_bytes;
        sd->num_inputs          = pair.num_inputs;
        sd->num_outputs         = pair.num_outputs;
        sd->in_infos            = pair.in_infos;
        sd->out_infos           = pair.out_infos;
        if (tier_cnt[s] == 0u && pair.has_eager_prefill) {
            sd->tiers[0] = pair.eager_prefill;
        }
        if (!pair.dynamic_row_eligible) {
            k->dynamic_row_eligible = false;
        }
        memset(&pair, 0, sizeof(pair));

        if (sd->num_inputs != (in_e - in_b) || sd->num_outputs != (out_e - out_b)) {
            ort_core_set_err(err_buf, err_cap, "EPContext shard model IO count mismatches shard map");
            rc = LITENPU_ERR_INVALID_ARG;
            goto fail;
        }
        sd->in_node_indices = (uint32_t *)calloc(sd->num_inputs, sizeof(*sd->in_node_indices));
        sd->out_bindings    = (ort_shard_out_binding_t *)calloc(sd->num_outputs, sizeof(*sd->out_bindings));
        if (!sd->in_node_indices || !sd->out_bindings) {
            rc = LITENPU_ERR_NO_MEM;
            goto fail;
        }
        for (j = 0u; j < sd->num_inputs; ++j) {
            uint32_t ni = 0u;
            if (litenpu_epc_get_shard_in_index(epc, (uint16_t)(in_b + j), &ni) != LP_EPC_OK ||
                ni > 1024u) {
                ort_core_set_err(err_buf, err_cap, "invalid EPContext shard input index");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
            sd->in_node_indices[j] = ni;
            if (ni + 1u > max_node_in) {
                max_node_in = ni + 1u;
            }
        }
        for (j = 0u; j < sd->num_outputs; ++j) {
            litenpu_epc_out_map_entry_t om;
            ort_shard_out_binding_t *ob = &sd->out_bindings[j];
            if (litenpu_epc_get_out_map_entry(epc, (uint16_t)(out_b + j), &om) != LP_EPC_OK ||
                om.out_idx > 1024u) {
                ort_core_set_err(err_buf, err_cap, "invalid EPContext shard out_map entry");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
            ob->node_out_idx = om.out_idx;
            ob->map_mode     = (om.mode == LP_EPC_OUT_MAP_MODE_WHOLE)
                                   ? LITENPU_ORT_OUT_MAP_WHOLE
                                   : LITENPU_ORT_OUT_MAP_SLICE_AXIS;
            ob->axis         = (int32_t)om.axis;
            ob->slice_offset = (int64_t)om.slice_offset;
            ob->slice_extent = (int64_t)om.slice_length;
            if (ob->node_out_idx + 1u > max_node_out) {
                max_node_out = ob->node_out_idx + 1u;
            }
            if (ob->map_mode == LITENPU_ORT_OUT_MAP_SLICE_AXIS) {
                const litenpu_epc_io_desc_t *out_io = ort_epc_find_output_io_desc(epc, om.out_idx);
                int32_t pkg_ndim = (int32_t)sd->out_infos[j].ndim;
                int32_t onnx_rank = (out_io != NULL && out_io->rank > 0u)
                                        ? (int32_t)out_io->rank
                                        : pkg_ndim;
                int32_t ax;
                if (k->strip_batch_enable && onnx_rank > pkg_ndim && pkg_ndim >= 2) {
                    int32_t raw_ax = ob->axis;
                    int32_t lead_collapse = onnx_rank - pkg_ndim;
                    if (raw_ax < 0) {
                        raw_ax += onnx_rank;
                    }
                    if (raw_ax > lead_collapse && raw_ax < onnx_rank) {
                        ob->axis = raw_ax - lead_collapse;
                    } else if (raw_ax >= 0 && raw_ax <= lead_collapse) {
                        ob->axis = 0;
                    }
                }
                ax = (ob->axis < 0) ? (pkg_ndim + ob->axis) : ob->axis;
                if (ax < 0 || ax >= pkg_ndim || ax != pkg_ndim - 1) {
                    k->dynamic_row_eligible = false;
                }
            }
        }
        if (tier_cnt[0] == 0u && has_any_eager_prefill) {
            if (s == 0u) {
                common_pre_rows = sd->tiers[0].rows;
            } else if (sd->tiers[0].rows != common_pre_rows) {
                ort_core_set_err(err_buf, err_cap, "EPContext shard prefill row mismatch");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
        }
    }

    if (max_node_in == 0u || max_node_out == 0u) {
        ort_core_set_err(err_buf, err_cap, "EPContext sharded kernel has zero inputs or outputs");
        rc = LITENPU_ERR_INVALID_ARG;
        goto fail;
    }
    if ((has_any_eager_prefill || tier_cnt[0] > 0u) && !k->dynamic_row_eligible) {
        ort_core_set_err(err_buf, err_cap, "EPContext sharded prefill requires M=1 row-independent shards");
        rc = LITENPU_ERR_INVALID_ARG;
        goto fail;
    }

    k->num_inputs  = max_node_in;
    k->num_outputs = max_node_out;
    if (tier_cnt[0] > 0u) {
        k->num_prefill_tiers = tier_cnt[0];
        for (t = 0u; t < tier_cnt[0]; ++t) {
            k->tier_rows[t]   = tier_v[0][t]->m_val;
            k->tier_loaded[t] = false;
        }
    } else if (has_any_eager_prefill) {
        k->num_prefill_tiers = 1u;
        k->tier_rows[0]      = common_pre_rows;
        k->tier_loaded[0]    = true;
    }

    k->in_infos   = (litenpu_io_info_t *)calloc(k->num_inputs, sizeof(*k->in_infos));
    k->out_infos  = (litenpu_io_info_t *)calloc(k->num_outputs, sizeof(*k->out_infos));
    k->out_shapes = (litenpu_ort_out_shape_t *)calloc(k->num_outputs, sizeof(*k->out_shapes));
    if (!k->in_infos || !k->out_infos || !k->out_shapes) {
        rc = LITENPU_ERR_NO_MEM;
        goto fail;
    }

    {
        uint32_t ni;
        for (ni = 0u; ni < k->num_inputs; ++ni) {
            bool seen = false;
            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_inputs; ++j) {
                    if (sd->in_node_indices[j] != ni) {
                        continue;
                    }
                    if (!seen) {
                        k->in_infos[ni] = sd->in_infos[j];
                        seen = true;
                    } else if (sd->in_infos[j].ndim != k->in_infos[ni].ndim ||
                               sd->in_infos[j].byte_size != k->in_infos[ni].byte_size) {
                        ort_core_set_err(err_buf, err_cap, "shared shard input shape mismatch");
                        rc = LITENPU_ERR_INVALID_ARG;
                        goto fail;
                    }
                }
            }
            if (!seen) {
                ort_core_set_err(err_buf, err_cap, "unmapped node input in shard_in_indices");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
        }
    }

    {
        uint32_t oi;
        for (oi = 0u; oi < k->num_outputs; ++oi) {
            bool have_any = false;
            int32_t oi_mode = -1;
            int32_t oi_axis = -1;
            uint32_t whole_cnt = 0u;
            int64_t iv_off[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            int64_t iv_end[LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO];
            uint32_t iv_cnt = 0u;

            for (s = 0u; s < num_shards; ++s) {
                const ort_shard_desc_t *sd = &k->shards[s];
                uint32_t j;
                for (j = 0u; j < sd->num_outputs; ++j) {
                    const ort_shard_out_binding_t *ob = &sd->out_bindings[j];
                    const litenpu_io_info_t *info_j = &sd->out_infos[j];
                    if (ob->node_out_idx != oi) {
                        continue;
                    }
                    if (!have_any) {
                        k->out_infos[oi] = *info_j;
                        oi_mode = ob->map_mode;
                        have_any = true;
                    } else if (ob->map_mode != oi_mode) {
                        ort_core_set_err(err_buf, err_cap, "mixed WHOLE and SLICE_AXIS on same output");
                        rc = LITENPU_ERR_INVALID_ARG;
                        goto fail;
                    }
                    if (ob->map_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                        whole_cnt += 1u;
                    } else {
                        int32_t ax = (ob->axis < 0) ? ((int32_t)info_j->ndim + ob->axis) : ob->axis;
                        uint32_t d;
                        if (ax < 0 || ax >= (int32_t)info_j->ndim ||
                            ob->slice_offset < 0 || ob->slice_extent <= 0 ||
                            ob->slice_offset > (INT64_MAX - ob->slice_extent) ||
                            (int64_t)info_j->shape[ax] != ob->slice_extent ||
                            iv_cnt >= (uint32_t)(LITENPU_ORT_MAX_SHARDS * LITENPU_ORT_STACK_IO)) {
                            ort_core_set_err(err_buf, err_cap, "invalid shard output slice bounds");
                            rc = LITENPU_ERR_INVALID_ARG;
                            goto fail;
                        }
                        if (oi_axis < 0) {
                            oi_axis = ax;
                        } else if (ax != oi_axis || info_j->ndim != k->out_infos[oi].ndim ||
                                   !ort_io_quant_compatible(&k->out_infos[oi], info_j)) {
                            ort_core_set_err(err_buf, err_cap, "incompatible sliced shard outputs");
                            rc = LITENPU_ERR_INVALID_ARG;
                            goto fail;
                        }
                        for (d = 0u; d < info_j->ndim; ++d) {
                            if ((int32_t)d != ax && info_j->shape[d] != k->out_infos[oi].shape[d]) {
                                ort_core_set_err(err_buf, err_cap, "sliced output non-axis dim mismatch");
                                rc = LITENPU_ERR_INVALID_ARG;
                                goto fail;
                            }
                        }
                        iv_off[iv_cnt] = ob->slice_offset;
                        iv_end[iv_cnt] = ob->slice_offset + ob->slice_extent;
                        iv_cnt += 1u;
                    }
                }
            }
            if (!have_any) {
                ort_core_set_err(err_buf, err_cap, "unmapped node output in shard_out_map");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail;
            }
            if (oi_mode == LITENPU_ORT_OUT_MAP_WHOLE) {
                if (whole_cnt != 1u) {
                    ort_core_set_err(err_buf, err_cap, "WHOLE output mapped by != 1 shard");
                    rc = LITENPU_ERR_INVALID_ARG;
                    goto fail;
                }
            } else {
                uint32_t eb = litenpu_adapter_dtype_elem_bytes(k->out_infos[oi].dtype);
                uint64_t elems = 1ULL;
                int64_t cursor = 0;
                uint32_t a, b, d;
                for (a = 0u; a < iv_cnt; ++a) {
                    for (b = a + 1u; b < iv_cnt; ++b) {
                        if (iv_off[b] < iv_off[a]) {
                            int64_t to = iv_off[a], te = iv_end[a];
                            iv_off[a] = iv_off[b]; iv_end[a] = iv_end[b];
                            iv_off[b] = to;        iv_end[b] = te;
                        }
                    }
                }
                for (a = 0u; a < iv_cnt; ++a) {
                    if (iv_off[a] != cursor || iv_end[a] <= cursor) {
                        ort_core_set_err(err_buf, err_cap, "output slices have gap or overlap");
                        rc = LITENPU_ERR_INVALID_ARG;
                        goto fail;
                    }
                    cursor = iv_end[a];
                }
                if (eb == 0u || cursor <= 0 || cursor > 0xFFFFFFFFLL) {
                    ort_core_set_err(err_buf, err_cap, "invalid sliced output extent");
                    rc = LITENPU_ERR_INVALID_ARG;
                    goto fail;
                }
                k->out_infos[oi].shape[oi_axis] = (uint32_t)cursor;
                for (d = 0u; d < k->out_infos[oi].ndim; ++d) {
                    uint64_t dim_v = (uint64_t)k->out_infos[oi].shape[d];
                    if (dim_v == 0ULL || elems > (0xFFFFFFFFULL / dim_v)) {
                        rc = LITENPU_ERR_BOUNDS;
                        goto fail;
                    }
                    elems *= dim_v;
                }
                if (elems > (0xFFFFFFFFULL / (uint64_t)eb)) {
                    rc = LITENPU_ERR_BOUNDS;
                    goto fail;
                }
                k->out_infos[oi].byte_size = (uint32_t)(elems * (uint64_t)eb);
            }
            ort_fill_out_shape(&k->out_shapes[oi], &k->out_infos[oi]);
        }
    }

    rc = ort_alloc_slot(k, &slot, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        goto fail;
    }
    k->slots      = slot;
    k->free_slots = slot;
    k->idle_slots = 1u;
    *out_kernel   = k;
    return LITENPU_OK;

fail:
    litenpu_ort_custom_op_destroy(k);
    return rc;
}

litenpu_status_t litenpu_ort_core_create_from_epc(
    const litenpu_epc_parsed_t *epc,
    const char                 *base_dir,
    const char                 *device_uri_override,
    uint32_t                    engine_mask_override,
    int                         has_engine_mask_override,
    int                         fallback_policy,
    litenpu_ort_custom_op_t   **out_kernel,
    char                       *err_buf,
    size_t                      err_cap)
{
    const char *eff_dir;
    litenpu_fallback_policy_t eff_policy = LITENPU_FALLBACK_DISABLED;
    uint32_t eff_engine_mask = (has_engine_mask_override != 0) ? engine_mask_override : 0u;
    litenpu_device_t *probe_dev = NULL;
    ort_dev_entry_t *probe_entry = NULL;
    litenpu_hw_info_t hw_info;
    litenpu_ort_kernel_t *k = NULL;
    int rc;

    if (err_buf != NULL && err_cap > 0u) {
        err_buf[0] = '\0';
    }
    if (epc == NULL || out_kernel == NULL) {
        ort_core_set_err(err_buf, err_cap, "NULL EPContext or kernel output pointer");
        return LITENPU_ERR_NULL_PTR;
    }
    *out_kernel = NULL;
    if (!epc->valid || epc->variant_table.variant_count == 0u ||
        epc->variant_table.num_shards == 0u) {
        ort_core_set_err(err_buf, err_cap, "EPContext envelope is not valid or has no variants");
        return LITENPU_ERR_INVALID_ARG;
    }

    rc = ort_epc_resolve_fallback_policy(epc, fallback_policy, &eff_policy, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        return rc;
    }

    eff_dir = (base_dir != NULL && base_dir[0] != '\0') ? base_dir : getenv("LITENPU_ORT_PKG_DIR");

    /* Acquire shared device once up-front to validate engine_mask and HW fingerprint before loading. */
    rc = ort_acquire_device(device_uri_override, &probe_dev, &probe_entry);
    if (rc != LITENPU_OK || probe_dev == NULL) {
        if (err_buf != NULL && err_cap > 0u) {
            snprintf(err_buf, err_cap, "EPContext device open failed (rc=%d: %s)",
                     rc, ort_rc_text(rc));
        }
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
    }
    rc = ort_validate_engine_mask(probe_dev, eff_engine_mask, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        ort_release_device(probe_dev, probe_entry);
        return rc;
    }
    if (litenpu_get_hw_info(probe_dev, &hw_info) == LITENPU_OK) {
        int hrc = litenpu_epc_verify_hw_info(epc, &hw_info);
        if (hrc != LP_EPC_OK) {
            if (err_buf != NULL && err_cap > 0u) {
                snprintf(err_buf, err_cap, "EPContext hardware fingerprint mismatch (%s)",
                         litenpu_epc_status_str(hrc));
            }
            ort_release_device(probe_dev, probe_entry);
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
    }

    if (epc->variant_table.num_shards >= 2u) {
        rc = ort_epc_create_sharded_kernel(
            epc, eff_dir, device_uri_override, eff_engine_mask, eff_policy,
            &k, err_buf, err_cap);
    } else {
        const litenpu_epc_variant_t *base_v = NULL;
        const litenpu_epc_variant_t *eager_pre_v = NULL;
        const litenpu_epc_variant_t *tier_v[LITENPU_ORT_MAX_PREFILL_TIERS];
        uint32_t tier_cnt = 0u;
        uint32_t tier_rows_arr[LITENPU_ORT_MAX_PREFILL_TIERS];
        ort_pkg_mmap_t *base_mmap = NULL;
        ort_pkg_mmap_t *pre_mmap = NULL;
        uint16_t vi;
        uint32_t a, b, t;

        memset(tier_v, 0, sizeof(tier_v));
        memset(tier_rows_arr, 0, sizeof(tier_rows_arr));

        for (vi = 0u; vi < epc->variant_table.variant_count; ++vi) {
            const litenpu_epc_variant_t *v = &epc->variants[vi];
            if (v->shard_index != 0u) {
                ort_core_set_err(err_buf, err_cap, "non-zero shard_index on single-shard EPContext");
                rc = LITENPU_ERR_BAD_PACKAGE;
                goto fail_release_probe;
            }
            if (v->role == LP_EPC_VARIANT_ROLE_DEFAULT || v->role == LP_EPC_VARIANT_ROLE_DECODE) {
                if (base_v != NULL) {
                    ort_core_set_err(err_buf, err_cap, "duplicate base variant in EPContext");
                    rc = LITENPU_ERR_BAD_PACKAGE;
                    goto fail_release_probe;
                }
                base_v = v;
            } else if (v->role == LP_EPC_VARIANT_ROLE_PREFILL) {
                if (eager_pre_v != NULL) {
                    ort_core_set_err(err_buf, err_cap, "duplicate eager prefill variant in EPContext");
                    rc = LITENPU_ERR_BAD_PACKAGE;
                    goto fail_release_probe;
                }
                eager_pre_v = v;
            } else if (v->role == LP_EPC_VARIANT_ROLE_PREFILL_TIER) {
                if (tier_cnt >= LITENPU_ORT_MAX_PREFILL_TIERS) {
                    ort_core_set_err(err_buf, err_cap, "EPContext prefill tiers exceed hard max");
                    rc = LITENPU_ERR_INVALID_ARG;
                    goto fail_release_probe;
                }
                tier_v[tier_cnt++] = v;
            } else {
                ort_core_set_err(err_buf, err_cap, "unknown EPContext variant role");
                rc = LITENPU_ERR_BAD_PACKAGE;
                goto fail_release_probe;
            }
        }
        if (base_v == NULL) {
            ort_core_set_err(err_buf, err_cap, "EPContext missing base DEFAULT/DECODE variant");
            rc = LITENPU_ERR_BAD_PACKAGE;
            goto fail_release_probe;
        }
        if (tier_cnt > 0u && eager_pre_v != NULL) {
            ort_core_set_err(err_buf, err_cap, "EPContext cannot mix eager PREFILL and PREFILL_TIER");
            rc = LITENPU_ERR_INVALID_ARG;
            goto fail_release_probe;
        }
        for (a = 0u; a < tier_cnt; ++a) {
            for (b = a + 1u; b < tier_cnt; ++b) {
                if (tier_v[b]->m_val < tier_v[a]->m_val) {
                    const litenpu_epc_variant_t *tmp = tier_v[a];
                    tier_v[a] = tier_v[b];
                    tier_v[b] = tmp;
                }
            }
        }
        for (a = 0u; a < tier_cnt; ++a) {
            if (tier_v[a]->m_val < 2u ||
                (a > 0u && tier_v[a]->m_val <= tier_v[a - 1u]->m_val)) {
                ort_core_set_err(err_buf, err_cap, "invalid or duplicate EPContext M-tier m_val");
                rc = LITENPU_ERR_INVALID_ARG;
                goto fail_release_probe;
            }
            tier_rows_arr[a] = tier_v[a]->m_val;
        }

        rc = ort_epc_load_variant_mmap(epc, base_v, eff_dir, &base_mmap, err_buf, err_cap);
        if (rc != LITENPU_OK) {
            goto fail_release_probe;
        }
        if (eager_pre_v != NULL) {
            rc = ort_epc_load_variant_mmap(epc, eager_pre_v, eff_dir, &pre_mmap, err_buf, err_cap);
            if (rc != LITENPU_OK) {
                ort_pkg_mmap_release(base_mmap);
                goto fail_release_probe;
            }
        }

        rc = ort_kernel_create_common(
            device_uri_override,
            base_mmap, NULL, 0u,
            pre_mmap, NULL, 0u,
            (tier_cnt > 0u) ? tier_rows_arr : NULL,
            NULL,
            tier_cnt,
            NULL, NULL,
            eff_policy, &k, err_buf, err_cap);
        ort_pkg_mmap_release(pre_mmap);
        ort_pkg_mmap_release(base_mmap);
        if (rc != LITENPU_OK) {
            goto fail_release_probe;
        }

        for (t = 0u; t < tier_cnt; ++t) {
            rc = ort_epc_stage_lazy_tier_entry(
                epc, tier_v[t], eff_dir, &k->prefill_tiers[t], err_buf, err_cap);
            if (rc != LITENPU_OK) {
                litenpu_ort_custom_op_destroy(k);
                k = NULL;
                goto fail_release_probe;
            }
        }
        k->strip_batch_enable = (epc->variant_table.strip_batch_enable != 0u);
        if (epc->variant_table.batch_split_max_chunk > 0u) {
            k->batch_split_max_chunk =
                (epc->variant_table.batch_split_max_chunk > LITENPU_ORT_MAX_BATCH_ITEMS)
                    ? (uint32_t)LITENPU_ORT_MAX_BATCH_ITEMS
                    : epc->variant_table.batch_split_max_chunk;
        }
        if (eff_engine_mask != 0u) {
            /* Rebuild initial idle slot under the requested engine_mask if non-default. */
            litenpu_ort_ctx_slot_t *new_slot = NULL;
            k->engine_mask = eff_engine_mask;
            rc = ort_alloc_slot(k, &new_slot, err_buf, err_cap);
            if (rc != LITENPU_OK) {
                litenpu_ort_custom_op_destroy(k);
                k = NULL;
                goto fail_release_probe;
            }
            if (k->slots != NULL) {
                ort_destroy_single_slot(k->slots);
            }
            k->slots      = new_slot;
            k->free_slots = new_slot;
            k->idle_slots = 1u;
        }
    }

    if (rc != LITENPU_OK || k == NULL) {
        goto fail_release_probe;
    }

    rc = ort_epc_verify_io_counts(epc, k, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        litenpu_ort_custom_op_destroy(k);
        k = NULL;
        goto fail_release_probe;
    }

    rc = ort_epc_apply_wrapper_fusion(epc, k, err_buf, err_cap);
    if (rc != LITENPU_OK) {
        litenpu_ort_custom_op_destroy(k);
        k = NULL;
        goto fail_release_probe;
    }

    ort_release_device(probe_dev, probe_entry);
    *out_kernel = k;
    return LITENPU_OK;

fail_release_probe:
    ort_release_device(probe_dev, probe_entry);
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
}

#endif /* LITENPU_ORT_BUILD_PLUGIN_EP */
