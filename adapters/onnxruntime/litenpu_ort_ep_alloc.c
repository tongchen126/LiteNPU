/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin EP device BO allocator implementation (Stage 3B — A6.2b / L4.3c-2).
 *
 * Implements `OrtAllocator` (ORT 1.32.0, 8 fields) over real
 * `LITENPU_BO_FLAG_DEVICE_ONLY` buffer objects acquired from the shared
 * process-wide device pool (`litenpu_ort_core_device_acquire()`). Each
 * non-zero allocation registers a synthetic 64-byte-aligned non-dereferenceable
 * handle range in a process-global mutex-protected slab registry (with a 64-byte
 * guard gap between allocations) so ORT's `MemoryPatternPlanner` sub-allocations
 * `(uint8_t *)base + byte_offset` resolve cleanly via `litenpu_ort_ep_bo_resolve()`;
 * OOM or backend failure returns `NULL` without ever falling back to host `malloc()`.
 */

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include "litenpu_ort_ep_alloc.h"

#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LITENPU_ORT_EP_ALLOC_MAGIC      UINT64_C(0x4C4E5055414C4C43) /* "LNPUALLC" */
#define LITENPU_ORT_EP_ALLOC_ALIGN      ((size_t)64u)
#define LITENPU_ORT_EP_POOL_MAX_ENTRIES 32u
#define LITENPU_ORT_EP_POOL_MAX_BYTES   (UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024))

typedef struct ep_bo_pool_entry {
    litenpu_bo_t *bo;
    uint64_t      alloc_size;
    uint64_t      bo_size;
} ep_bo_pool_entry_t;

typedef struct litenpu_ort_ep_allocator {
    OrtAllocator                  base; /* MUST remain first member for OrtAllocator* casting */
    uint64_t                      magic;
    const OrtApi                 *ort_api;
    const OrtEpApi               *ep_api;
    OrtMemoryInfo                *owned_mem_info;
    litenpu_device_t             *device;
    litenpu_ort_ep_resolve_dev_fn resolve_fn;
    void                         *resolve_ctx;
    int                           is_deferred;
    uint32_t                      vendor_id;
    pthread_mutex_t               mu;
    int                           mu_init;
    /* Stats protected by `mu` */
    uint64_t                      num_allocs;
    uint64_t                      num_reserves;
    uint64_t                      live_allocs;
    uint64_t                      bytes_in_use;
    uint64_t                      max_bytes_in_use;
    uint64_t                      total_allocated_bytes;
    uint64_t                      max_alloc_size;
    int64_t                       mem_limit_bytes;
    /* Bounded per-session DEVICE_ONLY BO pool (used ONLY when is_deferred == 0; protected by `mu`) */
    ep_bo_pool_entry_t            pool[LITENPU_ORT_EP_POOL_MAX_ENTRIES];
    size_t                        pool_count;
    uint64_t                      pool_bytes;
} litenpu_ort_ep_allocator_t;

typedef char litenpu_ort_ep_alloc_base_offset_check[
    (offsetof(litenpu_ort_ep_allocator_t, base) == 0u) ? 1 : -1];

/* Process-Global Synthetic BO Handle Range Registry -------------------------------------------- */

typedef struct ep_bo_slab_entry {
    uintptr_t                         handle_base;
    uint64_t                          logical_size;
    uint64_t                          alloc_size;
    uint64_t                          bo_size;
    uint32_t                          flags;
    litenpu_device_t                 *device;
    litenpu_bo_t                     *bo;
    const litenpu_ort_ep_allocator_t *owner;
} ep_bo_slab_entry_t;

typedef struct ep_bo_registry {
    pthread_rwlock_t    mu;
    ep_bo_slab_entry_t *entries; /* Strictly sorted in ascending `handle_base` order */
    size_t              count;
    size_t              capacity;
    uintptr_t           next_handle;
} ep_bo_registry_t;

/*
 * Lock order invariant (deadlock-free): always acquire `allocator->mu` BEFORE
 * `g_ep_bo_reg.mu`. `litenpu_ort_ep_bo_resolve()` acquires ONLY a read lock
 * on `g_ep_bo_reg.mu`.
 */
static ep_bo_registry_t g_ep_bo_reg = {
    PTHREAD_RWLOCK_INITIALIZER,
    NULL,
    0u,
    0u,
    LITENPU_ORT_EP_HANDLE_BASE
};

static void ep_alloc_drain_pool_locked(litenpu_ort_ep_allocator_t *self)
{
    size_t i;

    for (i = 0u; i < self->pool_count; ++i) {
        if (self->pool[i].bo != NULL && self->device != NULL) {
            (void)litenpu_bo_free(self->device, self->pool[i].bo);
        }
        self->pool[i].bo         = NULL;
        self->pool[i].alloc_size = 0u;
        self->pool[i].bo_size    = 0u;
    }
    self->pool_count = 0u;
    self->pool_bytes = 0u;
}

static void ep_bo_registry_shrink_if_empty_locked(void)
{
    if (g_ep_bo_reg.count == 0u && g_ep_bo_reg.entries != NULL) {
        free(g_ep_bo_reg.entries);
        g_ep_bo_reg.entries  = NULL;
        g_ep_bo_reg.capacity = 0u;
    }
}

/* Forward declarations for vtable identity checks */
static void *ORT_API_CALL ep_alloc_alloc(struct OrtAllocator *this_, size_t size);
static void ORT_API_CALL ep_alloc_free(struct OrtAllocator *this_, void *p);
static const struct OrtMemoryInfo *ORT_API_CALL ep_alloc_info(const struct OrtAllocator *this_);
static void *ORT_API_CALL ep_alloc_reserve(struct OrtAllocator *this_, size_t size);
static OrtStatus *ORT_API_CALL ep_alloc_get_stats(
    const struct OrtAllocator *this_,
    OrtKeyValuePairs         **out);
static OrtStatus *ORT_API_CALL ep_alloc_shrink(struct OrtAllocator *this_);

/* Internal Helpers ----------------------------------------------------------------------------- */

static OrtStatus *ep_alloc_make_status(
    const OrtApi *ort_api,
    OrtErrorCode  code,
    const char   *msg)
{
    if (ort_api == NULL || ort_api->CreateStatus == NULL) {
        return NULL;
    }
    return ort_api->CreateStatus(code, (msg != NULL && msg[0] != '\0') ? msg : "LiteNPU EP allocator error");
}

/*
 * Check vtable slots inside `struct OrtAllocator` BEFORE dereferencing any
 * trailing `litenpu_ort_ep_allocator_t` members so passing a foreign
 * `OrtAllocator*` never reads past `sizeof(OrtAllocator)`.
 */
static const litenpu_ort_ep_allocator_t *ep_alloc_from_const(const struct OrtAllocator *allocator)
{
    const litenpu_ort_ep_allocator_t *self;

    if (allocator == NULL) {
        return NULL;
    }
    if (allocator->Alloc != ep_alloc_alloc ||
        allocator->Free != ep_alloc_free ||
        allocator->Info != ep_alloc_info) {
        return NULL;
    }
    self = (const litenpu_ort_ep_allocator_t *)allocator;
    if (self->magic != LITENPU_ORT_EP_ALLOC_MAGIC) {
        return NULL;
    }
    return self;
}

static litenpu_ort_ep_allocator_t *ep_alloc_from_mut(struct OrtAllocator *allocator)
{
    const litenpu_ort_ep_allocator_t *cself = ep_alloc_from_const(allocator);
    if (cself == NULL) {
        return NULL;
    }
    return (litenpu_ort_ep_allocator_t *)allocator;
}

static OrtStatus *ep_alloc_clone_mem_info(
    const OrtApi        *ort_api,
    const OrtMemoryInfo *src_mem_info,
    OrtMemoryInfo      **out_owned,
    uint32_t            *out_vendor_id)
{
    static const size_t k_align_probes[] = {
        64u, 0u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 32u, 16u
    };
    const char *name = LITENPU_ORT_EP_MEM_NAME;
    OrtMemoryInfoDeviceType dev_type = OrtMemoryInfoDeviceType_NPU;
    uint32_t vendor_id = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
    int device_id = 0;
    OrtDeviceMemoryType dev_mem_type = OrtDeviceMemoryType_DEFAULT;
    OrtAllocatorType alloc_type = OrtDeviceAllocator;
    OrtStatus *st = NULL;
    OrtMemoryInfo *cloned = NULL;
    size_t i;

    if (out_owned == NULL || out_vendor_id == NULL) {
        return ep_alloc_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "litenpu_ort_ep_allocator_create: internal output pointer is NULL");
    }
    *out_owned = NULL;
    *out_vendor_id = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;

    if (ort_api->CreateMemoryInfo_V2 == NULL || ort_api->ReleaseMemoryInfo == NULL) {
        return ep_alloc_make_status(ort_api, ORT_FAIL,
                                    "litenpu_ort_ep_allocator_create: OrtApi missing CreateMemoryInfo_V2/ReleaseMemoryInfo");
    }

    if (src_mem_info == NULL) {
        st = ort_api->CreateMemoryInfo_V2(
            name,
            dev_type,
            vendor_id,
            (int32_t)device_id,
            dev_mem_type,
            LITENPU_ORT_EP_ALLOC_ALIGN,
            alloc_type,
            &cloned);
        if (st != NULL) {
            return st;
        }
        if (cloned == NULL) {
            return ep_alloc_make_status(ort_api, ORT_FAIL,
                                        "litenpu_ort_ep_allocator_create: CreateMemoryInfo_V2 returned NULL");
        }
        *out_owned = cloned;
        *out_vendor_id = vendor_id;
        return NULL;
    }

    if (ort_api->MemoryInfoGetDeviceType == NULL ||
        ort_api->MemoryInfoGetVendorId == NULL) {
        return ep_alloc_make_status(ort_api, ORT_FAIL,
                                    "litenpu_ort_ep_allocator_create: OrtApi missing MemoryInfo device/vendor getters");
    }

    ort_api->MemoryInfoGetDeviceType(src_mem_info, &dev_type);
    if (dev_type != OrtMemoryInfoDeviceType_NPU) {
        return ep_alloc_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "litenpu_ort_ep_allocator_create: mem_info is not OrtMemoryInfoDeviceType_NPU");
    }

    vendor_id = ort_api->MemoryInfoGetVendorId(src_mem_info);
    if (vendor_id != (uint32_t)LITENPU_ORT_EP_VENDOR_ID) {
        return ep_alloc_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "litenpu_ort_ep_allocator_create: mem_info vendor_id does not match LiteNPU");
    }

    if (ort_api->MemoryInfoGetDeviceMemType != NULL) {
        dev_mem_type = ort_api->MemoryInfoGetDeviceMemType(src_mem_info);
    }

    if (ort_api->MemoryInfoGetName != NULL) {
        const char *queried_name = NULL;
        st = ort_api->MemoryInfoGetName(src_mem_info, &queried_name);
        if (st != NULL) {
            return st;
        }
        if (queried_name != NULL && queried_name[0] != '\0') {
            name = queried_name;
        }
    }

    if (ort_api->MemoryInfoGetId != NULL) {
        st = ort_api->MemoryInfoGetId(src_mem_info, &device_id);
        if (st != NULL) {
            return st;
        }
    }

    if (ort_api->MemoryInfoGetType != NULL) {
        st = ort_api->MemoryInfoGetType(src_mem_info, &alloc_type);
        if (st != NULL) {
            return st;
        }
        if (alloc_type == OrtInvalidAllocator) {
            alloc_type = OrtDeviceAllocator;
        }
    }

    /*
     * ORT 1.32.0 includes `alignment` in `OrtMemoryDevice` / `CompareMemoryInfo`
     * equality, yet exposes no `MemoryInfoGetAlignment` getter. Probe common
     * alignments against `CompareMemoryInfo` so the owned clone preserves exact
     * equality with `src_mem_info` (whether registered with 64B or 0B alignment).
     */
    if (ort_api->CompareMemoryInfo != NULL) {
        for (i = 0u; i < (sizeof(k_align_probes) / sizeof(k_align_probes[0])); ++i) {
            OrtMemoryInfo *cand = NULL;
            int cmp = -1;

            st = ort_api->CreateMemoryInfo_V2(
                name,
                dev_type,
                vendor_id,
                (int32_t)device_id,
                dev_mem_type,
                k_align_probes[i],
                alloc_type,
                &cand);
            if (st != NULL) {
                if (ort_api->ReleaseStatus != NULL) {
                    ort_api->ReleaseStatus(st);
                }
                continue;
            }
            if (cand == NULL) {
                continue;
            }
            st = ort_api->CompareMemoryInfo(src_mem_info, cand, &cmp);
            if (st == NULL && cmp == 0) {
                *out_owned = cand;
                *out_vendor_id = vendor_id;
                return NULL;
            }
            if (st != NULL && ort_api->ReleaseStatus != NULL) {
                ort_api->ReleaseStatus(st);
            }
            ort_api->ReleaseMemoryInfo(cand);
        }
    }

    /* Fallback when CompareMemoryInfo is unavailable or a non-standard alignment was passed. */
    st = ort_api->CreateMemoryInfo_V2(
        name,
        dev_type,
        vendor_id,
        (int32_t)device_id,
        dev_mem_type,
        LITENPU_ORT_EP_ALLOC_ALIGN,
        alloc_type,
        &cloned);
    if (st != NULL) {
        return st;
    }
    if (cloned == NULL) {
        return ep_alloc_make_status(ort_api, ORT_FAIL,
                                    "litenpu_ort_ep_allocator_create: CreateMemoryInfo_V2 returned NULL");
    }
    *out_owned = cloned;
    *out_vendor_id = vendor_id;
    return NULL;
}

static void *ep_alloc_impl(struct OrtAllocator *this_, size_t size, int is_reserve)
{
    litenpu_ort_ep_allocator_t *self = ep_alloc_from_mut(this_);
    litenpu_bo_t *bo = NULL;
    size_t alloc_size;
    uint64_t handle_advance;
    uint64_t tracked_bytes = 0u;
    uintptr_t handle_base = 0u;
    int acquired_deferred_now = 0;
    int reused_from_pool = 0;
    int rc;

    if (self == NULL) {
        return NULL;
    }
    if (size == 0u) {
        return NULL;
    }
    if (size > (SIZE_MAX - (LITENPU_ORT_EP_ALLOC_ALIGN - 1u))) {
        return NULL;
    }
    alloc_size = (size + (LITENPU_ORT_EP_ALLOC_ALIGN - 1u)) & ~(LITENPU_ORT_EP_ALLOC_ALIGN - 1u);
    if ((uint64_t)alloc_size > (UINT64_MAX - (uint64_t)LITENPU_ORT_EP_HANDLE_GUARD)) {
        return NULL;
    }
    handle_advance = (uint64_t)alloc_size + (uint64_t)LITENPU_ORT_EP_HANDLE_GUARD;
    if (handle_advance > (uint64_t)(LITENPU_ORT_EP_HANDLE_LIMIT - LITENPU_ORT_EP_HANDLE_BASE)) {
        return NULL;
    }

    pthread_mutex_lock(&self->mu);
    if (self->device == NULL) {
        char uri[256];
        char err_buf[256];
        uint32_t emask = 0u;
        litenpu_device_t *dev = NULL;
        litenpu_bo_alloc_caps_t bo_caps;
        litenpu_device_info_t dinfo;

        if (self->is_deferred == 0 || self->resolve_fn == NULL) {
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
        uri[0] = '\0';
        err_buf[0] = '\0';
        self->resolve_fn(self->resolve_ctx, uri, sizeof(uri), &emask);
        rc = litenpu_ort_core_device_acquire(uri, emask, &dev, err_buf, sizeof(err_buf));
        if (rc != LITENPU_OK || dev == NULL) {
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
        memset(&bo_caps, 0, sizeof(bo_caps));
        rc = litenpu_bo_alloc_caps(dev, &bo_caps);
        if (rc != LITENPU_OK ||
            (bo_caps.caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY) == 0u ||
            (bo_caps.supported_alloc_flags & (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) == 0u) {
            litenpu_ort_core_device_release(dev);
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
        self->device = dev;
        acquired_deferred_now = 1;
        memset(&dinfo, 0, sizeof(dinfo));
        if (litenpu_get_device_info(dev, &dinfo) == LITENPU_OK &&
            dinfo.mem_total_bytes > 0u &&
            dinfo.mem_total_bytes <= (uint64_t)INT64_MAX) {
            self->mem_limit_bytes = (int64_t)dinfo.mem_total_bytes;
        }
    }

    /*
     * Per-session allocators (`is_deferred == 0`) reuse exact-size freed
     * `DEVICE_ONLY` BOs from the bounded LIFO pool to avoid repeated kernel
     * VRAM scrub overhead across inference steps. Deferred factory allocators
     * never pool so cross-session URI switches release devices cleanly.
     */
    if (self->is_deferred == 0 && self->device != NULL && self->pool_count > 0u) {
        size_t i;
        for (i = self->pool_count; i > 0u; --i) {
            size_t idx = i - 1u;
            if (self->pool[idx].alloc_size == (uint64_t)alloc_size &&
                self->pool[idx].bo != NULL) {
                bo            = self->pool[idx].bo;
                tracked_bytes = self->pool[idx].bo_size;
                if (self->pool_bytes >= tracked_bytes) {
                    self->pool_bytes -= tracked_bytes;
                } else {
                    self->pool_bytes = 0u;
                }
                if (idx + 1u < self->pool_count) {
                    memmove(
                        &self->pool[idx],
                        &self->pool[idx + 1u],
                        (self->pool_count - (idx + 1u)) * sizeof(ep_bo_pool_entry_t));
                }
                self->pool_count -= 1u;
                reused_from_pool = 1;
                break;
            }
        }
    }

    if (reused_from_pool == 0) {
        rc = litenpu_bo_alloc_ex(
            self->device,
            LITENPU_BO_RAW,
            (uint64_t)alloc_size,
            (uint64_t)LITENPU_ORT_EP_ALLOC_ALIGN,
            (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY,
            &bo);
        if (rc != LITENPU_OK || bo == NULL) {
            if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
                litenpu_ort_core_device_release(self->device);
                self->device = NULL;
            }
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }

        /* Hard invariant: DEVICE_ONLY BOs must never expose a host CPU pointer. */
        if (litenpu_bo_host_ptr(bo) != NULL) {
            (void)litenpu_bo_free(self->device, bo);
            if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
                litenpu_ort_core_device_release(self->device);
                self->device = NULL;
            }
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }

        tracked_bytes = litenpu_bo_size(bo);
        if (tracked_bytes == 0u) {
            tracked_bytes = (uint64_t)alloc_size;
        }
        if (tracked_bytes < (uint64_t)size) {
            (void)litenpu_bo_free(self->device, bo);
            if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
                litenpu_ort_core_device_release(self->device);
                self->device = NULL;
            }
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
    }

    pthread_rwlock_wrlock(&g_ep_bo_reg.mu);
    if (g_ep_bo_reg.next_handle < LITENPU_ORT_EP_HANDLE_BASE ||
        g_ep_bo_reg.next_handle > LITENPU_ORT_EP_HANDLE_LIMIT ||
        handle_advance > (uint64_t)(LITENPU_ORT_EP_HANDLE_LIMIT - g_ep_bo_reg.next_handle)) {
        pthread_rwlock_unlock(&g_ep_bo_reg.mu);
        (void)litenpu_bo_free(self->device, bo);
        if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
            litenpu_ort_core_device_release(self->device);
            self->device = NULL;
        }
        pthread_mutex_unlock(&self->mu);
        return NULL;
    }

    if (g_ep_bo_reg.count == g_ep_bo_reg.capacity) {
        size_t new_cap = (g_ep_bo_reg.capacity == 0u) ? 16u : (g_ep_bo_reg.capacity * 2u);
        ep_bo_slab_entry_t *grown;
        if (new_cap < g_ep_bo_reg.capacity ||
            new_cap > (SIZE_MAX / sizeof(ep_bo_slab_entry_t))) {
            pthread_rwlock_unlock(&g_ep_bo_reg.mu);
            (void)litenpu_bo_free(self->device, bo);
            if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
                litenpu_ort_core_device_release(self->device);
                self->device = NULL;
            }
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
        grown = (ep_bo_slab_entry_t *)realloc(
            g_ep_bo_reg.entries, new_cap * sizeof(ep_bo_slab_entry_t));
        if (grown == NULL) {
            pthread_rwlock_unlock(&g_ep_bo_reg.mu);
            (void)litenpu_bo_free(self->device, bo);
            if (acquired_deferred_now != 0 && self->live_allocs == 0u) {
                litenpu_ort_core_device_release(self->device);
                self->device = NULL;
            }
            pthread_mutex_unlock(&self->mu);
            return NULL;
        }
        g_ep_bo_reg.entries  = grown;
        g_ep_bo_reg.capacity = new_cap;
    }

    handle_base = g_ep_bo_reg.next_handle;
    g_ep_bo_reg.next_handle = (uintptr_t)((uint64_t)handle_base + handle_advance);
    {
        ep_bo_slab_entry_t *entry = &g_ep_bo_reg.entries[g_ep_bo_reg.count++];
        entry->handle_base  = handle_base;
        entry->logical_size = (uint64_t)size;
        entry->alloc_size   = (uint64_t)alloc_size;
        entry->bo_size      = tracked_bytes;
        entry->flags        = LITENPU_ORT_BO_TOKEN_FLAG_DEVICE_ONLY;
        entry->device       = self->device;
        entry->bo           = bo;
        entry->owner        = self;
    }
    pthread_rwlock_unlock(&g_ep_bo_reg.mu);

    self->num_allocs += 1u;
    if (is_reserve != 0) {
        self->num_reserves += 1u;
    }
    self->live_allocs += 1u;
    self->bytes_in_use += tracked_bytes;
    if (self->bytes_in_use > self->max_bytes_in_use) {
        self->max_bytes_in_use = self->bytes_in_use;
    }
    self->total_allocated_bytes += tracked_bytes;
    if (tracked_bytes > self->max_alloc_size) {
        self->max_alloc_size = tracked_bytes;
    }
    pthread_mutex_unlock(&self->mu);

    return (void *)handle_base;
}

/* OrtAllocator Vtable Callbacks ---------------------------------------------------------------- */

static void *ORT_API_CALL ep_alloc_alloc(struct OrtAllocator *this_, size_t size)
{
    return ep_alloc_impl(this_, size, 0);
}

static void ORT_API_CALL ep_alloc_free(struct OrtAllocator *this_, void *p)
{
    litenpu_ort_ep_allocator_t *self;
    uintptr_t addr;
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *bo = NULL;
    uint64_t tracked_bytes = 0u;
    uint64_t entry_alloc_size = 0u;
    int found = 0;

    if (this_ == NULL || p == NULL) {
        return;
    }
    self = ep_alloc_from_mut(this_);
    if (self == NULL) {
        return;
    }

    addr = (uintptr_t)p;
    if (addr < LITENPU_ORT_EP_HANDLE_BASE || addr >= LITENPU_ORT_EP_HANDLE_LIMIT) {
        return;
    }

    pthread_mutex_lock(&self->mu);
    pthread_rwlock_wrlock(&g_ep_bo_reg.mu);
    {
        size_t lo = 0u;
        size_t hi = g_ep_bo_reg.count;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (g_ep_bo_reg.entries[mid].handle_base < addr) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < g_ep_bo_reg.count &&
            g_ep_bo_reg.entries[lo].handle_base == addr &&
            g_ep_bo_reg.entries[lo].owner == self) {
            dev              = g_ep_bo_reg.entries[lo].device;
            bo               = g_ep_bo_reg.entries[lo].bo;
            tracked_bytes    = g_ep_bo_reg.entries[lo].bo_size;
            entry_alloc_size = g_ep_bo_reg.entries[lo].alloc_size;
            if (lo + 1u < g_ep_bo_reg.count) {
                memmove(
                    &g_ep_bo_reg.entries[lo],
                    &g_ep_bo_reg.entries[lo + 1u],
                    (g_ep_bo_reg.count - (lo + 1u)) * sizeof(ep_bo_slab_entry_t));
            }
            g_ep_bo_reg.count -= 1u;
            ep_bo_registry_shrink_if_empty_locked();
            found = 1;
        }
    }
    pthread_rwlock_unlock(&g_ep_bo_reg.mu);

    if (found == 0 || dev == NULL || bo == NULL) {
        pthread_mutex_unlock(&self->mu);
        return;
    }

    if (tracked_bytes == 0u) {
        tracked_bytes = litenpu_bo_size(bo);
    }

    if (self->live_allocs > 0u) {
        self->live_allocs -= 1u;
    }
    if (self->bytes_in_use >= tracked_bytes) {
        self->bytes_in_use -= tracked_bytes;
    } else {
        self->bytes_in_use = 0u;
    }

    if (self->is_deferred == 0 &&
        dev == self->device &&
        entry_alloc_size > 0u &&
        self->pool_count < LITENPU_ORT_EP_POOL_MAX_ENTRIES &&
        tracked_bytes <= LITENPU_ORT_EP_POOL_MAX_BYTES &&
        self->pool_bytes <= (LITENPU_ORT_EP_POOL_MAX_BYTES - tracked_bytes)) {
        self->pool[self->pool_count].bo         = bo;
        self->pool[self->pool_count].alloc_size = entry_alloc_size;
        self->pool[self->pool_count].bo_size    = tracked_bytes;
        self->pool_count += 1u;
        self->pool_bytes += tracked_bytes;
    } else {
        (void)litenpu_bo_free(dev, bo);
        if (self->is_deferred != 0 && self->live_allocs == 0u && self->device != NULL) {
            litenpu_ort_core_device_release(self->device);
            self->device = NULL;
        }
    }
    pthread_mutex_unlock(&self->mu);
}

static const struct OrtMemoryInfo *ORT_API_CALL ep_alloc_info(const struct OrtAllocator *this_)
{
    const litenpu_ort_ep_allocator_t *self = ep_alloc_from_const(this_);
    if (self == NULL) {
        return NULL;
    }
    return (const struct OrtMemoryInfo *)self->owned_mem_info;
}

static void *ORT_API_CALL ep_alloc_reserve(struct OrtAllocator *this_, size_t size)
{
    return ep_alloc_impl(this_, size, 1);
}

static OrtStatus *ORT_API_CALL ep_alloc_get_stats(
    const struct OrtAllocator *this_,
    OrtKeyValuePairs         **out)
{
    const litenpu_ort_ep_allocator_t *cself = ep_alloc_from_const(this_);
    litenpu_ort_ep_allocator_t *self;
    OrtKeyValuePairs *kvps = NULL;
    int64_t limit_bytes;
    uint64_t in_use;
    uint64_t max_in_use;
    uint64_t total_alloc;
    uint64_t num_allocs;
    uint64_t num_reserves;
    uint64_t max_alloc_size;
    char buf[32];

    if (cself == NULL || cself->ort_api == NULL) {
        if (out != NULL) {
            *out = NULL;
        }
        return NULL;
    }
    if (out == NULL) {
        return ep_alloc_make_status(cself->ort_api, ORT_INVALID_ARGUMENT,
                                    "OrtAllocator::GetStats: out pointer is NULL");
    }
    *out = NULL;

    if (cself->ort_api->CreateKeyValuePairs == NULL ||
        cself->ort_api->AddKeyValuePair == NULL) {
        return ep_alloc_make_status(cself->ort_api, ORT_FAIL,
                                    "OrtAllocator::GetStats: OrtApi missing KeyValuePairs helpers");
    }

    self = (litenpu_ort_ep_allocator_t *)(uintptr_t)cself;
    pthread_mutex_lock(&self->mu);
    limit_bytes    = self->mem_limit_bytes;
    in_use         = self->bytes_in_use;
    max_in_use     = self->max_bytes_in_use;
    total_alloc    = self->total_allocated_bytes;
    num_allocs     = self->num_allocs;
    num_reserves   = self->num_reserves;
    max_alloc_size = self->max_alloc_size;
    pthread_mutex_unlock(&self->mu);

    cself->ort_api->CreateKeyValuePairs(&kvps);
    if (kvps == NULL) {
        return ep_alloc_make_status(cself->ort_api, ORT_FAIL,
                                    "OrtAllocator::GetStats: CreateKeyValuePairs returned NULL");
    }

    snprintf(buf, sizeof(buf), "%" PRId64, limit_bytes);
    cself->ort_api->AddKeyValuePair(kvps, "Limit", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, in_use);
    cself->ort_api->AddKeyValuePair(kvps, "InUse", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, total_alloc);
    cself->ort_api->AddKeyValuePair(kvps, "TotalAllocatedBytes", buf);
    cself->ort_api->AddKeyValuePair(kvps, "TotalAllocated", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, max_in_use);
    cself->ort_api->AddKeyValuePair(kvps, "MaxInUse", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, num_allocs);
    cself->ort_api->AddKeyValuePair(kvps, "NumAllocs", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, num_reserves);
    cself->ort_api->AddKeyValuePair(kvps, "NumReserves", buf);

    snprintf(buf, sizeof(buf), "%" PRIu64, max_alloc_size);
    cself->ort_api->AddKeyValuePair(kvps, "MaxAllocSize", buf);

    *out = kvps;
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_alloc_shrink(struct OrtAllocator *this_)
{
    litenpu_ort_ep_allocator_t *self = ep_alloc_from_mut(this_);
    if (self == NULL) {
        return NULL;
    }
    pthread_mutex_lock(&self->mu);
    ep_alloc_drain_pool_locked(self);
    pthread_mutex_unlock(&self->mu);
    return NULL;
}

/* Hidden-Visibility Factory & Helper API ------------------------------------------------------- */

LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_allocator_create(
    const OrtApi        *ort_api,
    const OrtEpApi      *ep_api,
    const OrtMemoryInfo *mem_info,
    const char          *device_uri,
    uint32_t             engine_mask,
    OrtAllocator       **out_allocator)
{
    litenpu_ort_ep_allocator_t *self = NULL;
    OrtMemoryInfo *owned_mi = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_bo_alloc_caps_t bo_caps;
    litenpu_device_info_t dinfo;
    uint32_t vendor_id = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
    OrtStatus *st = NULL;
    char err_buf[256];
    char msg_buf[384];
    int rc;

    if (out_allocator != NULL) {
        *out_allocator = NULL;
    }
    if (ort_api == NULL) {
        return NULL;
    }
    if (out_allocator == NULL) {
        return ep_alloc_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "litenpu_ort_ep_allocator_create: out_allocator is NULL");
    }

    st = ep_alloc_clone_mem_info(ort_api, mem_info, &owned_mi, &vendor_id);
    if (st != NULL) {
        return st;
    }

    err_buf[0] = '\0';
    rc = litenpu_ort_core_device_acquire(device_uri, engine_mask, &dev, err_buf, sizeof(err_buf));
    if (rc != LITENPU_OK || dev == NULL) {
        ort_api->ReleaseMemoryInfo(owned_mi);
        snprintf(msg_buf, sizeof(msg_buf),
                 "litenpu_ort_ep_allocator_create: failed to acquire LiteNPU device (rc=%d: %s)",
                 rc, (err_buf[0] != '\0') ? err_buf : litenpu_strerror(rc));
        return ep_alloc_make_status(ort_api, ORT_FAIL, msg_buf);
    }

    memset(&bo_caps, 0, sizeof(bo_caps));
    rc = litenpu_bo_alloc_caps(dev, &bo_caps);
    if (rc != LITENPU_OK ||
        (bo_caps.caps & (uint32_t)LITENPU_BO_CAP_DEVICE_ONLY) == 0u ||
        (bo_caps.supported_alloc_flags & (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY) == 0u) {
        litenpu_ort_core_device_release(dev);
        ort_api->ReleaseMemoryInfo(owned_mi);
        snprintf(msg_buf, sizeof(msg_buf),
                 "litenpu_ort_ep_allocator_create: device backend does not support DEVICE_ONLY BOs (rc=%d)",
                 rc);
        return ep_alloc_make_status(ort_api, ORT_FAIL, msg_buf);
    }

    self = (litenpu_ort_ep_allocator_t *)calloc(1u, sizeof(*self));
    if (self == NULL) {
        litenpu_ort_core_device_release(dev);
        ort_api->ReleaseMemoryInfo(owned_mi);
        return ep_alloc_make_status(ort_api, ORT_FAIL,
                                    "litenpu_ort_ep_allocator_create: host allocation failed");
    }

    if (pthread_mutex_init(&self->mu, NULL) != 0) {
        free(self);
        litenpu_ort_core_device_release(dev);
        ort_api->ReleaseMemoryInfo(owned_mi);
        return ep_alloc_make_status(ort_api, ORT_FAIL,
                                    "litenpu_ort_ep_allocator_create: pthread_mutex_init failed");
    }
    self->mu_init = 1;

    /* Populate all 8 ORT 1.32.0 OrtAllocator fields explicitly (calloc zero-initialized). */
    self->base.version       = ORT_API_VERSION;
    self->base.Alloc         = ep_alloc_alloc;
    self->base.Free          = ep_alloc_free;
    self->base.Info          = ep_alloc_info;
    self->base.Reserve       = ep_alloc_reserve;
    self->base.GetStats      = ep_alloc_get_stats;
    self->base.AllocOnStream = NULL;
    self->base.Shrink        = ep_alloc_shrink;

    self->magic          = LITENPU_ORT_EP_ALLOC_MAGIC;
    self->ort_api        = ort_api;
    self->ep_api         = ep_api;
    self->owned_mem_info = owned_mi;
    self->device         = dev;
    self->vendor_id      = vendor_id;
    self->mem_limit_bytes = -1;

    memset(&dinfo, 0, sizeof(dinfo));
    if (litenpu_get_device_info(dev, &dinfo) == LITENPU_OK &&
        dinfo.mem_total_bytes > 0u &&
        dinfo.mem_total_bytes <= (uint64_t)INT64_MAX) {
        self->mem_limit_bytes = (int64_t)dinfo.mem_total_bytes;
    }

    *out_allocator = &self->base;
    return NULL;
}

LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_allocator_create_deferred(
    const OrtApi                  *ort_api,
    const OrtEpApi                *ep_api,
    const OrtMemoryInfo           *mem_info,
    litenpu_ort_ep_resolve_dev_fn  resolve_fn,
    void                          *resolve_ctx,
    OrtAllocator                 **out_allocator)
{
    litenpu_ort_ep_allocator_t *self = NULL;
    OrtMemoryInfo *owned_mi = NULL;
    uint32_t vendor_id = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
    OrtStatus *st = NULL;

    if (out_allocator != NULL) {
        *out_allocator = NULL;
    }
    if (ort_api == NULL) {
        return NULL;
    }
    if (out_allocator == NULL || resolve_fn == NULL) {
        return ep_alloc_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "litenpu_ort_ep_allocator_create_deferred: out_allocator or resolve_fn is NULL");
    }

    st = ep_alloc_clone_mem_info(ort_api, mem_info, &owned_mi, &vendor_id);
    if (st != NULL) {
        return st;
    }

    self = (litenpu_ort_ep_allocator_t *)calloc(1u, sizeof(*self));
    if (self == NULL) {
        ort_api->ReleaseMemoryInfo(owned_mi);
        return ep_alloc_make_status(
            ort_api, ORT_FAIL,
            "litenpu_ort_ep_allocator_create_deferred: host allocation failed");
    }

    if (pthread_mutex_init(&self->mu, NULL) != 0) {
        free(self);
        ort_api->ReleaseMemoryInfo(owned_mi);
        return ep_alloc_make_status(
            ort_api, ORT_FAIL,
            "litenpu_ort_ep_allocator_create_deferred: pthread_mutex_init failed");
    }
    self->mu_init = 1;

    self->base.version       = ORT_API_VERSION;
    self->base.Alloc         = ep_alloc_alloc;
    self->base.Free          = ep_alloc_free;
    self->base.Info          = ep_alloc_info;
    self->base.Reserve       = ep_alloc_reserve;
    self->base.GetStats      = ep_alloc_get_stats;
    self->base.AllocOnStream = NULL;
    self->base.Shrink        = ep_alloc_shrink;

    self->magic           = LITENPU_ORT_EP_ALLOC_MAGIC;
    self->ort_api         = ort_api;
    self->ep_api          = ep_api;
    self->owned_mem_info  = owned_mi;
    self->device          = NULL;
    self->resolve_fn      = resolve_fn;
    self->resolve_ctx     = resolve_ctx;
    self->is_deferred     = 1;
    self->vendor_id       = vendor_id;
    self->mem_limit_bytes = -1;

    *out_allocator = &self->base;
    return NULL;
}

LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_allocator_destroy(OrtAllocator *allocator)
{
    litenpu_ort_ep_allocator_t *self = ep_alloc_from_mut(allocator);
    if (self == NULL) {
        return;
    }

    if (self->mu_init != 0) {
        pthread_mutex_lock(&self->mu);
    }

    self->magic = 0u;

    /* Drain any pooled DEVICE_ONLY BOs before reclaiming active registry entries or releasing device. */
    ep_alloc_drain_pool_locked(self);

    /* Reclaim any active registry entries owned by `self` and free table when empty. */
    for (;;) {
        litenpu_device_t *orphan_dev = NULL;
        litenpu_bo_t *orphan_bo = NULL;
        size_t i;

        pthread_rwlock_wrlock(&g_ep_bo_reg.mu);
        for (i = 0u; i < g_ep_bo_reg.count; ++i) {
            if (g_ep_bo_reg.entries[i].owner == self) {
                orphan_dev = g_ep_bo_reg.entries[i].device;
                orphan_bo  = g_ep_bo_reg.entries[i].bo;
                if (i + 1u < g_ep_bo_reg.count) {
                    memmove(
                        &g_ep_bo_reg.entries[i],
                        &g_ep_bo_reg.entries[i + 1u],
                        (g_ep_bo_reg.count - (i + 1u)) * sizeof(ep_bo_slab_entry_t));
                }
                g_ep_bo_reg.count -= 1u;
                break;
            }
        }
        ep_bo_registry_shrink_if_empty_locked();
        pthread_rwlock_unlock(&g_ep_bo_reg.mu);

        if (orphan_bo == NULL) {
            break;
        }
        if (orphan_dev != NULL) {
            (void)litenpu_bo_free(orphan_dev, orphan_bo);
        }
        if (self->live_allocs > 0u) {
            self->live_allocs -= 1u;
        }
    }

    if (self->owned_mem_info != NULL &&
        self->ort_api != NULL &&
        self->ort_api->ReleaseMemoryInfo != NULL) {
        self->ort_api->ReleaseMemoryInfo(self->owned_mem_info);
        self->owned_mem_info = NULL;
    }

    if (self->device != NULL) {
        litenpu_ort_core_device_release(self->device);
        self->device = NULL;
    }

    if (self->mu_init != 0) {
        pthread_mutex_unlock(&self->mu);
        pthread_mutex_destroy(&self->mu);
        self->mu_init = 0;
    }

    free(self);
}

LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_mem_info_is_litenpu_device(
    const OrtApi        *ort_api,
    const OrtMemoryInfo *mem_info,
    uint32_t             vendor_id)
{
    OrtMemoryInfoDeviceType dev_type = OrtMemoryInfoDeviceType_CPU;
    uint32_t actual_vendor_id = 0u;
    uint32_t expected_vendor = (vendor_id != 0u) ? vendor_id : (uint32_t)LITENPU_ORT_EP_VENDOR_ID;

    if (ort_api == NULL || mem_info == NULL ||
        ort_api->MemoryInfoGetDeviceType == NULL ||
        ort_api->MemoryInfoGetVendorId == NULL) {
        return 0;
    }

    ort_api->MemoryInfoGetDeviceType(mem_info, &dev_type);
    if (dev_type != OrtMemoryInfoDeviceType_NPU) {
        return 0;
    }
    actual_vendor_id = ort_api->MemoryInfoGetVendorId(mem_info);
    return (actual_vendor_id == expected_vendor) ? 1 : 0;
}

LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_mem_device_is_litenpu(
    const OrtEpApi        *ep_api,
    const OrtMemoryDevice *mem_dev,
    uint32_t               vendor_id)
{
    OrtMemoryInfoDeviceType dev_type;
    uint32_t actual_vendor_id;
    uint32_t expected_vendor = (vendor_id != 0u) ? vendor_id : (uint32_t)LITENPU_ORT_EP_VENDOR_ID;

    if (ep_api == NULL || mem_dev == NULL ||
        ep_api->MemoryDevice_GetDeviceType == NULL ||
        ep_api->MemoryDevice_GetVendorId == NULL) {
        return 0;
    }

    dev_type = ep_api->MemoryDevice_GetDeviceType(mem_dev);
    if (dev_type != OrtMemoryInfoDeviceType_NPU) {
        return 0;
    }
    actual_vendor_id = ep_api->MemoryDevice_GetVendorId(mem_dev);
    return (actual_vendor_id == expected_vendor) ? 1 : 0;
}

LITENPU_ORT_CORE_INTERNAL litenpu_device_t *litenpu_ort_ep_allocator_get_device(
    const OrtAllocator *allocator)
{
    const litenpu_ort_ep_allocator_t *self = ep_alloc_from_const(allocator);
    if (self == NULL) {
        return NULL;
    }
    return self->device;
}

LITENPU_ORT_CORE_INTERNAL int litenpu_ort_ep_bo_resolve(
    const void             *ptr,
    litenpu_ort_bo_token_t *out_token)
{
    uintptr_t addr;
    int found = 0;

    if (out_token != NULL) {
        memset(out_token, 0, sizeof(*out_token));
    }
    if (ptr == NULL || out_token == NULL) {
        return 0;
    }

    addr = (uintptr_t)ptr;
    if (addr < LITENPU_ORT_EP_HANDLE_BASE || addr >= LITENPU_ORT_EP_HANDLE_LIMIT) {
        return 0;
    }

    pthread_rwlock_rdlock(&g_ep_bo_reg.mu);
    if (g_ep_bo_reg.count > 0u) {
        size_t lo = 0u;
        size_t hi = g_ep_bo_reg.count;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (g_ep_bo_reg.entries[mid].handle_base <= addr) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo > 0u) {
            const ep_bo_slab_entry_t *e = &g_ep_bo_reg.entries[lo - 1u];
            uint64_t off = (uint64_t)(addr - e->handle_base);
            if (off < e->logical_size &&
                off <= e->bo_size &&
                e->device != NULL &&
                e->bo != NULL) {
                out_token->magic           = LITENPU_ORT_BO_TOKEN_MAGIC;
                out_token->version         = LITENPU_ORT_BO_TOKEN_VERSION;
                out_token->flags           = e->flags;
                out_token->device          = e->device;
                out_token->bo              = e->bo;
                out_token->size_bytes      = e->logical_size;
                out_token->byte_offset     = off;
                out_token->owns_device_ref = 0u;
                out_token->reserved        = 0u;
                found = 1;
            }
        }
    }
    pthread_rwlock_unlock(&g_ep_bo_reg.mu);

    return found;
}
