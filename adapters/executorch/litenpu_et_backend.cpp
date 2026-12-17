/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * C++17 ExecuTorch BackendInterface adapter (`litenpu::executorch::LiteNPUBackend`).
 * Thin public-API-only adapter over `litenpu.h`: one immutable model per handle,
 * per-thread `litenpu_context_t` execution, stack tensor-view fast path plus
 * per-context handle-owned buffers for larger IO arities, and no per-execute IO heap
 * allocation.
 */

#include "litenpu_et_backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace litenpu {
namespace executorch {

namespace {

constexpr uint32_t kEtltMagic       = 0x544C5445u; /* "ETLT" */
constexpr size_t   kEtltHeaderBytes = 16u;
constexpr uint32_t kTlsCacheSlots   = 16u;
constexpr uint32_t kTlsCacheBuckets = 32u;
constexpr size_t   kLastErrorSnapshotCap = 512u;

/* Per-thread snapshot returned by LiteNPUBackend::last_error (no per-call allocation). */
thread_local char g_last_error_snapshot[kLastErrorSnapshotCap];

uint32_t read_le32(const uint8_t *p) noexcept
{
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint8_t map_scalar_type(ScalarType st) noexcept
{
    switch (st) {
    case ScalarType::Byte:     return static_cast<uint8_t>(LITENPU_DTYPE_UINT8);
    case ScalarType::Char:     return static_cast<uint8_t>(LITENPU_DTYPE_INT8);
    case ScalarType::Short:    return static_cast<uint8_t>(LITENPU_DTYPE_INT16);
    case ScalarType::Int:      return static_cast<uint8_t>(LITENPU_DTYPE_INT32);
    case ScalarType::Half:     return static_cast<uint8_t>(LITENPU_DTYPE_FP16);
    case ScalarType::BFloat16: return static_cast<uint8_t>(LITENPU_DTYPE_BF16);
    case ScalarType::Float:    return static_cast<uint8_t>(LITENPU_DTYPE_FP32);
    default:                   return 0u;
    }
}

#ifdef EXECUTORCH_HEADER_AVAILABLE
uint32_t dtype_elem_bytes(uint8_t dtype) noexcept
{
    switch (dtype) {
    case static_cast<uint8_t>(LITENPU_DTYPE_INT8):
    case static_cast<uint8_t>(LITENPU_DTYPE_UINT8):
        return 1u;
    case static_cast<uint8_t>(LITENPU_DTYPE_INT16):
    case static_cast<uint8_t>(LITENPU_DTYPE_FP16):
    case static_cast<uint8_t>(LITENPU_DTYPE_BF16):
        return 2u;
    case static_cast<uint8_t>(LITENPU_DTYPE_INT32):
    case static_cast<uint8_t>(LITENPU_DTYPE_FP32):
        return 4u;
    default:
        return 0u;
    }
}

bool view_is_contiguous(
    uint32_t       ndim,
    const int64_t *shape,
    const int64_t *byte_strides,
    uint32_t       elem_bytes) noexcept
{
    bool all_zero = true;
    uint64_t expected = static_cast<uint64_t>(elem_bytes);

    if (shape == nullptr || byte_strides == nullptr || ndim == 0u || elem_bytes == 0u) {
        return false;
    }
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (byte_strides[d] != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        return true;
    }
    for (uint32_t d = ndim; d > 0u; --d) {
        const uint32_t ax = d - 1u;
        if (shape[ax] <= 0 || byte_strides[ax] < 0) {
            return false;
        }
        if (shape[ax] > 1) {
            if (static_cast<uint64_t>(byte_strides[ax]) != expected) {
                return false;
            }
            if (expected > UINT64_MAX / static_cast<uint64_t>(shape[ax])) {
                return false;
            }
            expected *= static_cast<uint64_t>(shape[ax]);
        }
    }
    return true;
}

/* Derive package RAW storage shape from public `litenpu_io_info_t` metadata only
 * (NCHW -> NHWC, NCL -> NLC, RAW row-major unchanged) and verify geometry/stride
 * consistency before any RAW pass-through decision. */
bool io_raw_shape(
    const litenpu_io_info_t *info,
    uint32_t                 ndim,
    int64_t                 *raw_shape) noexcept
{
    if (info == nullptr || raw_shape == nullptr || ndim == 0u || ndim > 4u ||
        ndim != static_cast<uint32_t>(info->ndim)) {
        return false;
    }
    if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCHW) && ndim == 4u) {
        raw_shape[0] = static_cast<int64_t>(info->shape[0]);
        raw_shape[1] = static_cast<int64_t>(info->shape[2]);
        raw_shape[2] = static_cast<int64_t>(info->shape[3]);
        raw_shape[3] = static_cast<int64_t>(info->shape[1]);
    } else if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCL) && ndim == 3u) {
        raw_shape[0] = static_cast<int64_t>(info->shape[0]);
        raw_shape[1] = static_cast<int64_t>(info->shape[2]);
        raw_shape[2] = static_cast<int64_t>(info->shape[1]);
    } else if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW)) {
        for (uint32_t d = 0u; d < ndim; ++d) {
            raw_shape[d] = static_cast<int64_t>(info->shape[d]);
        }
    } else {
        return false;
    }

    const uint32_t elem_bytes = dtype_elem_bytes(info->dtype);
    if (elem_bytes == 0u) {
        return false;
    }
    uint64_t count = 1ULL;
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (raw_shape[d] <= 0 || raw_shape[d] > 0x7FFFFFFFLL) {
            return false;
        }
        const uint64_t dim = static_cast<uint64_t>(raw_shape[d]);
        if (count > UINT64_MAX / dim) {
            return false;
        }
        count *= dim;
    }
    if (count > 0xFFFFFFFFULL ||
        count * static_cast<uint64_t>(elem_bytes) != static_cast<uint64_t>(info->byte_size)) {
        return false;
    }
    const uint64_t raw_row_bytes =
        static_cast<uint64_t>(raw_shape[ndim - 1u]) * static_cast<uint64_t>(elem_bytes);
    if (info->prepack_kind == static_cast<uint8_t>(LITENPU_IO_PREPACK_NONE)) {
        if (info->row_stride_bytes != 0u &&
            static_cast<uint64_t>(info->row_stride_bytes) != raw_row_bytes) {
            return false;
        }
    } else if (info->prepack_kind == static_cast<uint8_t>(LITENPU_IO_PREPACK_CH_PAD_NHWC)) {
        if (elem_bytes != 1u ||
            (info->dtype != static_cast<uint8_t>(LITENPU_DTYPE_INT8) &&
             info->dtype != static_cast<uint8_t>(LITENPU_DTYPE_UINT8)) ||
            static_cast<uint64_t>(info->row_stride_bytes) <
                static_cast<uint64_t>(raw_shape[ndim - 1u])) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

/*
 * True when a logical-shaped framework tensor's explicit byte strides already
 * describe the dense package RAW physical order (e.g. channels-last NCHW
 * `[N,C,H,W]` stored as NHWC bytes, or channels-last NCL stored as NLC). Only
 * explicit (non-zero) strides matching the mapped raw dense strides qualify.
 */
bool strides_match_raw_physical(
    const litenpu_io_info_t *info,
    uint32_t                 ndim,
    const int64_t           *shape,
    const int64_t           *byte_strides,
    uint32_t                 elem_bytes,
    const int64_t           *raw_shape) noexcept
{
    uint32_t axis_map[4];
    uint64_t raw_stride[4];
    uint64_t expected;
    bool any_nonzero = false;

    if (info == nullptr || shape == nullptr || byte_strides == nullptr ||
        raw_shape == nullptr || elem_bytes == 0u) {
        return false;
    }
    if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCHW) && ndim == 4u) {
        axis_map[0] = 0u; /* N -> raw N */
        axis_map[1] = 3u; /* C -> raw C */
        axis_map[2] = 1u; /* H -> raw H */
        axis_map[3] = 2u; /* W -> raw W */
    } else if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_NCL) && ndim == 3u) {
        axis_map[0] = 0u; /* N -> raw N */
        axis_map[1] = 2u; /* C -> raw C */
        axis_map[2] = 1u; /* L -> raw L */
    } else {
        return false;
    }

    expected = static_cast<uint64_t>(elem_bytes);
    for (uint32_t d = ndim; d > 0u; --d) {
        const uint32_t ax = d - 1u;
        raw_stride[ax] = expected;
        if (raw_shape[ax] <= 0 ||
            expected > UINT64_MAX / static_cast<uint64_t>(raw_shape[ax])) {
            return false;
        }
        expected *= static_cast<uint64_t>(raw_shape[ax]);
    }
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (byte_strides[d] != 0) {
            any_nonzero = true;
        }
        if (shape[d] <= 1) {
            continue;
        }
        if (byte_strides[d] < 0 ||
            static_cast<uint64_t>(byte_strides[d]) != raw_stride[axis_map[d]]) {
            return false;
        }
    }
    return any_nonzero;
}

enum EtViewLayoutChoice {
    ET_VIEW_LAYOUT_LOGICAL     = 0,
    ET_VIEW_LAYOUT_RAW_SAME    = 1,
    ET_VIEW_LAYOUT_RAW_REMAP   = 2
};

/*
 * RAW is chosen for contiguous row-major framework tensors whose shape exactly
 * matches the package RAW storage shape, and for logical-shaped tensors whose
 * explicit strides already match the dense package RAW physical order (channels-
 * last NCHW/NCL). Same-dtype raw-shaped INT8/UINT8 (and other exact-dtype)
 * tensors pass through without layout/quant staging; FP32 boundary tensors use
 * RAW only for an explicitly raw-shaped tensor and otherwise keep the existing
 * LOGICAL quant/dequant path. Channels-last FP32 remaps keep the remapped raw
 * shape/zero strides but emit LITENPU_IO_LAYOUT_NHWC (never RAW) so a symmetric
 * logical==RAW shape cannot trigger the runtime legacy FP32 auto-transpose,
 * while INT8/UINT8 channels-last remaps remain RAW. Symmetric logical/RAW
 * shapes with dense logical strides retain legacy LOGICAL behavior.
 */
EtViewLayoutChoice select_et_view_layout(
    const litenpu_io_info_t *info,
    uint8_t                  view_dtype,
    uint32_t                 ndim,
    const int64_t           *shape,
    const int64_t           *byte_strides,
    int64_t                 *raw_shape_out) noexcept
{
    int64_t raw_shape[LITENPU_TENSOR_MAX_DIMS];
    if (info == nullptr || shape == nullptr || byte_strides == nullptr ||
        raw_shape_out == nullptr) {
        return ET_VIEW_LAYOUT_LOGICAL;
    }
    if (!io_raw_shape(info, ndim, raw_shape)) {
        return ET_VIEW_LAYOUT_LOGICAL;
    }
    const uint32_t view_elem_bytes = dtype_elem_bytes(view_dtype);
    if (view_elem_bytes == 0u) {
        return ET_VIEW_LAYOUT_LOGICAL;
    }
    bool logical_match = true;
    bool raw_match = true;
    bool shape_differs = false;
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (shape[d] != static_cast<int64_t>(info->shape[d])) {
            logical_match = false;
        }
        if (shape[d] != raw_shape[d]) {
            raw_match = false;
        }
        if (static_cast<int64_t>(info->shape[d]) != raw_shape[d]) {
            shape_differs = true;
        }
    }
    const bool quantized_info =
        (info->dtype == static_cast<uint8_t>(LITENPU_DTYPE_INT8) ||
         info->dtype == static_cast<uint8_t>(LITENPU_DTYPE_UINT8));
    const bool dtype_allowed =
        (view_dtype == info->dtype) ||
        (view_dtype == static_cast<uint8_t>(LITENPU_DTYPE_FP32) && quantized_info);

    if (logical_match && dtype_allowed &&
        strides_match_raw_physical(info, ndim, shape, byte_strides,
                                   view_elem_bytes, raw_shape)) {
        for (uint32_t d = 0u; d < ndim; ++d) {
            raw_shape_out[d] = raw_shape[d];
        }
        return ET_VIEW_LAYOUT_RAW_REMAP;
    }
    if (!raw_match ||
        !view_is_contiguous(ndim, shape, byte_strides, view_elem_bytes)) {
        return ET_VIEW_LAYOUT_LOGICAL;
    }
    if (view_dtype == info->dtype) {
        if (info->layout == static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW) ||
            shape_differs) {
            for (uint32_t d = 0u; d < ndim; ++d) {
                raw_shape_out[d] = raw_shape[d];
            }
            return ET_VIEW_LAYOUT_RAW_SAME;
        }
        return ET_VIEW_LAYOUT_LOGICAL;
    }
    if (view_dtype == static_cast<uint8_t>(LITENPU_DTYPE_FP32) && quantized_info) {
        if (shape_differs && !logical_match) {
            for (uint32_t d = 0u; d < ndim; ++d) {
                raw_shape_out[d] = raw_shape[d];
            }
            return ET_VIEW_LAYOUT_RAW_SAME;
        }
    }
    return ET_VIEW_LAYOUT_LOGICAL;
}

int load_handle_io_infos(BackendHandle *handle) noexcept
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (handle->num_inputs > 0u) {
        handle->in_infos = new (std::nothrow) litenpu_io_info_t[handle->num_inputs];
        if (handle->in_infos == nullptr) {
            return LITENPU_ERR_NO_MEM;
        }
        for (uint32_t i = 0u; i < handle->num_inputs; ++i) {
            const int rc = litenpu_model_get_input_info(
                handle->model, i, &handle->in_infos[i]);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    if (handle->num_outputs > 0u) {
        handle->out_infos = new (std::nothrow) litenpu_io_info_t[handle->num_outputs];
        if (handle->out_infos == nullptr) {
            return LITENPU_ERR_NO_MEM;
        }
        for (uint32_t i = 0u; i < handle->num_outputs; ++i) {
            const int rc = litenpu_model_get_output_info(
                handle->model, i, &handle->out_infos[i]);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return LITENPU_OK;
}
#endif

bool to_c_tensor_view(const TensorView &src, litenpu_tensor_view_t *dst) noexcept
{
    if (dst == nullptr) {
        return false;
    }
    const uint8_t mapped_dt = map_scalar_type(src.dtype);
    if (mapped_dt == 0u) {
        return false;
    }
    if (src.ndim > LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    dst->data          = src.data;
    dst->_reserved_hw0 = ~(uint64_t)0ULL;
    dst->bo            = src.bo;
    dst->bo_offset     = src.bo_offset;
    dst->dtype         = mapped_dt;
    dst->layout        = src.layout;
    dst->ndim          = src.ndim;
    dst->scale         = src.scale;
    dst->zero_point    = src.zero_point;
    uint32_t i = 0u;
    for (; i < src.ndim; ++i) {
        dst->shape[i]        = src.shape[i];
        dst->byte_strides[i] = src.byte_strides[i];
    }
    for (; i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        dst->shape[i]        = 0;
        dst->byte_strides[i] = 0;
    }
    return true;
}

bool parse_fallback_policy(const std::string &val, litenpu_fallback_policy_t *out) noexcept
{
    if (out == nullptr) {
        return false;
    }
    char norm[24];
    size_t n = 0u;
    for (size_t i = 0u; i < val.size() && n + 1u < sizeof(norm); ++i) {
        char c = val[i];
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        if (c == ' ' || c == '\t') {
            continue;
        }
        norm[n++] = c;
    }
    norm[n] = '\0';
    if (std::strcmp(norm, "auto") == 0 || std::strcmp(norm, "auto_cpu") == 0) {
        *out = LITENPU_FALLBACK_AUTO_CPU;
        return true;
    }
    if (std::strcmp(norm, "force_cpu") == 0) {
        *out = LITENPU_FALLBACK_FORCE_CPU;
        return true;
    }
    if (std::strcmp(norm, "disabled") == 0 || n == 0u) {
        *out = LITENPU_FALLBACK_DISABLED;
        return true;
    }
    return false;
}

class MutexGuard {
public:
    explicit MutexGuard(pthread_mutex_t &mu) noexcept : mu_(&mu)
    {
        pthread_mutex_lock(mu_);
    }
    ~MutexGuard() noexcept
    {
        pthread_mutex_unlock(mu_);
    }
    MutexGuard(const MutexGuard &) = delete;
    MutexGuard &operator=(const MutexGuard &) = delete;

private:
    pthread_mutex_t *mu_;
};

bool probe_uri_available(const char *uri) noexcept
{
    if (uri == nullptr || uri[0] == '\0') {
        return false;
    }
    litenpu_device_t *dev = nullptr;
    if (litenpu_open_uri(uri, nullptr, &dev) == LITENPU_OK && dev != nullptr) {
        const uint32_t ncores = litenpu_get_num_cores(dev);
        litenpu_close(dev);
        return ncores > 0u;
    }
    return false;
}

int open_backend_device(const char *device_uri, litenpu_device_t **dev_out) noexcept
{
    static const char *const kHwUris[] = {
        "npu://",
        "baremetal://",
    };
    int rc = LITENPU_ERR_NOT_FOUND;

    if (dev_out == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_out = nullptr;
    if (device_uri != nullptr && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, nullptr, dev_out);
    }
    const char *env_uri = std::getenv("LITENPU_DEVICE_URI");
    if (env_uri != nullptr && env_uri[0] != '\0') {
        return litenpu_open_uri(env_uri, nullptr, dev_out);
    }
    for (const char *uri : kHwUris) {
        rc = litenpu_open_uri(uri, nullptr, dev_out);
        if (rc == LITENPU_OK && *dev_out != nullptr) {
            return LITENPU_OK;
        }
    }
    const char *allow_mock = std::getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != nullptr && std::strcmp(allow_mock, "1") == 0) {
        rc = litenpu_open_uri("mock://", nullptr, dev_out);
        if (rc == LITENPU_OK && *dev_out != nullptr) {
            return LITENPU_OK;
        }
    }
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
}

struct ParsedPayload {
    const void                 *pkg{nullptr};
    size_t                      pkg_len{0u};
    bool                        has_embedded_policy{false};
    litenpu_fallback_policy_t   embedded_policy{LITENPU_FALLBACK_DISABLED};
};

int parse_processed_blob(const ProcessedBlob &processed, ParsedPayload *out) noexcept
{
    if (out == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (processed.data == nullptr || processed.size == 0u) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    const auto *bytes = static_cast<const uint8_t *>(processed.data);
    if (processed.size >= kEtltHeaderBytes && read_le32(bytes) == kEtltMagic) {
        const uint32_t et_ver = read_le32(bytes + 4u);
        const uint32_t et_len = read_le32(bytes + 8u);
        const uint32_t flags  = read_le32(bytes + 12u);
        if (et_ver != 1u) {
            return LITENPU_ERR_BAD_ABI;
        }
        if (static_cast<size_t>(et_len) > (processed.size - kEtltHeaderBytes)) {
            return LITENPU_ERR_PKG_TRUNCATED;
        }
        out->pkg     = static_cast<const void *>(bytes + kEtltHeaderBytes);
        out->pkg_len = static_cast<size_t>(et_len);
        const uint32_t pol = (flags >> 16) & 0xFFu;
        if (pol <= static_cast<uint32_t>(LITENPU_FALLBACK_FORCE_CPU)) {
            out->has_embedded_policy = true;
            out->embedded_policy = static_cast<litenpu_fallback_policy_t>(pol);
        }
        return LITENPU_OK;
    }
    out->pkg     = processed.data;
    out->pkg_len = processed.size;
    return LITENPU_OK;
}

uint32_t allocate_handle_id() noexcept
{
    static pthread_mutex_t s_id_mu = PTHREAD_MUTEX_INITIALIZER;
    static uint32_t        s_next_id = 1u;
    uint32_t id;

    pthread_mutex_lock(&s_id_mu);
    id = s_next_id++;
    if (s_next_id == 0u) {
        s_next_id = 1u;
    }
    pthread_mutex_unlock(&s_id_mu);
    return id;
}

/*
 * Per-thread context cache. Each entry binds one calling thread to one lazily-created
 * or reused `litenpu_context_t` for a specific handle generation. Entries are indexed by
 * a small fixed hash table keyed on (handle pointer, unique handle_id) so lookup is O(1)
 * instead of scanning all slots; the entry's `next` field forms a per-bucket chain for
 * rare collisions. The cache is deliberately POD (zero-initialized TLS, no destructor/atexit
 * dependency) so RV32IMA `-fno-threadsafe-statics` builds stay light.
 *
 * Context reclamation is handle-owned and bounded by `kMaxRetainedContexts`. Every
 * ContextRecord carries an atomic packed state (owner token + active lease count +
 * async-in-flight bit); fast-path execute acquires a lease lock-free, and a record is
 * only eligible for eviction/reuse when its lease count and async bit are zero. A stale
 * TLS entry is validated by token before use and simply falls back to the handle's idle
 * pool. Records and their view buffers remain owned by the handle until destroy(), so a
 * stale TLS entry can never dereference freed record memory (callers join worker threads
 * before destroy, per the adapter lifetime contract).
 */
struct ThreadContextEntry {
    const BackendHandle *handle;
    uint32_t             handle_id;
    ContextRecord       *rec;
    uint32_t             token;
    uint32_t             next; /* index + 1 of next entry in bucket chain; 0 = end */
};

struct ThreadContextCache {
    ThreadContextEntry entries[kTlsCacheSlots];
    uint32_t           buckets[kTlsCacheBuckets];
    uint32_t           evict_cursor;
};

thread_local ThreadContextCache g_thread_context_cache;

constexpr uint32_t kRecordTokenMask = 0x00FFFFFFu;
constexpr uint32_t kRecordTokenShift = 8u;
constexpr uint32_t kRecordAsyncBit = 1u;
constexpr uint32_t kRecordLeaseStep = 2u;
constexpr uint32_t kRecordLeaseMax = 0x7Fu;

uint32_t thread_context_bucket(const BackendHandle *handle, uint32_t handle_id) noexcept
{
    const uint64_t bits = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle));
    uint64_t x = bits ^ (static_cast<uint64_t>(handle_id) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x & (static_cast<uint64_t>(kTlsCacheBuckets) - 1u));
}

bool record_try_lease_token(ContextRecord *rec, uint32_t token) noexcept
{
    if (rec == nullptr || token == 0u) {
        return false;
    }
    for (;;) {
        uint32_t s = __atomic_load_n(&rec->state, __ATOMIC_ACQUIRE);
        if ((s >> kRecordTokenShift) != token) {
            return false;
        }
        const uint32_t low = s & 0xFFu;
        const uint32_t leases = (low >> 1) & kRecordLeaseMax;
        if (leases >= kRecordLeaseMax) {
            return false;
        }
        const uint32_t next =
            (s & 0xFFFFFF00u) | (((leases + 1u) << 1) | (low & kRecordAsyncBit));
        if (__atomic_compare_exchange_n(
                &rec->state, &s, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return true;
        }
    }
}

bool record_lease_current_locked(ContextRecord *rec, uint32_t *token_out) noexcept
{
    if (rec == nullptr) {
        return false;
    }
    for (;;) {
        uint32_t s = __atomic_load_n(&rec->state, __ATOMIC_ACQUIRE);
        const uint32_t token = s >> kRecordTokenShift;
        if (token == 0u) {
            return false;
        }
        const uint32_t low = s & 0xFFu;
        const uint32_t leases = (low >> 1) & kRecordLeaseMax;
        if (leases >= kRecordLeaseMax) {
            return false;
        }
        const uint32_t next =
            (s & 0xFFFFFF00u) | (((leases + 1u) << 1) | (low & kRecordAsyncBit));
        if (__atomic_compare_exchange_n(
                &rec->state, &s, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (token_out != nullptr) {
                *token_out = token;
            }
            return true;
        }
    }
}

void record_release_lease(ContextRecord *rec) noexcept
{
    if (rec != nullptr) {
        (void)__atomic_fetch_sub(&rec->state, kRecordLeaseStep, __ATOMIC_ACQ_REL);
    }
}

void record_set_async(ContextRecord *rec, bool inflight) noexcept
{
    if (rec == nullptr) {
        return;
    }
    for (;;) {
        uint32_t s = __atomic_load_n(&rec->state, __ATOMIC_ACQUIRE);
        const uint32_t next = inflight ? (s | kRecordAsyncBit) : (s & ~kRecordAsyncBit);
        if (next == s) {
            return;
        }
        if (__atomic_compare_exchange_n(
                &rec->state, &s, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return;
        }
    }
}

bool record_async_active_for(const ContextRecord *rec,
                             const litenpu_async_handle_t &handle) noexcept
{
    if (rec == nullptr || handle.handle_id == 0u) {
        return false;
    }
    return __atomic_load_n(&rec->active_async_handle_id, __ATOMIC_ACQUIRE) ==
           handle.handle_id;
}

void record_begin_async(ContextRecord *rec,
                        const litenpu_async_handle_t &handle) noexcept
{
    if (rec == nullptr || handle.handle_id == 0u) {
        return;
    }
    __atomic_store_n(&rec->active_async_handle_id, handle.handle_id, __ATOMIC_RELEASE);
    record_set_async(rec, true);
}

void record_clear_async_if_active(ContextRecord *rec,
                                  const litenpu_async_handle_t &handle) noexcept
{
    if (!record_async_active_for(rec, handle)) {
        return;
    }
    /* Clear the matching handle id before releasing the async bit so a reclaim
     * that observes low byte 0 can never attach to a stale active handle id. */
    __atomic_store_n(&rec->active_async_handle_id, 0u, __ATOMIC_RELEASE);
    record_set_async(rec, false);
}

uint32_t record_assign_new_token_locked(BackendHandle *handle,
                                        ContextRecord *rec,
                                        uintptr_t thread_tag) noexcept
{
    for (;;) {
        uint32_t s = __atomic_load_n(&rec->state, __ATOMIC_ACQUIRE);
        if ((s & 0xFFu) != 0u) {
            return 0u; /* active lease or async request: not evictable */
        }
        uint32_t tok = handle->next_context_token & kRecordTokenMask;
        if (tok == 0u) {
            tok = 1u;
        }
        uint32_t next_tok = (tok + 1u) & kRecordTokenMask;
        if (next_tok == 0u) {
            next_tok = 1u;
        }
        handle->next_context_token = next_tok;
        const uint32_t next = tok << kRecordTokenShift;
        if (__atomic_compare_exchange_n(
                &rec->state, &s, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&rec->active_async_handle_id, 0u, __ATOMIC_RELEASE);
            rec->owner_thread_tag = thread_tag;
            return tok;
        }
        if ((s & 0xFFu) != 0u) {
            return 0u;
        }
    }
}

uintptr_t current_thread_tag() noexcept
{
    return reinterpret_cast<uintptr_t>(&g_thread_context_cache);
}

void forget_thread_entry(ThreadContextCache &cache, uint32_t slot) noexcept
{
    ThreadContextEntry &e = cache.entries[slot];
    if (e.handle == nullptr) {
        return;
    }
    const uint32_t bucket = thread_context_bucket(e.handle, e.handle_id);
    uint32_t *link = &cache.buckets[bucket];
    while (*link != 0u) {
        const uint32_t idx = *link - 1u;
        if (idx == slot) {
            *link = e.next;
            break;
        }
        link = &cache.entries[idx].next;
    }
    e.handle    = nullptr;
    e.handle_id = 0u;
    e.rec       = nullptr;
    e.token     = 0u;
    e.next      = 0u;
}

ContextRecord *lookup_thread_context(BackendHandle *handle) noexcept
{
    if (handle == nullptr) {
        return nullptr;
    }
    const uint32_t handle_id = handle->handle_id;
    ThreadContextCache &cache = g_thread_context_cache;
    const uint32_t bucket = thread_context_bucket(handle, handle_id);
    uint32_t cur = cache.buckets[bucket];
    while (cur != 0u) {
        const uint32_t slot = cur - 1u;
        const ThreadContextEntry &e = cache.entries[slot];
        if (e.handle == handle && e.handle_id == handle_id && e.rec != nullptr) {
            if (record_try_lease_token(e.rec, e.token)) {
                return e.rec;
            }
            forget_thread_entry(cache, slot);
            return nullptr;
        }
        cur = e.next;
    }
    return nullptr;
}

void remember_thread_context(BackendHandle *handle, ContextRecord *rec, uint32_t token) noexcept
{
    if (handle == nullptr || rec == nullptr) {
        return;
    }
    ThreadContextCache &cache = g_thread_context_cache;
    const uint32_t handle_id = handle->handle_id;
    const uint32_t bucket = thread_context_bucket(handle, handle_id);
    for (uint32_t cur = cache.buckets[bucket]; cur != 0u; cur = cache.entries[cur - 1u].next) {
        ThreadContextEntry &e = cache.entries[cur - 1u];
        if (e.handle == handle && e.handle_id == handle_id) {
            e.rec   = rec;
            e.token = token;
            return;
        }
    }
    uint32_t slot = kTlsCacheSlots;
    for (uint32_t i = 0u; i < kTlsCacheSlots; ++i) {
        if (cache.entries[i].handle == nullptr) {
            slot = i;
            break;
        }
    }
    if (slot == kTlsCacheSlots) {
        slot = cache.evict_cursor % kTlsCacheSlots;
        cache.evict_cursor = (slot + 1u) % kTlsCacheSlots;
        forget_thread_entry(cache, slot);
    }
    ThreadContextEntry &e = cache.entries[slot];
    e.handle    = handle;
    e.handle_id = handle_id;
    e.rec       = rec;
    e.token     = token;
    e.next      = cache.buckets[bucket];
    cache.buckets[bucket] = slot + 1u;
}

struct ContextLease {
    ContextRecord *rec;
    explicit ContextLease(ContextRecord *r) noexcept : rec(r) {}
    ~ContextLease() noexcept
    {
        if (rec != nullptr) {
            record_release_lease(rec);
        }
    }
    ContextRecord *get() const noexcept { return rec; }
    ContextLease(const ContextLease &) = delete;
    ContextLease &operator=(const ContextLease &) = delete;
};

void handle_set_error(BackendHandle *handle, const char *msg, int rc) noexcept
{
    if (handle == nullptr) {
        return;
    }
    const char *text = (msg != nullptr && msg[0] != '\0') ? msg : litenpu_strerror(rc);
    MutexGuard guard(handle->mu);
    handle->last_error.assign(text != nullptr ? text : "");
    __atomic_store_n(&handle->last_error_active, 1u, __ATOMIC_RELEASE);
}

void handle_clear_error(BackendHandle *handle) noexcept
{
    if (handle == nullptr) {
        return;
    }
    if (__atomic_load_n(&handle->last_error_active, __ATOMIC_ACQUIRE) == 0u) {
        return;
    }
    MutexGuard guard(handle->mu);
    if (__atomic_load_n(&handle->last_error_active, __ATOMIC_ACQUIRE) != 0u) {
        handle->last_error.clear();
        __atomic_store_n(&handle->last_error_active, 0u, __ATOMIC_RELEASE);
    }
}

void report_auto_cpu_fallback_diagnostic(
    BackendHandle *handle,
    const litenpu_run_stats_t &stats) noexcept
{
    if (handle == nullptr ||
        handle->fallback_policy != LITENPU_FALLBACK_AUTO_CPU ||
        stats.cpu_fallback_layers == 0u) {
        return;
    }
    bool report = false;
    {
        MutexGuard guard(handle->mu);
        if (!handle->auto_cpu_fallback_reported) {
            handle->auto_cpu_fallback_reported = true;
            report = true;
        }
    }
    if (report) {
        std::fprintf(
            stderr,
            "[LiteNPU ExecuTorch] fallback_policy=auto_cpu: %u of %u layer(s) executed on host CPU\n",
            static_cast<unsigned>(stats.cpu_fallback_layers),
            static_cast<unsigned>(stats.total_layers));
    }
}

bool handle_append_context_locked(BackendHandle *handle, ContextRecord *rec) noexcept
{
    if (handle == nullptr || rec == nullptr) {
        return false;
    }
    if (handle->num_contexts == handle->context_cap) {
        uint32_t new_cap = (handle->context_cap == 0u) ? 4u : (handle->context_cap * 2u);
        if (new_cap < handle->context_cap) {
            return false;
        }
        auto **next = new (std::nothrow) ContextRecord *[new_cap];
        if (next == nullptr) {
            return false;
        }
        for (uint32_t i = 0u; i < handle->num_contexts; ++i) {
            next[i] = handle->contexts[i];
        }
        delete[] handle->contexts;
        handle->contexts = next;
        handle->context_cap = new_cap;
    }
    handle->contexts[handle->num_contexts++] = rec;
    return true;
}

int allocate_context_record_views(BackendHandle *handle, ContextRecord *rec) noexcept
{
    if (handle == nullptr || rec == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (handle->num_inputs > kMaxIoViews) {
        rec->in_views = new (std::nothrow) litenpu_tensor_view_t[handle->num_inputs];
        if (rec->in_views == nullptr) {
            return LITENPU_ERR_NO_MEM;
        }
    }
    if (handle->num_outputs > kMaxIoViews) {
        rec->out_views = new (std::nothrow) litenpu_tensor_view_t[handle->num_outputs];
        if (rec->out_views == nullptr) {
            return LITENPU_ERR_NO_MEM;
        }
    }
    return LITENPU_OK;
}

ContextRecord *acquire_thread_context(
    BackendHandle      *handle,
    int                *rc_out,
    litenpu_load_diag_t *diag_out) noexcept
{
    if (rc_out != nullptr) {
        *rc_out = LITENPU_OK;
    }
    if (handle == nullptr || handle->model == nullptr) {
        if (rc_out != nullptr) {
            *rc_out = LITENPU_ERR_NULL_PTR;
        }
        return nullptr;
    }
    ContextRecord *cached = lookup_thread_context(handle);
    if (cached != nullptr) {
        return cached;
    }

    const uintptr_t thread_tag = current_thread_tag();
    ContextRecord *rec = nullptr;
    uint32_t       token = 0u;

    pthread_mutex_lock(&handle->mu);
    /* Prefer the current thread's existing record when present (TLS entry eviction
     * for >16 handles or an async poll/wait gap): keeps context ownership stable. */
    for (uint32_t i = 0u; i < handle->num_contexts; ++i) {
        ContextRecord *r = handle->contexts[i];
        if (r != nullptr && r->owner_thread_tag == thread_tag) {
            if (record_lease_current_locked(r, &token)) {
                rec = r;
                break;
            }
        }
    }
    if (rec == nullptr && handle->num_contexts < kMaxRetainedContexts) {
        litenpu_context_cfg_t cfg = handle->context_cfg;
        litenpu_context_t *ctx = nullptr;
        litenpu_load_diag_t diag;
        litenpu_load_diag_init(&diag);
        int rc = litenpu_model_create_context_ex(handle->model, &cfg, &ctx, &diag);
        if (rc != LITENPU_OK || ctx == nullptr) {
            if (rc == LITENPU_OK) {
                rc = LITENPU_ERR_NO_MEM;
            }
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                *diag_out = diag;
            }
            if (rc_out != nullptr) {
                *rc_out = rc;
            }
            return nullptr;
        }
        auto *nr = new (std::nothrow) ContextRecord();
        if (nr == nullptr) {
            litenpu_context_destroy(ctx);
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                litenpu_load_diag_init(diag_out);
            }
            if (rc_out != nullptr) {
                *rc_out = LITENPU_ERR_NO_MEM;
            }
            return nullptr;
        }
        nr->ctx = ctx;
        rc = allocate_context_record_views(handle, nr);
        if (rc != LITENPU_OK) {
            delete nr;
            litenpu_context_destroy(ctx);
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                litenpu_load_diag_init(diag_out);
            }
            if (rc_out != nullptr) {
                *rc_out = rc;
            }
            return nullptr;
        }
        if (!handle_append_context_locked(handle, nr)) {
            delete nr;
            litenpu_context_destroy(ctx);
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                litenpu_load_diag_init(diag_out);
            }
            if (rc_out != nullptr) {
                *rc_out = LITENPU_ERR_NO_MEM;
            }
            return nullptr;
        }
        token = record_assign_new_token_locked(handle, nr, thread_tag);
        if (token == 0u || !record_try_lease_token(nr, token)) {
            /* Should be unreachable for a fresh state==0 record. */
            handle->contexts[handle->num_contexts - 1u] = nullptr;
            handle->num_contexts -= 1u;
            delete nr;
            litenpu_context_destroy(ctx);
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                litenpu_load_diag_init(diag_out);
            }
            if (rc_out != nullptr) {
                *rc_out = LITENPU_ERR_POOL_EXHAUSTED;
            }
            return nullptr;
        }
        rec = nr;
    }
    if (rec == nullptr) {
        /* Retained-context bound reached: reclaim an idle record in place. Active
         * sync calls, in-flight async requests, and records with live leases are
         * never evicted. */
        for (uint32_t i = 0u; i < handle->num_contexts; ++i) {
            ContextRecord *r = handle->contexts[i];
            if (r == nullptr) {
                continue;
            }
            uint32_t new_token = record_assign_new_token_locked(handle, r, thread_tag);
            if (new_token == 0u) {
                continue;
            }
            if (record_try_lease_token(r, new_token)) {
                rec = r;
                token = new_token;
                break;
            }
        }
        if (rec == nullptr) {
            pthread_mutex_unlock(&handle->mu);
            if (diag_out != nullptr) {
                litenpu_load_diag_init(diag_out);
                diag_out->code = LITENPU_ERR_POOL_EXHAUSTED;
                diag_out->cause = LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
            }
            if (rc_out != nullptr) {
                *rc_out = LITENPU_ERR_POOL_EXHAUSTED;
            }
            return nullptr;
        }
    }
    remember_thread_context(handle, rec, token);
    pthread_mutex_unlock(&handle->mu);
    if (diag_out != nullptr) {
        litenpu_load_diag_init(diag_out);
    }
    return rec;
}

int validate_io_counts(
    BackendHandle    *handle,
    const EValueSpan &inputs,
    const EValueSpan &outputs) noexcept
{
    if (inputs.size() != static_cast<size_t>(handle->num_inputs) ||
        outputs.size() != static_cast<size_t>(handle->num_outputs)) {
        handle_set_error(handle, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

int prepare_c_views(
    BackendHandle                 *handle,
    const EValueSpan              &inputs,
    const EValueSpan              &outputs,
    litenpu_tensor_view_t         *c_ins,
    litenpu_tensor_view_t         *c_outs) noexcept
{
    for (size_t i = 0u; i < inputs.size(); ++i) {
        if (!to_c_tensor_view(inputs[i], &c_ins[i])) {
            handle_set_error(handle, "Unsupported input tensor dtype or ndim", LITENPU_ERR_UNSUPPORTED_DTYPE);
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
    }
    for (size_t i = 0u; i < outputs.size(); ++i) {
        if (!to_c_tensor_view(outputs[i], &c_outs[i])) {
            handle_set_error(handle, "Unsupported output tensor dtype or ndim", LITENPU_ERR_UNSUPPORTED_DTYPE);
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
    }
    return LITENPU_OK;
}

int split_args_span(
    BackendHandle  *handle,
    const EValueSpan &args,
    EValueSpan     *inputs_out,
    EValueSpan     *outputs_out) noexcept
{
    const size_t expected = static_cast<size_t>(handle->num_inputs) +
                            static_cast<size_t>(handle->num_outputs);
    if (args.size() != expected) {
        handle_set_error(handle, "ExecuTorch args span length mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    TensorView *base = args.data;
    const size_t n_in = static_cast<size_t>(handle->num_inputs);
    *inputs_out  = EValueSpan{base, n_in};
    *outputs_out = EValueSpan{base != nullptr ? (base + n_in) : nullptr,
                              static_cast<size_t>(handle->num_outputs)};
    return LITENPU_OK;
}

int context_failure_error(
    BackendHandle *handle,
    litenpu_context_t *ctx,
    const char *fallback_msg,
    int rc) noexcept
{
    const char *err = (ctx != nullptr) ? litenpu_context_last_error(ctx) : nullptr;
    handle_set_error(handle, (err != nullptr && err[0] != '\0') ? err : fallback_msg, rc);
    return rc;
}

int resolve_c_view_buffers(
    BackendHandle         *handle,
    ContextRecord         *rec,
    litenpu_tensor_view_t *inline_views,
    litenpu_tensor_view_t **c_ins_out,
    litenpu_tensor_view_t **c_outs_out) noexcept
{
    litenpu_tensor_view_t *c_ins = inline_views;
    litenpu_tensor_view_t *c_outs = inline_views + kMaxIoViews;
    if (handle->num_inputs > kMaxIoViews) {
        if (rec->in_views == nullptr) {
            handle_set_error(handle, "Missing ExecuTorch input view buffer", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        c_ins = rec->in_views;
    }
    if (handle->num_outputs > kMaxIoViews) {
        if (rec->out_views == nullptr) {
            handle_set_error(handle, "Missing ExecuTorch output view buffer", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        c_outs = rec->out_views;
    }
    *c_ins_out = c_ins;
    *c_outs_out = c_outs;
    return LITENPU_OK;
}

int run_prepared_views(
    BackendHandle               *handle,
    ContextRecord               *rec,
    const litenpu_tensor_view_t *c_ins,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *c_outs,
    uint32_t                     num_out,
    const char                  *failure_msg,
    litenpu_run_stats_t         *stats_out) noexcept
{
    litenpu_run_stats_t stats{};
    litenpu_run_stats_t *stats_ptr = nullptr;
    if (stats_out != nullptr || handle->fallback_policy == LITENPU_FALLBACK_AUTO_CPU) {
        stats_ptr = &stats;
    }
    const int rc = litenpu_context_run(
        rec->ctx, c_ins, num_in, c_outs, num_out, stats_ptr);
    if (rc != LITENPU_OK) {
        return context_failure_error(handle, rec->ctx, failure_msg, rc);
    }
    handle_clear_error(handle);
    if (stats_ptr != nullptr) {
        report_auto_cpu_fallback_diagnostic(handle, stats);
        if (stats_out != nullptr) {
            *stats_out = stats;
        }
    }
    return LITENPU_OK;
}

} // namespace

bool LiteNPUBackend::is_available() const noexcept
{
    const char *env_uri = std::getenv("LITENPU_DEVICE_URI");
    if (env_uri != nullptr && env_uri[0] != '\0') {
        return probe_uri_available(env_uri);
    }

    static const char *const kHwUris[] = {
        "npu://",
        "baremetal://",
    };
    for (const char *uri : kHwUris) {
        if (probe_uri_available(uri)) {
            return true;
        }
    }

    const char *allow_mock = std::getenv("LITENPU_ALLOW_MOCK_FALLBACK");
    if (allow_mock != nullptr && std::strcmp(allow_mock, "1") == 0) {
        return probe_uri_available("mock://");
    }
    return false;
}

int LiteNPUBackend::init(
    const ProcessedBlob            &processed,
    const std::vector<CompileSpec> &compile_specs,
    BackendHandle                 **handle_out) const
{
    if (handle_out == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    *handle_out = nullptr;

    ParsedPayload payload;
    int rc = parse_processed_blob(processed, &payload);
    if (rc != LITENPU_OK) {
        return rc;
    }

    std::string device_uri_storage;
    const char *device_uri = nullptr;
    litenpu_model_cfg_t cfg;
    litenpu_model_cfg_init_default(&cfg);
    cfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    /* Retain a private copy so ExecuTorch may free `processed` immediately after init(). */
    cfg.copy_pkg_blob   = true;
    bool has_explicit_policy = false;

    for (const CompileSpec &spec : compile_specs) {
        if (spec.key == "device_uri") {
            device_uri_storage = spec.value;
            device_uri = device_uri_storage.empty() ? nullptr : device_uri_storage.c_str();
        } else if (spec.key == "fallback_policy") {
            litenpu_fallback_policy_t pol = LITENPU_FALLBACK_DISABLED;
            if (!parse_fallback_policy(spec.value, &pol)) {
                return LITENPU_ERR_INVALID_ARG;
            }
            cfg.fallback_policy = pol;
            has_explicit_policy = true;
        } else if (spec.key == "preferred_core") {
            static bool s_warned_preferred_core = false;
            if (!s_warned_preferred_core) {
                s_warned_preferred_core = true;
                std::fprintf(stderr,
                             "[LiteNPU ExecuTorch] Warning: CompileSpec 'preferred_core' is deprecated and ignored.\n");
            }
        } else if (spec.key == "timeout_ms") {
            cfg.timeout_ms = static_cast<uint32_t>(std::strtoul(spec.value.c_str(), nullptr, 0));
        } else if (spec.key == "enable_hw_baking") {
            cfg.enable_hw_baking = (spec.value != "0" && spec.value != "false");
        }
    }

    if (!has_explicit_policy && payload.has_embedded_policy) {
        cfg.fallback_policy = payload.embedded_policy;
    }

    litenpu_device_t *dev = nullptr;
    rc = open_backend_device(device_uri, &dev);
    if (rc != LITENPU_OK || dev == nullptr) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
    }

    litenpu_model_t *model = nullptr;
    rc = litenpu_model_load_buffer(dev, payload.pkg, payload.pkg_len, &cfg, &model);
    if (rc != LITENPU_OK || model == nullptr) {
        litenpu_close(dev);
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
    }

    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy  = cfg.fallback_policy;
    ccfg.timeout_ms       = cfg.timeout_ms;
    ccfg.enable_hw_baking = cfg.enable_hw_baking;

    /* Validate hardware compatibility / fallback policy / workspace admission once at init
     * through a primary per-handle context (reused by the init thread). */
    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);
    litenpu_context_t *primary = nullptr;
    rc = litenpu_model_create_context_ex(model, &ccfg, &primary, &diag);
    if (rc != LITENPU_OK || primary == nullptr) {
        if (rc == LITENPU_OK) {
            rc = LITENPU_ERR_NO_MEM;
        }
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return rc;
    }

    auto *handle = new (std::nothrow) BackendHandle();
    if (handle == nullptr) {
        litenpu_context_destroy(primary);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return LITENPU_ERR_NO_MEM;
    }
    handle->contexts = new (std::nothrow) ContextRecord *[4u];
    if (handle->contexts == nullptr) {
        litenpu_context_destroy(primary);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        delete handle;
        return LITENPU_ERR_NO_MEM;
    }
    handle->device          = dev;
    handle->model           = model;
    handle->fallback_policy = cfg.fallback_policy;
    handle->context_cfg     = ccfg;
    handle->num_inputs      = litenpu_model_num_inputs(model);
    handle->num_outputs     = litenpu_model_num_outputs(model);
    handle->handle_id       = allocate_handle_id();

#ifdef EXECUTORCH_HEADER_AVAILABLE
    rc = load_handle_io_infos(handle);
    if (rc != LITENPU_OK) {
        litenpu_context_destroy(primary);
        litenpu_model_destroy(model);
        delete[] handle->contexts;
        handle->contexts = nullptr;
        litenpu_close(dev);
        delete handle;
        return rc;
    }
#endif

    auto *primary_rec = new (std::nothrow) ContextRecord();
    if (primary_rec == nullptr) {
        litenpu_context_destroy(primary);
        litenpu_model_destroy(model);
        delete[] handle->contexts;
        handle->contexts = nullptr;
        litenpu_close(dev);
        delete handle;
        return LITENPU_ERR_NO_MEM;
    }
    primary_rec->ctx = primary;
    rc = allocate_context_record_views(handle, primary_rec);
    if (rc != LITENPU_OK) {
        delete primary_rec;
        litenpu_context_destroy(primary);
        litenpu_model_destroy(model);
        delete[] handle->contexts;
        handle->contexts = nullptr;
        litenpu_close(dev);
        delete handle;
        return rc;
    }
    handle->contexts[0]     = primary_rec;
    handle->num_contexts    = 1u;
    handle->context_cap     = 4u;
    {
        const uint32_t primary_token =
            record_assign_new_token_locked(handle, primary_rec, current_thread_tag());
        if (primary_token == 0u) {
            litenpu_context_destroy(primary);
            litenpu_model_destroy(model);
            delete[] handle->contexts;
            handle->contexts = nullptr;
            litenpu_close(dev);
            delete handle;
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        remember_thread_context(handle, primary_rec, primary_token);
    }
    *handle_out = handle;
    return LITENPU_OK;
}

int LiteNPUBackend::init(
    const void                *blob,
    size_t                     blob_bytes,
    const char                *device_uri,
    litenpu_fallback_policy_t  fallback_policy,
    BackendHandle            **handle_out) const
{
    if (fallback_policy != LITENPU_FALLBACK_AUTO_CPU &&
        fallback_policy != LITENPU_FALLBACK_DISABLED &&
        fallback_policy != LITENPU_FALLBACK_FORCE_CPU) {
        if (handle_out != nullptr) {
            *handle_out = nullptr;
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    ProcessedBlob processed{blob, blob_bytes};
    std::vector<CompileSpec> specs;
    if (device_uri != nullptr) {
        specs.push_back(CompileSpec{"device_uri", device_uri});
    }
    const char *pol_str = "disabled";
    if (fallback_policy == LITENPU_FALLBACK_AUTO_CPU) {
        pol_str = "auto_cpu";
    } else if (fallback_policy == LITENPU_FALLBACK_FORCE_CPU) {
        pol_str = "force_cpu";
    }
    specs.push_back(CompileSpec{"fallback_policy", pol_str});
    return init(processed, specs, handle_out);
}

int LiteNPUBackend::execute(
    BackendHandle       *handle,
    const EValueSpan    &args,
    litenpu_run_stats_t *stats_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    EValueSpan inputs{nullptr, 0u};
    EValueSpan outputs{nullptr, 0u};
    const int split_rc = split_args_span(handle, args, &inputs, &outputs);
    if (split_rc != LITENPU_OK) {
        return split_rc;
    }
    return execute(handle, inputs, outputs, stats_out);
}

int LiteNPUBackend::execute(
    BackendHandle       *handle,
    const EValueSpan    &inputs,
    const EValueSpan    &outputs,
    litenpu_run_stats_t *stats_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }

    int rc = validate_io_counts(handle, inputs, outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, &diag);
    if (rec == nullptr) {
        char msg[160];
        std::snprintf(
            msg,
            sizeof(msg),
            "Execution context creation failed: %s (rc=%d)",
            litenpu_load_diag_cause_name(diag.cause),
            ctx_rc);
        handle_set_error(handle, msg, ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);

    litenpu_tensor_view_t inline_views[kMaxIoViews * 2u];
    litenpu_tensor_view_t *c_ins = nullptr;
    litenpu_tensor_view_t *c_outs = nullptr;
    rc = resolve_c_view_buffers(handle, rec, inline_views, &c_ins, &c_outs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = prepare_c_views(handle, inputs, outputs, c_ins, c_outs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    return run_prepared_views(
        handle,
        rec,
        c_ins,
        handle->num_inputs,
        c_outs,
        handle->num_outputs,
        "Context inference failed",
        stats_out);
}

int LiteNPUBackend::execute_async(
    BackendHandle          *handle,
    const EValueSpan       &args,
    litenpu_async_handle_t *async_handle_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (async_handle_out == nullptr) {
        handle_set_error(handle, "NULL async handle output", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    std::memset(async_handle_out, 0, sizeof(*async_handle_out));
    EValueSpan inputs{nullptr, 0u};
    EValueSpan outputs{nullptr, 0u};
    const int split_rc = split_args_span(handle, args, &inputs, &outputs);
    if (split_rc != LITENPU_OK) {
        return split_rc;
    }
    return execute_async(handle, inputs, outputs, async_handle_out);
}

int LiteNPUBackend::execute_async(
    BackendHandle          *handle,
    const EValueSpan       &inputs,
    const EValueSpan       &outputs,
    litenpu_async_handle_t *async_handle_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (async_handle_out == nullptr) {
        handle_set_error(handle, "NULL async handle output", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }
    std::memset(async_handle_out, 0, sizeof(*async_handle_out));

    int rc = validate_io_counts(handle, inputs, outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, &diag);
    if (rec == nullptr) {
        char msg[160];
        std::snprintf(
            msg,
            sizeof(msg),
            "Execution context creation failed: %s (rc=%d)",
            litenpu_load_diag_cause_name(diag.cause),
            ctx_rc);
        handle_set_error(handle, msg, ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);

    litenpu_tensor_view_t inline_views[kMaxIoViews * 2u];
    litenpu_tensor_view_t *c_ins = nullptr;
    litenpu_tensor_view_t *c_outs = nullptr;
    rc = resolve_c_view_buffers(handle, rec, inline_views, &c_ins, &c_outs);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = prepare_c_views(handle, inputs, outputs, c_ins, c_outs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_context_t *ctx = rec->ctx;
    rc = litenpu_context_run_async(
        ctx,
        c_ins,
        handle->num_inputs,
        c_outs,
        handle->num_outputs,
        async_handle_out);
    if (rc != LITENPU_OK) {
        return context_failure_error(handle, ctx, "Context async submit failed", rc);
    }
    record_begin_async(rec, *async_handle_out);
    handle_clear_error(handle);
    return LITENPU_OK;
}

int LiteNPUBackend::poll(
    BackendHandle         *handle,
    litenpu_async_handle_t async_handle) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, nullptr);
    if (rec == nullptr) {
        handle_set_error(handle, litenpu_strerror(ctx_rc), ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);
    litenpu_context_t *ctx = rec->ctx;
    const int rc = litenpu_context_poll(ctx, async_handle);
    if (rc == LITENPU_POLL_PENDING) {
        return rc;
    }
    record_clear_async_if_active(rec, async_handle);
    if (rc == LITENPU_POLL_DONE) {
        handle_clear_error(handle);
        return rc;
    }
    return context_failure_error(handle, ctx, "Context poll failed", rc);
}

int LiteNPUBackend::wait(
    BackendHandle         *handle,
    litenpu_async_handle_t async_handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, nullptr);
    if (rec == nullptr) {
        handle_set_error(handle, litenpu_strerror(ctx_rc), ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);
    litenpu_context_t *ctx = rec->ctx;
    litenpu_run_stats_t stats{};
    litenpu_run_stats_t *stats_ptr = nullptr;
    if (stats_out != nullptr || handle->fallback_policy == LITENPU_FALLBACK_AUTO_CPU) {
        stats_ptr = &stats;
    }
    const int rc = litenpu_context_wait(ctx, async_handle, timeout_ms, stats_ptr);
    /* Timeout keeps the request in flight; BUSY means another waiter still owns
     * it. All other matching outcomes are terminal for this request (success or
     * terminal error), while mismatched/stale handles leave protection intact. */
    if (rc != LITENPU_ERR_HAL_TIMEOUT &&
        rc != LITENPU_ERR_BUSY &&
        rc != LITENPU_ERR_JOB_BUSY) {
        record_clear_async_if_active(rec, async_handle);
    }
    if (rc != LITENPU_OK) {
        return context_failure_error(handle, ctx, "Context wait failed", rc);
    }
    handle_clear_error(handle);
    if (stats_ptr != nullptr) {
        report_auto_cpu_fallback_diagnostic(handle, stats);
        if (stats_out != nullptr) {
            *stats_out = stats;
        }
    }
    return LITENPU_OK;
}

int LiteNPUBackend::cancel(
    BackendHandle         *handle,
    litenpu_async_handle_t async_handle) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, nullptr);
    if (rec == nullptr) {
        handle_set_error(handle, litenpu_strerror(ctx_rc), ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);
    litenpu_context_t *ctx = rec->ctx;
    const int rc = litenpu_context_cancel(ctx, async_handle);
    if (rc != LITENPU_OK) {
        return context_failure_error(handle, ctx, "Context cancel failed", rc);
    }
    record_clear_async_if_active(rec, async_handle);
    handle_clear_error(handle);
    return LITENPU_OK;
}

int LiteNPUBackend::execute_batch(
    BackendHandle              *handle,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out) const
{
    if (handle == nullptr || handle->model == nullptr) {
        return LITENPU_ERR_NULL_PTR;
    }
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(handle, &ctx_rc, nullptr);
    if (rec == nullptr) {
        handle_set_error(handle, litenpu_strerror(ctx_rc), ctx_rc);
        return ctx_rc;
    }
    ContextLease lease(rec);
    litenpu_context_t *ctx = rec->ctx;
    litenpu_run_stats_t stats{};
    litenpu_run_stats_t *stats_ptr = nullptr;
    if (stats_out != nullptr || handle->fallback_policy == LITENPU_FALLBACK_AUTO_CPU) {
        stats_ptr = &stats;
    }
    const int rc = litenpu_context_run_batch(ctx, items, num_items, flags, stats_ptr);
    if (rc != LITENPU_OK) {
        return context_failure_error(handle, ctx, "Context batch failed", rc);
    }
    handle_clear_error(handle);
    if (stats_ptr != nullptr) {
        report_auto_cpu_fallback_diagnostic(handle, stats);
        if (stats_out != nullptr) {
            *stats_out = stats;
        }
    }
    return LITENPU_OK;
}

void LiteNPUBackend::destroy(BackendHandle *handle) const noexcept
{
    if (handle == nullptr) {
        return;
    }
    ContextRecord **contexts = nullptr;
    uint32_t num_contexts = 0u;
    {
        MutexGuard guard(handle->mu);
        contexts = handle->contexts;
        num_contexts = handle->num_contexts;
        handle->contexts = nullptr;
        handle->num_contexts = 0u;
        handle->context_cap = 0u;
    }
    for (uint32_t i = 0u; i < num_contexts; ++i) {
        if (contexts != nullptr && contexts[i] != nullptr) {
            if (contexts[i]->ctx != nullptr) {
                litenpu_context_destroy(contexts[i]->ctx);
                contexts[i]->ctx = nullptr;
            }
            delete contexts[i];
        }
    }
    delete[] contexts;
    if (handle->model != nullptr) {
        litenpu_model_destroy(handle->model);
        handle->model = nullptr;
    }
    if (handle->device != nullptr) {
        litenpu_close(handle->device);
        handle->device = nullptr;
    }
    delete handle;
}

const char *LiteNPUBackend::last_error(const BackendHandle *handle) noexcept
{
    if (handle == nullptr) {
        return "NULL BackendHandle";
    }
    MutexGuard guard(handle->mu);
    const size_t n = (handle->last_error.size() < (kLastErrorSnapshotCap - 1u))
                         ? handle->last_error.size()
                         : (kLastErrorSnapshotCap - 1u);
    if (n > 0u) {
        std::memcpy(g_last_error_snapshot, handle->last_error.data(), n);
    }
    g_last_error_snapshot[n] = '\0';
    return g_last_error_snapshot;
}

uint32_t LiteNPUBackend::num_inputs(const BackendHandle *handle) noexcept
{
    return (handle != nullptr) ? handle->num_inputs : 0u;
}

uint32_t LiteNPUBackend::num_outputs(const BackendHandle *handle) noexcept
{
    return (handle != nullptr) ? handle->num_outputs : 0u;
}

#ifdef EXECUTORCH_HEADER_AVAILABLE
namespace {
ScalarType map_et_scalar_type(::executorch::aten::ScalarType st) noexcept
{
    switch (st) {
    case ::executorch::aten::ScalarType::Byte:     return ScalarType::Byte;
    case ::executorch::aten::ScalarType::Char:     return ScalarType::Char;
    case ::executorch::aten::ScalarType::Short:    return ScalarType::Short;
    case ::executorch::aten::ScalarType::Int:      return ScalarType::Int;
    case ::executorch::aten::ScalarType::Half:     return ScalarType::Half;
    case ::executorch::aten::ScalarType::BFloat16: return ScalarType::BFloat16;
    case ::executorch::aten::ScalarType::Float:    return ScalarType::Float;
    default:                                       return ScalarType::Unknown;
    }
}

::executorch::runtime::Error fill_c_view_from_et_tensor(
    BackendHandle                      *handle,
    const litenpu_io_info_t            *info,
    ::executorch::runtime::EValue     *arg,
    bool                                is_input,
    litenpu_tensor_view_t             *dst) noexcept
{
    if (arg == nullptr || !arg->isTensor()) {
        handle_set_error(
            handle,
            is_input ? "Expected input to be an ExecuTorch tensor"
                     : "Expected output to be an ExecuTorch tensor",
            LITENPU_ERR_INVALID_ARG);
        return ::executorch::runtime::Error::InvalidArgument;
    }
    const auto &t = arg->toTensor();
    const ssize_t ndim = t.dim();
    if (ndim < 0 || static_cast<uint32_t>(ndim) > LITENPU_TENSOR_MAX_DIMS) {
        handle_set_error(
            handle,
            is_input ? "Unsupported input tensor ndim" : "Unsupported output tensor ndim",
            LITENPU_ERR_INVALID_ARG);
        return ::executorch::runtime::Error::InvalidArgument;
    }
    const auto sizes = t.sizes();
    if (ndim > 0 && sizes.data() == nullptr) {
        handle_set_error(
            handle,
            is_input ? "Invalid input tensor sizes" : "Invalid output tensor sizes",
            LITENPU_ERR_INVALID_ARG);
        return ::executorch::runtime::Error::InvalidArgument;
    }
    const uint8_t mapped = map_scalar_type(map_et_scalar_type(t.scalar_type()));
    if (mapped == 0u) {
        handle_set_error(
            handle,
            is_input ? "Unsupported input tensor dtype or ndim"
                     : "Unsupported output tensor dtype or ndim",
            LITENPU_ERR_UNSUPPORTED_DTYPE);
        return ::executorch::runtime::Error::Internal;
    }

    dst->data          = is_input
                             ? const_cast<void *>(t.const_data_ptr())
                             : t.mutable_data_ptr();
    dst->_reserved_hw0 = ~(uint64_t)0ULL;
    dst->bo            = nullptr;
    dst->bo_offset     = 0ULL;
    dst->dtype         = mapped;
    dst->layout        = LITENPU_IO_LAYOUT_LOGICAL;
    dst->ndim          = static_cast<uint32_t>(ndim);
    dst->scale         = 0.0f;
    dst->zero_point    = 0;
    const int64_t elem_b = static_cast<int64_t>(t.element_size());
    uint32_t d = 0u;
    const uint32_t ndim_u = static_cast<uint32_t>(ndim);
    for (; d < ndim_u; ++d) {
        dst->shape[d] = (d < sizes.size()) ? static_cast<int64_t>(sizes[d]) : 0;
        dst->byte_strides[d] = 0;
    }
    for (; d < LITENPU_TENSOR_MAX_DIMS; ++d) {
        dst->shape[d] = 0;
        dst->byte_strides[d] = 0;
    }
#ifndef USE_ATEN_LIB
    /* Guard ArrayRef::ET_DCHECK(Data != nullptr) when TensorImpl omits layout metadata. */
    const bool can_read_strides =
        (t.unsafeGetTensorImpl() != nullptr) && t.unsafeGetTensorImpl()->has_layout_metadata();
#else
    const bool can_read_strides = true;
#endif
    if (can_read_strides) {
        const auto strides = t.strides();
        if (strides.data() != nullptr) {
            for (uint32_t i = 0u; i < ndim_u && i < strides.size(); ++i) {
                dst->byte_strides[i] = static_cast<int64_t>(strides[i]) * elem_b;
            }
        }
    }
    if (info != nullptr) {
        int64_t raw_shape[LITENPU_TENSOR_MAX_DIMS];
        const EtViewLayoutChoice choice = select_et_view_layout(
            info, mapped, ndim_u, dst->shape, dst->byte_strides, raw_shape);
        if (choice == ET_VIEW_LAYOUT_RAW_REMAP) {
            for (uint32_t i = 0u; i < ndim_u; ++i) {
                dst->shape[i] = raw_shape[i];
                dst->byte_strides[i] = 0;
            }
            /* INT8/UINT8 channels-last remaps stay RAW pass-through. FP32 remaps
             * (even when a symmetric NCHW/NCL shape makes raw_shape == info->shape)
             * use the explicit NHWC/NLC marker so the runtime never applies legacy
             * logical-shape auto-transposition while still quantizing/dequantizing
             * linearly over the dense channel-last bytes. */
            dst->layout = (mapped == static_cast<uint8_t>(LITENPU_DTYPE_FP32))
                              ? static_cast<uint8_t>(LITENPU_IO_LAYOUT_NHWC)
                              : static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW);
        } else if (choice == ET_VIEW_LAYOUT_RAW_SAME) {
            dst->layout = static_cast<uint8_t>(LITENPU_IO_LAYOUT_RAW);
        }
    }
    return ::executorch::runtime::Error::Ok;
}

LiteNPUETBackend g_litenpu_et_backend;
} // namespace

namespace detail {
int register_litenpu_et_backend_once() noexcept
{
    static bool s_done = false;
    static int  s_rc   = 0;
    if (!s_done) {
        s_done = true;
        if (::executorch::runtime::get_backend_class("LiteNPUBackend") == nullptr) {
            const auto err = ::executorch::runtime::register_backend(
                ::executorch::runtime::Backend{"LiteNPUBackend", &g_litenpu_et_backend});
            if (err != ::executorch::runtime::Error::Ok &&
                err != ::executorch::runtime::Error::InvalidArgument) {
                s_rc = -1;
            }
        }
        if (::executorch::runtime::get_backend_class("LiteNPUBackend") == nullptr) {
            s_rc = -1;
        }
    }
    return s_rc;
}

[[maybe_unused]] const int g_litenpu_et_auto_reg = register_litenpu_et_backend_once();
} // namespace detail

bool LiteNPUETBackend::is_available() const
{
    return impl_.is_available();
}

::executorch::runtime::Result<::executorch::runtime::DelegateHandle *> LiteNPUETBackend::init(
    ::executorch::runtime::BackendInitContext &context,
    ::executorch::runtime::FreeableBuffer *processed,
    ::executorch::runtime::ArrayRef<::executorch::runtime::CompileSpec> compile_specs) const
{
    (void)context;
    if (processed == nullptr) {
        return ::executorch::runtime::Error::InvalidArgument;
    }

    std::vector<CompileSpec> specs;
    specs.reserve(compile_specs.size());
    for (const auto &cs : compile_specs) {
        if (cs.key == nullptr) {
            continue;
        }
        std::string val;
        if (cs.value.buffer != nullptr && cs.value.nbytes > 0u) {
            const auto *raw = static_cast<const char *>(cs.value.buffer);
            size_t len = cs.value.nbytes;
            while (len > 0u && raw[len - 1u] == '\0') {
                --len;
            }
            val.assign(raw, len);
        }
        specs.push_back(CompileSpec{cs.key, std::move(val)});
    }

    ProcessedBlob pb{processed->data(), processed->size()};
    BackendHandle *handle = nullptr;
    const int rc = impl_.init(pb, specs, &handle);
    processed->Free();
    if (rc != LITENPU_OK) {
        if (rc == LITENPU_ERR_HW_CAPS_MISMATCH ||
            rc == LITENPU_ERR_BAD_ABI ||
            rc == LITENPU_ERR_BAD_MAGIC) {
            return ::executorch::runtime::Error::DelegateInvalidCompatibility;
        }
        return ::executorch::runtime::Error::InvalidProgram;
    }
    return static_cast<::executorch::runtime::DelegateHandle *>(handle);
}

::executorch::runtime::Error LiteNPUETBackend::execute(
    ::executorch::runtime::BackendExecutionContext &context,
    ::executorch::runtime::DelegateHandle *handle,
    ::executorch::runtime::Span<::executorch::runtime::EValue *> args) const
{
    (void)context;
    auto *bh = static_cast<BackendHandle *>(handle);
    if (bh == nullptr || bh->model == nullptr) {
        if (bh != nullptr) {
            handle_set_error(bh, "Invalid LiteNPU backend handle", LITENPU_ERR_NULL_PTR);
        }
        return ::executorch::runtime::Error::InvalidArgument;
    }
    const size_t total = static_cast<size_t>(bh->num_inputs) +
                         static_cast<size_t>(bh->num_outputs);
    if (args.size() != total) {
        handle_set_error(bh, "ExecuTorch args span length mismatch", LITENPU_ERR_INVALID_ARG);
        return ::executorch::runtime::Error::InvalidArgument;
    }

    litenpu_load_diag_t diag;
    litenpu_load_diag_init(&diag);
    int ctx_rc = LITENPU_OK;
    ContextRecord *rec = acquire_thread_context(bh, &ctx_rc, &diag);
    if (rec == nullptr) {
        char msg[160];
        std::snprintf(
            msg,
            sizeof(msg),
            "Execution context creation failed: %s (rc=%d)",
            litenpu_load_diag_cause_name(diag.cause),
            ctx_rc);
        handle_set_error(bh, msg, ctx_rc);
        return ::executorch::runtime::Error::Internal;
    }
    ContextLease lease(rec);

    litenpu_tensor_view_t inline_views[kMaxIoViews * 2u];
    litenpu_tensor_view_t *c_ins = nullptr;
    litenpu_tensor_view_t *c_outs = nullptr;
    if (resolve_c_view_buffers(bh, rec, inline_views, &c_ins, &c_outs) != LITENPU_OK) {
        return ::executorch::runtime::Error::Internal;
    }
    const size_t num_in = static_cast<size_t>(bh->num_inputs);
    const size_t num_out = static_cast<size_t>(bh->num_outputs);
    for (size_t i = 0u; i < num_in; ++i) {
        const litenpu_io_info_t *info =
            (bh->in_infos != nullptr && i < static_cast<size_t>(bh->num_inputs))
                ? &bh->in_infos[i] : nullptr;
        const auto err = fill_c_view_from_et_tensor(bh, info, args[i], true, &c_ins[i]);
        if (err != ::executorch::runtime::Error::Ok) {
            return err;
        }
    }
    for (size_t i = 0u; i < num_out; ++i) {
        const litenpu_io_info_t *info =
            (bh->out_infos != nullptr && i < static_cast<size_t>(bh->num_outputs))
                ? &bh->out_infos[i] : nullptr;
        const auto err = fill_c_view_from_et_tensor(
            bh, info, args[num_in + i], false, &c_outs[i]);
        if (err != ::executorch::runtime::Error::Ok) {
            return err;
        }
    }
    const int rc = run_prepared_views(
        bh,
        rec,
        c_ins,
        bh->num_inputs,
        c_outs,
        bh->num_outputs,
        "Context inference failed",
        nullptr);
    return (rc == LITENPU_OK)
               ? ::executorch::runtime::Error::Ok
               : ::executorch::runtime::Error::Internal;
}

void LiteNPUETBackend::destroy(::executorch::runtime::DelegateHandle *handle) const
{
    impl_.destroy(static_cast<BackendHandle *>(handle));
}
#endif

} // namespace executorch
} // namespace litenpu

#ifdef EXECUTORCH_HEADER_AVAILABLE
extern "C" int litenpu_et_register_backend(void)
{
    return litenpu::executorch::detail::register_litenpu_et_backend_once();
}
#endif
