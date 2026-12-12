/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L4 Session, Immutable Model, Framework Tensor View
 * Binding (FP32 boundary quant/dequant, strided packing, 16B zero-copy BO import),
 * 8-entry Shape-Keyed Cache, Baremetal Batch Runner, and 3-Function Delegate API.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_session.h"

/* Freestanding Constants & Static Fallback Pools ----------------------------------------------- */

#define SESS_ETLT_MAGIC          0x544C5445u /* Little-endian "ETLT" */
#define SESS_ETLT_HEADER_BYTES   16u

#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#ifndef LITENPU_SESSION_STATIC_MODELS
#define LITENPU_SESSION_STATIC_MODELS 2u
#endif
#ifndef LITENPU_SESSION_STATIC_SESSIONS
#define LITENPU_SESSION_STATIC_SESSIONS 2u
#endif
#ifndef LITENPU_SESSION_STATIC_DELEGATES
#define LITENPU_SESSION_STATIC_DELEGATES 1u
#endif
#ifndef LITENPU_SESSION_STATIC_ASYNC_SLOTS
#define LITENPU_SESSION_STATIC_ASYNC_SLOTS 2u
#endif
#endif

#ifndef LITENPU_SESSION_STATIC_MODELS
#define LITENPU_SESSION_STATIC_MODELS 4u
#endif

#ifndef LITENPU_SESSION_STATIC_SESSIONS
#define LITENPU_SESSION_STATIC_SESSIONS 4u
#endif

#ifndef LITENPU_SESSION_STATIC_DELEGATES
#define LITENPU_SESSION_STATIC_DELEGATES 4u
#endif

#ifndef LITENPU_SESSION_MAX_STATIC_IO
#define LITENPU_SESSION_MAX_STATIC_IO 16u
#endif

#ifndef LITENPU_SESSION_STATIC_ASYNC_SLOTS
#define LITENPU_SESSION_STATIC_ASYNC_SLOTS 4u
#endif

#define LITENPU_SESSION_MAX_ASYNC_SLOTS LITENPU_RUNNER_MAX_ARENA_SLOTS

typedef struct {
    bool                 valid;
    uint8_t              is_output;
    uint8_t              io_idx;
    uint8_t              dtype;
    uint32_t             ndim;
    int64_t              shape[LITENPU_TENSOR_MAX_DIMS];
    int64_t              byte_strides[LITENPU_TENSOR_MAX_DIMS];
    bool                 is_contiguous;
    bool                 needs_quant;
    uint32_t             elem_count;
    uint32_t             elem_bytes;
    uint32_t             model_bytes;
    void                *staging_host;
    size_t               staging_bytes;
    bool                 staging_is_static;
    litenpu_bo_t        *ext_bo;
    litenpu_dev_addr_t   ext_bo_phys;
    void                *ext_bo_host;
    uint64_t             last_used_seq;
} sess_shape_cache_entry_t;

struct litenpu_model {
    litenpu_device_t    *dev;
    litenpu_model_cfg_t  cfg;
    const uint8_t       *pkg_blob;
    uint8_t             *owned_blob;
    size_t               pkg_bytes;
    litenpu_pkg_header_t hdr;
    uint32_t             num_inputs;
    uint32_t             num_outputs;
    litenpu_io_info_t   *inputs;
    litenpu_io_info_t   *outputs;
    litenpu_io_info_t    static_inputs[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_io_info_t    static_outputs[LITENPU_SESSION_MAX_STATIC_IO];
    bool                 io_heap_allocated;
    bool                 owns_heap_struct;
    int32_t              static_slot;
};

typedef struct {
    litenpu_tensor_view_t view;
    litenpu_bo_t         *subview_bo;
    void                 *staging_host;
    size_t                staging_bytes;
    bool                  staging_owned;
    bool                  is_contiguous;
    bool                  needs_quant;
    uint32_t              elem_count;
    uint32_t              elem_bytes;
} sess_async_out_t;

typedef struct {
    bool                   in_use;
    bool                   waiting;
    bool                   is_sync_fallback;
    uint64_t               handle_id;
    litenpu_runner_async_t runner_req;
    int                    saved_rc;
    litenpu_run_stats_t    saved_stats;
    uint32_t               num_in;
    uint32_t               num_out;
    litenpu_bo_t         **in_subviews;
    litenpu_bo_t          *static_in_subviews[LITENPU_SESSION_MAX_STATIC_IO];
    sess_async_out_t      *outs;
    sess_async_out_t       static_outs[LITENPU_SESSION_MAX_STATIC_IO];
} sess_async_slot_t;

struct litenpu_session {
    const litenpu_model_t    *model;
    litenpu_device_t         *dev;
    litenpu_session_cfg_t     cfg;
    litenpu_runner_t         *runner;
    litenpu_core_caps_t       core_caps;
    void                     *os_mtx;
    uint32_t                  spin;
    bool                      has_os_mtx;
    uint64_t                  cache_use_seq;
    uint64_t                  next_async_id;
    uint32_t                  async_rr_cursor;
    sess_shape_cache_entry_t  shape_cache[LITENPU_SESSION_SHAPE_CACHE];
    sess_async_slot_t        *async_slots;
    uint32_t                  async_slot_cap;
    bool                      async_slots_heap;
    sess_async_slot_t         static_async_slots[LITENPU_SESSION_STATIC_ASYNC_SLOTS];
    litenpu_runner_in_t      *dyn_run_ins;
    litenpu_runner_out_t     *dyn_run_outs;
    uint32_t                  dyn_io_cap;
    litenpu_runner_in_t       static_run_ins[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_runner_out_t      static_run_outs[LITENPU_SESSION_MAX_STATIC_IO];
    char                      last_error[LITENPU_SESSION_ERR_CAP];
    bool                      owns_heap_struct;
    int32_t                   static_slot;
};

struct litenpu_delegate {
    litenpu_device_t  *dev;
    litenpu_model_t   *model;
    litenpu_session_t *sess;
    bool               owns_heap_struct;
    int32_t            static_slot;
};

static uint32_t               g_sess_pool_spin = 0u;
static struct litenpu_model   g_static_models[LITENPU_SESSION_STATIC_MODELS];
static uint8_t                g_static_model_used[LITENPU_SESSION_STATIC_MODELS];
static struct litenpu_session g_static_sessions[LITENPU_SESSION_STATIC_SESSIONS];
static uint8_t                g_static_sess_used[LITENPU_SESSION_STATIC_SESSIONS];
static struct litenpu_delegate g_static_delegates[LITENPU_SESSION_STATIC_DELEGATES];
static uint8_t                g_static_dlg_used[LITENPU_SESSION_STATIC_DELEGATES];

/* Freestanding String, Division & IEEE CRC32 Helpers ------------------------------------------- */

static const uint32_t k_sess_crc32_nibble[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

static uint32_t sess_crc32(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc = (crc >> 4) ^ k_sess_crc32_nibble[(crc ^ p[i]) & 0x0Fu];
        crc = (crc >> 4) ^ k_sess_crc32_nibble[(crc ^ (p[i] >> 4)) & 0x0Fu];
    }
    return ~crc;
}

static uint64_t sess_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q = 0ULL;
    uint64_t r = 0ULL;
    int i;

    if (den == 0ULL) {
        return 0ULL;
    }
    for (i = 63; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= den) {
            r -= den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return q;
}

static size_t sess_strlen(const char *s)
{
    size_t n = 0u;
    if (s == NULL) {
        return 0u;
    }
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

static void sess_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src != NULL) {
        while (i + 1u < cap && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
    }
    dst[i] = '\0';
}

static void sess_append_str(char *dst, size_t cap, const char *src)
{
    size_t pos;
    size_t i = 0u;
    if (dst == NULL || cap == 0u || src == NULL) {
        return;
    }
    pos = sess_strlen(dst);
    while (pos + 1u < cap && src[i] != '\0') {
        dst[pos] = src[i];
        ++pos;
        ++i;
    }
    dst[pos] = '\0';
}

static void sess_append_i32(char *dst, size_t cap, int32_t val)
{
    char tmp[16];
    uint32_t u;
    size_t n = 0u;
    size_t pos;

    if (dst == NULL || cap == 0u) {
        return;
    }
    pos = sess_strlen(dst);
    if (val < 0) {
        if (pos + 1u < cap) {
            dst[pos++] = '-';
        }
        u = (uint32_t)(-(val + 1)) + 1u;
    } else {
        u = (uint32_t)val;
    }
    do {
        uint32_t q = u / 10u;
        uint32_t rem = u - (q * 10u);
        tmp[n++] = (char)('0' + rem);
        u = q;
    } while (u != 0u && n < sizeof(tmp));

    while (n > 0u && pos + 1u < cap) {
        dst[pos++] = tmp[--n];
    }
    dst[pos] = '\0';
}

static void sess_set_error(litenpu_session_t *sess, const char *msg, int32_t rc)
{
    if (sess == NULL) {
        return;
    }
    sess_copy_str(sess->last_error, sizeof(sess->last_error), msg);
    if (rc != LITENPU_OK) {
        sess_append_str(sess->last_error, sizeof(sess->last_error), " (rc=");
        sess_append_i32(sess->last_error, sizeof(sess->last_error), rc);
        sess_append_str(sess->last_error, sizeof(sess->last_error), ")");
    }
}

static int32_t claim_static_slot(uint8_t *used_arr, uint32_t cap)
{
    uint32_t i;
    int32_t slot = -1;
    litenpu_drv_spin_lock(&g_sess_pool_spin);
    for (i = 0u; i < cap; ++i) {
        if (used_arr[i] == 0u) {
            used_arr[i] = 1u;
            slot = (int32_t)i;
            break;
        }
    }
    litenpu_drv_spin_unlock(&g_sess_pool_spin);
    return slot;
}

static void release_static_slot(uint8_t *used_arr, int32_t slot)
{
    if (slot < 0) {
        return;
    }
    litenpu_drv_spin_lock(&g_sess_pool_spin);
    used_arr[(uint32_t)slot] = 0u;
    litenpu_drv_spin_unlock(&g_sess_pool_spin);
}

static uint32_t sess_read_le32(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) |
           (((uint32_t)p[3]) << 24);
}

static size_t sess_align_up_size(size_t val, size_t align)
{
    return (val + (align - 1u)) & ~(align - 1u);
}

static size_t sess_pkg_expected_bytes(const litenpu_pkg_header_t *hdr)
{
    size_t layers_end;
    size_t w_end;
    size_t epi_end;
    size_t max_end;
    size_t base_aligned;
    size_t io_cnt;
    uint32_t max_u32_aligned;

    if (hdr == NULL || hdr->num_layers > 65536u) {
        return 0u;
    }
    layers_end = sizeof(litenpu_pkg_header_t) +
                 ((size_t)hdr->num_layers * sizeof(litenpu_layer_desc_t));

    max_u32_aligned = 0xFFFFFFFFu - LITENPU_ALIGN_BYTES;
    if (hdr->weights_offset > max_u32_aligned ||
        hdr->weights_bytes > (max_u32_aligned - hdr->weights_offset)) {
        return 0u;
    }
    if (hdr->epilogue_offset > max_u32_aligned ||
        hdr->epilogue_bytes > (max_u32_aligned - hdr->epilogue_offset)) {
        return 0u;
    }

    w_end   = (size_t)hdr->weights_offset  + (size_t)hdr->weights_bytes;
    epi_end = (size_t)hdr->epilogue_offset + (size_t)hdr->epilogue_bytes;

    max_end = layers_end;
    if (w_end > max_end) {
        max_end = w_end;
    }
    if (epi_end > max_end) {
        max_end = epi_end;
    }

    base_aligned = sess_align_up_size(max_end, (size_t)LITENPU_ALIGN_BYTES);
    io_cnt = (size_t)((uint8_t)hdr->reserved_u8);
    if (io_cnt > 127u) {
        return 0u;
    }
    return base_aligned + (io_cnt * sizeof(litenpu_pkg_io_binding_t));
}

static size_t sess_pkg_trailer_offset(const litenpu_pkg_header_t *hdr)
{
    size_t layers_end = sizeof(litenpu_pkg_header_t) +
                        ((size_t)hdr->num_layers * sizeof(litenpu_layer_desc_t));
    size_t w_end      = (size_t)hdr->weights_offset  + (size_t)hdr->weights_bytes;
    size_t epi_end    = (size_t)hdr->epilogue_offset + (size_t)hdr->epilogue_bytes;
    size_t max_end    = layers_end;

    if (w_end > max_end) {
        max_end = w_end;
    }
    if (epi_end > max_end) {
        max_end = epi_end;
    }
    return sess_align_up_size(max_end, (size_t)LITENPU_ALIGN_BYTES);
}

static uint32_t sess_dtype_bytes(uint8_t dtype)
{
    switch ((litenpu_dtype_t)dtype) {
    case LITENPU_DTYPE_INT8:
    case LITENPU_DTYPE_UINT8:
        return 1u;
    case LITENPU_DTYPE_INT16:
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        return 2u;
    case LITENPU_DTYPE_INT32:
    case LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

static void sess_lock_session(litenpu_session_t *sess)
{
    if (sess == NULL) {
        return;
    }
    if (sess->has_os_mtx && sess->dev != NULL && sess->dev->hooks.mutex_lock != NULL) {
        sess->dev->hooks.mutex_lock(sess->dev->hooks.user_ctx, sess->os_mtx);
    } else {
        litenpu_drv_spin_lock(&sess->spin);
    }
}

static void sess_unlock_session(litenpu_session_t *sess)
{
    if (sess == NULL) {
        return;
    }
    if (sess->has_os_mtx && sess->dev != NULL && sess->dev->hooks.mutex_unlock != NULL) {
        sess->dev->hooks.mutex_unlock(sess->dev->hooks.user_ctx, sess->os_mtx);
    } else {
        litenpu_drv_spin_unlock(&sess->spin);
    }
}

static void sess_io_info_from_binding(
    const litenpu_pkg_io_binding_t *b,
    litenpu_io_info_t              *out)
{
    uint32_t i;
    litenpu_drv_memzero(out, sizeof(*out));
    out->direction        = b->direction;
    out->dtype            = b->dtype;
    out->zp               = b->zp;
    out->ndim             = b->ndim;
    out->arena_offset     = b->arena_offset;
    out->byte_size        = b->byte_size;
    out->row_stride_bytes = b->row_stride_bytes;
    out->scale            = b->scale;
    for (i = 0u; i < 4u; ++i) {
        out->shape[i] = b->shape[i];
    }
    for (i = 0u; i < 24u; ++i) {
        out->name[i] = b->name[i];
    }
    out->name[24] = '\0';
}

/* Immutable Model API (`litenpu_model_t`) ------------------------------------------------------ */

void litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
#ifdef __linux__
    cfg->copy_pkg_blob    = true;
#else
    cfg->copy_pkg_blob    = false;
#endif
}

int litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out)
{
    litenpu_model_cfg_t eff_cfg;
    litenpu_pkg_header_t hdr;
    size_t expected_bytes;
    uint32_t calc_crc;
    uint32_t io_cnt;
    uint32_t n_in = 0u;
    uint32_t n_out = 0u;
    uint32_t i;
    size_t trailer_off;
    litenpu_model_t *m = NULL;
    int32_t slot = -1;

    if (dev == NULL || pkg_blob == NULL || model_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *model_out = NULL;

    if (pkg_bytes < sizeof(litenpu_pkg_header_t)) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_model_cfg_init_default(&eff_cfg);
        eff_cfg.copy_pkg_blob = (dev->hooks.host_alloc != NULL);
    }

    if (eff_cfg.copy_pkg_blob && dev->hooks.host_alloc == NULL) {
        return LITENPU_ERR_NO_MEM;
    }

    litenpu_drv_memcpy(&hdr, pkg_blob, sizeof(hdr));
    if (hdr.magic != LITENPU_PKG_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (hdr.abi_version != LITENPU_ABI_VERSION) {
        return LITENPU_ERR_BAD_ABI;
    }

    expected_bytes = sess_pkg_expected_bytes(&hdr);
    if (expected_bytes < sizeof(litenpu_pkg_header_t) || pkg_bytes < expected_bytes) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    calc_crc = sess_crc32(
        (const uint8_t *)pkg_blob + sizeof(litenpu_pkg_header_t),
        expected_bytes - sizeof(litenpu_pkg_header_t)
    );
    if (calc_crc != hdr.payload_crc32) {
        return LITENPU_ERR_CRC_MISMATCH;
    }

    io_cnt = (uint32_t)((uint8_t)hdr.reserved_u8);
    trailer_off = sess_pkg_trailer_offset(&hdr);
    if (io_cnt == 0u) {
        n_in  = 1u;
        n_out = 1u;
    } else {
        const uint8_t *base_p = (const uint8_t *)pkg_blob + trailer_off;
        for (i = 0u; i < io_cnt; ++i) {
            litenpu_pkg_io_binding_t b;
            litenpu_drv_memcpy(&b, base_p + ((size_t)i * sizeof(b)), sizeof(b));
            if (b.direction == LITENPU_IO_DIR_INPUT) {
                ++n_in;
            } else if (b.direction == LITENPU_IO_DIR_OUTPUT) {
                ++n_out;
            } else if (b.direction == LITENPU_IO_DIR_STATE_INOUT) {
                ++n_in;
                ++n_out;
            }
        }
        if (n_in == 0u || n_out == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }

    if (dev->hooks.host_alloc != NULL) {
        m = (litenpu_model_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_model),
            64u
        );
        if (m == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(m, sizeof(*m));
        m->owns_heap_struct = true;
        m->static_slot      = -1;
    } else {
        slot = claim_static_slot(g_static_model_used, LITENPU_SESSION_STATIC_MODELS);
        if (slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        m = &g_static_models[(uint32_t)slot];
        litenpu_drv_memzero(m, sizeof(*m));
        m->owns_heap_struct = false;
        m->static_slot      = slot;
    }

    m->dev = dev;
    m->cfg = eff_cfg;
    m->hdr = hdr;
    m->pkg_bytes = expected_bytes;
    m->num_inputs = n_in;
    m->num_outputs = n_out;

    if (eff_cfg.copy_pkg_blob) {
        m->owned_blob = (uint8_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            expected_bytes,
            (size_t)LITENPU_ALIGN_BYTES
        );
        if (m->owned_blob == NULL) {
            litenpu_model_destroy(m);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memcpy(m->owned_blob, pkg_blob, expected_bytes);
        m->pkg_blob = m->owned_blob;
    } else {
        m->pkg_blob = (const uint8_t *)pkg_blob;
    }

    if (n_in <= LITENPU_SESSION_MAX_STATIC_IO && n_out <= LITENPU_SESSION_MAX_STATIC_IO) {
        m->inputs  = m->static_inputs;
        m->outputs = m->static_outputs;
        m->io_heap_allocated = false;
    } else if (dev->hooks.host_alloc != NULL) {
        m->inputs = (litenpu_io_info_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)n_in * sizeof(litenpu_io_info_t),
            16u
        );
        m->outputs = (litenpu_io_info_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)n_out * sizeof(litenpu_io_info_t),
            16u
        );
        if (m->inputs == NULL || m->outputs == NULL) {
            m->io_heap_allocated = true;
            litenpu_model_destroy(m);
            return LITENPU_ERR_NO_MEM;
        }
        m->io_heap_allocated = true;
    } else {
        litenpu_model_destroy(m);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (io_cnt == 0u) {
        litenpu_io_info_t *in0 = &m->inputs[0];
        litenpu_io_info_t *out0 = &m->outputs[0];

        litenpu_drv_memzero(in0, sizeof(*in0));
        in0->direction        = LITENPU_IO_DIR_INPUT;
        in0->dtype            = hdr.input_dtype;
        in0->zp               = hdr.input_zp;
        in0->ndim             = 1u;
        in0->arena_offset     = hdr.input_offset;
        in0->byte_size        = hdr.input_bytes;
        in0->row_stride_bytes = hdr.input_bytes;
        in0->scale            = 1.0f;
        in0->shape[0]         = hdr.input_bytes;
        in0->shape[1]         = 1u;
        in0->shape[2]         = 1u;
        in0->shape[3]         = 1u;
        sess_copy_str(in0->name, sizeof(in0->name), "input");

        litenpu_drv_memzero(out0, sizeof(*out0));
        out0->direction        = LITENPU_IO_DIR_OUTPUT;
        out0->dtype            = hdr.output_dtype;
        out0->zp               = hdr.output_zp;
        out0->ndim             = 1u;
        out0->arena_offset     = hdr.output_offset;
        out0->byte_size        = hdr.output_bytes;
        out0->row_stride_bytes = hdr.output_bytes;
        out0->scale            = 1.0f;
        out0->shape[0]         = hdr.output_bytes;
        out0->shape[1]         = 1u;
        out0->shape[2]         = 1u;
        out0->shape[3]         = 1u;
        sess_copy_str(out0->name, sizeof(out0->name), "output");
    } else {
        const uint8_t *base_p = m->pkg_blob + trailer_off;
        uint32_t in_idx = 0u;
        uint32_t out_idx = 0u;
        for (i = 0u; i < io_cnt; ++i) {
            litenpu_pkg_io_binding_t b;
            litenpu_drv_memcpy(&b, base_p + ((size_t)i * sizeof(b)), sizeof(b));
            if (b.direction == LITENPU_IO_DIR_INPUT) {
                sess_io_info_from_binding(&b, &m->inputs[in_idx++]);
            } else if (b.direction == LITENPU_IO_DIR_OUTPUT) {
                sess_io_info_from_binding(&b, &m->outputs[out_idx++]);
            } else if (b.direction == LITENPU_IO_DIR_STATE_INOUT) {
                sess_io_info_from_binding(&b, &m->inputs[in_idx++]);
                sess_io_info_from_binding(&b, &m->outputs[out_idx++]);
            }
        }
    }

    *model_out = m;
    return LITENPU_OK;
}

void litenpu_model_destroy(litenpu_model_t *model)
{
    litenpu_device_t *dev;
    bool owns_heap;
    int32_t slot;

    if (model == NULL) {
        return;
    }
    dev = model->dev;
    owns_heap = model->owns_heap_struct;
    slot = model->static_slot;

    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (model->owned_blob != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, model->owned_blob);
        }
        if (model->io_heap_allocated) {
            if (model->inputs != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, model->inputs);
            }
            if (model->outputs != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, model->outputs);
            }
        }
    }

    litenpu_drv_memzero(model, sizeof(*model));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, model);
    } else if (slot >= 0) {
        release_static_slot(g_static_model_used, slot);
    }
}

uint32_t litenpu_model_num_inputs(const litenpu_model_t *model)
{
    return (model != NULL) ? model->num_inputs : 0u;
}

uint32_t litenpu_model_num_outputs(const litenpu_model_t *model)
{
    return (model != NULL) ? model->num_outputs : 0u;
}

int litenpu_model_get_input_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= model->num_inputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(info_out, &model->inputs[idx], sizeof(*info_out));
    return LITENPU_OK;
}

int litenpu_model_get_output_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out)
{
    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= model->num_outputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(info_out, &model->outputs[idx], sizeof(*info_out));
    return LITENPU_OK;
}

int litenpu_model_get_info(
    const litenpu_model_t *model,
    litenpu_model_info_t  *info_out)
{
    uint32_t onchip_kb;

    if (model == NULL || info_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    onchip_kb                     = (model->hdr.flags >> 16) & 0xFFFFu;
    info_out->num_layers          = model->hdr.num_layers;
    info_out->required_features   = model->hdr.flags & 0xFFFFu;
    info_out->total_arena_bytes   = (uint64_t)model->hdr.arena_bytes;
    info_out->onchip_arena_bytes  = (uint64_t)onchip_kb * 1024ULL;
    info_out->num_inputs          = model->num_inputs;
    info_out->num_outputs         = model->num_outputs;
    return LITENPU_OK;
}

int litenpu_model_get_header(
    const litenpu_model_t *model,
    litenpu_pkg_header_t  *hdr_out)
{
    if (model == NULL || hdr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memcpy(hdr_out, &model->hdr, sizeof(*hdr_out));
    return LITENPU_OK;
}

/* Session Lifecycle (`litenpu_session_t`) & Shape-Keyed Cache ---------------------------------- */

static void sess_clear_cache_entry(
    litenpu_device_t         *dev,
    sess_shape_cache_entry_t *e)
{
    if (e == NULL) {
        return;
    }
    if (e->ext_bo != NULL && dev != NULL) {
        (void)litenpu_bo_free(dev, e->ext_bo);
        e->ext_bo = NULL;
    }
    if (e->staging_host != NULL && !e->staging_is_static &&
        dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, e->staging_host);
    }
    litenpu_drv_memzero(e, sizeof(*e));
}

void litenpu_session_cfg_init_default(litenpu_session_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->override_runner_cfg = false;
    cfg->fallback_policy     = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core      = LITENPU_CORE_ANY;
    cfg->timeout_ms          = LITENPU_DEFAULT_WAIT_TIMEOUT_MS;
    cfg->enable_hw_baking    = true;
    cfg->thread_safe         = true;
    cfg->enable_shape_cache  = true;
}

int litenpu_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out)
{
    litenpu_session_cfg_t eff_cfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_device_t *dev;
    litenpu_session_t *s = NULL;
    int32_t slot = -1;
    uint32_t probe_core;
    int rc;

    if (model == NULL || sess_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *sess_out = NULL;

    dev = model->dev;
    if (dev == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_session_cfg_init_default(&eff_cfg);
    }

    litenpu_runner_cfg_init_default(&rcfg);
    if (eff_cfg.override_runner_cfg) {
        rcfg.fallback_policy  = eff_cfg.fallback_policy;
        rcfg.preferred_core   = eff_cfg.preferred_core;
        rcfg.timeout_ms       = eff_cfg.timeout_ms;
        rcfg.enable_hw_baking = eff_cfg.enable_hw_baking;
    } else {
        rcfg.fallback_policy  = model->cfg.fallback_policy;
        rcfg.preferred_core   = model->cfg.preferred_core;
        rcfg.timeout_ms       = model->cfg.timeout_ms;
        rcfg.enable_hw_baking = model->cfg.enable_hw_baking;
    }
    rcfg.static_arena_buf   = eff_cfg.static_arena_buf;
    rcfg.static_arena_bytes = eff_cfg.static_arena_bytes;
    rcfg.static_desc_buf    = eff_cfg.static_desc_buf;
    rcfg.static_desc_cap    = eff_cfg.static_desc_cap;
    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL) {
        rcfg.preferred_core = LITENPU_CORE_ANY;
    }

    if (dev->hooks.host_alloc != NULL) {
        s = (litenpu_session_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_session),
            64u
        );
        if (s == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(s, sizeof(*s));
        s->owns_heap_struct = true;
        s->static_slot      = -1;
    } else {
        slot = claim_static_slot(g_static_sess_used, LITENPU_SESSION_STATIC_SESSIONS);
        if (slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        s = &g_static_sessions[(uint32_t)slot];
        litenpu_drv_memzero(s, sizeof(*s));
        s->owns_heap_struct = false;
        s->static_slot      = slot;
    }

    s->model = model;
    s->dev   = dev;
    s->cfg   = eff_cfg;
    s->next_async_id = 1ULL;
    litenpu_drv_spin_init(&s->spin);

    if (dev->hooks.host_alloc != NULL) {
        s->async_slots = (sess_async_slot_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)LITENPU_SESSION_MAX_ASYNC_SLOTS * sizeof(sess_async_slot_t),
            64u
        );
        if (s->async_slots == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(s->async_slots,
                            (size_t)LITENPU_SESSION_MAX_ASYNC_SLOTS * sizeof(sess_async_slot_t));
        s->async_slot_cap   = LITENPU_SESSION_MAX_ASYNC_SLOTS;
        s->async_slots_heap = true;
    } else {
        s->async_slots      = s->static_async_slots;
        s->async_slot_cap   = LITENPU_SESSION_STATIC_ASYNC_SLOTS;
        s->async_slots_heap = false;
    }

    probe_core = (rcfg.preferred_core != LITENPU_CORE_ANY &&
                  rcfg.preferred_core < litenpu_get_num_cores(dev))
                     ? rcfg.preferred_core
                     : 0u;
    rc = litenpu_get_core_caps(dev, probe_core, &s->core_caps);
    if (rc != LITENPU_OK) {
        litenpu_session_destroy(s);
        return rc;
    }

    if (eff_cfg.thread_safe &&
        dev->hooks.mutex_init != NULL &&
        dev->hooks.mutex_lock != NULL &&
        dev->hooks.mutex_unlock != NULL &&
        dev->hooks.mutex_destroy != NULL) {
        rc = dev->hooks.mutex_init(dev->hooks.user_ctx, &s->os_mtx);
        if (rc != LITENPU_OK) {
            litenpu_session_destroy(s);
            return rc;
        }
        s->has_os_mtx = true;
    }

    rc = litenpu_runner_create(dev, model->pkg_blob, model->pkg_bytes, &rcfg, &s->runner);
    if (rc != LITENPU_OK) {
        litenpu_session_destroy(s);
        return rc;
    }

    if (model->num_inputs > LITENPU_SESSION_MAX_STATIC_IO ||
        model->num_outputs > LITENPU_SESSION_MAX_STATIC_IO) {
        uint32_t max_io = (model->num_inputs > model->num_outputs)
                              ? model->num_inputs
                              : model->num_outputs;
        if (dev->hooks.host_alloc == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        s->dyn_run_ins = (litenpu_runner_in_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)model->num_inputs * sizeof(litenpu_runner_in_t),
            16u
        );
        s->dyn_run_outs = (litenpu_runner_out_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            (size_t)model->num_outputs * sizeof(litenpu_runner_out_t),
            16u
        );
        if (s->dyn_run_ins == NULL || s->dyn_run_outs == NULL) {
            litenpu_session_destroy(s);
            return LITENPU_ERR_NO_MEM;
        }
        s->dyn_io_cap = max_io;
    }

    *sess_out = s;
    return LITENPU_OK;
}

static void sess_clear_async_slot(
    litenpu_device_t  *dev,
    sess_async_slot_t *slot)
{
    uint32_t i;
    if (slot == NULL) {
        return;
    }
    if (slot->in_subviews != NULL) {
        for (i = 0u; i < slot->num_in; ++i) {
            if (slot->in_subviews[i] != NULL && dev != NULL) {
                (void)litenpu_bo_free(dev, slot->in_subviews[i]);
                slot->in_subviews[i] = NULL;
            }
        }
        if (slot->in_subviews != slot->static_in_subviews &&
            dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, slot->in_subviews);
        }
    }
    if (slot->outs != NULL) {
        for (i = 0u; i < slot->num_out; ++i) {
            if (slot->outs[i].subview_bo != NULL && dev != NULL) {
                (void)litenpu_bo_free(dev, slot->outs[i].subview_bo);
                slot->outs[i].subview_bo = NULL;
            }
            if (slot->outs[i].staging_host != NULL && slot->outs[i].staging_owned &&
                dev != NULL && dev->hooks.host_free != NULL) {
                dev->hooks.host_free(dev->hooks.user_ctx, slot->outs[i].staging_host);
                slot->outs[i].staging_host = NULL;
            }
        }
        if (slot->outs != slot->static_outs &&
            dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, slot->outs);
        }
    }
    litenpu_drv_memzero(slot, sizeof(*slot));
}

void litenpu_session_destroy(litenpu_session_t *sess)
{
    litenpu_device_t *dev;
    bool owns_heap;
    int32_t slot;
    uint32_t i;

    if (sess == NULL) {
        return;
    }
    dev = sess->dev;
    owns_heap = sess->owns_heap_struct;
    slot = sess->static_slot;

    if (sess->async_slots != NULL) {
        for (i = 0u; i < sess->async_slot_cap; ++i) {
            sess_async_slot_t *as = &sess->async_slots[i];
            if (as->in_use && !as->is_sync_fallback && as->runner_req.active &&
                sess->runner != NULL) {
                (void)litenpu_runner_wait_async(sess->runner, &as->runner_req, NULL);
            }
            sess_clear_async_slot(dev, as);
        }
        if (sess->async_slots_heap && dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->async_slots);
        }
        sess->async_slots = NULL;
    }

    for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        sess_clear_cache_entry(dev, &sess->shape_cache[i]);
    }

    if (sess->runner != NULL) {
        litenpu_runner_destroy(sess->runner);
        sess->runner = NULL;
    }

    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (sess->dyn_run_ins != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->dyn_run_ins);
        }
        if (sess->dyn_run_outs != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, sess->dyn_run_outs);
        }
    }

    if (sess->has_os_mtx && dev != NULL && dev->hooks.mutex_destroy != NULL &&
        sess->os_mtx != NULL) {
        dev->hooks.mutex_destroy(dev->hooks.user_ctx, sess->os_mtx);
    }

    litenpu_drv_memzero(sess, sizeof(*sess));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, sess);
    } else if (slot >= 0) {
        release_static_slot(g_static_sess_used, slot);
    }
}

const char *litenpu_session_last_error(const litenpu_session_t *sess)
{
    if (sess == NULL) {
        return "NULL session";
    }
    return sess->last_error;
}

/* Strided Tensor Pack / Unpack & Shape-Keyed Cache Lookup -------------------------------------- */

static inline void *sess_view_host_ptr(const litenpu_tensor_view_t *view)
{
    if (view == NULL) {
        return NULL;
    }
    if (view->data != NULL) {
        return view->data;
    }
    if (view->bo != NULL && litenpu_bo_host_ptr(view->bo) != NULL) {
        if (sizeof(size_t) >= 8u || view->bo_offset <= (uint64_t)(~(size_t)0u)) {
            return (void *)((uint8_t *)litenpu_bo_host_ptr(view->bo) + (size_t)view->bo_offset);
        }
    }
    return NULL;
}

static int sess_analyze_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                        *is_contig_out,
    bool                        *needs_quant_out,
    uint32_t                    *elem_count_out,
    uint32_t                    *elem_bytes_out,
    const char                 **err_msg_out)
{
    uint32_t elem_bytes;
    uint32_t model_elem_bytes;
    uint64_t count = 1ULL;
    bool all_zero_strides = true;
    bool contig = true;
    int64_t expected_stride;
    uint32_t d;

    if (view == NULL || info == NULL) {
        *err_msg_out = "NULL tensor view or IO info";
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->bo != NULL) {
        if (view->bo->in_use == 0u || view->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            *err_msg_out = "Tensor view BO is invalid or ONCHIP";
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((view->bo_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
            *err_msg_out = "Tensor view bo_offset must be 64-byte aligned";
            return LITENPU_ERR_ALIGNMENT;
        }
    } else if (view->data == NULL) {
        *err_msg_out = "Tensor view data pointer is NULL";
        return LITENPU_ERR_NULL_PTR;
    }

    if (view->dtype == info->dtype) {
        *needs_quant_out = false;
    } else if (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
               (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
        *needs_quant_out = true;
    } else {
        *err_msg_out = "Incompatible tensor view dtype for model IO";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    elem_bytes = sess_dtype_bytes(view->dtype);
    if (elem_bytes == 0u) {
        if ((view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
             view->dtype == (uint8_t)LITENPU_DTYPE_UINT4) &&
            view->dtype == info->dtype) {
            /* Packed 4-bit nibble stream: require contiguous byte view matching info->byte_size */
            if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
                *err_msg_out = "Invalid tensor ndim";
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < view->ndim; ++d) {
                if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
                    *err_msg_out = "Invalid tensor shape dimension";
                    return LITENPU_ERR_INVALID_ARG;
                }
                count *= (uint64_t)view->shape[d];
                if (count > 0xFFFFFFFFULL) {
                    *err_msg_out = "Tensor element count overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                if (view->byte_strides[d] != 0) {
                    all_zero_strides = false;
                }
            }
            if (!all_zero_strides) {
                *err_msg_out = "Packed INT4/UINT4 views must use contiguous zero byte_strides";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (((count + 1ULL) >> 1) != (uint64_t)info->byte_size) {
                *err_msg_out = "Packed INT4/UINT4 tensor byte count mismatch";
                return LITENPU_ERR_BOUNDS;
            }
            if (view->bo != NULL) {
                uint64_t bo_sz = litenpu_bo_size(view->bo);
                if (view->bo_offset > bo_sz || (uint64_t)info->byte_size > (bo_sz - view->bo_offset)) {
                    *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
                    return LITENPU_ERR_BOUNDS;
                }
            }
            *is_contig_out  = true;
            *elem_count_out = (uint32_t)count;
            *elem_bytes_out = 1u;
            return LITENPU_OK;
        }
        *err_msg_out = "Unsupported tensor view dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    model_elem_bytes = sess_dtype_bytes(info->dtype);
    if (model_elem_bytes == 0u) {
        *err_msg_out = "Unsupported model IO dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        *err_msg_out = "Tensor ndim must be in 1..6";
        return LITENPU_ERR_INVALID_ARG;
    }

    for (d = 0u; d < view->ndim; ++d) {
        if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
            *err_msg_out = "Tensor shape dimension must be > 0";
            return LITENPU_ERR_INVALID_ARG;
        }
        count *= (uint64_t)view->shape[d];
        if (count > 0xFFFFFFFFULL) {
            *err_msg_out = "Tensor element count exceeds uint32";
            return LITENPU_ERR_BOUNDS;
        }
        if (view->byte_strides[d] != 0) {
            all_zero_strides = false;
        }
    }

    if ((count * (uint64_t)model_elem_bytes) != (uint64_t)info->byte_size) {
        *err_msg_out = "Tensor element count does not match model IO byte_size";
        return LITENPU_ERR_BOUNDS;
    }

    if (!all_zero_strides) {
        expected_stride = (int64_t)elem_bytes;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            if (view->byte_strides[ax] < 0) {
                *err_msg_out = "Negative tensor byte_strides are not supported";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (view->shape[ax] > 1 && view->byte_strides[ax] != expected_stride) {
                contig = false;
            }
            if (view->shape[ax] == 1 && view->byte_strides[ax] != 0 &&
                view->byte_strides[ax] != expected_stride) {
                /* Stride on size-1 dim is harmless; still allow contiguous if all >1 dims match */
            }
            expected_stride *= view->shape[ax];
        }
    }

    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint64_t req_b = (*needs_quant_out && view->data == NULL)
            ? (count * (uint64_t)elem_bytes)
            : (uint64_t)info->byte_size;
        if (view->bo_offset > bo_sz ||
            (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
            req_b > (bo_sz - view->bo_offset)) {
            *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
            return LITENPU_ERR_BOUNDS;
        }
    }
    if ((!contig || *needs_quant_out) && sess_view_host_ptr(view) == NULL) {
        *err_msg_out = "Staged/quantized tensor view requires host data pointer";
        return LITENPU_ERR_NULL_PTR;
    }

    *is_contig_out  = contig;
    *elem_count_out = (uint32_t)count;
    *elem_bytes_out = elem_bytes;
    return LITENPU_OK;
}

static bool sess_cache_key_matches(
    const sess_shape_cache_entry_t *e,
    uint8_t                         is_output,
    uint8_t                         io_idx,
    const litenpu_tensor_view_t    *view)
{
    uint32_t d;
    if (!e->valid || e->is_output != is_output || e->io_idx != io_idx ||
        e->dtype != view->dtype || e->ndim != view->ndim) {
        return false;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (e->shape[d] != view->shape[d] || e->byte_strides[d] != view->byte_strides[d]) {
            return false;
        }
    }
    return true;
}

static int sess_acquire_cache_entry(
    litenpu_session_t           *sess,
    uint8_t                      is_output,
    uint8_t                      io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    sess_shape_cache_entry_t   **entry_out)
{
    uint32_t i;
    int32_t hit = -1;
    int32_t free_idx = -1;
    uint32_t lru_idx = 0u;
    uint64_t lru_seq = 0xFFFFFFFFFFFFFFFFULL;
    bool is_contig = true;
    bool needs_quant = false;
    uint32_t elem_count = 0u;
    uint32_t elem_bytes = 0u;
    const char *err_msg = NULL;
    size_t need_staging = 0u;
    sess_shape_cache_entry_t *e;
    int rc;

    *entry_out = NULL;

    rc = sess_analyze_view(
        view, info, &is_contig, &needs_quant, &elem_count, &elem_bytes, &err_msg
    );
    if (rc != LITENPU_OK) {
        sess_set_error(sess, err_msg, rc);
        return rc;
    }

    if (sess->cfg.enable_shape_cache) {
        for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
            if (sess_cache_key_matches(&sess->shape_cache[i], is_output, io_idx, view)) {
                hit = (int32_t)i;
                break;
            }
            if (!sess->shape_cache[i].valid && free_idx < 0) {
                free_idx = (int32_t)i;
            }
            if (sess->shape_cache[i].valid && sess->shape_cache[i].last_used_seq < lru_seq) {
                lru_seq = sess->shape_cache[i].last_used_seq;
                lru_idx = i;
            }
        }
    }

    if (hit >= 0) {
        e = &sess->shape_cache[(uint32_t)hit];
        e->last_used_seq = ++sess->cache_use_seq;
        *entry_out = e;
        return LITENPU_OK;
    }

    if (!sess->cfg.enable_shape_cache) {
        /* When shape cache is disabled, reuse slot 0 cleanly */
        free_idx = 0;
        sess_clear_cache_entry(sess->dev, &sess->shape_cache[0]);
    } else if (free_idx < 0) {
        free_idx = (int32_t)lru_idx;
        sess_clear_cache_entry(sess->dev, &sess->shape_cache[lru_idx]);
    }

    e = &sess->shape_cache[(uint32_t)free_idx];
    litenpu_drv_memzero(e, sizeof(*e));
    e->valid         = true;
    e->is_output     = is_output;
    e->io_idx        = io_idx;
    e->dtype         = view->dtype;
    e->ndim          = view->ndim;
    e->is_contiguous = is_contig;
    e->needs_quant   = needs_quant;
    e->elem_count    = elem_count;
    e->elem_bytes    = elem_bytes;
    e->model_bytes   = info->byte_size;
    e->last_used_seq = ++sess->cache_use_seq;
    for (i = 0u; i < view->ndim; ++i) {
        e->shape[i]        = view->shape[i];
        e->byte_strides[i] = view->byte_strides[i];
    }

    if (!is_contig || needs_quant) {
        need_staging = sess_align_up_size((size_t)info->byte_size, (size_t)LITENPU_ALIGN_BYTES);
        if (needs_quant && !is_contig) {
            need_staging += (size_t)elem_count * sizeof(float);
        }
        if (need_staging > 0u) {
            if (sess->dev->hooks.host_alloc != NULL) {
                e->staging_host = sess->dev->hooks.host_alloc(
                    sess->dev->hooks.user_ctx,
                    need_staging,
                    (size_t)LITENPU_ALIGN_BYTES
                );
                if (e->staging_host == NULL) {
                    sess_clear_cache_entry(sess->dev, e);
                    sess_set_error(sess, "Failed to allocate aligned staging buffer", LITENPU_ERR_NO_MEM);
                    return LITENPU_ERR_NO_MEM;
                }
                e->staging_bytes     = need_staging;
                e->staging_is_static = false;
            } else if (sess->cfg.static_staging_buf != NULL &&
                       sess->cfg.static_staging_bytes >= need_staging &&
                       io_idx == 0u && !is_output) {
                e->staging_host      = sess->cfg.static_staging_buf;
                e->staging_bytes     = need_staging;
                e->staging_is_static = true;
            } else {
                sess_clear_cache_entry(sess->dev, e);
                sess_set_error(sess, "Staging buffer unavailable without host_alloc", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
        }
    }

    *entry_out = e;
    return LITENPU_OK;
}

static void sess_pack_strided(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_count,
    uint32_t                     elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t *dst = (uint8_t *)dst_contig;
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;
    uint32_t b;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            const uint8_t *s = src_base + (size_t)off;
            for (b = 0u; b < elem_bytes; ++b) {
                dst[b] = s[b];
            }
        }
        dst += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}

static void sess_unpack_strided(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src = (const uint8_t *)src_contig;
    uint8_t *dst_base = (uint8_t *)sess_view_host_ptr(view);
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;
    uint32_t b;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            uint8_t *dp = dst_base + (size_t)off;
            for (b = 0u; b < elem_bytes; ++b) {
                dp[b] = src[b];
            }
        }
        src += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}

static int sess_resolve_quant_params(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    float                       *scale_out,
    int32_t                     *zp_out)
{
    if (view->scale > 0.0f) {
        *scale_out = view->scale;
        *zp_out    = view->zero_point;
    } else {
        *scale_out = info->scale;
        *zp_out    = (info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)
                         ? (int32_t)((uint8_t)info->zp)
                         : (int32_t)info->zp;
    }
    if (!(*scale_out > 0.0f)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

static int sess_import_or_reuse_ext_bo(
    litenpu_session_t        *sess,
    sess_shape_cache_entry_t *e,
    litenpu_bo_partition_t    part,
    const void               *host_ptr,
    litenpu_dev_addr_t        phys_addr,
    uint32_t                  byte_size,
    litenpu_bo_t            **bo_out)
{
    int rc;
    if (e->ext_bo != NULL && e->ext_bo_phys == phys_addr && e->ext_bo_host == host_ptr) {
        *bo_out = e->ext_bo;
        return LITENPU_OK;
    }
    if (e->ext_bo != NULL) {
        (void)litenpu_bo_free(sess->dev, e->ext_bo);
        e->ext_bo      = NULL;
        e->ext_bo_phys = LITENPU_DEV_ADDR_INVALID;
        e->ext_bo_host = NULL;
    }
    rc = litenpu_bo_import_external(
        sess->dev,
        part,
        phys_addr,
        (void *)(uintptr_t)host_ptr,
        (uint64_t)byte_size,
        &e->ext_bo
    );
    if (rc != LITENPU_OK) {
        return rc;
    }
    e->ext_bo_phys = phys_addr;
    e->ext_bo_host = (void *)(uintptr_t)host_ptr;
    *bo_out = e->ext_bo;
    return LITENPU_OK;
}

static bool sess_is_zero_copy_eligible(
    const litenpu_core_caps_t   *caps,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    const sess_shape_cache_entry_t *e)
{
    return (caps->mem_is_device_local == 0u) &&
           (view->phys_addr != LITENPU_DEV_ADDR_INVALID) &&
           ((view->phys_addr & 15ULL) == 0ULL) &&
           e->is_contiguous &&
           !e->needs_quant &&
           (view->dtype == info->dtype);
}

static int sess_prepare_input_binding(
    litenpu_session_t           *sess,
    uint32_t                     io_idx,
    const litenpu_tensor_view_t *in_view,
    litenpu_runner_in_t         *run_in_out,
    litenpu_bo_t               **subview_bo_out)
{
    litenpu_io_info_t info;
    sess_shape_cache_entry_t *e = NULL;
    void *host_p;
    int rc;

    *subview_bo_out = NULL;
    rc = litenpu_runner_get_input_info(sess->runner, io_idx, &info);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "Failed to query runner input info", rc);
        return rc;
    }
    rc = sess_acquire_cache_entry(sess, 0u, (uint8_t)io_idx, in_view, &info, &e);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(in_view);
    if (in_view->bo != NULL && e->is_contiguous && !e->needs_quant) {
        if (in_view->bo_offset == 0ULL) {
            run_in_out->bo_opt = in_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                in_view->bo,
                in_view->bo_offset,
                (uint64_t)info.byte_size,
                subview_bo_out
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create input BO subview", rc);
                return rc;
            }
            run_in_out->bo_opt = *subview_bo_out;
        }
        run_in_out->data      = host_p;
        run_in_out->byte_size = info.byte_size;
        return LITENPU_OK;
    }

    if (in_view->bo == NULL &&
        sess_is_zero_copy_eligible(&sess->core_caps, in_view, &info, e)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            e,
            LITENPU_BO_INPUT,
            in_view->data,
            in_view->phys_addr,
            info.byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Zero-copy input BO import failed", rc);
            return rc;
        }
        run_in_out->data      = in_view->data;
        run_in_out->byte_size = info.byte_size;
        run_in_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (e->is_contiguous && !e->needs_quant) {
        run_in_out->data      = host_p;
        run_in_out->byte_size = info.byte_size;
        run_in_out->bo_opt    = NULL;
        return LITENPU_OK;
    }

    if (e->needs_quant) {
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;
        const float *f32_src;

        rc = sess_resolve_quant_params(in_view, &info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
            return rc;
        }
        if (e->is_contiguous) {
            f32_src = (const float *)host_p;
        } else {
            size_t q_aligned = sess_align_up_size((size_t)info.byte_size, (size_t)LITENPU_ALIGN_BYTES);
            void *f32_tmp = (uint8_t *)e->staging_host + q_aligned;
            sess_pack_strided(in_view, f32_tmp, e->elem_count, (uint32_t)sizeof(float));
            f32_src = (const float *)f32_tmp;
        }
        rc = litenpu_cpu_quantize_f32(
            f32_src,
            e->staging_host,
            (size_t)e->elem_count,
            eff_scale,
            eff_zp,
            (litenpu_dtype_t)info.dtype
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Input FP32 quantization failed", rc);
            return rc;
        }
    } else {
        sess_pack_strided(in_view, e->staging_host, e->elem_count, e->elem_bytes);
    }

    run_in_out->data      = e->staging_host;
    run_in_out->byte_size = info.byte_size;
    run_in_out->bo_opt    = NULL;
    return LITENPU_OK;
}

static int sess_prepare_output_binding(
    litenpu_session_t         *sess,
    uint32_t                   io_idx,
    litenpu_tensor_view_t     *out_view,
    void                      *override_staging,
    litenpu_runner_out_t      *run_out_out,
    litenpu_bo_t             **subview_bo_out,
    sess_shape_cache_entry_t **entry_out)
{
    litenpu_io_info_t info;
    sess_shape_cache_entry_t *e = NULL;
    void *host_p;
    int rc;

    *subview_bo_out = NULL;
    *entry_out      = NULL;

    rc = litenpu_runner_get_output_info(sess->runner, io_idx, &info);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "Failed to query runner output info", rc);
        return rc;
    }
    rc = sess_acquire_cache_entry(sess, 1u, (uint8_t)io_idx, out_view, &info, &e);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *entry_out = e;

    host_p = sess_view_host_ptr(out_view);
    if (out_view->bo != NULL && e->is_contiguous && !e->needs_quant) {
        if (out_view->bo_offset == 0ULL) {
            run_out_out->bo_opt = out_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                out_view->bo,
                out_view->bo_offset,
                (uint64_t)info.byte_size,
                subview_bo_out
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create output BO subview", rc);
                return rc;
            }
            run_out_out->bo_opt = *subview_bo_out;
        }
        run_out_out->data      = host_p;
        run_out_out->byte_size = info.byte_size;
        return LITENPU_OK;
    }

    if (out_view->bo == NULL &&
        sess_is_zero_copy_eligible(&sess->core_caps, out_view, &info, e)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            e,
            LITENPU_BO_OUTPUT,
            out_view->data,
            out_view->phys_addr,
            info.byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Zero-copy output BO import failed", rc);
            return rc;
        }
        run_out_out->data      = out_view->data;
        run_out_out->byte_size = info.byte_size;
        run_out_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (e->is_contiguous && !e->needs_quant) {
        run_out_out->data      = host_p;
        run_out_out->byte_size = info.byte_size;
        run_out_out->bo_opt    = NULL;
    } else {
        run_out_out->data      = (override_staging != NULL) ? override_staging : e->staging_host;
        run_out_out->byte_size = info.byte_size;
        run_out_out->bo_opt    = NULL;
    }
    return LITENPU_OK;
}

static int sess_unpack_output_view(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    const void            *staging_host,
    bool                   is_contig,
    bool                   needs_quant,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int rc;
    if (is_contig && !needs_quant) {
        return LITENPU_OK;
    }
    if (needs_quant) {
        litenpu_io_info_t info;
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;
        float *f32_dst;

        rc = litenpu_runner_get_output_info(sess->runner, io_idx, &info);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Failed to query output info for dequantize", rc);
            return rc;
        }
        rc = sess_resolve_quant_params(out_view, &info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 output", rc);
            return rc;
        }
        if (is_contig) {
            f32_dst = (float *)sess_view_host_ptr(out_view);
        } else {
            size_t q_aligned = sess_align_up_size((size_t)info.byte_size, (size_t)LITENPU_ALIGN_BYTES);
            f32_dst = (float *)((uint8_t *)(uintptr_t)staging_host + q_aligned);
        }
        rc = litenpu_cpu_dequantize_f32(
            staging_host,
            f32_dst,
            (size_t)elem_count,
            eff_scale,
            eff_zp,
            (litenpu_dtype_t)info.dtype
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Output FP32 dequantization failed", rc);
            return rc;
        }
        if (!is_contig) {
            sess_unpack_strided(f32_dst, out_view, elem_count, (uint32_t)sizeof(float));
        }
    } else {
        sess_unpack_strided(staging_host, out_view, elem_count, elem_bytes);
    }
    return LITENPU_OK;
}

static int sess_run_locked(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
    sess_shape_cache_entry_t *out_entries[LITENPU_SESSION_MAX_STATIC_IO];
    sess_shape_cache_entry_t **out_entries_ptr = out_entries;
    litenpu_bo_t *in_subs_static[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_bo_t *out_subs_static[LITENPU_SESSION_MAX_STATIC_IO];
    litenpu_bo_t **in_subs  = in_subs_static;
    litenpu_bo_t **out_subs = out_subs_static;
    uint32_t i;
    int rc = LITENPU_OK;

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    litenpu_drv_memzero(in_subs_static, sizeof(in_subs_static));
    litenpu_drv_memzero(out_subs_static, sizeof(out_subs_static));

    if (num_in > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            sess_set_error(sess, "Too many inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_subs = (litenpu_bo_t **)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_in * sizeof(litenpu_bo_t *),
            16u
        );
        if (in_subs == NULL) {
            sess_set_error(sess, "Failed to allocate input subview list", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(in_subs, (size_t)num_in * sizeof(litenpu_bo_t *));
    }

    if (num_out > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            if (in_subs != in_subs_static && sess->dev->hooks.host_free != NULL) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_subs);
            }
            sess_set_error(sess, "Too many outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        out_entries_ptr = (sess_shape_cache_entry_t **)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(sess_shape_cache_entry_t *),
            16u
        );
        out_subs = (litenpu_bo_t **)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(litenpu_bo_t *),
            16u
        );
        if (out_entries_ptr == NULL || out_subs == NULL) {
            if (out_entries_ptr != NULL) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_entries_ptr);
            }
            if (out_subs != NULL && out_subs != out_subs_static) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_subs);
            }
            if (in_subs != in_subs_static) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_subs);
            }
            sess_set_error(sess, "Failed to allocate output tracking lists", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(out_subs, (size_t)num_out * sizeof(litenpu_bo_t *));
    }

    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(sess, i, &inputs[i], &run_ins[i], &in_subs[i]);
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], NULL, &run_outs[i], &out_subs[i], &out_entries_ptr[i]);
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    rc = litenpu_runner_run_multi(sess->runner, run_ins, num_in, run_outs, num_out, stats_out);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "litenpu_runner_run_multi failed", rc);
        goto done;
    }

    for (i = 0u; i < num_out; ++i) {
        sess_shape_cache_entry_t *e = out_entries_ptr[i];
        rc = sess_unpack_output_view(
            sess, i, &outputs[i], e->staging_host,
            e->is_contiguous, e->needs_quant, e->elem_count, e->elem_bytes
        );
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    sess->last_error[0] = '\0';

done:
    for (i = 0u; i < num_in; ++i) {
        if (in_subs[i] != NULL) {
            (void)litenpu_bo_free(sess->dev, in_subs[i]);
        }
    }
    for (i = 0u; i < num_out; ++i) {
        if (out_subs[i] != NULL) {
            (void)litenpu_bo_free(sess->dev, out_subs[i]);
        }
    }
    if (in_subs != in_subs_static && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_subs);
    }
    if (out_subs != out_subs_static && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_subs);
    }
    if (out_entries_ptr != out_entries && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_entries_ptr);
    }
    return rc;
}

/* Session Inference Execution (`litenpu_session_run` & Async / Batch APIs) --------------------- */

int litenpu_session_run(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    int rc;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }

    sess_lock_session(sess);
    rc = sess_run_locked(sess, inputs, num_in, outputs, num_out, stats_out);
    sess_unlock_session(sess);
    return rc;
}

static sess_async_slot_t *sess_find_async_slot_locked(
    litenpu_session_t *sess,
    uint64_t           handle_id)
{
    uint32_t i;
    if (sess->async_slots == NULL || handle_id == 0ULL) {
        return NULL;
    }
    for (i = 0u; i < sess->async_slot_cap; ++i) {
        if (sess->async_slots[i].in_use && sess->async_slots[i].handle_id == handle_id) {
            return &sess->async_slots[i];
        }
    }
    return NULL;
}

static bool sess_staging_ptr_busy_locked(
    const litenpu_session_t *sess,
    const void              *ptr)
{
    uint32_t s, i;
    if (ptr == NULL || sess->async_slots == NULL) {
        return false;
    }
    for (s = 0u; s < sess->async_slot_cap; ++s) {
        const sess_async_slot_t *as = &sess->async_slots[s];
        if (!as->in_use || as->outs == NULL) {
            continue;
        }
        for (i = 0u; i < as->num_out; ++i) {
            if (as->outs[i].staging_host == ptr) {
                return true;
            }
        }
    }
    return false;
}

static int sess_run_async_impl(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    uint32_t                     flags,
    bool                         prepare_only,
    litenpu_async_handle_t      *handle_out,
    sess_async_slot_t          **slot_out)
{
    sess_async_slot_t *slot = NULL;
    litenpu_runner_in_t *run_ins;
    litenpu_runner_out_t *run_outs;
    uint32_t i;
    uint32_t slot_idx;
    int rc;

    if (sess == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));

    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        return LITENPU_ERR_NULL_PTR;
    }

    sess_lock_session(sess);

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        sess_unlock_session(sess);
        return LITENPU_ERR_INVALID_ARG;
    }

    for (i = 0u; i < sess->async_slot_cap; ++i) {
        if (!sess->async_slots[i].in_use) {
            slot = &sess->async_slots[i];
            break;
        }
    }
    if (slot == NULL) {
        sess_set_error(sess, "Session async slot limit reached", LITENPU_ERR_BUSY);
        sess_unlock_session(sess);
        return LITENPU_ERR_BUSY;
    }

    litenpu_drv_memzero(slot, sizeof(*slot));
    slot->in_use    = true;
    slot->handle_id = sess->next_async_id++;
    if (sess->next_async_id == 0ULL) {
        sess->next_async_id = 1ULL;
    }

    if (!litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        slot->is_sync_fallback = true;
        slot->saved_rc = sess_run_locked(sess, inputs, num_in, outputs, num_out, &slot->saved_stats);
        handle_out->handle_id = slot->handle_id;
        sess_unlock_session(sess);
        return LITENPU_OK;
    }

    if (num_in <= LITENPU_SESSION_MAX_STATIC_IO) {
        slot->in_subviews = slot->static_in_subviews;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        slot->in_subviews = (litenpu_bo_t **)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_in * sizeof(litenpu_bo_t *),
            16u
        );
        if (slot->in_subviews == NULL) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Failed to allocate async input subview list", LITENPU_ERR_NO_MEM);
            sess_unlock_session(sess);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(slot->in_subviews, (size_t)num_in * sizeof(litenpu_bo_t *));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        sess_unlock_session(sess);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_in = num_in;

    if (num_out <= LITENPU_SESSION_MAX_STATIC_IO) {
        slot->outs = slot->static_outs;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        slot->outs = (sess_async_out_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(sess_async_out_t),
            16u
        );
        if (slot->outs == NULL) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Failed to allocate async output tracking list", LITENPU_ERR_NO_MEM);
            sess_unlock_session(sess);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(slot->outs, (size_t)num_out * sizeof(sess_async_out_t));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        sess_unlock_session(sess);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_out = num_out;

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(sess, i, &inputs[i], &run_ins[i], &slot->in_subviews[i]);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            sess_unlock_session(sess);
            return rc;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        litenpu_io_info_t info;
        sess_shape_cache_entry_t *e = NULL;
        void *ovr_staging = NULL;

        rc = litenpu_runner_get_output_info(sess->runner, i, &info);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Failed to query runner output info", rc);
            sess_unlock_session(sess);
            return rc;
        }
        rc = sess_acquire_cache_entry(sess, 1u, (uint8_t)i, &outputs[i], &info, &e);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            sess_unlock_session(sess);
            return rc;
        }

        slot->outs[i].view          = outputs[i];
        slot->outs[i].is_contiguous = e->is_contiguous;
        slot->outs[i].needs_quant   = e->needs_quant;
        slot->outs[i].elem_count    = e->elem_count;
        slot->outs[i].elem_bytes    = e->elem_bytes;

        if (!e->is_contiguous || e->needs_quant) {
            if (sess->dev->hooks.host_alloc != NULL && e->staging_bytes > 0u) {
                ovr_staging = sess->dev->hooks.host_alloc(
                    sess->dev->hooks.user_ctx,
                    e->staging_bytes,
                    (size_t)LITENPU_ALIGN_BYTES
                );
                if (ovr_staging == NULL) {
                    sess_clear_async_slot(sess->dev, slot);
                    sess_set_error(sess, "Failed to allocate async staging buffer", LITENPU_ERR_NO_MEM);
                    sess_unlock_session(sess);
                    return LITENPU_ERR_NO_MEM;
                }
                slot->outs[i].staging_host  = ovr_staging;
                slot->outs[i].staging_bytes = e->staging_bytes;
                slot->outs[i].staging_owned = true;
            } else {
                if (sess_staging_ptr_busy_locked(sess, e->staging_host)) {
                    sess_clear_async_slot(sess->dev, slot);
                    sess_set_error(sess, "Static async staging buffer is busy", LITENPU_ERR_BUSY);
                    sess_unlock_session(sess);
                    return LITENPU_ERR_BUSY;
                }
                slot->outs[i].staging_host  = e->staging_host;
                slot->outs[i].staging_bytes = e->staging_bytes;
                slot->outs[i].staging_owned = false;
                ovr_staging                 = e->staging_host;
            }
        }

        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], ovr_staging, &run_outs[i], &slot->outs[i].subview_bo, &e);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            sess_unlock_session(sess);
            return rc;
        }
    }

    {
        uint32_t nslots = litenpu_runner_num_arena_slots(sess->runner);
        if (nslots == 0u) {
            nslots = 1u;
        }
        slot_idx = sess->async_rr_cursor % nslots;
        sess->async_rr_cursor += 1u;
    }

    if (prepare_only) {
        rc = litenpu_runner_prepare_async(
            sess->runner,
            slot_idx,
            run_ins,
            num_in,
            run_outs,
            num_out,
            flags,
            &slot->runner_req
        );
    } else {
        rc = litenpu_runner_submit_async(
            sess->runner,
            slot_idx,
            run_ins,
            num_in,
            run_outs,
            num_out,
            flags,
            &slot->runner_req
        );
    }
    if (rc != LITENPU_OK) {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, prepare_only ? "litenpu_runner_prepare_async failed" : "litenpu_runner_submit_async failed", rc);
        sess_unlock_session(sess);
        return rc;
    }

    handle_out->handle_id = slot->handle_id;
    if (slot_out != NULL) {
        *slot_out = slot;
    }
    sess_unlock_session(sess);
    return LITENPU_OK;
}

int litenpu_session_run_async(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out)
{
    return sess_run_async_impl(sess, inputs, num_in, outputs, num_out, 0u, false, handle_out, NULL);
}

int litenpu_session_poll(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle)
{
    sess_async_slot_t *slot;
    int rc;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (slot->is_sync_fallback) {
        rc = (slot->saved_rc == LITENPU_OK) ? LITENPU_POLL_DONE : slot->saved_rc;
        sess_unlock_session(sess);
        return rc;
    }
    rc = litenpu_runner_poll_async(sess->runner, &slot->runner_req);
    sess_unlock_session(sess);
    return rc;
}

int litenpu_session_wait(
    litenpu_session_t      *sess,
    litenpu_async_handle_t  handle,
    uint32_t                timeout_ms,
    litenpu_run_stats_t    *stats_out)
{
    sess_async_slot_t     *slot;
    litenpu_runner_async_t req_copy;
    litenpu_run_stats_t    local_stats;
    uint32_t               i;
    int                    rc = LITENPU_OK;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(&local_stats, sizeof(local_stats));

    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_set_error(sess, "Async handle not found", LITENPU_ERR_JOB_NOT_FOUND);
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    if (slot->waiting) {
        sess_set_error(sess, "Async handle already being waited", LITENPU_ERR_BUSY);
        sess_unlock_session(sess);
        return LITENPU_ERR_BUSY;
    }
    if (slot->is_sync_fallback) {
        rc = slot->saved_rc;
        if (stats_out != NULL) {
            litenpu_drv_memcpy(stats_out, &slot->saved_stats, sizeof(local_stats));
        }
        sess_clear_async_slot(sess->dev, slot);
        if (rc == LITENPU_OK) {
            sess->last_error[0] = '\0';
        }
        sess_unlock_session(sess);
        return rc;
    }

    slot->waiting = true;
    req_copy      = slot->runner_req;
    sess_unlock_session(sess);

    if (timeout_ms > 0u && sess->dev->ops->now_us != NULL) {
        uint64_t t0 = sess->dev->ops->now_us(sess->dev->bctx);
        uint64_t t_lim = (uint64_t)timeout_ms * 1000ULL;
        int prc;
        for (;;) {
            prc = litenpu_runner_poll_async(sess->runner, &req_copy);
            if (prc != LITENPU_POLL_PENDING) {
                break;
            }
            {
                uint64_t cur = sess->dev->ops->now_us(sess->dev->bctx);
                if (cur >= t0 && (cur - t0) >= t_lim) {
                    int wrc = litenpu_wait(sess->dev, req_copy.fence, 1u);
                    if (wrc == LITENPU_ERR_HAL_TIMEOUT) {
                        int post_p = litenpu_runner_poll_async(sess->runner, &req_copy);
                        sess_lock_session(sess);
                        slot = sess_find_async_slot_locked(sess, handle.handle_id);
                        if (slot != NULL) {
                            if (post_p < 0) {
                                sess_clear_async_slot(sess->dev, slot);
                            } else {
                                slot->waiting = false;
                            }
                        }
                        sess_set_error(sess, "Async wait timed out", LITENPU_ERR_HAL_TIMEOUT);
                        sess_unlock_session(sess);
                        return LITENPU_ERR_HAL_TIMEOUT;
                    }
                    break;
                }
            }
        }
    }

    rc = litenpu_runner_wait_async(sess->runner, &req_copy, &local_stats);

    sess_lock_session(sess);
    slot = sess_find_async_slot_locked(sess, handle.handle_id);
    if (slot == NULL) {
        sess_unlock_session(sess);
        return LITENPU_ERR_JOB_NOT_FOUND;
    }
    slot->runner_req = req_copy;

    if (rc != LITENPU_OK) {
        sess_set_error(sess, "litenpu_runner_wait_async failed", rc);
        sess_clear_async_slot(sess->dev, slot);
        sess_unlock_session(sess);
        return rc;
    }

    for (i = 0u; i < slot->num_out; ++i) {
        rc = sess_unpack_output_view(
            sess,
            i,
            &slot->outs[i].view,
            slot->outs[i].staging_host,
            slot->outs[i].is_contiguous,
            slot->outs[i].needs_quant,
            slot->outs[i].elem_count,
            slot->outs[i].elem_bytes
        );
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            sess_unlock_session(sess);
            return rc;
        }
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &local_stats, sizeof(local_stats));
    }
    sess->last_error[0] = '\0';
    sess_clear_async_slot(sess->dev, slot);
    sess_unlock_session(sess);
    return LITENPU_OK;
}

int litenpu_session_run_batch(
    litenpu_session_t          *sess,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out)
{
    litenpu_async_handle_t handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
    litenpu_run_stats_t    agg;
    uint64_t               t0;
    uint64_t               t1;
    uint32_t               W;
    uint32_t               k;
    uint32_t               in_flight = 0u;
    uint32_t               head      = 0u;
    uint32_t               tail      = 0u;
    uint32_t                            run_flags;
    const litenpu_kernel_backend_ops_t *kops;
    int                                 rc = LITENPU_OK;

    if (sess == NULL || items == NULL) {
        if (sess != NULL) {
            sess_set_error(sess, "NULL argument in litenpu_session_run_batch", LITENPU_ERR_NULL_PTR);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u ||
        (flags & ~(LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                   LITENPU_BATCH_FLAG_SPREAD |
                   LITENPU_BATCH_FLAG_GROUP_WAIT)) != 0u) {
        sess_set_error(sess, "Invalid num_items or flags in litenpu_session_run_batch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    run_flags = flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO;

    litenpu_drv_memzero(handles, sizeof(handles));
    litenpu_drv_memzero(&agg, sizeof(agg));
    t0 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : 0ULL;

    if (litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        W = litenpu_runner_num_arena_slots(sess->runner);
        if (W == 0u) {
            W = 1u;
        }
        if (W > sess->async_slot_cap) {
            W = sess->async_slot_cap;
        }
        if (W > LITENPU_SESSION_MAX_ASYNC_SLOTS) {
            W = LITENPU_SESSION_MAX_ASYNC_SLOTS;
        }
        if (W > num_items) {
            W = num_items;
        }
    } else {
        W = 1u;
    }

    kops = litenpu_get_kernel_backend_ops(sess->dev->ops);
    if (kops != NULL &&
        kops->submit_batch_ext != NULL &&
        kops->wait_fence_ext != NULL &&
        litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        uint32_t offset = 0u;
        while (offset < num_items) {
            uint32_t chunk = num_items - offset;
            sess_async_slot_t *batch_slots[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            uint32_t graph_handles[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            const void *bt_ptrs[LITENPU_SESSION_MAX_ASYNC_SLOTS];
            litenpu_fence_t group_fence;
            uint64_t batch_hw  = 0ULL;
            uint64_t batch_stl = 0ULL;
            uint32_t eff_tmo   = (sess->cfg.timeout_ms != 0u) ? sess->cfg.timeout_ms : sess->dev->default_timeout_ms;
            uint32_t c;
            uint32_t prepared = 0u;

            if (chunk > W) {
                chunk = W;
            }
            litenpu_drv_memzero(batch_slots, sizeof(batch_slots));
            litenpu_drv_memzero(graph_handles, sizeof(graph_handles));
            litenpu_drv_memzero(&group_fence, sizeof(group_fence));

            for (c = 0u; c < chunk; ++c) {
                const litenpu_batch_item_t *it = &items[offset + c];
                rc = sess_run_async_impl(
                    sess, it->inputs, it->num_in, it->outputs, it->num_out,
                    run_flags, true, &handles[c], &batch_slots[c]);
                if (rc != LITENPU_OK) {
                    break;
                }
                rc = litenpu_sched_ensure_kernel_graph(
                    sess->dev, batch_slots[c]->runner_req.prepared_graph, &graph_handles[c]);
                if (rc != LITENPU_OK) {
                    break;
                }
                bt_ptrs[c] = (const void *)&batch_slots[c]->runner_req.prepared_bindings;
                prepared += 1u;
            }
            if (rc != LITENPU_OK) {
                sess_lock_session(sess);
                for (c = 0u; c < chunk; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_unlock_session(sess);
                return rc;
            }

            rc = kops->submit_batch_ext(
                sess->dev->bctx, graph_handles, bt_ptrs, prepared, flags, &group_fence);
            if (rc != LITENPU_OK) {
                sess_lock_session(sess);
                for (c = 0u; c < prepared; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_unlock_session(sess);
                sess_set_error(sess, "submit_batch_ext failed", rc);
                return rc;
            }

            rc = kops->wait_fence_ext(
                sess->dev->bctx, &group_fence, eff_tmo, &batch_hw, &batch_stl);
            if (rc != LITENPU_OK) {
                sess_lock_session(sess);
                for (c = 0u; c < prepared; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_unlock_session(sess);
                sess_set_error(sess, "wait_fence_ext failed", rc);
                return rc;
            }

            agg.hw_cycles    += batch_hw;
            agg.stall_cycles += batch_stl;

            sess_lock_session(sess);
            for (c = 0u; c < prepared; ++c) {
                sess_async_slot_t *sl = batch_slots[c];
                litenpu_run_stats_t fstats;
                uint32_t oi;
                int frc;

                litenpu_drv_memzero(&fstats, sizeof(fstats));
                frc = litenpu_runner_finish_async(sess->runner, &sl->runner_req, 0ULL, 0ULL, &fstats);
                if (frc == LITENPU_OK) {
                    for (oi = 0u; oi < sl->num_out; ++oi) {
                        frc = sess_unpack_output_view(
                            sess, oi, &sl->outs[oi].view, sl->outs[oi].staging_host,
                            sl->outs[oi].is_contiguous, sl->outs[oi].needs_quant,
                            sl->outs[oi].elem_count, sl->outs[oi].elem_bytes);
                        if (frc != LITENPU_OK) {
                            break;
                        }
                    }
                }
                sess_clear_async_slot(sess->dev, sl);
                if (frc != LITENPU_OK && rc == LITENPU_OK) {
                    rc = frc;
                }
                if (frc == LITENPU_OK) {
                    agg.logical_ops        += fstats.logical_ops;
                    agg.padded_ops         += fstats.padded_ops;
                    agg.total_layers        = fstats.total_layers;
                    agg.hw_layers           = fstats.hw_layers;
                    agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
                }
            }
            sess_unlock_session(sess);
            if (rc != LITENPU_OK) {
                return rc;
            }
            offset += prepared;
        }
    } else {
        for (k = 0u; k < num_items; ++k) {
            if (in_flight == W) {
                litenpu_run_stats_t fstats;
                litenpu_drv_memzero(&fstats, sizeof(fstats));
                rc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto drain;
                }
                agg.hw_cycles          += fstats.hw_cycles;
                agg.stall_cycles       += fstats.stall_cycles;
                agg.logical_ops        += fstats.logical_ops;
                agg.padded_ops         += fstats.padded_ops;
                agg.total_layers        = fstats.total_layers;
                agg.hw_layers           = fstats.hw_layers;
                agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
            }

            rc = sess_run_async_impl(
                sess,
                items[k].inputs,
                items[k].num_in,
                items[k].outputs,
                items[k].num_out,
                run_flags,
                false,
                &handles[tail],
                NULL
            );
            if (rc != LITENPU_OK) {
                goto drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }

    drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fstats;
            int wrc;
            litenpu_drv_memzero(&fstats, sizeof(fstats));
            wrc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                agg.hw_cycles          += fstats.hw_cycles;
                agg.stall_cycles       += fstats.stall_cycles;
                agg.logical_ops        += fstats.logical_ops;
                agg.padded_ops         += fstats.padded_ops;
                agg.total_layers        = fstats.total_layers;
                agg.hw_layers           = fstats.hw_layers;
                agg.cpu_fallback_layers = fstats.cpu_fallback_layers;
            }
        }

        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    t1 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : t0;
    agg.elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg.elapsed_us > 0ULL && agg.logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg.logical_ops, agg.elapsed_us * 10ULL);
        agg.gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }
    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &agg, sizeof(agg));
    }
    return LITENPU_OK;
}

/* Baremetal Batch Convenience API -------------------------------------------------------------- */

static litenpu_bo_t *sess_find_bo_by_host_ptr(
    litenpu_device_t *dev,
    const void       *ptr,
    uint64_t          need_bytes)
{
    litenpu_bo_t *found = NULL;
    uint32_t i;

    if (dev == NULL || ptr == NULL) {
        return NULL;
    }

    litenpu_dev_lock(dev);
    if (dev->bo_chunks != NULL) {
        litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL && found == NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->host_ptr == ptr &&
                    bo->size_bytes >= need_bytes) {
                    found = bo;
                    break;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u &&
                bo->space_id != (uint8_t)LITENPU_SPACE_ONCHIP &&
                bo->host_ptr == ptr &&
                bo->size_bytes >= need_bytes) {
                found = bo;
                break;
            }
        }
    }
    litenpu_dev_unlock(dev);
    return found;
}

int litenpu_bm_model_run_batch(
    litenpu_session_t   *sess,
    const void          *batch_in,
    uint32_t             batch_size,
    uint32_t             sample_in_bytes,
    void                *batch_out,
    uint32_t             sample_out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_run_stats_t agg;
    litenpu_bo_t       *in_bo;
    litenpu_bo_t       *out_bo;
    uint64_t            t0;
    uint64_t            t1;
    uint32_t            b;
    int                 rc = LITENPU_OK;

    if (sess == NULL || batch_in == NULL || batch_out == NULL) {
        if (sess != NULL) {
            sess_set_error(sess, "NULL argument in litenpu_bm_model_run_batch", LITENPU_ERR_NULL_PTR);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (batch_size == 0u || sample_in_bytes == 0u || sample_out_bytes == 0u) {
        sess_set_error(sess, "Zero batch_size or sample byte size", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sess->model->num_inputs != 1u || sess->model->num_outputs != 1u) {
        sess_set_error(sess, "litenpu_bm_model_run_batch requires 1-IO model", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(&agg, sizeof(agg));
    sess_lock_session(sess);

    in_bo  = sess_find_bo_by_host_ptr(sess->dev, batch_in, (uint64_t)batch_size * (uint64_t)sample_in_bytes);
    out_bo = sess_find_bo_by_host_ptr(sess->dev, batch_out, (uint64_t)batch_size * (uint64_t)sample_out_bytes);
    if (in_bo != NULL && out_bo != NULL) {
        rc = litenpu_runner_run_batch_bo(
            sess->runner,
            in_bo,
            sample_in_bytes,
            out_bo,
            sample_out_bytes,
            batch_size,
            0u,
            stats_out
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Batch BO inference failed", rc);
        } else {
            sess->last_error[0] = '\0';
        }
        sess_unlock_session(sess);
        return rc;
    }

    t0 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : 0ULL;

    if (litenpu_runner_is_pure_hw_single_seg(sess->runner)) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        uint32_t               nslots = litenpu_runner_num_arena_slots(sess->runner);
        uint32_t               W = (nslots > 0u) ? nslots : 1u;
        uint32_t               in_flight = 0u;
        uint32_t               head      = 0u;
        uint32_t               tail      = 0u;

        if (W > LITENPU_RUNNER_MAX_ARENA_SLOTS) {
            W = LITENPU_RUNNER_MAX_ARENA_SLOTS;
        }
        if (W > batch_size) {
            W = batch_size;
        }
        litenpu_drv_memzero(reqs, sizeof(reqs));

        for (b = 0u; b < batch_size; ++b) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;

            if (in_flight == W) {
                litenpu_run_stats_t fs;
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(sess->runner, &reqs[head], &fs);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto bm_drain;
                }
                agg.hw_cycles          += fs.hw_cycles;
                agg.stall_cycles       += fs.stall_cycles;
                agg.logical_ops        += fs.logical_ops;
                agg.padded_ops         += fs.padded_ops;
                agg.total_layers        = fs.total_layers;
                agg.hw_layers           = fs.hw_layers;
                agg.cpu_fallback_layers = fs.cpu_fallback_layers;
            }

            in_d.data      = (const uint8_t *)batch_in + ((size_t)b * (size_t)sample_in_bytes);
            in_d.byte_size = sample_in_bytes;
            in_d.bo_opt    = NULL;

            out_d.data      = (uint8_t *)batch_out + ((size_t)b * (size_t)sample_out_bytes);
            out_d.byte_size = sample_out_bytes;
            out_d.bo_opt    = NULL;

            rc = litenpu_runner_submit_async(
                sess->runner, b % W, &in_d, 1u, &out_d, 1u, 0u, &reqs[tail]);
            if (rc != LITENPU_OK) {
                goto bm_drain;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }

    bm_drain:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(sess->runner, &reqs[head], &fs);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                agg.hw_cycles          += fs.hw_cycles;
                agg.stall_cycles       += fs.stall_cycles;
                agg.logical_ops        += fs.logical_ops;
                agg.padded_ops         += fs.padded_ops;
                agg.total_layers        = fs.total_layers;
                agg.hw_layers           = fs.hw_layers;
                agg.cpu_fallback_layers = fs.cpu_fallback_layers;
            }
        }
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Batch async inference failed", rc);
            sess_unlock_session(sess);
            return rc;
        }
    } else {
        for (b = 0u; b < batch_size; ++b) {
            litenpu_run_stats_t frame;
            const uint8_t *in_ptr  = (const uint8_t *)batch_in  + ((size_t)b * (size_t)sample_in_bytes);
            uint8_t       *out_ptr = (uint8_t *)batch_out + ((size_t)b * (size_t)sample_out_bytes);

            litenpu_drv_memzero(&frame, sizeof(frame));
            rc = litenpu_runner_run(
                sess->runner,
                in_ptr,
                sample_in_bytes,
                out_ptr,
                sample_out_bytes,
                &frame
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Batch inference failed in litenpu_runner_run", rc);
                sess_unlock_session(sess);
                return rc;
            }

            agg.hw_cycles           += frame.hw_cycles;
            agg.stall_cycles        += frame.stall_cycles;
            agg.logical_ops         += frame.logical_ops;
            agg.padded_ops          += frame.padded_ops;
            agg.total_layers         = frame.total_layers;
            agg.hw_layers            = frame.hw_layers;
            agg.cpu_fallback_layers  = frame.cpu_fallback_layers;
        }
    }

    t1 = (sess->dev->ops->now_us != NULL) ? sess->dev->ops->now_us(sess->dev->bctx) : t0;
    agg.elapsed_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
    if (agg.elapsed_us > 0ULL && agg.logical_ops > 0ULL) {
        uint64_t gops_x100 = sess_udiv64(agg.logical_ops, agg.elapsed_us * 10ULL);
        agg.gops_x100 = (gops_x100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)gops_x100;
    }

    if (stats_out != NULL) {
        litenpu_drv_memcpy(stats_out, &agg, sizeof(agg));
    }
    sess->last_error[0] = '\0';
    sess_unlock_session(sess);
    return LITENPU_OK;
}

/* ExecuTorch-Ready 3-Function C Delegate API (`litenpu_delegate_t`) ---------------------------- */

static int sess_open_delegate_device(const char *device_uri, litenpu_device_t **dev_out)
{
    static const char *const k_auto_uris[] = {
        "npu://",
        "uio://",
        "pcie://",
        "baremetal://",
        "mock://"
    };
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, NULL, dev_out);
    }
    for (i = 0u; i < (sizeof(k_auto_uris) / sizeof(k_auto_uris[0])); ++i) {
        rc = litenpu_open_uri(k_auto_uris[i], NULL, dev_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }
    return rc;
}

int litenpu_delegate_init(
    const char                *device_uri,
    const void                *blob,
    size_t                     blob_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_delegate_t       **out)
{
    const void *pkg_ptr = blob;
    size_t pkg_len = blob_bytes;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_delegate_t *dlg = NULL;
    int32_t slot = -1;
    int rc;

    if (blob == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = NULL;

    /* Unwrap optional 16-byte `ETLT` ExecuTorch delegate header if present */
    if (blob_bytes >= SESS_ETLT_HEADER_BYTES) {
        const uint8_t *b = (const uint8_t *)blob;
        if (sess_read_le32(b) == SESS_ETLT_MAGIC) {
            uint32_t et_ver = sess_read_le32(b + 4u);
            uint32_t et_len = sess_read_le32(b + 8u);
            if (et_ver != 1u) {
                return LITENPU_ERR_BAD_ABI;
            }
            if ((size_t)et_len > (blob_bytes - SESS_ETLT_HEADER_BYTES)) {
                return LITENPU_ERR_PKG_TRUNCATED;
            }
            pkg_ptr = (const void *)(b + SESS_ETLT_HEADER_BYTES);
            pkg_len = (size_t)et_len;
        }
    }

    rc = sess_open_delegate_device(device_uri, &dev);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = litenpu_model_load_buffer(dev, pkg_ptr, pkg_len, cfg, &model);
    if (rc != LITENPU_OK) {
        litenpu_close(dev);
        return rc;
    }

    rc = litenpu_session_create(model, NULL, &sess);
    if (rc != LITENPU_OK) {
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return rc;
    }

    if (dev->hooks.host_alloc != NULL) {
        dlg = (litenpu_delegate_t *)dev->hooks.host_alloc(
            dev->hooks.user_ctx,
            sizeof(struct litenpu_delegate),
            16u
        );
        if (dlg == NULL) {
            litenpu_session_destroy(sess);
            litenpu_model_destroy(model);
            litenpu_close(dev);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(dlg, sizeof(*dlg));
        dlg->owns_heap_struct = true;
        dlg->static_slot      = -1;
    } else {
        slot = claim_static_slot(g_static_dlg_used, LITENPU_SESSION_STATIC_DELEGATES);
        if (slot < 0) {
            litenpu_session_destroy(sess);
            litenpu_model_destroy(model);
            litenpu_close(dev);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        dlg = &g_static_delegates[(uint32_t)slot];
        litenpu_drv_memzero(dlg, sizeof(*dlg));
        dlg->owns_heap_struct = false;
        dlg->static_slot      = slot;
    }

    dlg->dev   = dev;
    dlg->model = model;
    dlg->sess  = sess;
    *out = dlg;
    return LITENPU_OK;
}

int litenpu_delegate_execute(
    litenpu_delegate_t          *dlg,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out)
{
    if (dlg == NULL || dlg->sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return litenpu_session_run(dlg->sess, inputs, num_in, outputs, num_out, stats_out);
}

void litenpu_delegate_destroy(litenpu_delegate_t *dlg)
{
    litenpu_device_t *dev;
    litenpu_platform_hooks_t hooks_copy;
    bool owns_heap;
    int32_t slot;

    if (dlg == NULL) {
        return;
    }
    dev       = dlg->dev;
    owns_heap = dlg->owns_heap_struct;
    slot      = dlg->static_slot;
    litenpu_drv_memzero(&hooks_copy, sizeof(hooks_copy));
    if (dev != NULL) {
        hooks_copy = dev->hooks;
    }

    if (dlg->sess != NULL) {
        litenpu_session_destroy(dlg->sess);
        dlg->sess = NULL;
    }
    if (dlg->model != NULL) {
        litenpu_model_destroy(dlg->model);
        dlg->model = NULL;
    }
    if (dev != NULL) {
        litenpu_close(dev);
        dlg->dev = NULL;
    }

    litenpu_drv_memzero(dlg, sizeof(*dlg));
    if (owns_heap && hooks_copy.host_free != NULL) {
        hooks_copy.host_free(hooks_copy.user_ctx, dlg);
    } else if (slot >= 0) {
        release_static_slot(g_static_dlg_used, slot);
    }
}

const char *litenpu_delegate_last_error(const litenpu_delegate_t *dlg)
{
    if (dlg == NULL) {
        return "NULL delegate";
    }
    return litenpu_session_last_error(dlg->sess);
}

uint32_t litenpu_delegate_num_inputs(const litenpu_delegate_t *dlg)
{
    return (dlg != NULL && dlg->model != NULL) ? litenpu_model_num_inputs(dlg->model) : 0u;
}

uint32_t litenpu_delegate_num_outputs(const litenpu_delegate_t *dlg)
{
    return (dlg != NULL && dlg->model != NULL) ? litenpu_model_num_outputs(dlg->model) : 0u;
}
