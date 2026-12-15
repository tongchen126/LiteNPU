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

#if defined(__linux__) && !defined(LITENPU_FREESTANDING) && !(defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0))
extern char *getenv(const char *name);
#endif

enum {
    SESS_LAYOUT_XFORM_NONE      = 0,
    SESS_LAYOUT_XFORM_NCHW_NHWC = 1,
    SESS_LAYOUT_XFORM_NCL_NLC   = 2
};

typedef struct {
    bool                 valid;
    uint8_t              is_output;
    uint8_t              io_idx;
    uint8_t              dtype;
    uint8_t              layout;
    uint8_t              layout_xform;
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
    uint32_t             pin_count;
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
    litenpu_tensor_view_t     view;
    sess_shape_cache_entry_t *cache_entry;
    void                     *staging_host;
    size_t                    staging_bytes;
    bool                      staging_owned;
    litenpu_bo_t             *ext_bo;
    bool                      ext_bo_owned;
    litenpu_bo_t             *subview_bo;
    bool                      is_contiguous;
    bool                      needs_quant;
    uint8_t                   layout_xform;
    uint32_t                  elem_count;
    uint32_t                  elem_bytes;
} sess_io_res_t;

typedef struct {
    bool                   in_use;
    bool                   waiting;
    bool                   is_sync_fallback;
    bool                   has_arena_slot;
    uint32_t               arena_slot_idx;
    uint64_t               handle_id;
    litenpu_runner_async_t runner_req;
    int                    saved_rc;
    litenpu_run_stats_t    saved_stats;
    uint32_t               num_in;
    uint32_t               num_out;
    sess_io_res_t         *ins;
    sess_io_res_t          static_ins[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t         *outs;
    sess_io_res_t          static_outs[LITENPU_SESSION_MAX_STATIC_IO];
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

/* Canonical package layout (see `litenpu_pkg_layout64()` in `litenpu_hw_regs.h`). */
static int sess_pkg_layout(
    const litenpu_pkg_header_t *hdr,
    size_t                     *trailer_off_out,
    uint32_t                   *io_cnt_out,
    size_t                     *expected_bytes_out)
{
    uint64_t trailer_off = 0u;
    uint64_t total       = 0u;
    uint32_t io_cnt      = 0u;
    int      lrc         = litenpu_pkg_layout64(hdr, &trailer_off, &io_cnt, &total);

    if (lrc == LITENPU_PKG_LAYOUT_BOUNDS) {
        return LITENPU_ERR_BOUNDS;
    }
    if (lrc != LITENPU_PKG_LAYOUT_OK) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (total > (uint64_t)((size_t)-1)) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    *trailer_off_out    = (size_t)trailer_off;
    *io_cnt_out         = io_cnt;
    *expected_bytes_out = (size_t)total;
    return LITENPU_OK;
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
    out->name[24]          = '\0';
    out->layout            = b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    out->prepack_kind      = b->reserved[LITENPU_IO_RESERVED_PREPACK_KIND];
    out->prepack_pad_value = b->reserved[LITENPU_IO_RESERVED_PREPACK_PAD];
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
    if (!litenpu_pkg_abi_supported(hdr.abi_version)) {
        return LITENPU_ERR_BAD_ABI;
    }

    {
        int lrc = sess_pkg_layout(&hdr, &trailer_off, &io_cnt, &expected_bytes);
        if (lrc != LITENPU_OK) {
            return lrc;
        }
    }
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

    if (io_cnt == 0u) {
        n_in  = 1u;
        n_out = 1u;
    } else {
        const uint8_t *base_p = (const uint8_t *)pkg_blob + trailer_off;
        for (i = 0u; i < io_cnt; ++i) {
            litenpu_pkg_io_binding_t b;
            uint32_t storage_b = 0u;
            litenpu_drv_memcpy(&b, base_p + ((size_t)i * sizeof(b)), sizeof(b));
            if (litenpu_io_binding_storage_bytes(&b, &storage_b) != 0) {
                return LITENPU_ERR_BAD_ABI;
            }
            if (litenpu_io_binding_prepack_kind(&b) != (uint8_t)LITENPU_IO_PREPACK_NONE &&
                !(b.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                  b.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)) {
                return LITENPU_ERR_BAD_ABI;
            }
            if ((uint64_t)b.arena_offset + (uint64_t)storage_b > (uint64_t)hdr.arena_bytes) {
                return LITENPU_ERR_BOUNDS;
            }
            if (b.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
                ++n_in;
            } else if (b.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
                ++n_out;
            } else if (b.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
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
        in0->layout           = (uint8_t)LITENPU_IO_LAYOUT_RAW;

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
        out0->layout           = (uint8_t)LITENPU_IO_LAYOUT_RAW;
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
    onchip_kb                     = LITENPU_PKG_REQUIRED_ONCHIP_KB(model->hdr.flags);
    info_out->num_layers          = model->hdr.num_layers;
    info_out->required_features   = LITENPU_PKG_REQUIRED_FEATURES(model->hdr.flags);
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

static void sess_release_io_res_list(
    litenpu_device_t *dev,
    sess_io_res_t    *list,
    uint32_t          count)
{
    uint32_t i;
    if (list == NULL) {
        return;
    }
    for (i = 0u; i < count; ++i) {
        sess_io_res_t *r = &list[i];
        if (r->subview_bo != NULL && dev != NULL) {
            (void)litenpu_bo_free(dev, r->subview_bo);
            r->subview_bo = NULL;
        }
        if (r->ext_bo != NULL && r->ext_bo_owned && dev != NULL) {
            (void)litenpu_bo_free(dev, r->ext_bo);
            r->ext_bo = NULL;
        }
        if (r->staging_host != NULL && r->staging_owned &&
            dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, r->staging_host);
            r->staging_host = NULL;
        }
        if (r->cache_entry != NULL && r->cache_entry->pin_count > 0u) {
            r->cache_entry->pin_count -= 1u;
            r->cache_entry = NULL;
        }
    }
}

static void sess_clear_async_slot(
    litenpu_device_t  *dev,
    sess_async_slot_t *slot)
{
    if (slot == NULL) {
        return;
    }
    if (slot->ins != NULL) {
        sess_release_io_res_list(dev, slot->ins, slot->num_in);
        if (slot->ins != slot->static_ins &&
            dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, slot->ins);
        }
    }
    if (slot->outs != NULL) {
        sess_release_io_res_list(dev, slot->outs, slot->num_out);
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

static bool sess_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t a_lo = a & 0xFFFFFFFFULL;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL;
    uint64_t b_hi = b >> 32;
    uint64_t p0, p1, p2, mid;
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return false;
    }
    p0  = a_lo * b_lo;
    p1  = a_hi * b_lo;
    p2  = a_lo * b_hi;
    mid = p1 + p2;
    if (mid < p1 || mid > 0xFFFFFFFFULL) {
        return false;
    }
    mid <<= 32;
    if (p0 + mid < p0) {
        return false;
    }
    *out = p0 + mid;
    return true;
}

/*
 * Explicit `NCHW` / `NCL` / `LOGICAL` views promise the model's logical layout, so a shape that differs from
 * the (non-trivially transposed) NCHW / NCL model IO shape must be rejected instead of silently running as
 * an untransposed NHWC / NLC buffer. `RAW` and `NHWC` views keep their legacy (shape-agnostic) handling.
 * Returns the offending model layout (`NCHW` / `NCL`), or `LITENPU_IO_LAYOUT_RAW` when the view is accepted.
 */
static uint8_t sess_explicit_layout_shape_mismatch(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info)
{
    uint32_t d;
    bool     explicit_nchw;
    bool     explicit_ncl;

    explicit_nchw = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);
    explicit_ncl  = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);

    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && explicit_nchw &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        bool match = (view->ndim == 4u);
        for (d = 0u; match && d < 4u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        }
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && explicit_ncl &&
        info->shape[1] > 1u && info->shape[2] > 1u) {
        bool match = (view->ndim == 3u);
        for (d = 0u; match && d < 3u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCL;
        }
    }
    return (uint8_t)LITENPU_IO_LAYOUT_RAW;
}

static uint8_t sess_detect_layout_xform(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         needs_quant)
{
    bool want_logical;
    if (view == NULL || info == NULL) {
        return (uint8_t)SESS_LAYOUT_XFORM_NONE;
    }
    if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NHWC) {
        return (uint8_t)SESS_LAYOUT_XFORM_NONE;
    }
    want_logical = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) ||
                   (view->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW && needs_quant);
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW || want_logical) &&
        view->ndim == 4u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        view->shape[3] == (int64_t)info->shape[3] &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        return (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL || want_logical) &&
        view->ndim == 3u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        info->shape[1] > 1u &&
        info->shape[2] > 1u) {
        return (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC;
    }
    return (uint8_t)SESS_LAYOUT_XFORM_NONE;
}

static int sess_analyze_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                        *is_contig_out,
    bool                        *needs_quant_out,
    uint8_t                     *layout_xform_out,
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
    uint8_t layout_xform;
    uint32_t d;

    if (view == NULL || info == NULL) {
        *err_msg_out = "NULL tensor view or IO info";
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        *err_msg_out = "Unsupported tensor view layout";
        return LITENPU_ERR_INVALID_ARG;
    }
    *layout_xform_out = (uint8_t)SESS_LAYOUT_XFORM_NONE;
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
            *is_contig_out    = true;
            *layout_xform_out = (uint8_t)SESS_LAYOUT_XFORM_NONE;
            *elem_count_out   = (uint32_t)count;
            *elem_bytes_out   = 1u;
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

    switch (sess_explicit_layout_shape_mismatch(view, info)) {
    case (uint8_t)LITENPU_IO_LAYOUT_NCHW:
        *err_msg_out = "Explicit NCHW/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    case (uint8_t)LITENPU_IO_LAYOUT_NCL:
        *err_msg_out = "Explicit NCL/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    default:
        break;
    }

    layout_xform = sess_detect_layout_xform(view, info, *needs_quant_out);

    uint64_t max_strided_span = 0ULL;
    if (!all_zero_strides) {
        uint64_t max_off = 0ULL;
        expected_stride = (int64_t)elem_bytes;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            uint64_t ax_off = 0ULL;
            if (view->byte_strides[ax] < 0) {
                *err_msg_out = "Negative tensor byte_strides are not supported";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (view->shape[ax] > 1 && view->byte_strides[ax] != expected_stride) {
                contig = false;
            }
            if (view->shape[ax] > 1) {
                if (!sess_mul_u64((uint64_t)(view->shape[ax] - 1),
                                  (uint64_t)view->byte_strides[ax], &ax_off) ||
                    max_off + ax_off < max_off) {
                    *err_msg_out = "Tensor strided byte offset overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                max_off += ax_off;
            }
            if (contig && view->shape[ax] > 1) {
                uint64_t next_exp = 0ULL;
                if (!sess_mul_u64((uint64_t)expected_stride, (uint64_t)view->shape[ax], &next_exp) ||
                    next_exp > 0x7FFFFFFFFFFFFFFFULL) {
                    contig = false;
                } else {
                    expected_stride = (int64_t)next_exp;
                }
            }
        }
        if (max_off + (uint64_t)elem_bytes < max_off) {
            *err_msg_out = "Tensor strided byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
        max_strided_span = max_off + (uint64_t)elem_bytes;
    } else {
        if (!sess_mul_u64(count, (uint64_t)elem_bytes, &max_strided_span)) {
            *err_msg_out = "Tensor byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint64_t req_b = (uint64_t)info->byte_size;
        if (view->data == NULL && max_strided_span > req_b) {
            req_b = max_strided_span;
        }
        if (view->bo_offset > bo_sz ||
            (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
            req_b > (bo_sz - view->bo_offset)) {
            *err_msg_out = "Tensor view bo_offset + strided span exceeds BO size";
            return LITENPU_ERR_BOUNDS;
        }
    }
    if ((!contig || *needs_quant_out || layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE ||
         litenpu_io_requires_prepack(info)) &&
        sess_view_host_ptr(view) == NULL) {
        *err_msg_out = "Staged/quantized/prepack tensor view requires host data pointer";
        return LITENPU_ERR_NULL_PTR;
    }

    *is_contig_out    = contig;
    *layout_xform_out = layout_xform;
    *elem_count_out   = (uint32_t)count;
    *elem_bytes_out   = elem_bytes;
    return LITENPU_OK;
}

static bool sess_cache_key_matches(
    const sess_shape_cache_entry_t *e,
    uint8_t                         is_output,
    uint8_t                         io_idx,
    uint8_t                         layout_xform,
    const litenpu_tensor_view_t    *view)
{
    uint32_t d;
    if (!e->valid || e->is_output != is_output || e->io_idx != io_idx ||
        e->dtype != view->dtype || e->layout != view->layout || e->ndim != view->ndim ||
        e->layout_xform != layout_xform) {
        return false;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (e->shape[d] != view->shape[d] || e->byte_strides[d] != view->byte_strides[d]) {
            return false;
        }
    }
    return true;
}

static int sess_alloc_static_staging_slice_locked(
    litenpu_session_t *sess,
    size_t            *bump_off_io,
    size_t             need_bytes,
    void             **ptr_out)
{
    uintptr_t base;
    size_t    total;
    size_t    cand_off;
    bool      moved;

    *ptr_out = NULL;
    if (sess->cfg.static_staging_buf == NULL || sess->cfg.static_staging_bytes < need_bytes) {
        return LITENPU_ERR_NO_MEM;
    }
    base  = (uintptr_t)sess->cfg.static_staging_buf;
    total = sess->cfg.static_staging_bytes;
    {
        uintptr_t base_mis = base & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u);
        size_t    init_pad = (base_mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - (size_t)base_mis);
        if (*bump_off_io == 0u) {
            cand_off = init_pad;
        } else {
            uintptr_t cur = base + *bump_off_io;
            size_t    mis = (size_t)(cur & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u));
            cand_off      = *bump_off_io + ((mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - mis));
        }
    }

    do {
        uint32_t s;
        moved = false;
        if (cand_off > total || need_bytes > (total - cand_off)) {
            return LITENPU_ERR_NO_MEM;
        }
        if (sess->async_slots == NULL) {
            break;
        }
        for (s = 0u; s < sess->async_slot_cap && !moved; ++s) {
            const sess_async_slot_t *as = &sess->async_slots[s];
            const sess_io_res_t     *lists[2];
            uint32_t                 cnts[2];
            uint32_t                 li;
            if (!as->in_use) {
                continue;
            }
            lists[0] = as->ins;
            cnts[0]  = as->num_in;
            lists[1] = as->outs;
            cnts[1]  = as->num_out;
            for (li = 0u; li < 2u && !moved; ++li) {
                uint32_t j;
                if (lists[li] == NULL) {
                    continue;
                }
                for (j = 0u; j < cnts[li]; ++j) {
                    uintptr_t p = (uintptr_t)lists[li][j].staging_host;
                    size_t    b = lists[li][j].staging_bytes;
                    if (p >= base && p < (base + total) && b > 0u) {
                        size_t s_off = (size_t)(p - base);
                        size_t s_end = (b <= (total - s_off)) ? (s_off + b) : total;
                        if (cand_off < s_end && s_off < (cand_off + need_bytes)) {
                            uintptr_t end_p = base + s_end;
                            size_t    mis   = (size_t)(end_p & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u));
                            size_t    next  = s_end + ((mis == 0u) ? 0u : ((size_t)LITENPU_ALIGN_BYTES - mis));
                            if (next <= cand_off) {
                                return LITENPU_ERR_NO_MEM;
                            }
                            cand_off = next;
                            moved    = true;
                            break;
                        }
                    }
                }
            }
        }
    } while (moved);

    if (cand_off > total || need_bytes > (total - cand_off)) {
        return LITENPU_ERR_NO_MEM;
    }
    *ptr_out     = (void *)(base + cand_off);
    *bump_off_io = cand_off + need_bytes;
    return LITENPU_OK;
}

static int sess_acquire_io_spec(
    litenpu_session_t           *sess,
    uint8_t                      is_output,
    uint8_t                      io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         for_async_out,
    size_t                      *static_bump_off_io,
    sess_io_res_t               *res_out)
{
    uint32_t i;
    int32_t  hit          = -1;
    int32_t  free_idx     = -1;
    int32_t  evict_idx    = -1;
    uint64_t lru_seq      = 0xFFFFFFFFFFFFFFFFULL;
    bool     is_contig    = true;
    bool     needs_quant  = false;
    uint8_t  layout_xform = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    uint32_t elem_count   = 0u;
    uint32_t elem_bytes   = 0u;
    const char *err_msg   = NULL;
    size_t   need_staging = 0u;
    sess_shape_cache_entry_t *e = NULL;
    int rc;

    litenpu_drv_memzero(res_out, sizeof(*res_out));
    res_out->view = *view;

    rc = sess_analyze_view(
        view, info, &is_contig, &needs_quant, &layout_xform, &elem_count, &elem_bytes, &err_msg
    );
    if (rc != LITENPU_OK) {
        sess_set_error(sess, err_msg, rc);
        return rc;
    }

    res_out->is_contiguous = is_contig;
    res_out->needs_quant   = needs_quant;
    res_out->layout_xform  = layout_xform;
    res_out->elem_count    = elem_count;
    res_out->elem_bytes    = elem_bytes;

    if (sess->cfg.enable_shape_cache) {
        for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
            const sess_shape_cache_entry_t *ce = &sess->shape_cache[i];
            if (sess_cache_key_matches(ce, is_output, io_idx, layout_xform, view)) {
                hit = (int32_t)i;
                break;
            }
            if (!ce->valid && free_idx < 0) {
                free_idx = (int32_t)i;
            }
            if (ce->valid && ce->pin_count == 0u && ce->last_used_seq < lru_seq) {
                lru_seq   = ce->last_used_seq;
                evict_idx = (int32_t)i;
            }
        }
        if (hit >= 0) {
            e                = &sess->shape_cache[(uint32_t)hit];
            e->last_used_seq = ++sess->cache_use_seq;
            e->pin_count    += 1u;
        } else {
            int32_t use_slot = (free_idx >= 0) ? free_idx : evict_idx;
            if (use_slot >= 0) {
                e = &sess->shape_cache[(uint32_t)use_slot];
                if (e->valid) {
                    sess_clear_cache_entry(sess->dev, e);
                }
                litenpu_drv_memzero(e, sizeof(*e));
                e->valid         = true;
                e->is_output     = is_output;
                e->io_idx        = io_idx;
                e->dtype         = view->dtype;
                e->layout        = view->layout;
                e->layout_xform  = layout_xform;
                e->ndim          = view->ndim;
                e->is_contiguous = is_contig;
                e->needs_quant   = needs_quant;
                e->elem_count    = elem_count;
                e->elem_bytes    = elem_bytes;
                e->model_bytes   = info->byte_size;
                e->pin_count     = 1u;
                e->last_used_seq = ++sess->cache_use_seq;
                for (i = 0u; i < view->ndim; ++i) {
                    e->shape[i]        = view->shape[i];
                    e->byte_strides[i] = view->byte_strides[i];
                }
            }
        }
    }

    res_out->cache_entry = e;

    {
        bool prepack_req = (!is_output) && litenpu_io_requires_prepack(info);
        uint32_t storage_b = info->byte_size;
        if (prepack_req) {
            if (litenpu_io_storage_bytes(info, &storage_b) != 0) {
                sess_release_io_res_list(sess->dev, res_out, 1u);
                sess_set_error(sess, "Invalid package input prepack metadata", LITENPU_ERR_BAD_ABI);
                return LITENPU_ERR_BAD_ABI;
            }
        }
    if (prepack_req || !is_contig || needs_quant || layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        if (prepack_req) {
            need_staging = sess_align_up_size((size_t)storage_b, (size_t)LITENPU_ALIGN_BYTES);
        } else {
            need_staging = sess_align_up_size((size_t)info->byte_size, (size_t)LITENPU_ALIGN_BYTES);
            if (needs_quant && (!is_contig || layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE)) {
                need_staging += (size_t)elem_count * sizeof(float);
            }
        }
        if (need_staging > 0u) {
            if (e != NULL && e->staging_host != NULL && !e->staging_is_static && !for_async_out) {
                res_out->staging_host  = e->staging_host;
                res_out->staging_bytes = e->staging_bytes;
                res_out->staging_owned = false;
            } else if (sess->dev->hooks.host_alloc != NULL) {
                void *buf = sess->dev->hooks.host_alloc(
                    sess->dev->hooks.user_ctx,
                    need_staging,
                    (size_t)LITENPU_ALIGN_BYTES
                );
                if (buf == NULL) {
                    sess_release_io_res_list(sess->dev, res_out, 1u);
                    sess_set_error(sess, "Failed to allocate aligned staging buffer", LITENPU_ERR_NO_MEM);
                    return LITENPU_ERR_NO_MEM;
                }
                if (e != NULL && e->staging_host == NULL && !for_async_out) {
                    e->staging_host      = buf;
                    e->staging_bytes     = need_staging;
                    e->staging_is_static = false;
                    res_out->staging_host  = buf;
                    res_out->staging_bytes = need_staging;
                    res_out->staging_owned = false;
                } else {
                    res_out->staging_host  = buf;
                    res_out->staging_bytes = need_staging;
                    res_out->staging_owned = true;
                }
            } else {
                rc = sess_alloc_static_staging_slice_locked(
                    sess, static_bump_off_io, need_staging, &res_out->staging_host);
                if (rc != LITENPU_OK) {
                    sess_release_io_res_list(sess->dev, res_out, 1u);
                    sess_set_error(sess, "Staging buffer unavailable without host_alloc", rc);
                    return rc;
                }
                res_out->staging_bytes = need_staging;
                res_out->staging_owned = false;
            }
        }
    }
    }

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

static void sess_pack_layout_to_nhwc(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_bytes,
    uint8_t                      layout_xform)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t       *dst      = (uint8_t *)dst_contig;
    size_t         b;

    if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        const uint8_t *sp = src_base + off_nhw + (c * s1);
                        for (b = 0u; b < (size_t)elem_bytes; ++b) {
                            dst[b] = sp[b];
                        }
                        dst += elem_bytes;
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    const uint8_t *sp = src_base + off_nl + (c * s1);
                    for (b = 0u; b < (size_t)elem_bytes; ++b) {
                        dst[b] = sp[b];
                    }
                    dst += elem_bytes;
                }
            }
        }
    }
}

static void sess_unpack_nhwc_to_layout(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_bytes,
    uint8_t                layout_xform)
{
    const uint8_t *src      = (const uint8_t *)src_contig;
    uint8_t       *dst_base = (uint8_t *)sess_view_host_ptr(view);
    size_t         b;

    if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        uint8_t *dp = dst_base + off_nhw + (c * s1);
                        for (b = 0u; b < (size_t)elem_bytes; ++b) {
                            dp[b] = src[b];
                        }
                        src += elem_bytes;
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    uint8_t *dp = dst_base + off_nl + (c * s1);
                    for (b = 0u; b < (size_t)elem_bytes; ++b) {
                        dp[b] = src[b];
                    }
                    src += elem_bytes;
                }
            }
        }
    }
}

/* Package ABI v5 Input Prepack with Fused Layout Transpose & FP32 Quantization ------------------ */

static int32_t sess_round_f32_to_i32(float x)
{
    int32_t t;
    float   frac;
    if (x != x) {
        return 0;
    }
    if (x >= 2147483520.0f) {
        return 2147483647;
    }
    if (x <= -2147483648.0f) {
        return (-2147483647 - 1);
    }
    t    = (int32_t)x;
    frac = x - (float)t;
    if (frac > 0.5f) {
        t += 1;
    } else if (frac < -0.5f) {
        t -= 1;
    } else if (frac == 0.5f) {
        if ((t & 1) != 0) {
            t += 1;
        }
    } else if (frac == -0.5f) {
        if ((t & 1) != 0) {
            t -= 1;
        }
    }
    return t;
}

static uint8_t sess_quant_byte(float x, float scale, int32_t zp, uint8_t dtype)
{
    int64_t q = (int64_t)sess_round_f32_to_i32(x / scale) + (int64_t)zp;
    if (dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        if (q < 0) {
            q = 0;
        } else if (q > 255) {
            q = 255;
        }
        return (uint8_t)q;
    }
    if (q < -128) {
        q = -128;
    } else if (q > 127) {
        q = 127;
    }
    return (uint8_t)(int8_t)q;
}

static void sess_prepack_write_elem(
    uint8_t       *dst_row,
    uint32_t       dst_c,
    const uint8_t *src_p,
    uint32_t       src_elem_b,
    uint8_t        dst_dtype,
    bool           needs_quant,
    float          scale,
    int32_t        zp)
{
    if (needs_quant) {
        float x;
        litenpu_drv_memcpy(&x, src_p, sizeof(float));
        dst_row[dst_c] = sess_quant_byte(x, scale, zp, dst_dtype);
    } else {
        litenpu_drv_memcpy(&dst_row[dst_c], src_p, (size_t)src_elem_b);
    }
}

static int sess_prepack_input_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    void                        *dst_void)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t       *dst      = (uint8_t *)dst_void;
    uint32_t       rows     = 0u;
    uint32_t       ch       = litenpu_io_logical_channels(info);
    uint32_t       rs       = info->row_stride_bytes;
    uint8_t        pad_b    = info->prepack_pad_value;
    uint32_t       src_eb   = sess_dtype_bytes(view->dtype);
    uint32_t       dst_eb   = sess_dtype_bytes(info->dtype);
    uint32_t       r;
    uint8_t        dst_dt   = info->dtype;

    if (src_base == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (info->prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
        dst_eb != 1u || (dst_dt != (uint8_t)LITENPU_DTYPE_INT8 && dst_dt != (uint8_t)LITENPU_DTYPE_UINT8)) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (litenpu_io_logical_rows(info, &rows) != 0 || rows == 0u || ch == 0u ||
        rs < ch || src_eb == 0u) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)src_eb : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)      : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)      : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)      : (size_t)view->byte_strides[0];
        size_t n, h, w;
        if (C != (size_t)ch || (N * H * W) != (size_t)rows) {
            return LITENPU_ERR_BOUNDS;
        }
        r = 0u;
        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + h * s2;
                for (w = 0u; w < W; ++w) {
                    size_t          off_nhw = off_nh + w * s3;
                    uint8_t        *drow    = dst + (size_t)r * (size_t)rs;
                    size_t          c;
                    for (c = 0u; c < C; ++c) {
                        sess_prepack_write_elem(
                            drow, (uint32_t)c, src_base + off_nhw + c * s1,
                            src_eb, dst_dt, needs_quant, eff_scale, eff_zp);
                    }
                    for (c = C; c < (size_t)rs; ++c) {
                        drow[c] = pad_b;
                    }
                    r += 1u;
                }
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)src_eb : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)      : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)      : (size_t)view->byte_strides[0];
        size_t n, l, c;
        if (C != (size_t)ch || (N * L) != (size_t)rows) {
            return LITENPU_ERR_BOUNDS;
        }
        r = 0u;
        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t   off_nl = off_n + l * s2;
                uint8_t *drow   = dst + (size_t)r * (size_t)rs;
                for (c = 0u; c < C; ++c) {
                    sess_prepack_write_elem(
                        drow, (uint32_t)c, src_base + off_nl + c * s1,
                        src_eb, dst_dt, needs_quant, eff_scale, eff_zp);
                }
                for (c = C; c < (size_t)rs; ++c) {
                    drow[c] = pad_b;
                }
                r += 1u;
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        if (is_contig) {
            uint32_t c;
            size_t   flat = 0u;
            for (r = 0u; r < rows; ++r) {
                uint8_t *drow = dst + (size_t)r * (size_t)rs;
                for (c = 0u; c < ch; ++c) {
                    sess_prepack_write_elem(
                        drow, c, src_base + flat * (size_t)src_eb,
                        src_eb, dst_dt, needs_quant, eff_scale, eff_zp);
                    flat += 1u;
                }
                for (c = ch; c < rs; ++c) {
                    drow[c] = pad_b;
                }
            }
        } else {
            int64_t idx[LITENPU_TENSOR_MAX_DIMS];
            uint32_t ndim = view->ndim;
            uint32_t r2, c2, d;
            if (ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS) {
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < ndim; ++d) {
                idx[d] = 0;
            }
            for (r2 = 0u; r2 < rows; ++r2) {
                uint8_t *drow = dst + (size_t)r2 * (size_t)rs;
                for (c2 = 0u; c2 < ch; ++c2) {
                    int64_t       off = 0;
                    const uint8_t *sp;
                    for (d = 0u; d < ndim; ++d) {
                        off += idx[d] * view->byte_strides[d];
                    }
                    sp = src_base + (size_t)off;
                    sess_prepack_write_elem(
                        drow, c2, sp, src_eb, dst_dt, needs_quant, eff_scale, eff_zp);
                    for (d = ndim; d > 0u; --d) {
                        uint32_t ax = d - 1u;
                        idx[ax] += 1;
                        if (idx[ax] < view->shape[ax]) {
                            break;
                        }
                        idx[ax] = 0;
                    }
                }
                for (c2 = ch; c2 < rs; ++c2) {
                    drow[c2] = pad_b;
                }
            }
        }
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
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
    litenpu_session_t *sess,
    sess_io_res_t     *io_res,
    litenpu_bo_partition_t part,
    const void        *host_ptr,
    litenpu_dev_addr_t phys_addr,
    uint32_t           byte_size,
    litenpu_bo_t     **bo_out)
{
    sess_shape_cache_entry_t *e = io_res->cache_entry;
    int rc;

    *bo_out = NULL;
    if (e != NULL) {
        if (e->ext_bo != NULL && e->ext_bo_phys == phys_addr && e->ext_bo_host == host_ptr) {
            io_res->ext_bo       = e->ext_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = e->ext_bo;
            return LITENPU_OK;
        }
        if (e->ext_bo == NULL || e->pin_count <= 1u) {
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
            e->ext_bo_phys       = phys_addr;
            e->ext_bo_host       = (void *)(uintptr_t)host_ptr;
            io_res->ext_bo       = e->ext_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = e->ext_bo;
            return LITENPU_OK;
        }
    }

    rc = litenpu_bo_import_external(
        sess->dev,
        part,
        phys_addr,
        (void *)(uintptr_t)host_ptr,
        (uint64_t)byte_size,
        &io_res->ext_bo
    );
    if (rc != LITENPU_OK) {
        return rc;
    }
    io_res->ext_bo_owned = true;
    *bo_out              = io_res->ext_bo;
    return LITENPU_OK;
}

static bool sess_is_zero_copy_eligible(
    const litenpu_device_t      *dev,
    const litenpu_core_caps_t   *caps,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contiguous,
    bool                         needs_quant,
    uint8_t                      layout_xform)
{
    return (dev != NULL) &&
           (litenpu_get_kernel_backend_ops(dev->ops) == NULL) &&
           (caps->mem_is_device_local == 0u) &&
           (view->phys_addr != LITENPU_DEV_ADDR_INVALID) &&
           ((view->phys_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) == 0ULL) &&
           is_contiguous &&
           !needs_quant &&
           (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) &&
           (view->dtype == info->dtype);
}

static int sess_prepare_input_binding(
    litenpu_session_t           *sess,
    uint32_t                     io_idx,
    const litenpu_tensor_view_t *in_view,
    size_t                      *static_bump_off_io,
    litenpu_runner_in_t         *run_in_out,
    sess_io_res_t               *io_res)
{
    litenpu_io_info_t info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    rc = litenpu_runner_get_input_info(sess->runner, io_idx, &info);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "Failed to query runner input info", rc);
        return rc;
    }
    rc = sess_acquire_io_spec(
        sess, 0u, (uint8_t)io_idx, in_view, &info, false, static_bump_off_io, io_res);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(in_view);
    if (litenpu_io_requires_prepack(&info)) {
        uint32_t storage_b = 0u;
        float    eff_scale = 0.0f;
        int32_t  eff_zp    = 0;
        if (litenpu_io_storage_bytes(&info, &storage_b) != 0) {
            sess_set_error(sess, "Invalid package input prepack metadata", LITENPU_ERR_BAD_ABI);
            return LITENPU_ERR_BAD_ABI;
        }
        if (io_res->needs_quant) {
            rc = sess_resolve_quant_params(in_view, &info, &eff_scale, &eff_zp);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
                return rc;
            }
        }
        if (io_res->staging_host == NULL || io_res->staging_bytes < (size_t)storage_b) {
            sess_set_error(sess, "Prepack staging buffer unavailable or too small", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        rc = sess_prepack_input_view(
            in_view, &info, io_res->is_contiguous, io_res->needs_quant,
            io_res->layout_xform, eff_scale, eff_zp, io_res->staging_host);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Input channel-prepack/layout conversion failed", rc);
            return rc;
        }
        run_in_out->data      = io_res->staging_host;
        run_in_out->byte_size = storage_b;
        run_in_out->bo_opt    = NULL;
        return LITENPU_OK;
    }
    if (in_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        if (in_view->bo_offset == 0ULL) {
            run_in_out->bo_opt = in_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                in_view->bo,
                in_view->bo_offset,
                (uint64_t)info.byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create input BO subview", rc);
                return rc;
            }
            run_in_out->bo_opt = io_res->subview_bo;
        }
        run_in_out->data      = host_p;
        run_in_out->byte_size = info.byte_size;
        return LITENPU_OK;
    }

    if (in_view->bo == NULL &&
        sess_is_zero_copy_eligible(sess->dev, &sess->core_caps, in_view, &info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            io_res,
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

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        run_in_out->data      = host_p;
        run_in_out->byte_size = info.byte_size;
        run_in_out->bo_opt    = NULL;
        return LITENPU_OK;
    }

    if (io_res->needs_quant) {
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;
        const float *f32_src;

        rc = sess_resolve_quant_params(in_view, &info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
            return rc;
        }
        if (io_res->is_contiguous && io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
            f32_src = (const float *)host_p;
        } else {
            size_t q_aligned = sess_align_up_size((size_t)info.byte_size, (size_t)LITENPU_ALIGN_BYTES);
            void *f32_tmp = (uint8_t *)io_res->staging_host + q_aligned;
            if (io_res->layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
                sess_pack_layout_to_nhwc(in_view, f32_tmp, (uint32_t)sizeof(float), io_res->layout_xform);
            } else {
                sess_pack_strided(in_view, f32_tmp, io_res->elem_count, (uint32_t)sizeof(float));
            }
            f32_src = (const float *)f32_tmp;
        }
        rc = litenpu_cpu_quantize_f32(
            f32_src,
            io_res->staging_host,
            (size_t)io_res->elem_count,
            eff_scale,
            eff_zp,
            (litenpu_dtype_t)info.dtype
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Input FP32 quantization failed", rc);
            return rc;
        }
    } else if (io_res->layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        sess_pack_layout_to_nhwc(in_view, io_res->staging_host, io_res->elem_bytes, io_res->layout_xform);
    } else {
        sess_pack_strided(in_view, io_res->staging_host, io_res->elem_count, io_res->elem_bytes);
    }

    run_in_out->data      = io_res->staging_host;
    run_in_out->byte_size = info.byte_size;
    run_in_out->bo_opt    = NULL;
    return LITENPU_OK;
}

static int sess_prepare_output_binding(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    bool                   for_async_out,
    size_t                *static_bump_off_io,
    litenpu_runner_out_t  *run_out_out,
    sess_io_res_t         *io_res)
{
    litenpu_io_info_t info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    rc = litenpu_runner_get_output_info(sess->runner, io_idx, &info);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "Failed to query runner output info", rc);
        return rc;
    }
    rc = sess_acquire_io_spec(
        sess, 1u, (uint8_t)io_idx, out_view, &info, for_async_out, static_bump_off_io, io_res);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(out_view);
    if (out_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        if (out_view->bo_offset == 0ULL) {
            run_out_out->bo_opt = out_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                out_view->bo,
                out_view->bo_offset,
                (uint64_t)info.byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create output BO subview", rc);
                return rc;
            }
            run_out_out->bo_opt = io_res->subview_bo;
        }
        run_out_out->data      = host_p;
        run_out_out->byte_size = info.byte_size;
        return LITENPU_OK;
    }

    if (out_view->bo == NULL &&
        sess_is_zero_copy_eligible(sess->dev, &sess->core_caps, out_view, &info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            io_res,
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

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        run_out_out->data      = host_p;
        run_out_out->byte_size = info.byte_size;
        run_out_out->bo_opt    = NULL;
    } else {
        run_out_out->data      = io_res->staging_host;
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
    uint8_t                layout_xform,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int rc;
    if (is_contig && !needs_quant && layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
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
        if (is_contig && layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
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
        if (layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
            sess_unpack_nhwc_to_layout(f32_dst, out_view, (uint32_t)sizeof(float), layout_xform);
        } else if (!is_contig) {
            sess_unpack_strided(f32_dst, out_view, elem_count, (uint32_t)sizeof(float));
        }
    } else if (layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        sess_unpack_nhwc_to_layout(staging_host, out_view, elem_bytes, layout_xform);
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
    sess_io_res_t in_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t out_res_static[LITENPU_SESSION_MAX_STATIC_IO];
    sess_io_res_t *in_res  = in_res_static;
    sess_io_res_t *out_res = out_res_static;
    size_t static_bump_off = 0u;
    uint32_t i;
    int rc = LITENPU_OK;

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
        return LITENPU_ERR_INVALID_ARG;
    }

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    litenpu_drv_memzero(in_res_static, sizeof(in_res_static));
    litenpu_drv_memzero(out_res_static, sizeof(out_res_static));

    if (num_in > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            sess_set_error(sess, "Too many inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        in_res = (sess_io_res_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_in * sizeof(sess_io_res_t),
            16u
        );
        if (in_res == NULL) {
            sess_set_error(sess, "Failed to allocate input tracking list", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(in_res, (size_t)num_in * sizeof(sess_io_res_t));
    }

    if (num_out > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            if (in_res != in_res_static && sess->dev->hooks.host_free != NULL) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_res);
            }
            sess_set_error(sess, "Too many outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        out_res = (sess_io_res_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(sess_io_res_t),
            16u
        );
        if (out_res == NULL) {
            if (in_res != in_res_static && sess->dev->hooks.host_free != NULL) {
                sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_res);
            }
            sess_set_error(sess, "Failed to allocate output tracking list", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(out_res, (size_t)num_out * sizeof(sess_io_res_t));
    }

    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(
            sess, i, &inputs[i], &static_bump_off, &run_ins[i], &in_res[i]);
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], false, &static_bump_off, &run_outs[i], &out_res[i]);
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
        const sess_io_res_t *r = &out_res[i];
        rc = sess_unpack_output_view(
            sess, i, &outputs[i], r->staging_host,
            r->is_contiguous, r->needs_quant, r->layout_xform,
            r->elem_count, r->elem_bytes
        );
        if (rc != LITENPU_OK) {
            goto done;
        }
    }

    sess->last_error[0] = '\0';

done:
    sess_release_io_res_list(sess->dev, in_res, num_in);
    sess_release_io_res_list(sess->dev, out_res, num_out);
    if (in_res != in_res_static && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, in_res);
    }
    if (out_res != out_res_static && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_res);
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
    sess_lock_session(sess);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        sess_unlock_session(sess);
        return LITENPU_ERR_NULL_PTR;
    }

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

static int sess_run_async_locked(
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
    size_t static_bump_off = 0u;
    uint32_t nslots;
    uint32_t probe;
    uint32_t i;
    uint32_t slot_idx = 0u;
    bool found_arena = false;
    int rc;

    litenpu_drv_memzero(handle_out, sizeof(*handle_out));
    if (slot_out != NULL) {
        *slot_out = NULL;
    }

    if (num_in != sess->model->num_inputs || num_out != sess->model->num_outputs) {
        sess_set_error(sess, "Input/output tensor count mismatch", LITENPU_ERR_INVALID_ARG);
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
        if (slot_out != NULL) {
            *slot_out = slot;
        }
        return LITENPU_OK;
    }

    nslots = litenpu_runner_num_arena_slots(sess->runner);
    if (nslots == 0u) {
        nslots = 1u;
    }
    for (probe = 0u; probe < nslots; ++probe) {
        uint32_t cand = (sess->async_rr_cursor + probe) % nslots;
        bool busy = false;
        uint32_t s;
        for (s = 0u; s < sess->async_slot_cap; ++s) {
            const sess_async_slot_t *as = &sess->async_slots[s];
            if (as != slot && as->in_use && !as->is_sync_fallback &&
                as->has_arena_slot && as->arena_slot_idx == cand) {
                busy = true;
                break;
            }
        }
        if (!busy) {
            slot_idx              = cand;
            slot->arena_slot_idx  = cand;
            slot->has_arena_slot  = true;
            sess->async_rr_cursor = (cand + 1u) % nslots;
            found_arena           = true;
            break;
        }
    }
    if (!found_arena) {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "All async arena slots are busy", LITENPU_ERR_BUSY);
        return LITENPU_ERR_BUSY;
    }

    if (num_in <= LITENPU_SESSION_MAX_STATIC_IO) {
        slot->ins = slot->static_ins;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        slot->ins = (sess_io_res_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_in * sizeof(sess_io_res_t),
            16u
        );
        if (slot->ins == NULL) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Failed to allocate async input tracking list", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(slot->ins, (size_t)num_in * sizeof(sess_io_res_t));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async inputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_in = num_in;

    if (num_out <= LITENPU_SESSION_MAX_STATIC_IO) {
        slot->outs = slot->static_outs;
    } else if (sess->dev->hooks.host_alloc != NULL) {
        slot->outs = (sess_io_res_t *)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(sess_io_res_t),
            16u
        );
        if (slot->outs == NULL) {
            sess_clear_async_slot(sess->dev, slot);
            sess_set_error(sess, "Failed to allocate async output tracking list", LITENPU_ERR_NO_MEM);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(slot->outs, (size_t)num_out * sizeof(sess_io_res_t));
    } else {
        sess_clear_async_slot(sess->dev, slot);
        sess_set_error(sess, "Too many async outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    slot->num_out = num_out;

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    for (i = 0u; i < num_in; ++i) {
        rc = sess_prepare_input_binding(
            sess, i, &inputs[i], &static_bump_off, &run_ins[i], &slot->ins[i]);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            return rc;
        }
    }

    for (i = 0u; i < num_out; ++i) {
        rc = sess_prepare_output_binding(
            sess, i, &outputs[i], true, &static_bump_off, &run_outs[i], &slot->outs[i]);
        if (rc != LITENPU_OK) {
            sess_clear_async_slot(sess->dev, slot);
            return rc;
        }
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
        return rc;
    }

    handle_out->handle_id = slot->handle_id;
    if (slot_out != NULL) {
        *slot_out = slot;
    }
    return LITENPU_OK;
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
    int rc;

    if (sess == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(handle_out, sizeof(*handle_out));

    sess_lock_session(sess);
    if ((num_in > 0u && inputs == NULL) || (num_out > 0u && outputs == NULL)) {
        sess_set_error(sess, "NULL inputs/outputs array", LITENPU_ERR_NULL_PTR);
        sess_unlock_session(sess);
        return LITENPU_ERR_NULL_PTR;
    }

    rc = sess_run_async_locked(
        sess, inputs, num_in, outputs, num_out, flags, prepare_only, handle_out, slot_out);
    sess_unlock_session(sess);
    return rc;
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

    {
        uint32_t eff_tmo  = (timeout_ms > 0u) ? timeout_ms : sess->cfg.timeout_ms;
        uint64_t hw_cyc   = 0ULL;
        uint64_t stl_cyc  = 0ULL;
        rc = litenpu_wait_with_stats(sess->dev, req_copy.fence, eff_tmo, &hw_cyc, &stl_cyc);
        if (rc == LITENPU_ERR_HAL_TIMEOUT) {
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
        if (rc == LITENPU_OK) {
            rc = litenpu_runner_finish_async(sess->runner, &req_copy, hw_cyc, stl_cyc, &local_stats);
        } else {
            req_copy.active = false;
        }
    }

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
            slot->outs[i].layout_xform,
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
            sess_lock_session(sess);
            sess_set_error(sess, "NULL argument in litenpu_session_run_batch", LITENPU_ERR_NULL_PTR);
            sess_unlock_session(sess);
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_items == 0u ||
        (flags & ~(LITENPU_BATCH_FLAG_DMA_COHERENT_IO |
                   LITENPU_BATCH_FLAG_SPREAD |
                   LITENPU_BATCH_FLAG_GROUP_WAIT)) != 0u) {
        sess_lock_session(sess);
        sess_set_error(sess, "Invalid num_items or flags in litenpu_session_run_batch", LITENPU_ERR_INVALID_ARG);
        sess_unlock_session(sess);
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
            litenpu_binding_table_t bt_copies[LITENPU_SESSION_MAX_ASYNC_SLOTS];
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
            litenpu_drv_memzero(bt_copies, sizeof(bt_copies));
            litenpu_drv_memzero(&group_fence, sizeof(group_fence));

            /* Lock session while preparing slots & copying bindings; `sess_lock -> dev_lock`. */
            sess_lock_session(sess);
            for (c = 0u; c < chunk; ++c) {
                const litenpu_batch_item_t *it = &items[offset + c];
                if ((it->num_in > 0u && it->inputs == NULL) ||
                    (it->num_out > 0u && it->outputs == NULL)) {
                    rc = LITENPU_ERR_NULL_PTR;
                    sess_set_error(sess, "NULL item inputs/outputs in litenpu_session_run_batch", rc);
                    break;
                }
                rc = sess_run_async_locked(
                    sess, it->inputs, it->num_in, it->outputs, it->num_out,
                    run_flags, true, &handles[c], &batch_slots[c]);
                if (rc != LITENPU_OK) {
                    break;
                }
                batch_slots[c]->waiting = true;
                rc = litenpu_sched_ensure_kernel_graph(
                    sess->dev, batch_slots[c]->runner_req.prepared_graph, &graph_handles[c]);
                if (rc != LITENPU_OK) {
                    sess_set_error(sess, "litenpu_sched_ensure_kernel_graph failed", rc);
                    break;
                }
                bt_copies[c] = batch_slots[c]->runner_req.prepared_bindings;
                bt_ptrs[c]   = (const void *)&bt_copies[c];
                prepared    += 1u;
            }
            if (rc != LITENPU_OK) {
                for (c = 0u; c < chunk; ++c) {
                    if (batch_slots[c] != NULL) {
                        batch_slots[c]->runner_req.active = false;
                        sess_clear_async_slot(sess->dev, batch_slots[c]);
                    }
                }
                sess_unlock_session(sess);
                return rc;
            }
            sess_unlock_session(sess);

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
                sess_set_error(sess, "submit_batch_ext failed", rc);
                sess_unlock_session(sess);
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
                sess_set_error(sess, "wait_fence_ext failed", rc);
                sess_unlock_session(sess);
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
                            sl->outs[oi].layout_xform,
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

#if defined(__linux__) && !defined(LITENPU_FREESTANDING) && !(defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0))
static bool sess_str_eq(const char *a, const char *b)
{
    size_t i = 0u;
    if (a == NULL || b == NULL) {
        return false;
    }
    while (a[i] != '\0' && b[i] != '\0') {
        if (a[i] != b[i]) {
            return false;
        }
        ++i;
    }
    return a[i] == b[i];
}
#endif

static int sess_open_delegate_device(const char *device_uri, litenpu_device_t **dev_out)
{
    static const char *const k_hw_uris[] = {
        "npu://",
        "uio://",
        "pcie://",
        "baremetal://"
    };
    size_t i;
    int rc = LITENPU_ERR_NOT_FOUND;

    if (device_uri != NULL && device_uri[0] != '\0') {
        return litenpu_open_uri(device_uri, NULL, dev_out);
    }
#if defined(__linux__) && !defined(LITENPU_FREESTANDING) && !(defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0))
    {
        const char *env_uri = getenv("LITENPU_DEVICE_URI");
        if (env_uri != NULL && env_uri[0] != '\0') {
            return litenpu_open_uri(env_uri, NULL, dev_out);
        }
    }
#endif
    for (i = 0u; i < (sizeof(k_hw_uris) / sizeof(k_hw_uris[0])); ++i) {
        rc = litenpu_open_uri(k_hw_uris[i], NULL, dev_out);
        if (rc == LITENPU_OK) {
            return LITENPU_OK;
        }
    }
#if defined(__linux__) && !defined(LITENPU_FREESTANDING) && !(defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0))
    {
        const char *allow_mock = getenv("LITENPU_ALLOW_MOCK_FALLBACK");
        if (sess_str_eq(allow_mock, "1")) {
            return litenpu_open_uri("mock://", NULL, dev_out);
        }
    }
#endif
    return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NOT_FOUND;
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
