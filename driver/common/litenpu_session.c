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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"

/* Freestanding Constants & Static Fallback Pools ----------------------------------------------- */

#define SESS_ETLT_MAGIC          0x544C5445u /* Little-endian "ETLT" */
#define SESS_ETLT_HEADER_BYTES   16u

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
    sess_shape_cache_entry_t  shape_cache[LITENPU_SESSION_SHAPE_CACHE];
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
    litenpu_drv_spin_init(&s->spin);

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
    if (view->data == NULL) {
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
    const uint8_t *src_base = (const uint8_t *)view->data;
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
    uint8_t *dst_base = (uint8_t *)view->data;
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

/* Session Inference Execution (`litenpu_session_run`) ------------------------------------------ */

int litenpu_session_run(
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
    uint32_t i;
    int rc = LITENPU_OK;

    if (sess == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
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

    run_ins  = (sess->dyn_run_ins != NULL)  ? sess->dyn_run_ins  : sess->static_run_ins;
    run_outs = (sess->dyn_run_outs != NULL) ? sess->dyn_run_outs : sess->static_run_outs;

    if (num_out > LITENPU_SESSION_MAX_STATIC_IO) {
        if (sess->dev->hooks.host_alloc == NULL) {
            sess_set_error(sess, "Too many outputs without host_alloc", LITENPU_ERR_POOL_EXHAUSTED);
            sess_unlock_session(sess);
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        out_entries_ptr = (sess_shape_cache_entry_t **)sess->dev->hooks.host_alloc(
            sess->dev->hooks.user_ctx,
            (size_t)num_out * sizeof(sess_shape_cache_entry_t *),
            16u
        );
        if (out_entries_ptr == NULL) {
            sess_set_error(sess, "Failed to allocate output cache pointer list", LITENPU_ERR_NO_MEM);
            sess_unlock_session(sess);
            return LITENPU_ERR_NO_MEM;
        }
    }

    /* 1. Prepare all input bindings (zero-copy / direct / strided pack / FP32 quantize) */
    for (i = 0u; i < num_in; ++i) {
        litenpu_io_info_t info;
        sess_shape_cache_entry_t *e = NULL;

        rc = litenpu_runner_get_input_info(sess->runner, i, &info);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Failed to query runner input info", rc);
            goto done;
        }
        rc = sess_acquire_cache_entry(sess, 0u, (uint8_t)i, &inputs[i], &info, &e);
        if (rc != LITENPU_OK) {
            goto done;
        }

        if (sess_is_zero_copy_eligible(&sess->core_caps, &inputs[i], &info, e)) {
            litenpu_bo_t *ext_bo = NULL;
            rc = sess_import_or_reuse_ext_bo(
                sess,
                e,
                LITENPU_BO_INPUT,
                inputs[i].data,
                inputs[i].phys_addr,
                info.byte_size,
                &ext_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Zero-copy input BO import failed", rc);
                goto done;
            }
            run_ins[i].data      = inputs[i].data;
            run_ins[i].byte_size = info.byte_size;
            run_ins[i].bo_opt    = ext_bo;
        } else if (e->is_contiguous && !e->needs_quant) {
            run_ins[i].data      = inputs[i].data;
            run_ins[i].byte_size = info.byte_size;
            run_ins[i].bo_opt    = NULL;
        } else if (e->needs_quant) {
            float eff_scale = 0.0f;
            int32_t eff_zp = 0;
            const float *f32_src;

            rc = sess_resolve_quant_params(&inputs[i], &info, &eff_scale, &eff_zp);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
                goto done;
            }
            if (e->is_contiguous) {
                f32_src = (const float *)inputs[i].data;
            } else {
                size_t q_aligned = sess_align_up_size((size_t)info.byte_size, (size_t)LITENPU_ALIGN_BYTES);
                void *f32_tmp = (uint8_t *)e->staging_host + q_aligned;
                sess_pack_strided(&inputs[i], f32_tmp, e->elem_count, (uint32_t)sizeof(float));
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
                goto done;
            }
            run_ins[i].data      = e->staging_host;
            run_ins[i].byte_size = info.byte_size;
            run_ins[i].bo_opt    = NULL;
        } else {
            sess_pack_strided(&inputs[i], e->staging_host, e->elem_count, e->elem_bytes);
            run_ins[i].data      = e->staging_host;
            run_ins[i].byte_size = info.byte_size;
            run_ins[i].bo_opt    = NULL;
        }
    }

    /* 2. Prepare all output bindings */
    for (i = 0u; i < num_out; ++i) {
        litenpu_io_info_t info;
        sess_shape_cache_entry_t *e = NULL;

        rc = litenpu_runner_get_output_info(sess->runner, i, &info);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Failed to query runner output info", rc);
            goto done;
        }
        rc = sess_acquire_cache_entry(sess, 1u, (uint8_t)i, &outputs[i], &info, &e);
        if (rc != LITENPU_OK) {
            goto done;
        }
        out_entries_ptr[i] = e;

        if (sess_is_zero_copy_eligible(&sess->core_caps, &outputs[i], &info, e)) {
            litenpu_bo_t *ext_bo = NULL;
            rc = sess_import_or_reuse_ext_bo(
                sess,
                e,
                LITENPU_BO_OUTPUT,
                outputs[i].data,
                outputs[i].phys_addr,
                info.byte_size,
                &ext_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Zero-copy output BO import failed", rc);
                goto done;
            }
            run_outs[i].data      = outputs[i].data;
            run_outs[i].byte_size = info.byte_size;
            run_outs[i].bo_opt    = ext_bo;
        } else if (e->is_contiguous && !e->needs_quant) {
            run_outs[i].data      = outputs[i].data;
            run_outs[i].byte_size = info.byte_size;
            run_outs[i].bo_opt    = NULL;
        } else {
            run_outs[i].data      = e->staging_host;
            run_outs[i].byte_size = info.byte_size;
            run_outs[i].bo_opt    = NULL;
        }
    }

    /* 3. Execute graph via shared L3 runner */
    rc = litenpu_runner_run_multi(sess->runner, run_ins, num_in, run_outs, num_out, stats_out);
    if (rc != LITENPU_OK) {
        sess_set_error(sess, "litenpu_runner_run_multi failed", rc);
        goto done;
    }

    /* 4. Unpack / dequantize staged outputs back into caller tensor views */
    for (i = 0u; i < num_out; ++i) {
        sess_shape_cache_entry_t *e = out_entries_ptr[i];
        if (e->is_contiguous && !e->needs_quant) {
            continue;
        }
        if (e->needs_quant) {
            litenpu_io_info_t info;
            float eff_scale = 0.0f;
            int32_t eff_zp = 0;
            float *f32_dst;

            rc = litenpu_runner_get_output_info(sess->runner, i, &info);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to query output info for dequantize", rc);
                goto done;
            }
            rc = sess_resolve_quant_params(&outputs[i], &info, &eff_scale, &eff_zp);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 output", rc);
                goto done;
            }
            if (e->is_contiguous) {
                f32_dst = (float *)outputs[i].data;
            } else {
                size_t q_aligned = sess_align_up_size((size_t)info.byte_size, (size_t)LITENPU_ALIGN_BYTES);
                f32_dst = (float *)((uint8_t *)e->staging_host + q_aligned);
            }
            rc = litenpu_cpu_dequantize_f32(
                e->staging_host,
                f32_dst,
                (size_t)e->elem_count,
                eff_scale,
                eff_zp,
                (litenpu_dtype_t)info.dtype
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Output FP32 dequantization failed", rc);
                goto done;
            }
            if (!e->is_contiguous) {
                sess_unpack_strided(f32_dst, &outputs[i], e->elem_count, (uint32_t)sizeof(float));
            }
        } else {
            sess_unpack_strided(e->staging_host, &outputs[i], e->elem_count, e->elem_bytes);
        }
    }

    sess->last_error[0] = '\0';

done:
    if (out_entries_ptr != out_entries && sess->dev->hooks.host_free != NULL) {
        sess->dev->hooks.host_free(sess->dev->hooks.user_ctx, out_entries_ptr);
    }
    sess_unlock_session(sess);
    return rc;
}

/* Baremetal Batch Convenience API -------------------------------------------------------------- */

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
    uint32_t b;
    int rc = LITENPU_OK;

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

    litenpu_drv_memzero(&agg, sizeof(agg));
    sess_lock_session(sess);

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

        agg.elapsed_us          += frame.elapsed_us;
        agg.hw_cycles           += frame.hw_cycles;
        agg.stall_cycles        += frame.stall_cycles;
        agg.logical_ops         += frame.logical_ops;
        agg.padded_ops          += frame.padded_ops;
        agg.total_layers         = frame.total_layers;
        agg.hw_layers            = frame.hw_layers;
        agg.cpu_fallback_layers  = frame.cpu_fallback_layers;
    }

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
