/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 internal shared state, zero-malloc static pool constants,
 * cross-unit lifecycle hooks, and mock backend configuration / fault-injection helpers.
 */

#ifndef LITENPU_DRV_INTERNAL_H
#define LITENPU_DRV_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_runtime_config.h"
#include "litenpu_pool.h"
#include "litenpu_backend.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_loader.h"
#include "litenpu_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Phase 4 v6-only Runtime Load / Metadata Helpers ---------------------------------------------- */

/* Defined later in this header; forward-declared for the helpers below. */
static inline void litenpu_drv_memzero(void *dst, size_t n);
static inline void litenpu_drv_memset(void *dst, uint8_t value, size_t n);
static inline void litenpu_drv_memcpy(void *dst, const void *src, size_t n);

#define LITENPU_V6_LCP2_MAGIC             0x3250434Cu /* "LCP2" */
#define LITENPU_V6_LCP2_VERSION           2u
#define LITENPU_V6_LCP2_HEADER_BYTES      64u
#define LITENPU_V6_OP_RECORD_BYTES        128u
#define LITENPU_V6_IO_RECORD_BYTES        64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t record_count;
    uint32_t weights_offset;
    uint32_t weights_size;
    uint32_t epilogue_offset;
    uint32_t epilogue_size;
    uint32_t params_offset;
    uint32_t params_size;
    uint32_t aux_offset;
    uint32_t aux_size;
    uint32_t op_records_offset;
    uint32_t op_records_size;
    uint32_t io_records_offset;
    uint32_t io_records_size;
    uint32_t total_size;
} litenpu_v6_constants_header_t;

typedef struct {
    uint8_t  direction;
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
    float    scale;
    uint32_t shape[4];
    char     name[24];
    uint8_t  layout;
    uint8_t  prepack_kind;
    uint8_t  prepack_pad_value;
    uint8_t  prepack_flags;
} litenpu_v6_io_record_t;

static inline uint16_t litenpu_v6_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t litenpu_v6_rd32(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) |
           (((uint32_t)p[3]) << 24);
}

static inline uint64_t litenpu_v6_rd64(const uint8_t *p)
{
    return (uint64_t)litenpu_v6_rd32(p) |
           ((uint64_t)litenpu_v6_rd32(p + 4) << 32);
}

/* Derive the expected 7-field hardware geometry fingerprint from one core's caps. */
static inline int litenpu_v6_geometry_from_caps(
    const litenpu_core_caps_t *caps,
    lp_hw_geometry_t          *geom_out)
{
    uint64_t dma_bits;
    uint64_t onchip;

    if (caps == NULL || geom_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (caps->abi_version != (uint8_t)LITENPU_HW_ABI_VERSION) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (caps->tile_m == 0u || caps->tile_n == 0u || caps->tile_k == 0u ||
        caps->simd_k == 0u || caps->lanes_n == 0u || caps->dma_bytes == 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if ((caps->tile_k % caps->simd_k) != 0u ||
        (caps->tile_n % caps->lanes_n) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    dma_bits = (uint64_t)caps->dma_bytes * 8ULL;
    onchip   = caps->onchip_bytes;
    if (dma_bits > 0xFFFFFFFFULL || onchip > 0xFFFFFFFFULL) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    litenpu_drv_memzero(geom_out, sizeof(*geom_out));
    geom_out->tile_m             = (uint32_t)caps->tile_m;
    geom_out->tile_n             = (uint32_t)caps->tile_n;
    geom_out->tile_k             = (uint32_t)caps->tile_k;
    geom_out->simd_k             = (uint32_t)caps->simd_k;
    geom_out->lanes_n            = (uint32_t)caps->lanes_n;
    geom_out->dma_bus_width      = (uint32_t)dma_bits;
    geom_out->onchip_arena_bytes = (uint32_t)onchip;
    geom_out->reserved           = 0u;
    geom_out->hash               = lp_hw_geometry_compute_hash(geom_out);
    return LITENPU_OK;
}

/* Rebase all immutable raw views after the package blob has been copied. */
static inline void litenpu_v6_rebase_views(
    lp_loaded_package_t *view,
    const uint8_t       *new_base)
{
    uintptr_t delta;
    const uint8_t *old_base;

    if (view == NULL || new_base == NULL || view->pkg == NULL ||
        view->pkg == new_base) {
        return;
    }
    old_base = view->pkg;
    delta = (uintptr_t)new_base - (uintptr_t)old_base;
#define LITENPU_V6_REBASE_PTR(field) \
    do { \
        if (view->field != NULL) { \
            view->field = (const uint8_t *)((uintptr_t)view->field + delta); \
        } \
    } while (0)
    view->pkg = new_base;
    LITENPU_V6_REBASE_PTR(tensors_raw);
    LITENPU_V6_REBASE_PTR(steps_raw);
    LITENPU_V6_REBASE_PTR(waits_raw);
    LITENPU_V6_REBASE_PTR(access_raw);
    LITENPU_V6_REBASE_PTR(stage_raw);
    LITENPU_V6_REBASE_PTR(buffers_raw);
    LITENPU_V6_REBASE_PTR(templates_raw);
    LITENPU_V6_REBASE_PTR(relocs_raw);
    LITENPU_V6_REBASE_PTR(names_raw);
    LITENPU_V6_REBASE_PTR(constants_raw);
#undef LITENPU_V6_REBASE_PTR
}

/*
 * Validate and decode the v6 LCP2 CONSTANTS directory (contract schema v2) and
 * expose the V6IoRecord array location. An empty CONSTANTS section is accepted
 * only when the plan declares zero IO records (minimal schema-only packages).
 */
static inline int litenpu_v6_parse_constants_header(
    const lp_loaded_package_t      *pkg,
    litenpu_v6_constants_header_t  *out)
{
    const uint8_t *raw;
    uint32_t       total;
    uint64_t       op_size;
    uint64_t       io_count;
    uint32_t       offs[6];
    uint32_t       sizes[6];
    uint32_t       i;
    uint32_t       j;

    if (pkg == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (pkg->constants_bytes == 0u) {
        if (pkg->plan.num_io != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        return LITENPU_OK;
    }
    raw = pkg->constants_raw;
    if (raw == NULL || pkg->constants_bytes < LITENPU_V6_LCP2_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    out->magic            = litenpu_v6_rd32(raw + 0u);
    out->version          = litenpu_v6_rd32(raw + 4u);
    out->record_count     = litenpu_v6_rd32(raw + 8u);
    out->weights_offset   = litenpu_v6_rd32(raw + 12u);
    out->weights_size     = litenpu_v6_rd32(raw + 16u);
    out->epilogue_offset  = litenpu_v6_rd32(raw + 20u);
    out->epilogue_size    = litenpu_v6_rd32(raw + 24u);
    out->params_offset    = litenpu_v6_rd32(raw + 28u);
    out->params_size      = litenpu_v6_rd32(raw + 32u);
    out->aux_offset       = litenpu_v6_rd32(raw + 36u);
    out->aux_size         = litenpu_v6_rd32(raw + 40u);
    out->op_records_offset = litenpu_v6_rd32(raw + 44u);
    out->op_records_size  = litenpu_v6_rd32(raw + 48u);
    out->io_records_offset = litenpu_v6_rd32(raw + 52u);
    out->io_records_size  = litenpu_v6_rd32(raw + 56u);
    out->total_size       = litenpu_v6_rd32(raw + 60u);

    if (out->magic != LITENPU_V6_LCP2_MAGIC ||
        out->version != LITENPU_V6_LCP2_VERSION) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    total = out->total_size;
    if (total != pkg->constants_bytes ||
        total < LITENPU_V6_LCP2_HEADER_BYTES ||
        (total % (uint32_t)LP_PKG_ALIGNMENT) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    offs[0]  = out->weights_offset;   sizes[0] = out->weights_size;
    offs[1]  = out->epilogue_offset;  sizes[1] = out->epilogue_size;
    offs[2]  = out->params_offset;    sizes[2] = out->params_size;
    offs[3]  = out->aux_offset;       sizes[3] = out->aux_size;
    offs[4]  = out->op_records_offset; sizes[4] = out->op_records_size;
    offs[5]  = out->io_records_offset; sizes[5] = out->io_records_size;
    for (i = 0u; i < 6u; ++i) {
        if (offs[i] < LITENPU_V6_LCP2_HEADER_BYTES ||
            (offs[i] % (uint32_t)LP_PKG_ALIGNMENT) != 0u ||
            (sizes[i] % (uint32_t)LP_PKG_ALIGNMENT) != 0u ||
            (uint64_t)offs[i] + (uint64_t)sizes[i] > (uint64_t)total) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    for (i = 0u; i < 6u; ++i) {
        if (sizes[i] == 0u) {
            continue;
        }
        for (j = i + 1u; j < 6u; ++j) {
            uint64_t si;
            uint64_t ei;
            uint64_t sj;
            uint64_t ej;
            if (sizes[j] == 0u) {
                continue;
            }
            si = (uint64_t)offs[i];
            ei = si + (uint64_t)sizes[i];
            sj = (uint64_t)offs[j];
            ej = sj + (uint64_t)sizes[j];
            if (si < ej && sj < ei) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    op_size = (uint64_t)out->record_count * (uint64_t)LITENPU_V6_OP_RECORD_BYTES;
    if (op_size != (uint64_t)out->op_records_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (out->record_count != pkg->plan.step_count) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if ((out->io_records_size % LITENPU_V6_IO_RECORD_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    io_count = (uint64_t)(out->io_records_size / LITENPU_V6_IO_RECORD_BYTES);
    if (io_count != (uint64_t)pkg->plan.num_io) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

static inline int litenpu_v6_validate_utf8(const uint8_t *s, uint32_t len)
{
    uint32_t i = 0u;
    while (i < len) {
        uint8_t  b = s[i];
        uint32_t need;
        uint32_t j;
        if (b < 0x80u) {
            i += 1u;
            continue;
        } else if ((b & 0xE0u) == 0xC0u) {
            if (b < 0xC2u) {
                return 0;
            }
            need = 1u;
        } else if ((b & 0xF0u) == 0xE0u) {
            need = 2u;
        } else if ((b & 0xF8u) == 0xF0u) {
            if (b > 0xF4u) {
                return 0;
            }
            need = 3u;
        } else {
            return 0;
        }
        if (i + need >= len) {
            return 0;
        }
        for (j = 1u; j <= need; ++j) {
            if ((s[i + j] & 0xC0u) != 0x80u) {
                return 0;
            }
        }
        i += 1u + need;
    }
    return 1;
}

/* Decode one 64-byte v6 V6IoRecord from the LCP2 io_records region. */
static inline int litenpu_v6_read_io_record(
    const lp_loaded_package_t      *pkg,
    const litenpu_v6_constants_header_t *ch,
    uint32_t                        index,
    litenpu_v6_io_record_t         *out)
{
    const uint8_t *raw;
    uint64_t       off;
    uint32_t       io_count;
    uint32_t       i;
    bool           seen_nul = false;

    if (pkg == NULL || ch == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(out, sizeof(*out));
    if (pkg->constants_raw == NULL || ch->io_records_size == 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    io_count = ch->io_records_size / LITENPU_V6_IO_RECORD_BYTES;
    if (index >= io_count) {
        return LITENPU_ERR_BOUNDS;
    }
    off = (uint64_t)ch->io_records_offset +
          (uint64_t)index * (uint64_t)LITENPU_V6_IO_RECORD_BYTES;
    if (off + (uint64_t)LITENPU_V6_IO_RECORD_BYTES > (uint64_t)pkg->constants_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    raw = pkg->constants_raw + (uint32_t)off;
    out->direction        = raw[0];
    out->dtype            = raw[1];
    out->ndim             = raw[3];
    out->arena_offset     = litenpu_v6_rd32(raw + 4u);
    out->byte_size        = litenpu_v6_rd32(raw + 8u);
    out->row_stride_bytes = litenpu_v6_rd32(raw + 12u);
    litenpu_drv_memcpy(&out->scale, raw + 16u, 4u);
    out->shape[0]         = litenpu_v6_rd32(raw + 20u);
    out->shape[1]         = litenpu_v6_rd32(raw + 24u);
    out->shape[2]         = litenpu_v6_rd32(raw + 28u);
    out->shape[3]         = litenpu_v6_rd32(raw + 32u);
    for (i = 0u; i < 24u; ++i) {
        out->name[i] = (char)raw[36u + i];
    }
    out->layout            = raw[60];
    out->prepack_kind      = raw[61];
    out->prepack_pad_value = raw[62];
    out->prepack_flags     = raw[63];

    if (out->direction > (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (out->dtype < (uint8_t)LITENPU_DTYPE_INT8 ||
        out->dtype > (uint8_t)LITENPU_DTYPE_FP32) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (out->ndim == 0u || out->ndim > 4u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = 0u; i < 24u; ++i) {
        if (seen_nul) {
            if (out->name[i] != '\0') {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        } else if (out->name[i] == '\0') {
            seen_nul = true;
        }
    }
    {
        uint32_t name_len = 0u;
        while (name_len < 24u && out->name[name_len] != '\0') {
            ++name_len;
        }
        if (litenpu_v6_validate_utf8((const uint8_t *)out->name, name_len) == 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    if (out->dtype == (uint8_t)LITENPU_DTYPE_UINT8 ||
        out->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
        out->zp = (int8_t)(uint8_t)raw[2];
    } else {
        int z = (raw[2] >= 128u) ? ((int)raw[2] - 256) : (int)raw[2];
        out->zp = (int8_t)z;
    }
    if ((uint64_t)out->arena_offset + (uint64_t)out->byte_size >
        (uint64_t)pkg->plan.total_arena_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

/*
 * Shared Phase 4 model/runner package admission helper: selects a matching core
 * (preferred core, or first cap-compatible core when `LITENPU_CORE_ANY`), validates
 * the v6 package with `lp_pkg_load_and_validate_ctx()` using all 7 device geometry
 * fields, effective available features (`core_caps.feature_mask &
 * device_info.feature_mask`), device dtype mask, per-core on-chip capacity, and
 * `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` full-config generated descriptor
 * validation, then runs `lp_pkg_check_admission()` against device memory info +
 * the selected core's on-chip capacity. Phase 5 owns context workspace/BO
 * ownership; this helper charges only immutable model residency at load/create.
 */
static inline int litenpu_drv_v6_load_for_device_impl(
    litenpu_device_t      *dev,
    const void            *pkg_blob,
    size_t                 pkg_bytes,
    uint32_t               preferred_core,
    lp_loaded_package_t   *loaded_out,
    litenpu_core_caps_t   *caps_out,
    uint32_t              *core_out,
    lp_load_diag_t        *diag_out,
    bool                   check_admission)
{
    litenpu_device_info_t dinfo;
    uint32_t              num_cores;
    uint32_t              attempts;
    uint32_t              a;
    int                   first_rc = LITENPU_ERR_INVALID_ARG;
    lp_load_diag_t        first_diag;
    bool                  have_first = false;
    int                   rc;

    if (dev == NULL || pkg_blob == NULL || loaded_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(loaded_out, sizeof(*loaded_out));
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)0xFFFFFFFFu) {
        return LITENPU_ERR_BOUNDS;
    }
#endif
    if (diag_out != NULL) {
        litenpu_drv_memzero(diag_out, sizeof(*diag_out));
    }
    litenpu_drv_memzero(&first_diag, sizeof(first_diag));
    litenpu_drv_memzero(&dinfo, sizeof(dinfo));

    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (preferred_core != LITENPU_CORE_ANY && preferred_core >= num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        return rc;
    }

    attempts = (preferred_core == LITENPU_CORE_ANY) ? num_cores : 1u;
    for (a = 0u; a < attempts; ++a) {
        uint32_t             core = (preferred_core == LITENPU_CORE_ANY)
                                        ? a
                                        : preferred_core;
        litenpu_core_caps_t  cc;
        lp_hw_geometry_t     geom;
        uint32_t             avail_features;
        lp_loaded_package_t  tmp;
        lp_load_diag_t       diag;

        litenpu_drv_memzero(&cc, sizeof(cc));
        litenpu_drv_memzero(&diag, sizeof(diag));
        rc = litenpu_get_core_caps(dev, core, &cc);
        if (rc != LITENPU_OK) {
            if (!have_first) {
                first_rc = rc;
                have_first = true;
            }
            continue;
        }
        rc = litenpu_v6_geometry_from_caps(&cc, &geom);
        if (rc == LITENPU_OK) {
            lp_plan_validation_context_t vctx;

            avail_features = cc.feature_mask & dinfo.feature_mask;
            litenpu_drv_memzero(&vctx, sizeof(vctx));
            vctx.hw_geometry = geom;
            vctx.available_features = avail_features;
            vctx.dtype_mask = cc.dtype_mask;
            vctx.onchip_bytes = cc.onchip_bytes;
            vctx.flags = LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG;
            rc = lp_pkg_load_and_validate_ctx(
                pkg_blob,
                (uint32_t)pkg_bytes,
                &vctx,
                &tmp,
                &diag);
            if (rc == LITENPU_OK) {
                if (check_admission) {
                    rc = lp_pkg_check_admission(
                        &tmp,
                        dinfo.mem_total_bytes,
                        dinfo.mem_free_bytes,
                        cc.onchip_bytes,
                        &diag);
                } else {
                    litenpu_drv_memzero(&diag, sizeof(diag));
                }
                if (rc == LITENPU_OK) {
                    *loaded_out = tmp;
                    if (caps_out != NULL) {
                        *caps_out = cc;
                    }
                    if (core_out != NULL) {
                        *core_out = core;
                    }
                    if (diag_out != NULL) {
                        *diag_out = diag;
                    }
                    return LITENPU_OK;
                }
            }
        } else {
            diag.code = rc;
        }
        if (!have_first) {
            first_rc = rc;
            first_diag = diag;
            have_first = true;
        }
        if (rc != LITENPU_ERR_HW_CAPS_MISMATCH &&
            rc != LITENPU_ERR_ARENA_TOO_SMALL &&
            rc != LITENPU_ERR_NO_MEM) {
            /* Package/schema/ABI failure is core-independent: fail immediately. */
            if (diag_out != NULL) {
                *diag_out = diag;
            }
            return rc;
        }
    }
    if (diag_out != NULL) {
        *diag_out = first_diag;
    }
    return first_rc;
}

/*
 * Validate/select a device-compatible core without reading mutable device
 * memory budget (safe to run outside the admission transaction and without
 * calling host callbacks under the admission lock).
 */
static inline int litenpu_drv_v6_validate_for_device(
    litenpu_device_t      *dev,
    const void            *pkg_blob,
    size_t                 pkg_bytes,
    uint32_t               preferred_core,
    lp_loaded_package_t   *loaded_out,
    litenpu_core_caps_t   *caps_out,
    uint32_t              *core_out,
    lp_load_diag_t        *diag_out)
{
    return litenpu_drv_v6_load_for_device_impl(
        dev, pkg_blob, pkg_bytes, preferred_core,
        loaded_out, caps_out, core_out, diag_out, false);
}

/*
 * Admission check for an already validated package/core. MUST be called while
 * holding `litenpu_dev_admission_lock(dev)` when the caller will allocate BOs
 * before releasing it.
 */
static inline int litenpu_drv_v6_admit_for_device(
    litenpu_device_t         *dev,
    const lp_loaded_package_t *pkg,
    const litenpu_core_caps_t *core_caps,
    lp_load_diag_t           *diag_out)
{
    litenpu_device_info_t dinfo;
    int rc;

    if (dev == NULL || pkg == NULL || core_caps == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(&dinfo, sizeof(dinfo));
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        if (diag_out != NULL) {
            litenpu_drv_memzero(diag_out, sizeof(*diag_out));
            diag_out->code = rc;
        }
        return rc;
    }
    return lp_pkg_check_admission(
        pkg,
        dinfo.mem_total_bytes,
        dinfo.mem_free_bytes,
        core_caps->onchip_bytes,
        diag_out);
}

static inline int litenpu_drv_v6_load_for_device(
    litenpu_device_t      *dev,
    const void            *pkg_blob,
    size_t                 pkg_bytes,
    uint32_t               preferred_core,
    lp_loaded_package_t   *loaded_out,
    litenpu_core_caps_t   *caps_out,
    uint32_t              *core_out,
    lp_load_diag_t        *diag_out)
{
    return litenpu_drv_v6_load_for_device_impl(
        dev, pkg_blob, pkg_bytes, preferred_core,
        loaded_out, caps_out, core_out, diag_out, true);
}

/* Built-In Zero-Malloc Static Fallback Pool Capacities ----------------------------------------- */

#ifndef LITENPU_DEFAULT_MAX_DEVICES
#define LITENPU_DEFAULT_MAX_DEVICES   4u
#endif

#ifndef LITENPU_DEFAULT_BO_SLOTS
#define LITENPU_DEFAULT_BO_SLOTS      128u
#endif

#ifndef LITENPU_DEFAULT_JOB_SLOTS
#define LITENPU_DEFAULT_JOB_SLOTS     128u
#endif

#ifndef LITENPU_MAX_BACKEND_SCHEMES
#define LITENPU_MAX_BACKEND_SCHEMES   8u
#endif

#ifndef LITENPU_DEFERRED_QUEUE_CAP
#define LITENPU_DEFERRED_QUEUE_CAP    16u
#endif

#ifndef LITENPU_DEFERRED_DESC_CAP
#define LITENPU_DEFERRED_DESC_CAP     1024u
#endif

#ifndef LITENPU_DEFAULT_DYN_BO_SLOTS
#define LITENPU_DEFAULT_DYN_BO_SLOTS  256u
#endif

#ifndef LITENPU_DEFAULT_DYN_JOB_SLOTS
#define LITENPU_DEFAULT_DYN_JOB_SLOTS 256u
#endif

#ifndef LITENPU_DEFAULT_DYN_DEF_QUEUE
#define LITENPU_DEFAULT_DYN_DEF_QUEUE 64u
#endif

#ifndef LITENPU_DEFAULT_WAIT_TIMEOUT_MS
#define LITENPU_DEFAULT_WAIT_TIMEOUT_MS 5000u
#endif

/*
 * Fixed per-device scheduler pin-set table capacity. Each set pins up to
 * `LITENPU_NUM_BINDABLE_SPACES` (7) unique BO refs gathered from a job's binding table.
 * Configurable; default 64 keeps the bare-metal static device pool within 16 KiB.
 */
#ifndef LITENPU_SCHED_PIN_SETS
#define LITENPU_SCHED_PIN_SETS        64u
#endif

#define LITENPU_SCHED_PIN_SET_WORDS \
    ((((uint32_t)LITENPU_SCHED_PIN_SETS) + 31u) / 32u)

/* Bounded inline free-slot bitmaps (fallback linear scan when pool exceeds capacity). */
#ifndef LITENPU_BO_FREE_BITMAP_SLOTS
#define LITENPU_BO_FREE_BITMAP_SLOTS  256u
#endif
#define LITENPU_BO_FREE_BITMAP_WORDS \
    ((((uint32_t)LITENPU_BO_FREE_BITMAP_SLOTS) + 31u) / 32u)

#ifndef LITENPU_JOB_ACTIVE_BITMAP_SLOTS
#define LITENPU_JOB_ACTIVE_BITMAP_SLOTS 256u
#endif
#define LITENPU_JOB_ACTIVE_BITMAP_WORDS \
    ((((uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) + 31u) / 32u)

/* Job Slot Internal Dispatch State (`litenpu_sched_job_slot_t.reserved[0]`) -------------------- */

#define LITENPU_JOB_SLOT_DISPATCHED   0u
#define LITENPU_JOB_SLOT_QUEUED       1u
#define LITENPU_JOB_SLOT_STREAMING    2u

/* Freestanding Atomic Spinlock (Zero OS Headers, TSAN-Clean on Host, Safe on `rv32im`) --------- */

static inline void litenpu_drv_spin_init(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELAXED);
#else
    *sp = 0u;
#endif
}

static inline void litenpu_drv_spin_lock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    while (__atomic_exchange_n(sp, 1u, __ATOMIC_ACQUIRE) != 0u) {
        while (__atomic_load_n(sp, __ATOMIC_RELAXED) != 0u) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
#else
    (void)sp;
#endif
}

static inline void litenpu_drv_spin_unlock(uint32_t *sp)
{
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    __atomic_store_n(sp, 0u, __ATOMIC_RELEASE);
#else
    (void)sp;
#endif
}

/* Freestanding Memory & ASCII Helpers (Zero `<string.h>` Dependency) --------------------------- */

#if defined(__GNUC__) || defined(__clang__)
typedef uintptr_t litenpu_drv_word_alias_t __attribute__((__may_alias__));
#else
typedef uintptr_t litenpu_drv_word_alias_t;
#endif

static inline void litenpu_drv_memzero(void *dst, size_t n)
{
    uint8_t  *d = (uint8_t *)dst;
    uintptr_t a = (uintptr_t)d;
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);

    if (dst == NULL || n == 0u) {
        return;
    }
    while (i < n && ((a + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
        d[i] = 0u;
        ++i;
    }
    while (i <= n && (n - i) >= w) {
        *(litenpu_drv_word_alias_t *)(void *)(d + i) = (litenpu_drv_word_alias_t)0u;
        i += w;
    }
    while (i < n) {
        d[i] = 0u;
        ++i;
    }
}

static inline void litenpu_drv_memset(void *dst, uint8_t value, size_t n)
{
    uint8_t  *d = (uint8_t *)dst;
    uintptr_t a = (uintptr_t)d;
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);
    uintptr_t word;

    if (dst == NULL || n == 0u || value == 0u) {
        if (dst != NULL && n > 0u) {
            litenpu_drv_memzero(dst, n);
        }
        return;
    }
    word = (uintptr_t)value *
           ((~(uintptr_t)0u) / (uintptr_t)0xFFu);
    while (i < n && ((a + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
        d[i] = value;
        ++i;
    }
    while (i <= n && (n - i) >= w) {
        *(litenpu_drv_word_alias_t *)(void *)(d + i) = (litenpu_drv_word_alias_t)word;
        i += w;
    }
    while (i < n) {
        d[i] = value;
        ++i;
    }
}

static inline void litenpu_drv_memcpy_fwd(
    uint8_t       *d,
    const uint8_t *s,
    size_t         n)
{
    uintptr_t da = (uintptr_t)d;
    uintptr_t sa = (uintptr_t)s;
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);

    if (((da ^ sa) & (uintptr_t)(w - 1u)) == 0u) {
        while (i < n && ((da + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
            d[i] = s[i];
            ++i;
        }
        while (i <= n && (n - i) >= w) {
            litenpu_drv_word_alias_t v =
                *(const litenpu_drv_word_alias_t *)(const void *)(s + i);
            *(litenpu_drv_word_alias_t *)(void *)(d + i) = v;
            i += w;
        }
    }
    while (i < n) {
        d[i] = s[i];
        ++i;
    }
}

static inline void litenpu_drv_memcpy_bwd(
    uint8_t       *d,
    const uint8_t *s,
    size_t         n)
{
    uintptr_t da = (uintptr_t)d;
    uintptr_t sa = (uintptr_t)s;
    size_t    i = n;
    size_t    w = sizeof(uintptr_t);

    if (((da ^ sa) & (uintptr_t)(w - 1u)) == 0u) {
        while (i > 0u && ((da + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
            --i;
            d[i] = s[i];
        }
        while (i >= w && i <= n) {
            litenpu_drv_word_alias_t v;
            i -= w;
            v = *(const litenpu_drv_word_alias_t *)(const void *)(s + i);
            *(litenpu_drv_word_alias_t *)(void *)(d + i) = v;
        }
    }
    while (i > 0u) {
        --i;
        d[i] = s[i];
    }
}

static inline void litenpu_drv_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    uintptr_t      da;
    uintptr_t      sa;
    size_t         i;

    if (d == s || n == 0u) {
        return;
    }
    da = (uintptr_t)d;
    sa = (uintptr_t)s;
    if (da > sa && ((da - sa) < (uintptr_t)n)) {
        /* Overlapping destination above source: copy bytes backwards so
         * in-place operations preserve the original source sequence. */
        for (i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
        return;
    }
    if (da < sa && ((sa - da) < (uintptr_t)n)) {
        /* Overlapping destination below source: byte-forward preserves the
         * source before later iterations read it. */
        for (i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
        return;
    }
    litenpu_drv_memcpy_fwd(d, s, n);
}

static inline char litenpu_drv_tolower(char c)
{
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

static inline bool litenpu_drv_scheme_eq(const char *s, size_t len, const char *target)
{
    size_t i;
    if (s == NULL || target == NULL || len == 0u) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        if (target[i] == '\0') {
            return false;
        }
        if (litenpu_drv_tolower(s[i]) != litenpu_drv_tolower(target[i])) {
            return false;
        }
    }
    return (target[len] == '\0');
}

/* Dynamic BO Metadata Chunk Node (Pointer-Stable Growth When `hooks.host_alloc != NULL`) ------ */

typedef struct litenpu_bo_chunk {
    struct litenpu_bo_chunk *next;
    uint32_t                 cap;
    litenpu_bo_t            *slots;
} litenpu_bo_chunk_t;

/* Deferred Software Priority Queue Entry (When Hardware `CommandRing v2` Is Backpressured) ----- */

typedef struct {
    uint64_t                job_id;
    uint32_t                job_slot_idx;
    uint32_t                core_id;
    uint32_t                desc_offset;  /* Offset inside `dev->deferred_descs` when `dyn_descs == NULL` */
    uint32_t                desc_count;   /* Number of 64B descriptors staged (relocs pre-applied) */
    litenpu_hw_tile_desc_t *dyn_descs;    /* Dynamically allocated copy when `hooks.host_alloc != NULL` */
    litenpu_binding_table_t bindings;
    bool                    has_bindings;
    uint8_t                 priority;     /* `litenpu_sched_prio_t` (`HIGH=2 > NORMAL=1 > LOW=0`) */
    uint8_t                 in_use;       /* `0` = free, `1` = queued, `2` = pinned for streaming */
    uint8_t                 aging_skips;  /* Saturated skipped-turn counter for bounded aging */
} litenpu_deferred_job_t;

/* Per-Core Runtime & `CommandRing v2` State ---------------------------------------------------- */

typedef struct {
    litenpu_core_caps_t           caps;
    uint64_t                      onchip_bump_off;
    litenpu_hw_tile_desc_t       *ring_host;
    litenpu_dev_addr_t            ring_dev_addr;
    uint64_t                      ring_alloc_bytes;
    uint32_t                      ring_size;
    uint32_t                      ring_mask;
    uint8_t                       ring_order;
    bool                          ring_is_static_pool;
    uint32_t                      sw_wptr;
    uint32_t                      hw_rptr;
    uint32_t                      next_fence_seq;
    uint32_t                      hw_completed_seq;
    uint32_t                      queued_descs;
    uint32_t                      active_jobs;
    uint32_t                      reset_epoch;
    uint32_t                      wd_last_rptr;
    uint32_t                      wd_last_perf_cyc;
    uint64_t                      wd_last_progress_us;
    litenpu_dev_addr_t            cached_base_addrs[LITENPU_NUM_BINDABLE_SPACES];
    uint8_t                       cached_base_valid_mask;
    bool                          stream_active;
    uint64_t                      stream_job_id;
    uint32_t                      stream_job_slot_idx;
    litenpu_hw_tile_desc_t       *stream_descs_owned;
    const litenpu_hw_tile_desc_t *stream_descs_const;
    const litenpu_cmd_graph_t    *stream_graph;
    int32_t                       stream_deferred_q_idx;
    uint32_t                      stream_num_descs;
    uint32_t                      stream_cursor;
    litenpu_binding_table_t       stream_bindings;
    bool                          stream_has_bindings;
    bool                          stream_base_restore_raw0;
    uint8_t                       stream_base_pending_mask;
    bool                          stream_need_nop_fence;
    bool                          stream_nop_emitted;
    uint32_t                      stream_submit_flags;
    litenpu_core_sched_stats_t    stats;
} litenpu_core_state_t;

/* Unified Device Instance (`struct litenpu_device`) -------------------------------------------- */

struct litenpu_device {
    const litenpu_backend_ops_t *ops;
    void                        *bctx;
    bool                         owns_bctx;
    bool                         enable_irqs;
    bool                         override_dma_timeout;
    uint32_t                     dma_timeout_cycles;
    uint32_t                     default_timeout_ms;
    uint32_t                     watchdog_stall_ms;
    uint32_t                     max_inflight_dma_cores;
    uint8_t                      requested_ring_order;

    litenpu_platform_hooks_t     hooks;
    void                        *os_mtx;
    bool                         owns_heap_dev;
    bool                         bo_pools_dynamic;
    bool                         job_slots_dynamic;
    bool                         deferred_dynamic;
    litenpu_bo_chunk_t          *bo_chunks;

    litenpu_pool_t              *pool;
    int32_t                      pool_dev_slot;
    int32_t                      pool_bo_slot;
    int32_t                      pool_job_slot;
    int32_t                      pool_def_slot;

    LITENPU_LOCK_T               lock;
    uint32_t                     spin;
    /* Per-device model/workspace memory-admission transaction spinlock. */
    uint32_t                     admission_spin;

    uint32_t                     num_cores;
    uint32_t                     rr_cursor;
    uint64_t                     next_job_id;
    uint32_t                     job_alloc_cursor;
    int32_t                      free_job_head;
    int32_t                      retired_job_head;
    int32_t                      retired_job_tail;

    uint32_t                     total_watchdog_resets;
    uint64_t                     total_submitted_jobs;
    uint64_t                     total_completed_jobs;
    uint64_t                     total_failed_jobs;

    litenpu_bo_t                *bo_slots;
    uint32_t                     bo_slot_cap;
    uint32_t                     bo_epoch;
    uint64_t                     bo_used_bytes;
    /* Free-slot bitmap for the primary BO pool (bit set = slot free). */
    uint32_t                     bo_free_bitmap[LITENPU_BO_FREE_BITMAP_WORDS];

    /* Fixed in-flight BO pin-set table; `pin_set_free_bitmap` tracks set occupancy (bit set = free). */
    litenpu_bo_t                *pin_set_refs[LITENPU_SCHED_PIN_SETS][LITENPU_NUM_BINDABLE_SPACES];
    /* Free pin-set bitmap (bit set = set free). */
    uint32_t                     pin_set_free_bitmap[LITENPU_SCHED_PIN_SET_WORDS];

    litenpu_sched_job_slot_t    *job_slots;
    uint32_t                     job_slot_cap;
    /* Pending job-slot bitmap (bit set = `in_use && status_rc == LITENPU_POLL_PENDING`). */
    uint32_t                     job_active_bitmap[LITENPU_JOB_ACTIVE_BITMAP_WORDS];

    litenpu_hw_tile_desc_t      *deferred_descs;
    uint32_t                     deferred_desc_cap;
    uint32_t                     deferred_desc_head;
    uint32_t                     deferred_desc_used;
    litenpu_deferred_job_t      *deferred_queue;
    uint32_t                     deferred_queue_cap;
    litenpu_deferred_job_t       static_deferred_queue[LITENPU_DEFERRED_QUEUE_CAP];
    uint32_t                     deferred_job_count;

    litenpu_core_state_t         cores[LITENPU_MAX_CORES];
};

/*
 * BO incarnation epoch synchronization: `bo_epoch` is incremented under
 * `litenpu_dev_lock` only AFTER every BO pool metadata/accounting mutation that
 * a lock-free reader could observe (slot in_use/generation/owner/address/size/
 * space, ref_count, bo_used_bytes, onchip_bump_off, free bitmap/chunk links) is
 * complete; failure/rollback/free paths publish their final restoring state the
 * same way. Workspace/runner stale caches acquire-load it without taking the
 * device lock (hot path) and must snapshot it BEFORE scanning/building cached
 * state so a concurrent bump always forces the next call to rescan. Use the same
 * freestanding GCC/Clang atomic guard as the spinlocks above so host TSAN sees
 * acquire/release synchronization and RV32IM (no CAS) stays inline-safe.
 */
#ifdef LITENPU_TEST_BO_EPOCH_HOOKS
/* Test-only instrumentation (compiled out in production): observe publication
 * points and inject a concurrent bump at cache snapshot boundaries. */
extern void (*litenpu_test_bo_epoch_hook)(litenpu_device_t *dev, uint32_t new_epoch);
extern void (*litenpu_test_bo_epoch_snapshot_hook)(const litenpu_device_t *dev, uint32_t point);
#define LITENPU_TEST_BO_EPOCH_BUMP_HOOK(dev, epoch) \
    do { if (litenpu_test_bo_epoch_hook != NULL) { \
        litenpu_test_bo_epoch_hook((dev), (epoch)); } } while (0)
#define LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(dev, point) \
    do { if (litenpu_test_bo_epoch_snapshot_hook != NULL) { \
        litenpu_test_bo_epoch_snapshot_hook((dev), (point)); } } while (0)
#else
#define LITENPU_TEST_BO_EPOCH_BUMP_HOOK(dev, epoch) ((void)0)
#define LITENPU_TEST_BO_EPOCH_SNAPSHOT_HOOK(dev, point) ((void)0)
#endif

static inline uint32_t litenpu_dev_bo_epoch_load(const litenpu_device_t *dev)
{
    if (dev == NULL) {
        return 0u;
    }
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    return __atomic_load_n(&dev->bo_epoch, __ATOMIC_ACQUIRE);
#else
    return dev->bo_epoch;
#endif
}

static inline uint32_t litenpu_dev_bo_epoch_bump(litenpu_device_t *dev)
{
    uint32_t epoch;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4)
    epoch = __atomic_add_fetch(&dev->bo_epoch, 1u, __ATOMIC_RELEASE);
#else
    dev->bo_epoch += 1u;
    epoch = dev->bo_epoch;
#endif
    LITENPU_TEST_BO_EPOCH_BUMP_HOOK(dev, epoch);
    return epoch;
}

static inline void litenpu_dev_lock(litenpu_device_t *dev)
{
    if (dev->hooks.mutex_lock != NULL && dev->os_mtx != NULL) {
        dev->hooks.mutex_lock(dev->hooks.user_ctx, dev->os_mtx);
    } else {
        LITENPU_LOCK_ACQUIRE(&dev->lock);
        litenpu_drv_spin_lock(&dev->spin);
    }
}

static inline void litenpu_dev_unlock(litenpu_device_t *dev)
{
    if (dev->hooks.mutex_unlock != NULL && dev->os_mtx != NULL) {
        dev->hooks.mutex_unlock(dev->hooks.user_ctx, dev->os_mtx);
    } else {
        litenpu_drv_spin_unlock(&dev->spin);
        LITENPU_LOCK_RELEASE(&dev->lock);
    }
}

/*
 * Serialize complete runtime device-memory admission transactions (capacity
 * check + all owned BO allocations/syncs/rollback) per device. Acquisition
 * order is always admission lock -> device lock (`litenpu_dev_lock`), never
 * the reverse, so it cannot deadlock with BO/scheduler APIs.
 */
static inline void litenpu_dev_admission_lock(litenpu_device_t *dev)
{
    litenpu_drv_spin_lock(&dev->admission_spin);
}

static inline void litenpu_dev_admission_unlock(litenpu_device_t *dev)
{
    litenpu_drv_spin_unlock(&dev->admission_spin);
}

static inline int32_t litenpu_job_slot_get_next(const litenpu_sched_job_slot_t *slot)
{
    int32_t next_idx = -1;
    litenpu_drv_memcpy(&next_idx, &slot->reserved[2], sizeof(next_idx));
    return next_idx;
}

static inline void litenpu_job_slot_set_next(litenpu_sched_job_slot_t *slot, int32_t next_idx)
{
    litenpu_drv_memcpy(&slot->reserved[2], &next_idx, sizeof(next_idx));
}

/*
 * In-use pending job slots reuse `reserved[2..5]` for the pin-set index while free/retired
 * slots use the same bytes for the free/retired intrusive `next` link. Encoding `0` = no pins
 * keeps zero-initialized pending slots safe; actual pin-set index `i` encodes as `i + 1`.
 */
static inline int32_t litenpu_job_slot_get_pin_set(const litenpu_sched_job_slot_t *slot)
{
    uint32_t enc = 0u;
    litenpu_drv_memcpy(&enc, &slot->reserved[2], sizeof(enc));
    if (enc == 0u) {
        return -1;
    }
    return (int32_t)(enc - 1u);
}

static inline void litenpu_job_slot_set_pin_set(litenpu_sched_job_slot_t *slot, int32_t pin_set_idx)
{
    uint32_t enc = (pin_set_idx < 0) ? 0u : ((uint32_t)pin_set_idx + 1u);
    litenpu_drv_memcpy(&slot->reserved[2], &enc, sizeof(enc));
}

/* Bounded scheduler bitmaps (pin sets + pending job slots) ------------------------------------- */

static inline void litenpu_sched_pin_bitmap_init(litenpu_device_t *dev)
{
    uint32_t w;
    if (dev == NULL) {
        return;
    }
    for (w = 0u; w < (uint32_t)LITENPU_SCHED_PIN_SET_WORDS; ++w) {
        dev->pin_set_free_bitmap[w] = 0xFFFFFFFFu;
    }
    if ((((uint32_t)LITENPU_SCHED_PIN_SETS) & 31u) != 0u) {
        dev->pin_set_free_bitmap[(uint32_t)LITENPU_SCHED_PIN_SET_WORDS - 1u] =
            (1u << (((uint32_t)LITENPU_SCHED_PIN_SETS) & 31u)) - 1u;
    }
}

static inline void litenpu_sched_active_bit_set(litenpu_device_t *dev, uint32_t slot_idx)
{
    if (dev != NULL && slot_idx < (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
        dev->job_active_bitmap[slot_idx >> 5] |= (1u << (slot_idx & 31u));
    }
}

static inline void litenpu_sched_active_bit_clear(litenpu_device_t *dev, uint32_t slot_idx)
{
    if (dev != NULL && slot_idx < (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
        dev->job_active_bitmap[slot_idx >> 5] &= ~(1u << (slot_idx & 31u));
    }
}

static inline uint32_t litenpu_sched_active_bit_next(
    const litenpu_device_t *dev,
    uint32_t                start_idx)
{
    uint32_t cap = dev->job_slot_cap;
    uint32_t idx;
    uint32_t w;
    uint32_t bits;

    if (start_idx >= cap || cap > (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_SLOTS) {
        return cap;
    }
    w    = start_idx >> 5;
    idx  = w << 5;
    bits = dev->job_active_bitmap[w] & (0xFFFFFFFFu << (start_idx & 31u));
    for (;;) {
        if (bits != 0u) {
            while ((bits & 1u) == 0u) {
                bits >>= 1;
                idx += 1u;
            }
            return (idx < cap) ? idx : cap;
        }
        w += 1u;
        if (w >= (uint32_t)LITENPU_JOB_ACTIVE_BITMAP_WORDS) {
            return cap;
        }
        idx  = w << 5;
        bits = dev->job_active_bitmap[w];
    }
}

/* Query optional link-time backend sync-capability flags (0 when unknown/exact-range). */
uint32_t litenpu_drv_backend_sync_caps(const litenpu_backend_ops_t *ops);
/* Mark a BO metadata slot free in the device bitmap (used on free / on-chip reclaim). */
void litenpu_bo_mark_freed_locked(litenpu_device_t *dev, litenpu_bo_t *bo);

/* Cross-Unit Internal Driver / Scheduler Hooks ------------------------------------------------- */

int  litenpu_register_backend(const char *scheme, const litenpu_backend_ops_t *ops);

int  litenpu_sched_init_device(litenpu_device_t *dev, const litenpu_device_cfg_t *cfg);
void litenpu_sched_shutdown_device(litenpu_device_t *dev);
int  litenpu_sched_ensure_kernel_graph(
    litenpu_device_t          *dev,
    const litenpu_cmd_graph_t *graph,
    uint32_t                  *handle_out);
int  litenpu_sched_reset_core_locked(
    litenpu_device_t *dev,
    uint32_t          core_id,
    bool              is_watchdog,
    int32_t           primary_err_rc,
    uint32_t          fault_wptr,
    bool              has_fault_wptr);

/* Mock Backend Configuration, Factory & Fault-Injection Hooks (`backend_mock.c`) --------------- */

/* Optional mock fault-injection CSR offset (`reg_write32(bctx, core_id, 0xDC, err_status_mask)`). */
#define LITENPU_MOCK_REG_FAULT_INJECT 0xDCu

typedef struct {
    uint32_t           num_cores;           /* `0` -> `1` (`1..LITENPU_MAX_CORES`) */
    litenpu_dev_addr_t dev_base_addr;       /* Simulated 64-bit VRAM physical start (e.g. `0x200000000ULL`) */
    bool               has_dev_base_addr;   /* When true, honors `dev_base_addr` even if `0` */
    uint64_t           vram_bytes;          /* `0` -> `4 GiB` (`0x100000000ULL`) */
    uint32_t           onchip_kb;           /* `0` -> `64` KiB (`use_zero_onchip` forces `0` KiB) */
    bool               use_zero_onchip;     /* Explicitly synthesize `0` KiB on-chip scratchpad */
    uint8_t            mem_is_device_local; /* `1` = separate host/dev buffers (`bo_sync`), `0` = shared */
    bool               has_mem_local;       /* When true, uses `mem_is_device_local` */
    uint32_t           feature_mask;        /* `0` -> `LITENPU_FEAT_FULL` unless `has_feature_mask` */
    bool               has_feature_mask;
    uint32_t           dtype_mask;          /* `0` -> derived from `feature_mask` */
    uint8_t            simd_k;              /* `0` -> `8` */
    uint8_t            lanes_n;             /* `0` -> `8` */
    uint8_t            dma_bytes;           /* `0` -> `16` */
    uint8_t            tile_m;              /* `0` -> `16` */
    uint8_t            tile_n;              /* `0` -> `16` */
    uint8_t            tile_k;              /* `0` -> `16` */
    uint8_t            cmdq_fifo_depth;     /* `0` -> `32` */
    uint8_t            max_ring_order;      /* `0` -> `16` */
    uint8_t            phys_addr_bits;      /* `0` -> `48` */
    litenpu_dev_addr_t dma_phys_offset;     /* CPU phys -> DMA offset */
} litenpu_mock_cfg_t;

static inline void litenpu_mock_cfg_init_default(litenpu_mock_cfg_t *mcfg)
{
    if (mcfg == NULL) {
        return;
    }
    litenpu_drv_memzero(mcfg, sizeof(*mcfg));
    mcfg->num_cores           = 1u;
    mcfg->dev_base_addr       = 0x10000000ULL;
    mcfg->has_dev_base_addr   = true;
    mcfg->vram_bytes          = 0x100000000ULL;
    mcfg->onchip_kb           = 64u;
    mcfg->mem_is_device_local = 0u;
    mcfg->has_mem_local       = true;
    mcfg->feature_mask        = LITENPU_FEAT_FULL;
    mcfg->has_feature_mask    = true;
    mcfg->simd_k              = 8u;
    mcfg->lanes_n             = 8u;
    mcfg->dma_bytes           = 16u;
    mcfg->tile_m              = 16u;
    mcfg->tile_n              = 16u;
    mcfg->tile_k              = 16u;
    mcfg->cmdq_fifo_depth     = 32u;
    mcfg->max_ring_order      = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    mcfg->phys_addr_bits      = (uint8_t)LITENPU_PHYS_ADDR_BITS;
}

const litenpu_backend_ops_t *litenpu_backend_mock_ops(void);

int litenpu_mock_bctx_inject_error(
    void    *bctx,
    uint32_t core_id,
    uint32_t err_status_mask,
    uint32_t trigger_after_descs);

int litenpu_mock_inject_error(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint32_t          err_status_mask,
    uint32_t          trigger_after_descs);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_INTERNAL_H */
