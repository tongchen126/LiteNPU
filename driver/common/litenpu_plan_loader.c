/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 4 zero-allocation v6 package loader, typed views, tensor/layout/quant
 * hardening, admission accounting, and binding/relocation application.
 *
 * Freestanding C99: no allocation, no libc/POSIX I/O, no mutable global state,
 * no dynamic hooks or function pointers. All wire bytes are decoded through
 * unaligned little-endian helpers (never via struct casts).
 */

#include "litenpu_types.h"

#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"

/* Frozen dtype codes from the shared closed `litenpu_dtype_t` contract. */
enum {
    LP_LD_DTYPE_INT8  = 0x01,
    LP_LD_DTYPE_UINT8 = 0x02,
    LP_LD_DTYPE_INT16 = 0x03,
    LP_LD_DTYPE_INT32 = 0x04,
    LP_LD_DTYPE_INT4  = 0x05,
    LP_LD_DTYPE_UINT4 = 0x06,
    LP_LD_DTYPE_FP16  = 0x07,
    LP_LD_DTYPE_BF16  = 0x08,
    LP_LD_DTYPE_FP32  = 0x09
};

/* Unaligned Little-Endian / Hash Helpers ------------------------------------------------------- */

static uint16_t lp_ld_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t lp_ld_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t lp_ld_rd64(const uint8_t *p)
{
    return (uint64_t)lp_ld_rd32(p) |
           ((uint64_t)lp_ld_rd32(p + 4) << 32);
}

static void lp_ld_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void lp_ld_wr64(uint8_t *p, uint64_t v)
{
    lp_ld_wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    lp_ld_wr32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static void lp_ld_zero_bytes(void *dst, size_t len)
{
    uint8_t *p = (uint8_t *)dst;
    size_t   i;

    for (i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
}

static uint32_t lp_ld_pkg_offset(const lp_loaded_package_t *pkg, const uint8_t *ptr)
{
    uintptr_t base;
    uintptr_t p;
    uint64_t  off;

    if (pkg == NULL || pkg->pkg == NULL || ptr == NULL) {
        return 0u;
    }
    base = (uintptr_t)pkg->pkg;
    p = (uintptr_t)ptr;
    if (p < base) {
        return 0u;
    }
    off = (uint64_t)(p - base);
    if (off > (uint64_t)pkg->pkg_bytes) {
        return 0u;
    }
    return (uint32_t)off;
}

static uint32_t lp_ld_crc32(const uint8_t *data, size_t len)
{
    static const uint32_t nibble_tbl[16] = {
        0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
        0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
        0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
        0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
    };
    uint32_t crc = 0xFFFFFFFFu;
    size_t   i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t b = data[i];
        crc = (crc >> 4) ^ nibble_tbl[(crc ^ b) & 0x0Fu];
        crc = (crc >> 4) ^ nibble_tbl[(crc ^ (uint32_t)(b >> 4)) & 0x0Fu];
    }
    return ~crc;
}

static uint64_t lp_ld_fnv1a64(const uint8_t *data, size_t len)
{
    uint64_t h = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;
    uint64_t prime = LP_HW_GEOMETRY_HASH_FNV1A64_PRIME;
    size_t   i;

    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= prime;
    }
    return h;
}

static int lp_ld_validate_utf8(const uint8_t *s, uint32_t len)
{
    uint32_t i = 0u;

    while (i < len) {
        uint8_t  b = s[i];
        uint32_t need;
        uint32_t j;

        if (b == 0u) {
            return 0;
        }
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

/* Diagnostics Helpers -------------------------------------------------------------------------- */

static int lp_ld_fail(
    lp_load_diag_t *d,
    int             code,
    uint16_t        section_id,
    uint32_t        step_index,
    uint32_t        tile_index,
    uint32_t        field_offset,
    uint64_t        expected,
    uint64_t        actual)
{
    if (d != NULL) {
        d->code           = code;
        d->section_id     = section_id;
        d->reserved0      = 0u;
        d->step_index     = step_index;
        d->tile_index     = tile_index;
        d->field_offset   = field_offset;
        d->expected       = expected;
        d->actual         = actual;
    }
    return code;
}

static void lp_ld_diag_reset(lp_load_diag_t *d)
{
    if (d == NULL) {
        return;
    }
    lp_ld_zero_bytes(d, sizeof(*d));
    d->step_index = LP_LOAD_INDEX_NONE;
    d->tile_index = LP_LOAD_INDEX_NONE;
}

static uint32_t lp_ld_clamp_u32(uint64_t value)
{
    return (value > (uint64_t)0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)value;
}

/* Safe Little-Endian Wire Unpack Helpers ------------------------------------------------------- */

int lp_load_unpack_geometry(const uint8_t *raw, lp_hw_geometry_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->tile_m             = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_M);
    out->tile_n             = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_N);
    out->tile_k             = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_K);
    out->simd_k             = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_SIMD_K);
    out->lanes_n            = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_LANES_N);
    out->dma_bus_width      = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH);
    out->onchip_arena_bytes = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES);
    out->reserved           = lp_ld_rd32(raw + LP_HW_GEOMETRY_OFFSET_RESERVED);
    out->hash               = lp_ld_rd64(raw + LP_HW_GEOMETRY_OFFSET_HASH);
    return LITENPU_OK;
}

int lp_load_unpack_header(const uint8_t *raw, lp_pkg_v6_header_t *out)
{
    uint32_t i;

    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->magic                = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_MAGIC);
    out->abi_version          = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION);
    out->header_size          = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    out->total_size           = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    out->section_count        = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    out->flags                = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_FLAGS);
    out->required_features    = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    out->payload_crc32        = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32);
    (void)lp_load_unpack_geometry(raw + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &out->hw_geometry);
    out->directory_offset     = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    out->directory_entry_size = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    for (i = 0u; i < 12u; ++i) {
        out->reserved[i] = lp_ld_rd32(raw + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
    }
    return LITENPU_OK;
}

int lp_load_unpack_plan_header(const uint8_t *raw, lp_plan_header_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->schema_version        = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION);
    out->flags                 = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_FLAGS);
    out->tensor_count          = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT);
    out->step_count            = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_STEP_COUNT);
    out->buffer_count          = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT);
    out->template_count        = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT);
    out->reloc_count           = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_RELOC_COUNT);
    out->name_count            = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_NAME_COUNT);
    out->waits_count           = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_WAITS_COUNT);
    out->access_count          = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT);
    out->stage_count           = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_STAGE_COUNT);
    out->num_io                = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_IO);
    out->tensor_section_id     = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID);
    out->step_section_id       = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID);
    out->buffer_section_id     = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID);
    out->template_section_id   = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID);
    out->reloc_section_id      = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID);
    out->name_section_id       = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID);
    out->constant_section_id   = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID);
    out->exec_plan_section_id  = lp_ld_rd16(raw + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID);
    out->num_inputs            = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_INPUTS);
    out->num_outputs           = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_OUTPUTS);
    out->total_arena_bytes     = lp_ld_rd64(raw + LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES);
    out->total_onchip_bytes    = lp_ld_rd64(raw + LP_PLAN_HEADER_OFFSET_TOTAL_ONCHIP_BYTES);
    out->constant_bytes        = lp_ld_rd64(raw + LP_PLAN_HEADER_OFFSET_CONSTANT_BYTES);
    out->workspace_bytes       = lp_ld_rd64(raw + LP_PLAN_HEADER_OFFSET_WORKSPACE_BYTES);
    out->max_pipe_depth        = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_MAX_PIPE_DEPTH);
    out->tile_count_total      = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_TILE_COUNT_TOTAL);
    out->diagnostics_flags     = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_DIAGNOSTICS_FLAGS);
    out->source_op_count       = lp_ld_rd32(raw + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT);
    out->reserved              = lp_ld_rd64(raw + LP_PLAN_HEADER_OFFSET_RESERVED);
    return LITENPU_OK;
}

int lp_load_unpack_tensor(const uint8_t *raw, lp_tensor_desc_t *out)
{
    const uint8_t *qp;
    uint32_t       i;

    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->addr             = lp_ld_rd64(raw + LP_TENSOR_DESC_OFFSET_ADDR);
    out->offset_bytes     = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES);
    out->row_stride_bytes = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES);
    out->valid_m          = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_M);
    out->valid_n          = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_N);
    out->valid_k          = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_K);
    out->dtype            = raw[LP_TENSOR_DESC_OFFSET_DTYPE];
    out->layout_kind      = raw[LP_TENSOR_DESC_OFFSET_LAYOUT_KIND];
    out->ndim             = raw[LP_TENSOR_DESC_OFFSET_NDIM];
    out->span_count       = raw[LP_TENSOR_DESC_OFFSET_SPAN_COUNT];
    qp = raw + LP_TENSOR_DESC_OFFSET_QUANT;
    out->quant.mode            = qp[LP_QUANT_DESC_OFFSET_MODE];
    out->quant.flags           = qp[LP_QUANT_DESC_OFFSET_FLAGS];
    out->quant.reserved0       = lp_ld_rd16(qp + LP_QUANT_DESC_OFFSET_RESERVED0);
    out->quant.zero_point      = (int32_t)lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_ZERO_POINT);
    out->quant.scale_ref       = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_REF);
    out->quant.scale_count     = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_COUNT);
    out->quant.channel_offset  = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_CHANNEL_OFFSET);
    out->quant.group_size      = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SIZE);
    out->quant.group_scale_ref = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SCALE_REF);
    out->quant.zp_ref          = lp_ld_rd32(qp + LP_QUANT_DESC_OFFSET_ZP_REF);
    out->flags           = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_FLAGS);
    out->source_op_index = lp_ld_rd16(raw + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX);
    out->name_ref        = lp_ld_rd16(raw + LP_TENSOR_DESC_OFFSET_NAME_REF);
    for (i = 0u; i < (uint32_t)LP_MAX_DIMS; ++i) {
        out->dims[i]         = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u);
        out->elem_strides[i] = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + i * 4u);
        out->byte_strides[i] = lp_ld_rd32(raw + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + i * 4u);
    }
    for (i = 0u; i < (uint32_t)LP_MAX_SPANS; ++i) {
        const uint8_t *sp = raw + LP_TENSOR_DESC_OFFSET_SPANS +
                            (size_t)i * LP_MEMORY_SPAN_BYTES;
        out->spans[i].buffer_slot = lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
        out->spans[i].flags       = lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
        out->spans[i].byte_offset = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
        out->spans[i].byte_len    = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
        out->spans[i].reserved    = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
    }
    return LITENPU_OK;
}

int lp_load_unpack_buffer(const uint8_t *raw, lp_buffer_slot_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->slot        = lp_ld_rd16(raw + LP_BUFFER_SLOT_OFFSET_SLOT);
    out->flags       = lp_ld_rd16(raw + LP_BUFFER_SLOT_OFFSET_FLAGS);
    out->owner_class = raw[LP_BUFFER_SLOT_OFFSET_OWNER_CLASS];
    out->copies      = raw[LP_BUFFER_SLOT_OFFSET_COPIES];
    out->reserved0   = lp_ld_rd16(raw + LP_BUFFER_SLOT_OFFSET_RESERVED0);
    out->size        = lp_ld_rd64(raw + LP_BUFFER_SLOT_OFFSET_SIZE);
    out->alignment   = lp_ld_rd32(raw + LP_BUFFER_SLOT_OFFSET_ALIGNMENT);
    out->reserved1   = lp_ld_rd32(raw + LP_BUFFER_SLOT_OFFSET_RESERVED1);
    return LITENPU_OK;
}

int lp_load_unpack_step(const uint8_t *raw, lp_step_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->kind            = raw[LP_STEP_OFFSET_KIND];
    out->engine_id       = raw[LP_STEP_OFFSET_ENGINE_ID];
    out->flags           = raw[LP_STEP_OFFSET_FLAGS];
    out->payload_kind    = raw[LP_STEP_OFFSET_PAYLOAD_KIND];
    out->source_op_index = lp_ld_rd16(raw + LP_STEP_OFFSET_SOURCE_OP_INDEX);
    out->name_ref        = lp_ld_rd16(raw + LP_STEP_OFFSET_NAME_REF);
    out->waits_offset    = lp_ld_rd32(raw + LP_STEP_OFFSET_WAITS_OFFSET);
    out->waits_count     = lp_ld_rd32(raw + LP_STEP_OFFSET_WAITS_COUNT);
    out->access_offset   = lp_ld_rd32(raw + LP_STEP_OFFSET_ACCESS_OFFSET);
    out->access_count    = lp_ld_rd32(raw + LP_STEP_OFFSET_ACCESS_COUNT);
    out->payload_offset  = lp_ld_rd32(raw + LP_STEP_OFFSET_PAYLOAD_OFFSET);
    out->payload_size    = lp_ld_rd32(raw + LP_STEP_OFFSET_PAYLOAD_SIZE);
    out->template_offset = lp_ld_rd32(raw + LP_STEP_OFFSET_TEMPLATE_OFFSET);
    out->template_size   = lp_ld_rd32(raw + LP_STEP_OFFSET_TEMPLATE_SIZE);
    out->tile_loop.tile_count   = lp_ld_rd32(raw + LP_STEP_OFFSET_TILE_LOOP +
                                             LP_TILE_LOOP_OFFSET_TILE_COUNT);
    out->tile_loop.pipe_depth   = raw[LP_STEP_OFFSET_TILE_LOOP +
                                      LP_TILE_LOOP_OFFSET_PIPE_DEPTH];
    out->tile_loop.reserved0    = raw[LP_STEP_OFFSET_TILE_LOOP +
                                      LP_TILE_LOOP_OFFSET_RESERVED0];
    out->tile_loop.stage_offset = lp_ld_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                             LP_TILE_LOOP_OFFSET_STAGE_OFFSET);
    out->tile_loop.stage_count  = lp_ld_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                             LP_TILE_LOOP_OFFSET_STAGE_COUNT);
    out->tile_loop.reserved1    = lp_ld_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                             LP_TILE_LOOP_OFFSET_RESERVED1);
    out->reserved        = lp_ld_rd32(raw + LP_STEP_OFFSET_RESERVED);
    return LITENPU_OK;
}

int lp_load_unpack_access(const uint8_t *raw, lp_access_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->buffer_slot = lp_ld_rd16(raw + LP_ACCESS_OFFSET_BUFFER_SLOT);
    out->mode        = raw[LP_ACCESS_OFFSET_MODE];
    out->flags       = raw[LP_ACCESS_OFFSET_FLAGS];
    out->byte_offset = lp_ld_rd32(raw + LP_ACCESS_OFFSET_BYTE_OFFSET);
    out->byte_len    = lp_ld_rd32(raw + LP_ACCESS_OFFSET_BYTE_LEN);
    out->reserved    = lp_ld_rd32(raw + LP_ACCESS_OFFSET_RESERVED);
    return LITENPU_OK;
}

int lp_load_unpack_stage(const uint8_t *raw, lp_tile_stage_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->engine_id     = raw[LP_TILE_STAGE_OFFSET_ENGINE_ID];
    out->lag           = raw[LP_TILE_STAGE_OFFSET_LAG];
    out->reserved0     = lp_ld_rd16(raw + LP_TILE_STAGE_OFFSET_RESERVED0);
    out->access_offset = lp_ld_rd32(raw + LP_TILE_STAGE_OFFSET_ACCESS_OFFSET);
    out->access_count  = lp_ld_rd32(raw + LP_TILE_STAGE_OFFSET_ACCESS_COUNT);
    out->reserved1     = lp_ld_rd32(raw + LP_TILE_STAGE_OFFSET_RESERVED1);
    return LITENPU_OK;
}

int lp_load_unpack_reloc(const uint8_t *raw, lp_reloc_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->template_byte_offset = lp_ld_rd32(raw + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
    out->bo_slot              = lp_ld_rd16(raw + LP_RELOC_OFFSET_BO_SLOT);
    out->bo_byte_offset       = lp_ld_rd32(raw + LP_RELOC_OFFSET_BO_BYTE_OFFSET);
    out->width                = raw[LP_RELOC_OFFSET_WIDTH];
    out->kind                 = raw[LP_RELOC_OFFSET_KIND];
    out->flags                = lp_ld_rd16(raw + LP_RELOC_OFFSET_FLAGS);
    return LITENPU_OK;
}

int lp_load_unpack_compute_payload(const uint8_t *raw, lp_compute_payload_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    out->op_kind        = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OP_KIND);
    out->flags          = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS);
    out->input_tensor   = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT_TENSOR);
    out->input2_tensor  = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT2_TENSOR);
    out->weight_tensor  = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_WEIGHT_TENSOR);
    out->output_tensor  = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OUTPUT_TENSOR);
    out->epilogue_tensor = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_EPILOGUE_TENSOR);
    out->lut_tensor     = lp_ld_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_LUT_TENSOR);
    out->params_offset  = lp_ld_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET);
    out->params_size    = lp_ld_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE);
    out->reserved0      = lp_ld_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED0);
    out->reserved1      = lp_ld_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED1);
    return LITENPU_OK;
}

/* Typed View Accessors ------------------------------------------------------------------------- */

int lp_load_read_geometry(const lp_loaded_package_t *loaded, lp_hw_geometry_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *out = loaded->header.hw_geometry;
    return LITENPU_OK;
}

int lp_load_read_tensor(const lp_loaded_package_t *loaded, uint32_t index, lp_tensor_desc_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->tensors_raw == NULL || index >= loaded->tensor_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_tensor(
        loaded->tensors_raw + (size_t)index * LP_TENSOR_DESC_BYTES, out);
}

int lp_load_read_buffer(const lp_loaded_package_t *loaded, uint32_t index, lp_buffer_slot_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->buffers_raw == NULL || index >= loaded->buffer_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_buffer(
        loaded->buffers_raw + (size_t)index * LP_BUFFER_SLOT_BYTES, out);
}

int lp_load_read_step(const lp_loaded_package_t *loaded, uint32_t index, lp_step_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->steps_raw == NULL || index >= loaded->step_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_step(loaded->steps_raw + (size_t)index * LP_STEP_BYTES, out);
}

int lp_load_read_waits(const lp_loaded_package_t *loaded, uint32_t index, uint32_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->waits_raw == NULL || index >= loaded->waits_count) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = lp_ld_rd32(loaded->waits_raw + (size_t)index * 4u);
    return LITENPU_OK;
}

int lp_load_read_access(const lp_loaded_package_t *loaded, uint32_t index, lp_access_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->access_raw == NULL || index >= loaded->access_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_access(
        loaded->access_raw + (size_t)index * LP_ACCESS_BYTES, out);
}

int lp_load_read_stage(const lp_loaded_package_t *loaded, uint32_t index, lp_tile_stage_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->stage_raw == NULL || index >= loaded->stage_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_stage(
        loaded->stage_raw + (size_t)index * LP_TILE_STAGE_BYTES, out);
}

int lp_load_read_reloc(const lp_loaded_package_t *loaded, uint32_t index, lp_reloc_t *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->relocs_raw == NULL || index >= loaded->reloc_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_load_unpack_reloc(
        loaded->relocs_raw + (size_t)index * LP_RELOC_BYTES, out);
}

int lp_load_read_compute_payload(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_compute_payload_t      *out)
{
    lp_step_t step;
    int       rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_load_read_step(loaded, step_index, &step);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (step.payload_kind != (uint8_t)LP_PAYLOAD_GEMM ||
        step.payload_size != (uint32_t)LP_COMPUTE_PAYLOAD_BYTES ||
        loaded->constants_raw == NULL ||
        (uint64_t)step.payload_offset + (uint64_t)step.payload_size >
            (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return lp_load_unpack_compute_payload(
        loaded->constants_raw + step.payload_offset, out);
}

/* Section Helpers ------------------------------------------------------------------------------ */

typedef struct {
    uint16_t section_id;
    uint16_t flags;
    uint32_t offset;
    uint32_t size;
    uint32_t alignment;
    uint32_t crc32;
    uint32_t reserved;
    uint64_t hash;
} lp_ld_section_t;

static void lp_ld_unpack_section(const uint8_t *ep, lp_ld_section_t *s)
{
    s->section_id = lp_ld_rd16(ep + LP_SECTION_ENTRY_OFFSET_SECTION_ID);
    s->flags      = lp_ld_rd16(ep + LP_SECTION_ENTRY_OFFSET_FLAGS);
    s->offset     = lp_ld_rd32(ep + LP_SECTION_ENTRY_OFFSET_OFFSET);
    s->size       = lp_ld_rd32(ep + LP_SECTION_ENTRY_OFFSET_SIZE);
    s->alignment  = lp_ld_rd32(ep + LP_SECTION_ENTRY_OFFSET_ALIGNMENT);
    s->crc32      = lp_ld_rd32(ep + LP_SECTION_ENTRY_OFFSET_CRC32);
    s->reserved   = lp_ld_rd32(ep + LP_SECTION_ENTRY_OFFSET_RESERVED);
    s->hash       = lp_ld_rd64(ep + LP_SECTION_ENTRY_OFFSET_HASH);
}

static const uint8_t *lp_ld_locate_section(
    const uint8_t         *pkg,
    const lp_ld_section_t *sections,
    uint32_t               section_count,
    uint16_t               section_id,
    uint32_t              *size_out,
    uint32_t              *offset_out)
{
    uint32_t i;

    for (i = 0u; i < section_count; ++i) {
        if (sections[i].section_id == section_id) {
            if (size_out != NULL) {
                *size_out = sections[i].size;
            }
            if (offset_out != NULL) {
                *offset_out = sections[i].offset;
            }
            return pkg + sections[i].offset;
        }
    }
    if (size_out != NULL) {
        *size_out = 0u;
    }
    if (offset_out != NULL) {
        *offset_out = 0u;
    }
    return NULL;
}

static uint64_t lp_ld_buffer_size(const uint8_t *buffers_raw, uint32_t slot)
{
    return lp_ld_rd64(buffers_raw + (size_t)slot * LP_BUFFER_SLOT_BYTES +
                      LP_BUFFER_SLOT_OFFSET_SIZE);
}

static uint32_t lp_ld_access_copy_index(const lp_access_t *access)
{
    return (((uint32_t)access->flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
            LP_ACCESS_FLAG_COPY_INDEX_MASK);
}

/* Tensor / Layout / Quant Hardening ------------------------------------------------------------ */

static int lp_ld_dtype_info(uint8_t dtype, uint32_t *bits, uint32_t *elem_bytes, int *packed4)
{
    switch (dtype) {
    case LP_LD_DTYPE_INT8:
    case LP_LD_DTYPE_UINT8:
        *bits = 8u;
        *elem_bytes = 1u;
        *packed4 = 0;
        return LITENPU_OK;
    case LP_LD_DTYPE_INT16:
    case LP_LD_DTYPE_FP16:
    case LP_LD_DTYPE_BF16:
        *bits = 16u;
        *elem_bytes = 2u;
        *packed4 = 0;
        return LITENPU_OK;
    case LP_LD_DTYPE_INT32:
    case LP_LD_DTYPE_FP32:
        *bits = 32u;
        *elem_bytes = 4u;
        *packed4 = 0;
        return LITENPU_OK;
    case LP_LD_DTYPE_INT4:
    case LP_LD_DTYPE_UINT4:
        *bits = 4u;
        *elem_bytes = 0u;
        *packed4 = 1;
        return LITENPU_OK;
    default:
        return LITENPU_ERR_BAD_PLAN;
    }
}

static int lp_ld_check_tensor_quant(
    const lp_tensor_desc_t    *t,
    uint32_t                   tp_off,
    uint32_t                   constants_size,
    lp_load_diag_t            *d)
{
    const lp_quant_desc_t *q = &t->quant;
    uint32_t qoff = tp_off + LP_TENSOR_DESC_OFFSET_QUANT;
    uint32_t bits;
    uint32_t elem_bytes;
    int      packed4;
    int      rc;

    if (q->flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_FLAGS, 0u, q->flags);
    }
    if (q->reserved0 != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_RESERVED0, 0u,
                          (uint64_t)q->reserved0);
    }
    rc = lp_ld_dtype_info(t->dtype, &bits, &elem_bytes, &packed4);
    (void)bits;
    (void)elem_bytes;
    (void)packed4;
    if (rc != LITENPU_OK) {
        return lp_ld_fail(d, rc, LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_DTYPE, 0u, t->dtype);
    }
    if (q->mode > (uint8_t)LP_QUANT_GROUP_SYM) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_MODE, 0u, q->mode);
    }
    if (q->group_size != 0u && !(q->group_size == 16u || q->group_size == 32u ||
                                 q->group_size == 64u || q->group_size == 128u)) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 0u, q->group_size);
    }
    if (q->mode == (uint8_t)LP_QUANT_NONE) {
        if (q->scale_ref != 0u || q->scale_count != 0u ||
            q->group_size != 0u || q->group_scale_ref != 0u ||
            q->zp_ref != 0u || q->zero_point != 0) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_MODE,
                              (uint64_t)LP_QUANT_NONE, (uint64_t)q->mode);
        }
        return LITENPU_OK;
    }
    /* Quantized modes are only valid for integer/quantized dtypes. */
    if (t->dtype == (uint8_t)LP_LD_DTYPE_FP16 ||
        t->dtype == (uint8_t)LP_LD_DTYPE_BF16 ||
        t->dtype == (uint8_t)LP_LD_DTYPE_FP32) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                          (uint64_t)LP_LD_DTYPE_INT8, (uint64_t)t->dtype);
    }
    if (q->scale_count == 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT, 1u, 0u);
    }
    if ((uint64_t)q->scale_ref + 4ULL * (uint64_t)q->scale_count >
        (uint64_t)constants_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_SCALE_REF,
                          (uint64_t)constants_size,
                          (uint64_t)q->scale_ref + 4ULL * (uint64_t)q->scale_count);
    }
    if (q->mode == (uint8_t)LP_QUANT_GROUP_SYM) {
        if (q->group_size == 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t->dtype != (uint8_t)LP_LD_DTYPE_INT4 &&
            t->dtype != (uint8_t)LP_LD_DTYPE_UINT4) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                              (uint64_t)LP_LD_DTYPE_INT4, (uint64_t)t->dtype);
        }
        if ((uint64_t)q->group_scale_ref + 4ULL > (uint64_t)constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_GROUP_SCALE_REF,
                              (uint64_t)constants_size,
                              (uint64_t)q->group_scale_ref + 4ULL);
        }
    } else {
        if (q->group_size != 0u || q->group_scale_ref != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 0u, q->group_size);
        }
        if (q->mode == (uint8_t)LP_QUANT_PER_TENSOR_AFFINE ||
            q->mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM) {
            if (q->scale_count != 1u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT, 1u,
                                  q->scale_count);
            }
        }
        if (q->mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM) {
            if (t->ndim >= 1u && t->ndim <= (uint8_t)LP_MAX_DIMS && t->dims[0] > 0u) {
                if (q->channel_offset > t->dims[0] ||
                    q->scale_count > t->dims[0] - q->channel_offset) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                      LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                      qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT,
                                      (uint64_t)t->dims[0], (uint64_t)q->scale_count);
                }
            }
        }
        if ((q->mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM ||
             q->mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM) &&
            q->zero_point != 0) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 0u,
                              (uint64_t)(uint32_t)q->zero_point);
        }
    }
    if (q->zp_ref >= constants_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_ZP_REF,
                          (uint64_t)constants_size, (uint64_t)q->zp_ref);
    }
    if (q->mode != (uint8_t)LP_QUANT_GROUP_SYM &&
        (uint64_t)q->zp_ref + (uint64_t)q->scale_count > (uint64_t)constants_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          qoff + LP_QUANT_DESC_OFFSET_ZP_REF,
                          (uint64_t)constants_size,
                          (uint64_t)q->zp_ref + (uint64_t)q->scale_count);
    }
    if (t->dtype == (uint8_t)LP_LD_DTYPE_INT8) {
        if (q->zero_point < -128 || q->zero_point > 127) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 127u,
                              (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_UINT8) {
        if (q->zero_point < 0 || q->zero_point > 255) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 255u,
                              (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_INT4) {
        if (q->zero_point < -8 || q->zero_point > 7) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 7u,
                              (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_UINT4) {
        if (q->zero_point < 0 || q->zero_point > 15) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 15u,
                              (uint64_t)(uint32_t)q->zero_point);
        }
    }
    return LITENPU_OK;
}

static int lp_ld_check_tensor(
    const lp_loaded_package_t *v,
    uint32_t                   idx,
    uint32_t                   tp_off,
    uint32_t                   constants_size,
    lp_load_diag_t            *d)
{
    const uint8_t  *tp;
    lp_tensor_desc_t t;
    uint32_t        bits;
    uint32_t        elem_bytes;
    int             packed4;
    uint32_t        i;
    uint32_t        s;
    uint32_t        ndim;
    uint64_t        count;
    uint64_t        trailing;
    uint64_t        row_logical;
    int             rc;

    if (v->tensors_raw == NULL || idx >= v->tensor_count) {
        return LITENPU_ERR_BOUNDS;
    }
    tp = v->tensors_raw + (size_t)idx * LP_TENSOR_DESC_BYTES;
    lp_load_unpack_tensor(tp, &t);
    ndim = (uint32_t)t.ndim;
    if (ndim > (uint32_t)LP_MAX_DIMS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_NDIM,
                          (uint64_t)LP_MAX_DIMS, ndim);
    }
    if (t.flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_FLAGS, 0u, t.flags);
    }
    if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_LAYOUT_KIND,
                          (uint64_t)LP_LAYOUT_ONCHIP, t.layout_kind);
    }
    rc = lp_ld_dtype_info(t.dtype, &bits, &elem_bytes, &packed4);
    (void)bits;
    if (rc != LITENPU_OK) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                          (uint64_t)LP_LD_DTYPE_INT8, t.dtype);
    }
    if (t.span_count > (uint32_t)LP_MAX_SPANS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_SPAN_COUNT,
                          (uint64_t)LP_MAX_SPANS, t.span_count);
    }
    for (i = ndim; i < (uint32_t)LP_MAX_DIMS; ++i) {
        if (t.dims[i] != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u, 0u,
                              t.dims[i]);
        }
        if (t.elem_strides[i] != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + i * 4u,
                              0u, t.elem_strides[i]);
        }
        if (t.byte_strides[i] != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + i * 4u,
                              0u, t.byte_strides[i]);
        }
    }
    count = 1ULL;
    for (i = 0u; i < ndim; ++i) {
        if (t.dims[i] != 0u && count > (UINT64_MAX / (uint64_t)t.dims[i])) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                              UINT64_MAX, count);
        }
        count *= (uint64_t)t.dims[i];
    }
    if (ndim >= 1u && t.valid_m != 0u && t.valid_m > t.dims[0]) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_VALID_M,
                          (uint64_t)t.dims[0], (uint64_t)t.valid_m);
    }
    if (ndim >= 2u) {
        if (t.valid_n != 0u) {
            if (t.valid_n > t.dims[1]) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  tp_off + LP_TENSOR_DESC_OFFSET_VALID_N,
                                  (uint64_t)t.dims[1], (uint64_t)t.valid_n);
            }
        } else if (ndim == 2u && t.valid_k != 0u && t.valid_k > t.dims[1]) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                              (uint64_t)t.dims[1], (uint64_t)t.valid_k);
        }
    } else if (ndim == 1u) {
        if (t.valid_n != 0u || t.valid_k != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_VALID_N, 0u,
                              (uint64_t)(t.valid_n != 0u ? t.valid_n : t.valid_k));
        }
    }
    if (ndim >= 3u && t.valid_k != 0u && t.valid_k > t.dims[2]) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                          (uint64_t)t.dims[2], (uint64_t)t.valid_k);
    }
    trailing = 1ULL;
    if (ndim >= 2u) {
        for (i = 1u; i < ndim; ++i) {
            if (t.dims[i] != 0u && trailing > (UINT64_MAX / (uint64_t)t.dims[i])) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                                  UINT64_MAX, trailing);
            }
            trailing *= (uint64_t)t.dims[i];
        }
    }
    if (packed4 != 0) {
        if (trailing > (UINT64_MAX - 1ULL)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                              UINT64_MAX, trailing);
        }
        row_logical = (trailing + 1ULL) / 2ULL;
    } else {
        if (trailing > (UINT64_MAX / (uint64_t)elem_bytes)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                              UINT64_MAX, trailing);
        }
        row_logical = trailing * (uint64_t)elem_bytes;
    }
    if (t.layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && ndim >= 2u) {
        if (row_logical > 0xFFFFFFFFULL) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                              0xFFFFFFFFULL, row_logical);
        }
        if (t.row_stride_bytes != 0u &&
            (uint64_t)t.row_stride_bytes < row_logical) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                              row_logical, (uint64_t)t.row_stride_bytes);
        }
        if (t.row_stride_bytes != 0u && t.byte_strides[0] != 0u &&
            t.byte_strides[0] != t.row_stride_bytes) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES,
                              (uint64_t)t.row_stride_bytes, (uint64_t)t.byte_strides[0]);
        }
    }
    if (t.layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && packed4 == 0) {
        uint64_t dense_elem = 1ULL;
        for (i = ndim; i > 0u; --i) {
            uint32_t idx = i - 1u;
            if (t.elem_strides[idx] != 0u &&
                (uint64_t)t.elem_strides[idx] != dense_elem) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + idx * 4u,
                                  dense_elem, (uint64_t)t.elem_strides[idx]);
            }
            dense_elem *= (uint64_t)t.dims[idx];
        }
        for (i = 0u; i < ndim; ++i) {
            if (t.elem_strides[i] != 0u) {
                uint64_t bs = (uint64_t)t.elem_strides[i] * (uint64_t)elem_bytes;
                if (bs > 0xFFFFFFFFULL) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                      LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                      tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + i * 4u,
                                      0xFFFFFFFFULL, bs);
                }
                if (t.byte_strides[i] != 0u &&
                    (uint64_t)t.byte_strides[i] < bs) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                      LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                      tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + i * 4u,
                                      bs, (uint64_t)t.byte_strides[i]);
                } else if (i > 0u && t.byte_strides[i] != 0u &&
                           (uint64_t)t.byte_strides[i] != bs) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                      LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                      tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + i * 4u,
                                      bs, (uint64_t)t.byte_strides[i]);
                }
            }
        }
    }
    for (s = 0u; s < (uint32_t)t.span_count; ++s) {
        const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                            (size_t)s * LP_MEMORY_SPAN_BYTES;
        uint32_t slot = (uint32_t)lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
        uint16_t sflags = lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
        uint32_t sp_off = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
        uint32_t sp_len = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
        uint32_t sp_res = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
        if (slot >= v->buffer_count || v->buffers_raw == NULL) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_SPANS +
                                  s * LP_MEMORY_SPAN_BYTES +
                                  LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT,
                              (uint64_t)v->buffer_count, slot);
        }
        if (sflags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_SPANS +
                                  s * LP_MEMORY_SPAN_BYTES +
                                  LP_MEMORY_SPAN_OFFSET_FLAGS,
                              0u, sflags);
        }
        if (sp_res != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_SPANS +
                                  s * LP_MEMORY_SPAN_BYTES +
                                  LP_MEMORY_SPAN_OFFSET_RESERVED,
                              0u, sp_res);
        }
        if ((uint64_t)sp_off + (uint64_t)sp_len >
            lp_ld_buffer_size(v->buffers_raw, slot)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_SPANS +
                                  s * LP_MEMORY_SPAN_BYTES +
                                  LP_MEMORY_SPAN_OFFSET_BYTE_LEN,
                              lp_ld_buffer_size(v->buffers_raw, slot),
                              (uint64_t)sp_off + (uint64_t)sp_len);
        }
        if ((uint64_t)t.offset_bytes > lp_ld_buffer_size(v->buffers_raw, slot)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              tp_off + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,
                              lp_ld_buffer_size(v->buffers_raw, slot),
                              (uint64_t)t.offset_bytes);
        }
    }
    if (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP && t.span_count == 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          tp_off + LP_TENSOR_DESC_OFFSET_SPAN_COUNT, 1u, 0u);
    }
    rc = lp_ld_check_tensor_quant(&t, tp_off, constants_size, d);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return LITENPU_OK;
}

static int lp_ld_harden_loaded(lp_loaded_package_t *v, lp_load_diag_t *d)
{
    uint32_t exec_off = 0u;
    uint32_t buffers_off = 0u;
    uint32_t tensors_off = 0u;
    uint32_t templates_off = 0u;
    uint32_t i;
    uint32_t j;
    uint64_t model_bytes = 0ULL;
    uint64_t workspace_bytes = 0ULL;
    uint32_t sec_count;
    lp_ld_section_t sec[LP_MAX_SECTIONS];

    sec_count = v->header.section_count;
    if (sec_count > (uint32_t)LP_MAX_SECTIONS || v->pkg == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 0u, sec_count);
    }
    for (i = 0u; i < sec_count; ++i) {
        lp_ld_unpack_section(v->pkg + v->header.directory_offset +
                             (size_t)i * v->header.directory_entry_size, &sec[i]);
        if (sec[i].section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_off = sec[i].offset;
        } else if (sec[i].section_id == LP_SECTION_ID_BUFFERS) {
            buffers_off = sec[i].offset;
        } else if (sec[i].section_id == LP_SECTION_ID_TENSORS) {
            tensors_off = sec[i].offset;
        } else if (sec[i].section_id == LP_SECTION_ID_TEMPLATES) {
            templates_off = sec[i].offset;
        }
    }
    if (v->header.flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_FLAGS,
                          0u, v->header.flags);
    }
    if (v->plan.flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          exec_off + LP_PLAN_HEADER_OFFSET_FLAGS, 0u,
                          v->plan.flags);
    }
    if (v->buffers_raw == NULL && v->buffer_count > 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_BUFFERS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    for (i = 0u; i < v->buffer_count; ++i) {
        const uint8_t *bp = v->buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES;
        lp_buffer_slot_t b;
        uint64_t slot_bytes;
        lp_load_unpack_buffer(bp, &b);
        if (b.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              buffers_off + i * LP_BUFFER_SLOT_BYTES +
                                  LP_BUFFER_SLOT_OFFSET_FLAGS,
                              0u, b.flags);
        }
        if (b.copies < 1u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              buffers_off + i * LP_BUFFER_SLOT_BYTES +
                                  LP_BUFFER_SLOT_OFFSET_COPIES,
                              1u, b.copies);
        }
        if (b.size > UINT64_MAX / (uint64_t)b.copies) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              buffers_off + i * LP_BUFFER_SLOT_BYTES +
                                  LP_BUFFER_SLOT_OFFSET_SIZE,
                              UINT64_MAX, b.size);
        }
        slot_bytes = b.size * (uint64_t)b.copies;
        if (b.owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
            b.owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT) {
            if (model_bytes > UINT64_MAX - slot_bytes) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  buffers_off + i * LP_BUFFER_SLOT_BYTES,
                                  UINT64_MAX, model_bytes);
            }
            model_bytes += slot_bytes;
        } else {
            if (workspace_bytes > UINT64_MAX - slot_bytes) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  buffers_off + i * LP_BUFFER_SLOT_BYTES,
                                  UINT64_MAX, workspace_bytes);
            }
            workspace_bytes += slot_bytes;
        }
    }
    if (model_bytes > UINT64_MAX - (uint64_t)v->templates_bytes) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          UINT64_MAX, model_bytes);
    }
    model_bytes += (uint64_t)v->templates_bytes;
    if (model_bytes >
        UINT64_MAX - (uint64_t)v->reloc_count * (uint64_t)LP_RELOC_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          UINT64_MAX, model_bytes);
    }
    model_bytes += (uint64_t)v->reloc_count * (uint64_t)LP_RELOC_BYTES;

    for (i = 0u; i < v->tensor_count; ++i) {
        int rc = lp_ld_check_tensor(v, i, tensors_off + i * LP_TENSOR_DESC_BYTES,
                                    v->constants_bytes, d);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0u; i < v->step_count; ++i) {
        lp_step_t step;
        uint64_t  lo_i;
        uint64_t  hi_i;
        lp_load_unpack_step(v->steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              (uint32_t)(v->steps_raw - v->pkg) + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_TEMPLATE_SIZE,
                              0u, step.template_size);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              (uint32_t)(v->steps_raw - v->pkg) + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_PAYLOAD_KIND,
                              (uint64_t)LP_PAYLOAD_NONE, step.payload_kind);
        }
        if (step.template_size == 0u) {
            continue;
        }
        lo_i = (uint64_t)step.template_offset;
        hi_i = lo_i + (uint64_t)step.template_size;
        for (j = 0u; j < i; ++j) {
            lp_step_t other;
            uint64_t  lo_j;
            uint64_t  hi_j;
            lp_load_unpack_step(v->steps_raw + (size_t)j * LP_STEP_BYTES, &other);
            if (other.template_size == 0u) {
                continue;
            }
            lo_j = (uint64_t)other.template_offset;
            hi_j = lo_j + (uint64_t)other.template_size;
            if (lo_i < hi_j && lo_j < hi_i) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  (uint32_t)(v->steps_raw - v->pkg) +
                                      i * LP_STEP_BYTES +
                                      LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                  lo_j, lo_i);
            }
        }
    }
    if (v->templates_bytes % LP_HW_TILE_DESC_BYTES != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_HW_TILE_DESC_BYTES, v->templates_bytes);
    }
    for (i = 0u; i < v->templates_bytes / LP_HW_TILE_DESC_BYTES; ++i) {
        const uint8_t *desc = v->templates_raw + (size_t)i * LP_HW_TILE_DESC_BYTES;
        uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
        uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                          LP_HW_TILE_DESC_OPCODE_MASK;
        if (opcode > (uint32_t)LP_HW_TILE_DESC_OP_NOP_FENCE) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                              LP_LOAD_INDEX_NONE, i,
                              templates_off + (i * LP_HW_TILE_DESC_BYTES) +
                                  LP_HW_TILE_DESC_W15_OFFSET,
                              (uint64_t)LP_HW_TILE_DESC_OP_NOP_FENCE, opcode);
        }
        if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
            uint32_t space_id = (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) &
                                LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
            if (space_id > (uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                  LP_SECTION_ID_TEMPLATES, LP_LOAD_INDEX_NONE, i,
                                  templates_off + (i * LP_HW_TILE_DESC_BYTES) +
                                      LP_HW_TILE_DESC_W15_OFFSET,
                                  (uint64_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID,
                                  space_id);
            }
        }
    }
    v->model_resident_bytes = model_bytes;
    v->workspace_bytes = workspace_bytes;
    v->onchip_required_bytes = v->plan.total_onchip_bytes;
    return LITENPU_OK;
}

/* Build Views + Hardening ---------------------------------------------------------------------- */

static int lp_ld_build_views(
    const uint8_t         *pkg,
    uint32_t               pkg_bytes,
    lp_loaded_package_t   *out,
    lp_load_diag_t        *d)
{
    lp_ld_section_t  sections[LP_MAX_SECTIONS];
    uint32_t         sec_count;
    uint32_t         i;
    const uint8_t   *exec_raw;
    const uint8_t   *tensors_raw;
    const uint8_t   *steps_raw;
    const uint8_t   *buffers_raw;
    const uint8_t   *templates_raw;
    const uint8_t   *relocs_raw;
    const uint8_t   *names_raw;
    const uint8_t   *constants_raw;
    uint32_t         exec_size;
    uint32_t         tensors_size;
    uint32_t         steps_size;
    uint32_t         buffers_size;
    uint32_t         templates_size;
    uint32_t         relocs_size;
    uint32_t         names_size;
    uint32_t         constants_size;
    lp_loaded_package_t view;
    int              rc;

    lp_ld_zero_bytes(&view, sizeof(view));
    lp_load_unpack_header(pkg, &view.header);
    sec_count = view.header.section_count;
    if (sec_count > (uint32_t)LP_MAX_SECTIONS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, (uint64_t)LP_MAX_SECTIONS,
                          sec_count);
    }
    for (i = 0u; i < sec_count; ++i) {
        lp_ld_unpack_section(pkg + view.header.directory_offset +
                             (size_t)i * view.header.directory_entry_size,
                             &sections[i]);
    }
    exec_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                    LP_SECTION_ID_EXEC_PLAN, &exec_size, NULL);
    tensors_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                       LP_SECTION_ID_TENSORS, &tensors_size, NULL);
    steps_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                     LP_SECTION_ID_STEPS, &steps_size, NULL);
    buffers_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                       LP_SECTION_ID_BUFFERS, &buffers_size, NULL);
    templates_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                         LP_SECTION_ID_TEMPLATES,
                                         &templates_size, NULL);
    relocs_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                      LP_SECTION_ID_RELOCS, &relocs_size, NULL);
    names_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                     LP_SECTION_ID_NAMES, &names_size, NULL);
    constants_raw = lp_ld_locate_section(pkg, sections, sec_count,
                                         LP_SECTION_ID_CONSTANTS,
                                         &constants_size, NULL);
    if (exec_raw == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES ||
        tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PLAN_HEADER_BYTES, exec_size);
    }
    lp_load_unpack_plan_header(exec_raw, &view.plan);
    view.pkg = pkg;
    view.pkg_bytes = pkg_bytes;
    view.tensors_raw = tensors_raw;
    view.tensor_count = view.plan.tensor_count;
    view.steps_raw = steps_raw;
    view.step_count = view.plan.step_count;
    view.waits_raw = steps_raw + (size_t)view.step_count * LP_STEP_BYTES;
    view.waits_count = view.plan.waits_count;
    view.access_raw = view.waits_raw + (size_t)view.waits_count * 4u;
    view.access_count = view.plan.access_count;
    view.stage_raw = view.access_raw +
                     (size_t)view.access_count * LP_ACCESS_BYTES;
    view.stage_count = view.plan.stage_count;
    view.buffers_raw = buffers_raw;
    view.buffer_count = view.plan.buffer_count;
    view.templates_raw = templates_raw;
    view.templates_bytes = templates_size;
    view.relocs_raw = relocs_raw;
    view.reloc_count = view.plan.reloc_count;
    view.names_raw = names_raw;
    view.names_bytes = names_size;
    view.constants_raw = constants_raw;
    view.constants_bytes = constants_size;
    (void)tensors_size;
    (void)steps_size;
    (void)buffers_size;
    (void)relocs_size;

    rc = lp_ld_harden_loaded(&view, d);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *out = view;
    return LITENPU_OK;
}

/* Diagnostic Pass Mirroring Frozen Phase 3A Validator Order ------------------------------------ */

static int lp_ld_step_effective_deps_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *waits_raw,
    uint32_t         waits_count,
    uint32_t        *deps,
    uint32_t        *ndeps)
{
    uint32_t i;

    if (step->waits_count > 0u) {
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (step->waits_offset > waits_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((step->flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0u ||
        step->waits_count > 0u) {
        *ndeps = step->waits_count;
        for (i = 0u; i < step->waits_count; ++i) {
            deps[i] = lp_ld_rd32(waits_raw +
                                 (size_t)(step->waits_offset + i) * 4u);
        }
    } else if (step_index > 0u) {
        deps[0] = step_index - 1u;
        *ndeps = 1u;
    } else {
        *ndeps = 0u;
    }
    return LITENPU_OK;
}

static void lp_ld_bits_clear(uint32_t *bits, uint32_t words)
{
    uint32_t i;

    for (i = 0u; i < words; ++i) {
        bits[i] = 0u;
    }
}

static void lp_ld_bits_set(uint32_t *bits, uint32_t idx)
{
    bits[idx >> 5] |= (uint32_t)(1u << (idx & 31u));
}

static int lp_ld_bits_test(const uint32_t *bits, uint32_t idx)
{
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

static int lp_ld_access_conflict(
    const lp_access_t *a,
    const lp_access_t *b)
{
    int      a_write;
    int      b_write;
    uint64_t a_start;
    uint64_t a_end;
    uint64_t b_start;
    uint64_t b_end;
    uint64_t start;
    uint64_t end;

    if (a->buffer_slot != b->buffer_slot) {
        return 0;
    }
    a_write = (a->mode == (uint8_t)LP_ACCESS_WRITE ||
               a->mode == (uint8_t)LP_ACCESS_RW);
    b_write = (b->mode == (uint8_t)LP_ACCESS_WRITE ||
               b->mode == (uint8_t)LP_ACCESS_RW);
    if (a_write == 0 && b_write == 0) {
        return 0;
    }
    a_start = (uint64_t)a->byte_offset;
    a_end   = a_start + (uint64_t)a->byte_len;
    b_start = (uint64_t)b->byte_offset;
    b_end   = b_start + (uint64_t)b->byte_len;
    start = (a_start > b_start) ? a_start : b_start;
    end   = (a_end < b_end) ? a_end : b_end;
    return (start < end) ? 1 : 0;
}

static int lp_ld_validate_tile_loop_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *stage_raw,
    uint32_t         total_stages,
    const uint8_t   *access_raw,
    uint32_t         total_access,
    const uint8_t   *buffers_raw,
    uint32_t         buffer_count,
    uint32_t         steps_off,
    lp_load_diag_t  *d)
{
    uint32_t tile_count = step->tile_loop.tile_count;
    uint32_t pipe_depth = (uint32_t)step->tile_loop.pipe_depth;
    uint32_t stage_offset = (uint32_t)step->tile_loop.stage_offset;
    uint32_t nstages = (uint32_t)step->tile_loop.stage_count;
    uint32_t prev_lag = 0u;
    int      have_prev = 0;
    int      has_tile_lag0 = 0;
    uint32_t written[(LP_MAX_BUFFERS + 31u) / 32u];
    uint32_t i;
    uint32_t step_field = steps_off + step_index * LP_STEP_BYTES +
                          LP_STEP_OFFSET_TILE_LOOP;

    if (tile_count == 0u && pipe_depth == 0u && nstages == 0u) {
        return LITENPU_OK;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE, step_field,
                          (uint64_t)LP_STEP_COMPUTE_HW, step->kind);
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_RESERVED0, 0u,
                          (uint64_t)step->tile_loop.reserved0);
    }
    if (tile_count < 1u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_TILE_COUNT, 1u,
                          tile_count);
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                          (uint64_t)LP_MAX_PIPE_DEPTH, pipe_depth);
    }
    if (nstages == 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT, 1u, 0u);
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_COUNT,
                          (uint64_t)LP_MAX_TILE_STAGES, nstages);
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)total_stages) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          step_field + LP_TILE_LOOP_OFFSET_STAGE_OFFSET,
                          (uint64_t)total_stages, (uint64_t)stage_offset + nstages);
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t st;
        uint32_t        lag;
        uint32_t        a;
        lp_load_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES,
                             &st);
        lag = (uint32_t)st.lag;
        if (st.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)LP_ENGINE_SYNC, st.engine_id);
        }
        if (st.reserved0 != 0u || st.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              0u, (uint64_t)(st.reserved0 != 0u ? st.reserved0 : st.reserved1));
        }
        if (have_prev != 0 && lag < prev_lag) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              prev_lag, lag);
        }
        if (pipe_depth == 0u && lag != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field, 0u, lag);
        }
        if (lag > pipe_depth) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              pipe_depth, lag);
        }
        if (st.engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st.access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)LP_MAX_STAGE_ACCESS, st.access_count);
        }
        if ((uint64_t)st.access_offset + (uint64_t)st.access_count >
            (uint64_t)total_access) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              step_index, LP_LOAD_INDEX_NONE, step_field,
                              (uint64_t)total_access,
                              (uint64_t)st.access_offset + st.access_count);
        }
        for (a = 0u; a < st.access_count; ++a) {
            lp_access_t acc;
            lp_load_unpack_access(access_raw +
                (size_t)(st.access_offset + a) * LP_ACCESS_BYTES, &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)LP_ACCESS_RW, acc.mode);
            }
            if (acc.reserved != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  0u, acc.reserved);
            }
            if ((acc.flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)LP_ACCESS_FLAGS_RESERVED_MASK, acc.flags);
            }
            if (buffers_raw != NULL) {
                uint64_t end;
                uint32_t copies;
                uint32_t copy_index;
                if ((uint32_t)acc.buffer_slot >= buffer_count) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)buffer_count, acc.buffer_slot);
                }
                copies = (uint32_t)buffers_raw[
                    (size_t)acc.buffer_slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                copy_index = lp_ld_access_copy_index(&acc);
                if (copies < 1u || copy_index >= copies) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)copies, copy_index);
                }
                end = (uint64_t)acc.byte_offset + (uint64_t)acc.byte_len;
                if (end > lp_ld_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      lp_ld_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot),
                                      end);
                }
            }
            if (acc.mode == (uint8_t)LP_ACCESS_WRITE ||
                acc.mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc.buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_ld_bits_set(written, (uint32_t)acc.buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE, step_field,
                          (uint64_t)LP_ENGINE_ID_TILE, (uint64_t)LP_ENGINE_SYNC);
    }
    if (pipe_depth > 0u && buffers_raw != NULL) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_ld_bits_test(written, slot) != 0) {
                uint32_t copies = (uint32_t)buffers_raw[
                    (size_t)slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                if (copies < pipe_depth) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      step_index, LP_LOAD_INDEX_NONE, step_field,
                                      (uint64_t)pipe_depth, copies);
                }
            }
        }
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t si;
        uint32_t        lag_i;
        uint32_t        j;
        lp_load_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES,
                             &si);
        lag_i = (uint32_t)si.lag;
        for (j = i + 1u; j < nstages; ++j) {
            lp_tile_stage_t sj;
            uint32_t        lag_j;
            uint32_t        ai;
            uint32_t        aj;
            uint32_t        diff;
            lp_load_unpack_stage(stage_raw +
                                 (size_t)(stage_offset + j) * LP_TILE_STAGE_BYTES,
                                 &sj);
            lag_j = (uint32_t)sj.lag;
            diff = (lag_i > lag_j) ? (lag_i - lag_j) : (lag_j - lag_i);
            if (diff >= tile_count) {
                continue;
            }
            if (si.engine_id == sj.engine_id) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  step_index, LP_LOAD_INDEX_NONE, step_field,
                                  (uint64_t)si.engine_id, (uint64_t)sj.engine_id);
            }
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                uint32_t    copy_a;
                lp_load_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                copy_a = lp_ld_access_copy_index(&a);
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    uint32_t    copy_b;
                    lp_load_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    copy_b = lp_ld_access_copy_index(&b);
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_ld_access_conflict(&a, &b) != 0) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
                                          LP_SECTION_ID_STEPS, step_index,
                                          LP_LOAD_INDEX_NONE, step_field,
                                          0u, a.buffer_slot);
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int lp_ld_diag_step_access(
    const lp_access_t *acc,
    const uint8_t     *buffers_raw,
    uint32_t           buffer_count,
    uint32_t           step_index,
    uint32_t           field_off,
    lp_load_diag_t    *d)
{
    if (acc->mode > (uint8_t)LP_ACCESS_RW) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_MODE,
                          (uint64_t)LP_ACCESS_RW, acc->mode);
    }
    if (acc->reserved != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_RESERVED,
                          0u, acc->reserved);
    }
    if (acc->flags != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_FLAGS, 0u, acc->flags);
    }
    if ((uint32_t)acc->buffer_slot >= buffer_count) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_BUFFER_SLOT,
                          (uint64_t)buffer_count, acc->buffer_slot);
    }
    if ((uint64_t)acc->byte_offset + (uint64_t)acc->byte_len >
        lp_ld_buffer_size(buffers_raw, (uint32_t)acc->buffer_slot)) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                          step_index, LP_LOAD_INDEX_NONE,
                          field_off + LP_ACCESS_OFFSET_BYTE_LEN,
                          lp_ld_buffer_size(buffers_raw, (uint32_t)acc->buffer_slot),
                          (uint64_t)acc->byte_offset + (uint64_t)acc->byte_len);
    }
    return LITENPU_OK;
}

static int lp_ld_diag_pass(
    const uint8_t          *pkg,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_geometry,
    uint32_t                available_features,
    lp_load_diag_t         *d)
{
    lp_hw_geometry_t geom;
    lp_plan_header_t ph;
    lp_ld_section_t  sections[LP_MAX_SECTIONS];
    uint32_t         section_count;
    uint32_t         total_size;
    uint32_t         header_size;
    uint32_t         dir_offset;
    uint32_t         entry_size;
    uint32_t         required_features;
    uint64_t         dir_end;
    uint32_t         i;
    int              exec_plan_count = 0;
    uint32_t         seen_mask = 0u;
    const uint8_t   *exec_payload;
    uint32_t         exec_size;
    const uint8_t   *exec_off_ptr = NULL;
    const uint8_t   *tensors_raw;
    uint32_t         tensors_size;
    const uint8_t   *steps_raw;
    uint32_t         steps_size;
    const uint8_t   *buffers_raw;
    uint32_t         buffers_size;
    const uint8_t   *templates_raw;
    uint32_t         templates_size;
    const uint8_t   *relocs_raw;
    uint32_t         relocs_size;
    const uint8_t   *names_raw;
    uint32_t         names_size;
    const uint8_t   *constants_raw;
    uint32_t         constants_size;
    uint32_t         waits_count;
    uint32_t         access_count;
    uint32_t         stage_count;
    uint32_t         step_count;
    uint32_t         buffer_count;
    uint32_t         tensor_count;
    uint32_t         reloc_count;
    uint32_t         name_count;
    uint64_t         waits_off;
    uint64_t         access_off;
    uint64_t         stage_off;
    uint64_t         expected_steps_size;
    uint32_t         source_op_count;
    int              has_pipelined = 0;
    uint32_t         piped_step = LP_LOAD_INDEX_NONE;
    uint32_t         piped_depth = 0u;
    uint32_t         templates_off = 0u;
    uint32_t         relocs_off = 0u;
    uint32_t         buffers_off = 0u;
    uint32_t         tensors_off = 0u;
    uint32_t         steps_off = 0u;
    uint32_t         names_off = 0u;
    uint32_t         constants_off = 0u;
    int              rc;

    if (pkg == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_NULL_PTR, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    if (pkg_bytes < 8u) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 8u, pkg_bytes);
    }
    if (lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC) != LP_PKG_V6_MAGIC) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_MAGIC, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_MAGIC,
                          (uint64_t)LP_PKG_V6_MAGIC,
                          lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC));
    }
    if (lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION) != LP_PKG_V6_ABI_VERSION) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_ABI, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_ABI_VERSION,
                          (uint64_t)LP_PKG_V6_ABI_VERSION,
                          lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION));
    }
    if (pkg_bytes < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, pkg_bytes);
    }
    header_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    total_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    section_count = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    required_features = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    dir_offset = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    entry_size = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    if (header_size != (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, header_size);
    }
    if (dir_offset != (uint32_t)LP_PKG_V6_DIRECTORY_OFFSET) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                          (uint64_t)LP_PKG_V6_DIRECTORY_OFFSET, dir_offset);
    }
    if (entry_size != (uint32_t)LP_SECTION_ENTRY_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE,
                          (uint64_t)LP_SECTION_ENTRY_BYTES, entry_size);
    }
    {
        uint32_t hflags = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_FLAGS);
        if (hflags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_FLAGS,
                              0u, hflags);
        }
    }
    for (i = 0u; i < 12u; ++i) {
        uint32_t r = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
        if (r != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u,
                              0u, r);
        }
    }
    lp_load_unpack_geometry(pkg + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &geom);
    if (geom.reserved != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                              LP_HW_GEOMETRY_OFFSET_RESERVED,
                          0u, geom.reserved);
    }
    if (section_count > (uint32_t)LP_MAX_SECTIONS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT,
                          (uint64_t)LP_MAX_SECTIONS, section_count);
    }
    if (total_size < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)LP_PKG_V6_HEADER_BYTES, total_size);
    }
    if (pkg_bytes < total_size) {
        return lp_ld_fail(d, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)total_size, pkg_bytes);
    }
    if (pkg_bytes != total_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                          (uint64_t)total_size, pkg_bytes);
    }
    dir_end = (uint64_t)dir_offset +
              (uint64_t)section_count * (uint64_t)entry_size;
    if (dir_end > (uint64_t)total_size) {
        return lp_ld_fail(d, LITENPU_ERR_BOUNDS, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                          (uint64_t)total_size, dir_end);
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t  *ep = pkg + dir_offset + (size_t)i * entry_size;
        lp_ld_section_t *e = &sections[i];
        uint32_t        align;
        uint64_t        end;
        uint32_t        entry_pos = dir_offset + i * entry_size;
        lp_ld_unpack_section(ep, e);
        if (e->reserved != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_RESERVED,
                              0u, e->reserved);
        }
        if ((e->flags & (uint16_t)~LP_SECTION_FLAGS_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_FLAGS,
                              (uint64_t)LP_SECTION_FLAGS_MASK, e->flags);
        }
        align = e->alignment;
        if (align == 0u || (align & (align - 1u)) != 0u ||
            align > (uint32_t)LP_PKG_ALIGNMENT) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_ALIGNMENT,
                              (uint64_t)LP_PKG_ALIGNMENT, align);
        }
        if ((uint64_t)e->offset < dir_end) {
            return lp_ld_fail(d, LITENPU_ERR_BOUNDS, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                              dir_end, e->offset);
        }
        if ((e->offset % align) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                              0u, e->offset % align);
        }
        end = (uint64_t)e->offset + (uint64_t)e->size;
        if (end > (uint64_t)total_size) {
            return lp_ld_fail(d, LITENPU_ERR_BOUNDS, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_SIZE,
                              (uint64_t)total_size, end);
        }
        if (e->section_id < LP_SECTION_ID_EXEC_PLAN ||
            e->section_id > LP_SECTION_ID_CONSTANTS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              entry_pos + LP_SECTION_ENTRY_OFFSET_SECTION_ID,
                              (uint64_t)LP_SECTION_ID_EXEC_PLAN, e->section_id);
        }
        if (e->section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_plan_count += 1;
        }
    }
    if (exec_plan_count != 1) {
        return lp_ld_fail(d, LITENPU_ERR_PLAN_COUNT, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          dir_offset, 1u, (uint64_t)exec_plan_count);
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t bit = (uint32_t)1u << (sections[i].section_id - 1u);
        if ((seen_mask & bit) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u, 0u,
                              sections[i].section_id);
        }
        seen_mask |= bit;
    }
    {
        uint32_t required_mask = 0u;
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_EXEC_PLAN - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_TENSORS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_STEPS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_BUFFERS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_TEMPLATES - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_RELOCS - 1u);
        required_mask |= (uint32_t)1u << (LP_SECTION_ID_CONSTANTS - 1u);
        if ((seen_mask & required_mask) != required_mask) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                              LP_LOAD_INDEX_NONE, 0u,
                              (uint64_t)required_mask, (uint64_t)seen_mask);
        }
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t j;
        if (sections[i].size == 0u) {
            continue;
        }
        for (j = i + 1u; j < section_count; ++j) {
            uint64_t si;
            uint64_t ei;
            uint64_t sj;
            uint64_t ej;
            if (sections[j].size == 0u) {
                continue;
            }
            si = (uint64_t)sections[i].offset;
            ei = si + (uint64_t)sections[i].size;
            sj = (uint64_t)sections[j].offset;
            ej = sj + (uint64_t)sections[j].size;
            if (si < ej && sj < ei) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[j].section_id,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  sections[j].offset, ei, sj);
            }
        }
    }
    {
        uint32_t stored = lp_ld_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32);
        uint32_t computed = lp_ld_crc32(pkg + header_size,
                                        (size_t)(total_size - header_size));
        if (computed != stored) {
            return lp_ld_fail(d, LITENPU_ERR_CRC_MISMATCH, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32,
                              stored, computed);
        }
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t *payload = pkg + sections[i].offset;
        uint32_t       computed_crc = lp_ld_crc32(payload, (size_t)sections[i].size);
        uint64_t       computed_hash = lp_ld_fnv1a64(payload, (size_t)sections[i].size);
        if (computed_crc != sections[i].crc32) {
            return lp_ld_fail(d, LITENPU_ERR_CRC_MISMATCH, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              dir_offset + i * entry_size +
                                  LP_SECTION_ENTRY_OFFSET_CRC32,
                              sections[i].crc32, computed_crc);
        }
        if (computed_hash != sections[i].hash) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, sections[i].section_id,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              dir_offset + i * entry_size +
                                  LP_SECTION_ENTRY_OFFSET_HASH,
                              sections[i].hash, computed_hash);
        }
    }
    {
        uint64_t computed = lp_hw_geometry_compute_hash(&geom);
        if (geom.hash != computed) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                                  LP_HW_GEOMETRY_OFFSET_HASH,
                              geom.hash, computed);
        }
    }
    exec_off_ptr = lp_ld_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_EXEC_PLAN, &exec_size, NULL);
    if (exec_off_ptr == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_PLAN_HEADER_BYTES, exec_size);
    }
    exec_payload = exec_off_ptr;
    {
        uint32_t exec_pos = (uint32_t)(exec_payload - pkg);
        lp_load_unpack_plan_header(exec_payload, &ph);
        if (ph.schema_version != (uint32_t)LP_PLAN_SCHEMA_VERSION) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION,
                              (uint64_t)LP_PLAN_SCHEMA_VERSION, ph.schema_version);
        }
        if (ph.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_FLAGS,
                              0u, ph.flags);
        }
        if (ph.tensor_section_id != LP_SECTION_ID_TENSORS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID,
                              LP_SECTION_ID_TENSORS, ph.tensor_section_id);
        }
        if (ph.step_section_id != LP_SECTION_ID_STEPS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID,
                              LP_SECTION_ID_STEPS, ph.step_section_id);
        }
        if (ph.buffer_section_id != LP_SECTION_ID_BUFFERS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID,
                              LP_SECTION_ID_BUFFERS, ph.buffer_section_id);
        }
        if (ph.template_section_id != LP_SECTION_ID_TEMPLATES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID,
                              LP_SECTION_ID_TEMPLATES, ph.template_section_id);
        }
        if (ph.reloc_section_id != LP_SECTION_ID_RELOCS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID,
                              LP_SECTION_ID_RELOCS, ph.reloc_section_id);
        }
        if (ph.name_section_id != LP_SECTION_ID_NAMES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID,
                              LP_SECTION_ID_NAMES, ph.name_section_id);
        }
        if (ph.constant_section_id != LP_SECTION_ID_CONSTANTS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID,
                              LP_SECTION_ID_CONSTANTS, ph.constant_section_id);
        }
        if (ph.exec_plan_section_id != LP_SECTION_ID_EXEC_PLAN) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              exec_pos + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID,
                              LP_SECTION_ID_EXEC_PLAN, ph.exec_plan_section_id);
        }
    }
    if (ph.tensor_count > LP_MAX_TENSORS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_TENSOR_COUNT,
                          (uint64_t)LP_MAX_TENSORS, ph.tensor_count);
    }
    if (ph.step_count > LP_MAX_STEPS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_STEP_COUNT,
                          (uint64_t)LP_MAX_STEPS, ph.step_count);
    }
    if (ph.buffer_count > LP_MAX_BUFFERS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_BUFFER_COUNT,
                          (uint64_t)LP_MAX_BUFFERS, ph.buffer_count);
    }
    if (ph.template_count > LP_MAX_TEMPLATES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT,
                          (uint64_t)LP_MAX_TEMPLATES, ph.template_count);
    }
    if (ph.reloc_count > LP_MAX_RELOCS) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_RELOC_COUNT,
                          (uint64_t)LP_MAX_RELOCS, ph.reloc_count);
    }
    if (ph.name_count > LP_MAX_NAME_COUNT) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NAME_COUNT,
                          (uint64_t)LP_MAX_NAME_COUNT, ph.name_count);
    }
    if (ph.waits_count > (uint32_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_WAITS_COUNT,
                          (uint64_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP,
                          ph.waits_count);
    }
    if (ph.access_count >
        (uint32_t)LP_MAX_STEPS *
            ((uint32_t)LP_MAX_ACCESS_PER_STEP +
             (uint32_t)LP_MAX_TILE_STAGES * (uint32_t)LP_MAX_STAGE_ACCESS)) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_ACCESS_COUNT,
                          0xFFFFFFFFULL, ph.access_count);
    }
    if (ph.stage_count > (uint32_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_STAGE_COUNT,
                          (uint64_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES,
                          ph.stage_count);
    }
    tensors_raw = lp_ld_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_TENSORS, &tensors_size,
                                       &tensors_off);
    steps_raw = lp_ld_locate_section(pkg, sections, section_count,
                                     LP_SECTION_ID_STEPS, &steps_size, &steps_off);
    buffers_raw = lp_ld_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_BUFFERS, &buffers_size,
                                       &buffers_off);
    templates_raw = lp_ld_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_TEMPLATES,
                                         &templates_size, &templates_off);
    relocs_raw = lp_ld_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_RELOCS, &relocs_size,
                                      &relocs_off);
    names_raw = lp_ld_locate_section(pkg, sections, section_count,
                                     LP_SECTION_ID_NAMES, &names_size,
                                     &names_off);
    constants_raw = lp_ld_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_CONSTANTS,
                                         &constants_size, &constants_off);
    if (templates_size > LP_MAX_TEMPLATES_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_MAX_TEMPLATES_BYTES, templates_size);
    }
    if (constants_size > LP_MAX_CONSTANTS_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_MAX_CONSTANTS_BYTES, constants_size);
    }
    if (names_size > LP_MAX_NAMES_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)LP_MAX_NAMES_BYTES, names_size);
    }
    tensor_count = ph.tensor_count;
    step_count = ph.step_count;
    buffer_count = ph.buffer_count;
    reloc_count = ph.reloc_count;
    name_count = ph.name_count;
    waits_count = ph.waits_count;
    access_count = ph.access_count;
    stage_count = ph.stage_count;
    if ((uint64_t)tensor_count * LP_TENSOR_DESC_BYTES != (uint64_t)tensors_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TENSORS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)tensor_count * LP_TENSOR_DESC_BYTES,
                          tensors_size);
    }
    if ((uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES != (uint64_t)buffers_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_BUFFERS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES,
                          buffers_size);
    }
    if ((uint64_t)reloc_count * LP_RELOC_BYTES != (uint64_t)relocs_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          (uint64_t)reloc_count * LP_RELOC_BYTES, relocs_size);
    }
    waits_off = (uint64_t)step_count * LP_STEP_BYTES;
    access_off = waits_off + (uint64_t)waits_count * 4ULL;
    stage_off = access_off + (uint64_t)access_count * LP_ACCESS_BYTES;
    expected_steps_size = stage_off + (uint64_t)stage_count * LP_TILE_STAGE_BYTES;
    if (expected_steps_size != (uint64_t)steps_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_STEPS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          expected_steps_size, steps_size);
    }
    if (ph.constant_bytes != (uint64_t)constants_size) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                          ph.constant_bytes, constants_size);
    }
    if (ph.num_io > LP_MAX_IO) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NUM_IO,
                          (uint64_t)LP_MAX_IO, ph.num_io);
    }
    if ((uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs > LP_MAX_IO) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_NUM_INPUTS,
                          (uint64_t)LP_MAX_IO,
                          (uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs);
    }
    if (ph.source_op_count > (uint32_t)LP_MAX_SOURCE_OPS + 1u) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT,
                          (uint64_t)LP_MAX_SOURCE_OPS + 1u, ph.source_op_count);
    }
    if (ph.reserved != 0ULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          (uint32_t)(exec_payload - pkg) +
                              LP_PLAN_HEADER_OFFSET_RESERVED,
                          0u, ph.reserved);
    }
    source_op_count = ph.source_op_count;
    if (tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                          LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    /* Names section parse. */
    {
        uint32_t off = 0u;
        for (i = 0u; i < name_count; ++i) {
            uint32_t length;
            if (names_raw == NULL || off > names_size ||
                names_size - off < 4u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, (uint64_t)names_size, off);
            }
            length = lp_ld_rd32(names_raw + off);
            off += 4u;
            if (length > (uint32_t)LP_MAX_NAME_BYTES) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off - 4u,
                                  (uint64_t)LP_MAX_NAME_BYTES, length);
            }
            if (length > names_size - off) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, (uint64_t)(names_size - off), length);
            }
            if (lp_ld_validate_utf8(names_raw + off, length) == 0) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  names_off + off, 0u, length);
            }
            off += length;
        }
        if (names_raw == NULL) {
            if (name_count != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                                  0u, name_count);
            }
        } else if (off != names_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              names_off + off, names_size, off);
        }
    }
    /* Buffers validation. */
    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint32_t         pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_load_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES, &b);
        if (b.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_FLAGS, 0u, b.flags);
        }
        if ((uint32_t)b.slot != i) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_SLOT, i, b.slot);
        }
        if (b.copies < 1u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_COPIES, 1u, b.copies);
        }
        if (b.owner_class > (uint8_t)LP_BUF_OWNER_SCRATCH) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_OWNER_CLASS,
                              (uint64_t)LP_BUF_OWNER_SCRATCH, b.owner_class);
        }
        if (b.alignment != 0u && (b.alignment & (b.alignment - 1u)) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_ALIGNMENT, 0u, b.alignment);
        }
        if (b.reserved0 != 0u || b.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_BUFFER_SLOT_OFFSET_RESERVED0, 0u,
                              (uint64_t)(b.reserved0 != 0u ? b.reserved0 : b.reserved1));
        }
    }
    /* Tensors validation (base schema subset). */
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        uint32_t pos = tensors_off + i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        uint32_t s;
        lp_load_unpack_tensor(tp, &t);
        if (t.ndim > LP_MAX_DIMS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_NDIM,
                              (uint64_t)LP_MAX_DIMS, t.ndim);
        }
        if (t.flags != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_FLAGS, 0u, t.flags);
        }
        if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_LAYOUT_KIND,
                              (uint64_t)LP_LAYOUT_ONCHIP, t.layout_kind);
        }
        if (t.dtype < (uint8_t)LP_LD_DTYPE_INT8 ||
            t.dtype > (uint8_t)LP_LD_DTYPE_FP32) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_DTYPE,
                              (uint64_t)LP_LD_DTYPE_FP32, t.dtype);
        }
        if (t.span_count > LP_MAX_SPANS) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT,
                              (uint64_t)LP_MAX_SPANS, t.span_count);
        }
        for (s = 0u; s < (uint32_t)t.span_count; ++s) {
            const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                                (size_t)s * LP_MEMORY_SPAN_BYTES;
            uint32_t slot = (uint32_t)lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
            uint16_t sflags = lp_ld_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
            uint32_t off = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
            uint32_t len = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
            uint32_t res = lp_ld_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
            uint32_t span_pos = pos + LP_TENSOR_DESC_OFFSET_SPANS +
                                s * LP_MEMORY_SPAN_BYTES;
            if (sflags != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_FLAGS,
                                  0u, sflags);
            }
            if (res != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_RESERVED, 0u, res);
            }
            if (slot >= buffer_count) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT,
                                  (uint64_t)buffer_count, slot);
            }
            if ((uint64_t)off + (uint64_t)len >
                lp_ld_buffer_size(buffers_raw, slot)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  span_pos + LP_MEMORY_SPAN_OFFSET_BYTE_LEN,
                                  lp_ld_buffer_size(buffers_raw, slot),
                                  (uint64_t)off + (uint64_t)len);
            }
            if ((uint64_t)t.offset_bytes >
                lp_ld_buffer_size(buffers_raw, slot)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,
                                  lp_ld_buffer_size(buffers_raw, slot),
                                  (uint64_t)t.offset_bytes);
            }
        }
        if (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP && t.span_count == 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT, 1u, 0u);
        }
        if (t.quant.reserved0 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_RESERVED0,
                              0u, t.quant.reserved0);
        }
        if (t.quant.mode > (uint8_t)LP_QUANT_GROUP_SYM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_MODE,
                              (uint64_t)LP_QUANT_GROUP_SYM, t.quant.mode);
        }
        if (t.quant.group_size != 0u &&
            !(t.quant.group_size == 16u || t.quant.group_size == 32u ||
              t.quant.group_size == 64u || t.quant.group_size == 128u)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_GROUP_SIZE,
                              0u, t.quant.group_size);
        }
        if (t.quant.mode == (uint8_t)LP_QUANT_GROUP_SYM &&
            t.quant.group_size == 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t.quant.scale_count > 0u) {
            uint64_t end = (uint64_t)t.quant.scale_ref +
                           4ULL * (uint64_t)t.quant.scale_count;
            if (end > (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                      LP_QUANT_DESC_OFFSET_SCALE_REF,
                                  constants_size, end);
            }
        } else if (t.quant.scale_ref > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_SCALE_REF,
                              constants_size, t.quant.scale_ref);
        }
        if (t.quant.group_scale_ref > constants_size ||
            t.quant.zp_ref > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                  LP_QUANT_DESC_OFFSET_ZP_REF,
                              constants_size,
                              t.quant.zp_ref > constants_size ?
                                  t.quant.zp_ref : t.quant.group_scale_ref);
        }
        rc = lp_ld_check_tensor_quant(&t, pos, constants_size, d);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (t.source_op_index != (uint16_t)LP_SOURCE_OP_INDEX_NONE) {
            if ((uint32_t)t.source_op_index > (uint32_t)LP_MAX_SOURCE_OPS ||
                (source_op_count > 0u &&
                 (uint32_t)t.source_op_index >= source_op_count)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX,
                                  source_op_count, t.source_op_index);
            }
        }
        if (t.name_ref != (uint16_t)LP_NAME_REF_NONE && t.name_ref >= name_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              pos + LP_TENSOR_DESC_OFFSET_NAME_REF,
                              name_count, t.name_ref);
        }
        (void)constants_off;
    }
    /* Steps validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  pos = steps_off + i * LP_STEP_BYTES;
        uint32_t  a;
        lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind > (uint8_t)LP_STEP_SYNC_RANGE) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_KIND,
                              (uint64_t)LP_STEP_SYNC_RANGE, step.kind);
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_ENGINE_ID,
                              (uint64_t)LP_ENGINE_SYNC, step.engine_id);
        }
        if (step.payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                              (uint64_t)LP_PAYLOAD_GEMM, step.payload_kind);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                              0u, step.template_size);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                              (uint64_t)LP_PAYLOAD_NONE, step.payload_kind);
        }
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_FLAGS,
                              (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.reserved != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE, pos + LP_STEP_OFFSET_RESERVED,
                              0u, step.reserved);
        }
        if (step.source_op_index != (uint16_t)LP_SOURCE_OP_INDEX_NONE) {
            if ((uint32_t)step.source_op_index > (uint32_t)LP_MAX_SOURCE_OPS ||
                (source_op_count > 0u &&
                 (uint32_t)step.source_op_index >= source_op_count)) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_SOURCE_OP_INDEX,
                                  source_op_count, step.source_op_index);
            }
        }
        if (step.name_ref != (uint16_t)LP_NAME_REF_NONE &&
            step.name_ref >= name_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_NAME_REF,
                              name_count, step.name_ref);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_WAITS_COUNT,
                              (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if (step.access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_ACCESS_COUNT,
                              (uint64_t)LP_MAX_ACCESS_PER_STEP, step.access_count);
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
                (uint64_t)waits_count ||
            (uint64_t)step.access_offset + (uint64_t)step.access_count >
                (uint64_t)access_count ||
            (uint64_t)step.tile_loop.stage_offset +
                    (uint64_t)step.tile_loop.stage_count >
                (uint64_t)stage_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_WAITS_OFFSET, 0u, 0u);
        }
        for (a = 0u; a < step.access_count; ++a) {
            lp_access_t acc;
            lp_load_unpack_access(steps_raw + access_off +
                                  (size_t)(step.access_offset + a) * LP_ACCESS_BYTES,
                                  &acc);
            rc = lp_ld_diag_step_access(
                &acc, buffers_raw, buffer_count, i,
                steps_off + (uint32_t)access_off +
                    (step.access_offset + a) * LP_ACCESS_BYTES, d);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (step.payload_size > 0u) {
            if ((uint64_t)step.payload_offset + (uint64_t)step.payload_size >
                (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                  constants_size,
                                  (uint64_t)step.payload_offset + step.payload_size);
            }
        } else if (step.payload_offset > constants_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                              constants_size, step.payload_offset);
        }
        if (step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            const uint8_t *cp;
            lp_compute_payload_t pl;
            uint16_t refs[6];
            uint32_t r;
            if (step.payload_size != (uint32_t)LP_COMPUTE_PAYLOAD_BYTES) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_SIZE,
                                  (uint64_t)LP_COMPUTE_PAYLOAD_BYTES,
                                  step.payload_size);
            }
            cp = constants_raw + step.payload_offset;
            lp_load_unpack_compute_payload(cp, &pl);
            refs[0] = pl.input_tensor;
            refs[1] = pl.input2_tensor;
            refs[2] = pl.weight_tensor;
            refs[3] = pl.output_tensor;
            refs[4] = pl.epilogue_tensor;
            refs[5] = pl.lut_tensor;
            for (r = 0u; r < 6u; ++r) {
                if (refs[r] != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                    (uint32_t)refs[r] >= tensor_count) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                      i, LP_LOAD_INDEX_NONE,
                                      constants_off + step.payload_offset +
                                          (r < 6u ? 4u + r * 2u : 0u),
                                      tensor_count, refs[r]);
                }
            }
            if (pl.params_size > 0u &&
                (uint64_t)pl.params_offset + (uint64_t)pl.params_size >
                    (uint64_t)constants_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                  constants_size,
                                  (uint64_t)pl.params_offset + pl.params_size);
            }
            if (pl.reserved0 != 0u || pl.reserved1 != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  constants_off + step.payload_offset,
                                  0u,
                                  pl.reserved0 != 0u ? pl.reserved0 : pl.reserved1);
            }
        }
        if (step.template_size > LP_MAX_TEMPLATE_BYTES) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                              (uint64_t)LP_MAX_TEMPLATE_BYTES, step.template_size);
        }
        if (step.template_size > 0u) {
            if ((uint64_t)step.template_offset + (uint64_t)step.template_size >
                (uint64_t)templates_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                  templates_size,
                                  (uint64_t)step.template_offset + step.template_size);
            }
            if ((step.template_offset % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
                (step.template_size % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                  (uint64_t)LP_HW_TILE_DESC_BYTES,
                                  step.template_offset);
            }
            {
                uint64_t lo_i = (uint64_t)step.template_offset;
                uint64_t hi_i = lo_i + (uint64_t)step.template_size;
                uint32_t j;
                for (j = 0u; j < i; ++j) {
                    lp_step_t other;
                    uint64_t  lo_j;
                    uint64_t  hi_j;
                    lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES,
                                        &other);
                    if (other.template_size == 0u) {
                        continue;
                    }
                    lo_j = (uint64_t)other.template_offset;
                    hi_j = lo_j + (uint64_t)other.template_size;
                    if (lo_i < hi_j && lo_j < hi_i) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
                                          LP_SECTION_ID_STEPS, i,
                                          LP_LOAD_INDEX_NONE,
                                          pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                          lo_j, lo_i);
                    }
                }
            }
        } else if (step.template_offset > templates_size) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                              templates_size, step.template_offset);
        }
        if (step.tile_loop.reserved0 != 0u || step.tile_loop.reserved1 != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              pos + LP_STEP_OFFSET_TILE_LOOP +
                                  LP_TILE_LOOP_OFFSET_RESERVED0,
                              0u,
                              step.tile_loop.reserved0 != 0u ?
                                  step.tile_loop.reserved0 : step.tile_loop.reserved1);
        }
        rc = lp_ld_validate_tile_loop_raw(
            &step, i, steps_raw + stage_off, stage_count,
            steps_raw + access_off, access_count,
            buffers_raw, buffer_count, steps_off, d);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step.tile_loop.tile_count != 0u ||
            step.tile_loop.pipe_depth != 0u ||
            step.tile_loop.stage_count != 0u) {
            if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
                (uint64_t)step.template_size !=
                    (uint64_t)step.tile_loop.tile_count *
                        (uint64_t)LP_HW_TILE_DESC_BYTES) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                                  (uint64_t)step.tile_loop.tile_count *
                                      LP_HW_TILE_DESC_BYTES,
                                  step.template_size);
            }
            if (step.tile_loop.pipe_depth > 0u) {
                has_pipelined = 1;
                if (piped_step == LP_LOAD_INDEX_NONE) {
                    piped_step = i;
                    piped_depth = (uint32_t)step.tile_loop.pipe_depth;
                }
            }
        }
    }
    if ((templates_size % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
        ph.template_count != templates_size / (uint32_t)LP_HW_TILE_DESC_BYTES) {
        return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TEMPLATES,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, templates_off,
                          (uint64_t)ph.template_count,
                          templates_size / (uint32_t)LP_HW_TILE_DESC_BYTES);
    }
    /* Waits validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  w;
        lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES + LP_STEP_OFFSET_FLAGS,
                              (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_WAITS_COUNT,
                              (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
            (uint64_t)waits_count) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                              i, LP_LOAD_INDEX_NONE,
                              steps_off + i * LP_STEP_BYTES +
                                  LP_STEP_OFFSET_WAITS_OFFSET,
                              waits_count,
                              (uint64_t)step.waits_offset + step.waits_count);
        }
        for (w = 0u; w < step.waits_count; ++w) {
            uint32_t target = lp_ld_rd32(
                steps_raw + waits_off +
                (size_t)(step.waits_offset + w) * 4u);
            if (target >= step_count || target >= i) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                                  i, LP_LOAD_INDEX_NONE,
                                  steps_off + (uint32_t)waits_off +
                                      (step.waits_offset + w) * 4u,
                                  i, target);
            }
        }
    }
    /* Access conflict closure validation. */
    {
        uint32_t bits[(LP_MAX_STEPS + 31u) / 32u];
        uint32_t words = (step_count + 31u) / 32u;
        uint32_t j;
        for (j = 0u; j < step_count; ++j) {
            lp_step_t sj;
            uint32_t  deps[LP_MAX_WAITS_PER_STEP];
            uint32_t  ndeps = 0u;
            uint32_t  k;
            lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &sj);
            lp_ld_bits_clear(bits, words);
            rc = lp_ld_step_effective_deps_raw(
                &sj, j, steps_raw + waits_off, waits_count, deps, &ndeps);
            if (rc != LITENPU_OK) {
                return lp_ld_fail(d, rc, LP_SECTION_ID_STEPS, j,
                                  LP_LOAD_INDEX_NONE, steps_off, 0u, 0u);
            }
            for (k = 0u; k < ndeps; ++k) {
                if (deps[k] < j) {
                    lp_ld_bits_set(bits, deps[k]);
                }
            }
            if (j > 0u) {
                k = j;
                while (k > 0u) {
                    uint32_t idx = k - 1u;
                    if (lp_ld_bits_test(bits, idx) != 0) {
                        lp_step_t sk;
                        uint32_t  dk_deps[LP_MAX_WAITS_PER_STEP];
                        uint32_t  dk_n = 0u;
                        uint32_t  dd;
                        lp_load_unpack_step(
                            steps_raw + (size_t)idx * LP_STEP_BYTES, &sk);
                        rc = lp_ld_step_effective_deps_raw(
                            &sk, idx, steps_raw + waits_off, waits_count,
                            dk_deps, &dk_n);
                        if (rc != LITENPU_OK) {
                            return lp_ld_fail(d, rc, LP_SECTION_ID_STEPS, idx,
                                              LP_LOAD_INDEX_NONE, steps_off,
                                              0u, 0u);
                        }
                        for (dd = 0u; dd < dk_n; ++dd) {
                            if (dk_deps[dd] < idx) {
                                lp_ld_bits_set(bits, dk_deps[dd]);
                            }
                        }
                    }
                    k -= 1u;
                }
            }
            for (k = 0u; k < j; ++k) {
                lp_step_t si;
                uint32_t  ai;
                uint32_t  aj;
                if (lp_ld_bits_test(bits, k) != 0) {
                    continue;
                }
                lp_load_unpack_step(steps_raw + (size_t)k * LP_STEP_BYTES, &si);
                for (ai = 0u; ai < si.access_count; ++ai) {
                    lp_access_t a;
                    lp_load_unpack_access(
                        steps_raw + access_off +
                            (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES,
                        &a);
                    for (aj = 0u; aj < sj.access_count; ++aj) {
                        lp_access_t b;
                        lp_load_unpack_access(
                            steps_raw + access_off +
                                (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES,
                            &b);
                        if (lp_ld_access_conflict(&a, &b) != 0) {
                            return lp_ld_fail(d, LITENPU_ERR_BAD_PLAN,
                                              LP_SECTION_ID_STEPS, j,
                                              LP_LOAD_INDEX_NONE,
                                              steps_off + j * LP_STEP_BYTES,
                                              k, j);
                        }
                    }
                }
            }
        }
    }
    /* Relocation table validation. */
    {
        int any_template = 0;
        for (i = 0u; i < step_count; ++i) {
            lp_step_t step;
            lp_load_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
            if (step.template_size > 0u) {
                any_template = 1;
                break;
            }
        }
        if (any_template == 0 && reloc_count > 0u) {
            return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, relocs_off,
                              0u, reloc_count);
        }
        for (i = 0u; i < reloc_count; ++i) {
            const uint8_t *p = relocs_raw + (size_t)i * LP_RELOC_BYTES;
            uint32_t pos = relocs_off + i * LP_RELOC_BYTES;
            lp_reloc_t rel;
            uint32_t start;
            uint32_t slot;
            uint32_t nbytes;
            uint64_t end;
            int owned = 0;
            uint32_t j;
            uint32_t owner_step = LP_LOAD_INDEX_NONE;
            uint32_t tile_index;
            if (p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_BO_SLOT, 0u, 1u);
            }
            lp_load_unpack_reloc(p, &rel);
            if (rel.width != (uint8_t)LP_RELOC_WIDTH_32 &&
                rel.width != (uint8_t)LP_RELOC_WIDTH_64) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_WIDTH,
                                  (uint64_t)LP_RELOC_WIDTH_32, rel.width);
            }
            if (rel.kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
                rel.kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_KIND,
                                  (uint64_t)LP_RELOC_KIND_ABS_BASE, rel.kind);
            }
            if (rel.flags != 0u) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_FLAGS, 0u, rel.flags);
            }
            slot = (uint32_t)rel.bo_slot;
            if (slot >= buffer_count) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                  pos + LP_RELOC_OFFSET_BO_SLOT,
                                  (uint64_t)buffer_count, slot);
            }
            nbytes = (uint32_t)rel.width / 8u;
            start = rel.template_byte_offset;
            end = (uint64_t)start + (uint64_t)nbytes;
            if (end > (uint64_t)templates_size) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE,
                                  start / (uint32_t)LP_HW_TILE_DESC_BYTES,
                                  pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                  templates_size, end);
            }
            for (j = 0u; j < step_count; ++j) {
                lp_step_t s2;
                lp_load_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s2);
                if (s2.template_size > 0u) {
                    uint64_t lo = (uint64_t)s2.template_offset;
                    uint64_t hi = lo + (uint64_t)s2.template_size;
                    if (lo <= (uint64_t)start && end <= hi) {
                        owned = 1;
                        owner_step = j;
                        break;
                    }
                }
            }
            if (owned == 0) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  LP_LOAD_INDEX_NONE,
                                  start / (uint32_t)LP_HW_TILE_DESC_BYTES,
                                  pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                  0u, start);
            }
            if (templates_raw == NULL) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                                  owner_step,
                                  start / (uint32_t)LP_HW_TILE_DESC_BYTES,
                                  pos, 0u, 0u);
            }
            tile_index = start / (uint32_t)LP_HW_TILE_DESC_BYTES;
            {
                uint64_t desc_start = (uint64_t)tile_index *
                                      (uint64_t)LP_HW_TILE_DESC_BYTES;
                uint32_t intra;
                uint32_t w15;
                uint32_t opcode;
                if (end > desc_start + (uint64_t)LP_HW_TILE_DESC_BYTES) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_RELOCS, owner_step,
                                      tile_index,
                                      pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                      desc_start + LP_HW_TILE_DESC_BYTES, end);
                }
                intra = (uint32_t)((uint64_t)start - desc_start);
                w15 = lp_ld_rd32(templates_raw + (size_t)desc_start +
                                 LP_HW_TILE_DESC_W15_OFFSET);
                opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                         LP_HW_TILE_DESC_OPCODE_MASK;
                if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
                    int allowed = (intra == LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET ||
                                   intra == LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET ||
                                   intra == LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET ||
                                   intra == LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET ||
                                   intra == LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET ||
                                   intra == LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET);
                    if ((intra % 4u) != 0u || allowed == 0) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          0u, intra);
                    }
                    if (opcode != (uint32_t)LP_HW_TILE_DESC_OP_TILE) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HW_TILE_DESC_OP_TILE,
                                          opcode);
                    }
                } else {
                    uint32_t space_id;
                    if (intra != (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET,
                                          intra);
                    }
                    if (opcode != (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HW_TILE_DESC_OP_SET_BASE,
                                          opcode);
                    }
                    space_id = (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) &
                               LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
                    if (space_id > (uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
                        return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                          LP_SECTION_ID_RELOCS, owner_step,
                                          tile_index,
                                          pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                          (uint64_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID,
                                          space_id);
                    }
                }
            }
            for (j = i + 1u; j < reloc_count; ++j) {
                const uint8_t *pj = relocs_raw + (size_t)j * LP_RELOC_BYTES;
                uint64_t sj = (uint64_t)lp_ld_rd32(
                    pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint64_t ej = sj + (uint64_t)(
                    (uint32_t)pj[LP_RELOC_OFFSET_WIDTH] / 8u);
                if ((uint64_t)start < ej && sj < end) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_RELOCS, owner_step,
                                      (uint32_t)(sj / LP_HW_TILE_DESC_BYTES),
                                      relocs_off + j * LP_RELOC_BYTES,
                                      end, sj);
                }
            }
            continue;
        }
    }
    if (templates_raw != NULL &&
        (templates_size % (uint32_t)LP_HW_TILE_DESC_BYTES) == 0u &&
        ph.template_count == templates_size / (uint32_t)LP_HW_TILE_DESC_BYTES) {
        for (i = 0u; i < templates_size / (uint32_t)LP_HW_TILE_DESC_BYTES; ++i) {
            const uint8_t *desc = templates_raw +
                                  (size_t)i * LP_HW_TILE_DESC_BYTES;
            uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
            uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                              LP_HW_TILE_DESC_OPCODE_MASK;
            if (opcode > (uint32_t)LP_HW_TILE_DESC_OP_NOP_FENCE) {
                return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                  LP_SECTION_ID_TEMPLATES,
                                  LP_LOAD_INDEX_NONE, i,
                                  templates_off +
                                      (i * LP_HW_TILE_DESC_BYTES) +
                                      LP_HW_TILE_DESC_W15_OFFSET,
                                  (uint64_t)LP_HW_TILE_DESC_OP_NOP_FENCE,
                                  opcode);
            }
            if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
                uint32_t space_id =
                    (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) &
                    LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
                if (space_id >
                    (uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
                    return lp_ld_fail(d, LITENPU_ERR_BAD_PACKAGE,
                                      LP_SECTION_ID_TEMPLATES,
                                      LP_LOAD_INDEX_NONE, i,
                                      templates_off +
                                          (i * LP_HW_TILE_DESC_BYTES) +
                                          LP_HW_TILE_DESC_W15_OFFSET,
                                      (uint64_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID,
                                      space_id);
                }
            }
        }
    }
    if (has_pipelined != 0) {
        return lp_ld_fail(d, LITENPU_ERR_UNSUPPORTED_OP, LP_SECTION_ID_STEPS,
                          piped_step, LP_LOAD_INDEX_NONE,
                          steps_off + piped_step * LP_STEP_BYTES +
                              LP_STEP_OFFSET_TILE_LOOP +
                              LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                          0u, piped_depth);
    }
    if (expected_geometry != NULL) {
        uint32_t field_off = 0u;
        uint64_t exp_val = 0ULL;
        uint64_t act_val = 0ULL;
        int mismatch = 0;
        if (expected_geometry->tile_m != geom.tile_m) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_M;
            exp_val = expected_geometry->tile_m;
            act_val = geom.tile_m;
            mismatch = 1;
        } else if (expected_geometry->tile_n != geom.tile_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_N;
            exp_val = expected_geometry->tile_n;
            act_val = geom.tile_n;
            mismatch = 1;
        } else if (expected_geometry->tile_k != geom.tile_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_K;
            exp_val = expected_geometry->tile_k;
            act_val = geom.tile_k;
            mismatch = 1;
        } else if (expected_geometry->simd_k != geom.simd_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_SIMD_K;
            exp_val = expected_geometry->simd_k;
            act_val = geom.simd_k;
            mismatch = 1;
        } else if (expected_geometry->lanes_n != geom.lanes_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_LANES_N;
            exp_val = expected_geometry->lanes_n;
            act_val = geom.lanes_n;
            mismatch = 1;
        } else if (expected_geometry->dma_bus_width != geom.dma_bus_width) {
            field_off = LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH;
            exp_val = expected_geometry->dma_bus_width;
            act_val = geom.dma_bus_width;
            mismatch = 1;
        } else if (expected_geometry->onchip_arena_bytes != geom.onchip_arena_bytes) {
            field_off = LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES;
            exp_val = expected_geometry->onchip_arena_bytes;
            act_val = geom.onchip_arena_bytes;
            mismatch = 1;
        }
        if (mismatch != 0) {
            return lp_ld_fail(d, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                              LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                              LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + field_off,
                              exp_val, act_val);
        }
    }
    if ((required_features & ~available_features) != 0u) {
        return lp_ld_fail(d, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                          LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                          LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES,
                          required_features, available_features);
    }
    return LITENPU_OK;
}

/* Public Loader Entry -------------------------------------------------------------------------- */

int lp_pkg_load_and_validate(
    const void             *pkg_data,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_geometry,
    uint32_t                available_features,
    lp_loaded_package_t    *out,
    lp_load_diag_t         *diag)
{
    const uint8_t *pkg = (const uint8_t *)pkg_data;
    lp_load_diag_t local_diag;
    lp_load_diag_t *d = (diag != NULL) ? diag : &local_diag;
    int            rc;
    int            detail_rc;

    lp_ld_diag_reset(d);
    if (out != NULL) {
        lp_ld_zero_bytes(out, sizeof(*out));
    }
    if (pkg == NULL || out == NULL) {
        d->code = LITENPU_ERR_NULL_PTR;
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_plan_validate_v6_package(pkg, pkg_bytes, expected_geometry,
                                     available_features);
    if (rc != LITENPU_OK) {
        lp_load_diag_t detail;
        lp_ld_diag_reset(&detail);
        detail_rc = lp_ld_diag_pass(pkg, pkg_bytes, expected_geometry,
                                    available_features, &detail);
        (void)detail_rc;
        *d = detail;
        d->code = rc;
        return rc;
    }
    rc = lp_ld_build_views(pkg, pkg_bytes, out, d);
    if (rc != LITENPU_OK) {
        lp_ld_zero_bytes(out, sizeof(*out));
        d->code = rc;
        return rc;
    }
    return LITENPU_OK;
}

int lp_pkg_check_admission(
    const lp_loaded_package_t *pkg,
    uint64_t                   mem_total,
    uint64_t                   mem_free,
    uint64_t                   onchip_capacity,
    lp_load_diag_t            *diag)
{
    lp_load_diag_t local_diag;
    lp_load_diag_t *d = (diag != NULL) ? diag : &local_diag;

    lp_ld_diag_reset(d);
    if (pkg == NULL) {
        d->code = LITENPU_ERR_NULL_PTR;
        return LITENPU_ERR_NULL_PTR;
    }
    if (pkg->model_resident_bytes > mem_total) {
        d->section_id = LP_SECTION_ID_BUFFERS;
        d->required_bytes = pkg->model_resident_bytes;
        d->available_bytes = mem_total;
        d->expected = pkg->model_resident_bytes;
        d->actual = mem_total;
        d->code = LITENPU_ERR_NO_MEM;
        return LITENPU_ERR_NO_MEM;
    }
    if (pkg->model_resident_bytes > mem_free) {
        d->section_id = LP_SECTION_ID_BUFFERS;
        d->required_bytes = pkg->model_resident_bytes;
        d->available_bytes = mem_free;
        d->expected = pkg->model_resident_bytes;
        d->actual = mem_free;
        d->code = LITENPU_ERR_NO_MEM;
        return LITENPU_ERR_NO_MEM;
    }
    if (pkg->onchip_required_bytes > onchip_capacity) {
        d->section_id = LP_SECTION_ID_EXEC_PLAN;
        d->required_onchip_bytes = lp_ld_clamp_u32(pkg->onchip_required_bytes);
        d->available_onchip_bytes = lp_ld_clamp_u32(onchip_capacity);
        d->expected = pkg->onchip_required_bytes;
        d->actual = onchip_capacity;
        d->code = LITENPU_ERR_ARENA_TOO_SMALL;
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    return LITENPU_OK;
}

/* Binding & Relocation Application ------------------------------------------------------------- */

static int lp_ld_reloc32_space(const uint8_t *desc, uint32_t intra, uint32_t *space_out)
{
    uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
    uint32_t shift;

    if (intra == LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET) {
        shift = 0u;
    } else if (intra == LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET) {
        shift = 3u;
    } else if (intra == LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET) {
        shift = 6u;
    } else if (intra == LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET) {
        shift = 9u;
    } else if (intra == LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET) {
        shift = 12u;
    } else if (intra == LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET) {
        /* `in2_stride` carries the LUT base pointer in fused-LUT modes (engine w15[17:15]). */
        shift = 15u;
    } else {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    *space_out = (w15 >> shift) & LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
    return LITENPU_OK;
}

static int lp_ld_apply_value(
    const lp_slot_binding_t *bindings,
    uint32_t                 binding_count,
    const lp_reloc_t        *rel,
    const uint8_t           *templates,
    uint32_t                 desc_index,
    uint64_t                *value_out,
    uint32_t                *lhs_out,
    uint32_t                *rhs_out)
{
    uint32_t desc_off = desc_index * LP_HW_TILE_DESC_BYTES;
    const uint8_t *desc = templates + desc_off;
    uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
    uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                      LP_HW_TILE_DESC_OPCODE_MASK;
    uint32_t slot = (uint32_t)rel->bo_slot;
    const lp_slot_binding_t *b;
    uint64_t value;

    if (slot >= binding_count || bindings == NULL || bindings[slot].valid == 0u) {
        *lhs_out = slot;
        *rhs_out = binding_count;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    b = &bindings[slot];
    if (b->space_id > (uint8_t)7u) {
        *lhs_out = 7u;
        *rhs_out = b->space_id;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (rel->width == (uint8_t)LP_RELOC_WIDTH_32) {
        uint32_t intra = (uint32_t)(rel->template_byte_offset % LP_HW_TILE_DESC_BYTES);
        uint32_t space = 0u;
        int rc;
        if (opcode != (uint32_t)LP_HW_TILE_DESC_OP_TILE) {
            *lhs_out = LP_HW_TILE_DESC_OP_TILE;
            *rhs_out = opcode;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        rc = lp_ld_reloc32_space(desc, intra, &space);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (space != (uint32_t)b->space_id) {
            *lhs_out = space;
            *rhs_out = b->space_id;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (rel->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE) {
            value = b->window_offset;
        } else if (rel->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            if (b->window_offset > UINT64_MAX - (uint64_t)rel->bo_byte_offset) {
                *lhs_out = 0xFFFFFFFFu;
                *rhs_out = 0xFFFFFFFFu;
                return LITENPU_ERR_BAD_PACKAGE;
            }
            value = b->window_offset + (uint64_t)rel->bo_byte_offset;
        } else {
            *lhs_out = LP_RELOC_KIND_ABS_BASE;
            *rhs_out = rel->kind;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (value > 0xFFFFFFFFULL) {
            *lhs_out = 0xFFFFFFFFu;
            *rhs_out = (uint32_t)(value > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : value);
            return LITENPU_ERR_BAD_PACKAGE;
        }
        *value_out = value;
        return LITENPU_OK;
    }
    if (rel->width == (uint8_t)LP_RELOC_WIDTH_64) {
        uint32_t space = (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) &
                         LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
        if (opcode != (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
            *lhs_out = LP_HW_TILE_DESC_OP_SET_BASE;
            *rhs_out = opcode;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (space > (uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
            *lhs_out = LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID;
            *rhs_out = space;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (b->space_id > (uint8_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
            *lhs_out = LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID;
            *rhs_out = b->space_id;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (space != (uint32_t)b->space_id) {
            *lhs_out = space;
            *rhs_out = b->space_id;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (rel->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE) {
            value = b->base_addr64;
        } else if (rel->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            if (b->base_addr64 > UINT64_MAX - (uint64_t)rel->bo_byte_offset) {
                *lhs_out = 0xFFFFFFFFu;
                *rhs_out = 0xFFFFFFFFu;
                return LITENPU_ERR_BAD_PACKAGE;
            }
            value = b->base_addr64 + (uint64_t)rel->bo_byte_offset;
        } else {
            *lhs_out = LP_RELOC_KIND_ABS_BASE;
            *rhs_out = rel->kind;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        *value_out = value;
        return LITENPU_OK;
    }
    *lhs_out = LP_RELOC_WIDTH_32;
    *rhs_out = rel->width;
    return LITENPU_ERR_BAD_PACKAGE;
}

int lp_binding_apply_relocs(
    uint8_t                   *template_copy,
    uint32_t                   template_size,
    const lp_loaded_package_t *pkg,
    const lp_slot_binding_t   *slot_bindings,
    uint32_t                   slot_binding_count,
    lp_load_diag_t            *diag)
{
    lp_load_diag_t local_diag;
    lp_load_diag_t *d = (diag != NULL) ? diag : &local_diag;
    uint32_t       template_count;
    uint32_t       reloc_count;
    uint32_t       buffer_count;
    uint32_t       i;
    uint32_t       first_set_base[7];
    uint32_t       s;
    int            rc;

    lp_ld_diag_reset(d);
    if (pkg == NULL ||
        (template_copy == NULL && template_size > 0u) ||
        (slot_bindings == NULL && slot_binding_count > 0u)) {
        d->code = LITENPU_ERR_NULL_PTR;
        return LITENPU_ERR_NULL_PTR;
    }
    if (pkg->templates_raw == NULL || pkg->relocs_raw == NULL ||
        pkg->steps_raw == NULL || pkg->buffers_raw == NULL ||
        template_size != pkg->templates_bytes ||
        pkg->templates_bytes % LP_HW_TILE_DESC_BYTES != 0u ||
        pkg->templates_bytes > LP_MAX_TEMPLATES_BYTES ||
        pkg->reloc_count > LP_MAX_RELOCS ||
        pkg->plan.template_count != pkg->templates_bytes / LP_HW_TILE_DESC_BYTES) {
        d->code = LITENPU_ERR_BAD_PACKAGE;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    template_count = pkg->templates_bytes / LP_HW_TILE_DESC_BYTES;
    reloc_count = pkg->reloc_count;
    buffer_count = pkg->buffer_count;
    for (i = 0u; i < 7u; ++i) {
        first_set_base[i] = LP_LOAD_INDEX_NONE;
    }
    /* Scan template descriptors for OP_SET_BASE space/precedence metadata. */
    for (i = 0u; i < template_count; ++i) {
        const uint8_t *desc = pkg->templates_raw +
                              (size_t)i * LP_HW_TILE_DESC_BYTES;
        uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
        uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                          LP_HW_TILE_DESC_OPCODE_MASK;
        if (opcode > (uint32_t)LP_HW_TILE_DESC_OP_NOP_FENCE) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_TEMPLATES;
            d->tile_index = i;
            d->field_offset = lp_ld_pkg_offset(pkg, desc) +
                              LP_HW_TILE_DESC_W15_OFFSET;
            d->expected = LP_HW_TILE_DESC_OP_NOP_FENCE;
            d->actual = opcode;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
            uint32_t space = (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) &
                             LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
            if (space > (uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_TEMPLATES;
                d->tile_index = i;
                d->field_offset = lp_ld_pkg_offset(pkg, desc) +
                                  LP_HW_TILE_DESC_W15_OFFSET;
                d->expected = LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID;
                d->actual = space;
                return LITENPU_ERR_BAD_PACKAGE;
            }
            if (first_set_base[space] == LP_LOAD_INDEX_NONE) {
                first_set_base[space] = i;
            }
        }
    }
    /* Validate precedence: a TILE using a bound space must follow its OP_SET_BASE. */
    for (i = 0u; i < template_count; ++i) {
        const uint8_t *desc = pkg->templates_raw +
                              (size_t)i * LP_HW_TILE_DESC_BYTES;
        uint32_t w15 = lp_ld_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
        uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                          LP_HW_TILE_DESC_OPCODE_MASK;
        if (opcode != (uint32_t)LP_HW_TILE_DESC_OP_TILE) {
            continue;
        }
        for (s = 0u; s < 6u; ++s) {
            uint32_t space = (w15 >> (s * 3u)) & LP_HW_TILE_DESC_OP_SPACE_ID_MASK;
            if (space == 0u || space > 6u) {
                continue;
            }
            if (first_set_base[space] != LP_LOAD_INDEX_NONE &&
                first_set_base[space] > i) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_TEMPLATES;
                d->tile_index = i;
                d->expected = first_set_base[space];
                d->actual = i;
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    /* Phase 1: validate all relocations/bindings/values without mutating copy. */
    for (i = 0u; i < reloc_count; ++i) {
        const uint8_t *p = pkg->relocs_raw + (size_t)i * LP_RELOC_BYTES;
        lp_reloc_t     rel;
        uint32_t       nbytes;
        uint64_t       end;
        uint64_t       value = 0ULL;
        uint32_t       lhs = 0u;
        uint32_t       rhs = 0u;
        uint32_t       desc_index;
        uint32_t       intra;
        uint32_t       owner_step = LP_LOAD_INDEX_NONE;
        uint32_t       j;
        int            owned = 0;

        if (p[6] != 0u || p[7] != 0u) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_BO_SLOT;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        lp_load_unpack_reloc(p, &rel);
        if ((rel.width != (uint8_t)LP_RELOC_WIDTH_32 &&
             rel.width != (uint8_t)LP_RELOC_WIDTH_64) ||
            (rel.kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
             rel.kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) ||
            rel.flags != 0u ||
            (uint32_t)rel.bo_slot >= buffer_count) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->field_offset = lp_ld_pkg_offset(pkg, p);
            return LITENPU_ERR_BAD_PACKAGE;
        }
        nbytes = (uint32_t)rel.width / 8u;
        end = (uint64_t)rel.template_byte_offset + (uint64_t)nbytes;
        if (end > (uint64_t)pkg->templates_bytes) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
            d->expected = pkg->templates_bytes;
            d->actual = end;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        desc_index = rel.template_byte_offset / LP_HW_TILE_DESC_BYTES;
        /* Duplicate/overlap check. */
        for (j = i + 1u; j < reloc_count; ++j) {
            const uint8_t *pj = pkg->relocs_raw + (size_t)j * LP_RELOC_BYTES;
            uint64_t sj = (uint64_t)lp_ld_rd32(
                pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
            uint64_t ej = sj + (uint64_t)(
                (uint32_t)pj[LP_RELOC_OFFSET_WIDTH] / 8u);
            if ((uint64_t)rel.template_byte_offset < ej && sj < end) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_RELOCS;
                d->tile_index = (uint32_t)(sj / LP_HW_TILE_DESC_BYTES);
                d->field_offset = lp_ld_pkg_offset(pkg, pj);
                d->expected = end;
                d->actual = sj;
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        /* Ownership check. */
        for (j = 0u; j < pkg->step_count; ++j) {
            lp_step_t step;
            lp_load_unpack_step(pkg->steps_raw + (size_t)j * LP_STEP_BYTES, &step);
            if (step.template_size > 0u) {
                uint64_t lo = (uint64_t)step.template_offset;
                uint64_t hi = lo + (uint64_t)step.template_size;
                if (lo <= (uint64_t)rel.template_byte_offset && end <= hi) {
                    owned = 1;
                    owner_step = j;
                    break;
                }
            }
        }
        if (owned == 0) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->tile_index = desc_index;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        intra = rel.template_byte_offset % LP_HW_TILE_DESC_BYTES;
        if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
            int allowed = (intra == LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET ||
                           intra == LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET ||
                           intra == LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET ||
                           intra == LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET ||
                           intra == LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET ||
                           intra == LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET);
            if ((intra % 4u) != 0u || allowed == 0) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_RELOCS;
                d->step_index = owner_step;
                d->tile_index = desc_index;
                d->field_offset = lp_ld_pkg_offset(pkg, p) +
                                  LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
                d->expected = 0u;
                d->actual = intra;
                return LITENPU_ERR_BAD_PACKAGE;
            }
            {
                const uint8_t *desc = pkg->templates_raw +
                                      (size_t)desc_index * LP_HW_TILE_DESC_BYTES;
                uint32_t rel_space = 0u;
                if (lp_ld_reloc32_space(desc, intra, &rel_space) == LITENPU_OK &&
                    rel_space <= 6u &&
                    first_set_base[rel_space] != LP_LOAD_INDEX_NONE &&
                    first_set_base[rel_space] > desc_index) {
                    d->code = LITENPU_ERR_BAD_PACKAGE;
                    d->section_id = LP_SECTION_ID_RELOCS;
                    d->step_index = owner_step;
                    d->tile_index = desc_index;
                    d->field_offset = lp_ld_pkg_offset(pkg, p) +
                                      LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
                    d->expected = first_set_base[rel_space];
                    d->actual = desc_index;
                    return LITENPU_ERR_BAD_PACKAGE;
                }
            }
        } else if (intra != LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->step_index = owner_step;
            d->tile_index = desc_index;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
            d->expected = LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET;
            d->actual = intra;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        rc = lp_ld_apply_value(slot_bindings, slot_binding_count, &rel,
                               pkg->templates_raw, desc_index,
                               &value, &lhs, &rhs);
        if (rc != LITENPU_OK) {
            d->code = rc;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->step_index = owner_step;
            d->tile_index = desc_index;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
            d->expected = lhs;
            d->actual = rhs;
            return rc;
        }
    }
    /* Phase 2: all checks passed; patch the template copy deterministically. */
    for (i = 0u; i < reloc_count; ++i) {
        const uint8_t *p = pkg->relocs_raw + (size_t)i * LP_RELOC_BYTES;
        lp_reloc_t     rel;
        uint64_t       value = 0ULL;
        uint32_t       lhs = 0u;
        uint32_t       rhs = 0u;
        uint32_t       desc_index;
        lp_load_unpack_reloc(p, &rel);
        desc_index = rel.template_byte_offset / LP_HW_TILE_DESC_BYTES;
        rc = lp_ld_apply_value(slot_bindings, slot_binding_count, &rel,
                               pkg->templates_raw, desc_index,
                               &value, &lhs, &rhs);
        if (rc != LITENPU_OK) {
            /* Should be unreachable after phase 1; keep deterministic failure. */
            d->code = rc;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->tile_index = desc_index;
            d->expected = lhs;
            d->actual = rhs;
            return rc;
        }
        if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
            lp_ld_wr32(template_copy + rel.template_byte_offset, (uint32_t)value);
        } else {
            lp_ld_wr64(template_copy + rel.template_byte_offset, value);
        }
    }
    return LITENPU_OK;
}
