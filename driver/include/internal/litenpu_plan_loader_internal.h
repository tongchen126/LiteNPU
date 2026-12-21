/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-file helpers shared between `driver/common/litenpu_plan_loader.c`
 * and the five `driver/common/litenpu_plan_validator*.c` owner modules. Not part
 * of the public driver API.
 *
 * Freestanding C99: the inline helpers here contain the single shared
 * implementations of unaligned little-endian wire reads/writes, CRC32,
 * FNV-1a64, UTF-8 validation, section/diagnostic helpers, wire unpackers, and
 * tensor-quant validation so validator and loader never maintain divergent
 * copies.
 */

#ifndef LITENPU_DRV_PLAN_LOADER_INTERNAL_H
#define LITENPU_DRV_PLAN_LOADER_INTERNAL_H

#include "litenpu_plan_loader.h"
#include "litenpu_hw_desc_contract_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen dtype codes from the shared closed `litenpu_dtype_t` / descriptor contract. */
enum {
    LP_LD_DTYPE_INT8  = LP_HWD_DTYPE_INT8,
    LP_LD_DTYPE_UINT8 = LP_HWD_DTYPE_UINT8,
    LP_LD_DTYPE_INT16 = LP_HWD_DTYPE_INT16,
    LP_LD_DTYPE_INT32 = LP_HWD_DTYPE_INT32,
    LP_LD_DTYPE_INT4  = LP_HWD_DTYPE_INT4,
    LP_LD_DTYPE_UINT4 = LP_HWD_DTYPE_UINT4,
    LP_LD_DTYPE_FP16  = LP_HWD_DTYPE_FP16,
    LP_LD_DTYPE_BF16  = LP_HWD_DTYPE_BF16,
    LP_LD_DTYPE_FP32  = LP_HWD_DTYPE_FP32
};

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

/* Shared Freestanding Wire / Hash / UTF-8 Helpers ---------------------------------------------- */

static inline uint16_t lp_ldi_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t lp_ldi_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t lp_ldi_rd64(const uint8_t *p)
{
    return (uint64_t)lp_ldi_rd32(p) |
           ((uint64_t)lp_ldi_rd32(p + 4) << 32);
}

static inline void lp_ldi_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void lp_ldi_wr64(uint8_t *p, uint64_t v)
{
    lp_ldi_wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    lp_ldi_wr32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static inline void lp_ldi_zero_bytes(void *dst, size_t len)
{
    uint8_t *p = (uint8_t *)dst;
    size_t   i;

    for (i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
}

static inline uint32_t lp_ldi_crc32_update(uint32_t crc, uint8_t byte)
{
    static const uint32_t crc32_table[256] = {
        0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu,
        0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
        0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u,
        0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
        0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu,
        0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
        0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu,
        0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
        0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u,
        0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
        0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u,
        0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
        0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u,
        0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
        0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u,
        0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
        0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au,
        0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
        0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u,
        0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
        0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu,
        0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
        0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu,
        0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
        0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u,
        0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
        0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u,
        0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
        0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u,
        0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
        0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u,
        0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
        0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au,
        0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
        0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u,
        0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
        0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu,
        0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
        0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu,
        0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
        0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u,
        0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
        0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u,
        0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
        0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u,
        0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
        0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u,
        0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
        0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au,
        0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
        0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u,
        0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
        0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu,
        0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
        0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu,
        0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
        0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u,
        0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
        0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u,
        0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
        0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u,
        0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
        0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u,
        0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
    };

    return (crc >> 8) ^ crc32_table[(crc ^ (uint32_t)byte) & 0xFFu];
}

static inline uint32_t lp_ldi_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t   i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc = lp_ldi_crc32_update(crc, data[i]);
    }
    return ~crc;
}

static inline uint64_t lp_ldi_fnv1a64(const uint8_t *data, size_t len)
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

static inline int lp_ldi_validate_utf8(const uint8_t *s, uint32_t len)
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

/* Shared Diagnostics / Section / Tensor Quant Helpers ------------------------------------------ */

static inline int lp_ldi_fail(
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

static inline void lp_ldi_diag_reset(lp_load_diag_t *d)
{
    if (d == NULL) {
        return;
    }
    lp_ldi_zero_bytes(d, sizeof(*d));
    d->step_index = LP_LOAD_INDEX_NONE;
    d->tile_index = LP_LOAD_INDEX_NONE;
}

/* Shared Unaligned Wire Unpackers -------------------------------------------------------------- */

static inline void lp_ldi_unpack_section(const uint8_t *ep, lp_ld_section_t *s)
{
    s->section_id = lp_ldi_rd16(ep + LP_SECTION_ENTRY_OFFSET_SECTION_ID);
    s->flags      = lp_ldi_rd16(ep + LP_SECTION_ENTRY_OFFSET_FLAGS);
    s->offset     = lp_ldi_rd32(ep + LP_SECTION_ENTRY_OFFSET_OFFSET);
    s->size       = lp_ldi_rd32(ep + LP_SECTION_ENTRY_OFFSET_SIZE);
    s->alignment  = lp_ldi_rd32(ep + LP_SECTION_ENTRY_OFFSET_ALIGNMENT);
    s->crc32      = lp_ldi_rd32(ep + LP_SECTION_ENTRY_OFFSET_CRC32);
    s->reserved   = lp_ldi_rd32(ep + LP_SECTION_ENTRY_OFFSET_RESERVED);
    s->hash       = lp_ldi_rd64(ep + LP_SECTION_ENTRY_OFFSET_HASH);
}

static inline void lp_ldi_unpack_geometry(const uint8_t *raw, lp_hw_geometry_t *out)
{
    out->tile_m             = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_M);
    out->tile_n             = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_N);
    out->tile_k             = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_K);
    out->simd_k             = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_SIMD_K);
    out->lanes_n            = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_LANES_N);
    out->dma_bus_width      = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH);
    out->onchip_arena_bytes = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES);
    out->reserved           = lp_ldi_rd32(raw + LP_HW_GEOMETRY_OFFSET_RESERVED);
    out->hash               = lp_ldi_rd64(raw + LP_HW_GEOMETRY_OFFSET_HASH);
}

static inline void lp_ldi_unpack_header(const uint8_t *raw, lp_pkg_v6_header_t *out)
{
    uint32_t i;

    out->magic                = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_MAGIC);
    out->abi_version          = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION);
    out->header_size          = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    out->total_size           = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    out->section_count        = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    out->flags                = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_FLAGS);
    out->required_features    = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    out->payload_crc32        = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32);
    (void)lp_ldi_unpack_geometry(raw + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &out->hw_geometry);
    out->directory_offset     = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    out->directory_entry_size = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    for (i = 0u; i < 12u; ++i) {
        out->reserved[i] = lp_ldi_rd32(raw + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
    }
}

static inline void lp_ldi_unpack_plan_header(const uint8_t *raw, lp_plan_header_t *out)
{
    out->schema_version        = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION);
    out->flags                 = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_FLAGS);
    out->tensor_count          = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT);
    out->step_count            = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_STEP_COUNT);
    out->buffer_count          = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT);
    out->template_count        = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT);
    out->reloc_count           = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_RELOC_COUNT);
    out->name_count            = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_NAME_COUNT);
    out->waits_count           = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_WAITS_COUNT);
    out->access_count          = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT);
    out->stage_count           = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_STAGE_COUNT);
    out->num_io                = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_IO);
    out->tensor_section_id     = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID);
    out->step_section_id       = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID);
    out->buffer_section_id     = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID);
    out->template_section_id   = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID);
    out->reloc_section_id      = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID);
    out->name_section_id       = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID);
    out->constant_section_id   = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID);
    out->exec_plan_section_id  = lp_ldi_rd16(raw + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID);
    out->num_inputs            = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_INPUTS);
    out->num_outputs           = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_NUM_OUTPUTS);
    out->total_arena_bytes     = lp_ldi_rd64(raw + LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES);
    out->total_onchip_bytes    = lp_ldi_rd64(raw + LP_PLAN_HEADER_OFFSET_TOTAL_ONCHIP_BYTES);
    out->constant_bytes        = lp_ldi_rd64(raw + LP_PLAN_HEADER_OFFSET_CONSTANT_BYTES);
    out->workspace_bytes       = lp_ldi_rd64(raw + LP_PLAN_HEADER_OFFSET_WORKSPACE_BYTES);
    out->max_pipe_depth        = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_MAX_PIPE_DEPTH);
    out->tile_count_total      = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_TILE_COUNT_TOTAL);
    out->diagnostics_flags     = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_DIAGNOSTICS_FLAGS);
    out->source_op_count       = lp_ldi_rd32(raw + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT);
    out->reserved              = lp_ldi_rd64(raw + LP_PLAN_HEADER_OFFSET_RESERVED);
}

static inline void lp_ldi_unpack_tensor(const uint8_t *raw, lp_tensor_desc_t *out)
{
    const uint8_t *qp;
    uint32_t       i;

    out->addr             = lp_ldi_rd64(raw + LP_TENSOR_DESC_OFFSET_ADDR);
    out->offset_bytes     = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES);
    out->row_stride_bytes = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES);
    out->valid_m          = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_M);
    out->valid_n          = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_N);
    out->valid_k          = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_VALID_K);
    out->dtype            = raw[LP_TENSOR_DESC_OFFSET_DTYPE];
    out->layout_kind      = raw[LP_TENSOR_DESC_OFFSET_LAYOUT_KIND];
    out->ndim             = raw[LP_TENSOR_DESC_OFFSET_NDIM];
    out->span_count       = raw[LP_TENSOR_DESC_OFFSET_SPAN_COUNT];
    qp = raw + LP_TENSOR_DESC_OFFSET_QUANT;
    out->quant.mode            = qp[LP_QUANT_DESC_OFFSET_MODE];
    out->quant.flags           = qp[LP_QUANT_DESC_OFFSET_FLAGS];
    out->quant.reserved0       = lp_ldi_rd16(qp + LP_QUANT_DESC_OFFSET_RESERVED0);
    out->quant.zero_point      = (int32_t)lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_ZERO_POINT);
    out->quant.scale_ref       = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_REF);
    out->quant.scale_count     = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_COUNT);
    out->quant.channel_offset  = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_CHANNEL_OFFSET);
    out->quant.group_size      = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SIZE);
    out->quant.group_scale_ref = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SCALE_REF);
    out->quant.zp_ref          = lp_ldi_rd32(qp + LP_QUANT_DESC_OFFSET_ZP_REF);
    out->flags           = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_FLAGS);
    out->source_op_index = lp_ldi_rd16(raw + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX);
    out->name_ref        = lp_ldi_rd16(raw + LP_TENSOR_DESC_OFFSET_NAME_REF);
    for (i = 0u; i < (uint32_t)LP_MAX_DIMS; ++i) {
        out->dims[i]         = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u);
        out->elem_strides[i] = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES + i * 4u);
        out->byte_strides[i] = lp_ldi_rd32(raw + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES + i * 4u);
    }
    for (i = 0u; i < (uint32_t)LP_MAX_SPANS; ++i) {
        const uint8_t *sp = raw + LP_TENSOR_DESC_OFFSET_SPANS +
                            (size_t)i * LP_MEMORY_SPAN_BYTES;
        out->spans[i].buffer_slot = lp_ldi_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
        out->spans[i].flags       = lp_ldi_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
        out->spans[i].byte_offset = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
        out->spans[i].byte_len    = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
        out->spans[i].reserved    = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
    }
}

static inline void lp_ldi_unpack_buffer(const uint8_t *raw, lp_buffer_slot_t *out)
{
    out->slot        = lp_ldi_rd16(raw + LP_BUFFER_SLOT_OFFSET_SLOT);
    out->flags       = lp_ldi_rd16(raw + LP_BUFFER_SLOT_OFFSET_FLAGS);
    out->owner_class = raw[LP_BUFFER_SLOT_OFFSET_OWNER_CLASS];
    out->copies      = raw[LP_BUFFER_SLOT_OFFSET_COPIES];
    out->reserved0   = lp_ldi_rd16(raw + LP_BUFFER_SLOT_OFFSET_RESERVED0);
    out->size        = lp_ldi_rd64(raw + LP_BUFFER_SLOT_OFFSET_SIZE);
    out->alignment   = lp_ldi_rd32(raw + LP_BUFFER_SLOT_OFFSET_ALIGNMENT);
    out->reserved1   = lp_ldi_rd32(raw + LP_BUFFER_SLOT_OFFSET_RESERVED1);
}

static inline void lp_ldi_unpack_step(const uint8_t *raw, lp_step_t *out)
{
    out->kind            = raw[LP_STEP_OFFSET_KIND];
    out->engine_id       = raw[LP_STEP_OFFSET_ENGINE_ID];
    out->flags           = raw[LP_STEP_OFFSET_FLAGS];
    out->payload_kind    = raw[LP_STEP_OFFSET_PAYLOAD_KIND];
    out->source_op_index = lp_ldi_rd16(raw + LP_STEP_OFFSET_SOURCE_OP_INDEX);
    out->name_ref        = lp_ldi_rd16(raw + LP_STEP_OFFSET_NAME_REF);
    out->waits_offset    = lp_ldi_rd32(raw + LP_STEP_OFFSET_WAITS_OFFSET);
    out->waits_count     = lp_ldi_rd32(raw + LP_STEP_OFFSET_WAITS_COUNT);
    out->access_offset   = lp_ldi_rd32(raw + LP_STEP_OFFSET_ACCESS_OFFSET);
    out->access_count    = lp_ldi_rd32(raw + LP_STEP_OFFSET_ACCESS_COUNT);
    out->payload_offset  = lp_ldi_rd32(raw + LP_STEP_OFFSET_PAYLOAD_OFFSET);
    out->payload_size    = lp_ldi_rd32(raw + LP_STEP_OFFSET_PAYLOAD_SIZE);
    out->template_offset = lp_ldi_rd32(raw + LP_STEP_OFFSET_TEMPLATE_OFFSET);
    out->template_size   = lp_ldi_rd32(raw + LP_STEP_OFFSET_TEMPLATE_SIZE);
    out->tile_loop.tile_count   = lp_ldi_rd32(raw + LP_STEP_OFFSET_TILE_LOOP +
                                              LP_TILE_LOOP_OFFSET_TILE_COUNT);
    out->tile_loop.pipe_depth   = raw[LP_STEP_OFFSET_TILE_LOOP +
                                      LP_TILE_LOOP_OFFSET_PIPE_DEPTH];
    out->tile_loop.reserved0    = raw[LP_STEP_OFFSET_TILE_LOOP +
                                      LP_TILE_LOOP_OFFSET_RESERVED0];
    out->tile_loop.stage_offset = lp_ldi_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                              LP_TILE_LOOP_OFFSET_STAGE_OFFSET);
    out->tile_loop.stage_count  = lp_ldi_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                              LP_TILE_LOOP_OFFSET_STAGE_COUNT);
    out->tile_loop.reserved1    = lp_ldi_rd16(raw + LP_STEP_OFFSET_TILE_LOOP +
                                              LP_TILE_LOOP_OFFSET_RESERVED1);
    out->reserved        = lp_ldi_rd32(raw + LP_STEP_OFFSET_RESERVED);
}

static inline void lp_ldi_unpack_access(const uint8_t *raw, lp_access_t *out)
{
    out->buffer_slot = lp_ldi_rd16(raw + LP_ACCESS_OFFSET_BUFFER_SLOT);
    out->mode        = raw[LP_ACCESS_OFFSET_MODE];
    out->flags       = raw[LP_ACCESS_OFFSET_FLAGS];
    out->byte_offset = lp_ldi_rd32(raw + LP_ACCESS_OFFSET_BYTE_OFFSET);
    out->byte_len    = lp_ldi_rd32(raw + LP_ACCESS_OFFSET_BYTE_LEN);
    out->reserved    = lp_ldi_rd32(raw + LP_ACCESS_OFFSET_RESERVED);
}

static inline void lp_ldi_unpack_stage(const uint8_t *raw, lp_tile_stage_t *out)
{
    out->engine_id     = raw[LP_TILE_STAGE_OFFSET_ENGINE_ID];
    out->lag           = raw[LP_TILE_STAGE_OFFSET_LAG];
    out->reserved0     = lp_ldi_rd16(raw + LP_TILE_STAGE_OFFSET_RESERVED0);
    out->access_offset = lp_ldi_rd32(raw + LP_TILE_STAGE_OFFSET_ACCESS_OFFSET);
    out->access_count  = lp_ldi_rd32(raw + LP_TILE_STAGE_OFFSET_ACCESS_COUNT);
    out->reserved1     = lp_ldi_rd32(raw + LP_TILE_STAGE_OFFSET_RESERVED1);
}

static inline void lp_ldi_unpack_reloc(const uint8_t *raw, lp_reloc_t *out)
{
    out->template_byte_offset = lp_ldi_rd32(raw + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
    out->bo_slot              = lp_ldi_rd16(raw + LP_RELOC_OFFSET_BO_SLOT);
    out->bo_byte_offset       = lp_ldi_rd32(raw + LP_RELOC_OFFSET_BO_BYTE_OFFSET);
    out->width                = raw[LP_RELOC_OFFSET_WIDTH];
    out->kind                 = raw[LP_RELOC_OFFSET_KIND];
    out->flags                = lp_ldi_rd16(raw + LP_RELOC_OFFSET_FLAGS);
}

static inline void lp_ldi_unpack_compute_payload(const uint8_t *raw, lp_compute_payload_t *out)
{
    out->op_kind        = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OP_KIND);
    out->flags          = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS);
    out->input_tensor   = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT_TENSOR);
    out->input2_tensor  = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT2_TENSOR);
    out->weight_tensor  = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_WEIGHT_TENSOR);
    out->output_tensor  = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OUTPUT_TENSOR);
    out->epilogue_tensor = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_EPILOGUE_TENSOR);
    out->lut_tensor     = lp_ldi_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_LUT_TENSOR);
    out->params_offset  = lp_ldi_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET);
    out->params_size    = lp_ldi_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE);
    out->reserved0      = lp_ldi_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED0);
    out->reserved1      = lp_ldi_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED1);
}

static inline const uint8_t *lp_ldi_locate_section(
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

static inline uint64_t lp_ldi_buffer_size(const uint8_t *buffers_raw, uint32_t slot)
{
    return lp_ldi_rd64(buffers_raw + (size_t)slot * LP_BUFFER_SLOT_BYTES +
                       LP_BUFFER_SLOT_OFFSET_SIZE);
}

static inline uint32_t lp_ldi_access_copy_index(const lp_access_t *access)
{
    return (((uint32_t)access->flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
            LP_ACCESS_FLAG_COPY_INDEX_MASK);
}

/* Shared Small Bit-Set / Access Conflict / Effective-Deps Helpers ------------------------------- */

static inline void lp_ldi_bits_clear(uint32_t *bits, uint32_t words)
{
    uint32_t i;

    for (i = 0u; i < words; ++i) {
        bits[i] = 0u;
    }
}

static inline void lp_ldi_bits_set(uint32_t *bits, uint32_t idx)
{
    bits[idx >> 5] |= (uint32_t)(1u << (idx & 31u));
}

static inline int lp_ldi_bits_test(const uint32_t *bits, uint32_t idx)
{
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

static inline int lp_ldi_access_conflict(
    const lp_access_t *a,
    const lp_access_t *b,
    uint64_t          *ov_start,
    uint64_t          *ov_end)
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
    if (start < end) {
        if (ov_start != NULL) {
            *ov_start = start;
        }
        if (ov_end != NULL) {
            *ov_end = end;
        }
        return 1;
    }
    return 0;
}

static inline int lp_ldi_step_effective_deps_raw(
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
            deps[i] = lp_ldi_rd32(waits_raw +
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

static inline int lp_ldi_dtype_info(
    uint8_t  dtype,
    uint32_t *bits,
    uint32_t *elem_bytes,
    int      *packed4)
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

static inline int lp_ldi_check_tensor_quant(
    const lp_tensor_desc_t *t,
    uint32_t                tp_off,
    uint32_t                constants_size,
    lp_load_diag_t         *d)
{
    const lp_quant_desc_t *q = &t->quant;
    uint32_t qoff = tp_off + LP_TENSOR_DESC_OFFSET_QUANT;
    uint32_t bits;
    uint32_t elem_bytes;
    int      packed4;
    int      rc;

    if (q->flags != 0u) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_FLAGS, 0u, q->flags);
    }
    if (q->reserved0 != 0u) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_RESERVED0, 0u,
                           (uint64_t)q->reserved0);
    }
    rc = lp_ldi_dtype_info(t->dtype, &bits, &elem_bytes, &packed4);
    (void)bits;
    (void)elem_bytes;
    (void)packed4;
    if (rc != LITENPU_OK) {
        return lp_ldi_fail(d, rc, LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_DTYPE, 0u, t->dtype);
    }
    if (q->mode > (uint8_t)LP_QUANT_GROUP_SYM) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_MODE, 0u, q->mode);
    }
    if (q->group_size != 0u && !(q->group_size == 16u || q->group_size == 32u ||
                                 q->group_size == 64u || q->group_size == 128u)) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 0u, q->group_size);
    }
    if (q->mode == (uint8_t)LP_QUANT_NONE) {
        if (q->scale_ref != 0u || q->scale_count != 0u ||
            q->group_size != 0u || q->group_scale_ref != 0u ||
            q->zp_ref != 0u || q->zero_point != 0) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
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
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                           (uint64_t)LP_LD_DTYPE_INT8, (uint64_t)t->dtype);
    }
    if (q->scale_count == 0u) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT, 1u, 0u);
    }
    if ((uint64_t)q->scale_ref + 4ULL * (uint64_t)q->scale_count >
        (uint64_t)constants_size) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_SCALE_REF,
                           (uint64_t)constants_size,
                           (uint64_t)q->scale_ref + 4ULL * (uint64_t)q->scale_count);
    }
    if (q->mode == (uint8_t)LP_QUANT_GROUP_SYM) {
        if (q->group_size == 0u) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t->dtype != (uint8_t)LP_LD_DTYPE_INT4 &&
            t->dtype != (uint8_t)LP_LD_DTYPE_UINT4) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                               (uint64_t)LP_LD_DTYPE_INT4, (uint64_t)t->dtype);
        }
        if ((uint64_t)q->group_scale_ref + 4ULL > (uint64_t)constants_size) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_GROUP_SCALE_REF,
                               (uint64_t)constants_size,
                               (uint64_t)q->group_scale_ref + 4ULL);
        }
    } else {
        if (q->group_size != 0u || q->group_scale_ref != 0u) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_GROUP_SIZE, 0u, q->group_size);
        }
        if (q->mode == (uint8_t)LP_QUANT_PER_TENSOR_AFFINE ||
            q->mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM) {
            if (q->scale_count != 1u) {
                return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT, 1u,
                                   q->scale_count);
            }
        }
        if (q->mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM) {
            if (t->ndim >= 1u && t->ndim <= (uint8_t)LP_MAX_DIMS && t->dims[0] > 0u) {
                if (q->channel_offset > t->dims[0] ||
                    q->scale_count > t->dims[0] - q->channel_offset) {
                    return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                       qoff + LP_QUANT_DESC_OFFSET_SCALE_COUNT,
                                       (uint64_t)t->dims[0], (uint64_t)q->scale_count);
                }
            }
        }
        if ((q->mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM ||
             q->mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM) &&
            q->zero_point != 0) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 0u,
                               (uint64_t)(uint32_t)q->zero_point);
        }
    }
    if (q->zp_ref >= constants_size) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_ZP_REF,
                           (uint64_t)constants_size, (uint64_t)q->zp_ref);
    }
    if (q->mode != (uint8_t)LP_QUANT_GROUP_SYM &&
        (uint64_t)q->zp_ref + (uint64_t)q->scale_count > (uint64_t)constants_size) {
        return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           qoff + LP_QUANT_DESC_OFFSET_ZP_REF,
                           (uint64_t)constants_size,
                           (uint64_t)q->zp_ref + (uint64_t)q->scale_count);
    }
    if (t->dtype == (uint8_t)LP_LD_DTYPE_INT8) {
        if (q->zero_point < -128 || q->zero_point > 127) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 127u,
                               (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_UINT8) {
        if (q->zero_point < 0 || q->zero_point > 255) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 255u,
                               (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_INT4) {
        if (q->zero_point < -8 || q->zero_point > 7) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 7u,
                               (uint64_t)(uint32_t)q->zero_point);
        }
    } else if (t->dtype == (uint8_t)LP_LD_DTYPE_UINT4) {
        if (q->zero_point < 0 || q->zero_point > 15) {
            return lp_ldi_fail(d, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               qoff + LP_QUANT_DESC_OFFSET_ZERO_POINT, 15u,
                               (uint64_t)(uint32_t)q->zero_point);
        }
    }
    return LITENPU_OK;
}

/* Generated descriptor evaluator bridge used by the validator descriptor gate. */

static inline int lp_ld_map_hwd_eval_failure(
    int      eval_rc,
    uint32_t required_features,
    uint32_t available_features)
{
    if (eval_rc == LP_HWD_RULE_OK) {
        return LITENPU_OK;
    }
    if (eval_rc == LP_HWD_RULE_ERR_EACCES) {
        return LITENPU_ERR_ARENA_TOO_SMALL;
    }
    if ((required_features & ~available_features) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    return LITENPU_ERR_BAD_PACKAGE;
}

/*
 * Single shared definition (in `litenpu_plan_validator_hardening.c`) so the
 * generated descriptor rule tables/evaluator are linked once.
 */
int lp_ld_eval_desc_full_ctx(
    const uint8_t                      *desc,
    const lp_plan_validation_context_t *ctx,
    lp_hwd_eval_result_t               *res_out,
    int                                *eval_rc_out);

/*
 * Single-pass v6 validator with optional structured diagnostic output.
 * `diag` may be NULL (validation-only fast path, identical return code).
 * When non-NULL it is reset on entry; on the first failure it receives the
 * structured fields in deterministic deep-validation rejection order/codes.
 */
int lp_plan_validate_v6_package_ctx_diag(
    const void                         *pkg,
    uint32_t                            pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                     *diag);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_LOADER_INTERNAL_H */
