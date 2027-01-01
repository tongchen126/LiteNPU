/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 v6 ExecutionPlan validator main owner module: package/section/
 * header/CRC/hardware-geometry/feature single-pass orchestration and public
 * validation entries. Submodule owners: `litenpu_plan_validator_plan.c` (static
 * dependency/conflict and dispatch-order helpers), `litenpu_plan_validator_reloc.c`
 * (relocation validation/application), `litenpu_plan_validator_payload.c`
 * (LCP2/OpRecord/ComputePayload/GemmParams/V6IoRecord/prepack validation), and
 * `litenpu_plan_validator_hardening.c` (tensor view/load hardening and descriptor
 * full-config evaluation).
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h` and `litenpu_hw_desc_contract_gen.h`
 * (source: `spec/plan_contract.json`).
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_decode.h"
#include "litenpu_cpu_step.h"
#include "litenpu_plan_validator_internal.h"

/* Real HWTileDesc layout/relocation field offsets must match the generated contract constants. */
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == LP_HWD_BYTES,
                      lp_hw_tile_desc_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in_base) ==
                      LP_HWD_FIELD_IN_BASE_OFFSET, lp_hw_tile_in_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, weight_base) ==
                      LP_HWD_FIELD_WEIGHT_BASE_OFFSET, lp_hw_tile_weight_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, epi_base) ==
                      LP_HWD_FIELD_EPI_BASE_OFFSET, lp_hw_tile_epi_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, out_base) ==
                      LP_HWD_FIELD_OUT_BASE_OFFSET, lp_hw_tile_out_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_base) ==
                      LP_HWD_FIELD_IN2_BASE_OFFSET, lp_hw_tile_in2_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_stride) ==
                      LP_HWD_FIELD_IN2_STRIDE_OFFSET, lp_hw_tile_in2_stride_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, addr_space_cfg) ==
                      LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET, lp_hw_tile_w15_off);

/* Hardware Geometry Validation ----------------------------------------------------------------- */

int lp_hw_geometry_validate(
    const lp_hw_geometry_t *actual,
    const lp_hw_geometry_t *expected)
{
    uint64_t computed;

    if (actual == NULL || expected == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (actual->reserved != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    computed = lp_hw_geometry_compute_hash(actual);
    if (actual->hash != computed) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (actual->tile_m != expected->tile_m ||
        actual->tile_n != expected->tile_n ||
        actual->tile_k != expected->tile_k ||
        actual->simd_k != expected->simd_k ||
        actual->lanes_n != expected->lanes_n ||
        actual->dma_bus_width != expected->dma_bus_width ||
        actual->onchip_arena_bytes != expected->onchip_arena_bytes) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    return LITENPU_OK;
}


/* Full v6 Package Validation (single pass, optional structured diagnostic) --------------------- */

static int lp_pv_validate_v6_package_ctx_diag(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                    *diag)
{
    const uint8_t  *pkg = (const uint8_t *)pkg_data;
    const lp_hw_geometry_t *expected_hw_geometry;
    uint32_t        available_features;
    lp_ld_section_t sections[LP_MAX_SECTIONS];
    lp_hw_geometry_t geom;
    lp_plan_header_t ph;
    uint32_t        section_count;
    uint32_t        total_size;
    uint32_t        header_size;
    uint32_t        dir_offset;
    uint32_t        entry_size;
    uint32_t        required_features;
    uint64_t        dir_end;
    uint64_t        payload_crc;
    uint32_t        i;
    uint32_t        j;
    int             exec_plan_count = 0;
    uint32_t        seen_mask = 0u;
    const uint8_t  *exec_payload;
    uint32_t        exec_size;
    uint32_t        exec_off = 0u;
    const uint8_t  *tensors_raw;
    uint32_t        tensors_size;
    uint32_t        tensors_off = 0u;
    const uint8_t  *steps_raw;
    uint32_t        steps_size;
    uint32_t        steps_off = 0u;
    const uint8_t  *buffers_raw;
    uint32_t        buffers_size;
    uint32_t        buffers_off = 0u;
    const uint8_t  *templates_raw;
    uint32_t        templates_size;
    uint32_t        templates_off = 0u;
    const uint8_t  *relocs_raw;
    uint32_t        relocs_size;
    uint32_t        relocs_off = 0u;
    const uint8_t  *names_raw;
    uint32_t        names_size;
    uint32_t        names_off = 0u;
    const uint8_t  *constants_raw;
    uint32_t        constants_size;
    uint32_t        constants_off = 0u;
    uint32_t        waits_count;
    uint32_t        access_count;
    uint32_t        stage_count;
    uint32_t        step_count;
    uint32_t        buffer_count;
    uint32_t        tensor_count;
    uint32_t        reloc_count;
    uint32_t        name_count;
    uint64_t        waits_off;
    uint64_t        access_off;
    uint64_t        stage_off;
    uint64_t        expected_steps_size;
    uint32_t        source_op_count;
    int             has_pipelined = 0;
    uint32_t        piped_step = LP_LOAD_INDEX_NONE;
    uint32_t        piped_depth = 0u;
    int             rc;

    lp_ldi_diag_reset(diag);
    if (pkg == NULL || ctx == NULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_NULL_PTR, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }
    if ((ctx->flags & ~(uint32_t)LP_PLAN_VALIDATION_FLAGS_KNOWN) != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_INVALID_ARG, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PLAN_VALIDATION_FLAGS_KNOWN,
                           (uint64_t)ctx->flags);
    }
    expected_hw_geometry = ((ctx->flags & LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH) != 0u)
                               ? NULL
                               : &ctx->hw_geometry;
    available_features = ctx->available_features;
    if (pkg_bytes < 8u) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u, 8u, pkg_bytes);
    }
    if (lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC) != LP_PKG_V6_MAGIC) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_MAGIC, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_MAGIC,
                           (uint64_t)LP_PKG_V6_MAGIC,
                           lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC));
    }
    if (lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION) != LP_PKG_V6_ABI_VERSION) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_ABI, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_ABI_VERSION,
                           (uint64_t)LP_PKG_V6_ABI_VERSION,
                           lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION));
    }
    if (pkg_bytes < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, pkg_bytes);
    }
    header_size = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    total_size  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    section_count = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    required_features = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    dir_offset  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    entry_size  = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    if (header_size != (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, header_size);
    }
    if (dir_offset != (uint32_t)LP_PKG_V6_DIRECTORY_OFFSET) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                           (uint64_t)LP_PKG_V6_DIRECTORY_OFFSET, dir_offset);
    }
    if (entry_size != (uint32_t)LP_SECTION_ENTRY_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE,
                           (uint64_t)LP_SECTION_ENTRY_BYTES, entry_size);
    }
    {
        uint32_t hflags = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_FLAGS);
        if (hflags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_FLAGS, 0u, hflags);
        }
    }
    for (i = 0u; i < 12u; ++i) {
        uint32_t r = lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u);
        if (r != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u, 0u, r);
        }
    }
    (void)lp_ldi_unpack_geometry(pkg + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, &geom);
    if (geom.reserved != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                               LP_HW_GEOMETRY_OFFSET_RESERVED,
                           0u, geom.reserved);
    }
    if (section_count > (uint32_t)LP_MAX_SECTIONS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT,
                           (uint64_t)LP_MAX_SECTIONS, section_count);
    }
    if (total_size < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)LP_PKG_V6_HEADER_BYTES, total_size);
    }
    if (pkg_bytes < total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_PKG_TRUNCATED, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)total_size, pkg_bytes);
    }
    if (pkg_bytes != total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE,
                           (uint64_t)total_size, pkg_bytes);
    }
    dir_end = (uint64_t)dir_offset +
              (uint64_t)section_count * (uint64_t)entry_size;
    if (dir_end > (uint64_t)total_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, 0u, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET,
                           (uint64_t)total_size, dir_end);
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t *ep = pkg + dir_offset + (size_t)i * entry_size;
        lp_ld_section_t *e = &sections[i];
        uint32_t align;
        uint64_t end;
        uint32_t entry_pos = dir_offset + i * entry_size;
        lp_ldi_unpack_section(ep, e);
        if (e->reserved != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_RESERVED,
                               0u, e->reserved);
        }
        if ((e->flags & (uint16_t)~LP_SECTION_FLAGS_MASK) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_FLAGS,
                               (uint64_t)LP_SECTION_FLAGS_MASK, e->flags);
        }
        align = e->alignment;
        if (align == 0u || (align & (align - 1u)) != 0u ||
            align > (uint32_t)LP_PKG_ALIGNMENT) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_ALIGNMENT,
                               (uint64_t)LP_PKG_ALIGNMENT, align);
        }
        if ((uint64_t)e->offset < dir_end) {
            return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                               dir_end, e->offset);
        }
        if ((e->offset % align) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_OFFSET,
                               0u, e->offset % align);
        }
        end = (uint64_t)e->offset + (uint64_t)e->size;
        if (end > (uint64_t)total_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BOUNDS, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_SIZE,
                               (uint64_t)total_size, end);
        }
        if (e->section_id < LP_SECTION_ID_EXEC_PLAN ||
            e->section_id > LP_SECTION_ID_CONSTANTS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, e->section_id,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               entry_pos + LP_SECTION_ENTRY_OFFSET_SECTION_ID,
                               (uint64_t)LP_SECTION_ID_EXEC_PLAN, e->section_id);
        }
        if (e->section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_plan_count += 1;
        }
    }
    if (exec_plan_count != 1) {
        return lp_ldi_fail(diag, LITENPU_ERR_PLAN_COUNT, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           dir_offset, 1u, (uint64_t)exec_plan_count);
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t bit = (uint32_t)1u << (sections[i].section_id - 1u);
        if ((seen_mask & bit) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               sections[i].section_id, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE, 0u, 0u,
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
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                               (uint64_t)required_mask, (uint64_t)seen_mask);
        }
    }
    for (i = 0u; i < section_count; ++i) {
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
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   sections[j].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   sections[j].offset, ei, sj);
            }
        }
    }
    {
        uint32_t sec_crc[LP_MAX_SECTIONS];
        uint64_t sec_hash[LP_MAX_SECTIONS];
        uint32_t order[LP_MAX_SECTIONS];
        uint32_t nonzero = 0u;
        uint32_t pcrc = 0xFFFFFFFFu;
        uint64_t prime = LP_HW_GEOMETRY_HASH_FNV1A64_PRIME;
        size_t   cursor = (size_t)header_size;
        size_t   payload_end = (size_t)total_size;
        uint32_t a;
        uint32_t b;

        for (i = 0u; i < section_count; ++i) {
            sec_crc[i] = 0u;
            sec_hash[i] = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;
            if (sections[i].size != 0u) {
                order[nonzero++] = i;
            }
        }
        for (a = 1u; a < nonzero; ++a) {
            uint32_t key = order[a];
            uint32_t key_off = sections[key].offset;
            b = a;
            while (b > 0u && sections[order[b - 1u]].offset > key_off) {
                order[b] = order[b - 1u];
                --b;
            }
            order[b] = key;
        }
        for (a = 0u; a < nonzero; ++a) {
            uint32_t si = order[a];
            size_t   s_off = (size_t)sections[si].offset;
            size_t   s_len = (size_t)sections[si].size;
            size_t   k;
            uint32_t scrc = 0xFFFFFFFFu;
            uint64_t sh = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;

            if (s_off < cursor || s_off > payload_end ||
                s_len > payload_end - s_off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   sections[si].offset, payload_end, s_off);
            }
            for (k = cursor; k < s_off; ++k) {
                pcrc = lp_ldi_crc32_update(pcrc, pkg[k]);
            }
            for (k = 0u; k < s_len; ++k) {
                uint8_t byte = pkg[s_off + k];
                pcrc = lp_ldi_crc32_update(pcrc, byte);
                scrc = lp_ldi_crc32_update(scrc, byte);
                sh ^= (uint64_t)byte;
                sh *= prime;
            }
            sec_crc[si] = ~scrc;
            sec_hash[si] = sh;
            cursor = s_off + s_len;
        }
        for (; cursor < payload_end; ++cursor) {
            pcrc = lp_ldi_crc32_update(pcrc, pkg[cursor]);
        }
        payload_crc = (total_size > header_size) ? (uint64_t)(~pcrc) : 0ULL;
        if ((uint32_t)payload_crc !=
            lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)) {
            return lp_ldi_fail(diag, LITENPU_ERR_CRC_MISMATCH, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32,
                               lp_ldi_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
                               payload_crc);
        }
        for (i = 0u; i < section_count; ++i) {
            if (sec_crc[i] != sections[i].crc32) {
                return lp_ldi_fail(diag, LITENPU_ERR_CRC_MISMATCH,
                                   sections[i].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   dir_offset + i * entry_size +
                                       LP_SECTION_ENTRY_OFFSET_CRC32,
                                   sections[i].crc32, sec_crc[i]);
            }
            if (sec_hash[i] != sections[i].hash) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   sections[i].section_id,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   dir_offset + i * entry_size +
                                       LP_SECTION_ENTRY_OFFSET_HASH,
                                   sections[i].hash, sec_hash[i]);
            }
        }
    }
    {
        uint64_t computed = lp_hw_geometry_compute_hash(&geom);
        if (geom.hash != computed) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY +
                                   LP_HW_GEOMETRY_OFFSET_HASH,
                               geom.hash, computed);
        }
    }

    exec_payload = lp_ldi_locate_section(pkg, sections, section_count,
                                         LP_SECTION_ID_EXEC_PLAN, &exec_size,
                                         &exec_off);
    if (exec_payload == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_PLAN_HEADER_BYTES, exec_size);
    }
    (void)lp_ldi_unpack_plan_header(exec_payload, &ph);
    if (ph.schema_version != (uint32_t)LP_PLAN_SCHEMA_VERSION) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION,
                           (uint64_t)LP_PLAN_SCHEMA_VERSION, ph.schema_version);
    }
    if (ph.flags != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_FLAGS,
                           0u, ph.flags);
    }
    if (ph.tensor_section_id != LP_SECTION_ID_TENSORS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID,
                           LP_SECTION_ID_TENSORS, ph.tensor_section_id);
    }
    if (ph.step_section_id != LP_SECTION_ID_STEPS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID,
                           LP_SECTION_ID_STEPS, ph.step_section_id);
    }
    if (ph.buffer_section_id != LP_SECTION_ID_BUFFERS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID,
                           LP_SECTION_ID_BUFFERS, ph.buffer_section_id);
    }
    if (ph.template_section_id != LP_SECTION_ID_TEMPLATES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID,
                           LP_SECTION_ID_TEMPLATES, ph.template_section_id);
    }
    if (ph.reloc_section_id != LP_SECTION_ID_RELOCS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID,
                           LP_SECTION_ID_RELOCS, ph.reloc_section_id);
    }
    if (ph.name_section_id != LP_SECTION_ID_NAMES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID,
                           LP_SECTION_ID_NAMES, ph.name_section_id);
    }
    if (ph.constant_section_id != LP_SECTION_ID_CONSTANTS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID,
                           LP_SECTION_ID_CONSTANTS, ph.constant_section_id);
    }
    if (ph.exec_plan_section_id != LP_SECTION_ID_EXEC_PLAN) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID,
                           LP_SECTION_ID_EXEC_PLAN, ph.exec_plan_section_id);
    }
    if (ph.tensor_count > LP_MAX_TENSORS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT,
                           (uint64_t)LP_MAX_TENSORS, ph.tensor_count);
    }
    if (ph.step_count > LP_MAX_STEPS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STEP_COUNT,
                           (uint64_t)LP_MAX_STEPS, ph.step_count);
    }
    if (ph.buffer_count > LP_MAX_BUFFERS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT,
                           (uint64_t)LP_MAX_BUFFERS, ph.buffer_count);
    }
    if (ph.template_count > LP_MAX_TEMPLATES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT,
                           (uint64_t)LP_MAX_TEMPLATES, ph.template_count);
    }
    if (ph.reloc_count > LP_MAX_RELOCS) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RELOC_COUNT,
                           (uint64_t)LP_MAX_RELOCS, ph.reloc_count);
    }
    if (ph.name_count > LP_MAX_NAME_COUNT) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NAME_COUNT,
                           (uint64_t)LP_MAX_NAME_COUNT, ph.name_count);
    }
    if (ph.waits_count > (uint32_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_WAITS_COUNT,
                           (uint64_t)LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP,
                           ph.waits_count);
    }
    if (ph.access_count >
        (uint32_t)LP_MAX_STEPS *
            ((uint32_t)LP_MAX_ACCESS_PER_STEP +
             (uint32_t)LP_MAX_TILE_STAGES * (uint32_t)LP_MAX_STAGE_ACCESS)) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT,
                           0xFFFFFFFFULL, ph.access_count);
    }
    if (ph.stage_count > (uint32_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_STAGE_COUNT,
                           (uint64_t)LP_MAX_STEPS * LP_MAX_TILE_STAGES,
                           ph.stage_count);
    }
    tensors_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_TENSORS, &tensors_size,
                                        &tensors_off);
    steps_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_STEPS, &steps_size,
                                      &steps_off);
    buffers_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                        LP_SECTION_ID_BUFFERS, &buffers_size,
                                        &buffers_off);
    templates_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                          LP_SECTION_ID_TEMPLATES,
                                          &templates_size, &templates_off);
    relocs_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                       LP_SECTION_ID_RELOCS, &relocs_size,
                                       &relocs_off);
    names_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                      LP_SECTION_ID_NAMES, &names_size,
                                      &names_off);
    constants_raw = lp_ldi_locate_section(pkg, sections, section_count,
                                          LP_SECTION_ID_CONSTANTS,
                                          &constants_size, &constants_off);
    if (templates_size > LP_MAX_TEMPLATES_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TEMPLATES,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_MAX_TEMPLATES_BYTES, templates_size);
    }
    if (constants_size > LP_MAX_CONSTANTS_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)LP_MAX_CONSTANTS_BYTES, constants_size);
    }
    if (names_size > LP_MAX_NAMES_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_NAMES,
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
    if ((uint64_t)tensor_count * (uint64_t)LP_TENSOR_DESC_BYTES !=
        (uint64_t)tensors_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)tensor_count * LP_TENSOR_DESC_BYTES,
                           tensors_size);
    }
    if ((uint64_t)buffer_count * (uint64_t)LP_BUFFER_SLOT_BYTES !=
        (uint64_t)buffers_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_BUFFERS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES,
                           buffers_size);
    }
    if ((uint64_t)reloc_count * (uint64_t)LP_RELOC_BYTES !=
        (uint64_t)relocs_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           (uint64_t)reloc_count * LP_RELOC_BYTES, relocs_size);
    }
    waits_off = (uint64_t)step_count * LP_STEP_BYTES;
    access_off = waits_off + (uint64_t)waits_count * 4ULL;
    stage_off = access_off + (uint64_t)access_count * LP_ACCESS_BYTES;
    expected_steps_size = stage_off + (uint64_t)stage_count * LP_TILE_STAGE_BYTES;
    if (expected_steps_size != (uint64_t)steps_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_STEPS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           expected_steps_size, steps_size);
    }
    if (ph.constant_bytes != (uint64_t)constants_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_CONSTANTS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u,
                           ph.constant_bytes, constants_size);
    }
    if (ph.num_io > LP_MAX_IO) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NUM_IO,
                           (uint64_t)LP_MAX_IO, ph.num_io);
    }
    if ((uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs > LP_MAX_IO) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_NUM_INPUTS,
                           (uint64_t)LP_MAX_IO,
                           (uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs);
    }
    if (ph.source_op_count > (uint32_t)LP_MAX_SOURCE_OPS + 1u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT,
                           (uint64_t)LP_MAX_SOURCE_OPS + 1u, ph.source_op_count);
    }
    if (ph.reserved != 0ULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_EXEC_PLAN,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           exec_off + LP_PLAN_HEADER_OFFSET_RESERVED,
                           0u, ph.reserved);
    }
    source_op_count = ph.source_op_count;
    if (tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, 0u,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, 0u, 0u, 0u);
    }

    /* Names section parse (optional/empty allowed). */
    {
        uint32_t off = 0u;
        for (i = 0u; i < name_count; ++i) {
            uint32_t length;
            if (names_raw == NULL || off > names_size ||
                names_size - off < 4u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   (uint64_t)names_size, off);
            }
            length = lp_ldi_rd32(names_raw + off);
            off += 4u;
            if (length > (uint32_t)LP_MAX_NAME_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off - 4u,
                                   (uint64_t)LP_MAX_NAME_BYTES, length);
            }
            if (length > names_size - off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   (uint64_t)(names_size - off), length);
            }
            if (lp_ldi_validate_utf8(names_raw + off, length) == 0) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, names_off + off,
                                   0u, length);
            }
            off += length;
        }
        if (names_raw == NULL) {
            if (name_count != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, 0u, 0u, name_count);
            }
        } else if (off != names_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               LP_SECTION_ID_NAMES, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE, names_off + off,
                               names_size, off);
        }
    }

    /* Buffers validation. */
    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint32_t         pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_ldi_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES, &b);
        if (b.flags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_FLAGS, 0u, b.flags);
        }
        if ((uint32_t)b.slot != i) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_SLOT, i, b.slot);
        }
        if (b.copies < 1u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_COPIES, 1u, b.copies);
        }
        if (b.owner_class > (uint8_t)LP_BUF_OWNER_SCRATCH) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_OWNER_CLASS,
                               (uint64_t)LP_BUF_OWNER_SCRATCH, b.owner_class);
        }
        if (b.alignment != 0u && (b.alignment & (b.alignment - 1u)) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_ALIGNMENT, 0u,
                               b.alignment);
        }
        if (b.reserved0 != 0u || b.reserved1 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_BUFFERS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_RESERVED0, 0u,
                               (uint64_t)(b.reserved0 != 0u ?
                                              b.reserved0 : b.reserved1));
        }
    }

    /* Tensors validation. */
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        uint32_t pos = tensors_off + i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        uint32_t s;
        lp_ldi_unpack_tensor(tp, &t);
        if (t.ndim > LP_MAX_DIMS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_NDIM,
                               (uint64_t)LP_MAX_DIMS, t.ndim);
        }
        if (t.flags != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_FLAGS, 0u, t.flags);
        }
        if (t.layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_LAYOUT_KIND,
                               (uint64_t)LP_LAYOUT_ONCHIP, t.layout_kind);
        }
        if (t.dtype < (uint8_t)LP_LD_DTYPE_INT8 ||
            t.dtype > (uint8_t)LP_LD_DTYPE_FP32) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_DTYPE,
                               (uint64_t)LP_LD_DTYPE_FP32, t.dtype);
        }
        if (t.span_count > LP_MAX_SPANS) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT,
                               (uint64_t)LP_MAX_SPANS, t.span_count);
        }
        for (s = 0u; s < (uint32_t)t.span_count; ++s) {
            const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                                (size_t)s * LP_MEMORY_SPAN_BYTES;
            uint32_t slot = (uint32_t)lp_ldi_rd16(
                sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
            uint16_t sflags = lp_ldi_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
            uint32_t off = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
            uint32_t len = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
            uint32_t res = lp_ldi_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
            uint32_t span_pos = pos + LP_TENSOR_DESC_OFFSET_SPANS +
                                s * LP_MEMORY_SPAN_BYTES;
            if (sflags != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_FLAGS,
                                   0u, sflags);
            }
            if (res != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_RESERVED,
                                   0u, res);
            }
            if (slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT,
                                   (uint64_t)buffer_count, slot);
            }
            if ((uint64_t)off + (uint64_t)len >
                lp_ldi_buffer_size(buffers_raw, slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   span_pos + LP_MEMORY_SPAN_OFFSET_BYTE_LEN,
                                   lp_ldi_buffer_size(buffers_raw, slot),
                                   (uint64_t)off + (uint64_t)len);
            }
            if ((uint64_t)t.offset_bytes >
                lp_ldi_buffer_size(buffers_raw, slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES,
                                   lp_ldi_buffer_size(buffers_raw, slot),
                                   (uint64_t)t.offset_bytes);
            }
        }
        if (t.layout_kind == (uint8_t)LP_LAYOUT_ONCHIP && t.span_count == 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SPAN_COUNT, 1u, 0u);
        }
        if (t.quant.reserved0 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_RESERVED0,
                               0u, t.quant.reserved0);
        }
        if (t.quant.mode > (uint8_t)LP_QUANT_GROUP_SYM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_MODE,
                               (uint64_t)LP_QUANT_GROUP_SYM, t.quant.mode);
        }
        if (t.quant.group_size != 0u &&
            !(t.quant.group_size == 16u || t.quant.group_size == 32u ||
              t.quant.group_size == 64u || t.quant.group_size == 128u)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_GROUP_SIZE,
                               0u, t.quant.group_size);
        }
        if (t.quant.mode == (uint8_t)LP_QUANT_GROUP_SYM &&
            t.quant.group_size == 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_GROUP_SIZE, 16u, 0u);
        }
        if (t.quant.scale_count > 0u) {
            uint64_t end = (uint64_t)t.quant.scale_ref +
                           4ULL * (uint64_t)t.quant.scale_count;
            if (end > (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                       LP_QUANT_DESC_OFFSET_SCALE_REF,
                                   constants_size, end);
            }
        } else if (t.quant.scale_ref > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_SCALE_REF,
                               constants_size, t.quant.scale_ref);
        }
        if (t.quant.group_scale_ref > constants_size ||
            t.quant.zp_ref > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_QUANT +
                                   LP_QUANT_DESC_OFFSET_ZP_REF,
                               constants_size,
                               t.quant.zp_ref > constants_size ?
                                   t.quant.zp_ref : t.quant.group_scale_ref);
        }
        rc = lp_ldi_check_tensor_quant(&t, pos, constants_size, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_pv_validate_source_op((uint32_t)t.source_op_index, source_op_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX,
                               source_op_count, t.source_op_index);
        }
        rc = lp_pv_validate_name_ref((uint32_t)t.name_ref, name_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_TENSORS,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               pos + LP_TENSOR_DESC_OFFSET_NAME_REF,
                               name_count, t.name_ref);
        }
    }

    /* Steps validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  pos = steps_off + i * LP_STEP_BYTES;
        uint32_t  a;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind > (uint8_t)LP_STEP_SYNC_RANGE) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_KIND,
                               (uint64_t)LP_STEP_SYNC_RANGE, step.kind);
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_ENGINE_ID,
                               (uint64_t)LP_ENGINE_SYNC, step.engine_id);
        }
        if (step.payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                               (uint64_t)LP_PAYLOAD_GEMM, step.payload_kind);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                               0u, step.template_size);
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_PAYLOAD_KIND,
                               (uint64_t)LP_PAYLOAD_NONE, step.payload_kind);
        }
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_FLAGS,
                               (uint64_t)LP_STEP_FLAGS_MASK, step.flags);
        }
        if (step.reserved != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_RESERVED,
                               0u, step.reserved);
        }
        rc = lp_pv_validate_source_op((uint32_t)step.source_op_index,
                                      source_op_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, i,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_SOURCE_OP_INDEX,
                               source_op_count, step.source_op_index);
        }
        rc = lp_pv_validate_name_ref((uint32_t)step.name_ref, name_count);
        if (rc != LITENPU_OK) {
            return lp_ldi_fail(diag, rc, LP_SECTION_ID_STEPS, i,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_NAME_REF,
                               name_count, step.name_ref);
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_COUNT,
                               (uint64_t)LP_MAX_WAITS_PER_STEP, step.waits_count);
        }
        if (step.access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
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
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_WAITS_OFFSET, 0u, 0u);
        }
        for (a = 0u; a < step.access_count; ++a) {
            lp_access_t acc;
            uint32_t    field_off = steps_off + (uint32_t)access_off +
                                    (step.access_offset + a) * LP_ACCESS_BYTES;
            lp_ldi_unpack_access(steps_raw + access_off +
                                 (size_t)(step.access_offset + a) * LP_ACCESS_BYTES,
                                 &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_MODE,
                                   (uint64_t)LP_ACCESS_RW, acc.mode);
            }
            if (acc.reserved != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_RESERVED,
                                   0u, acc.reserved);
            }
            if (acc.flags != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_FLAGS,
                                   0u, acc.flags);
            }
            if ((uint32_t)acc.buffer_slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_BUFFER_SLOT,
                                   (uint64_t)buffer_count, acc.buffer_slot);
            }
            if ((uint64_t)acc.byte_offset + (uint64_t)acc.byte_len >
                lp_ldi_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   field_off + LP_ACCESS_OFFSET_BYTE_LEN,
                                   lp_ldi_buffer_size(buffers_raw,
                                                      (uint32_t)acc.buffer_slot),
                                   (uint64_t)acc.byte_offset +
                                       (uint64_t)acc.byte_len);
            }
        }
        if (step.payload_size > 0u) {
            if ((uint64_t)step.payload_offset + (uint64_t)step.payload_size >
                (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                   constants_size,
                                   (uint64_t)step.payload_offset +
                                       step.payload_size);
            }
        } else if (step.payload_offset > constants_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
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
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_SIZE,
                                   (uint64_t)LP_COMPUTE_PAYLOAD_BYTES,
                                   step.payload_size);
            }
            cp = constants_raw + step.payload_offset;
            (void)lp_ldi_unpack_compute_payload(cp, &pl);
            refs[0] = pl.input_tensor;
            refs[1] = pl.input2_tensor;
            refs[2] = pl.weight_tensor;
            refs[3] = pl.output_tensor;
            refs[4] = pl.epilogue_tensor;
            refs[5] = pl.lut_tensor;
            for (r = 0u; r < 6u; ++r) {
                if (refs[r] != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                    (uint32_t)refs[r] >= tensor_count) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_STEPS, i,
                                       LP_LOAD_INDEX_NONE,
                                       constants_off + step.payload_offset +
                                           (4u + r * 2u),
                                       tensor_count, refs[r]);
                }
            }
            if (pl.params_size > 0u &&
                (uint64_t)pl.params_offset + (uint64_t)pl.params_size >
                    (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                                   constants_size,
                                   (uint64_t)pl.params_offset + pl.params_size);
            }
            if (pl.reserved0 != 0u || pl.reserved1 != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   constants_off + step.payload_offset,
                                   0u,
                                   pl.reserved0 != 0u ?
                                       pl.reserved0 : pl.reserved1);
            }
        }
        if (step.template_size > LP_MAX_TEMPLATE_BYTES) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                               (uint64_t)LP_MAX_TEMPLATE_BYTES,
                               step.template_size);
        }
        if (step.template_size > 0u) {
            if ((uint64_t)step.template_offset + (uint64_t)step.template_size >
                (uint64_t)templates_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                   templates_size,
                                   (uint64_t)step.template_offset +
                                       step.template_size);
            }
            if ((step.template_size % (uint32_t)LP_HWD_BYTES) != 0u ||
                (step.template_offset % (uint32_t)LP_HWD_BYTES) != 0u) {
                int size_misaligned =
                    (step.template_size % (uint32_t)LP_HWD_BYTES) != 0u;
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + (size_misaligned ?
                                       LP_STEP_OFFSET_TEMPLATE_SIZE :
                                       LP_STEP_OFFSET_TEMPLATE_OFFSET),
                                   (uint64_t)LP_HWD_BYTES,
                                   size_misaligned ? step.template_size :
                                                     step.template_offset);
            }
            {
                uint64_t lo_i = (uint64_t)step.template_offset;
                uint64_t hi_i = lo_i + (uint64_t)step.template_size;
                for (j = 0u; j < i; ++j) {
                    lp_step_t other;
                    uint64_t  lo_j;
                    uint64_t  hi_j;
                    lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES,
                                       &other);
                    if (other.template_size == 0u) {
                        continue;
                    }
                    lo_j = (uint64_t)other.template_offset;
                    hi_j = lo_j + (uint64_t)other.template_size;
                    if (lo_i < hi_j && lo_j < hi_i) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                           LP_SECTION_ID_STEPS, i,
                                           LP_LOAD_INDEX_NONE,
                                           pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                                           lo_j, lo_i);
                    }
                }
            }
        } else if (step.template_offset > templates_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TEMPLATE_OFFSET,
                               templates_size, step.template_offset);
        }
        if (step.tile_loop.reserved0 != 0u || step.tile_loop.reserved1 != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_STEPS,
                               i, LP_LOAD_INDEX_NONE,
                               pos + LP_STEP_OFFSET_TILE_LOOP +
                                   LP_TILE_LOOP_OFFSET_RESERVED0,
                               0u,
                               step.tile_loop.reserved0 != 0u ?
                                   step.tile_loop.reserved0 :
                                   step.tile_loop.reserved1);
        }
        rc = lp_pv_validate_tile_loop_raw(
            &step, i, steps_raw + stage_off, stage_count,
            steps_raw + access_off, access_count,
            buffers_raw, buffer_count, 1, steps_off, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step.tile_loop.tile_count != 0u ||
            step.tile_loop.pipe_depth != 0u ||
            step.tile_loop.stage_count != 0u) {
            if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
                (uint64_t)step.template_size !=
                    (uint64_t)step.tile_loop.tile_count *
                        (uint64_t)LP_HWD_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                                   pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                                   (uint64_t)step.tile_loop.tile_count *
                                       LP_HWD_BYTES,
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
    if ((templates_size % (uint32_t)LP_HWD_BYTES) != 0u ||
        ph.template_count != templates_size / (uint32_t)LP_HWD_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TEMPLATES,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           templates_off, (uint64_t)ph.template_count,
                           templates_size / (uint32_t)LP_HWD_BYTES);
    }
    rc = lp_pv_validate_waits_raw(steps_raw, step_count,
                                  steps_raw + waits_off, waits_count,
                                  steps_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_access_conflicts_raw(
        steps_raw, step_count,
        steps_raw + waits_off, waits_count,
        steps_raw + access_off, access_count,
        buffers_raw, buffer_count, steps_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_relocs_raw(relocs_raw, reloc_count,
                                   steps_raw, step_count,
                                   buffer_count,
                                   templates_raw, templates_size,
                                   steps_off, relocs_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < templates_size / (uint32_t)LP_HWD_BYTES; ++i) {
        const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
        uint32_t w15 = lp_hwd_load_le32(desc +
                                        LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode > (uint32_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                               LP_SECTION_ID_TEMPLATES, LP_LOAD_INDEX_NONE, i,
                               templates_off + (i * LP_HWD_BYTES) +
                                   LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                               (uint64_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE,
                               opcode);
        }
        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint32_t space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
            if (!lp_reloc_binding_space_set_base_valid(space_id)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_TEMPLATES,
                                   LP_LOAD_INDEX_NONE, i,
                                   templates_off + (i * LP_HWD_BYTES) +
                                       LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET,
                                   (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                   space_id);
            }
        }
    }
    if ((ctx->flags & LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG) != 0u) {
        const uint32_t dedup_cap = 256u;
        uint32_t dedup_idx[256];
        uint32_t template_count = templates_size / (uint32_t)LP_HWD_BYTES;
        uint32_t d;

        for (d = 0u; d < dedup_cap; ++d) {
            dedup_idx[d] = 0xFFFFFFFFu;
        }
        for (i = 0u; i < template_count; ++i) {
            const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
            uint32_t h = 2166136261u;
            uint32_t slot;
            uint32_t k;
            int duplicate = 0;
            int inserted = 0;
            int desc_rc;
            lp_hwd_eval_result_t eres;
            int eval_rc = LP_HWD_RULE_ERR_EINVAL;

            for (k = 0u; k < 16u; ++k) {
                h ^= lp_ldi_rd32(desc + (size_t)k * 4u);
                h *= 16777619u;
            }
            slot = h & (dedup_cap - 1u);
            for (k = 0u; k < dedup_cap; ++k) {
                uint32_t cand = dedup_idx[slot];
                if (cand == 0xFFFFFFFFu) {
                    dedup_idx[slot] = i;
                    inserted = 1;
                    break;
                }
                {
                    const uint8_t *cd = templates_raw +
                                        (size_t)cand * LP_HWD_BYTES;
                    uint32_t b;
                    int equal = 1;
                    for (b = 0u; b < 64u; ++b) {
                        if (cd[b] != desc[b]) {
                            equal = 0;
                            break;
                        }
                    }
                    if (equal != 0) {
                        duplicate = 1;
                        break;
                    }
                }
                slot = (slot + 1u) & (dedup_cap - 1u);
            }
            if (duplicate != 0) {
                continue;
            }
            desc_rc = lp_ld_eval_desc_full_ctx(desc, ctx, &eres, &eval_rc);
            if (desc_rc != LITENPU_OK) {
                uint32_t owner = lp_pv_owner_step_for_template(
                    steps_raw, step_count, i * (uint32_t)LP_HWD_BYTES);
                uint64_t exp_val = 0ULL;
                uint64_t act_val = (uint64_t)eval_rc;
                if (desc_rc == LITENPU_ERR_HW_CAPS_MISMATCH) {
                    if ((eres.required_features & ~ctx->available_features) != 0u) {
                        exp_val = (uint64_t)eres.required_features;
                        act_val = (uint64_t)ctx->available_features;
                    } else {
                        exp_val = (uint64_t)(1u << LP_HWD_DTYPE_INT32);
                        act_val = (uint64_t)ctx->dtype_mask;
                    }
                }
                return lp_ldi_fail(diag, desc_rc, LP_SECTION_ID_TEMPLATES,
                                   owner, i,
                                   templates_off + (i * (uint32_t)LP_HWD_BYTES),
                                   exp_val, act_val);
            }
            (void)inserted;
        }
    }
    if (has_pipelined != 0) {
        return lp_ldi_fail(diag, LITENPU_ERR_UNSUPPORTED_OP, LP_SECTION_ID_STEPS,
                           piped_step, LP_LOAD_INDEX_NONE,
                           steps_off + piped_step * LP_STEP_BYTES +
                               LP_STEP_OFFSET_TILE_LOOP +
                               LP_TILE_LOOP_OFFSET_PIPE_DEPTH,
                           0u, piped_depth);
    }
    if (expected_hw_geometry != NULL) {
        uint32_t field_off = 0u;
        uint64_t exp_val = 0ULL;
        uint64_t act_val = 0ULL;
        int mismatch = 0;
        if (expected_hw_geometry->tile_m != geom.tile_m) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_M;
            exp_val = expected_hw_geometry->tile_m;
            act_val = geom.tile_m;
            mismatch = 1;
        } else if (expected_hw_geometry->tile_n != geom.tile_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_N;
            exp_val = expected_hw_geometry->tile_n;
            act_val = geom.tile_n;
            mismatch = 1;
        } else if (expected_hw_geometry->tile_k != geom.tile_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_TILE_K;
            exp_val = expected_hw_geometry->tile_k;
            act_val = geom.tile_k;
            mismatch = 1;
        } else if (expected_hw_geometry->simd_k != geom.simd_k) {
            field_off = LP_HW_GEOMETRY_OFFSET_SIMD_K;
            exp_val = expected_hw_geometry->simd_k;
            act_val = geom.simd_k;
            mismatch = 1;
        } else if (expected_hw_geometry->lanes_n != geom.lanes_n) {
            field_off = LP_HW_GEOMETRY_OFFSET_LANES_N;
            exp_val = expected_hw_geometry->lanes_n;
            act_val = geom.lanes_n;
            mismatch = 1;
        } else if (expected_hw_geometry->dma_bus_width != geom.dma_bus_width) {
            field_off = LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH;
            exp_val = expected_hw_geometry->dma_bus_width;
            act_val = geom.dma_bus_width;
            mismatch = 1;
        } else if (expected_hw_geometry->onchip_arena_bytes !=
                   geom.onchip_arena_bytes) {
            field_off = LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES;
            exp_val = expected_hw_geometry->onchip_arena_bytes;
            act_val = geom.onchip_arena_bytes;
            mismatch = 1;
        }
        if (mismatch != 0) {
            return lp_ldi_fail(diag, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                               LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                               LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + field_off,
                               exp_val, act_val);
        }
    }
    if ((required_features & ~available_features) != 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_HW_CAPS_MISMATCH, 0u,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES,
                           required_features, available_features);
    }
    rc = lp_pv_validate_load_hardening(
        buffers_raw, buffer_count, buffers_off, templates_size, reloc_count,
        tensors_raw, tensor_count, tensors_off, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_constants_payload(
        constants_raw, constants_size, constants_off, &ph,
        steps_raw, step_count, steps_off, buffers_raw, buffer_count,
        templates_size, diag);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return LITENPU_OK;
}

int lp_plan_validate_v6_package_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx)
{
    return lp_pv_validate_v6_package_ctx_diag(pkg_data, pkg_bytes, ctx, NULL);
}

int lp_plan_validate_v6_package_ctx_diag(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_load_diag_t                    *diag)
{
    return lp_pv_validate_v6_package_ctx_diag(pkg_data, pkg_bytes, ctx, diag);
}
