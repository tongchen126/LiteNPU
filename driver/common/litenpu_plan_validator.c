/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 ExecutionPlan validator, static dependency/conflict helpers,
 * hardware geometry fingerprint validation, relocation validation/application,
 * and basic v6 package validation.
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
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_loader_internal.h"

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

/* Freestanding Little-Endian / Hash Helpers ---------------------------------------------------- */

static uint16_t lp_pv_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t lp_pv_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t lp_pv_rd64(const uint8_t *p)
{
    return (uint64_t)lp_pv_rd32(p) |
           ((uint64_t)lp_pv_rd32(p + 4) << 32);
}

static void lp_pv_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void lp_pv_wr64(uint8_t *p, uint64_t v)
{
    lp_pv_wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    lp_pv_wr32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

static const uint32_t lp_pv_crc32_table[256] = {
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
        0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};

/* Small Bit Set Helpers for Prior-Step Ancestor Closure ---------------------------------------- */

#define LP_PV_CLOSURE_WORDS ((LP_MAX_STEPS + 31u) / 32u)

static void lp_pv_bits_clear(uint32_t *bits, uint32_t words)
{
    uint32_t i;
    for (i = 0u; i < words; ++i) {
        bits[i] = 0u;
    }
}

static void lp_pv_bits_set(uint32_t *bits, uint32_t idx)
{
    bits[idx >> 5] |= (uint32_t)(1u << (idx & 31u));
}

static int lp_pv_bits_test(const uint32_t *bits, uint32_t idx)
{
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

/* Array-Based Waits / Effective Dependencies / Conflict Helpers -------------------------------- */

static int lp_pv_step_effective_deps_array(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint32_t  *waits_pool,
    uint32_t         waits_pool_count,
    uint32_t        *deps_out,
    uint32_t        *deps_count_out)
{
    uint32_t i;
    uint32_t base;
    uint32_t count;

    if (step == NULL || deps_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step->waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->waits_count > 0u) {
        if (waits_pool == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_pool_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (step->waits_offset > waits_pool_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    base = step->waits_offset;
    count = step->waits_count;
    if ((step->flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0u) {
        /* Authoritative waits list (empty means no dependencies). */
    } else if (count == 0u && step_index > 0u) {
        if (deps_out != NULL) {
            deps_out[0] = step_index - 1u;
        }
        *deps_count_out = 1u;
        return LITENPU_OK;
    }
    if (deps_out != NULL) {
        for (i = 0u; i < count; ++i) {
            deps_out[i] = waits_pool[base + i];
        }
    }
    *deps_count_out = count;
    return LITENPU_OK;
}

static int lp_pv_compute_closure_array(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t         target,
    uint32_t        *bits)
{
    uint32_t deps[LP_MAX_WAITS_PER_STEP];
    uint32_t ndeps;
    uint32_t k;
    uint32_t words = (step_count + 31u) / 32u;
    int      rc;

    lp_pv_bits_clear(bits, words);
    rc = lp_pv_step_effective_deps_array(&steps[target], target, waits_pool,
                                         waits_count, deps, &ndeps);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (k = 0u; k < ndeps; ++k) {
        if (deps[k] < target) {
            lp_pv_bits_set(bits, deps[k]);
        }
    }
    if (target > 0u) {
        k = target;
        while (k > 0u) {
            uint32_t idx = k - 1u;
            if (lp_pv_bits_test(bits, idx) != 0) {
                rc = lp_pv_step_effective_deps_array(&steps[idx], idx,
                                                     waits_pool, waits_count,
                                                     deps, &ndeps);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                {
                    uint32_t d;
                    for (d = 0u; d < ndeps; ++d) {
                        if (deps[d] < idx) {
                            lp_pv_bits_set(bits, deps[d]);
                        }
                    }
                }
            }
            k -= 1u;
        }
    }
    return LITENPU_OK;
}

int lp_plan_validate_cardinality(uint32_t exec_plan_section_count)
{
    return (exec_plan_section_count == 1u) ? LITENPU_OK : LITENPU_ERR_PLAN_COUNT;
}

int lp_plan_validate_waits(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count)
{
    uint32_t idx;

    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_count > LP_MAX_STEPS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (idx = 0u; idx < step_count; ++idx) {
        const lp_step_t *step = &steps[idx];
        uint32_t         w;
        if ((step->flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step->waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (w = 0u; w < step->waits_count; ++w) {
            uint32_t target = waits_pool[step->waits_offset + w];
            if (target >= step_count) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (target >= idx) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
    }
    return LITENPU_OK;
}

int lp_plan_step_effective_deps(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t         step_index,
    uint32_t        *deps_out,
    uint32_t         deps_capacity,
    uint32_t        *deps_count_out)
{
    uint32_t deps[LP_MAX_WAITS_PER_STEP];
    uint32_t ndeps = 0u;
    uint32_t i;
    int      rc;

    if (deps_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *deps_count_out = 0u;
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_index >= step_count) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_step_effective_deps_array(&steps[step_index], step_index,
                                         waits_pool, waits_count,
                                         deps, &ndeps);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *deps_count_out = ndeps;
    if (ndeps > deps_capacity) {
        return LITENPU_ERR_BOUNDS;
    }
    if (ndeps > 0u) {
        if (deps_out == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        for (i = 0u; i < ndeps; ++i) {
            deps_out[i] = deps[i];
        }
    }
    return LITENPU_OK;
}

static uint32_t lp_pv_access_copy_index(const lp_access_t *access)
{
    return (((uint32_t)access->flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
            LP_ACCESS_FLAG_COPY_INDEX_MASK);
}

static int lp_pv_validate_access_entry(
    const lp_access_t      *access,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count,
    int                     is_stage)
{
    uint64_t start;
    uint64_t end;
    uint32_t copy_index = 0u;

    if (access == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (access->mode > (uint8_t)LP_ACCESS_RW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (access->reserved != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((access->flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (is_stage == 0) {
        if (access->flags != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else {
        copy_index = lp_pv_access_copy_index(access);
    }
    if (buffers != NULL) {
        if ((uint32_t)access->buffer_slot >= buffer_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (is_stage != 0) {
            uint32_t copies = (uint32_t)buffers[access->buffer_slot].copies;
            if (copies < 1u || copy_index >= copies) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        start = (uint64_t)access->byte_offset;
        end   = start + (uint64_t)access->byte_len;
        if (end > (uint64_t)buffers[access->buffer_slot].size) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    return LITENPU_OK;
}

static int lp_pv_access_conflict(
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

int lp_plan_validate_access_conflicts(
    const lp_step_t        *steps,
    uint32_t                step_count,
    const uint32_t         *waits_pool,
    uint32_t                waits_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    uint32_t idx;
    uint32_t j;
    uint32_t bits[LP_PV_CLOSURE_WORDS];
    int      rc;

    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (access_pool == NULL && access_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (step_count > LP_MAX_STEPS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (idx = 0u; idx < step_count; ++idx) {
        const lp_step_t *step = &steps[idx];
        uint32_t         a;
        if (step->access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step->access_offset + (uint64_t)step->access_count >
            (uint64_t)access_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (a = 0u; a < step->access_count; ++a) {
            const lp_access_t *acc = &access_pool[step->access_offset + a];
            rc = lp_pv_validate_access_entry(acc, buffers, buffer_count, 0);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    for (j = 0u; j < step_count; ++j) {
        uint32_t i;
        if (j == 0u) {
            continue;
        }
        rc = lp_pv_compute_closure_array(steps, step_count, waits_pool,
                                         waits_count, j, bits);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < j; ++i) {
            uint32_t ai;
            uint32_t aj;
            const lp_step_t *si = &steps[i];
            const lp_step_t *sj = &steps[j];
            if (lp_pv_bits_test(bits, i) != 0) {
                continue;
            }
            for (ai = 0u; ai < si->access_count; ++ai) {
                const lp_access_t *a = &access_pool[si->access_offset + ai];
                for (aj = 0u; aj < sj->access_count; ++aj) {
                    const lp_access_t *b = &access_pool[sj->access_offset + aj];
                    if (lp_pv_access_conflict(a, b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Tile Loop Validation (Array API) ------------------------------------------------------------- */

static int lp_pv_stage_windows_overlap(uint32_t lag_a, uint32_t lag_b, uint32_t tile_count)
{
    uint32_t diff = (lag_a > lag_b) ? (lag_a - lag_b) : (lag_b - lag_a);
    return (diff < tile_count) ? 1 : 0;
}

static int lp_pv_validate_tile_loop_array_schema(
    const lp_step_t        *step,
    const lp_tile_stage_t  *stage_pool,
    uint32_t                stage_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    uint32_t tile_count;
    uint32_t pipe_depth;
    uint32_t stage_offset;
    uint32_t nstages;
    uint32_t prev_lag = 0u;
    int      have_prev = 0;
    int      has_tile_lag0 = 0;
    uint32_t written[(LP_MAX_BUFFERS + 31u) / 32u];
    uint32_t idx;
    uint32_t i;

    if (step == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    tile_count   = step->tile_loop.tile_count;
    pipe_depth   = (uint32_t)step->tile_loop.pipe_depth;
    stage_offset = (uint32_t)step->tile_loop.stage_offset;
    nstages      = (uint32_t)step->tile_loop.stage_count;
    if (tile_count == 0u && pipe_depth == 0u && nstages == 0u) {
        return LITENPU_OK;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (tile_count < 1u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return LITENPU_ERR_BAD_PLAN;
    }
    /*
     * An active COMPUTE_HW tile_loop requires at least one stage and a TILE
     * lag-0 stage binding tile i to template/descriptor i. Non-TILE stages
     * remain future/simulator-only schema constructs.
     */
    if (nstages == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)stage_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (nstages > 0u && stage_pool == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (idx = 0u; idx < nstages; ++idx) {
        const lp_tile_stage_t *st = &stage_pool[stage_offset + idx];
        uint32_t               lag = (uint32_t)st->lag;
        uint32_t               a;
        if (st->engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->reserved0 != 0u || st->reserved1 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (have_prev != 0 && lag < prev_lag) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (pipe_depth == 0u && lag != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (lag > pipe_depth) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st->access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)st->access_offset + (uint64_t)st->access_count >
            (uint64_t)access_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st->access_count > 0u && access_pool == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        for (a = 0u; a < st->access_count; ++a) {
            const lp_access_t *acc = &access_pool[st->access_offset + a];
            int rc = lp_pv_validate_access_entry(acc, buffers, buffer_count, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (acc->mode == (uint8_t)LP_ACCESS_WRITE ||
                acc->mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc->buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_pv_bits_set(written, (uint32_t)acc->buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > 0u && buffers != NULL) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_pv_bits_test(written, slot) != 0) {
                if ((uint32_t)buffers[slot].copies < pipe_depth) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
    }
    /* Conservative deterministic stage-to-stage resource/access hazard rules. */
    for (i = 0u; i < nstages; ++i) {
        const lp_tile_stage_t *si = &stage_pool[stage_offset + i];
        uint32_t               lag_i = (uint32_t)si->lag;
        uint32_t               j;
        for (j = i + 1u; j < nstages; ++j) {
            const lp_tile_stage_t *sj = &stage_pool[stage_offset + j];
            uint32_t               lag_j = (uint32_t)sj->lag;
            uint32_t               ai;
            uint32_t               aj;
            if (lp_pv_stage_windows_overlap(lag_i, lag_j, tile_count) == 0) {
                continue;
            }
            if (si->engine_id == sj->engine_id) {
                return LITENPU_ERR_BAD_PLAN;
            }
            for (ai = 0u; ai < si->access_count; ++ai) {
                const lp_access_t *a = &access_pool[si->access_offset + ai];
                uint32_t           copy_a = lp_pv_access_copy_index(a);
                for (aj = 0u; aj < sj->access_count; ++aj) {
                    const lp_access_t *b = &access_pool[sj->access_offset + aj];
                    uint32_t           copy_b = lp_pv_access_copy_index(b);
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_pv_access_conflict(a, b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_plan_validate_tile_loop(
    const lp_step_t        *step,
    const lp_tile_stage_t  *stage_pool,
    uint32_t                stage_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count)
{
    int rc;

    if (step == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_pv_validate_tile_loop_array_schema(step, stage_pool, stage_count,
                                               access_pool, access_count,
                                               buffers, buffer_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (step->tile_loop.pipe_depth > 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    return LITENPU_OK;
}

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

/* Deterministic Static Dispatch Order ---------------------------------------------------------- */

int lp_plan_build_dispatch_order(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t        *order_out,
    uint32_t         order_capacity,
    uint32_t        *order_count_out)
{
    uint32_t i;
    int      rc;

    if (order_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *order_count_out = 0u;
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (waits_pool == NULL && waits_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_plan_validate_waits(steps, step_count, waits_pool, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < step_count; ++i) {
        if (steps[i].engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    *order_count_out = step_count;
    if (step_count > order_capacity) {
        return LITENPU_ERR_BOUNDS;
    }
    if (step_count > 0u && order_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    /*
     * Every validated waits entry references a strictly earlier step index,
     * so submission order is the deterministic smallest-ready-index topological
     * linear extension honoring all explicit/implicit dependencies. Engine
     * exclusivity is trivially respected by a linear dispatch order.
     */
    for (i = 0u; i < step_count; ++i) {
        order_out[i] = i;
    }
    return LITENPU_OK;
}

/* Relocation Validation and Application -------------------------------------------------------- */

static int lp_pv_reloc32_field_allowed(uint32_t intra)
{
    return (intra == LP_HWD_FIELD_IN_BASE_OFFSET ||
            intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
            intra == LP_HWD_FIELD_EPI_BASE_OFFSET ||
            intra == LP_HWD_FIELD_OUT_BASE_OFFSET ||
            intra == LP_HWD_FIELD_IN2_BASE_OFFSET ||
            intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET) ? 1 : 0;
}

static int lp_pv_reloc_validate_template_target(
    const lp_reloc_t *r,
    const uint8_t    *templates,
    uint32_t          templates_bytes)
{
    uint32_t nbytes;
    uint64_t start;
    uint64_t end;
    uint64_t desc_start;
    uint32_t intra;
    uint32_t w15;
    uint32_t opcode;

    if (r == NULL || templates == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (r->width != (uint8_t)LP_RELOC_WIDTH_32 &&
        r->width != (uint8_t)LP_RELOC_WIDTH_64) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    nbytes = (uint32_t)r->width / 8u;
    start  = (uint64_t)r->template_byte_offset;
    end    = start + (uint64_t)nbytes;
    if (end > (uint64_t)templates_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    desc_start = (start / (uint64_t)LP_HWD_BYTES) *
                 (uint64_t)LP_HWD_BYTES;
    if (desc_start + (uint64_t)LP_HWD_BYTES > (uint64_t)templates_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (end > desc_start + (uint64_t)LP_HWD_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    intra = (uint32_t)(start - desc_start);
    w15 = lp_hwd_load_le32(templates + (size_t)desc_start +
                           LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
    opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
    if (r->width == (uint8_t)LP_RELOC_WIDTH_32) {
        if ((intra % 4u) != 0u || lp_pv_reloc32_field_allowed(intra) == 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    } else {
        uint32_t space_id;
        if (intra != (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    return LITENPU_OK;
}

static int lp_pv_reloc_validate_core(
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    uint32_t          buffer_slot_count,
    const lp_step_t  *steps,
    uint32_t          step_count,
    const uint8_t    *templates,
    uint32_t          templates_bytes,
    int               check_padding)
{
    uint32_t i;
    uint32_t j;

    if (relocs == NULL && reloc_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (reloc_count > LP_MAX_RELOCS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (steps != NULL) {
        int any_template = 0;
        for (i = 0u; i < step_count; ++i) {
            if (steps[i].template_size > 0u) {
                any_template = 1;
                break;
            }
        }
        if (any_template == 0 && reloc_count > 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    for (i = 0u; i < reloc_count; ++i) {
        const lp_reloc_t *r = &relocs[i];
        uint32_t          nbytes;
        uint64_t          start;
        uint64_t          end;
        if (check_padding != 0) {
            const uint8_t *raw = (const uint8_t *)r;
            if (raw[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                raw[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (r->width != (uint8_t)LP_RELOC_WIDTH_32 &&
            r->width != (uint8_t)LP_RELOC_WIDTH_64) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
            r->kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->flags != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if ((uint32_t)r->bo_slot >= buffer_slot_count) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        nbytes = (uint32_t)r->width / 8u;
        start  = (uint64_t)r->template_byte_offset;
        end    = start + (uint64_t)nbytes;
        if (end > (uint64_t)templates_bytes) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (steps != NULL) {
            int owned = 0;
            for (j = 0u; j < step_count; ++j) {
                if (steps[j].template_size > 0u) {
                    uint64_t lo = (uint64_t)steps[j].template_offset;
                    uint64_t hi = lo + (uint64_t)steps[j].template_size;
                    if (lo <= start && end <= hi) {
                        owned = 1;
                        break;
                    }
                }
            }
            if (owned == 0) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        if (templates != NULL) {
            int trc = lp_pv_reloc_validate_template_target(r, templates, templates_bytes);
            if (trc != LITENPU_OK) {
                return trc;
            }
        }
    }
    for (i = 0u; i < reloc_count; ++i) {
        uint64_t start_i = (uint64_t)relocs[i].template_byte_offset;
        uint64_t end_i   = start_i + (uint64_t)((uint32_t)relocs[i].width / 8u);
        for (j = i + 1u; j < reloc_count; ++j) {
            uint64_t start_j = (uint64_t)relocs[j].template_byte_offset;
            uint64_t end_j   = start_j + (uint64_t)((uint32_t)relocs[j].width / 8u);
            if (start_i < end_j && start_j < end_i) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    return LITENPU_OK;
}

int lp_reloc_validate(
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    uint32_t          buffer_slot_count,
    const lp_step_t  *steps,
    uint32_t          step_count,
    const uint8_t    *templates,
    uint32_t          templates_bytes)
{
    if (steps == NULL && step_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    return lp_pv_reloc_validate_core(relocs, reloc_count, buffer_slot_count,
                                     steps, step_count, templates, templates_bytes, 1);
}

int lp_reloc_apply(
    uint8_t          *template_copy,
    uint32_t          template_size,
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    const uint64_t   *bo_bases,
    uint32_t          bo_base_count)
{
    uint32_t i;
    int      rc;

    if (relocs == NULL && reloc_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (bo_bases == NULL && bo_base_count > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (template_copy == NULL && template_size > 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_pv_reloc_validate_core(relocs, reloc_count, bo_base_count,
                                   NULL, 0u, NULL, template_size, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < reloc_count; ++i) {
        const lp_reloc_t *r = &relocs[i];
        uint64_t          value;
        uint32_t          slot = (uint32_t)r->bo_slot;
        uint32_t          nbytes = (uint32_t)r->width / 8u;
        if (slot >= bo_base_count || bo_bases == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE) {
            value = bo_bases[slot];
        } else if (r->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            if (bo_bases[slot] > (UINT64_MAX - (uint64_t)r->bo_byte_offset)) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            value = bo_bases[slot] + (uint64_t)r->bo_byte_offset;
        } else {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (r->width == (uint8_t)LP_RELOC_WIDTH_32) {
            if (value > 0xFFFFFFFFULL) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            lp_hwd_store_le32(template_copy + r->template_byte_offset,
                              (uint32_t)value);
        } else if (r->width == (uint8_t)LP_RELOC_WIDTH_64) {
            lp_pv_wr64(template_copy + r->template_byte_offset, value);
        } else {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        (void)nbytes;
    }
    return LITENPU_OK;
}

/* Raw v6 Wire Unpack Helpers ------------------------------------------------------------------- */

typedef struct {
    uint16_t section_id;
    uint16_t flags;
    uint32_t offset;
    uint32_t size;
    uint32_t alignment;
    uint32_t crc32;
    uint32_t reserved;
    uint64_t hash;
} lp_pv_section_t;

static void lp_pv_unpack_plan_header(const uint8_t *p, lp_plan_header_t *h)
{
    h->schema_version         = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_SCHEMA_VERSION);
    h->flags                  = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_FLAGS);
    h->tensor_count           = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_TENSOR_COUNT);
    h->step_count             = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_STEP_COUNT);
    h->buffer_count           = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_BUFFER_COUNT);
    h->template_count         = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_TEMPLATE_COUNT);
    h->reloc_count            = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_RELOC_COUNT);
    h->name_count             = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_NAME_COUNT);
    h->waits_count            = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_WAITS_COUNT);
    h->access_count           = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_ACCESS_COUNT);
    h->stage_count            = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_STAGE_COUNT);
    h->num_io                 = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_NUM_IO);
    h->tensor_section_id      = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_TENSOR_SECTION_ID);
    h->step_section_id        = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_STEP_SECTION_ID);
    h->buffer_section_id      = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_BUFFER_SECTION_ID);
    h->template_section_id    = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_TEMPLATE_SECTION_ID);
    h->reloc_section_id       = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_RELOC_SECTION_ID);
    h->name_section_id        = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_NAME_SECTION_ID);
    h->constant_section_id    = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_CONSTANT_SECTION_ID);
    h->exec_plan_section_id   = lp_pv_rd16(p + LP_PLAN_HEADER_OFFSET_EXEC_PLAN_SECTION_ID);
    h->num_inputs             = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_NUM_INPUTS);
    h->num_outputs            = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_NUM_OUTPUTS);
    h->total_arena_bytes      = lp_pv_rd64(p + LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES);
    h->total_onchip_bytes     = lp_pv_rd64(p + LP_PLAN_HEADER_OFFSET_TOTAL_ONCHIP_BYTES);
    h->constant_bytes         = lp_pv_rd64(p + LP_PLAN_HEADER_OFFSET_CONSTANT_BYTES);
    h->workspace_bytes        = lp_pv_rd64(p + LP_PLAN_HEADER_OFFSET_WORKSPACE_BYTES);
    h->max_pipe_depth         = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_MAX_PIPE_DEPTH);
    h->tile_count_total       = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_TILE_COUNT_TOTAL);
    h->diagnostics_flags      = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_DIAGNOSTICS_FLAGS);
    h->source_op_count        = lp_pv_rd32(p + LP_PLAN_HEADER_OFFSET_SOURCE_OP_COUNT);
    h->reserved               = lp_pv_rd64(p + LP_PLAN_HEADER_OFFSET_RESERVED);
}

static void lp_pv_unpack_step(const uint8_t *p, lp_step_t *s)
{
    s->kind             = p[LP_STEP_OFFSET_KIND];
    s->engine_id        = p[LP_STEP_OFFSET_ENGINE_ID];
    s->flags            = p[LP_STEP_OFFSET_FLAGS];
    s->payload_kind     = p[LP_STEP_OFFSET_PAYLOAD_KIND];
    s->source_op_index  = lp_pv_rd16(p + LP_STEP_OFFSET_SOURCE_OP_INDEX);
    s->name_ref         = lp_pv_rd16(p + LP_STEP_OFFSET_NAME_REF);
    s->waits_offset     = lp_pv_rd32(p + LP_STEP_OFFSET_WAITS_OFFSET);
    s->waits_count      = lp_pv_rd32(p + LP_STEP_OFFSET_WAITS_COUNT);
    s->access_offset    = lp_pv_rd32(p + LP_STEP_OFFSET_ACCESS_OFFSET);
    s->access_count     = lp_pv_rd32(p + LP_STEP_OFFSET_ACCESS_COUNT);
    s->payload_offset   = lp_pv_rd32(p + LP_STEP_OFFSET_PAYLOAD_OFFSET);
    s->payload_size     = lp_pv_rd32(p + LP_STEP_OFFSET_PAYLOAD_SIZE);
    s->template_offset  = lp_pv_rd32(p + LP_STEP_OFFSET_TEMPLATE_OFFSET);
    s->template_size    = lp_pv_rd32(p + LP_STEP_OFFSET_TEMPLATE_SIZE);
    s->tile_loop.tile_count = lp_pv_rd32(p + LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_TILE_COUNT);
    s->tile_loop.pipe_depth = p[LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_PIPE_DEPTH];
    s->tile_loop.reserved0  = p[LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_RESERVED0];
    s->tile_loop.stage_offset = lp_pv_rd16(p + LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_STAGE_OFFSET);
    s->tile_loop.stage_count  = lp_pv_rd16(p + LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_STAGE_COUNT);
    s->tile_loop.reserved1    = lp_pv_rd16(p + LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_OFFSET_RESERVED1);
    s->reserved         = lp_pv_rd32(p + LP_STEP_OFFSET_RESERVED);
}

static void lp_pv_unpack_access(const uint8_t *p, lp_access_t *a)
{
    a->buffer_slot = lp_pv_rd16(p + LP_ACCESS_OFFSET_BUFFER_SLOT);
    a->mode        = p[LP_ACCESS_OFFSET_MODE];
    a->flags       = p[LP_ACCESS_OFFSET_FLAGS];
    a->byte_offset = lp_pv_rd32(p + LP_ACCESS_OFFSET_BYTE_OFFSET);
    a->byte_len    = lp_pv_rd32(p + LP_ACCESS_OFFSET_BYTE_LEN);
    a->reserved    = lp_pv_rd32(p + LP_ACCESS_OFFSET_RESERVED);
}

static void lp_pv_unpack_stage(const uint8_t *p, lp_tile_stage_t *s)
{
    s->engine_id     = p[LP_TILE_STAGE_OFFSET_ENGINE_ID];
    s->lag           = p[LP_TILE_STAGE_OFFSET_LAG];
    s->reserved0     = lp_pv_rd16(p + LP_TILE_STAGE_OFFSET_RESERVED0);
    s->access_offset = lp_pv_rd32(p + LP_TILE_STAGE_OFFSET_ACCESS_OFFSET);
    s->access_count  = lp_pv_rd32(p + LP_TILE_STAGE_OFFSET_ACCESS_COUNT);
    s->reserved1     = lp_pv_rd32(p + LP_TILE_STAGE_OFFSET_RESERVED1);
}

/* Raw Waits / Conflict / Tile Loop / Reloc Validation Helpers ---------------------------------- */

static int lp_pv_raw_effective_deps(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *waits_raw,
    uint32_t         waits_pool_count,
    uint32_t        *deps,
    uint32_t        *ndeps)
{
    uint32_t i;
    if (step->waits_count > 0u) {
        if ((uint64_t)step->waits_offset + (uint64_t)step->waits_count >
            (uint64_t)waits_pool_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (step->waits_offset > waits_pool_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((step->flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0u) {
        *ndeps = step->waits_count;
        for (i = 0u; i < step->waits_count; ++i) {
            deps[i] = lp_pv_rd32(waits_raw + (size_t)(step->waits_offset + i) * 4u);
        }
    } else if (step->waits_count > 0u) {
        *ndeps = step->waits_count;
        for (i = 0u; i < step->waits_count; ++i) {
            deps[i] = lp_pv_rd32(waits_raw + (size_t)(step->waits_offset + i) * 4u);
        }
    } else if (step_index > 0u) {
        deps[0] = step_index - 1u;
        *ndeps = 1u;
    } else {
        *ndeps = 0u;
    }
    return LITENPU_OK;
}

static int lp_pv_validate_waits_raw(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    const uint8_t *waits_raw,
    uint32_t       waits_count)
{
    uint32_t idx;
    for (idx = 0u; idx < step_count; ++idx) {
        lp_step_t step;
        uint32_t  w;
        lp_pv_unpack_step(steps_raw + (size_t)idx * LP_STEP_BYTES, &step);
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count >
            (uint64_t)waits_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (w = 0u; w < step.waits_count; ++w) {
            uint32_t target = lp_pv_rd32(waits_raw +
                                         (size_t)(step.waits_offset + w) * 4u);
            if (target >= step_count || target >= idx) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_access_conflicts_raw(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    const uint8_t *waits_raw,
    uint32_t       waits_count,
    const uint8_t *access_raw,
    uint32_t       access_count,
    const uint8_t *buffers_raw,
    uint32_t       buffer_count)
{
    uint32_t bits[LP_PV_CLOSURE_WORDS];
    uint32_t words = (step_count + 31u) / 32u;
    uint32_t j;

    for (j = 0u; j < step_count; ++j) {
        lp_step_t sj;
        uint32_t  deps[LP_MAX_WAITS_PER_STEP];
        uint32_t  ndeps = 0u;
        uint32_t  k;
        int       rc;
        lp_pv_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &sj);
        lp_pv_bits_clear(bits, words);
        rc = lp_pv_raw_effective_deps(&sj, j, waits_raw, waits_count, deps, &ndeps);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (k = 0u; k < ndeps; ++k) {
            if (deps[k] < j) {
                lp_pv_bits_set(bits, deps[k]);
            }
        }
        if (j > 0u) {
            k = j;
            while (k > 0u) {
                uint32_t idx = k - 1u;
                if (lp_pv_bits_test(bits, idx) != 0) {
                    lp_step_t sk;
                    uint32_t  dk_deps[LP_MAX_WAITS_PER_STEP];
                    uint32_t  dk_n = 0u;
                    lp_pv_unpack_step(steps_raw + (size_t)idx * LP_STEP_BYTES, &sk);
                    rc = lp_pv_raw_effective_deps(&sk, idx, waits_raw, waits_count,
                                                  dk_deps, &dk_n);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                    {
                        uint32_t d;
                        for (d = 0u; d < dk_n; ++d) {
                            if (dk_deps[d] < idx) {
                                lp_pv_bits_set(bits, dk_deps[d]);
                            }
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
            if (lp_pv_bits_test(bits, k) != 0) {
                continue;
            }
            lp_pv_unpack_step(steps_raw + (size_t)k * LP_STEP_BYTES, &si);
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                if ((uint64_t)si.access_offset + ai >= (uint64_t)access_count) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                lp_pv_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    if ((uint64_t)sj.access_offset + aj >= (uint64_t)access_count) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                    lp_pv_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    if (lp_pv_access_conflict(&a, &b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    (void)buffers_raw;
    (void)buffer_count;
    return LITENPU_OK;
}

static int lp_pv_validate_tile_loop_raw(
    const lp_step_t *step,
    const uint8_t   *stage_raw,
    uint32_t         total_stages,
    const uint8_t   *access_raw,
    uint32_t         total_access,
    const uint8_t   *buffers_raw,
    uint32_t         buffer_count,
    int              have_buffers)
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

    if (tile_count == 0u && pipe_depth == 0u && nstages == 0u) {
        return LITENPU_OK;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->tile_loop.reserved0 != 0u || step->tile_loop.reserved1 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (tile_count < 1u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > (uint32_t)LP_MAX_PIPE_DEPTH) {
        return LITENPU_ERR_BAD_PLAN;
    }
    /*
     * An active COMPUTE_HW tile_loop requires at least one stage and a TILE
     * lag-0 stage binding tile i to template/descriptor i. Non-TILE stages
     * remain future/simulator-only schema constructs.
     */
    if (nstages == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (nstages > (uint32_t)LP_MAX_TILE_STAGES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)stage_offset + (uint64_t)nstages > (uint64_t)total_stages) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < (uint32_t)((LP_MAX_BUFFERS + 31u) / 32u); ++i) {
        written[i] = 0u;
    }
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t st;
        uint32_t        lag;
        uint32_t        a;
        lp_pv_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES, &st);
        lag = (uint32_t)st.lag;
        if (st.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st.reserved0 != 0u || st.reserved1 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (have_prev != 0 && lag < prev_lag) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (pipe_depth == 0u && lag != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (lag > pipe_depth) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (st.engine_id == (uint8_t)LP_ENGINE_ID_TILE && lag == 0u) {
            has_tile_lag0 = 1;
        }
        prev_lag = lag;
        have_prev = 1;
        if (st.access_count > (uint32_t)LP_MAX_STAGE_ACCESS) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)st.access_offset + (uint64_t)st.access_count >
            (uint64_t)total_access) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (a = 0u; a < st.access_count; ++a) {
            lp_access_t acc;
            lp_pv_unpack_access(access_raw +
                (size_t)(st.access_offset + a) * LP_ACCESS_BYTES, &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (acc.reserved != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((acc.flags & (uint8_t)LP_ACCESS_FLAGS_RESERVED_MASK) != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (have_buffers != 0) {
                uint64_t end;
                uint32_t copies;
                uint32_t copy_index;
                if ((uint32_t)acc.buffer_slot >= buffer_count) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                copies = (uint32_t)buffers_raw[
                    (size_t)acc.buffer_slot * LP_BUFFER_SLOT_BYTES +
                    LP_BUFFER_SLOT_OFFSET_COPIES];
                copy_index = ((uint32_t)acc.flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
                             LP_ACCESS_FLAG_COPY_INDEX_MASK;
                if (copies < 1u || copy_index >= copies) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                end = (uint64_t)acc.byte_offset + (uint64_t)acc.byte_len;
                if (end > lp_pv_rd64(buffers_raw +
                                     (size_t)acc.buffer_slot * LP_BUFFER_SLOT_BYTES +
                                     LP_BUFFER_SLOT_OFFSET_SIZE)) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
            if (acc.mode == (uint8_t)LP_ACCESS_WRITE ||
                acc.mode == (uint8_t)LP_ACCESS_RW) {
                if ((uint32_t)acc.buffer_slot < (uint32_t)LP_MAX_BUFFERS) {
                    lp_pv_bits_set(written, (uint32_t)acc.buffer_slot);
                }
            }
        }
    }
    if (has_tile_lag0 == 0) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (pipe_depth > 0u && have_buffers != 0) {
        uint32_t slot;
        for (slot = 0u; slot < buffer_count && slot < (uint32_t)LP_MAX_BUFFERS; ++slot) {
            if (lp_pv_bits_test(written, slot) != 0) {
                const uint8_t *bp = buffers_raw +
                    (size_t)slot * LP_BUFFER_SLOT_BYTES;
                uint32_t copies = (uint32_t)bp[LP_BUFFER_SLOT_OFFSET_COPIES];
                if (copies < pipe_depth) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
    }
    /* Conservative deterministic stage-to-stage resource/access hazard rules. */
    for (i = 0u; i < nstages; ++i) {
        lp_tile_stage_t si;
        uint32_t        lag_i;
        uint32_t        j;
        lp_pv_unpack_stage(stage_raw + (size_t)(stage_offset + i) * LP_TILE_STAGE_BYTES, &si);
        lag_i = (uint32_t)si.lag;
        for (j = i + 1u; j < nstages; ++j) {
            lp_tile_stage_t sj;
            uint32_t        lag_j;
            uint32_t        ai;
            uint32_t        aj;
            lp_pv_unpack_stage(stage_raw + (size_t)(stage_offset + j) * LP_TILE_STAGE_BYTES, &sj);
            lag_j = (uint32_t)sj.lag;
            if (lp_pv_stage_windows_overlap(lag_i, lag_j, tile_count) == 0) {
                continue;
            }
            if (si.engine_id == sj.engine_id) {
                return LITENPU_ERR_BAD_PLAN;
            }
            for (ai = 0u; ai < si.access_count; ++ai) {
                lp_access_t a;
                uint32_t    copy_a;
                lp_pv_unpack_access(access_raw +
                    (size_t)(si.access_offset + ai) * LP_ACCESS_BYTES, &a);
                copy_a = ((uint32_t)a.flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
                         LP_ACCESS_FLAG_COPY_INDEX_MASK;
                for (aj = 0u; aj < sj.access_count; ++aj) {
                    lp_access_t b;
                    uint32_t    copy_b;
                    lp_pv_unpack_access(access_raw +
                        (size_t)(sj.access_offset + aj) * LP_ACCESS_BYTES, &b);
                    copy_b = ((uint32_t)b.flags >> LP_ACCESS_FLAG_COPY_INDEX_SHIFT) &
                             LP_ACCESS_FLAG_COPY_INDEX_MASK;
                    if (copy_a != copy_b) {
                        continue;
                    }
                    if (lp_pv_access_conflict(&a, &b, NULL, NULL) != 0) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_utf8(const uint8_t *s, uint32_t len)
{
    uint32_t i = 0u;
    while (i < len) {
        uint8_t b = s[i];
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

static int lp_pv_validate_source_op(uint32_t value, uint32_t source_op_count)
{
    if (value == (uint32_t)LP_SOURCE_OP_INDEX_NONE) {
        return LITENPU_OK;
    }
    if (value > (uint32_t)LP_MAX_SOURCE_OPS) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (source_op_count > 0u && value >= source_op_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

static int lp_pv_validate_name_ref(uint32_t value, uint32_t name_count)
{
    if (value == (uint32_t)LP_NAME_REF_NONE) {
        return LITENPU_OK;
    }
    if (value >= name_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

static int lp_pv_validate_relocs_raw(
    const uint8_t *relocs_raw,
    uint32_t       reloc_count,
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       buffer_count,
    const uint8_t *templates_raw,
    uint32_t       templates_size)
{
    uint32_t i;
    uint32_t j;
    int      any_template = 0;

    for (i = 0u; i < step_count; ++i) {
        lp_step_t s;
        lp_pv_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &s);
        if (s.template_size > 0u) {
            any_template = 1;
            break;
        }
    }
    if (any_template == 0 && reloc_count > 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    {
    int32_t  owner_hint = -1;
    uint64_t hint_lo = 0ULL;
    uint64_t hint_hi = 0ULL;
    for (i = 0u; i < reloc_count; ++i) {
        const uint8_t *p = relocs_raw + (size_t)i * LP_RELOC_BYTES;
        lp_reloc_t     rel;
        uint32_t       start;
        uint32_t       slot;
        uint8_t        width;
        uint8_t        kind;
        uint16_t       flags;
        uint32_t       nbytes;
        uint64_t       end;
        int            owned = 0;
        int            trc;
        if (p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
            p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        start = lp_pv_rd32(p + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
        slot  = (uint32_t)lp_pv_rd16(p + LP_RELOC_OFFSET_BO_SLOT);
        width = p[LP_RELOC_OFFSET_WIDTH];
        kind  = p[LP_RELOC_OFFSET_KIND];
        flags = lp_pv_rd16(p + LP_RELOC_OFFSET_FLAGS);
        if (width != (uint8_t)LP_RELOC_WIDTH_32 &&
            width != (uint8_t)LP_RELOC_WIDTH_64) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (kind != (uint8_t)LP_RELOC_KIND_ABS_BASE &&
            kind != (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (flags != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (slot >= buffer_count) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        nbytes = (uint32_t)width / 8u;
        end = (uint64_t)start + (uint64_t)nbytes;
        if (end > (uint64_t)templates_size) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        rel.template_byte_offset = start;
        rel.bo_slot = (uint16_t)slot;
        rel.bo_byte_offset = lp_pv_rd32(p + LP_RELOC_OFFSET_BO_BYTE_OFFSET);
        rel.width = width;
        rel.kind = kind;
        rel.flags = flags;
        if (owner_hint >= 0 && hint_hi > hint_lo &&
            hint_lo <= (uint64_t)start && end <= hint_hi) {
            owned = 1;
        }
        if (owned == 0) {
            for (j = 0u; j < step_count; ++j) {
                lp_step_t s;
                lp_pv_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s);
                if (s.template_size > 0u) {
                    uint64_t lo = (uint64_t)s.template_offset;
                    uint64_t hi = lo + (uint64_t)s.template_size;
                    if (lo <= (uint64_t)start && end <= hi) {
                        owned = 1;
                        owner_hint = (int32_t)j;
                        hint_lo = lo;
                        hint_hi = hi;
                        break;
                    }
                }
            }
        }
        if (owned == 0) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (templates_raw == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        trc = lp_pv_reloc_validate_template_target(&rel, templates_raw, templates_size);
        if (trc != LITENPU_OK) {
            return trc;
        }
    }
    /*
     * Duplicate/overlap validation in O(reloc_count): valid relocation targets
     * are one of six 4-byte descriptor field zones; width64 OP_SET_BASE spans
     * the first two zones (in_base+weight_base). Check one zone at a time with
     * a single 512-byte template bitset so the freestanding stack footprint
     * stays bounded (previously 6 x 128 uint32_t = 3,072 bytes).
     */
    {
        uint32_t template_count = templates_size / (uint32_t)LP_HWD_BYTES;
        uint32_t zone_words = (template_count + 31u) / 32u;
        uint32_t zone_bits[(LP_MAX_TEMPLATES + 31u) / 32u];
        uint32_t z;
        if (template_count > (uint32_t)LP_MAX_TEMPLATES) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        for (z = 0u; z < 6u; ++z) {
            uint32_t w;
            for (w = 0u; w < zone_words; ++w) {
                zone_bits[w] = 0u;
            }
            for (i = 0u; i < reloc_count; ++i) {
                const uint8_t *pi = relocs_raw + (size_t)i * LP_RELOC_BYTES;
                uint32_t start = lp_pv_rd32(pi + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint8_t  width = pi[LP_RELOC_OFFSET_WIDTH];
                uint32_t desc_index = start / (uint32_t)LP_HWD_BYTES;
                uint32_t intra = start % (uint32_t)LP_HWD_BYTES;
                uint32_t mask;
                uint32_t bit;
                if (desc_index >= template_count) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                if (width == (uint8_t)LP_RELOC_WIDTH_32) {
                    uint32_t zone;
                    if (intra == LP_HWD_FIELD_IN_BASE_OFFSET) {
                        zone = 0u;
                    } else if (intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
                        zone = 1u;
                    } else if (intra == LP_HWD_FIELD_EPI_BASE_OFFSET) {
                        zone = 2u;
                    } else if (intra == LP_HWD_FIELD_OUT_BASE_OFFSET) {
                        zone = 3u;
                    } else if (intra == LP_HWD_FIELD_IN2_BASE_OFFSET) {
                        zone = 4u;
                    } else if (intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
                        zone = 5u;
                    } else {
                        return LITENPU_ERR_BAD_PACKAGE;
                    }
                    mask = (uint32_t)1u << zone;
                } else {
                    mask = 0x3u; /* in_base [4,8) + weight_base [8,12) */
                }
                if ((mask & ((uint32_t)1u << z)) == 0u) {
                    continue;
                }
                w = desc_index >> 5;
                bit = (uint32_t)1u << (desc_index & 31u);
                if ((zone_bits[w] & bit) != 0u) {
                    return LITENPU_ERR_BAD_PACKAGE;
                }
                zone_bits[w] |= bit;
            }
        }
    }
    }
    return LITENPU_OK;
}

static const uint8_t *lp_pv_section_payload(
    const uint8_t          *pkg,
    const lp_pv_section_t  *sections,
    uint32_t                section_count,
    uint16_t                section_id,
    uint32_t               *size_out)
{
    uint32_t i;
    for (i = 0u; i < section_count; ++i) {
        if (sections[i].section_id == section_id) {
            if (size_out != NULL) {
                *size_out = sections[i].size;
            }
            return pkg + sections[i].offset;
        }
    }
    if (size_out != NULL) {
        *size_out = 0u;
    }
    return NULL;
}

static uint64_t lp_pv_buffer_size(
    const uint8_t *buffers_raw,
    uint32_t       slot)
{
    return lp_pv_rd64(buffers_raw +
                      (size_t)slot * LP_BUFFER_SLOT_BYTES +
                      LP_BUFFER_SLOT_OFFSET_SIZE);
}

static uint8_t lp_pv_buffer_copies(
    const uint8_t *buffers_raw,
    uint32_t       slot)
{
    return buffers_raw[(size_t)slot * LP_BUFFER_SLOT_BYTES +
                       LP_BUFFER_SLOT_OFFSET_COPIES];
}

/* Full v6 Package Validation ------------------------------------------------------------------- */

static int lp_pv_validate_v6_package_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx)
{
    const uint8_t  *pkg = (const uint8_t *)pkg_data;
    const lp_hw_geometry_t *expected_hw_geometry;
    uint32_t        available_features;
    lp_pv_section_t sections[LP_MAX_SECTIONS];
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
    const uint8_t  *tensors_raw;
    uint32_t        tensors_size;
    const uint8_t  *steps_raw;
    uint32_t        steps_size;
    const uint8_t  *buffers_raw;
    uint32_t        buffers_size;
    const uint8_t  *templates_raw;
    uint32_t        templates_size;
    const uint8_t  *relocs_raw;
    uint32_t        relocs_size;
    const uint8_t  *names_raw;
    uint32_t        names_size;
    const uint8_t  *constants_raw;
    uint32_t        constants_size;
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
    int             rc;

    if (pkg == NULL || ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((ctx->flags & ~(uint32_t)LP_PLAN_VALIDATION_FLAGS_KNOWN) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    expected_hw_geometry = ((ctx->flags & LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH) != 0u)
                               ? NULL
                               : &ctx->hw_geometry;
    available_features = ctx->available_features;
    if (pkg_bytes < 8u) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_MAGIC) != LP_PKG_V6_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_ABI_VERSION) != LP_PKG_V6_ABI_VERSION) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (pkg_bytes < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    header_size = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE);
    total_size  = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE);
    section_count = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT);
    required_features = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES);
    dir_offset  = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET);
    entry_size  = lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_DIRECTORY_ENTRY_SIZE);
    if (header_size != (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (dir_offset != (uint32_t)LP_PKG_V6_DIRECTORY_OFFSET) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (entry_size != (uint32_t)LP_SECTION_ENTRY_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_FLAGS) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = 0u; i < 12u; ++i) {
        if (lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_RESERVED + i * 4u) != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    {
        const uint8_t *gp = pkg + LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY;
        geom.tile_m             = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_TILE_M);
        geom.tile_n             = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_TILE_N);
        geom.tile_k             = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_TILE_K);
        geom.simd_k             = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_SIMD_K);
        geom.lanes_n            = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_LANES_N);
        geom.dma_bus_width      = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH);
        geom.onchip_arena_bytes = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES);
        geom.reserved           = lp_pv_rd32(gp + LP_HW_GEOMETRY_OFFSET_RESERVED);
        geom.hash               = lp_pv_rd64(gp + LP_HW_GEOMETRY_OFFSET_HASH);
    }
    if (geom.reserved != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (section_count > LP_MAX_SECTIONS) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (total_size < (uint32_t)LP_PKG_V6_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (pkg_bytes < total_size) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (pkg_bytes != total_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    dir_end = (uint64_t)dir_offset +
              (uint64_t)section_count * (uint64_t)entry_size;
    if (dir_end > (uint64_t)total_size) {
        return LITENPU_ERR_BOUNDS;
    }
    for (i = 0u; i < section_count; ++i) {
        const uint8_t *ep = pkg + dir_offset + (size_t)i * entry_size;
        lp_pv_section_t *e = &sections[i];
        uint32_t align;
        uint64_t end;
        e->section_id = lp_pv_rd16(ep + LP_SECTION_ENTRY_OFFSET_SECTION_ID);
        e->flags      = lp_pv_rd16(ep + LP_SECTION_ENTRY_OFFSET_FLAGS);
        e->offset     = lp_pv_rd32(ep + LP_SECTION_ENTRY_OFFSET_OFFSET);
        e->size       = lp_pv_rd32(ep + LP_SECTION_ENTRY_OFFSET_SIZE);
        e->alignment  = lp_pv_rd32(ep + LP_SECTION_ENTRY_OFFSET_ALIGNMENT);
        e->crc32      = lp_pv_rd32(ep + LP_SECTION_ENTRY_OFFSET_CRC32);
        e->reserved   = lp_pv_rd32(ep + LP_SECTION_ENTRY_OFFSET_RESERVED);
        e->hash       = lp_pv_rd64(ep + LP_SECTION_ENTRY_OFFSET_HASH);
        if (e->reserved != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if ((e->flags & (uint16_t)~LP_SECTION_FLAGS_MASK) != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        align = e->alignment;
        if (align == 0u || (align & (align - 1u)) != 0u ||
            align > (uint32_t)LP_PKG_ALIGNMENT) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if ((uint64_t)e->offset < dir_end) {
            return LITENPU_ERR_BOUNDS;
        }
        if ((e->offset % align) != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        end = (uint64_t)e->offset + (uint64_t)e->size;
        if (end > (uint64_t)total_size) {
            return LITENPU_ERR_BOUNDS;
        }
        if (e->section_id < LP_SECTION_ID_EXEC_PLAN ||
            e->section_id > LP_SECTION_ID_CONSTANTS) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (e->section_id == LP_SECTION_ID_EXEC_PLAN) {
            exec_plan_count += 1;
        }
    }
    if (exec_plan_count != 1) {
        return LITENPU_ERR_PLAN_COUNT;
    }
    for (i = 0u; i < section_count; ++i) {
        uint32_t bit = (uint32_t)1u << (sections[i].section_id - 1u);
        if ((seen_mask & bit) != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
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
            return LITENPU_ERR_BAD_PACKAGE;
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
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    {
        /*
         * Single pass over the payload: update the payload CRC (which also
         * covers directory/padding gaps) and, while inside each section,
         * simultaneously compute that section's CRC32 and FNV-1a64 hash.
         * Error precedence (payload CRC first, then per-section CRC in
         * directory order, then per-section hash) is identical to the
         * multi-pass form.
         */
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
                return LITENPU_ERR_BAD_PACKAGE;
            }
            for (k = cursor; k < s_off; ++k) {
                pcrc = (pcrc >> 8) ^
                       lp_pv_crc32_table[(pcrc ^ (uint32_t)pkg[k]) & 0xFFu];
            }
            for (k = 0u; k < s_len; ++k) {
                uint8_t byte = pkg[s_off + k];
                pcrc = (pcrc >> 8) ^
                       lp_pv_crc32_table[(pcrc ^ (uint32_t)byte) & 0xFFu];
                scrc = (scrc >> 8) ^
                       lp_pv_crc32_table[(scrc ^ (uint32_t)byte) & 0xFFu];
                sh ^= (uint64_t)byte;
                sh *= prime;
            }
            sec_crc[si] = ~scrc;
            sec_hash[si] = sh;
            cursor = s_off + s_len;
        }
        for (; cursor < payload_end; ++cursor) {
            pcrc = (pcrc >> 8) ^
                   lp_pv_crc32_table[(pcrc ^ (uint32_t)pkg[cursor]) & 0xFFu];
        }
        payload_crc = (total_size > header_size) ? (uint64_t)(~pcrc) : 0ULL;
        if ((uint32_t)payload_crc !=
            lp_pv_rd32(pkg + LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)) {
            return LITENPU_ERR_CRC_MISMATCH;
        }
        for (i = 0u; i < section_count; ++i) {
            if (sec_crc[i] != sections[i].crc32) {
                return LITENPU_ERR_CRC_MISMATCH;
            }
            if (sec_hash[i] != sections[i].hash) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    if (geom.hash != lp_hw_geometry_compute_hash(&geom)) {
        return LITENPU_ERR_BAD_PACKAGE;
    }

    exec_payload = lp_pv_section_payload(pkg, sections, section_count,
                                         LP_SECTION_ID_EXEC_PLAN, &exec_size);
    if (exec_payload == NULL || exec_size != (uint32_t)LP_PLAN_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    lp_pv_unpack_plan_header(exec_payload, &ph);
    if (ph.schema_version != (uint32_t)LP_PLAN_SCHEMA_VERSION) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (ph.flags != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (ph.tensor_section_id != LP_SECTION_ID_TENSORS ||
        ph.step_section_id != LP_SECTION_ID_STEPS ||
        ph.buffer_section_id != LP_SECTION_ID_BUFFERS ||
        ph.template_section_id != LP_SECTION_ID_TEMPLATES ||
        ph.reloc_section_id != LP_SECTION_ID_RELOCS ||
        ph.name_section_id != LP_SECTION_ID_NAMES ||
        ph.constant_section_id != LP_SECTION_ID_CONSTANTS ||
        ph.exec_plan_section_id != LP_SECTION_ID_EXEC_PLAN) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (ph.tensor_count > LP_MAX_TENSORS ||
        ph.step_count > LP_MAX_STEPS ||
        ph.buffer_count > LP_MAX_BUFFERS ||
        ph.template_count > LP_MAX_TEMPLATES ||
        ph.reloc_count > LP_MAX_RELOCS ||
        ph.name_count > LP_MAX_NAME_COUNT ||
        ph.waits_count > LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP ||
        ph.access_count > LP_MAX_STEPS * (LP_MAX_ACCESS_PER_STEP +
                                          LP_MAX_TILE_STAGES * LP_MAX_STAGE_ACCESS) ||
        ph.stage_count > LP_MAX_STEPS * LP_MAX_TILE_STAGES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    tensors_raw = lp_pv_section_payload(pkg, sections, section_count,
                                        LP_SECTION_ID_TENSORS, &tensors_size);
    steps_raw = lp_pv_section_payload(pkg, sections, section_count,
                                      LP_SECTION_ID_STEPS, &steps_size);
    buffers_raw = lp_pv_section_payload(pkg, sections, section_count,
                                        LP_SECTION_ID_BUFFERS, &buffers_size);
    templates_raw = lp_pv_section_payload(pkg, sections, section_count,
                                          LP_SECTION_ID_TEMPLATES, &templates_size);
    relocs_raw = lp_pv_section_payload(pkg, sections, section_count,
                                       LP_SECTION_ID_RELOCS, &relocs_size);
    names_raw = lp_pv_section_payload(pkg, sections, section_count,
                                      LP_SECTION_ID_NAMES, &names_size);
    constants_raw = lp_pv_section_payload(pkg, sections, section_count,
                                          LP_SECTION_ID_CONSTANTS, &constants_size);
    if (templates_size > LP_MAX_TEMPLATES_BYTES ||
        constants_size > LP_MAX_CONSTANTS_BYTES ||
        names_size > LP_MAX_NAMES_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    tensor_count = ph.tensor_count;
    step_count   = ph.step_count;
    buffer_count = ph.buffer_count;
    reloc_count  = ph.reloc_count;
    name_count   = ph.name_count;
    waits_count  = ph.waits_count;
    access_count = ph.access_count;
    stage_count  = ph.stage_count;
    if ((uint64_t)tensor_count * LP_TENSOR_DESC_BYTES != (uint64_t)tensors_size ||
        (uint64_t)buffer_count * LP_BUFFER_SLOT_BYTES != (uint64_t)buffers_size ||
        (uint64_t)reloc_count * LP_RELOC_BYTES != (uint64_t)relocs_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    waits_off = (uint64_t)step_count * LP_STEP_BYTES;
    access_off = waits_off + (uint64_t)waits_count * 4ULL;
    stage_off = access_off + (uint64_t)access_count * LP_ACCESS_BYTES;
    expected_steps_size = stage_off + (uint64_t)stage_count * LP_TILE_STAGE_BYTES;
    if (expected_steps_size != (uint64_t)steps_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (ph.constant_bytes != (uint64_t)constants_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (ph.num_io > LP_MAX_IO) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)ph.num_inputs + (uint64_t)ph.num_outputs > LP_MAX_IO) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (ph.source_op_count > (uint32_t)LP_MAX_SOURCE_OPS + 1u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (ph.reserved != 0ULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    source_op_count = ph.source_op_count;
    if (tensors_raw == NULL || steps_raw == NULL || buffers_raw == NULL ||
        templates_raw == NULL || relocs_raw == NULL || constants_raw == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }

    /* Names section parse (optional/empty allowed). */
    {
        uint32_t off = 0u;
        for (i = 0u; i < name_count; ++i) {
            uint32_t length;
            if (names_raw == NULL || off > names_size ||
                names_size - off < 4u) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            length = lp_pv_rd32(names_raw + off);
            off += 4u;
            if (length > (uint32_t)LP_MAX_NAME_BYTES) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            if (length > names_size - off) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            if (lp_pv_validate_utf8(names_raw + off, length) == 0) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            off += length;
        }
        if (names_raw == NULL) {
            if (name_count != 0u) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        } else if (off != names_size) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }

    /* Buffers validation. */
    for (i = 0u; i < buffer_count; ++i) {
        const uint8_t *bp = buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES;
        uint16_t slot = lp_pv_rd16(bp + LP_BUFFER_SLOT_OFFSET_SLOT);
        uint16_t bflags = lp_pv_rd16(bp + LP_BUFFER_SLOT_OFFSET_FLAGS);
        uint8_t copies = bp[LP_BUFFER_SLOT_OFFSET_COPIES];
        uint8_t owner = bp[LP_BUFFER_SLOT_OFFSET_OWNER_CLASS];
        uint16_t res0 = lp_pv_rd16(bp + LP_BUFFER_SLOT_OFFSET_RESERVED0);
        uint32_t align = lp_pv_rd32(bp + LP_BUFFER_SLOT_OFFSET_ALIGNMENT);
        uint32_t res1 = lp_pv_rd32(bp + LP_BUFFER_SLOT_OFFSET_RESERVED1);
        if (bflags != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint32_t)slot != i) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (copies < 1u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (owner > (uint8_t)LP_BUF_OWNER_SCRATCH) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (align != 0u && (align & (align - 1u)) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (res0 != 0u || res1 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }

    /* Tensors validation. */
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        uint8_t ndim = tp[LP_TENSOR_DESC_OFFSET_NDIM];
        uint8_t dtype = tp[LP_TENSOR_DESC_OFFSET_DTYPE];
        uint8_t layout = tp[LP_TENSOR_DESC_OFFSET_LAYOUT_KIND];
        uint8_t span_count = tp[LP_TENSOR_DESC_OFFSET_SPAN_COUNT];
        uint32_t t_flags = lp_pv_rd32(tp + LP_TENSOR_DESC_OFFSET_FLAGS);
        const uint8_t *qp = tp + LP_TENSOR_DESC_OFFSET_QUANT;
        uint8_t  q_mode = qp[LP_QUANT_DESC_OFFSET_MODE];
        uint8_t  q_flags = qp[LP_QUANT_DESC_OFFSET_FLAGS];
        uint16_t q_res0 = lp_pv_rd16(qp + LP_QUANT_DESC_OFFSET_RESERVED0);
        int32_t  zero_point = (int32_t)lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_ZERO_POINT);
        uint32_t scale_ref = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_REF);
        uint32_t scale_count = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_SCALE_COUNT);
        uint32_t channel_offset = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_CHANNEL_OFFSET);
        uint32_t group_size = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SIZE);
        uint32_t group_ref = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_GROUP_SCALE_REF);
        uint32_t zp_ref = lp_pv_rd32(qp + LP_QUANT_DESC_OFFSET_ZP_REF);
        uint32_t source_op = (uint32_t)lp_pv_rd16(tp + LP_TENSOR_DESC_OFFSET_SOURCE_OP_INDEX);
        uint32_t name_ref = (uint32_t)lp_pv_rd16(tp + LP_TENSOR_DESC_OFFSET_NAME_REF);
        uint32_t s;
        if (ndim > LP_MAX_DIMS) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (t_flags != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (layout > (uint8_t)LP_LAYOUT_ONCHIP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (dtype < (uint8_t)LITENPU_DTYPE_INT8 ||
            dtype > (uint8_t)LITENPU_DTYPE_FP32) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (span_count > LP_MAX_SPANS) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (s = 0u; s < (uint32_t)span_count; ++s) {
            const uint8_t *sp = tp + LP_TENSOR_DESC_OFFSET_SPANS +
                                (size_t)s * LP_MEMORY_SPAN_BYTES;
            uint32_t slot = (uint32_t)lp_pv_rd16(sp + LP_MEMORY_SPAN_OFFSET_BUFFER_SLOT);
            uint16_t sflags = lp_pv_rd16(sp + LP_MEMORY_SPAN_OFFSET_FLAGS);
            uint32_t off = lp_pv_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET);
            uint32_t len = lp_pv_rd32(sp + LP_MEMORY_SPAN_OFFSET_BYTE_LEN);
            uint32_t res = lp_pv_rd32(sp + LP_MEMORY_SPAN_OFFSET_RESERVED);
            if (sflags != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (res != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (slot >= buffer_count) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((uint64_t)off + (uint64_t)len > lp_pv_buffer_size(buffers_raw, slot)) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((uint64_t)lp_pv_rd32(tp + LP_TENSOR_DESC_OFFSET_OFFSET_BYTES) >
                lp_pv_buffer_size(buffers_raw, slot)) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        if (layout == (uint8_t)LP_LAYOUT_ONCHIP && span_count == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (q_flags != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (q_res0 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (q_mode > (uint8_t)LP_QUANT_GROUP_SYM) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (group_size != 0u && !(group_size == 16u || group_size == 32u ||
                                  group_size == 64u || group_size == 128u)) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (q_mode == (uint8_t)LP_QUANT_NONE) {
            if (scale_ref != 0u || scale_count != 0u || group_size != 0u ||
                group_ref != 0u || zp_ref != 0u || zero_point != 0) {
                return LITENPU_ERR_BAD_PLAN;
            }
        } else {
            if (dtype == (uint8_t)LITENPU_DTYPE_FP16 ||
                dtype == (uint8_t)LITENPU_DTYPE_BF16 ||
                dtype == (uint8_t)LITENPU_DTYPE_FP32) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (scale_count == 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((uint64_t)scale_ref + 4ULL * (uint64_t)scale_count >
                (uint64_t)constants_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (q_mode == (uint8_t)LP_QUANT_GROUP_SYM) {
                if (group_size == 0u) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (dtype != (uint8_t)LITENPU_DTYPE_INT4 &&
                    dtype != (uint8_t)LITENPU_DTYPE_UINT4) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if ((uint64_t)group_ref + 4ULL > (uint64_t)constants_size) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            } else {
                if (group_size != 0u || group_ref != 0u) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if ((q_mode == (uint8_t)LP_QUANT_PER_TENSOR_AFFINE ||
                     q_mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM) &&
                    scale_count != 1u) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (q_mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM &&
                    ndim >= 1u && ndim <= (uint8_t)LP_MAX_DIMS) {
                    uint32_t dim0 = lp_pv_rd32(tp + LP_TENSOR_DESC_OFFSET_DIMS);
                    if (dim0 > 0u &&
                        (channel_offset > dim0 ||
                         scale_count > dim0 - channel_offset)) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
                if ((q_mode == (uint8_t)LP_QUANT_PER_TENSOR_SYM ||
                     q_mode == (uint8_t)LP_QUANT_PER_CHANNEL_SYM) &&
                    zero_point != 0) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
            if (zp_ref >= constants_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (q_mode != (uint8_t)LP_QUANT_GROUP_SYM &&
                (uint64_t)zp_ref + (uint64_t)scale_count >
                    (uint64_t)constants_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (dtype == (uint8_t)LITENPU_DTYPE_INT8) {
                if (zero_point < -128 || zero_point > 127) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            } else if (dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
                if (zero_point < 0 || zero_point > 255) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            } else if (dtype == (uint8_t)LITENPU_DTYPE_INT4) {
                if (zero_point < -8 || zero_point > 7) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            } else if (dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
                if (zero_point < 0 || zero_point > 15) {
                    return LITENPU_ERR_BAD_PLAN;
                }
            }
        }
        rc = lp_pv_validate_source_op(source_op, source_op_count);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_pv_validate_name_ref(name_ref, name_count);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    /* Steps validation. */
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint32_t  a;
        lp_pv_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.kind > (uint8_t)LP_STEP_SYNC_RANGE) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.engine_id > (uint8_t)LP_ENGINE_SYNC) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            (step.template_size != 0u || step.template_offset != 0u)) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW &&
            step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((step.flags & LP_STEP_FLAGS_RESERVED_MASK) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.reserved != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        rc = lp_pv_validate_source_op(step.source_op_index, source_op_count);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_pv_validate_name_ref(step.name_ref, name_count);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step.waits_count > (uint32_t)LP_MAX_WAITS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.access_count > (uint32_t)LP_MAX_ACCESS_PER_STEP) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((uint64_t)step.waits_offset + (uint64_t)step.waits_count > (uint64_t)waits_count ||
            (uint64_t)step.access_offset + (uint64_t)step.access_count > (uint64_t)access_count ||
            (uint64_t)step.tile_loop.stage_offset +
                (uint64_t)step.tile_loop.stage_count > (uint64_t)stage_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (a = 0u; a < step.access_count; ++a) {
            lp_access_t acc;
            lp_pv_unpack_access(steps_raw + access_off +
                                ((size_t)(step.access_offset + a) * LP_ACCESS_BYTES), &acc);
            if (acc.mode > (uint8_t)LP_ACCESS_RW) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (acc.reserved != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (acc.flags != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((uint32_t)acc.buffer_slot >= buffer_count) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((uint64_t)acc.byte_offset + (uint64_t)acc.byte_len >
                lp_pv_buffer_size(buffers_raw, (uint32_t)acc.buffer_slot)) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        if (step.payload_size > 0u) {
            if ((uint64_t)step.payload_offset + (uint64_t)step.payload_size >
                (uint64_t)constants_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
        } else if (step.payload_offset > constants_size) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            const uint8_t *cp;
            uint32_t params_off;
            uint32_t params_size;
            uint16_t input_ref;
            uint16_t input2_ref;
            uint16_t weight_ref;
            uint16_t output_ref;
            uint16_t epi_ref;
            uint16_t lut_ref;
            if (step.payload_size != (uint32_t)LP_COMPUTE_PAYLOAD_BYTES) {
                return LITENPU_ERR_BAD_PLAN;
            }
            cp = constants_raw + step.payload_offset;
            input_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_INPUT_TENSOR);
            input2_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_INPUT2_TENSOR);
            weight_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_WEIGHT_TENSOR);
            output_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_OUTPUT_TENSOR);
            epi_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_EPILOGUE_TENSOR);
            lut_ref = lp_pv_rd16(cp + LP_COMPUTE_PAYLOAD_OFFSET_LUT_TENSOR);
            params_off = lp_pv_rd32(cp + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET);
            params_size = lp_pv_rd32(cp + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE);
            if ((input_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)input_ref >= tensor_count) ||
                (input2_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)input2_ref >= tensor_count) ||
                (weight_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)weight_ref >= tensor_count) ||
                (output_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)output_ref >= tensor_count) ||
                (epi_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)epi_ref >= tensor_count) ||
                (lut_ref != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
                 (uint32_t)lut_ref >= tensor_count)) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (params_size > 0u &&
                (uint64_t)params_off + (uint64_t)params_size >
                (uint64_t)constants_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (lp_pv_rd32(cp + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED0) != 0u ||
                lp_pv_rd32(cp + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED1) != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        if (step.template_size > LP_MAX_TEMPLATE_BYTES) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.template_size > 0u) {
            if ((uint64_t)step.template_offset + (uint64_t)step.template_size >
                (uint64_t)templates_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if ((step.template_offset % (uint32_t)LP_HWD_BYTES) != 0u ||
                (step.template_size % (uint32_t)LP_HWD_BYTES) != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
            {
                uint64_t lo_i = (uint64_t)step.template_offset;
                uint64_t hi_i = lo_i + (uint64_t)step.template_size;
                for (j = 0u; j < i; ++j) {
                    lp_step_t other;
                    uint64_t  lo_j;
                    uint64_t  hi_j;
                    lp_pv_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &other);
                    if (other.template_size == 0u) {
                        continue;
                    }
                    lo_j = (uint64_t)other.template_offset;
                    hi_j = lo_j + (uint64_t)other.template_size;
                    if (lo_i < hi_j && lo_j < hi_i) {
                        return LITENPU_ERR_BAD_PLAN;
                    }
                }
            }
        } else if (step.template_offset > templates_size) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (step.tile_loop.reserved0 != 0u || step.tile_loop.reserved1 != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        rc = lp_pv_validate_tile_loop_raw(
            &step,
            steps_raw + stage_off,
            stage_count,
            steps_raw + access_off,
            access_count,
            buffers_raw,
            buffer_count,
            1);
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
                return LITENPU_ERR_BAD_PLAN;
            }
            if (step.tile_loop.pipe_depth > 0u) {
                has_pipelined = 1;
            }
        }
    }
    if ((templates_size % (uint32_t)LP_HWD_BYTES) != 0u ||
        ph.template_count != templates_size / (uint32_t)LP_HWD_BYTES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_pv_validate_waits_raw(steps_raw, step_count,
                                  steps_raw + waits_off, waits_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_access_conflicts_raw(
        steps_raw, step_count,
        steps_raw + waits_off, waits_count,
        steps_raw + access_off, access_count,
        buffers_raw, buffer_count);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_pv_validate_relocs_raw(relocs_raw, reloc_count,
                                   steps_raw, step_count,
                                   buffer_count,
                                   templates_raw, templates_size);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0u; i < templates_size / (uint32_t)LP_HWD_BYTES; ++i) {
        const uint8_t *desc = templates_raw + (size_t)i * LP_HWD_BYTES;
        uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode > (uint32_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint32_t space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
            if (space_id > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    if ((ctx->flags & LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG) != 0u) {
        /*
         * Descriptor config evaluation depends only on the immutable 64-byte
         * descriptor and the fixed hardware validation context. Many plans emit
         * repeated byte-identical descriptors; evaluate each unique descriptor
         * once using a bounded stack hash table (fallback: evaluate all).
         */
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

            for (k = 0u; k < 16u; ++k) {
                h ^= lp_pv_rd32(desc + (size_t)k * 4u);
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
            desc_rc = lp_ld_eval_desc_full_ctx(desc, ctx, NULL, NULL);
            if (desc_rc != LITENPU_OK) {
                return desc_rc;
            }
            (void)inserted;
        }
    }
    if (has_pipelined != 0) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (expected_hw_geometry != NULL) {
        rc = lp_hw_geometry_validate(&geom, expected_hw_geometry);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if ((required_features & ~available_features) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    (void)lp_pv_buffer_copies;
    return LITENPU_OK;
}

int lp_ld_eval_desc_full_ctx(
    const uint8_t                      *desc,
    const lp_plan_validation_context_t *ctx,
    lp_hwd_eval_result_t               *res_out,
    int                                *eval_rc_out)
{
    uint32_t                words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t    in;
    lp_hwd_eval_result_t    local_res;
    lp_hwd_eval_result_t   *res = (res_out != NULL) ? res_out : &local_res;
    int                     rc;

    lp_hwd_desc_unpack(desc, words);
    in.tile_m       = ctx->hw_geometry.tile_m;
    in.tile_n       = ctx->hw_geometry.tile_n;
    in.tile_k       = ctx->hw_geometry.tile_k;
    in.simd_k       = ctx->hw_geometry.simd_k;
    in.lanes_n      = ctx->hw_geometry.lanes_n;
    in.dma_bytes    = ctx->hw_geometry.dma_bus_width / 8u;
    in.feature_mask = ctx->available_features;
    in.dtype_mask   = ctx->dtype_mask;
    in.onchip_bytes = ctx->onchip_bytes;
    rc = lp_hwd_eval_desc_ex(words, &in, res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
    if (eval_rc_out != NULL) {
        *eval_rc_out = rc;
    }
    return lp_ld_map_hwd_eval_failure(rc, res->required_features,
                                      ctx->available_features);
}

int lp_plan_validate_v6_package_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx)
{
    return lp_pv_validate_v6_package_ctx(pkg_data, pkg_bytes, ctx);
}

int lp_plan_validate_v6_package(
    const void             *pkg_data,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_hw_geometry,
    uint32_t                available_features)
{
    lp_plan_validation_context_t ctx;

    {
        uint8_t *p = (uint8_t *)&ctx;
        size_t   n;
        for (n = 0u; n < sizeof(ctx); ++n) {
            p[n] = 0u;
        }
    }
    ctx.available_features = available_features;
    if (expected_hw_geometry != NULL) {
        ctx.hw_geometry = *expected_hw_geometry;
    } else {
        ctx.flags |= LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
    }
    return lp_pv_validate_v6_package_ctx(pkg_data, pkg_bytes, &ctx);
}
