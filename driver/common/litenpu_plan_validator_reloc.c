/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 relocation validation/application, template target/zone,
 * owner-step, and raw relocation validation helpers
 * (`litenpu_plan_validator_reloc.c`).
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h` and `litenpu_hw_desc_contract_gen.h`
 * (source: `spec/plan_contract.json`).
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_hw_desc_contract_gen.h"

#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_validator_internal.h"
/* Relocation Validation and Application -------------------------------------------------------- */

static int lp_pv_reloc_validate_template_target(
    const lp_reloc_t *r,
    const uint8_t    *templates,
    uint32_t          templates_bytes)
{
    uint32_t words[LP_HWD_FIELD_COUNT];
    lp_reloc_binding_reloc_t hrel;
    lp_reloc_binding_target_t target;
    uint32_t nbytes;
    uint64_t start;
    uint64_t end;
    uint64_t desc_start;
    uint32_t intra;

    if (r == NULL || templates == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (lp_reloc_binding_width_bytes(r->width, &nbytes) != LP_RELOC_BINDING_OK) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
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
    lp_hwd_desc_unpack(templates + (size_t)desc_start, words);
    hrel.template_index = 0u;
    hrel.field_offset   = intra;
    hrel.offset         = 0ULL;
    hrel.width          = r->width;
    hrel.kind           = r->kind;
    hrel.space_id       = (uint8_t)LP_RELOC_BINDING_SPACE_ANY;
    hrel.flags          = 0u;
    hrel.reserved       = 0u;
    if (lp_reloc_binding_resolve_target(words, &hrel, 0u, &target) !=
        LP_RELOC_BINDING_OK) {
        return LITENPU_ERR_BAD_PACKAGE;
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
        if (lp_reloc_binding_validate_fields(r->width, r->kind,
                                             (uint32_t)r->flags, 0u) !=
            LP_RELOC_BINDING_OK) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if ((uint32_t)r->bo_slot >= buffer_slot_count) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (lp_reloc_binding_width_bytes(r->width, &nbytes) !=
            LP_RELOC_BINDING_OK) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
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
        uint32_t bytes_i = 0u;
        uint32_t bytes_j = 0u;
        uint64_t start_i = (uint64_t)relocs[i].template_byte_offset;
        if (lp_reloc_binding_width_bytes(relocs[i].width, &bytes_i) !=
            LP_RELOC_BINDING_OK) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        for (j = i + 1u; j < reloc_count; ++j) {
            uint64_t start_j = (uint64_t)relocs[j].template_byte_offset;
            if (lp_reloc_binding_width_bytes(relocs[j].width, &bytes_j) !=
                LP_RELOC_BINDING_OK) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
            if (lp_reloc_binding_ranges_overlap(start_i, bytes_i,
                                                start_j, bytes_j) != 0) {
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
        uint64_t          value = 0ULL;
        uint32_t          slot = (uint32_t)r->bo_slot;
        if (slot >= bo_base_count || bo_bases == NULL) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (lp_reloc_binding_resolve_value(
                r->width, r->kind, bo_bases[slot],
                (uint64_t)r->bo_byte_offset, 0, &value) !=
            LP_RELOC_BINDING_OK) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (lp_reloc_binding_store_template_value(
                template_copy, template_size, r->template_byte_offset,
                r->width, value) != LP_RELOC_BINDING_OK) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    return LITENPU_OK;
}

/* Raw Relocation Validation Helpers ------------------------------------------------------------ */

static int lp_pv_reloc_covers_zone(
    const uint8_t *reloc_raw,
    uint32_t       zone,
    uint32_t      *desc_out)
{
    uint64_t start = (uint64_t)lp_ldi_rd32(
        reloc_raw + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
    uint8_t width = reloc_raw[LP_RELOC_OFFSET_WIDTH];
    uint32_t desc_index = (uint32_t)(start / (uint64_t)LP_HWD_BYTES);
    uint32_t intra = (uint32_t)(start % (uint64_t)LP_HWD_BYTES);

    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        uint8_t index = 0u;
        if (lp_reloc_binding_reloc32_field_index(intra, &index) !=
                LP_RELOC_BINDING_OK ||
            (uint32_t)index != zone) {
            return 0;
        }
    } else if (width == (uint8_t)LP_RELOC_WIDTH_64) {
        if (zone > 1u) {
            return 0;
        }
    } else {
        return 0;
    }
    *desc_out = desc_index;
    return 1;
}

static uint32_t lp_pv_reloc_owner_step(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       start,
    uint64_t       end)
{
    uint32_t j;
    for (j = 0u; j < step_count; ++j) {
        lp_step_t s;
        lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s);
        if (s.template_size > 0u) {
            uint64_t lo = (uint64_t)s.template_offset;
            uint64_t hi = lo + (uint64_t)s.template_size;
            if (lo <= (uint64_t)start && end <= hi) {
                return j;
            }
        }
    }
    return LP_LOAD_INDEX_NONE;
}

int lp_pv_validate_relocs_raw(
    const uint8_t  *relocs_raw,
    uint32_t        reloc_count,
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    uint32_t        buffer_count,
    const uint8_t  *templates_raw,
    uint32_t        templates_size,
    uint32_t        steps_off,
    uint32_t        relocs_off,
    lp_load_diag_t *diag)
{
    uint32_t i;
    uint32_t j;
    int      any_template = 0;

    (void)steps_off;
    for (i = 0u; i < step_count; ++i) {
        lp_step_t s;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &s);
        if (s.template_size > 0u) {
            any_template = 1;
            break;
        }
    }
    if (any_template == 0 && reloc_count > 0u) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE, LP_SECTION_ID_RELOCS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE, relocs_off,
                           0u, reloc_count);
    }
    {
        int32_t  owner_hint = -1;
        uint32_t owner_hint_step = LP_LOAD_INDEX_NONE;
        uint64_t hint_lo = 0ULL;
        uint64_t hint_hi = 0ULL;
        for (i = 0u; i < reloc_count; ++i) {
            const uint8_t *p = relocs_raw + (size_t)i * LP_RELOC_BYTES;
            uint32_t       pos = relocs_off + i * LP_RELOC_BYTES;
            uint32_t       start;
            uint32_t       slot;
            uint8_t        width;
            uint8_t        kind;
            uint16_t       flags;
            uint32_t       nbytes;
            uint64_t       end;
            int            owned = 0;
            uint32_t       owner_step = LP_LOAD_INDEX_NONE;
            uint32_t       tile_index;
            uint64_t       desc_start;
            uint32_t       intra;
            uint32_t       w15;
            uint32_t       opcode;

            if (p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 2u] != 0u ||
                p[LP_RELOC_OFFSET_BO_BYTE_OFFSET - 1u] != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_BO_SLOT, 0u, 1u);
            }
            width = p[LP_RELOC_OFFSET_WIDTH];
            kind  = p[LP_RELOC_OFFSET_KIND];
            if (!lp_reloc_binding_width_valid(width)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_WIDTH,
                                   (uint64_t)LP_RELOC_WIDTH_32, width);
            }
            if (!lp_reloc_binding_kind_valid(kind)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_KIND,
                                   (uint64_t)LP_RELOC_KIND_ABS_BASE, kind);
            }
            flags = lp_ldi_rd16(p + LP_RELOC_OFFSET_FLAGS);
            if (!lp_reloc_binding_flags_valid((uint32_t)flags)) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_FLAGS, 0u, flags);
            }
            start = lp_ldi_rd32(p + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
            slot  = (uint32_t)lp_ldi_rd16(p + LP_RELOC_OFFSET_BO_SLOT);
            if (slot >= buffer_count) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_BO_SLOT,
                                   (uint64_t)buffer_count, slot);
            }
            if (lp_reloc_binding_width_bytes(width, &nbytes) !=
                LP_RELOC_BINDING_OK) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   pos + LP_RELOC_OFFSET_WIDTH,
                                   (uint64_t)LP_RELOC_WIDTH_32, width);
            }
            end = (uint64_t)start + (uint64_t)nbytes;
            if (end > (uint64_t)templates_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   templates_size, end);
            }
            if (owner_hint >= 0 && hint_hi > hint_lo &&
                hint_lo <= (uint64_t)start && end <= hint_hi) {
                owned = 1;
                owner_step = owner_hint_step;
            }
            if (owned == 0) {
                for (j = 0u; j < step_count; ++j) {
                    lp_step_t s;
                    lp_ldi_unpack_step(steps_raw + (size_t)j * LP_STEP_BYTES, &s);
                    if (s.template_size > 0u) {
                        uint64_t lo = (uint64_t)s.template_offset;
                        uint64_t hi = lo + (uint64_t)s.template_size;
                        if (lo <= (uint64_t)start && end <= hi) {
                            owned = 1;
                            owner_hint = (int32_t)j;
                            owner_hint_step = j;
                            owner_step = j;
                            hint_lo = lo;
                            hint_hi = hi;
                            break;
                        }
                    }
                }
            }
            if (owned == 0) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   0u, start);
            }
            if (templates_raw == NULL) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner_step,
                                   start / (uint32_t)LP_HWD_BYTES,
                                   pos, 0u, 0u);
            }
            tile_index = start / (uint32_t)LP_HWD_BYTES;
            desc_start = (uint64_t)tile_index * (uint64_t)LP_HWD_BYTES;
            if (end > desc_start + (uint64_t)LP_HWD_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner_step,
                                   tile_index,
                                   pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                   desc_start + LP_HWD_BYTES, end);
            }
            intra = (uint32_t)((uint64_t)start - desc_start);
            w15 = lp_hwd_load_le32(templates_raw + (size_t)desc_start +
                                   LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
            opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
            if (width == (uint8_t)LP_RELOC_WIDTH_32) {
                if (!lp_reloc_binding_field_offset_aligned(width, intra) ||
                    !lp_reloc_binding_reloc32_field_allowed(intra)) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       0u, intra);
                }
                if (!lp_reloc_binding_opcode_valid(width, opcode)) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_DESC_OPCODE_TILE,
                                       opcode);
                }
            } else {
                uint32_t space_id;
                if (intra != (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                                       intra);
                }
                if (!lp_reloc_binding_opcode_valid(width, opcode)) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_DESC_OPCODE_OP_SET_BASE,
                                       opcode);
                }
                space_id = lp_hwd_get_addr_space_cfg_op_space_id(w15);
                if (!lp_reloc_binding_space_set_base_valid(space_id)) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                       LP_SECTION_ID_RELOCS, owner_step,
                                       tile_index,
                                       pos + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET,
                                       (uint64_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                                       space_id);
                }
            }
        }
        /*
         * Duplicate/overlap validation preserves the legacy diagnostic pair
         * ordering (earliest earlier reloc i, then earliest later reloc j).
         * Valid packages run O(6 * reloc_count) zone scans with one bounded
         * template bitset; a match then localizes the earliest overlapping
         * later reloc with one extra O(reloc_count) scan per zone.
         */
        {
            uint32_t template_count = templates_size / (uint32_t)LP_HWD_BYTES;
            uint32_t zone_words = (template_count + 31u) / 32u;
            uint32_t zone_bits[(LP_MAX_TEMPLATES + 31u) / 32u];
            uint32_t z;
            uint32_t best_h = LP_LOAD_INDEX_NONE;
            uint32_t best_j = LP_LOAD_INDEX_NONE;
            if (template_count > (uint32_t)LP_MAX_TEMPLATES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, relocs_off,
                                   (uint64_t)LP_MAX_TEMPLATES, template_count);
            }
            for (z = 0u; z < 6u; ++z) {
                uint32_t idx;
                uint32_t cand_h = LP_LOAD_INDEX_NONE;
                uint32_t desc_h = 0u;
                uint32_t w;
                for (w = 0u; w < zone_words; ++w) {
                    zone_bits[w] = 0u;
                }
                for (idx = reloc_count; idx > 0u; --idx) {
                    uint32_t desc_index = 0u;
                    if (lp_pv_reloc_covers_zone(
                            relocs_raw + (size_t)(idx - 1u) * LP_RELOC_BYTES,
                            z, &desc_index) == 0) {
                        continue;
                    }
                    if (desc_index >= template_count) {
                        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                           LP_SECTION_ID_RELOCS,
                                           LP_LOAD_INDEX_NONE, desc_index,
                                           relocs_off +
                                               (idx - 1u) * LP_RELOC_BYTES,
                                           (uint64_t)template_count,
                                           desc_index);
                    }
                    if (lp_ldi_bits_test(zone_bits, desc_index) != 0) {
                        cand_h = idx - 1u;
                        desc_h = desc_index;
                    } else {
                        lp_ldi_bits_set(zone_bits, desc_index);
                    }
                }
                if (cand_h != LP_LOAD_INDEX_NONE) {
                    uint32_t cand_j = LP_LOAD_INDEX_NONE;
                    for (j = cand_h + 1u; j < reloc_count; ++j) {
                        uint32_t desc_j = 0u;
                        if (lp_pv_reloc_covers_zone(
                                relocs_raw + (size_t)j * LP_RELOC_BYTES,
                                z, &desc_j) != 0 &&
                            desc_j == desc_h) {
                            cand_j = j;
                            break;
                        }
                    }
                    if (cand_j != LP_LOAD_INDEX_NONE &&
                        (best_h == LP_LOAD_INDEX_NONE ||
                         cand_h < best_h ||
                         (cand_h == best_h && cand_j < best_j))) {
                        best_h = cand_h;
                        best_j = cand_j;
                    }
                }
            }
            if (best_h != LP_LOAD_INDEX_NONE) {
                const uint8_t *ph = relocs_raw +
                                    (size_t)best_h * LP_RELOC_BYTES;
                const uint8_t *pj = relocs_raw +
                                    (size_t)best_j * LP_RELOC_BYTES;
                uint32_t start_h = lp_ldi_rd32(
                    ph + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint8_t width_h = ph[LP_RELOC_OFFSET_WIDTH];
                uint64_t end_h = (uint64_t)start_h +
                                 (uint64_t)((uint32_t)width_h / 8u);
                uint32_t start_j = lp_ldi_rd32(
                    pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
                uint32_t owner = lp_pv_reloc_owner_step(steps_raw, step_count,
                                                       start_h, end_h);
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                                   LP_SECTION_ID_RELOCS, owner,
                                   start_h / (uint32_t)LP_HWD_BYTES,
                                   relocs_off + best_j * LP_RELOC_BYTES,
                                   end_h, start_j);
            }
        }
    }
    return LITENPU_OK;
}

uint32_t lp_pv_owner_step_for_template(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       template_off)
{
    uint32_t i;
    if (steps_raw == NULL) {
        return LP_LOAD_INDEX_NONE;
    }
    for (i = 0u; i < step_count; ++i) {
        lp_step_t step;
        uint64_t  lo;
        uint64_t  hi;
        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        if (step.template_size == 0u) {
            continue;
        }
        lo = (uint64_t)step.template_offset;
        hi = lo + (uint64_t)step.template_size;
        if (lo <= (uint64_t)template_off &&
            (uint64_t)template_off + (uint64_t)LP_HWD_BYTES <= hi) {
            return i;
        }
    }
    return LP_LOAD_INDEX_NONE;
}
