/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 relocation/binding contract table helpers. All per-record
 * semantics live in the single-authority `litenpu_reloc_binding.h` contract
 * (generated `lp_hwd_*` descriptor rules); this translation unit provides the
 * shared table-level validation entry point for kernel/userspace callers.
 */

#include "litenpu_types.h"

#include "litenpu_reloc_binding.h"

int lp_reloc_binding_validate_reloc_table(
    const lp_reloc_binding_reloc_t *relocs,
    uint32_t                        reloc_count,
    uint32_t                        template_count,
    const uint8_t                  *templates,
    uint32_t                        templates_bytes,
    uint32_t                        check_flags,
    uint32_t                       *used_space_mask_out)
{
    uint32_t used_mask = 0u;
    uint32_t i;

    if (used_space_mask_out != 0) {
        *used_space_mask_out = 0u;
    }
    if (relocs == 0 && reloc_count > 0u) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (template_count > 0u &&
        (templates == 0 ||
         (uint64_t)template_count * (uint64_t)LP_HWD_BYTES > (uint64_t)templates_bytes)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (reloc_count > 0u && template_count == 0u) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }

    for (i = 0u; i < reloc_count; ++i) {
        const lp_reloc_binding_reloc_t *r = &relocs[i];
        uint32_t words[LP_HWD_FIELD_COUNT];
        lp_reloc_binding_target_t target;
        uint32_t nbytes;
        uint64_t abs_start;
        uint32_t j;
        int rc;

        rc = lp_reloc_binding_validate_fields(r->width, r->kind, r->flags, r->reserved);
        if (rc != LP_RELOC_BINDING_OK) {
            return rc;
        }
        if ((check_flags & LP_RELOC_BINDING_CHECK_SPACE_BINDABLE) != 0u) {
            if (!lp_reloc_binding_space_bindable((uint32_t)r->space_id)) {
                return LP_RELOC_BINDING_ERR_INVALID;
            }
        } else if (!lp_reloc_binding_space_valid((uint32_t)r->space_id)) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (r->template_index >= template_count) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (lp_reloc_binding_width_bytes(r->width, &nbytes) != LP_RELOC_BINDING_OK ||
            !lp_reloc_binding_target_fits(r->field_offset, r->width) ||
            !lp_reloc_binding_field_offset_aligned(r->width, r->field_offset)) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        abs_start = (uint64_t)r->template_index * (uint64_t)LP_HWD_BYTES +
                    (uint64_t)r->field_offset;
        for (j = 0u; j < i; ++j) {
            const lp_reloc_binding_reloc_t *p = &relocs[j];
            uint64_t prev_start;
            uint32_t prev_bytes;

            if (lp_reloc_binding_width_bytes(p->width, &prev_bytes) != LP_RELOC_BINDING_OK) {
                return LP_RELOC_BINDING_ERR_INVALID;
            }
            prev_start = (uint64_t)p->template_index * (uint64_t)LP_HWD_BYTES +
                         (uint64_t)p->field_offset;
            if (lp_reloc_binding_ranges_overlap(
                    abs_start, nbytes, prev_start, prev_bytes)) {
                return LP_RELOC_BINDING_ERR_OVERLAP;
            }
        }
        lp_hwd_desc_unpack(templates + (size_t)r->template_index * (size_t)LP_HWD_BYTES,
                           words);
        rc = lp_reloc_binding_resolve_target(words, r, check_flags, &target);
        if (rc != LP_RELOC_BINDING_OK) {
            return rc;
        }
        if (lp_reloc_binding_space_valid((uint32_t)target.space_id)) {
            used_mask |= (1u << target.space_id);
        }
    }
    if (used_space_mask_out != 0) {
        *used_space_mask_out = used_mask;
    }
    return LP_RELOC_BINDING_OK;
}
