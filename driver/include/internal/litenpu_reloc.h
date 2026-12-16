/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 3A relocation contract for address-free real 64-byte `HWTileDesc` templates
 * (ADR-0011 Revision 2 §4). `lp_reloc_t` entries live in the v6 `RELOCS` section and
 * target byte ranges inside one 64-byte template owned by a plan step (tile boundary).
 * `bo_slot` shares the same slot numbering space as `lp_access_t.buffer_slot` /
 * `lp_buffer_slot_t.slot`.
 *
 * Runtime load validation must reject invalid width/kind, flags != 0, out-of-range/
 * missing bo_slot, duplicate/overlapping target ranges, dangling relocs (no owning
 * template range), and relocs crossing a 64B template/tile boundary with
 * LITENPU_ERR_BAD_PACKAGE. When template bytes are supplied (`templates != NULL`),
 * validation also enforces real HWTileDesc wire rules:
 *   - width=32 targets a 4-byte-aligned allowed address/offset operand field of a
 *     `TILE` (opcode 0) template: offsets 4 (`in_base`), 8 (`weight_base`), 12
 *     (`epi_base`), 16 (`out_base`), 36 (`in2_base`), 40 (`in2_stride`);
 *   - width=64 is allowed only on a compiler-emitted `OP_SET_BASE` (opcode 1)
 *     pseudo-descriptor template, targeting exactly template_start+4 covering contiguous
 *     `{w1,w2}` bytes 4..11, with `w15[27:25]` space_id <= 6 (space_id 7/ONCHIP rejected);
 *   - `ABS_BASE`/`BASE_PLUS_OFFSET` patch semantics with 32/64-bit overflow rejection.
 * Buffer slots have no frozen space-id field, so space-id vs slot-binding consistency
 * is a runtime binding-time check; template opcode/field/alignment/space_id are checked
 * here.
 * Runtime submit only patches current BO base address (+ optional offset) into template
 * copies; it never recomputes strides/tails/descriptors from tensors/steps.
 */

#ifndef LITENPU_DRV_RELOC_H
#define LITENPU_DRV_RELOC_H

#include "litenpu_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LP_RELOC_T_DEFINED
#define LP_RELOC_T_DEFINED

/*
 * 16-byte packed-relocation record (wire layout matches `spec/plan_contract.json`):
 *   template_byte_offset : byte offset inside the owning template / TEMPLATES section
 *   bo_slot              : buffer/BO slot index (shared with access buffer_slot)
 *   bo_byte_offset       : byte offset added to BO base for BASE_PLUS_OFFSET
 *   width                : 32 or 64 bits (LP_RELOC_WIDTH_32 / LP_RELOC_WIDTH_64)
 *   kind                 : ABS_BASE (0) or BASE_PLUS_OFFSET (1)
 *   flags                : relocation flags (must be 0 in v6)
 * Bytes 6..7 are natural 4-byte alignment padding and must be zero on wire.
 */
typedef struct {
    uint32_t template_byte_offset; /*  0 */
    uint16_t bo_slot;              /*  4 */
    uint32_t bo_byte_offset;       /*  8 */
    uint8_t  width;                /* 12: LP_RELOC_WIDTH_32/64 */
    uint8_t  kind;                 /* 13: lp_reloc_kind_t */
    uint16_t flags;                /* 14 */
} lp_reloc_t;

LITENPU_STATIC_ASSERT(sizeof(lp_reloc_t) == LP_RELOC_BYTES, lp_reloc_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_t, bo_slot) == LP_RELOC_OFFSET_BO_SLOT, lp_reloc_off_bo_slot);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_t, bo_byte_offset) == LP_RELOC_OFFSET_BO_BYTE_OFFSET, lp_reloc_off_bo_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_t, width) == LP_RELOC_OFFSET_WIDTH, lp_reloc_off_width);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_t, kind) == LP_RELOC_OFFSET_KIND, lp_reloc_off_kind);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_t, flags) == LP_RELOC_OFFSET_FLAGS, lp_reloc_off_flags);

#endif /* !LP_RELOC_T_DEFINED */

/* Load-Time Validation & Submit-Time Patch Skeletons (prototypes only) ------------------------- */

/*
 * Validate a relocation table at load time:
 *   - `width` in {32,64}, `kind` in {ABS_BASE, BASE_PLUS_OFFSET}, `flags == 0`;
 *   - `bo_slot < buffer_slot_count`;
 *   - target range `[template_byte_offset, +width/8)` within `templates_bytes` and,
 *     when step template ranges are present (`steps` / `step_count`), within a single
 *     owning step template/tile range (dangling/missing template range rejected);
 *   - duplicate or overlapping target ranges rejected;
 *   - when `templates != NULL` (length `templates_bytes`), target stays inside one
 *     64-byte `HWTileDesc` template and satisfies the real width=32 TILE-field /
 *     width=64 OP_SET_BASE `{w1,w2}` offset + space_id rules documented above.
 * `templates == NULL` retains structural bounds/duplicate/dangling/tile-boundary
 * checks for callers without template bytes.
 * Returns `LITENPU_OK` or deterministic negative `LITENPU_ERR_*` (`BAD_PACKAGE`).
 */
int lp_reloc_validate(
    const lp_reloc_t *relocs,
    uint32_t          reloc_count,
    uint32_t          buffer_slot_count,
    const lp_step_t  *steps,
    uint32_t          step_count,
    const uint8_t    *templates,
    uint32_t          templates_bytes);

/*
 * Apply relocations to a writable template copy (pure deterministic patch; address-
 * independent for any BO base values):
 *   - ABS_BASE:          write `bo_bases[bo_slot]` (little-endian, 32/64-bit width);
 *   - BASE_PLUS_OFFSET:  write `bo_bases[bo_slot] + bo_byte_offset`;
 *   - missing bo base, narrow-width overflow, invalid width/kind, duplicate/overlapping
 *     targets, or out-of-bounds targets return `LITENPU_ERR_BAD_PACKAGE`.
 * This function performs structural table checks; callers must have run template-aware
 * `lp_reloc_validate(..., templates, templates_bytes)` before applying. It never
 * derives strides, tails, or descriptor fields.
 */
int lp_reloc_apply(
    uint8_t         *template_copy,
    uint32_t         template_size,
    const lp_reloc_t *relocs,
    uint32_t         reloc_count,
    const uint64_t  *bo_bases,
    uint32_t         bo_base_count);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RELOC_H */
