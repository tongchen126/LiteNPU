/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Single freestanding C99 relocation/binding contract helper shared by the
 * kernel shared subset and userspace scheduler/backends/loader:
 *   - structural relocation record validation (width/kind/flags/reserved),
 *   - width32 TILE operand-field relocation target validation and patching,
 *   - width64 address-free OP_SET_BASE binding relocation validation,
 *   - template field/opcode/space/alignment/range checks,
 *   - overflow-safe base/offset/bias value resolution and template patching,
 *   - binding BO span checks and address-width checks,
 *   - per-space READ/WRITE binding-access derivation from generated
 *     descriptor-evaluator results and NO_SYNC/device-local composition.
 *
 * Every field offset, opcode, space id, width/kind and descriptor accessor is
 * consumed from the generated contract headers (`litenpu_hw_desc_contract_gen.h`
 * and `litenpu_plan_contract_gen.h`); this header is the sole implementation of
 * the relocation/binding semantics used across the driver.
 */

#ifndef LITENPU_DRV_RELOC_BINDING_H
#define LITENPU_DRV_RELOC_BINDING_H

#include "litenpu_types.h"
#if defined(__KERNEL__)
#ifndef UINT32_MAX
#define UINT32_MAX 0xFFFFFFFFU
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 0xFFFFFFFFFFFFFFFFULL
#endif
#endif
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_plan_contract_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_STATIC_ASSERT
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif
#endif

/* Result Codes & Policy Flags ---------------------------------------------------------------- */

#define LP_RELOC_BINDING_OK             0
#define LP_RELOC_BINDING_ERR_INVALID    (-1)
#define LP_RELOC_BINDING_ERR_BOUNDS     (-2)
#define LP_RELOC_BINDING_ERR_OVERLAP    (-3)
#define LP_RELOC_BINDING_ERR_ALIGNMENT  (-4)
#define LP_RELOC_BINDING_ERR_READONLY   (-5)

/* Structural relocation record checks:
 *   - width in {32, 64};
 *   - kind in {ABS_BASE, BASE_PLUS_OFFSET};
 *   - flags == 0 and reserved == 0. */
#define LP_RELOC_BINDING_CHECK_SPACE_BINDABLE           (1u << 0)
#define LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD    (1u << 1)
/* Sentinel meaning "descriptor space is supplied by the target, do not compare
 * against a reloc-side space id" (used by package/template-only validation). */
#define LP_RELOC_BINDING_SPACE_ANY                      0xFFu

/* Binding access flags (numeric values match the public/kernel UAPI NPU_BIND_* contract). */
#define LP_RELOC_BINDING_FLAG_READ       (1u << 0)
#define LP_RELOC_BINDING_FLAG_WRITE      (1u << 1)
#define LP_RELOC_BINDING_FLAG_NO_SYNC    (1u << 2)
#define LP_RELOC_BINDING_FLAG_MASK       (LP_RELOC_BINDING_FLAG_READ | \
                                          LP_RELOC_BINDING_FLAG_WRITE | \
                                          LP_RELOC_BINDING_FLAG_NO_SYNC)
#define LP_RELOC_BINDING_SPACE_COUNT     (LP_HWD_SPACE_ONCHIP + 1u)

/* Canonical Structural Relocation Record (24B, same field layout as UAPI
 * `struct npu_graph_reloc_v2`; kernel/userspace conversion is a flat field copy). */
typedef struct {
    uint32_t template_index; /* 0-based target 64B template index */
    uint32_t field_offset;   /* byte offset within 64B template */
    uint64_t offset;         /* width32 byte offset / width64 base delta */
    uint8_t  width;          /* LP_RELOC_WIDTH_32 / LP_RELOC_WIDTH_64 */
    uint8_t  kind;           /* LP_RELOC_KIND_ABS_BASE / BASE_PLUS_OFFSET */
    uint8_t  space_id;       /* bound AddrSpaceID, or LP_RELOC_BINDING_SPACE_ANY */
    uint8_t  flags;          /* must be 0 */
    uint32_t reserved;       /* must be 0 */
} lp_reloc_binding_reloc_t;

LITENPU_STATIC_ASSERT(sizeof(lp_reloc_binding_reloc_t) == 24u,
                      lp_reloc_binding_reloc_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, template_index) == 0u,
                      lp_reloc_binding_reloc_off_template);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, field_offset) == 4u,
                      lp_reloc_binding_reloc_off_field);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, offset) == 8u,
                      lp_reloc_binding_reloc_off_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, width) == 16u,
                      lp_reloc_binding_reloc_off_width);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, kind) == 17u,
                      lp_reloc_binding_reloc_off_kind);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, space_id) == 18u,
                      lp_reloc_binding_reloc_off_space);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, flags) == 19u,
                      lp_reloc_binding_reloc_off_flags);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, reserved) == 20u,
                      lp_reloc_binding_reloc_off_reserved);

/* Resolved Descriptor Relocation Target. */
typedef struct {
    uint8_t  width;        /* 32 or 64 */
    uint8_t  kind;         /* ABS_BASE or BASE_PLUS_OFFSET */
    uint8_t  opcode;       /* descriptor opcode (TILE or OP_SET_BASE) */
    uint8_t  space_id;     /* descriptor field/op AddrSpaceID */
    uint8_t  irq_fence;    /* OP_SET_BASE descriptor IRQ_FENCE bit */
    uint8_t  is_set_base;  /* 1: width64 OP_SET_BASE binding, 0: width32 TILE field */
    uint16_t reserved0;
    uint32_t field_word;   /* descriptor word index (width32 field or in_base word) */
    uint64_t value;        /* width32: field patch value; width64: base delta */
} lp_reloc_binding_target_t;

/* Contract Coherence Checks (generated plan vs descriptor headers) --------------------------- */

LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                      lp_reloc_binding_in_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET,
                      lp_reloc_binding_weight_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET,
                      lp_reloc_binding_epi_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET,
                      lp_reloc_binding_out_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET,
                      lp_reloc_binding_in2_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET,
                      lp_reloc_binding_in2_stride_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET ==
                      (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET,
                      lp_reloc_binding_set_base_off);
LITENPU_STATIC_ASSERT((uint32_t)LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID ==
                      (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID,
                      lp_reloc_binding_max_set_base_space);

/* Structural / Field Validation Primitives -------------------------------------------------- */

static inline int lp_reloc_binding_width_valid(uint8_t width)
{
    return (width == (uint8_t)LP_RELOC_WIDTH_32 ||
            width == (uint8_t)LP_RELOC_WIDTH_64) ? 1 : 0;
}

static inline int lp_reloc_binding_kind_valid(uint8_t kind)
{
    return (kind == (uint8_t)LP_RELOC_KIND_ABS_BASE ||
            kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) ? 1 : 0;
}

static inline int lp_reloc_binding_flags_valid(uint32_t flags)
{
    return (flags == 0u) ? 1 : 0;
}

/* Expected descriptor opcode targeted by a width32 (TILE field) or width64
 * (OP_SET_BASE binding) relocation. */
static inline int lp_reloc_binding_expected_opcode(
    uint8_t width, uint32_t *opcode_out)
{
    if (opcode_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        *opcode_out = (uint32_t)LP_HWD_DESC_OPCODE_TILE;
        return LP_RELOC_BINDING_OK;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_64) {
        *opcode_out = (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE;
        return LP_RELOC_BINDING_OK;
    }
    return LP_RELOC_BINDING_ERR_INVALID;
}

static inline int lp_reloc_binding_opcode_valid(uint8_t width, uint32_t opcode)
{
    uint32_t expected;
    if (lp_reloc_binding_expected_opcode(width, &expected) != LP_RELOC_BINDING_OK) {
        return 0;
    }
    return (opcode == expected) ? 1 : 0;
}

static inline int lp_reloc_binding_width_bytes(uint8_t width, uint32_t *bytes_out)
{
    if (bytes_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        *bytes_out = 4u;
        return LP_RELOC_BINDING_OK;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_64) {
        *bytes_out = 8u;
        return LP_RELOC_BINDING_OK;
    }
    return LP_RELOC_BINDING_ERR_INVALID;
}

static inline int lp_reloc_binding_validate_fields(
    uint8_t width, uint8_t kind, uint32_t flags, uint32_t reserved)
{
    if (!lp_reloc_binding_width_valid(width)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (!lp_reloc_binding_kind_valid(kind)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (!lp_reloc_binding_flags_valid(flags) || reserved != 0u) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_space_valid(uint32_t space_id)
{
    return (space_id <= (uint32_t)LP_HWD_SPACE_ONCHIP) ? 1 : 0;
}

static inline int lp_reloc_binding_space_bindable(uint32_t space_id)
{
    return (space_id >= 1u &&
            space_id <= (uint32_t)LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX) ? 1 : 0;
}

static inline int lp_reloc_binding_space_set_base_valid(uint32_t space_id)
{
    return (space_id <= (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) ? 1 : 0;
}

static inline int lp_reloc_binding_target_fits(uint32_t field_offset, uint8_t width)
{
    uint32_t nbytes;
    if (lp_reloc_binding_width_bytes(width, &nbytes) != LP_RELOC_BINDING_OK) {
        return 0;
    }
    return ((uint64_t)field_offset + (uint64_t)nbytes <= (uint64_t)LP_HWD_BYTES) ? 1 : 0;
}

static inline int lp_reloc_binding_field_offset_aligned(uint8_t width, uint32_t field_offset)
{
    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        return ((field_offset % (uint32_t)LP_HWD_WORD_BYTES) == 0u) ? 1 : 0;
    }
    return (width == (uint8_t)LP_RELOC_WIDTH_64) ? 1 : 0;
}

/* Width32 TILE relocation field whitelist and AddrSpaceID mapping. */
static inline int lp_reloc_binding_reloc32_field_allowed(uint32_t field_offset)
{
    return (field_offset == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET ||
            field_offset == (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
            field_offset == (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET ||
            field_offset == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET ||
            field_offset == (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET ||
            field_offset == (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET) ? 1 : 0;
}

/* Canonical operand-slot (0..5) -> template field offset mapping used by
 * generated descriptor field-space precedence/diagnostic scans. */
static inline int lp_reloc_binding_reloc32_field_index(
    uint32_t field_offset, uint8_t *index_out)
{
    if (index_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (field_offset == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
        *index_out = 0u;
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
        *index_out = 1u;
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET) {
        *index_out = 2u;
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET) {
        *index_out = 3u;
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET) {
        *index_out = 4u;
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
        *index_out = 5u;
    } else {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_reloc32_space_get(
    uint32_t addr_space_cfg, uint32_t field_offset, uint8_t *space_out)
{
    if (space_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (field_offset == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_in_space(addr_space_cfg);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_weight_space(addr_space_cfg);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET) {
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_epi_space(addr_space_cfg);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET) {
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_out_space(addr_space_cfg);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET) {
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_in2_space(addr_space_cfg);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
        /* `in2_stride` carries the LUT base pointer in fused-LUT modes. */
        *space_out = (uint8_t)lp_hwd_get_addr_space_cfg_lut_space(addr_space_cfg);
    } else {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_reloc32_space_set(
    uint32_t addr_space_cfg, uint32_t field_offset, uint8_t space_id,
    uint32_t *addr_space_cfg_out)
{
    if (addr_space_cfg_out == 0 || !lp_reloc_binding_space_valid((uint32_t)space_id)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (field_offset == (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_in_space(addr_space_cfg, space_id);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_weight_space(addr_space_cfg, space_id);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_epi_space(addr_space_cfg, space_id);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_out_space(addr_space_cfg, space_id);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_in2_space(addr_space_cfg, space_id);
    } else if (field_offset == (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
        *addr_space_cfg_out = lp_hwd_set_addr_space_cfg_lut_space(addr_space_cfg, space_id);
    } else {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_desc_slot_space_get(
    uint32_t addr_space_cfg, uint32_t slot, uint8_t *space_out)
{
    uint32_t field_offset;

    if (space_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (slot == 0u) {
        field_offset = (uint32_t)LP_HWD_FIELD_IN_BASE_OFFSET;
    } else if (slot == 1u) {
        field_offset = (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_OFFSET;
    } else if (slot == 2u) {
        field_offset = (uint32_t)LP_HWD_FIELD_EPI_BASE_OFFSET;
    } else if (slot == 3u) {
        field_offset = (uint32_t)LP_HWD_FIELD_OUT_BASE_OFFSET;
    } else if (slot == 4u) {
        field_offset = (uint32_t)LP_HWD_FIELD_IN2_BASE_OFFSET;
    } else if (slot == 5u) {
        field_offset = (uint32_t)LP_HWD_FIELD_IN2_STRIDE_OFFSET;
    } else {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    return lp_reloc_binding_reloc32_space_get(addr_space_cfg, field_offset, space_out);
}

static inline int lp_reloc_binding_ranges_overlap(
    uint64_t start_a, uint32_t len_a, uint64_t start_b, uint32_t len_b)
{
    uint64_t end_a = start_a + (uint64_t)len_a;
    uint64_t end_b = start_b + (uint64_t)len_b;

    if (len_a == 0u || len_b == 0u) {
        return 0;
    }
    if (end_a < start_a) {
        end_a = ~(uint64_t)0ULL;
    }
    if (end_b < start_b) {
        end_b = ~(uint64_t)0ULL;
    }
    return (start_a < end_b && start_b < end_a) ? 1 : 0;
}

/* Descriptor Target Resolution & Patch ------------------------------------------------------ */

static inline int lp_reloc_binding_resolve_target(
    const uint32_t words[LP_HWD_FIELD_COUNT],
    const lp_reloc_binding_reloc_t *rel,
    uint32_t check_flags,
    lp_reloc_binding_target_t *out)
{
    uint32_t w15;
    uint32_t opcode;
    uint32_t space;
    uint8_t  space8;
    uint32_t nbytes;

    if (words == 0 || rel == 0 || out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (lp_reloc_binding_validate_fields(rel->width, rel->kind, rel->flags, rel->reserved) !=
        LP_RELOC_BINDING_OK) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (lp_reloc_binding_width_bytes(rel->width, &nbytes) != LP_RELOC_BINDING_OK ||
        !lp_reloc_binding_target_fits(rel->field_offset, rel->width)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (!lp_reloc_binding_field_offset_aligned(rel->width, rel->field_offset)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    w15 = lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
    opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
    out->width = rel->width;
    out->kind = rel->kind;
    out->opcode = (uint8_t)opcode;
    out->irq_fence = 0u;
    out->is_set_base = 0u;
    out->reserved0 = 0u;

    if (rel->width == (uint8_t)LP_RELOC_WIDTH_32) {
        if (!lp_reloc_binding_opcode_valid((uint8_t)LP_RELOC_WIDTH_32, opcode)) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (!lp_reloc_binding_reloc32_field_allowed(rel->field_offset)) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (lp_reloc_binding_reloc32_space_get(w15, rel->field_offset, &space8) !=
            LP_RELOC_BINDING_OK) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        space = (uint32_t)space8;
        if (rel->space_id != (uint8_t)LP_RELOC_BINDING_SPACE_ANY &&
            (uint32_t)rel->space_id != space) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (rel->offset > 0xFFFFFFFFULL) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        out->space_id = (uint8_t)space;
        out->field_word = rel->field_offset / (uint32_t)LP_HWD_WORD_BYTES;
        out->value = (rel->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE)
            ? 0ULL : (uint64_t)(uint32_t)rel->offset;
        return LP_RELOC_BINDING_OK;
    }

    /* Width64: address-free OP_SET_BASE binding relocation. */
    if (rel->field_offset != (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (!lp_reloc_binding_opcode_valid((uint8_t)LP_RELOC_WIDTH_64, opcode)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
    if ((check_flags & LP_RELOC_BINDING_CHECK_SPACE_BINDABLE) != 0u) {
        if (!lp_reloc_binding_space_bindable(space)) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
    } else if (!lp_reloc_binding_space_set_base_valid(space)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (rel->space_id != (uint8_t)LP_RELOC_BINDING_SPACE_ANY &&
        (uint32_t)rel->space_id != space) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if ((check_flags & LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD) != 0u) {
        if (lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
            lp_hwd_get_field_word(words, (uint32_t)LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
    }
    out->space_id = (uint8_t)space;
    out->irq_fence = (uint8_t)lp_hwd_get_addr_space_cfg_irq_fence(w15);
    out->is_set_base = 1u;
    out->field_word = (uint32_t)LP_HWD_FIELD_IN_BASE_WORD;
    out->value = (rel->kind == (uint8_t)LP_RELOC_KIND_ABS_BASE)
        ? 0ULL : rel->offset;
    (void)nbytes;
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_patch_words(
    uint32_t words[LP_HWD_FIELD_COUNT], const lp_reloc_binding_target_t *target)
{
    if (words == 0 || target == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (target->width == (uint8_t)LP_RELOC_WIDTH_32) {
        if (target->field_word >= (uint32_t)LP_HWD_FIELD_COUNT) {
            return LP_RELOC_BINDING_ERR_INVALID;
        }
        if (target->value > 0xFFFFFFFFULL) {
            return LP_RELOC_BINDING_ERR_BOUNDS;
        }
        lp_hwd_set_field_word(words, target->field_word, (uint32_t)target->value);
        return LP_RELOC_BINDING_OK;
    }
    if (target->width == (uint8_t)LP_RELOC_WIDTH_64) {
        /* OP_SET_BASE binding is resolved/emitted at submit time from validated
         * bindings; the address-free template itself is never patched here. */
        return LP_RELOC_BINDING_OK;
    }
    return LP_RELOC_BINDING_ERR_INVALID;
}

/* Address/Value Resolution & Template Patching ---------------------------------------------- */

static inline int lp_reloc_binding_resolve_value(
    uint8_t width, uint8_t kind, uint64_t base, uint64_t byte_offset,
    int64_t bias, uint64_t *value_out)
{
    uint64_t value;
    uint64_t mag;

    if (value_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (!lp_reloc_binding_width_valid(width)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (kind == (uint8_t)LP_RELOC_KIND_ABS_BASE) {
        value = base;
    } else if (kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
        if (base > (~(uint64_t)0ULL) - byte_offset) {
            return LP_RELOC_BINDING_ERR_BOUNDS;
        }
        value = base + byte_offset;
    } else {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (bias < 0) {
        /* |bias| avoids negating INT64_MIN (C99 UB). */
        mag = (uint64_t)(-(bias + 1)) + 1ULL;
        if (value < mag) {
            return LP_RELOC_BINDING_ERR_BOUNDS;
        }
        value -= mag;
    } else {
        mag = (uint64_t)bias;
        if (value > (~(uint64_t)0ULL) - mag) {
            return LP_RELOC_BINDING_ERR_BOUNDS;
        }
        value += mag;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_32 && value > 0xFFFFFFFFULL) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    *value_out = value;
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_store_template_value(
    uint8_t *template_copy, uint32_t template_size, uint32_t byte_offset,
    uint8_t width, uint64_t value)
{
    uint32_t nbytes;

    if (template_copy == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (lp_reloc_binding_width_bytes(width, &nbytes) != LP_RELOC_BINDING_OK) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if ((uint64_t)byte_offset + (uint64_t)nbytes > (uint64_t)template_size) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (width == (uint8_t)LP_RELOC_WIDTH_32) {
        if (value > 0xFFFFFFFFULL) {
            return LP_RELOC_BINDING_ERR_BOUNDS;
        }
        lp_hwd_store_le32(template_copy + byte_offset, (uint32_t)value);
    } else {
        lp_hwd_store_le32(template_copy + byte_offset,
                          (uint32_t)(value & 0xFFFFFFFFULL));
        lp_hwd_store_le32(template_copy + byte_offset + 4u,
                          (uint32_t)(value >> 32));
    }
    return LP_RELOC_BINDING_OK;
}

/* Binding Span & Address-Range Checks ------------------------------------------------------- */

static inline int lp_reloc_binding_bounds_check(
    uint64_t offset, uint64_t bo_size, uint64_t min_bytes, uint64_t max_delta)
{
    if (offset >= bo_size) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (min_bytes > (bo_size - offset)) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (max_delta > (bo_size - offset) - min_bytes) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    return LP_RELOC_BINDING_OK;
}

static inline int lp_reloc_binding_span_bytes(
    uint64_t min_bytes, uint64_t max_delta, uint64_t *span_out)
{
    if (span_out == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (min_bytes > (~(uint64_t)0ULL) - max_delta) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    *span_out = min_bytes + max_delta;
    return LP_RELOC_BINDING_OK;
}

/* Overflow-safe inclusive-range check `offset + byte_len <= limit` (allows
 * zero-length ranges at `offset == limit`). */
static inline int lp_reloc_binding_range_fits(
    uint64_t offset, uint64_t byte_len, uint64_t limit)
{
    if (offset > limit) {
        return 0;
    }
    return (byte_len <= (limit - offset)) ? 1 : 0;
}

static inline int lp_reloc_binding_addr_fits(
    uint64_t addr, uint64_t byte_len, uint8_t phys_addr_bits)
{
    uint64_t limit;

    if (byte_len > 0ULL && addr > (~(uint64_t)0ULL - (byte_len - 1ULL))) {
        return 0;
    }
    if (phys_addr_bits == 0u || phys_addr_bits >= 64u) {
        return 1;
    }
    limit = 1ULL << phys_addr_bits;
    if (addr >= limit) {
        return 0;
    }
    return (byte_len <= (limit - addr)) ? 1 : 0;
}

static inline void lp_reloc_binding_emit_set_base(
    uint32_t words[LP_HWD_FIELD_COUNT], uint8_t space_id,
    uint64_t base_addr64, uint8_t irq_fence)
{
    lp_hwd_desc_make_set_base(words, space_id, base_addr64, irq_fence);
}

/* Binding Access Direction Derivation ------------------------------------------------------- */

static inline void lp_reloc_binding_note_descriptor_access(
    uint8_t space_access[LP_RELOC_BINDING_SPACE_COUNT],
    const lp_hwd_eval_result_t *eval_result)
{
    uint32_t role;

    if (space_access == 0 || eval_result == 0) {
        return;
    }
    for (role = 0u; role < 6u; ++role) {
        uint32_t space;
        uint8_t  flag;

        if ((eval_result->used_operands & (1u << role)) == 0u) {
            continue;
        }
        space = (uint32_t)eval_result->operand_space[role];
        if (!lp_reloc_binding_space_bindable(space)) {
            continue;
        }
        flag = (role == (uint32_t)LP_HWD_ROLE_OUT)
            ? (uint8_t)LP_RELOC_BINDING_FLAG_WRITE
            : (uint8_t)LP_RELOC_BINDING_FLAG_READ;
        space_access[space] = (uint8_t)(space_access[space] | flag);
    }
}

static inline uint8_t lp_reloc_binding_binding_flags(
    uint8_t space_access_flags, uint8_t mem_is_device_local)
{
    uint8_t flags = (uint8_t)(space_access_flags &
        (uint8_t)(LP_RELOC_BINDING_FLAG_READ | LP_RELOC_BINDING_FLAG_WRITE));
    if (mem_is_device_local != 0u) {
        flags = (uint8_t)(flags | (uint8_t)LP_RELOC_BINDING_FLAG_NO_SYNC);
    }
    return flags;
}

static inline uint8_t lp_reloc_binding_binding_flags_for_space(
    const uint8_t space_access[LP_RELOC_BINDING_SPACE_COUNT],
    uint8_t space_id, uint8_t mem_is_device_local)
{
    if (space_access == 0 || !lp_reloc_binding_space_valid((uint32_t)space_id)) {
        return (mem_is_device_local != 0u)
            ? (uint8_t)LP_RELOC_BINDING_FLAG_NO_SYNC : 0u;
    }
    return lp_reloc_binding_binding_flags(space_access[space_id], mem_is_device_local);
}

/* Single-authority space override / binding validation (alignment, overflow-safe
 * bounds, 64-bit dev_addr+offset+span address-width fit, and read-only guard). */
static inline int lp_reloc_binding_validate_space_override(
    uint32_t  space_id,
    uint64_t  offset,
    uint64_t  bo_size,
    uint64_t  dev_addr,
    uint8_t   phys_addr_bits,
    uint64_t  min_bytes,
    uint64_t  max_delta,
    uint8_t   space_access_flags,
    uint8_t   require_readonly,
    uint64_t *span_out)
{
    uint64_t span = 0ULL;
    uint64_t eff_addr;

    if (span_out != 0) {
        *span_out = 0ULL;
    }
    if (!lp_reloc_binding_space_bindable(space_id)) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (require_readonly != 0u &&
        (space_access_flags & (uint8_t)LP_RELOC_BINDING_FLAG_WRITE) != 0u) {
        return LP_RELOC_BINDING_ERR_READONLY;
    }
    if ((offset & 63ULL) != 0ULL) {
        return LP_RELOC_BINDING_ERR_ALIGNMENT;
    }
    if (lp_reloc_binding_span_bytes(min_bytes, max_delta, &span) !=
        LP_RELOC_BINDING_OK) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (lp_reloc_binding_bounds_check(offset, bo_size, min_bytes, max_delta) !=
        LP_RELOC_BINDING_OK) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (offset > (~(uint64_t)0ULL - dev_addr)) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    eff_addr = dev_addr + offset;
    if (!lp_reloc_binding_addr_fits(eff_addr, span, phys_addr_bits)) {
        return LP_RELOC_BINDING_ERR_BOUNDS;
    }
    if (span_out != 0) {
        *span_out = span;
    }
    return LP_RELOC_BINDING_OK;
}

/* Evaluate a contiguous array of 64B descriptor templates using the generated
 * `lp_hwd_eval_desc_ex()` rules to derive per-space READ/WRITE access flags,
 * conservative minimum byte spans, and used space bitmask. */
static inline int lp_reloc_binding_eval_templates_space_access(
    const uint8_t               *templates,
    uint32_t                     templates_bytes,
    const lp_hwd_eval_inputs_t  *eval_inputs,
    uint8_t                      space_access_out[LP_RELOC_BINDING_SPACE_COUNT],
    uint64_t                     min_space_bytes_out[LP_RELOC_BINDING_SPACE_COUNT],
    uint32_t                    *used_space_mask_out)
{
    uint32_t num_descs;
    uint32_t used_mask = 0u;
    uint32_t i;
    uint32_t sp;

    if (space_access_out != 0) {
        for (sp = 0u; sp < (uint32_t)LP_RELOC_BINDING_SPACE_COUNT; ++sp) {
            space_access_out[sp] = 0u;
        }
    }
    if (min_space_bytes_out != 0) {
        for (sp = 0u; sp < (uint32_t)LP_RELOC_BINDING_SPACE_COUNT; ++sp) {
            min_space_bytes_out[sp] = 0ULL;
        }
    }
    if (used_space_mask_out != 0) {
        *used_space_mask_out = 0u;
    }
    if (eval_inputs == 0) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    if (templates_bytes == 0u) {
        return LP_RELOC_BINDING_OK;
    }
    if (templates == 0 || (templates_bytes % (uint32_t)LP_HWD_BYTES) != 0u) {
        return LP_RELOC_BINDING_ERR_INVALID;
    }
    num_descs = templates_bytes / (uint32_t)LP_HWD_BYTES;
    for (i = 0u; i < num_descs; ++i) {
        uint32_t words[LP_HWD_FIELD_COUNT];
        lp_hwd_eval_result_t res;
        int rc;

        lp_hwd_desc_unpack(templates + (size_t)i * (size_t)LP_HWD_BYTES, words);
        rc = lp_hwd_eval_desc_ex(words, eval_inputs, &res, 0u);
        if (rc != LP_HWD_RULE_OK) {
            return (rc == LP_HWD_RULE_ERR_EACCES)
                ? LP_RELOC_BINDING_ERR_BOUNDS
                : LP_RELOC_BINDING_ERR_INVALID;
        }
        used_mask |= res.used_space_mask;
        if (space_access_out != 0) {
            lp_reloc_binding_note_descriptor_access(space_access_out, &res);
        }
        if (min_space_bytes_out != 0) {
            for (sp = 1u; sp <= (uint32_t)LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX; ++sp) {
                if (res.min_space_bytes[sp] > min_space_bytes_out[sp]) {
                    min_space_bytes_out[sp] = res.min_space_bytes[sp];
                }
            }
        }
    }
    if (used_space_mask_out != 0) {
        *used_space_mask_out = used_mask;
    }
    return LP_RELOC_BINDING_OK;
}

/* Table-Level Validation (canonical structural reloc records, external helper) -------------- */

int lp_reloc_binding_validate_reloc_table(
    const lp_reloc_binding_reloc_t *relocs,
    uint32_t                        reloc_count,
    uint32_t                        template_count,
    const uint8_t                  *templates,
    uint32_t                        templates_bytes,
    uint32_t                        check_flags,
    uint32_t                       *used_space_mask_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_RELOC_BINDING_H */
