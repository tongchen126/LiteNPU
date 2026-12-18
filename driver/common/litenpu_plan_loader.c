/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 4 zero-allocation v6 package loader, typed views, admission
 * accounting, and binding/relocation application. Package validation (including
 * tensor/layout/quant view hardening) lives in `litenpu_plan_validator.c`.
 *
 * Freestanding C99: no allocation, no libc/POSIX I/O, no mutable global state,
 * no dynamic hooks or function pointers. All wire bytes are decoded through
 * unaligned little-endian helpers (never via struct casts).
 */

#include "litenpu_types.h"

#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"
#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_cache.h"

/* Package-Relative Offset Helper ----------------------------------------------------------------- */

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

/* Diagnostics Helpers -------------------------------------------------------------------------- */

static void lp_ld_diag_reset(lp_load_diag_t *d)
{
    lp_ldi_diag_reset(d);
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
    lp_ldi_unpack_geometry(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_header(const uint8_t *raw, lp_pkg_v6_header_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_header(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_plan_header(const uint8_t *raw, lp_plan_header_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_plan_header(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_tensor(const uint8_t *raw, lp_tensor_desc_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_tensor(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_buffer(const uint8_t *raw, lp_buffer_slot_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_buffer(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_step(const uint8_t *raw, lp_step_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_wire_unpack_step_calls);
    lp_ldi_unpack_step(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_access(const uint8_t *raw, lp_access_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_wire_unpack_access_calls);
    lp_ldi_unpack_access(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_stage(const uint8_t *raw, lp_tile_stage_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_stage(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_reloc(const uint8_t *raw, lp_reloc_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_reloc(raw, out);
    return LITENPU_OK;
}

int lp_load_unpack_compute_payload(const uint8_t *raw, lp_compute_payload_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    lp_ldi_unpack_compute_payload(raw, out);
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
    if (loaded->plan_cache != NULL && index < loaded->plan_cache->step_count) {
        *out = loaded->plan_cache->steps[index];
        return LITENPU_OK;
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
    *out = lp_ldi_rd32(loaded->waits_raw + (size_t)index * 4u);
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
    if (loaded->plan_cache != NULL && index < loaded->plan_cache->access_count) {
        *out = loaded->plan_cache->accesses[index];
        return LITENPU_OK;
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

/* View Build + Accounting ---------------------------------------------------------------------- */

static void lp_ld_build_views(
    const uint8_t       *pkg,
    uint32_t             pkg_bytes,
    lp_loaded_package_t *out)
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
    uint64_t         model_bytes = 0ULL;
    uint64_t         workspace_bytes = 0ULL;
    lp_loaded_package_t view;

    lp_ldi_zero_bytes(&view, sizeof(view));
    lp_ldi_unpack_header(pkg, &view.header);
    sec_count = view.header.section_count;
    for (i = 0u; i < sec_count; ++i) {
        lp_ldi_unpack_section(pkg + view.header.directory_offset +
                              (size_t)i * view.header.directory_entry_size,
                              &sections[i]);
    }
    exec_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                     LP_SECTION_ID_EXEC_PLAN, &exec_size, NULL);
    tensors_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                        LP_SECTION_ID_TENSORS, &tensors_size,
                                        NULL);
    steps_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                      LP_SECTION_ID_STEPS, &steps_size, NULL);
    buffers_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                        LP_SECTION_ID_BUFFERS, &buffers_size,
                                        NULL);
    templates_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                          LP_SECTION_ID_TEMPLATES,
                                          &templates_size, NULL);
    relocs_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                       LP_SECTION_ID_RELOCS, &relocs_size,
                                       NULL);
    names_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                      LP_SECTION_ID_NAMES, &names_size, NULL);
    constants_raw = lp_ldi_locate_section(pkg, sections, sec_count,
                                          LP_SECTION_ID_CONSTANTS,
                                          &constants_size, NULL);
    lp_ldi_unpack_plan_header(exec_raw, &view.plan);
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
    (void)exec_size;
    (void)tensors_size;
    (void)steps_size;
    (void)buffers_size;
    (void)relocs_size;

    for (i = 0u; i < view.buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint64_t slot_bytes;
        lp_ldi_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES,
                             &b);
        slot_bytes = b.size * (uint64_t)b.copies;
        if (b.owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
            b.owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT) {
            model_bytes += slot_bytes;
        } else {
            workspace_bytes += slot_bytes;
        }
    }
    model_bytes += (uint64_t)view.templates_bytes +
                   (uint64_t)view.reloc_count * (uint64_t)LP_RELOC_BYTES;
    view.model_resident_bytes = model_bytes;
    view.workspace_bytes = workspace_bytes;
    view.onchip_required_bytes = view.plan.total_onchip_bytes;
    *out = view;
}

/* Public Loader Entry -------------------------------------------------------------------------- */

int lp_pkg_load_and_validate_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_loaded_package_t               *out,
    lp_load_diag_t                    *diag)
{
    const uint8_t *pkg = (const uint8_t *)pkg_data;
    lp_load_diag_t local_diag;
    lp_load_diag_t *d = (diag != NULL) ? diag : &local_diag;
    int            rc;

    lp_ld_diag_reset(d);
    if (out != NULL) {
        lp_ldi_zero_bytes(out, sizeof(*out));
    }
    if (pkg == NULL || out == NULL || ctx == NULL) {
        d->code = LITENPU_ERR_NULL_PTR;
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_plan_validate_v6_package_ctx_diag(pkg, pkg_bytes, ctx, d);
    if (rc != LITENPU_OK) {
        lp_ldi_zero_bytes(out, sizeof(*out));
        d->code = rc;
        return rc;
    }
    lp_ld_build_views(pkg, pkg_bytes, out);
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

static uint32_t lp_ld_desc_space_slot(uint32_t w15, uint32_t slot)
{
    switch (slot) {
    case 0u:
        return lp_hwd_get_addr_space_cfg_in_space(w15);
    case 1u:
        return lp_hwd_get_addr_space_cfg_weight_space(w15);
    case 2u:
        return lp_hwd_get_addr_space_cfg_epi_space(w15);
    case 3u:
        return lp_hwd_get_addr_space_cfg_out_space(w15);
    case 4u:
        return lp_hwd_get_addr_space_cfg_in2_space(w15);
    case 5u:
        return lp_hwd_get_addr_space_cfg_lut_space(w15);
    default:
        return 0u;
    }
}

static int lp_ld_reloc32_space(const uint8_t *desc, uint32_t intra, uint32_t *space_out)
{
    uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);

    if (intra == LP_HWD_FIELD_IN_BASE_OFFSET) {
        *space_out = lp_hwd_get_addr_space_cfg_in_space(w15);
    } else if (intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET) {
        *space_out = lp_hwd_get_addr_space_cfg_weight_space(w15);
    } else if (intra == LP_HWD_FIELD_EPI_BASE_OFFSET) {
        *space_out = lp_hwd_get_addr_space_cfg_epi_space(w15);
    } else if (intra == LP_HWD_FIELD_OUT_BASE_OFFSET) {
        *space_out = lp_hwd_get_addr_space_cfg_out_space(w15);
    } else if (intra == LP_HWD_FIELD_IN2_BASE_OFFSET) {
        *space_out = lp_hwd_get_addr_space_cfg_in2_space(w15);
    } else if (intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET) {
        /* `in2_stride` carries the LUT base pointer in fused-LUT modes (engine w15[17:15]). */
        *space_out = lp_hwd_get_addr_space_cfg_lut_space(w15);
    } else {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

static bool lp_ld_add_reloc_bias(
    uint64_t  base,
    uint64_t  offset,
    int64_t   bias,
    uint64_t *value_out)
{
    uint64_t sum;
    uint64_t mag;

    if (base > UINT64_MAX - offset) {
        return false;
    }
    sum = base + offset;
    if (bias < 0) {
        /* Compute |bias| without negating INT64_MIN (C99 UB). */
        mag = (uint64_t)(-(bias + 1)) + 1ULL;
        if (sum < mag) {
            return false;
        }
        *value_out = sum - mag;
        return true;
    }
    mag = (uint64_t)bias;
    if (sum > UINT64_MAX - mag) {
        return false;
    }
    *value_out = sum + mag;
    return true;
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
    uint32_t desc_off = desc_index * LP_HWD_BYTES;
    const uint8_t *desc = templates + desc_off;
    uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
    uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
    uint32_t slot = (uint32_t)rel->bo_slot;
    const lp_slot_binding_t *b;
    uint64_t value;

    if (slot >= binding_count || bindings == NULL || bindings[slot].valid == 0u) {
        *lhs_out = slot;
        *rhs_out = binding_count;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    b = &bindings[slot];
    if (b->space_id > (uint8_t)LP_HWD_SPACE_ONCHIP) {
        *lhs_out = LP_HWD_SPACE_ONCHIP;
        *rhs_out = b->space_id;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (rel->width == (uint8_t)LP_RELOC_WIDTH_32) {
        uint32_t intra = (uint32_t)(rel->template_byte_offset % LP_HWD_BYTES);
        uint32_t space = 0u;
        int rc;
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            *lhs_out = LP_HWD_DESC_OPCODE_TILE;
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
            if (!lp_ld_add_reloc_bias(b->window_offset, 0ULL,
                                      b->reloc_bias, &value)) {
                *lhs_out = 0xFFFFFFFFu;
                *rhs_out = 0xFFFFFFFFu;
                return LITENPU_ERR_BAD_PACKAGE;
            }
        } else if (rel->kind == (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET) {
            if (!lp_ld_add_reloc_bias(b->window_offset,
                                      (uint64_t)rel->bo_byte_offset,
                                      b->reloc_bias, &value)) {
                *lhs_out = 0xFFFFFFFFu;
                *rhs_out = 0xFFFFFFFFu;
                return LITENPU_ERR_BAD_PACKAGE;
            }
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
        uint32_t space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            *lhs_out = LP_HWD_DESC_OPCODE_OP_SET_BASE;
            *rhs_out = opcode;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (space > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
            *lhs_out = LP_HWD_MAX_SET_BASE_SPACE_ID;
            *rhs_out = space;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (b->space_id > (uint8_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
            *lhs_out = LP_HWD_MAX_SET_BASE_SPACE_ID;
            *rhs_out = b->space_id;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (space != (uint32_t)b->space_id) {
            *lhs_out = space;
            *rhs_out = b->space_id;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        /*
         * OP_SET_BASE establishes the space base; direct-override rebasing is
         * applied once to width-32 TILE offsets (hardware/mock computes
         * `base + tile_offset`). Keep the preserved base (plus any structural
         * BASE_PLUS_OFFSET window delta) free of `reloc_bias`.
         */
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
    uint32_t       first_set_base[LP_HWD_MAX_SET_BASE_SPACE_ID + 1u];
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
        pkg->templates_bytes % LP_HWD_BYTES != 0u ||
        pkg->templates_bytes > LP_MAX_TEMPLATES_BYTES ||
        pkg->reloc_count > LP_MAX_RELOCS ||
        pkg->plan.template_count != pkg->templates_bytes / LP_HWD_BYTES) {
        d->code = LITENPU_ERR_BAD_PACKAGE;
        return LITENPU_ERR_BAD_PACKAGE;
    }
    template_count = pkg->templates_bytes / LP_HWD_BYTES;
    reloc_count = pkg->reloc_count;
    buffer_count = pkg->buffer_count;
    for (i = 0u; i <= LP_HWD_MAX_SET_BASE_SPACE_ID; ++i) {
        first_set_base[i] = LP_LOAD_INDEX_NONE;
    }
    /* Scan template descriptors for OP_SET_BASE space/precedence metadata. */
    for (i = 0u; i < template_count; ++i) {
        const uint8_t *desc = pkg->templates_raw + (size_t)i * LP_HWD_BYTES;
        uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode > (uint32_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_TEMPLATES;
            d->tile_index = i;
            d->field_offset = lp_ld_pkg_offset(pkg, desc) +
                              LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET;
            d->expected = LP_HWD_DESC_OPCODE_OP_NOP_FENCE;
            d->actual = opcode;
            return LITENPU_ERR_BAD_PACKAGE;
        }
        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint32_t space = lp_hwd_get_addr_space_cfg_op_space_id(w15);
            if (space > (uint32_t)LP_HWD_MAX_SET_BASE_SPACE_ID) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_TEMPLATES;
                d->tile_index = i;
                d->field_offset = lp_ld_pkg_offset(pkg, desc) +
                                  LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET;
                d->expected = LP_HWD_MAX_SET_BASE_SPACE_ID;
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
        const uint8_t *desc = pkg->templates_raw + (size_t)i * LP_HWD_BYTES;
        uint32_t w15 = lp_hwd_load_le32(desc + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
        if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            continue;
        }
        for (s = 0u; s < 6u; ++s) {
            uint32_t space = lp_ld_desc_space_slot(w15, s);
            if (space == LP_HWD_SPACE_RAW ||
                space > LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX) {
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
        desc_index = rel.template_byte_offset / LP_HWD_BYTES;
        /* Duplicate/overlap check. */
        for (j = i + 1u; j < reloc_count; ++j) {
            const uint8_t *pj = pkg->relocs_raw + (size_t)j * LP_RELOC_BYTES;
            uint64_t sj = (uint64_t)lp_ldi_rd32(
                pj + LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET);
            uint64_t ej = sj + (uint64_t)(
                (uint32_t)pj[LP_RELOC_OFFSET_WIDTH] / 8u);
            if ((uint64_t)rel.template_byte_offset < ej && sj < end) {
                d->code = LITENPU_ERR_BAD_PACKAGE;
                d->section_id = LP_SECTION_ID_RELOCS;
                d->tile_index = (uint32_t)(sj / LP_HWD_BYTES);
                d->field_offset = lp_ld_pkg_offset(pkg, pj);
                d->expected = end;
                d->actual = sj;
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
        /* Ownership check (uses the immutable decoded plan cache when attached). */
        for (j = 0u; j < pkg->step_count; ++j) {
            lp_step_t step;
            int src = lp_load_read_step(pkg, j, &step);
            if (src != LITENPU_OK) {
                d->code = src;
                return src;
            }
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
        intra = rel.template_byte_offset % LP_HWD_BYTES;
        if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
            int allowed = (intra == LP_HWD_FIELD_IN_BASE_OFFSET ||
                           intra == LP_HWD_FIELD_WEIGHT_BASE_OFFSET ||
                           intra == LP_HWD_FIELD_EPI_BASE_OFFSET ||
                           intra == LP_HWD_FIELD_OUT_BASE_OFFSET ||
                           intra == LP_HWD_FIELD_IN2_BASE_OFFSET ||
                           intra == LP_HWD_FIELD_IN2_STRIDE_OFFSET);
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
                                      (size_t)desc_index * LP_HWD_BYTES;
                uint32_t rel_space = 0u;
                if (lp_ld_reloc32_space(desc, intra, &rel_space) == LITENPU_OK &&
                    rel_space <= LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX &&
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
        } else if (intra != LP_HWD_FIELD_IN_BASE_OFFSET) {
            d->code = LITENPU_ERR_BAD_PACKAGE;
            d->section_id = LP_SECTION_ID_RELOCS;
            d->step_index = owner_step;
            d->tile_index = desc_index;
            d->field_offset = lp_ld_pkg_offset(pkg, p) +
                              LP_RELOC_OFFSET_TEMPLATE_BYTE_OFFSET;
            d->expected = LP_HWD_FIELD_IN_BASE_OFFSET;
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
        desc_index = rel.template_byte_offset / LP_HWD_BYTES;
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
            lp_hwd_store_le32(template_copy + rel.template_byte_offset,
                              (uint32_t)value);
        } else {
            lp_ldi_wr64(template_copy + rel.template_byte_offset, value);
        }
    }
    return LITENPU_OK;
}
