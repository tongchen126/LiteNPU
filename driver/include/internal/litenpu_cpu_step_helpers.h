/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private internal declarations shared by `litenpu_cpu_step.c` and its split
 * sibling `litenpu_cpu_step_helpers.c`. Not part of the public driver API.
 */

#ifndef LITENPU_DRV_CPU_STEP_HELPERS_H
#define LITENPU_DRV_CPU_STEP_HELPERS_H

#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_plan_decode.h"
#include "litenpu_cpu_step.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CS_OPERAND_SLOT_ANY 0xFFFFu

/* Low-Level Freestanding Helpers */

void cs_zero(void *dst, size_t n);

int32_t cs_i8_from_u8(uint8_t u);

int cs_mul_u32(uint32_t a, uint32_t b, uint32_t *out);

int cs_mul_u32_3(uint32_t a, uint32_t b, uint32_t c, uint32_t *out);

const uint8_t *cs_lut_ptr(
    const lp_op_record_t *rec,
    const uint8_t        *epi_base,
    uint32_t              epi_rec_bytes);

void cs_unpack_kernel_5b(
    const lp_op_record_t *rec,
    uint32_t             *kh_out,
    uint32_t             *kw_out,
    uint32_t             *sh_out,
    uint32_t             *sw_out);

/* Slot / Span Validation Helpers */

int cs_ptr_at(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    const uint8_t               **ptr_out);

int cs_check_span(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    uint64_t                      need,
    int                           require_ptr);

int cs_check_rows(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      off,
    uint32_t                      rows,
    uint32_t                      cols,
    uint32_t                      row_stride_elems,
    uint32_t                      elem_bytes,
    int                           tail_fill,
    int                           require_ptr);

int cs_check_epi_common(
    const litenpu_cpu_step_ctx_t *ctx,
    const lp_op_record_t         *rec,
    uint32_t                      read_bytes,
    uint32_t                      lut_base_bytes,
    int                           require_ptr);

int cs_check_weights(
    const litenpu_cpu_step_ctx_t *ctx,
    const lp_op_record_t         *rec,
    uint64_t                      need,
    int                           require_ptr);

/*
 * Mechanical frozen-descriptor operand resolution (ADR-0011 §7 / B-05):
 * resolves one CPU-step operand exclusively from the validated v6 plan tensor
 * descriptors + frozen step accesses and the OpRecord's frozen operand shape.
 *
 * The resolver performs deterministic exact frozen-key lookup, never heuristic
 * candidate ranking or flag-derived stride reconstruction:
 *   - tensor dtype must equal `dtype_code` (or, with `dtype_any`, every matching
 *     descriptor must agree on dtype);
 *   - descriptor `offset_bytes` and one memory span `(slot, byte_offset)` must
 *     match exactly (`slot == CS_OPERAND_SLOT_ANY` requires one unique slot);
 *   - when `ctx->step` is present, the frozen step access list must contain a
 *     matching `(slot, byte_offset, byte_len)` span with the required access
 *     mode (READ/RW or WRITE/RW);
 *   - an exact logical-shape descriptor match (`dims == (rows, cols)`) is the
 *     authoritative frozen linkage; if none exists, a physical frozen descriptor
 *     view whose row stride and span cover the operand is accepted only when all
 *     covering descriptors at that frozen span agree on dtype/layout/row stride;
 *   - every accepted descriptor must agree on dtype, layout kind, row stride and
 *     span length. Ambiguity, inconsistent aliases, missing descriptors, or
 *     missing/invalid spans return deterministic `LITENPU_ERR_BAD_PLAN`.
 */
typedef struct {
    uint8_t  layout_kind;
    uint8_t  dtype;
    uint16_t slot;
    uint32_t elem_bytes;
    uint32_t row_stride_bytes;
    uint32_t row_stride_elems;
    uint32_t rows;
    uint32_t cols;
    uint32_t byte_offset;
    uint32_t span_len;
} cs_operand_layout_t;

int cs_resolve_operand_layout(
    const litenpu_cpu_step_ctx_t *ctx,
    uint16_t                      slot,
    uint32_t                      byte_offset,
    int                           dtype_any,
    uint8_t                       dtype_code,
    uint32_t                      rows,
    uint32_t                      cols,
    uint8_t                       required_access_mode,
    cs_operand_layout_t          *out);

/*
 * Return 1 iff `rec` is a FLATTEN_RESHAPE flagged IN_PLACE_ALIAS whose resolved
 * input/output descriptors prove byte-identical physical row geometry (same slot,
 * offset, element mapping and row stride), so skipping the copy is a true no-op.
 * Padded-row/stride compaction steps resolve to non-identical layouts and return 0.
 */
int cs_flatten_identity_view(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx);

/* Dedicated Specialized Paths */

int cs_exec_slice(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op);

int cs_exec_flatten(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op);

int cs_exec_quant_boundary(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_CPU_STEP_HELPERS_H */
