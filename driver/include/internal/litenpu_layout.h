/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 3A pure layout primitives API declarations (ADR-0011 §7). These primitives
 * are typed, deterministic, side-effect-free, and backend/OS independent:
 *   - no global/static mutable state, no allocation, no I/O, no OS/backend calls;
 *   - no dynamic hooks/callbacks or dispatch tables; only closed enums and static
 *     compiled-in behavior;
 *   - all layout/stride/tail/pad/quant decisions are frozen by the compiler in
 *     canonical `lp_tensor_desc_t` / `lp_quant_desc_t` records; runtime executes them
 *     mechanically and never derives geometry/layout from model shapes.
 *
 * These are Phase 3A declarations only; full implementations land in Phase 5.
 */

#ifndef LITENPU_DRV_LAYOUT_H
#define LITENPU_DRV_LAYOUT_H

#include "litenpu_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical descriptor validation (bounds / closed enum / dimensions / quant refs). */
int lp_layout_validate_desc(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes);

/* Copy elements between two canonical descriptors (strided/blocked/padded layouts). */
int lp_layout_copy_strided(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/* Pad tail extents of `dst_desc` (M/N/K tails) with deterministic fill `pad_value`. */
int lp_layout_pad_tail(
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    int32_t                 pad_value);

/* Deterministic transpose between canonical descriptors (layout-kind closed set). */
int lp_layout_transpose(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/* Compact padded/strided rows into canonical compact row-major representation. */
int lp_layout_compact_rows(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc);

/* Deterministic affine/symmetric quantization to canonical output dtype/layout. */
int lp_layout_quantize(
    const int32_t          *src,
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    const lp_quant_desc_t  *quant);

/* Deterministic dequantization from canonical input dtype/layout to INT32. */
int lp_layout_dequantize(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    int32_t                *dst,
    const lp_quant_desc_t  *quant);

/* Deterministic sliding-window im2col using frozen geometry/padding attributes. */
int lp_layout_im2col(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                kh,
    uint32_t                kw,
    uint32_t                stride_h,
    uint32_t                stride_w,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                dil_h,
    uint32_t                dil_w);

/* Deterministic spatial/channel padding using frozen pad values and descriptor extents. */
int lp_layout_pad(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                pad_b,
    uint32_t                pad_r,
    int32_t                 pad_value);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_LAYOUT_H */
