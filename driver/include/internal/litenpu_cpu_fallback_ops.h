/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private declarations shared between `litenpu_cpu_fallback.c` and
 * `litenpu_cpu_fallback_ops.c`. Not a public API.
 *
 * Freestanding C99: no allocation, no POSIX/libc I/O, no mutable global state,
 * no dynamic hooks/callbacks, and no 64-bit `/` or `%` operations.
 */

#ifndef LITENPU_DRV_CPU_FALLBACK_OPS_H
#define LITENPU_DRV_CPU_FALLBACK_OPS_H

#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Frozen execution layout context shared by CPU fallback operator math.
 *
 * The plan executor builds this context from validated frozen v6 plan tensor
 * descriptors, frozen Step accesses and frozen package `hw_geometry` via the
 * pure `lp_layout_*` primitives. Operators consume these layout views and
 * frozen padded/tile geometry facts directly; they never inspect hardware caps
 * or reconstruct row strides, tile padding or tail geometry at runtime.
 */
typedef struct {
    lp_layout_matrix_t in1;
    lp_layout_matrix_t in2;
    lp_layout_matrix_t out;
    lp_layout_matrix_t where_y;
    uint32_t           m_padded;
    uint32_t           n_padded;
    uint32_t           k_padded;
    uint32_t           tile_m;
    uint32_t           tile_n;
    uint32_t           tile_k;
    uint32_t           simd_k;
    uint32_t           lanes_n;
    uint32_t           dma_bytes;
    uint32_t           groups;
    uint32_t           group_padded_cols;
    uint32_t           group_valid_cols;
    uint32_t           group_tiles;
} litenpu_cpu_exec_layout_t;

/* Shared Byte, Fixed-Point & Weight Helpers (defined in litenpu_cpu_fallback.c) ---------------- */

void cf_memcpy(void *dst, const void *src, size_t n);
void cf_memset(void *dst, uint8_t val, size_t n);
uint32_t cf_load_le32(const uint8_t *p);
void cf_store_le32(uint8_t *p, uint32_t v);
uint64_t cf_udiv64(uint64_t num, uint64_t den, uint64_t *rem_out);
litenpu_channel_epilogue_t cf_load_epilogue(const void *ptr);
int32_t cf_decode_elem(uint8_t raw_byte, bool is_u8);
int8_t cf_requantize_scalar(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int8_t  out_zp,
    int16_t clamp_min,
    int16_t clamp_max);
uint8_t cf_requantize_to_byte(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int32_t out_zp_val,
    int32_t clamp_min,
    int32_t clamp_max);
uint64_t cf_isqrt_u64(uint64_t n);
int32_t cf_decode_nibble_s4(uint8_t nib_u4, bool is_u4);
void cf_decode_group_param_u16(const uint8_t *p, uint32_t *g_mult_out, int32_t *g_wzp_out);
void cf_setup_out_quant(
    const litenpu_cpu_op_desc_t *op,
    bool                        *out_is_u8,
    int8_t                      *zp_s8,
    int16_t                     *cmin_s,
    int16_t                     *cmax_s);
uint8_t cf_out_tail_byte(const litenpu_cpu_op_desc_t *op);
litenpu_channel_epilogue_t cf_get_epi(const litenpu_cpu_op_desc_t *op, uint32_t idx);
bool cf_is_w4_dtype(litenpu_dtype_t dt);
bool cf_is_valid_act_dtype(litenpu_dtype_t dt);
bool cf_is_valid_w_dtype(litenpu_dtype_t dt);
/* Shared pre-LUT dtype helper (defined in litenpu_cpu_fallback_ops.c). */
litenpu_dtype_t cf_effective_pre_dt(const litenpu_cpu_op_desc_t *op);

/* Secondary Operator Fallbacks (defined in litenpu_cpu_fallback_ops.c) ------------------------- */

int cf_exec_concat(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_slice(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_pad(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_resize_nearest(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_conv_transpose2d(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_flatten_reshape(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_argmax(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_resize_bilinear(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_depth_to_space(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_groupnorm(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_reduce_op(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_where_select(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_prelu(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);
int cf_exec_norm(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay, bool subtract_mean);
int cf_exec_softmax(const litenpu_cpu_op_desc_t *op, const litenpu_cpu_exec_layout_t *lay);

/* Legacy direct-API layout preparation (defined in litenpu_cpu_step.c) and internal dispatch. */
int litenpu_cpu_exec_prepare_layout(
    const litenpu_cpu_op_desc_t *op,
    litenpu_cpu_exec_layout_t   *lay);
int cf_exec_op_with_layout(
    const litenpu_cpu_op_desc_t       *op,
    const litenpu_cpu_exec_layout_t   *lay);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_CPU_FALLBACK_OPS_H */
