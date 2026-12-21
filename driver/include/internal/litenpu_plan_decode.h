/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 zero-allocation v6 CONSTANTS wire decoders (pure unpackers):
 *   - 64-byte LCP2 CONSTANTS header (`lp_constants_header_t`),
 *   - 128-byte OpRecord (`lp_op_record_t`, magic "LOP1", version 1),
 *   - 128-byte GemmParams (`lp_gemm_params_t`, version 1),
 *   - 32-byte ComputePayload (`lp_compute_payload_t` from `litenpu_plan.h`).
 *
 * Freestanding C99 discipline: no allocation, no POSIX/libc I/O, no mutable
 * global state, no dynamic hooks/callbacks, and no 64-bit `/` or `%` operations.
 * All wire bytes are decoded through unaligned little-endian byte loads; no wire
 * byte is accessed via an unaligned struct cast.
 *
 * The five package validator owner modules (`litenpu_plan_validator*.c`) perform
 * all load-time LCP2/OpRecord/ComputePayload/GemmParams validation. These decoders only
 * unpack already-validated wire records and keep defensive pointer/bounds
 * checks so malformed/truncated inputs never read out of bounds.
 */

#ifndef LITENPU_DRV_PLAN_DECODE_H
#define LITENPU_DRV_PLAN_DECODE_H

#include "litenpu_types.h"
#include "litenpu_plan_contract_gen.h"
#include "litenpu_plan.h"
#include "litenpu_plan_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen Wire Constants (generated contract aliases; legacy LP_DEC_* names retained) ----------- */

#ifndef LP_DEC_CONSTANTS_MAGIC
#define LP_DEC_CONSTANTS_MAGIC        LP_CONSTANTS_MAGIC
#define LP_DEC_CONSTANTS_VERSION      LP_CONSTANTS_VERSION
#define LP_DEC_CONSTANTS_HEADER_BYTES LP_CONSTANTS_HEADER_BYTES
#define LP_DEC_CONSTANTS_ALIGNMENT    LP_CONSTANTS_ALIGNMENT
#endif

#ifndef LP_DEC_OP_RECORD_MAGIC
#define LP_DEC_OP_RECORD_MAGIC        LP_OP_RECORD_MAGIC
#define LP_DEC_OP_RECORD_VERSION      LP_OP_RECORD_VERSION
#define LP_DEC_OP_RECORD_BYTES        LP_OP_RECORD_BYTES
#define LP_DEC_OP_RECORD_USED_BYTES   LP_OP_RECORD_USED_BYTES
#define LP_DEC_OP_RECORD_TAIL_BYTES   LP_OP_RECORD_TAIL_BYTES
#define LP_DEC_OP_RECORD_SLOT_NONE    LP_OP_RECORD_SLOT_NONE
#define LP_DEC_OP_RECORD_SLOT_MAX     LP_OP_RECORD_SLOT_MAX
#endif

#ifndef LP_DEC_GEMM_PARAMS_VERSION
#define LP_DEC_GEMM_PARAMS_VERSION    LP_GEMM_PARAMS_VERSION
#define LP_DEC_GEMM_PARAMS_BYTES      LP_GEMM_PARAMS_BYTES
#define LP_DEC_EPILOGUE_RECORD_BYTES  LP_EPILOGUE_RECORD_BYTES
#define LP_DEC_GEMM_FLAG_PER_CHANNEL         LP_GEMM_PARAMS_FLAG_PER_CHANNEL
#define LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR LP_GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR
#define LP_DEC_GEMM_FLAG_ASYM_WEIGHT_ZP      LP_GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP
#define LP_DEC_GEMM_FLAG_TAIL_FROZEN         LP_GEMM_PARAMS_FLAG_TAIL_FROZEN
#define LP_DEC_GEMM_FLAG_ALL_MASK            LP_GEMM_PARAMS_FLAG_ALL_MASK
#endif

#ifndef LP_DEC_PAYLOAD_OP_KIND_GEMM
#define LP_DEC_PAYLOAD_OP_KIND_GEMM   LP_PAYLOAD_OP_KIND_GEMM
#define LP_DEC_PAYLOAD_FLAG_PER_CHANNEL        LP_PAYLOAD_FLAG_PER_CHANNEL
#define LP_DEC_PAYLOAD_FLAG_CANONICAL_WEIGHTS  LP_PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS
#define LP_DEC_PAYLOAD_ACT_TYPE_SHIFT          LP_PAYLOAD_ACT_TYPE_SHIFT
#define LP_DEC_PAYLOAD_ACT_TYPE_MASK           LP_PAYLOAD_ACT_TYPE_MASK
#define LP_DEC_PAYLOAD_FLAG_ALL_MASK           LP_PAYLOAD_FLAG_ALL_MASK
#endif

/* Decoded Host Structs (field names match compiler `plan_payload.py` records) ------------------ */

/* 64-byte LCP2 CONSTANTS header (little-endian wire `16 x u32`). */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t record_count;
    uint32_t weights_offset;
    uint32_t weights_size;
    uint32_t epilogue_offset;
    uint32_t epilogue_size;
    uint32_t params_offset;
    uint32_t params_size;
    uint32_t aux_offset;
    uint32_t aux_size;
    uint32_t op_records_offset;
    uint32_t op_records_size;
    uint32_t io_records_offset;
    uint32_t io_records_size;
    uint32_t total_size;
} lp_constants_header_t;

LITENPU_STATIC_ASSERT(sizeof(lp_constants_header_t) == LP_CONSTANTS_HEADER_BYTES,
                      lp_constants_header_bytes);

/*
 * Decoded 128-byte "LOP1" OpRecord host representation.
 * Field names/order/semantics match compiler `plan_payload.OpRecord`; the
 * trailing 44 reserved wire bytes are validated as zero by the validator.
 */
typedef struct {
    uint32_t magic;
    uint16_t version;
    uint8_t  op_type;
    uint8_t  act_type;
    uint8_t  in_dtype;
    uint8_t  w_dtype;
    uint16_t out_dtype;
    uint16_t layer_flags;
    uint16_t reserved_u16;
    uint16_t in_h;
    uint16_t in_w;
    uint16_t in_c;
    uint16_t out_h;
    uint16_t out_w;
    uint16_t out_c;
    uint16_t m_padded;
    uint16_t n_padded;
    uint16_t k_padded;
    uint16_t kernel_packed;
    uint16_t input_slot;
    uint16_t input2_slot;
    uint16_t output_slot;
    uint16_t weight_slot;
    uint16_t epilogue_slot;
    uint16_t reserved_slot;
    uint32_t in_arena_off;
    uint32_t in2_arena_off;
    uint32_t out_arena_off;
    uint32_t weight_pkg_off;
    uint32_t epilogue_pkg_off;
    uint32_t pads_packed;
    int16_t  clamp_min;
    int16_t  clamp_max;
    int8_t   in_zp;
    int8_t   out_zp;
    uint8_t  param0;
    uint8_t  param1;
    uint8_t  param2;
    uint8_t  param3;
    uint8_t  param4;
    uint8_t  param5;
    uint8_t  reserved_tail[LP_OP_RECORD_TAIL_BYTES];
} lp_op_record_t;

LITENPU_STATIC_ASSERT(sizeof(lp_op_record_t) == LP_OP_RECORD_BYTES,
                      lp_op_record_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, reserved_tail) ==
                      LP_OP_RECORD_USED_BYTES,
                      lp_op_record_off_tail);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, out_dtype) == LP_OP_RECORD_OFFSET_OUT_DTYPE,
                      lp_op_record_off_out_dtype);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, layer_flags) == LP_OP_RECORD_OFFSET_LAYER_FLAGS,
                      lp_op_record_off_flags);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_h) == LP_OP_RECORD_OFFSET_IN_H,
                      lp_op_record_off_in_h);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, input_slot) == LP_OP_RECORD_OFFSET_INPUT_SLOT,
                      lp_op_record_off_input_slot);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_arena_off) == LP_OP_RECORD_OFFSET_IN_ARENA_OFF,
                      lp_op_record_off_in_arena);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, clamp_min) == LP_OP_RECORD_OFFSET_CLAMP_MIN,
                      lp_op_record_off_clamp_min);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_zp) == LP_OP_RECORD_OFFSET_IN_ZP,
                      lp_op_record_off_in_zp);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, param0) == LP_OP_RECORD_OFFSET_PARAM0,
                      lp_op_record_off_param0);

/* 128-byte frozen GemmParams record (little-endian wire layout). */
typedef struct {
    uint32_t version;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t m_padded;
    uint32_t n_padded;
    uint32_t k_padded;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t k_tiles;
    uint32_t tile_count;
    uint16_t tile_m;
    uint16_t tile_n;
    uint16_t tile_k;
    uint16_t simd_k;
    uint16_t flags;
    uint16_t reserved_u16;
    uint8_t  in_dtype;
    uint8_t  w_dtype;
    uint8_t  out_dtype;
    uint8_t  act_type;
    uint8_t  reserved_u8_0;
    uint8_t  reserved_u8_1;
    uint8_t  reserved_u8_2;
    uint8_t  reserved_u8_3;
    int32_t  in_zp;
    int32_t  out_zp;
    int32_t  clamp_min;
    int32_t  clamp_max;
    uint32_t weight_offset;
    uint32_t weight_bytes;
    uint32_t weight_row_stride_bytes;
    uint32_t epilogue_offset;
    uint32_t epilogue_count;
    uint32_t epilogue_record_bytes;
    uint32_t weight_scale_ref;
    uint32_t weight_scale_count;
    uint32_t weight_zp_ref;
    uint32_t weight_zp_count;
    uint32_t in_scale_ref;
    uint32_t out_scale_ref;
} lp_gemm_params_t;

LITENPU_STATIC_ASSERT(sizeof(lp_gemm_params_t) == LP_GEMM_PARAMS_BYTES,
                      lp_gemm_params_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, tile_m) == LP_GEMM_PARAMS_OFFSET_TILE_M,
                      lp_gemm_params_off_tile_m);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, in_dtype) == LP_GEMM_PARAMS_OFFSET_IN_DTYPE,
                      lp_gemm_params_off_in_dtype);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, in_zp) == LP_GEMM_PARAMS_OFFSET_IN_ZP,
                      lp_gemm_params_off_in_zp);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, weight_offset) == LP_GEMM_PARAMS_OFFSET_WEIGHT_OFFSET,
                      lp_gemm_params_off_weight_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, out_scale_ref) == LP_GEMM_PARAMS_OFFSET_OUT_SCALE_REF,
                      lp_gemm_params_off_out_scale_ref);

/* Shared Inline Pure Wire Unpackers ------------------------------------------------------------ */

static inline uint16_t lp_dec_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t lp_dec_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline int32_t lp_dec_rd_i32(const uint8_t *p)
{
    uint32_t u = lp_dec_rd32(p);
    if (u <= 0x7FFFFFFFu) {
        return (int32_t)u;
    }
    return -(int32_t)(~u) - 1;
}

static inline int16_t lp_dec_rd_i16(const uint8_t *p)
{
    uint16_t u = lp_dec_rd16(p);
    if (u <= 0x7FFFu) {
        return (int16_t)u;
    }
    return (int16_t)(-(int32_t)(~u & 0xFFFFu) - 1);
}

static inline int8_t lp_dec_rd_i8(uint8_t u)
{
    if (u <= 0x7Fu) {
        return (int8_t)u;
    }
    return (int8_t)(-(int32_t)(~u & 0xFFu) - 1);
}

static inline void lp_dec_zero_bytes(void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    size_t   i;

    for (i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

/* Unpack raw little-endian fields (caller guarantees >= record byte length). */
static inline void lp_dec_unpack_constants_header(
    const uint8_t        *raw,
    lp_constants_header_t *out)
{
    lp_dec_zero_bytes(out, sizeof(*out));
    out->magic             = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_MAGIC);
    out->version           = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_VERSION);
    out->record_count      = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_RECORD_COUNT);
    out->weights_offset    = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_OFFSET);
    out->weights_size      = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_SIZE);
    out->epilogue_offset   = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_EPILOGUE_OFFSET);
    out->epilogue_size     = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_EPILOGUE_SIZE);
    out->params_offset     = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_PARAMS_OFFSET);
    out->params_size       = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_PARAMS_SIZE);
    out->aux_offset        = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_AUX_OFFSET);
    out->aux_size          = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_AUX_SIZE);
    out->op_records_offset = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_OP_RECORDS_OFFSET);
    out->op_records_size   = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_OP_RECORDS_SIZE);
    out->io_records_offset = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_OFFSET);
    out->io_records_size   = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_SIZE);
    out->total_size        = lp_dec_rd32(raw + LP_CONSTANTS_HEADER_OFFSET_TOTAL_SIZE);
}

static inline void lp_dec_unpack_op_record(
    const uint8_t  *raw,
    lp_op_record_t *out)
{
    uint32_t i;

    lp_dec_zero_bytes(out, sizeof(*out));
    out->magic            = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_MAGIC);
    out->version          = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_VERSION);
    out->op_type          = raw[LP_OP_RECORD_OFFSET_OP_TYPE];
    out->act_type         = raw[LP_OP_RECORD_OFFSET_ACT_TYPE];
    out->in_dtype         = raw[LP_OP_RECORD_OFFSET_IN_DTYPE];
    out->w_dtype          = raw[LP_OP_RECORD_OFFSET_W_DTYPE];
    out->out_dtype        = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_OUT_DTYPE);
    out->layer_flags      = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_LAYER_FLAGS);
    out->reserved_u16     = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_RESERVED_U16);
    out->in_h             = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_IN_H);
    out->in_w             = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_IN_W);
    out->in_c             = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_IN_C);
    out->out_h            = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_OUT_H);
    out->out_w            = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_OUT_W);
    out->out_c            = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_OUT_C);
    out->m_padded         = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_M_PADDED);
    out->n_padded         = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_N_PADDED);
    out->k_padded         = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_K_PADDED);
    out->kernel_packed    = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_KERNEL_PACKED);
    out->input_slot       = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_INPUT_SLOT);
    out->input2_slot      = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_INPUT2_SLOT);
    out->output_slot      = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_OUTPUT_SLOT);
    out->weight_slot      = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_WEIGHT_SLOT);
    out->epilogue_slot    = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_EPILOGUE_SLOT);
    out->reserved_slot    = lp_dec_rd16(raw + LP_OP_RECORD_OFFSET_RESERVED_SLOT);
    out->in_arena_off     = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_IN_ARENA_OFF);
    out->in2_arena_off    = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_IN2_ARENA_OFF);
    out->out_arena_off    = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_OUT_ARENA_OFF);
    out->weight_pkg_off   = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_WEIGHT_PKG_OFF);
    out->epilogue_pkg_off = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_EPILOGUE_PKG_OFF);
    out->pads_packed      = lp_dec_rd32(raw + LP_OP_RECORD_OFFSET_PADS_PACKED);
    out->clamp_min        = lp_dec_rd_i16(raw + LP_OP_RECORD_OFFSET_CLAMP_MIN);
    out->clamp_max        = lp_dec_rd_i16(raw + LP_OP_RECORD_OFFSET_CLAMP_MAX);
    out->in_zp            = lp_dec_rd_i8(raw[LP_OP_RECORD_OFFSET_IN_ZP]);
    out->out_zp           = lp_dec_rd_i8(raw[LP_OP_RECORD_OFFSET_OUT_ZP]);
    out->param0           = raw[LP_OP_RECORD_OFFSET_PARAM0];
    out->param1           = raw[LP_OP_RECORD_OFFSET_PARAM1];
    out->param2           = raw[LP_OP_RECORD_OFFSET_PARAM2];
    out->param3           = raw[LP_OP_RECORD_OFFSET_PARAM3];
    out->param4           = raw[LP_OP_RECORD_OFFSET_PARAM4];
    out->param5           = raw[LP_OP_RECORD_OFFSET_PARAM5];
    for (i = 0u; i < (uint32_t)LP_OP_RECORD_TAIL_BYTES; ++i) {
        out->reserved_tail[i] = raw[LP_OP_RECORD_USED_BYTES + i];
    }
}

static inline void lp_dec_unpack_gemm_params(
    const uint8_t    *raw,
    lp_gemm_params_t *out)
{
    lp_dec_zero_bytes(out, sizeof(*out));
    out->version                 = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_VERSION);
    out->m                       = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_M);
    out->n                       = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_N);
    out->k                       = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_K);
    out->m_padded                = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_M_PADDED);
    out->n_padded                = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_N_PADDED);
    out->k_padded                = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_K_PADDED);
    out->m_tiles                 = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_M_TILES);
    out->n_tiles                 = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_N_TILES);
    out->k_tiles                 = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_K_TILES);
    out->tile_count              = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_TILE_COUNT);
    out->tile_m                  = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_TILE_M);
    out->tile_n                  = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_TILE_N);
    out->tile_k                  = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_TILE_K);
    out->simd_k                  = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_SIMD_K);
    out->flags                   = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_FLAGS);
    out->reserved_u16            = lp_dec_rd16(raw + LP_GEMM_PARAMS_OFFSET_RESERVED_U16);
    out->in_dtype                = raw[LP_GEMM_PARAMS_OFFSET_IN_DTYPE];
    out->w_dtype                 = raw[LP_GEMM_PARAMS_OFFSET_W_DTYPE];
    out->out_dtype               = raw[LP_GEMM_PARAMS_OFFSET_OUT_DTYPE];
    out->act_type                = raw[LP_GEMM_PARAMS_OFFSET_ACT_TYPE];
    out->reserved_u8_0           = raw[LP_GEMM_PARAMS_OFFSET_RESERVED_U8_0];
    out->reserved_u8_1           = raw[LP_GEMM_PARAMS_OFFSET_RESERVED_U8_1];
    out->reserved_u8_2           = raw[LP_GEMM_PARAMS_OFFSET_RESERVED_U8_2];
    out->reserved_u8_3           = raw[LP_GEMM_PARAMS_OFFSET_RESERVED_U8_3];
    out->in_zp                   = lp_dec_rd_i32(raw + LP_GEMM_PARAMS_OFFSET_IN_ZP);
    out->out_zp                  = lp_dec_rd_i32(raw + LP_GEMM_PARAMS_OFFSET_OUT_ZP);
    out->clamp_min               = lp_dec_rd_i32(raw + LP_GEMM_PARAMS_OFFSET_CLAMP_MIN);
    out->clamp_max               = lp_dec_rd_i32(raw + LP_GEMM_PARAMS_OFFSET_CLAMP_MAX);
    out->weight_offset           = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_OFFSET);
    out->weight_bytes            = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_BYTES);
    out->weight_row_stride_bytes = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_ROW_STRIDE_BYTES);
    out->epilogue_offset         = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_EPILOGUE_OFFSET);
    out->epilogue_count          = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_EPILOGUE_COUNT);
    out->epilogue_record_bytes   = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_EPILOGUE_RECORD_BYTES);
    out->weight_scale_ref        = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_SCALE_REF);
    out->weight_scale_count      = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_SCALE_COUNT);
    out->weight_zp_ref           = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_ZP_REF);
    out->weight_zp_count         = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_WEIGHT_ZP_COUNT);
    out->in_scale_ref            = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_IN_SCALE_REF);
    out->out_scale_ref           = lp_dec_rd32(raw + LP_GEMM_PARAMS_OFFSET_OUT_SCALE_REF);
}

/* Safe Unaligned Little-Endian Wire Decoders --------------------------------------------------- */

/*
 * Pure unpack of one 64-byte LCP2 CONSTANTS header from `raw[0..raw_bytes)`.
 * Semantic header/region validation lives in the five
 * `litenpu_plan_validator*.c` owner modules.
 * Returns LITENPU_OK, NULL_PTR, or BAD_PACKAGE (short buffer).
 */
int lp_decode_constants_header(
    const uint8_t        *raw,
    uint32_t              raw_bytes,
    lp_constants_header_t *out);

/*
 * Pure unpack of the LCP2 header of a validated `lp_loaded_package_t`.
 * Returns LITENPU_OK, NULL_PTR, or BAD_PACKAGE (missing/short SECTION).
 */
int lp_decode_constants_for_package(
    const lp_loaded_package_t *loaded,
    lp_constants_header_t     *out);

/*
 * Pure unpack of one 128-byte OpRecord ("LOP1", version 1) from
 * `raw[0..raw_bytes)`. Field/header/range validation lives in the validator.
 * Returns LITENPU_OK, NULL_PTR, or BAD_PACKAGE (short buffer).
 */
int lp_decode_op_record(
    const uint8_t  *raw,
    uint32_t        raw_bytes,
    lp_op_record_t *out);

/* Read `OpRecord[index]` from the package CONSTANTS `op_records` region. */
int lp_decode_op_record_at(
    const lp_loaded_package_t *loaded,
    uint32_t                   index,
    lp_op_record_t            *out);

/*
 * Read the plan step's `OpRecord[step_index]` from the CONSTANTS table (pure
 * unpack; step-payload mapping/field validation lives in the validator).
 */
int lp_decode_step_op_record(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_op_record_t            *out);

/*
 * Header-reusing variant of `lp_decode_step_op_record`: `hdr` must be the
 * validated LCP2 header for `loaded` (avoids re-decoding constants metadata per
 * step during cache build).
 */
int lp_decode_step_op_record_hdr(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     step_index,
    lp_op_record_t              *out);

/* Pure unpack of 32-byte ComputePayload (`lp_compute_payload_t`). */
int lp_decode_compute_payload(
    const uint8_t         *raw,
    uint32_t               raw_bytes,
    lp_compute_payload_t  *out);

/* Pure decode of the ComputePayload referenced by a GEMM step (defensive range checks). */
int lp_decode_step_compute_payload(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_compute_payload_t      *out);

/* Pure unpack of one 128-byte GemmParams record. */
int lp_decode_gemm_params(
    const uint8_t      *raw,
    uint32_t            raw_bytes,
    lp_gemm_params_t   *out);

/* Pure decode of the GemmParams referenced by a GEMM-payload plan step. */
int lp_decode_step_gemm_params(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_gemm_params_t          *out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_DECODE_H */
