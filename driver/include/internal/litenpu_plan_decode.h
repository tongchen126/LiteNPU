/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 zero-allocation v6 CONSTANTS wire decoders and validators:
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
 * These decoders are intentionally separate from `litenpu_plan_loader.c` (which
 * remains the authoritative package/section/plan loader) and only decode/validate
 * the frozen records stored in the CONSTANTS section for the Phase 5 CPU step
 * mapper.
 */

#ifndef LITENPU_DRV_PLAN_DECODE_H
#define LITENPU_DRV_PLAN_DECODE_H

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_plan_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen Wire Constants ------------------------------------------------------------------------ */

#ifndef LP_DEC_CONSTANTS_MAGIC
#define LP_DEC_CONSTANTS_MAGIC        0x3250434Cu /* "LCP2" little-endian */
#define LP_DEC_CONSTANTS_VERSION      2u
#define LP_DEC_CONSTANTS_HEADER_BYTES 64u
#define LP_DEC_CONSTANTS_ALIGNMENT    64u
#endif

#ifndef LP_DEC_OP_RECORD_MAGIC
#define LP_DEC_OP_RECORD_MAGIC        0x31504F4Cu /* "LOP1" little-endian */
#define LP_DEC_OP_RECORD_VERSION      1u
#define LP_DEC_OP_RECORD_BYTES        128u
#define LP_DEC_OP_RECORD_USED_BYTES   84u
#define LP_DEC_OP_RECORD_TAIL_BYTES   44u
#define LP_DEC_OP_RECORD_SLOT_NONE    0xFFFFu
#define LP_DEC_OP_RECORD_SLOT_MAX     6u
#endif

#ifndef LP_DEC_GEMM_PARAMS_VERSION
#define LP_DEC_GEMM_PARAMS_VERSION    1u
#define LP_DEC_GEMM_PARAMS_BYTES      128u
#define LP_DEC_EPILOGUE_RECORD_BYTES  12u
#define LP_DEC_GEMM_FLAG_PER_CHANNEL          (1u << 0)
#define LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR  (1u << 1)
#define LP_DEC_GEMM_FLAG_ASYM_WEIGHT_ZP       (1u << 2)
#define LP_DEC_GEMM_FLAG_TAIL_FROZEN          (1u << 3)
#define LP_DEC_GEMM_FLAG_ALL_MASK             0x000Fu
#endif

#ifndef LP_DEC_PAYLOAD_OP_KIND_GEMM
#define LP_DEC_PAYLOAD_OP_KIND_GEMM   1u
#define LP_DEC_PAYLOAD_FLAG_PER_CHANNEL           (1u << 0)
#define LP_DEC_PAYLOAD_FLAG_CANONICAL_WEIGHTS     (1u << 1)
#define LP_DEC_PAYLOAD_ACT_TYPE_SHIFT             8u
#define LP_DEC_PAYLOAD_ACT_TYPE_MASK              0xFFu
#define LP_DEC_PAYLOAD_FLAG_ALL_MASK              0xFF03u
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

LITENPU_STATIC_ASSERT(sizeof(lp_constants_header_t) == LP_DEC_CONSTANTS_HEADER_BYTES,
                      lp_constants_header_bytes);

/*
 * Decoded 128-byte "LOP1" OpRecord host representation.
 * Field names/order/semantics match compiler `plan_payload.OpRecord`; the
 * trailing 44 reserved wire bytes are validated as zero by the decoder.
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
    uint8_t  reserved_tail[LP_DEC_OP_RECORD_TAIL_BYTES];
} lp_op_record_t;

LITENPU_STATIC_ASSERT(sizeof(lp_op_record_t) == LP_DEC_OP_RECORD_BYTES,
                      lp_op_record_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, reserved_tail) ==
                      LP_DEC_OP_RECORD_USED_BYTES,
                      lp_op_record_off_tail);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, out_dtype) == 10u, lp_op_record_off_out_dtype);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, layer_flags) == 12u, lp_op_record_off_flags);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_h) == 16u, lp_op_record_off_in_h);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, input_slot) == 36u, lp_op_record_off_input_slot);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_arena_off) == 48u, lp_op_record_off_in_arena);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, clamp_min) == 72u, lp_op_record_off_clamp_min);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, in_zp) == 76u, lp_op_record_off_in_zp);
LITENPU_STATIC_ASSERT(offsetof(lp_op_record_t, param0) == 78u, lp_op_record_off_param0);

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

LITENPU_STATIC_ASSERT(sizeof(lp_gemm_params_t) == LP_DEC_GEMM_PARAMS_BYTES,
                      lp_gemm_params_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, tile_m) == 44u, lp_gemm_params_off_tile_m);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, in_dtype) == 56u, lp_gemm_params_off_in_dtype);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, in_zp) == 64u, lp_gemm_params_off_in_zp);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, weight_offset) == 80u,
                      lp_gemm_params_off_weight_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_gemm_params_t, out_scale_ref) == 124u,
                      lp_gemm_params_off_out_scale_ref);

/* Safe Unaligned Little-Endian Wire Decoders --------------------------------------------------- */

/*
 * Decode and validate one 64-byte LCP2 CONSTANTS header from `raw[0..raw_bytes)`.
 * `raw_bytes` must equal the header `total_size`, which must be 64-byte aligned
 * and >= 64. All six regions must be 64-byte aligned, bounded by `total_size`,
 * and non-overlapping; `op_records_size == record_count * 128` and
 * `io_records_size` must be a multiple of 64.
 * Returns LITENPU_OK or NULL_PTR / BAD_PACKAGE.
 */
int lp_decode_constants_header(
    const uint8_t        *raw,
    uint32_t              raw_bytes,
    lp_constants_header_t *out);

/*
 * Decode the LCP2 header of a validated `lp_loaded_package_t` and additionally
 * check `record_count == plan.step_count` and
 * `io_records_size / 64 == plan.num_io` (compiler package contract).
 */
int lp_decode_constants_for_package(
    const lp_loaded_package_t *loaded,
    lp_constants_header_t     *out);

/*
 * Decode one 128-byte OpRecord ("LOP1", version 1) from `raw[0..raw_bytes)`.
 * Validates magic/version/zero reserved tail plus frozen field ranges: known
 * closed `op_type`, valid activation/weight/output dtype codes, `reserved_slot ==
 * 0`, canonical slots in 0..6 (slot 6 is the optional DDR arena sibling when
 * slot 4 is ONCHIP), `input2_slot` in {0..6, 0xFFFF}, `reserved_u16 ==
 * 0`, and reserved `out_dtype` bits [12:11] zero.
 * Returns LITENPU_OK, NULL_PTR, BAD_PACKAGE (wire/header/type errors), or
 * BAD_PLAN (slot/reserved field errors).
 */
int lp_decode_op_record(
    const uint8_t  *raw,
    uint32_t        raw_bytes,
    lp_op_record_t *out);

/* Validate an already-decoded OpRecord (same range checks as the decoder). */
int lp_validate_op_record(const lp_op_record_t *rec);

/* Read `OpRecord[index]` from the package CONSTANTS `op_records` region. */
int lp_decode_op_record_at(
    const lp_loaded_package_t *loaded,
    uint32_t                   index,
    lp_op_record_t            *out);

/*
 * Read the plan step's OpRecord and verify the compiler contract for
 * `payload_kind == LP_PAYLOAD_NONE` steps: `payload_size == 128` and
 * `payload_offset == op_records_offset + step_index * 128`. For
 * `payload_kind == LP_PAYLOAD_GEMM` steps the step payload points at the
 * ComputePayload while `OpRecord[step_index]` still exists in the table; it is
 * decoded from `OpRecord[step_index]`.
 */
int lp_decode_step_op_record(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_op_record_t            *out);

/*
 * Header-reusing variant of `lp_decode_step_op_record`: `hdr` must be the
 * validated LCP2 header for `loaded` (avoids re-decoding constants metadata per
 * step during cache build/full validation).
 */
int lp_decode_step_op_record_hdr(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     step_index,
    lp_op_record_t              *out);

/* 32-byte ComputePayload (`lp_compute_payload_t`) decoder/validator. */
int lp_decode_compute_payload(
    const uint8_t         *raw,
    uint32_t               raw_bytes,
    lp_compute_payload_t  *out);

/*
 * Validate a decoded ComputePayload: op_kind == GEMM, reserved fields zero,
 * flags reserved bits zero, tensor refs are NONE or < tensor_count, and the
 * frozen params range (128B GemmParams) lies inside `constants_bytes`.
 */
int lp_validate_compute_payload(
    const lp_compute_payload_t *payload,
    uint32_t                    constants_bytes,
    uint32_t                    tensor_count);

/* Decode + validate the ComputePayload referenced by a GEMM step. */
int lp_decode_step_compute_payload(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_compute_payload_t      *out);

/* Decode and validate one 128-byte GemmParams record. */
int lp_decode_gemm_params(
    const uint8_t      *raw,
    uint32_t            raw_bytes,
    lp_gemm_params_t   *out);

/*
 * Validate GemmParams: version 1, positive logical/padded dims and tile counts,
 * padded dims/tile_count consistent with tile dims, allowed/required flags,
 * epilogue record size 12 and count >= n, weight row stride/bytes consistency,
 * and frozen weight/epilogue (plus scale/zp ref) ranges within CONSTANTS.
 */
int lp_validate_gemm_params(
    const lp_gemm_params_t *params,
    uint32_t                constants_bytes);

/* Decode + validate the GemmParams referenced by a GEMM-payload plan step. */
int lp_decode_step_gemm_params(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_gemm_params_t          *out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_DECODE_H */
