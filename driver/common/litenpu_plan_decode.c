/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 zero-allocation v6 CONSTANTS wire decoders (pure unpackers: LCP2
 * header, OpRecord, GemmParams, ComputePayload). All semantic validation is
 * performed once at load time by the five `litenpu_plan_validator*.c` owner
 * modules; these routines
 * only unpack already-validated records and keep defensive pointer/range
 * checks so truncated/malformed inputs never read out of bounds.
 *
 * Freestanding C99: no allocation, no libc/POSIX I/O, no mutable global state,
 * no dynamic hooks/callbacks, and no 64-bit `/` or `%` operations.
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_package.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_decode.h"
#include "litenpu_plan_cache.h"

/* LCP2 CONSTANTS Header ------------------------------------------------------------------------- */

int lp_decode_constants_header(
    const uint8_t         *raw,
    uint32_t               raw_bytes,
    lp_constants_header_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_decode_constants_calls);
    if (raw_bytes < LP_CONSTANTS_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    lp_dec_unpack_constants_header(raw, out);
    return LITENPU_OK;
}

int lp_decode_constants_for_package(
    const lp_loaded_package_t *loaded,
    lp_constants_header_t     *out)
{
    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL) {
        *out = loaded->plan_cache->constants_header;
        return LITENPU_OK;
    }
    if (loaded->constants_raw == NULL ||
        loaded->constants_bytes < LP_CONSTANTS_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return lp_decode_constants_header(loaded->constants_raw,
                                      loaded->constants_bytes, out);
}

/* OpRecord -------------------------------------------------------------------------------------- */

int lp_decode_op_record(
    const uint8_t  *raw,
    uint32_t        raw_bytes,
    lp_op_record_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_decode_op_record_calls);
    if (raw_bytes < LP_OP_RECORD_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    lp_dec_unpack_op_record(raw, out);
    return LITENPU_OK;
}

static int dec_decode_op_record_at_hdr(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     index,
    lp_op_record_t              *out)
{
    uint64_t off;

    if (loaded == NULL || hdr == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (index >= hdr->record_count) {
        return LITENPU_ERR_BOUNDS;
    }
    if (loaded->constants_raw == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    off = (uint64_t)hdr->op_records_offset +
          (uint64_t)index * (uint64_t)LP_OP_RECORD_BYTES;
    if (off + (uint64_t)LP_OP_RECORD_BYTES > (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return lp_decode_op_record(loaded->constants_raw + (size_t)off,
                               LP_OP_RECORD_BYTES, out);
}

int lp_decode_op_record_at(
    const lp_loaded_package_t *loaded,
    uint32_t                   index,
    lp_op_record_t            *out)
{
    lp_constants_header_t hdr;
    int                   rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL) {
        if (index >= loaded->plan_cache->step_count) {
            return LITENPU_ERR_BOUNDS;
        }
        if (loaded->plan_cache->op_records[index].magic ==
            (uint32_t)LP_OP_RECORD_MAGIC) {
            *out = loaded->plan_cache->op_records[index];
            return LITENPU_OK;
        }
    }
    rc = lp_decode_constants_for_package(loaded, &hdr);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return dec_decode_op_record_at_hdr(loaded, &hdr, index, out);
}

/* Local Step Wire Summary Reader (defensive bounds only). */
static int dec_read_step_summary(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    uint8_t                   *payload_kind_out,
    uint32_t                  *payload_offset_out,
    uint32_t                  *payload_size_out)
{
    const uint8_t *raw;
    uint64_t       off;

    if (loaded == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->steps_raw == NULL || step_index >= loaded->step_count) {
        return LITENPU_ERR_BOUNDS;
    }
    off = (uint64_t)step_index * (uint64_t)LP_STEP_BYTES;
    raw = loaded->steps_raw + (size_t)off;
    *payload_kind_out   = raw[LP_STEP_OFFSET_PAYLOAD_KIND];
    *payload_offset_out = lp_dec_rd32(raw + LP_STEP_OFFSET_PAYLOAD_OFFSET);
    *payload_size_out   = lp_dec_rd32(raw + LP_STEP_OFFSET_PAYLOAD_SIZE);
    return LITENPU_OK;
}

static int dec_decode_step_op_record_hdr_impl(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     step_index,
    lp_op_record_t              *out)
{
    if (loaded == NULL || hdr == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->steps_raw == NULL || step_index >= loaded->step_count) {
        return LITENPU_ERR_BOUNDS;
    }
    return dec_decode_op_record_at_hdr(loaded, hdr, step_index, out);
}

int lp_decode_step_op_record_hdr(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     step_index,
    lp_op_record_t              *out)
{
    if (loaded == NULL || hdr == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return dec_decode_step_op_record_hdr_impl(loaded, hdr, step_index, out);
}

int lp_decode_step_op_record(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_op_record_t            *out)
{
    lp_constants_header_t hdr;
    int                   rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL) {
        if (step_index >= loaded->plan_cache->step_count) {
            return LITENPU_ERR_BOUNDS;
        }
        if (loaded->plan_cache->op_records[step_index].magic ==
            (uint32_t)LP_OP_RECORD_MAGIC) {
            *out = loaded->plan_cache->op_records[step_index];
            return LITENPU_OK;
        }
    }
    rc = lp_decode_constants_for_package(loaded, &hdr);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return dec_decode_step_op_record_hdr_impl(loaded, &hdr, step_index, out);
}

/* ComputePayload -------------------------------------------------------------------------------- */

int lp_decode_compute_payload(
    const uint8_t        *raw,
    uint32_t              raw_bytes,
    lp_compute_payload_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (raw_bytes < LP_COMPUTE_PAYLOAD_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    lp_dec_zero_bytes(out, sizeof(*out));
    out->op_kind         = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OP_KIND);
    out->flags           = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS);
    out->input_tensor    = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT_TENSOR);
    out->input2_tensor   = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_INPUT2_TENSOR);
    out->weight_tensor   = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_WEIGHT_TENSOR);
    out->output_tensor   = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_OUTPUT_TENSOR);
    out->epilogue_tensor = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_EPILOGUE_TENSOR);
    out->lut_tensor      = lp_dec_rd16(raw + LP_COMPUTE_PAYLOAD_OFFSET_LUT_TENSOR);
    out->params_offset   = lp_dec_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET);
    out->params_size     = lp_dec_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE);
    out->reserved0       = lp_dec_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED0);
    out->reserved1       = lp_dec_rd32(raw + LP_COMPUTE_PAYLOAD_OFFSET_RESERVED1);
    return LITENPU_OK;
}

int lp_decode_step_compute_payload(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_compute_payload_t      *out)
{
    uint8_t  payload_kind;
    uint32_t payload_offset;
    uint32_t payload_size;
    int      rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = dec_read_step_summary(loaded, step_index, &payload_kind,
                               &payload_offset, &payload_size);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (payload_kind != (uint8_t)LP_PAYLOAD_GEMM ||
        payload_size != LP_COMPUTE_PAYLOAD_BYTES ||
        loaded->constants_raw == NULL ||
        (uint64_t)payload_offset + (uint64_t)payload_size >
            (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return lp_decode_compute_payload(loaded->constants_raw + payload_offset,
                                     LP_COMPUTE_PAYLOAD_BYTES, out);
}

/* GemmParams ------------------------------------------------------------------------------------ */

int lp_decode_gemm_params(
    const uint8_t    *raw,
    uint32_t          raw_bytes,
    lp_gemm_params_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (raw_bytes < LP_GEMM_PARAMS_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    lp_dec_unpack_gemm_params(raw, out);
    return LITENPU_OK;
}

int lp_decode_step_gemm_params(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_gemm_params_t          *out)
{
    lp_compute_payload_t cp;
    int                  rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_decode_step_compute_payload(loaded, step_index, &cp);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (cp.params_size != LP_GEMM_PARAMS_BYTES ||
        loaded->constants_raw == NULL ||
        (uint64_t)cp.params_offset + (uint64_t)LP_GEMM_PARAMS_BYTES >
            (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return lp_decode_gemm_params(loaded->constants_raw + cp.params_offset,
                                 LP_GEMM_PARAMS_BYTES, out);
}
