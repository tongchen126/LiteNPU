/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 zero-allocation v6 CONSTANTS wire decoders/validators (LCP2 header,
 * OpRecord, GemmParams, ComputePayload). Freestanding C99: no allocation, no
 * libc/POSIX I/O, no mutable global state, no dynamic hooks/callbacks, and no
 * 64-bit `/` or `%` operations.
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_package.h"
#include "litenpu_hw_regs.h"
#include "litenpu_plan_decode.h"
#include "litenpu_plan_cache.h"

/* Unaligned Little-Endian Helpers --------------------------------------------------------------- */

static uint16_t dec_rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t dec_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t dec_rd_i32(const uint8_t *p)
{
    uint32_t u = dec_rd32(p);
    if (u <= 0x7FFFFFFFu) {
        return (int32_t)u;
    }
    return -(int32_t)(~u) - 1;
}

static int16_t dec_rd_i16(const uint8_t *p)
{
    uint16_t u = dec_rd16(p);
    if (u <= 0x7FFFu) {
        return (int16_t)u;
    }
    return (int16_t)(-(int32_t)(~u & 0xFFFFu) - 1);
}

static int8_t dec_rd_i8(uint8_t u)
{
    if (u <= 0x7Fu) {
        return (int8_t)u;
    }
    return (int8_t)(-(int32_t)(~u & 0xFFu) - 1);
}

static void dec_zero_bytes(void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    size_t   i;
    for (i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

/* Closed Frozen Schema Predicates --------------------------------------------------------------- */

static int dec_op_type_known(uint8_t op_type)
{
    switch (op_type) {
    case 0x00u: case 0x01u: case 0x02u: case 0x03u: case 0x04u: case 0x05u:
    case 0x10u: case 0x11u: case 0x12u: case 0x13u: case 0x14u: case 0x15u:
    case 0x16u: case 0x17u: case 0x18u: case 0x19u: case 0x1Au: case 0x1Bu:
    case 0x1Cu: case 0x1Du: case 0x1Eu: case 0x1Fu: case 0x20u: case 0x21u:
    case 0x22u: case 0x23u: case 0x24u: case 0x25u: case 0x26u: case 0x27u:
    case 0x28u: case 0x29u:
        return 1;
    default:
        return 0;
    }
}

static int dec_op_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4 ||
            dt == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
}

static int dec_act_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
}

static int dec_w_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
}

/* LCP2 CONSTANTS Header ------------------------------------------------------------------------- */

static int dec_validate_constants_header(
    const lp_constants_header_t *h,
    uint32_t                     constants_bytes)
{
    uint32_t offs[6];
    uint32_t sizes[6];
    uint64_t total;
    uint64_t op_size;
    uint32_t i;
    uint32_t j;

    if (h->magic != LP_DEC_CONSTANTS_MAGIC ||
        h->version != LP_DEC_CONSTANTS_VERSION) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    total = (uint64_t)h->total_size;
    if (h->total_size != constants_bytes ||
        total < (uint64_t)LP_DEC_CONSTANTS_HEADER_BYTES ||
        (h->total_size & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    offs[0]  = h->weights_offset;    sizes[0] = h->weights_size;
    offs[1]  = h->epilogue_offset;   sizes[1] = h->epilogue_size;
    offs[2]  = h->params_offset;     sizes[2] = h->params_size;
    offs[3]  = h->aux_offset;        sizes[3] = h->aux_size;
    offs[4]  = h->op_records_offset; sizes[4] = h->op_records_size;
    offs[5]  = h->io_records_offset; sizes[5] = h->io_records_size;
    for (i = 0u; i < 6u; ++i) {
        if (offs[i] < LP_DEC_CONSTANTS_HEADER_BYTES ||
            (offs[i] & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u ||
            (sizes[i] & (LP_DEC_CONSTANTS_ALIGNMENT - 1u)) != 0u ||
            (uint64_t)offs[i] + (uint64_t)sizes[i] > total) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    for (i = 0u; i < 6u; ++i) {
        if (sizes[i] == 0u) {
            continue;
        }
        for (j = i + 1u; j < 6u; ++j) {
            uint64_t si;
            uint64_t ei;
            uint64_t sj;
            uint64_t ej;
            if (sizes[j] == 0u) {
                continue;
            }
            si = (uint64_t)offs[i];
            ei = si + (uint64_t)sizes[i];
            sj = (uint64_t)offs[j];
            ej = sj + (uint64_t)sizes[j];
            if (si < ej && sj < ei) {
                return LITENPU_ERR_BAD_PACKAGE;
            }
        }
    }
    op_size = (uint64_t)h->record_count << 7; /* * 128 */
    if (op_size != (uint64_t)h->op_records_size) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if ((h->io_records_size & 63u) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

int lp_decode_constants_header(
    const uint8_t         *raw,
    uint32_t               raw_bytes,
    lp_constants_header_t *out)
{
    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_decode_constants_calls);
    if (raw_bytes < LP_DEC_CONSTANTS_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    dec_zero_bytes(out, sizeof(*out));
    out->magic              = dec_rd32(raw + 0u);
    out->version            = dec_rd32(raw + 4u);
    out->record_count       = dec_rd32(raw + 8u);
    out->weights_offset     = dec_rd32(raw + 12u);
    out->weights_size       = dec_rd32(raw + 16u);
    out->epilogue_offset    = dec_rd32(raw + 20u);
    out->epilogue_size      = dec_rd32(raw + 24u);
    out->params_offset      = dec_rd32(raw + 28u);
    out->params_size        = dec_rd32(raw + 32u);
    out->aux_offset         = dec_rd32(raw + 36u);
    out->aux_size           = dec_rd32(raw + 40u);
    out->op_records_offset  = dec_rd32(raw + 44u);
    out->op_records_size    = dec_rd32(raw + 48u);
    out->io_records_offset  = dec_rd32(raw + 52u);
    out->io_records_size    = dec_rd32(raw + 56u);
    out->total_size         = dec_rd32(raw + 60u);
    return dec_validate_constants_header(out, raw_bytes);
}

int lp_decode_constants_for_package(
    const lp_loaded_package_t *loaded,
    lp_constants_header_t     *out)
{
    uint32_t io_count;
    int      rc;

    if (loaded == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (loaded->plan_cache != NULL) {
        *out = loaded->plan_cache->constants_header;
        return LITENPU_OK;
    }
    if (loaded->constants_raw == NULL ||
        loaded->constants_bytes < LP_DEC_CONSTANTS_HEADER_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    rc = lp_decode_constants_header(loaded->constants_raw,
                                    loaded->constants_bytes, out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (out->record_count != loaded->plan.step_count ||
        loaded->step_count != loaded->plan.step_count) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    io_count = out->io_records_size >> 6; /* / 64 */
    if (io_count != loaded->plan.num_io) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return LITENPU_OK;
}

/* OpRecord -------------------------------------------------------------------------------------- */

int lp_validate_op_record(const lp_op_record_t *rec)
{
    uint8_t out_code;
    uint32_t quant_scheme;

    if (rec == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (rec->magic != LP_DEC_OP_RECORD_MAGIC ||
        rec->version != LP_DEC_OP_RECORD_VERSION) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (dec_op_type_known(rec->op_type) == 0) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (dec_op_dtype_valid(rec->in_dtype) == 0 ||
        dec_op_dtype_valid(rec->w_dtype) == 0) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    out_code = (uint8_t)(rec->out_dtype & 0xFFu);
    if (dec_op_dtype_valid(out_code) == 0) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if ((rec->out_dtype & 0x1800u) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    quant_scheme = (uint32_t)((rec->out_dtype >> 8) & 0x07u);
    if (quant_scheme > 4u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    if (rec->reserved_u16 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rec->reserved_slot != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rec->input_slot > LP_DEC_OP_RECORD_SLOT_MAX ||
        rec->output_slot > LP_DEC_OP_RECORD_SLOT_MAX ||
        rec->weight_slot > LP_DEC_OP_RECORD_SLOT_MAX ||
        rec->epilogue_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rec->input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
        rec->input2_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

int lp_decode_op_record(
    const uint8_t  *raw,
    uint32_t        raw_bytes,
    lp_op_record_t *out)
{
    uint32_t i;
    int      rc;

    if (raw == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    LITENPU_TEST_PLAN_CACHE_INC(litenpu_test_plan_decode_op_record_calls);
    if (raw_bytes < LP_DEC_OP_RECORD_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = LP_DEC_OP_RECORD_USED_BYTES; i < LP_DEC_OP_RECORD_BYTES; ++i) {
        if (raw[i] != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    }
    dec_zero_bytes(out, sizeof(*out));
    out->magic            = dec_rd32(raw + 0u);
    out->version          = dec_rd16(raw + 4u);
    out->op_type          = raw[6];
    out->act_type         = raw[7];
    out->in_dtype         = raw[8];
    out->w_dtype          = raw[9];
    out->out_dtype        = dec_rd16(raw + 10u);
    out->layer_flags      = dec_rd16(raw + 12u);
    out->reserved_u16     = dec_rd16(raw + 14u);
    out->in_h             = dec_rd16(raw + 16u);
    out->in_w             = dec_rd16(raw + 18u);
    out->in_c             = dec_rd16(raw + 20u);
    out->out_h            = dec_rd16(raw + 22u);
    out->out_w            = dec_rd16(raw + 24u);
    out->out_c            = dec_rd16(raw + 26u);
    out->m_padded         = dec_rd16(raw + 28u);
    out->n_padded         = dec_rd16(raw + 30u);
    out->k_padded         = dec_rd16(raw + 32u);
    out->kernel_packed    = dec_rd16(raw + 34u);
    out->input_slot       = dec_rd16(raw + 36u);
    out->input2_slot      = dec_rd16(raw + 38u);
    out->output_slot      = dec_rd16(raw + 40u);
    out->weight_slot      = dec_rd16(raw + 42u);
    out->epilogue_slot    = dec_rd16(raw + 44u);
    out->reserved_slot    = dec_rd16(raw + 46u);
    out->in_arena_off     = dec_rd32(raw + 48u);
    out->in2_arena_off    = dec_rd32(raw + 52u);
    out->out_arena_off    = dec_rd32(raw + 56u);
    out->weight_pkg_off   = dec_rd32(raw + 60u);
    out->epilogue_pkg_off = dec_rd32(raw + 64u);
    out->pads_packed      = dec_rd32(raw + 68u);
    out->clamp_min        = dec_rd_i16(raw + 72u);
    out->clamp_max        = dec_rd_i16(raw + 74u);
    out->in_zp            = dec_rd_i8(raw[76]);
    out->out_zp           = dec_rd_i8(raw[77]);
    out->param0           = raw[78];
    out->param1           = raw[79];
    out->param2           = raw[80];
    out->param3           = raw[81];
    out->param4           = raw[82];
    out->param5           = raw[83];

    rc = lp_validate_op_record(out);
    if (rc != LITENPU_OK) {
        dec_zero_bytes(out, sizeof(*out));
        return rc;
    }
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
    off = (uint64_t)hdr->op_records_offset + ((uint64_t)index << 7);
    if (off + (uint64_t)LP_DEC_OP_RECORD_BYTES > (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    return lp_decode_op_record(loaded->constants_raw + (size_t)off,
                               LP_DEC_OP_RECORD_BYTES, out);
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
            (uint32_t)LP_DEC_OP_RECORD_MAGIC) {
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

/* Local Step Wire Summary Reader (keeps plan_decode.o link-independent of loader) -------- */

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
    *payload_offset_out = dec_rd32(raw + LP_STEP_OFFSET_PAYLOAD_OFFSET);
    *payload_size_out   = dec_rd32(raw + LP_STEP_OFFSET_PAYLOAD_SIZE);
    return LITENPU_OK;
}

static int dec_decode_step_op_record_hdr_impl(
    const lp_loaded_package_t   *loaded,
    const lp_constants_header_t *hdr,
    uint32_t                     step_index,
    lp_op_record_t              *out)
{
    uint64_t expected_off;
    uint8_t  payload_kind;
    uint32_t payload_offset;
    uint32_t payload_size;
    int      rc;

    rc = dec_read_step_summary(loaded, step_index, &payload_kind,
                               &payload_offset, &payload_size);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (step_index >= hdr->record_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (payload_kind == (uint8_t)LP_PAYLOAD_NONE) {
        expected_off = (uint64_t)hdr->op_records_offset +
                       ((uint64_t)step_index << 7);
        if (payload_size != LP_DEC_OP_RECORD_BYTES ||
            (uint64_t)payload_offset != expected_off) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else if (payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
        /* The step payload points at the ComputePayload; OpRecord[step_index]
         * still exists in the per-step OpRecord table. */
    } else {
        return LITENPU_ERR_BAD_PLAN;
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
            (uint32_t)LP_DEC_OP_RECORD_MAGIC) {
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
    out->op_kind        = dec_rd16(raw + 0u);
    out->flags          = dec_rd16(raw + 2u);
    out->input_tensor   = dec_rd16(raw + 4u);
    out->input2_tensor  = dec_rd16(raw + 6u);
    out->weight_tensor  = dec_rd16(raw + 8u);
    out->output_tensor  = dec_rd16(raw + 10u);
    out->epilogue_tensor = dec_rd16(raw + 12u);
    out->lut_tensor     = dec_rd16(raw + 14u);
    out->params_offset  = dec_rd32(raw + 16u);
    out->params_size    = dec_rd32(raw + 20u);
    out->reserved0      = dec_rd32(raw + 24u);
    out->reserved1      = dec_rd32(raw + 28u);
    return LITENPU_OK;
}

int lp_validate_compute_payload(
    const lp_compute_payload_t *payload,
    uint32_t                    constants_bytes,
    uint32_t                    tensor_count)
{
    uint16_t refs[6];
    uint32_t i;
    uint32_t act_type;

    if (payload == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (payload->op_kind != (uint16_t)LP_DEC_PAYLOAD_OP_KIND_GEMM) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (payload->reserved0 != 0u || payload->reserved1 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint32_t)(payload->flags & (uint16_t)(~LP_DEC_PAYLOAD_FLAG_ALL_MASK)) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    act_type = (uint32_t)((payload->flags >> LP_DEC_PAYLOAD_ACT_TYPE_SHIFT) &
                          LP_DEC_PAYLOAD_ACT_TYPE_MASK);
    if (act_type > 3u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    refs[0] = payload->input_tensor;
    refs[1] = payload->input2_tensor;
    refs[2] = payload->weight_tensor;
    refs[3] = payload->output_tensor;
    refs[4] = payload->epilogue_tensor;
    refs[5] = payload->lut_tensor;
    for (i = 0u; i < 6u; ++i) {
        if (refs[i] != (uint16_t)LP_GEMM_TENSOR_REF_NONE &&
            (uint32_t)refs[i] >= tensor_count) {
            return LITENPU_ERR_BAD_PLAN;
        }
    }
    if (payload->params_size != LP_DEC_GEMM_PARAMS_BYTES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)payload->params_offset + (uint64_t)payload->params_size >
        (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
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
    rc = lp_decode_compute_payload(loaded->constants_raw + payload_offset,
                                   LP_COMPUTE_PAYLOAD_BYTES, out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return lp_validate_compute_payload(out, loaded->constants_bytes,
                                       loaded->tensor_count);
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
    if (raw_bytes < LP_DEC_GEMM_PARAMS_BYTES) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    dec_zero_bytes(out, sizeof(*out));
    out->version                  = dec_rd32(raw + 0u);
    out->m                        = dec_rd32(raw + 4u);
    out->n                        = dec_rd32(raw + 8u);
    out->k                        = dec_rd32(raw + 12u);
    out->m_padded                 = dec_rd32(raw + 16u);
    out->n_padded                 = dec_rd32(raw + 20u);
    out->k_padded                 = dec_rd32(raw + 24u);
    out->m_tiles                  = dec_rd32(raw + 28u);
    out->n_tiles                  = dec_rd32(raw + 32u);
    out->k_tiles                  = dec_rd32(raw + 36u);
    out->tile_count               = dec_rd32(raw + 40u);
    out->tile_m                   = dec_rd16(raw + 44u);
    out->tile_n                   = dec_rd16(raw + 46u);
    out->tile_k                   = dec_rd16(raw + 48u);
    out->simd_k                   = dec_rd16(raw + 50u);
    out->flags                    = dec_rd16(raw + 52u);
    out->reserved_u16             = dec_rd16(raw + 54u);
    out->in_dtype                 = raw[56];
    out->w_dtype                  = raw[57];
    out->out_dtype                = raw[58];
    out->act_type                 = raw[59];
    out->reserved_u8_0            = raw[60];
    out->reserved_u8_1            = raw[61];
    out->reserved_u8_2            = raw[62];
    out->reserved_u8_3            = raw[63];
    out->in_zp                    = dec_rd_i32(raw + 64u);
    out->out_zp                   = dec_rd_i32(raw + 68u);
    out->clamp_min                = dec_rd_i32(raw + 72u);
    out->clamp_max                = dec_rd_i32(raw + 76u);
    out->weight_offset            = dec_rd32(raw + 80u);
    out->weight_bytes             = dec_rd32(raw + 84u);
    out->weight_row_stride_bytes  = dec_rd32(raw + 88u);
    out->epilogue_offset          = dec_rd32(raw + 92u);
    out->epilogue_count           = dec_rd32(raw + 96u);
    out->epilogue_record_bytes    = dec_rd32(raw + 100u);
    out->weight_scale_ref         = dec_rd32(raw + 104u);
    out->weight_scale_count       = dec_rd32(raw + 108u);
    out->weight_zp_ref            = dec_rd32(raw + 112u);
    out->weight_zp_count          = dec_rd32(raw + 116u);
    out->in_scale_ref             = dec_rd32(raw + 120u);
    out->out_scale_ref            = dec_rd32(raw + 124u);
    if (out->version != LP_DEC_GEMM_PARAMS_VERSION) {
        return LITENPU_ERR_BAD_PLAN;
    }
    return LITENPU_OK;
}

int lp_validate_gemm_params(
    const lp_gemm_params_t *p,
    uint32_t                constants_bytes)
{
    uint32_t min_row_stride;
    uint64_t epi_bytes;
    uint64_t weight_rows;

    if (p == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (p->version != LP_DEC_GEMM_PARAMS_VERSION) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->m == 0u || p->n == 0u || p->k == 0u ||
        p->m_padded == 0u || p->n_padded == 0u || p->k_padded == 0u ||
        p->m_tiles == 0u || p->n_tiles == 0u || p->k_tiles == 0u ||
        p->tile_count == 0u ||
        p->tile_m == 0u || p->tile_n == 0u || p->tile_k == 0u ||
        p->simd_k == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)p->m_tiles * (uint64_t)p->tile_m != (uint64_t)p->m_padded ||
        (uint64_t)p->n_tiles * (uint64_t)p->tile_n != (uint64_t)p->n_padded ||
        (uint64_t)p->k_tiles * (uint64_t)p->tile_k != (uint64_t)p->k_padded ||
        (uint64_t)p->m_tiles * (uint64_t)p->n_tiles != (uint64_t)p->tile_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->m_padded < p->m || p->n_padded < p->n || p->k_padded < p->k) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->flags & (uint16_t)(~LP_DEC_GEMM_FLAG_ALL_MASK)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((p->flags & LP_DEC_GEMM_FLAG_PER_CHANNEL) == 0u ||
        (p->flags & LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR) == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->reserved_u16 != 0u ||
        p->reserved_u8_0 != 0u || p->reserved_u8_1 != 0u ||
        p->reserved_u8_2 != 0u || p->reserved_u8_3 != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (dec_act_dtype_valid(p->in_dtype) == 0 ||
        dec_act_dtype_valid(p->out_dtype) == 0 ||
        dec_w_dtype_valid(p->w_dtype) == 0 ||
        p->act_type > (uint8_t)LITENPU_ACT_CLAMP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->epilogue_record_bytes != LP_DEC_EPILOGUE_RECORD_BYTES) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->epilogue_count < p->n) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
        p->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
        min_row_stride = (p->k >> 1) + (p->k & 1u);
    } else {
        min_row_stride = p->k;
    }
    if (p->weight_row_stride_bytes < min_row_stride) {
        return LITENPU_ERR_BAD_PLAN;
    }
    weight_rows = (uint64_t)p->n * (uint64_t)p->weight_row_stride_bytes;
    if ((uint64_t)p->weight_bytes < weight_rows) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((uint64_t)p->weight_offset + (uint64_t)p->weight_bytes >
        (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    epi_bytes = (uint64_t)p->epilogue_count *
                (uint64_t)LP_DEC_EPILOGUE_RECORD_BYTES;
    if ((uint64_t)p->epilogue_offset + epi_bytes > (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->weight_scale_count > 0u &&
        (uint64_t)p->weight_scale_ref +
            ((uint64_t)p->weight_scale_count << 2) > (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->weight_zp_count > 0u &&
        (uint64_t)p->weight_zp_ref + (uint64_t)p->weight_zp_count >
            (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->in_scale_ref != 0u &&
        (uint64_t)p->in_scale_ref + 4ULL > (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (p->out_scale_ref != 0u &&
        (uint64_t)p->out_scale_ref + 4ULL > (uint64_t)constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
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
    if (loaded->constants_raw == NULL ||
        (uint64_t)cp.params_offset + (uint64_t)cp.params_size >
            (uint64_t)loaded->constants_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_decode_gemm_params(loaded->constants_raw + cp.params_offset,
                               cp.params_size, out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return lp_validate_gemm_params(out, loaded->constants_bytes);
}
