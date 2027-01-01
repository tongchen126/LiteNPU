/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 load-time LCP2 CONSTANTS header, OpRecord,
 * ComputePayload, GemmParams, V6IoRecord, and prepack validation
 * (`litenpu_plan_validator_payload.c`).
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h`, `litenpu_hw_desc_contract_gen.h`, and
 * `litenpu_op_registry_gen.h` (sources: `spec/plan_contract.json`,
 * `spec/ops.json`).
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_hw_regs.h"
#include "litenpu_cpu_step.h"

#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_decode.h"
#include "litenpu_plan_validator_internal.h"
#include "litenpu_op_registry_gen.h"
/*
 * Load-time LCP2 CONSTANTS/OpRecord/ComputePayload/GemmParams/V6IoRecord
 * validation moved from runtime decoders and lazy execution paths. Runs in the
 * single validator pass after all legacy schema/dependency/descriptor/geometry
 * gates so previous rejection order and diagnostics remain unchanged.
 */

static int lp_pv_op_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4 ||
            dt == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
}

static int lp_pv_act_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
}

static int lp_pv_gemm_out_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
}

static int lp_pv_w_dtype_valid(uint8_t dt)
{
    return (dt == (uint8_t)LITENPU_DTYPE_INT8 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT8 ||
            dt == (uint8_t)LITENPU_DTYPE_INT4 ||
            dt == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
}

static int lp_pv_constants_fail(
    lp_load_diag_t *diag,
    int             code,
    uint32_t        field_off,
    uint64_t        expected,
    uint64_t        actual)
{
    return lp_ldi_fail(diag, code, LP_SECTION_ID_CONSTANTS,
                       LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                       field_off, expected, actual);
}

static int lp_pv_validate_step_kind_template(
    const lp_step_t *step,
    uint32_t         step_index,
    uint32_t         step_pos,
    uint32_t         templates_size,
    lp_load_diag_t  *diag)
{
    if (step->kind == (uint8_t)LP_STEP_COMPACT_ROWS) {
        return lp_ldi_fail(diag, LITENPU_ERR_UNSUPPORTED_OP,
            LP_SECTION_ID_STEPS, step_index, LP_LOAD_INDEX_NONE,
            step_pos + LP_STEP_OFFSET_KIND, 0u, step->kind);
    }
    if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
        if (step->template_size == 0u ||
            (step->template_size % (uint32_t)LP_HWD_BYTES) != 0u ||
            (step->template_offset % (uint32_t)LP_HWD_BYTES) != 0u ||
            (uint64_t)step->template_offset + (uint64_t)step->template_size >
                (uint64_t)templates_size) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                LP_SECTION_ID_STEPS, step_index, LP_LOAD_INDEX_NONE,
                step_pos + LP_STEP_OFFSET_TEMPLATE_SIZE,
                (uint64_t)LP_HWD_BYTES, step->template_size);
        }
    }
    return LITENPU_OK;
}

static int lp_pv_validate_gemm_record(
    const lp_gemm_params_t *gp,
    uint32_t                constants_size,
    uint32_t                params_abs_off,
    lp_load_diag_t         *diag)
{
    uint32_t min_row_stride;
    uint64_t epi_bytes;
    uint64_t weight_rows;
    int      out_is_i32;

    if (gp->version != LP_DEC_GEMM_PARAMS_VERSION) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, version),
            (uint64_t)LP_DEC_GEMM_PARAMS_VERSION, gp->version);
    }
    if (gp->m == 0u || gp->n == 0u || gp->k == 0u ||
        gp->m_padded == 0u || gp->n_padded == 0u || gp->k_padded == 0u ||
        gp->m_tiles == 0u || gp->n_tiles == 0u || gp->k_tiles == 0u ||
        gp->tile_count == 0u ||
        gp->tile_m == 0u || gp->tile_n == 0u || gp->tile_k == 0u ||
        gp->simd_k == 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m),
            1u, (uint64_t)gp->m);
    }
    if ((uint64_t)gp->m_tiles * (uint64_t)gp->tile_m != (uint64_t)gp->m_padded ||
        (uint64_t)gp->n_tiles * (uint64_t)gp->tile_n != (uint64_t)gp->n_padded ||
        (uint64_t)gp->k_tiles * (uint64_t)gp->tile_k != (uint64_t)gp->k_padded ||
        (uint64_t)gp->m_tiles * (uint64_t)gp->n_tiles != (uint64_t)gp->tile_count) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m_padded),
            (uint64_t)gp->m_tiles * (uint64_t)gp->tile_m, gp->m_padded);
    }
    if (gp->m_padded < gp->m || gp->n_padded < gp->n || gp->k_padded < gp->k) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, m_padded),
            gp->m, gp->m_padded);
    }
    out_is_i32 = (gp->out_dtype == (uint8_t)LITENPU_DTYPE_INT32) ? 1 : 0;
    if ((gp->flags & (uint16_t)(~LP_DEC_GEMM_FLAG_ALL_MASK)) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, flags),
            (uint64_t)LP_DEC_GEMM_FLAG_ALL_MASK, gp->flags);
    }
    if (((!out_is_i32) && (gp->flags & LP_DEC_GEMM_FLAG_PER_CHANNEL) == 0u) ||
        (gp->flags & LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR) == 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, flags),
            (uint64_t)((out_is_i32 ? 0u : LP_DEC_GEMM_FLAG_PER_CHANNEL) |
                       LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR), gp->flags);
    }
    if (gp->reserved_u16 != 0u || gp->reserved_u8_0 != 0u ||
        gp->reserved_u8_1 != 0u || gp->reserved_u8_2 != 0u ||
        gp->reserved_u8_3 != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, reserved_u16),
            0u, (uint64_t)gp->reserved_u16);
    }
    if (lp_pv_act_dtype_valid(gp->in_dtype) == 0 ||
        lp_pv_gemm_out_dtype_valid(gp->out_dtype) == 0 ||
        lp_pv_w_dtype_valid(gp->w_dtype) == 0 ||
        gp->act_type > (uint8_t)LITENPU_ACT_CLAMP) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, in_dtype),
            1u, gp->in_dtype);
    }
    if ((!out_is_i32 && gp->epilogue_record_bytes != LP_DEC_EPILOGUE_RECORD_BYTES) ||
        (out_is_i32 && gp->epilogue_record_bytes != 0u &&
         gp->epilogue_record_bytes != LP_DEC_EPILOGUE_RECORD_BYTES)) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_record_bytes),
            (uint64_t)LP_DEC_EPILOGUE_RECORD_BYTES, gp->epilogue_record_bytes);
    }
    if (!out_is_i32 && gp->epilogue_count < gp->n) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_count),
            gp->n, gp->epilogue_count);
    }
    if (gp->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
        gp->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
        min_row_stride = (gp->k >> 1) + (gp->k & 1u);
    } else {
        min_row_stride = gp->k;
    }
    if (gp->weight_row_stride_bytes < min_row_stride) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_row_stride_bytes),
            min_row_stride, gp->weight_row_stride_bytes);
    }
    weight_rows = (uint64_t)gp->n * (uint64_t)gp->weight_row_stride_bytes;
    if ((uint64_t)gp->weight_bytes < weight_rows) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_bytes),
            weight_rows, gp->weight_bytes);
    }
    if ((uint64_t)gp->weight_offset + (uint64_t)gp->weight_bytes >
        (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_offset),
            constants_size,
            (uint64_t)gp->weight_offset + gp->weight_bytes);
    }
    epi_bytes = (uint64_t)gp->epilogue_count *
                (uint64_t)LP_DEC_EPILOGUE_RECORD_BYTES;
    if ((uint64_t)gp->epilogue_offset + epi_bytes >
        (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, epilogue_offset),
            constants_size,
            (uint64_t)gp->epilogue_offset + epi_bytes);
    }
    if (gp->weight_scale_count > 0u &&
        (uint64_t)gp->weight_scale_ref +
            ((uint64_t)gp->weight_scale_count << 2) >
            (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_scale_ref),
            constants_size,
            (uint64_t)gp->weight_scale_ref +
                ((uint64_t)gp->weight_scale_count << 2));
    }
    if (gp->weight_zp_count > 0u &&
        (uint64_t)gp->weight_zp_ref + (uint64_t)gp->weight_zp_count >
            (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, weight_zp_ref),
            constants_size,
            (uint64_t)gp->weight_zp_ref + gp->weight_zp_count);
    }
    if (gp->in_scale_ref != 0u &&
        (uint64_t)gp->in_scale_ref + 4ULL > (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, in_scale_ref),
            constants_size, (uint64_t)gp->in_scale_ref + 4ULL);
    }
    if (gp->out_scale_ref != 0u &&
        (uint64_t)gp->out_scale_ref + 4ULL > (uint64_t)constants_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
            params_abs_off + (uint32_t)offsetof(lp_gemm_params_t, out_scale_ref),
            constants_size, (uint64_t)gp->out_scale_ref + 4ULL);
    }
    return LITENPU_OK;
}

static int lp_pv_io_prepack_invalid(
    uint32_t        ndim,
    const uint32_t *shape,
    uint8_t         dtype,
    uint8_t         layout,
    uint32_t        row_stride_bytes,
    uint32_t        byte_size,
    uint32_t       *rows_out,
    uint32_t       *ch_out)
{
    uint32_t ch = 0u;
    uint64_t rows = 1ULL;
    uint64_t need;
    uint32_t i;

    if (rows_out != NULL) {
        *rows_out = 0u;
    }
    if (ch_out != NULL) {
        *ch_out = 0u;
    }
    if (dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return 1;
    }
    if ((layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
         layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && ndim >= 2u) {
        ch = shape[1];
    } else {
        ch = shape[ndim - 1u];
    }
    if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim >= 4u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2] * (uint64_t)shape[3];
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && ndim == 3u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2];
    } else if (layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && ndim >= 3u) {
        rows = (uint64_t)shape[0] * (uint64_t)shape[2];
    } else {
        for (i = 0u; i + 1u < ndim; ++i) {
            if (shape[i] != 0u && rows > UINT64_MAX / (uint64_t)shape[i]) {
                return 1;
            }
            rows *= (uint64_t)shape[i];
        }
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL || ch == 0u) {
        return 1;
    }
    if (row_stride_bytes < ch) {
        return 1;
    }
    if ((uint64_t)rows * (uint64_t)ch != (uint64_t)byte_size) {
        return 1;
    }
    need = rows * (uint64_t)row_stride_bytes;
    if (need > 0xFFFFFFFFULL) {
        return 1;
    }
    if (rows_out != NULL) {
        *rows_out = (uint32_t)rows;
    }
    if (ch_out != NULL) {
        *ch_out = ch;
    }
    return 0;
}

int lp_pv_validate_constants_payload(
    const uint8_t       *constants_raw,
    uint32_t             constants_size,
    uint32_t             constants_off,
    const lp_plan_header_t *ph,
    const uint8_t       *steps_raw,
    uint32_t             step_count,
    uint32_t             steps_off,
    const uint8_t       *buffers_raw,
    uint32_t             buffer_count,
    uint32_t             templates_size,
    lp_load_diag_t      *diag)
{
    lp_constants_header_t ch;
    uint32_t roff[6];
    uint32_t rsize[6];
    uint32_t i;
    uint32_t j;
    uint32_t io_count;
    uint32_t seen_in = 0u;
    uint32_t seen_out = 0u;

    if (constants_size == 0u) {
        if (ph->num_io != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                constants_off, 0u, (uint64_t)ph->num_io);
        }
        if (ph->num_inputs != 0u || ph->num_outputs != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                constants_off, 0u,
                (uint64_t)ph->num_inputs + (uint64_t)ph->num_outputs);
        }
        /* Zero-CONSTANTS structural packages still carry steps/templates:
         * enforce the step-kind/template contract unconditionally. */
        for (i = 0u; i < step_count; ++i) {
            lp_step_t step;
            uint32_t  step_pos = steps_off + i * LP_STEP_BYTES;
            int       src;

            lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
            src = lp_pv_validate_step_kind_template(
                &step, i, step_pos, templates_size, diag);
            if (src != LITENPU_OK) {
                return src;
            }
        }
        return LITENPU_OK;
    }
    if (constants_raw == NULL ||
        constants_size < LP_CONSTANTS_HEADER_BYTES) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off, (uint64_t)LP_CONSTANTS_HEADER_BYTES,
            constants_size);
    }
    lp_dec_unpack_constants_header(constants_raw, &ch);
    if (ch.magic != LP_CONSTANTS_MAGIC) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_MAGIC,
            (uint64_t)LP_CONSTANTS_MAGIC, ch.magic);
    }
    if (ch.version != LP_CONSTANTS_VERSION) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_VERSION,
            (uint64_t)LP_CONSTANTS_VERSION, ch.version);
    }
    if (ch.total_size != constants_size ||
        ch.total_size < LP_CONSTANTS_HEADER_BYTES ||
        (ch.total_size & (LP_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_TOTAL_SIZE,
            constants_size, ch.total_size);
    }
    roff[0]  = ch.weights_offset;    rsize[0] = ch.weights_size;
    roff[1]  = ch.epilogue_offset;   rsize[1] = ch.epilogue_size;
    roff[2]  = ch.params_offset;     rsize[2] = ch.params_size;
    roff[3]  = ch.aux_offset;        rsize[3] = ch.aux_size;
    roff[4]  = ch.op_records_offset; rsize[4] = ch.op_records_size;
    roff[5]  = ch.io_records_offset; rsize[5] = ch.io_records_size;
    for (i = 0u; i < 6u; ++i) {
        uint32_t foff = constants_off + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_OFFSET +
                        i * 8u;
        if (roff[i] < LP_CONSTANTS_HEADER_BYTES ||
            (roff[i] & (LP_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff, (uint64_t)LP_CONSTANTS_HEADER_BYTES, roff[i]);
        }
        if ((rsize[i] & (LP_CONSTANTS_ALIGNMENT - 1u)) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff + 4u, 0u,
                rsize[i] & (LP_CONSTANTS_ALIGNMENT - 1u));
        }
        if ((uint64_t)roff[i] + (uint64_t)rsize[i] >
            (uint64_t)ch.total_size) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                foff + 4u, ch.total_size,
                (uint64_t)roff[i] + (uint64_t)rsize[i]);
        }
    }
    for (i = 0u; i < 6u; ++i) {
        uint64_t si;
        uint64_t ei;
        if (rsize[i] == 0u) {
            continue;
        }
        si = (uint64_t)roff[i];
        ei = si + (uint64_t)rsize[i];
        for (j = i + 1u; j < 6u; ++j) {
            uint64_t sj;
            uint64_t ej;
            if (rsize[j] == 0u) {
                continue;
            }
            sj = (uint64_t)roff[j];
            ej = sj + (uint64_t)rsize[j];
            if (si < ej && sj < ei) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    constants_off + LP_CONSTANTS_HEADER_OFFSET_WEIGHTS_OFFSET +
                    i * 8u, ei, sj);
            }
        }
    }
    if ((uint64_t)ch.record_count * (uint64_t)LP_OP_RECORD_BYTES !=
        (uint64_t)ch.op_records_size) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_OP_RECORDS_SIZE,
            (uint64_t)ch.record_count * (uint64_t)LP_OP_RECORD_BYTES,
            ch.op_records_size);
    }
    if (ch.record_count != step_count) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_RECORD_COUNT,
            step_count, ch.record_count);
    }
    if ((ch.io_records_size % (uint32_t)LP_V6_IO_RECORD_BYTES) != 0u) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_SIZE,
            0u, ch.io_records_size % (uint32_t)LP_V6_IO_RECORD_BYTES);
    }
    io_count = ch.io_records_size / (uint32_t)LP_V6_IO_RECORD_BYTES;
    if (io_count != ph->num_io) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + LP_CONSTANTS_HEADER_OFFSET_IO_RECORDS_SIZE,
            (uint64_t)ph->num_io * (uint64_t)LP_V6_IO_RECORD_BYTES,
            ch.io_records_size);
    }

    /* OpRecord table + per-step payload contract + GEMM params/GemmParams. */
    for (i = 0u; i < step_count; ++i) {
        const uint8_t *rec_raw = constants_raw +
            (size_t)ch.op_records_offset + (size_t)i * LP_OP_RECORD_BYTES;
        uint32_t rec_abs = constants_off + ch.op_records_offset +
            i * LP_OP_RECORD_BYTES;
        lp_op_record_t rec;
        lp_step_t      step;
        uint32_t       step_pos = steps_off + i * LP_STEP_BYTES;
        uint32_t       k;

        for (k = 0u; k < (uint32_t)LP_OP_RECORD_TAIL_BYTES; ++k) {
            if (rec_raw[LP_OP_RECORD_USED_BYTES + k] != 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_OP_RECORD_USED_BYTES + k, 0u,
                    rec_raw[LP_OP_RECORD_USED_BYTES + k]);
            }
        }
        lp_dec_unpack_op_record(rec_raw, &rec);
        if (rec.magic != LP_OP_RECORD_MAGIC) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, magic),
                (uint64_t)LP_OP_RECORD_MAGIC, rec.magic);
        }
        if (rec.version != LP_OP_RECORD_VERSION) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, version),
                (uint64_t)LP_OP_RECORD_VERSION, rec.version);
        }
        if (lp_op_registry_op_known(rec.op_type) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, op_type),
                (uint64_t)LP_OP_TYPE_PRELU, rec.op_type);
        }
        if (lp_pv_op_dtype_valid(rec.in_dtype) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.in_dtype);
        }
        if (lp_pv_op_dtype_valid(rec.w_dtype) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, w_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.w_dtype);
        }
        if (lp_pv_op_dtype_valid((uint8_t)(rec.out_dtype & 0xFFu)) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                (uint64_t)LITENPU_DTYPE_INT8, rec.out_dtype & 0xFFu);
        }
        if ((rec.out_dtype & 0x1800u) != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                0u, rec.out_dtype & 0x1800u);
        }
        if (((uint32_t)(rec.out_dtype >> 8) & 0x07u) > 4u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_dtype),
                4u, (uint32_t)(rec.out_dtype >> 8) & 0x07u);
        }
        if (rec.reserved_u16 != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, reserved_u16),
                0u, rec.reserved_u16);
        }
        if (rec.reserved_slot != 0u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, reserved_slot),
                0u, rec.reserved_slot);
        }
        if (rec.input_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.input_slot);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            rec.input2_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input2_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.input2_slot);
        }
        if (rec.output_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, output_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.output_slot);
        }
        if (rec.weight_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.weight_slot);
        }
        if (rec.epilogue_slot > LP_DEC_OP_RECORD_SLOT_MAX) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_slot),
                LP_DEC_OP_RECORD_SLOT_MAX, rec.epilogue_slot);
        }
        if ((uint32_t)rec.input_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input_slot),
                buffer_count, rec.input_slot);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            (uint32_t)rec.input2_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, input2_slot),
                buffer_count, rec.input2_slot);
        }
        if ((uint32_t)rec.output_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, output_slot),
                buffer_count, rec.output_slot);
        }
        if ((uint32_t)rec.weight_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_slot),
                buffer_count, rec.weight_slot);
        }
        if ((uint32_t)rec.epilogue_slot >= buffer_count) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_slot),
                buffer_count, rec.epilogue_slot);
        }
        if ((uint64_t)rec.in_arena_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input_slot),
                rec.in_arena_off);
        }
        if (rec.input2_slot != LP_DEC_OP_RECORD_SLOT_NONE &&
            (uint64_t)rec.in2_arena_off >
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input2_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, in2_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.input2_slot),
                rec.in2_arena_off);
        }
        if ((uint64_t)rec.out_arena_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.output_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, out_arena_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.output_slot),
                rec.out_arena_off);
        }
        if ((uint64_t)rec.weight_pkg_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.weight_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, weight_pkg_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.weight_slot),
                rec.weight_pkg_off);
        }
        if ((uint64_t)rec.epilogue_pkg_off >
            lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.epilogue_slot)) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                rec_abs + (uint32_t)offsetof(lp_op_record_t, epilogue_pkg_off),
                lp_ldi_buffer_size(buffers_raw, (uint32_t)rec.epilogue_slot),
                rec.epilogue_pkg_off);
        }

        lp_ldi_unpack_step(steps_raw + (size_t)i * LP_STEP_BYTES, &step);
        {
            int src = lp_pv_validate_step_kind_template(
                &step, i, step_pos, templates_size, diag);
            if (src != LITENPU_OK) {
                return src;
            }
        }
        if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW &&
            (rec.layer_flags &
             (uint16_t)LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
            if ((rec.op_type != (uint8_t)LITENPU_OP_CONV2D &&
                 rec.op_type != (uint8_t)LITENPU_OP_GEMM) ||
                (rec.layer_flags &
                 (uint16_t)LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PLAN,
                    rec_abs + (uint32_t)offsetof(lp_op_record_t, layer_flags),
                    (uint64_t)LITENPU_LAYER_FLAG_IM2COL_NEEDED,
                    rec.layer_flags);
            }
        }
        if (step.payload_kind == (uint8_t)LP_PAYLOAD_NONE) {
            uint64_t expected_off = (uint64_t)ch.op_records_offset +
                                    (uint64_t)i * (uint64_t)LP_OP_RECORD_BYTES;
            if (step.payload_size != LP_DEC_OP_RECORD_BYTES ||
                (uint64_t)step.payload_offset != expected_off) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    step_pos + LP_STEP_OFFSET_PAYLOAD_OFFSET,
                    expected_off, step.payload_offset);
            }
        } else if (step.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            lp_compute_payload_t cp;
            lp_gemm_params_t     gp;
            uint32_t             cp_abs = constants_off + step.payload_offset;
            const uint8_t       *cp_raw = constants_raw + step.payload_offset;

            lp_ldi_unpack_compute_payload(cp_raw, &cp);
            if (cp.op_kind != (uint16_t)LP_DEC_PAYLOAD_OP_KIND_GEMM) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_OP_KIND,
                    LP_DEC_PAYLOAD_OP_KIND_GEMM, cp.op_kind);
            }
            if ((cp.flags & (uint16_t)(~LP_DEC_PAYLOAD_FLAG_ALL_MASK)) != 0u) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS,
                    LP_DEC_PAYLOAD_FLAG_ALL_MASK, cp.flags);
            }
            if (((uint32_t)(cp.flags >> LP_DEC_PAYLOAD_ACT_TYPE_SHIFT) &
                 LP_DEC_PAYLOAD_ACT_TYPE_MASK) >
                (uint32_t)LITENPU_ACT_CLAMP) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_FLAGS,
                    (uint64_t)LITENPU_ACT_CLAMP,
                    (uint32_t)(cp.flags >> LP_DEC_PAYLOAD_ACT_TYPE_SHIFT) &
                        LP_DEC_PAYLOAD_ACT_TYPE_MASK);
            }
            if (cp.params_size != LP_DEC_GEMM_PARAMS_BYTES) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_SIZE,
                    (uint64_t)LP_DEC_GEMM_PARAMS_BYTES, cp.params_size);
            }
            if ((uint64_t)cp.params_offset +
                    (uint64_t)cp.params_size >
                (uint64_t)constants_size) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                    LP_SECTION_ID_STEPS, i, LP_LOAD_INDEX_NONE,
                    cp_abs + LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET,
                    constants_size,
                    (uint64_t)cp.params_offset + cp.params_size);
            }
            lp_dec_unpack_gemm_params(
                constants_raw + cp.params_offset, &gp);
            {
                int grc = lp_pv_validate_gemm_record(
                    &gp, constants_size,
                    constants_off + cp.params_offset, diag);
                if (grc != LITENPU_OK) {
                    return grc;
                }
            }
        }
    }

    /* V6IoRecord validation + plan direction cardinality. */
    for (i = 0u; i < io_count; ++i) {
        const uint8_t *raw = constants_raw + (size_t)ch.io_records_offset +
                             (size_t)i * (size_t)LP_V6_IO_RECORD_BYTES;
        uint32_t rec_abs = constants_off + ch.io_records_offset +
                           i * LP_V6_IO_RECORD_BYTES;
        uint8_t  direction = raw[LP_V6_IO_RECORD_OFFSET_DIRECTION];
        uint8_t  dtype = raw[LP_V6_IO_RECORD_OFFSET_DTYPE];
        uint8_t  ndim = raw[LP_V6_IO_RECORD_OFFSET_NDIM];
        uint32_t arena_offset = lp_ldi_rd32(raw + LP_V6_IO_RECORD_OFFSET_ARENA_OFFSET);
        uint32_t byte_size = lp_ldi_rd32(raw + LP_V6_IO_RECORD_OFFSET_BYTE_SIZE);
        uint32_t row_stride_bytes = lp_ldi_rd32(raw + LP_V6_IO_RECORD_OFFSET_ROW_STRIDE_BYTES);
        uint32_t scale_bits = lp_ldi_rd32(raw + LP_V6_IO_RECORD_OFFSET_SCALE);
        uint32_t shape[4];
        uint32_t name_len = 0u;
        uint32_t d;
        uint8_t  layout = raw[LP_V6_IO_RECORD_OFFSET_LAYOUT];
        uint8_t  prepack_kind = raw[LP_V6_IO_RECORD_OFFSET_PREPACK_KIND];
        int      seen_nul = 0;
        uint64_t count = 1ULL;
        uint64_t expected_bytes;
        uint64_t row_elems;
        uint64_t row_bytes;
        uint32_t elem_bytes = 1u;
        int      packed4 = 0;

        if (direction > (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_DIRECTION, LITENPU_IO_DIR_STATE_INOUT, direction);
        }
        if (dtype < (uint8_t)LITENPU_DTYPE_INT8 ||
            dtype > (uint8_t)LITENPU_DTYPE_FP32) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_DTYPE, LITENPU_DTYPE_FP32, dtype);
        }
        if (ndim == 0u || ndim > 4u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_NDIM, 4u, ndim);
        }
        for (d = 0u; d < (uint32_t)LP_V6_IO_RECORD_NAME_BYTES; ++d) {
            uint8_t c = raw[LP_V6_IO_RECORD_OFFSET_NAME + d];
            if (seen_nul != 0) {
                if (c != 0u) {
                    return lp_pv_constants_fail(diag,
                        LITENPU_ERR_BAD_PACKAGE,
                        rec_abs + LP_V6_IO_RECORD_OFFSET_NAME + d, 0u, c);
                }
            } else if (c == 0u) {
                seen_nul = 1;
                name_len = d;
            }
        }
        if (seen_nul == 0) {
            name_len = (uint32_t)LP_V6_IO_RECORD_NAME_BYTES;
        }
        if (lp_ldi_validate_utf8(raw + LP_V6_IO_RECORD_OFFSET_NAME, name_len) == 0) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_NAME, 0u, name_len);
        }
        if (layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_LAYOUT, LITENPU_IO_LAYOUT_LOGICAL, layout);
        }
        if (scale_bits == 0u ||
            (scale_bits & 0x80000000u) != 0u ||
            (scale_bits & 0x7F800000u) == 0x7F800000u) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_SCALE, 1u, scale_bits);
        }
        for (d = 0u; d < 4u; ++d) {
            shape[d] = lp_ldi_rd32(raw + LP_V6_IO_RECORD_OFFSET_SHAPE0 + d * 4u);
        }
        for (d = 0u; d < (uint32_t)ndim; ++d) {
            if (shape[d] == 0u) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_V6_IO_RECORD_OFFSET_SHAPE0 + d * 4u, 1u, shape[d]);
            }
            if (count > UINT64_MAX / (uint64_t)shape[d]) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_V6_IO_RECORD_OFFSET_SHAPE0 + d * 4u, UINT64_MAX, count);
            }
            count *= (uint64_t)shape[d];
        }
        if (dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
            dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
            packed4 = 1;
            expected_bytes = (count + 1ULL) >> 1;
        } else {
            if (dtype == (uint8_t)LITENPU_DTYPE_INT16 ||
                dtype == (uint8_t)LITENPU_DTYPE_FP16 ||
                dtype == (uint8_t)LITENPU_DTYPE_BF16) {
                elem_bytes = 2u;
            } else if (dtype == (uint8_t)LITENPU_DTYPE_INT32 ||
                       dtype == (uint8_t)LITENPU_DTYPE_FP32) {
                elem_bytes = 4u;
            }
            if (count > UINT64_MAX / (uint64_t)elem_bytes) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_V6_IO_RECORD_OFFSET_BYTE_SIZE, UINT64_MAX, count);
            }
            expected_bytes = count * (uint64_t)elem_bytes;
        }
        if (expected_bytes > 0xFFFFFFFFULL ||
            (uint64_t)byte_size != expected_bytes) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                rec_abs + LP_V6_IO_RECORD_OFFSET_BYTE_SIZE, expected_bytes, byte_size);
        }
        if ((layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW ||
             layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) && ndim >= 2u) {
            row_elems = (uint64_t)shape[1];
        } else {
            row_elems = (uint64_t)shape[ndim - 1u];
        }
        if (packed4 == 0) {
            row_bytes = row_elems * (uint64_t)elem_bytes;
            if (row_stride_bytes != 0u &&
                (uint64_t)row_stride_bytes < row_bytes) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_V6_IO_RECORD_OFFSET_ROW_STRIDE_BYTES,
                    row_bytes, row_stride_bytes);
            }
        }
        if (prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE) {
            if (prepack_kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC ||
                lp_pv_io_prepack_invalid(ndim, shape, dtype, layout,
                    row_stride_bytes, byte_size, NULL, NULL) != 0) {
                return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                    rec_abs + LP_V6_IO_RECORD_OFFSET_PREPACK_KIND,
                    (uint64_t)LITENPU_IO_PREPACK_CH_PAD_NHWC,
                    prepack_kind);
            }
        }
        if ((uint64_t)arena_offset + (uint64_t)byte_size >
            (uint64_t)ph->total_arena_bytes) {
            return lp_pv_constants_fail(diag, LITENPU_ERR_BOUNDS,
                rec_abs + LP_V6_IO_RECORD_OFFSET_ARENA_OFFSET,
                ph->total_arena_bytes,
                (uint64_t)arena_offset + byte_size);
        }
        if (direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
            direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            seen_in += 1u;
        }
        if (direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
            direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            seen_out += 1u;
        }
    }
    if (seen_in != ph->num_inputs) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 52u, ph->num_inputs, seen_in);
    }
    if (seen_out != ph->num_outputs) {
        return lp_pv_constants_fail(diag, LITENPU_ERR_BAD_PACKAGE,
            constants_off + 52u, ph->num_outputs, seen_out);
    }
    return LITENPU_OK;
}
