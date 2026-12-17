/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 5 mechanical OpRecord -> `litenpu_cpu_op_desc_t` mapper and CPU step
 * executor. Freestanding C99: no allocation, no POSIX/libc I/O, no mutable
 * global state, no dynamic hooks/callbacks, and no 64-bit `/` or `%`.
 */

#include "litenpu_types.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_plan_decode.h"
#include "litenpu_layout.h"
#include "litenpu_cpu_step.h"
#include "litenpu_cpu_step_helpers.h"
#include "litenpu_cpu_fallback_ops.h"

/* Mechanical OpRecord -> `litenpu_cpu_op_desc_t` Mapping ---------------------------------------- */

#define CS_WHR_X_SCALAR        (1u << 0)
#define CS_WHR_Y_SCALAR        (1u << 1)
#define CS_WHR_COND_I32        (1u << 2)
#define CS_WHR_BCAST_MASK      0x3u
#define CS_WHR_X_BCAST_SHIFT   2u
#define CS_WHR_Y_BCAST_SHIFT   4u
#define CS_WHR_BCAST_ROW       1u
#define CS_WHR_BCAST_COL       2u
#define CS_WHR_BCAST_SCALAR    3u

static void cs_bcast_rows_cols(
    uint32_t  bcast_code,
    uint32_t  hw_rows,
    uint32_t  channels,
    uint32_t *rows_out,
    uint32_t *cols_out)
{
    switch (bcast_code & CS_WHR_BCAST_MASK) {
    case CS_WHR_BCAST_ROW:
        *rows_out = 1u;
        *cols_out = channels;
        break;
    case CS_WHR_BCAST_COL:
        *rows_out = hw_rows;
        *cols_out = 1u;
        break;
    case CS_WHR_BCAST_SCALAR:
        *rows_out = 1u;
        *cols_out = 1u;
        break;
    default:
        *rows_out = hw_rows;
        *cols_out = channels;
        break;
    }
}

static int cs_build_desc_impl(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    litenpu_cpu_op_desc_t        *out_desc,
    litenpu_cpu_exec_layout_t    *out_lay)
{
    uint16_t               aux_u16;
    uint8_t                out_dt;
    uint8_t                pre_dt;
    int                    fused_lut;
    int                    per_ch;
    int                    hw_accel;
    uint32_t               s1_str  = 0u;
    uint32_t               s2_str  = 0u;
    uint32_t               dst_str = 0u;
    uint32_t               res_in_rows;
    uint32_t               res_in_cols;
    uint32_t               res_out_rows;
    uint32_t               res_out_cols;
    uint32_t               res_in2_rows;
    uint32_t               res_in2_cols;
    uint8_t                in_dt;
    uint8_t                in2_dt = 0u;
    int                    resolve_in1 = 1;
    int                    resolve_in2 = 1;
    cs_operand_layout_t    in1_layout;
    cs_operand_layout_t    in2_layout;
    cs_operand_layout_t    out_layout;
    cs_operand_layout_t    where_layout;
    int                    have_in1_layout = 0;
    int                    have_in2_layout = 0;
    int                    have_out_layout = 0;
    int                    have_where_layout = 0;
    const uint8_t         *in_ptr  = NULL;
    const uint8_t         *in2_ptr = NULL;
    const uint8_t         *out_ptr = NULL;
    const uint8_t         *w_ptr   = NULL;
    const uint8_t         *epi_ptr = NULL;
    int                    rc;

    if (rec == NULL || ctx == NULL || out_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_validate_op_record(rec);
    if (rc != LITENPU_OK) {
        return rc;
    }
    cs_zero(out_desc, sizeof(*out_desc));
    out_desc->op_type = (litenpu_op_t)rec->op_type;
    out_desc->caps    = ctx->caps;
    if (rec->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }

    rc = cs_ptr_at(ctx, rec->input_slot, rec->in_arena_off, &in_ptr);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (rec->input2_slot != LP_DEC_OP_RECORD_SLOT_NONE) {
        rc = cs_ptr_at(ctx, rec->input2_slot, rec->in2_arena_off, &in2_ptr);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    rc = cs_ptr_at(ctx, rec->output_slot, rec->out_arena_off, &out_ptr);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (rec->op_type != (uint8_t)LITENPU_OP_WHERE_SELECT) {
        rc = cs_ptr_at(ctx, rec->weight_slot, rec->weight_pkg_off, &w_ptr);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    rc = cs_ptr_at(ctx, rec->epilogue_slot, rec->epilogue_pkg_off, &epi_ptr);
    if (rc != LITENPU_OK) {
        return rc;
    }

    aux_u16   = (uint16_t)((uint16_t)rec->param3 | ((uint16_t)rec->param4 << 8));
    out_dt    = (uint8_t)(rec->out_dtype & 0xFFu);
    if (out_dt == 0u) {
        out_dt = (uint8_t)LITENPU_DTYPE_INT8;
    }
    fused_lut = (rec->layer_flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u;
    pre_dt    = fused_lut
        ? (((rec->param5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u)
           ? (uint8_t)LITENPU_DTYPE_UINT8
           : (uint8_t)LITENPU_DTYPE_INT8)
        : out_dt;
    per_ch   = (rec->layer_flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u;
    hw_accel = (rec->layer_flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u;

    in_dt       = (uint8_t)rec->in_dtype;

    res_in_rows   = (uint32_t)rec->in_h * (uint32_t)rec->in_w;
    res_in_cols   = (uint32_t)rec->in_c;
    res_out_rows  = (uint32_t)rec->out_h * (uint32_t)rec->out_w;
    res_out_cols  = (uint32_t)rec->out_c;
    res_in2_rows  = res_in_rows;
    res_in2_cols  = res_in_cols;

    if (rec->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint32_t bmask = (uint32_t)aux_u16;
        uint32_t x_bcast = (bmask >> CS_WHR_X_BCAST_SHIFT) & CS_WHR_BCAST_MASK;
        cs_bcast_rows_cols(x_bcast, res_out_rows, res_out_cols,
                           &res_in2_rows, &res_in2_cols);
        if ((rec->param0 & CS_WHR_X_SCALAR) != 0u ||
            rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            resolve_in2 = 0;
        }
    } else if (rec->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t bmm_b = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
        uint32_t bmm_m;
        uint32_t total_m = 0u;
        uint32_t kv_repeat = (rec->kernel_packed > 1u)
            ? (uint32_t)rec->kernel_packed : 1u;
        uint32_t b_batches;
        int      transpose_b =
            (rec->layer_flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u;
        int      broadcast_in2 =
            (rec->layer_flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u;
        uint32_t k_cols = (uint32_t)rec->in_c;
        uint32_t n_cols = (uint32_t)rec->out_c;
        uint32_t b_cols = transpose_b ? k_cols : n_cols;
        uint32_t b_rows = transpose_b ? n_cols : k_cols;

        bmm_m = (bmm_b > 1u && (uint32_t)rec->in_h == bmm_b &&
                 (uint32_t)rec->out_h == bmm_b)
            ? (uint32_t)rec->in_w
            : ((uint32_t)rec->out_h * (uint32_t)rec->out_w);
        if (cs_mul_u32(bmm_b, bmm_m, &total_m) != LITENPU_OK) {
            total_m = 0u;
        }
        res_in_rows = total_m;
        res_in_cols = k_cols;
        res_out_rows = total_m;
        res_out_cols = n_cols;
        if (broadcast_in2) {
            b_batches = 1u;
        } else {
            uint32_t q = (kv_repeat > 0u) ? (bmm_b / kv_repeat) : bmm_b;
            b_batches = (q > 0u) ? q : 1u;
        }
        if (cs_mul_u32(b_batches, b_rows, &res_in2_rows) != LITENPU_OK) {
            res_in2_rows = 0u;
        }
        res_in2_cols = b_cols;
        if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            resolve_in2 = 0;
        }
    } else if (rec->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
               rec->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        uint32_t ch = (rec->out_c > 0u) ? (uint32_t)rec->out_c
                                        : (uint32_t)rec->in_c;
        res_in2_cols = ch;
        res_in2_rows = ((rec->layer_flags &
                         LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u)
            ? 1u : res_out_rows;
        if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            resolve_in2 = 0;
        }
    } else if (rec->op_type == (uint8_t)LITENPU_OP_QUANTIZE_INPUT ||
               rec->op_type == (uint8_t)LITENPU_OP_DEQUANTIZE_OUTPUT) {
        res_in_rows = res_out_rows;
        res_in_cols = (uint32_t)rec->in_c;
        resolve_in2 = 0;
    } else if (rec->op_type == (uint8_t)LITENPU_OP_GATHER) {
        uint32_t vocab = (uint32_t)rec->pads_packed;
        res_in_rows = (vocab > 0u) ? vocab : res_in_rows;
        res_in_cols = (uint32_t)rec->out_c;
        if ((rec->param0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            uint8_t table_dt = (rec->w_dtype != 0u)
                ? (uint8_t)rec->w_dtype : out_dt;
            rc = cs_resolve_operand_layout(
                ctx, rec->weight_slot, rec->weight_pkg_off, 0, table_dt,
                res_in_rows, res_in_cols, (uint8_t)LP_ACCESS_MODE_READ,
                &in1_layout);
            if (rc != LITENPU_OK) {
                return rc;
            }
            have_in1_layout = 1;
            s1_str = in1_layout.row_stride_elems;
            resolve_in1 = 0;
        }
        resolve_in2 = 0;
    }

    if (resolve_in1 && rec->input_slot != LP_DEC_OP_RECORD_SLOT_NONE) {
        rc = cs_resolve_operand_layout(
            ctx, rec->input_slot, rec->in_arena_off, 0, in_dt,
            res_in_rows, res_in_cols, (uint8_t)LP_ACCESS_MODE_READ,
            &in1_layout);
        if (rc != LITENPU_OK) {
            return rc;
        }
        have_in1_layout = 1;
        if (rec->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT &&
            (rec->param0 & CS_WHR_COND_I32) != 0u) {
            s1_str = in1_layout.row_stride_bytes;
        } else {
            s1_str = in1_layout.row_stride_elems;
        }
    }
    if (resolve_in2 && rec->input2_slot != LP_DEC_OP_RECORD_SLOT_NONE) {
        int      in2_dtype_any = 1;
        uint8_t  in2_dtype_req = (uint8_t)rec->w_dtype;
        if (rec->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
            rec->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
            rec->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            in2_dtype_any = 0;
        }
        rc = cs_resolve_operand_layout(
            ctx, rec->input2_slot, rec->in2_arena_off, in2_dtype_any,
            in2_dtype_req, res_in2_rows, res_in2_cols,
            (uint8_t)LP_ACCESS_MODE_READ, &in2_layout);
        if (rc != LITENPU_OK) {
            return rc;
        }
        have_in2_layout = 1;
        s2_str = in2_layout.row_stride_elems;
        in2_dt = in2_layout.dtype;
    }
    if (rec->output_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = cs_resolve_operand_layout(
        ctx, rec->output_slot, rec->out_arena_off, 0, out_dt,
        res_out_rows, res_out_cols, (uint8_t)LP_ACCESS_MODE_WRITE,
        &out_layout);
    if (rc != LITENPU_OK) {
        return rc;
    }
    have_out_layout = 1;
    dst_str = out_layout.row_stride_elems;
    if (have_in2_layout == 0) {
        if (rec->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
            in2_dt = out_dt;
        } else {
            uint32_t probe_elem = 0u;
            if (lp_layout_dtype_elem_bytes((uint8_t)rec->w_dtype,
                                           &probe_elem) == LITENPU_OK) {
                in2_dt = (uint8_t)rec->w_dtype;
            } else {
                in2_dt = (uint8_t)LITENPU_DTYPE_INT8;
            }
        }
    }
    (void)have_in1_layout;
    (void)have_out_layout;

    out_desc->op_type        = (litenpu_op_t)rec->op_type;
    out_desc->caps           = ctx->caps;
    out_desc->in1            = in_ptr;
    out_desc->in2            = in2_ptr;
    out_desc->weights        = w_ptr;
    out_desc->epilogue       = epi_ptr;
    out_desc->out            = (void *)(uintptr_t)out_ptr;
    out_desc->batch          = 1u;
    out_desc->in_h           = rec->in_h;
    out_desc->in_w           = rec->in_w;
    out_desc->in_c           = rec->in_c;
    out_desc->out_h          = rec->out_h;
    out_desc->out_w          = rec->out_w;
    out_desc->out_c          = rec->out_c;
    out_desc->in1_row_stride = s1_str;
    out_desc->in2_row_stride = s2_str;
    out_desc->out_row_stride = dst_str;
    out_desc->in1_dtype      = (litenpu_dtype_t)rec->in_dtype;
    out_desc->in2_dtype      = (litenpu_dtype_t)in2_dt;
    out_desc->w_dtype        = (litenpu_dtype_t)rec->w_dtype;
    out_desc->out_dtype      = (litenpu_dtype_t)out_dt;
    out_desc->pre_lut_dtype  = (litenpu_dtype_t)pre_dt;
    out_desc->in1_zp         = (int32_t)rec->in_zp;
    out_desc->in2_zp         = cs_i8_from_u8(rec->param2);
    out_desc->out_zp         = (int32_t)rec->out_zp;
    out_desc->clamp_min      = rec->clamp_min;
    out_desc->clamp_max      = rec->clamp_max;
    /* v6 compiler lowering always tile-packs GEMM/CONV2D/DEPTHWISE_CONV2D
     * weights regardless of `HW_ACCELERATED`; the op-type switch below maps
     * the matching packed vs raw weight layout. */
    out_desc->weights_packed = false;
    out_desc->per_channel    = (per_ch != 0);
    out_desc->asym_w_zp      = ((rec->layer_flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
    out_desc->transpose_b    = ((rec->layer_flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
    out_desc->broadcast_in2  = ((rec->layer_flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
    out_desc->exclude_pad    = ((rec->param5 & LITENPU_SUBFLAG_POOL_EXCLUDE_PAD) != 0u);
    {
        int out_tail = 0;
        rc = lp_layout_row_has_tail(out_layout.row_stride_bytes,
                                    res_out_cols, out_layout.elem_bytes,
                                    &out_tail);
        if (rc != LITENPU_OK) {
            return rc;
        }
        out_desc->strided_out_pad_zp = (out_tail != 0);
    }
    out_desc->argmax_out_i32 = (out_dt == (uint8_t)LITENPU_DTYPE_INT32);

    if ((rec->layer_flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) {
        out_desc->group_size = 1u << (uint32_t)(rec->param1 & 0x0Fu);
    }

    switch (rec->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        uint32_t n_rec_cnt = 0u;
        uint64_t epi_bytes = 0ULL;
        uint32_t epi_rec;
        out_desc->weights_packed = true;
        rc = lp_layout_epi_plan((uint32_t)rec->out_c,
                                (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_MAX, 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &n_rec_cnt, &epi_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        (void)n_rec_cnt;
        epi_rec = (uint32_t)epi_bytes;
        out_desc->lut256            = cs_lut_ptr(rec, epi_ptr, epi_rec);
        out_desc->k_padded_override = rec->k_padded;
        out_desc->tile_blocked_in =
            ((rec->layer_flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) &&
            ((rec->layer_flags & (LITENPU_LAYER_FLAG_IM2COL_NEEDED |
                                  LITENPU_LAYER_FLAG_SPATIAL_IM2COL)) == 0u);
        out_desc->tile_blocked_out =
            ((rec->layer_flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u);
        if (rec->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            uint32_t groups = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
            cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
            out_desc->kh         = (uint8_t)kh;
            out_desc->kw         = (uint8_t)kw;
            out_desc->stride_h   = (uint8_t)sh;
            out_desc->stride_w   = (uint8_t)sw;
            out_desc->dilation_h = (uint8_t)(((rec->param0 >> 4) & 0x0Fu)
                ? ((rec->param0 >> 4) & 0x0Fu) : 1u);
            out_desc->dilation_w = (uint8_t)((rec->param0 & 0x0Fu)
                ? (rec->param0 & 0x0Fu) : 1u);
            out_desc->pad_top    = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
            out_desc->pad_left   = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
            out_desc->groups     = groups;
            out_desc->spatial_im2col_packed =
                ((rec->layer_flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u);
            if (groups > 1u) {
                uint32_t c_out_g = 0u;
                uint32_t n_pad_g = 0u;
                if (lp_layout_group_extent((uint32_t)rec->out_c, groups,
                                           &c_out_g) != LITENPU_OK ||
                    lp_layout_group_extent((uint32_t)rec->n_padded, groups,
                                           &n_pad_g) != LITENPU_OK ||
                    n_pad_g < c_out_g) {
                    return LITENPU_ERR_BOUNDS;
                }
                out_desc->epi_group_padded = 1;
            } else {
                out_desc->epi_group_padded = 0;
            }
        }
        break;
    }
    case LITENPU_OP_DEPTHWISE_CONV2D: {
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        uint32_t n_pad = 0u;
        uint64_t epi_bytes = 0ULL;
        uint32_t epi_rec;
        out_desc->weights_packed = true;
        rc = lp_layout_epi_plan((uint32_t)rec->out_c,
                                (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_MAX, 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &n_pad, &epi_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        (void)n_pad;
        epi_rec = (uint32_t)epi_bytes;
        cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
        out_desc->kh         = (uint8_t)kh;
        out_desc->kw         = (uint8_t)kw;
        out_desc->stride_h   = (uint8_t)sh;
        out_desc->stride_w   = (uint8_t)sw;
        out_desc->dilation_h = (uint8_t)(((rec->param0 >> 4) & 0x0Fu)
            ? ((rec->param0 >> 4) & 0x0Fu) : 1u);
        out_desc->dilation_w = (uint8_t)((rec->param0 & 0x0Fu)
            ? (rec->param0 & 0x0Fu) : 1u);
        out_desc->pad_top    = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
        out_desc->pad_left   = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
        out_desc->lut256     = cs_lut_ptr(rec, epi_ptr, epi_rec);
        break;
    }
    case LITENPU_OP_CONV_TRANSPOSE2D: {
        out_desc->deconv_interleave =
            ((rec->param5 & LITENPU_SUBFLAG_DECONV_INTERLEAVE) != 0u);
        out_desc->pad_top  = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
        out_desc->pad_left = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
        if (out_desc->deconv_interleave) {
            out_desc->stride_h = (uint8_t)((rec->param1 >> 4) & 0x0Fu);
            out_desc->stride_w = (uint8_t)(rec->param1 & 0x0Fu);
        } else {
            uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
            uint32_t epi_rec_cnt = 0u;
            uint64_t epi_bytes = 0ULL;
            uint32_t epi_rec;
            rc = lp_layout_epi_plan((uint32_t)rec->out_c, 0u,
                                    LP_LAYOUT_EPI_SELECT, 0,
                                    per_ch ? 1 : 0,
                                    LITENPU_CHANNEL_EPILOGUE_BYTES,
                                    &epi_rec_cnt, &epi_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
            (void)epi_rec_cnt;
            epi_rec = (uint32_t)epi_bytes;
            cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
            out_desc->kh         = (uint8_t)kh;
            out_desc->kw         = (uint8_t)kw;
            out_desc->stride_h   = (uint8_t)sh;
            out_desc->stride_w   = (uint8_t)sw;
            out_desc->dilation_h = (uint8_t)(((rec->param0 >> 4) & 0x0Fu)
                ? ((rec->param0 >> 4) & 0x0Fu) : 1u);
            out_desc->dilation_w = (uint8_t)((rec->param0 & 0x0Fu)
                ? (rec->param0 & 0x0Fu) : 1u);
            out_desc->groups     = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
            out_desc->lut256     = cs_lut_ptr(rec, epi_ptr, epi_rec);
        }
        break;
    }
    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D: {
        uint8_t  r1_lo    = (uint8_t)(rec->param1 & 0x0Fu);
        int      req_flag = (r1_lo != 0u || (rec->param0 == 1u && r1_lo == 0u));
        int32_t  in_zpv   = (rec->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->in_zp : (int32_t)rec->in_zp;
        int32_t  pre_zpv  = (pre_dt == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->out_zp : (int32_t)rec->out_zp;
        int      has_epi  = (req_flag || (in_zpv != pre_zpv) ||
                             (rec->in_dtype != pre_dt));
        uint32_t epi_rec  = req_flag ? LITENPU_CHANNEL_EPILOGUE_BYTES : 0u;
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
        out_desc->kh         = (uint8_t)kh;
        out_desc->kw         = (uint8_t)kw;
        out_desc->stride_h   = (uint8_t)sh;
        out_desc->stride_w   = (uint8_t)sw;
        out_desc->dilation_h = (uint8_t)(((rec->param0 >> 4) & 0x0Fu)
            ? ((rec->param0 >> 4) & 0x0Fu) : 1u);
        out_desc->dilation_w = (uint8_t)((rec->param0 & 0x0Fu)
            ? (rec->param0 & 0x0Fu) : 1u);
        out_desc->pad_top    = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
        out_desc->pad_left   = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
        out_desc->epilogue   = has_epi ? epi_ptr : NULL;
        out_desc->lut256     = cs_lut_ptr(rec, epi_ptr, epi_rec);
        break;
    }
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D: {
        uint8_t  r1_lo    = (uint8_t)(rec->param1 & 0x0Fu);
        int      req_flag = (r1_lo != 0u || (rec->param0 == 1u && r1_lo == 0u));
        int32_t  in_zpv   = (rec->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->in_zp : (int32_t)rec->in_zp;
        int32_t  pre_zpv  = (pre_dt == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->out_zp : (int32_t)rec->out_zp;
        int      has_epi  = (req_flag || (in_zpv != pre_zpv) ||
                             (rec->in_dtype != pre_dt));
        uint32_t kh = 0u, kw = 0u, sh = 0u, sw = 0u;
        cs_unpack_kernel_5b(rec, &kh, &kw, &sh, &sw);
        out_desc->kh       = (uint8_t)kh;
        out_desc->kw       = (uint8_t)kw;
        out_desc->stride_h = (uint8_t)sh;
        out_desc->stride_w = (uint8_t)sw;
        out_desc->pad_top  = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
        out_desc->pad_left = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
        out_desc->epilogue = has_epi ? epi_ptr : NULL;
        out_desc->lut256   = cs_lut_ptr(rec, epi_ptr,
                                        LITENPU_CHANNEL_EPILOGUE_BYTES);
        break;
    }
    case LITENPU_OP_ELEMWISE_ADD:
        out_desc->lut256 = cs_lut_ptr(rec, epi_ptr,
                                      2u * LITENPU_CHANNEL_EPILOGUE_BYTES);
        break;
    case LITENPU_OP_ELEMWISE_MUL:
        out_desc->lut256 = cs_lut_ptr(rec, epi_ptr,
                                      LITENPU_CHANNEL_EPILOGUE_BYTES);
        break;
    case LITENPU_OP_LUT_ACT:
        out_desc->lut256 = epi_ptr;
        break;
    case LITENPU_OP_CONCAT: {
        uint8_t axis_flags = (uint8_t)(rec->param5 &
            (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W));
        if (axis_flags == (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) {
            return LITENPU_ERR_BOUNDS;
        }
        out_desc->aux_param = (uint32_t)aux_u16;
        out_desc->lut256    = fused_lut ? epi_ptr : NULL;
        if ((rec->param5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            if (rec->in_h == 0u || rec->in_w == 0u || rec->in_c == 0u ||
                rec->out_h == 0u || rec->in_w != rec->out_w ||
                (rec->out_c != 0u && rec->out_c != rec->in_c) ||
                ((uint64_t)aux_u16 + (uint64_t)rec->in_h) > (uint64_t)rec->out_h) {
                return LITENPU_ERR_BOUNDS;
            }
            out_desc->out_c = rec->in_c;
        } else if ((rec->param5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            if (rec->in_h == 0u || rec->in_w == 0u || rec->in_c == 0u ||
                rec->out_w == 0u || rec->in_h != rec->out_h ||
                (rec->out_c != 0u && rec->out_c != rec->in_c) ||
                ((uint64_t)aux_u16 + (uint64_t)rec->in_w) > (uint64_t)rec->out_w) {
                return LITENPU_ERR_BOUNDS;
            }
            out_desc->out_c = rec->in_c;
        } else {
            if (rec->in_c == 0u || rec->out_h == 0u || rec->out_w == 0u ||
                rec->out_c == 0u ||
                (rec->in_h != 0u && rec->in_h != rec->out_h) ||
                (rec->in_w != 0u && rec->in_w != rec->out_w) ||
                ((uint64_t)aux_u16 + (uint64_t)rec->in_c) > (uint64_t)rec->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            out_desc->in_h = rec->out_h;
            out_desc->in_w = rec->out_w;
        }
        break;
    }
    case LITENPU_OP_SLICE:
        /* Full-width 32-bit slice offsets/steps are handled in the dedicated
         * path of `litenpu_cpu_step_exec` (descriptor pad_top/pad_left are u8). */
        break;
    case LITENPU_OP_PAD:
        out_desc->pad_top   = (uint8_t)((rec->pads_packed >> 24) & 0xFFu);
        out_desc->pad_left  = (uint8_t)((rec->pads_packed >> 16) & 0xFFu);
        out_desc->aux_param = (uint32_t)aux_u16;
        out_desc->in1_zp    = (int32_t)(uint8_t)rec->param2;
        out_desc->pad_mode  = rec->param0;
        break;
    case LITENPU_OP_RESIZE_NEAREST:
        if (rec->out_c == 0u || rec->out_c != rec->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        out_desc->stride_h = (uint8_t)((rec->param1 >> 4) & 0x0Fu);
        out_desc->stride_w = (uint8_t)(rec->param1 & 0x0Fu);
        break;
    case LITENPU_OP_GATHER:
        out_desc->aux_param      = (uint32_t)rec->pads_packed;
        out_desc->in1_row_stride = s1_str;
        if ((rec->param0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            out_desc->in1 = w_ptr;
            out_desc->in2 = in_ptr;
        } else if ((rec->param0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            out_desc->in1 = in_ptr;
            out_desc->in2 = w_ptr;
        } else {
            out_desc->in1 = in_ptr;
            out_desc->in2 = in2_ptr;
        }
        break;
    case LITENPU_OP_BATCHED_MATMUL: {
        uint32_t bmm_b = (aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u;
        uint32_t bmm_m = (bmm_b > 1u && rec->in_h == bmm_b && rec->out_h == bmm_b)
            ? (uint32_t)rec->in_w
            : ((uint32_t)rec->out_h * (uint32_t)rec->out_w);
        uint32_t n_epi_b = 0u;
        uint64_t epi_bytes = 0ULL;
        uint32_t epi_rec;
        rc = lp_layout_epi_plan((uint32_t)rec->out_c,
                                (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_SELECT,
                                hw_accel ? 1 : 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &n_epi_b, &epi_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        (void)n_epi_b;
        epi_rec = (uint32_t)epi_bytes;
        out_desc->batch                      = bmm_b;
        out_desc->out_h                      = bmm_m;
        out_desc->out_w                      = 1u;
        out_desc->aux_param                  = (rec->kernel_packed > 1u)
            ? (uint32_t)rec->kernel_packed : 1u;
        out_desc->lut256                     = cs_lut_ptr(rec, epi_ptr, epi_rec);
        out_desc->bmm_zp_bias_already_in_epi = 1;
        out_desc->k_padded_override          = rec->k_padded;
        break;
    }
    case LITENPU_OP_TRANSPOSE_2D:
        out_desc->transpose_subop = rec->param0;
        if (out_desc->transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint32_t m_rows = rec->out_c;
            uint32_t n_cols = rec->in_c;
            uint32_t in_tot = (uint32_t)rec->in_h * (uint32_t)rec->in_w;
            uint32_t b_t = (aux_u16 > 1u) ? (uint32_t)aux_u16
                : ((m_rows > 0u && in_tot >= m_rows) ? (in_tot / m_rows) : 1u);
            out_desc->batch = b_t;
            out_desc->in_h  = 1u;
            out_desc->in_w  = 1u;
            out_desc->in_c  = n_cols;
            out_desc->out_c = m_rows;
        } else if (out_desc->transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
            uint32_t d1 = rec->out_w;
            uint32_t d2 = rec->in_w;
            uint32_t b_t = (rec->in_h == d1 && rec->out_h == d2)
                ? ((aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u)
                : ((d1 > 0u) ? ((uint32_t)rec->in_h / d1) : 1u);
            out_desc->batch   = b_t;
            out_desc->swap_d1 = d1;
            out_desc->swap_d2 = d2;
            out_desc->in_c    = rec->in_c;
            out_desc->out_c   = rec->in_c;
        } else {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        break;
    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM: {
        uint32_t base_m  = (uint32_t)rec->out_h * (uint32_t)rec->out_w;
        uint32_t b_n     = (aux_u16 > 1u && (uint32_t)rec->m_padded != base_m)
            ? (uint32_t)aux_u16 : 1u;
        uint32_t n_aff   = per_ch ? (uint32_t)rec->in_c : 1u;
        uint32_t epi_rec_cnt;
        uint64_t epi_bytes = 0ULL;
        uint32_t epi_rec;
        epi_rec_cnt = 1u + n_aff;
        rc = lp_layout_epi_bytes(epi_rec_cnt,
                                 LITENPU_CHANNEL_EPILOGUE_BYTES,
                                 &epi_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        epi_rec = (uint32_t)epi_bytes;
        out_desc->batch  = b_n;
        out_desc->lut256 = cs_lut_ptr(rec, epi_ptr, epi_rec);
        break;
    }
    case LITENPU_OP_SOFTMAX: {
        int      is_causal = ((rec->param0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u);
        uint32_t base_m    = (uint32_t)rec->out_h * (uint32_t)rec->out_w;
        uint32_t b_s       = (!is_causal && aux_u16 > 1u &&
                              (uint32_t)rec->m_padded != base_m)
            ? (uint32_t)aux_u16 : 1u;
        out_desc->batch       = b_s;
        out_desc->causal_mask = (is_causal != 0);
        out_desc->aux_param   = is_causal
            ? ((aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u)
            : 1u;
        out_desc->softmax_seq_rows_per_head =
            (rec->out_w > 0u) ? (uint32_t)rec->out_w : 1u;
        out_desc->lut256 = cs_lut_ptr(rec, epi_ptr,
                                      LITENPU_CHANNEL_EPILOGUE_BYTES);
        break;
    }
    case LITENPU_OP_RESIZE_BILINEAR:
        out_desc->resize_mode    = rec->param0;
        out_desc->resize_requant =
            ((rec->param1 & 0x0Fu) != 0u);
        break;
    case LITENPU_OP_DEPTH_TO_SPACE:
        out_desc->d2s_flags = rec->param0;
        out_desc->blocksize = (aux_u16 > 0u) ? aux_u16 : (uint16_t)rec->param1;
        break;
    case LITENPU_OP_GROUPNORM:
        out_desc->num_groups       = (aux_u16 > 0u) ? aux_u16 : 1u;
        out_desc->groupnorm_params = w_ptr;
        break;
    case LITENPU_OP_REDUCE_OP:
        out_desc->reduce_mode      = rec->param0;
        out_desc->reduce_axis_mask = rec->param1;
        break;
    case LITENPU_OP_WHERE_SELECT: {
        uint8_t        w_sub = rec->param5;
        const uint8_t *epi_c = epi_ptr;
        int            y_scalar = ((rec->param0 & CS_WHR_Y_SCALAR) != 0u);

        out_desc->where_sflags     = rec->param0;
        out_desc->where_x_scalar_b = rec->param1;
        out_desc->where_y_scalar_b = rec->param2;
        out_desc->where_bcast_mask = aux_u16;
        out_desc->where_y_row_stride = 0u;
        out_desc->where_y = NULL;
        if (!y_scalar) {
            const uint8_t *yp = NULL;
            uint32_t       y_rows = 0u;
            uint32_t       y_cols = 0u;
            uint32_t       y_bcast =
                ((uint32_t)aux_u16 >> CS_WHR_Y_BCAST_SHIFT) &
                CS_WHR_BCAST_MASK;
            uint8_t        y_dt = (rec->w_dtype != 0u)
                ? (uint8_t)rec->w_dtype : out_dt;
            cs_bcast_rows_cols(y_bcast, res_out_rows, res_out_cols,
                               &y_rows, &y_cols);
            rc = cs_resolve_operand_layout(
                ctx, CS_OPERAND_SLOT_ANY, rec->pads_packed, 0, y_dt,
                y_rows, y_cols, (uint8_t)LP_ACCESS_MODE_READ, &where_layout);
            if (rc != LITENPU_OK) {
                return rc;
            }
            have_where_layout = 1;
            rc = cs_ptr_at(ctx, where_layout.slot, rec->pads_packed, &yp);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (yp == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            out_desc->where_y = yp;
            out_desc->where_y_row_stride = where_layout.row_stride_elems;
        }
        if (epi_c != NULL) {
            if ((w_sub & 1u) != 0u) {
                out_desc->lut256 = epi_c;
                epi_c += LITENPU_LUT_BYTES;
            }
            if ((w_sub & 2u) != 0u) {
                out_desc->where_y_lut256 = epi_c;
            }
        }
        break;
    }
    case LITENPU_OP_PRELU:
        out_desc->prelu_slopes_q16 = (const int32_t *)w_ptr;
        break;
    default:
        break;
    }

    if (out_lay != NULL) {
        lp_layout_hw_geom_t hw_geom;
        uint32_t groups;
        uint32_t out_cols_eff = out_desc->out_c;
        uint32_t group_valid = 0u;
        uint32_t group_padded = 0u;
        uint32_t group_tiles = 0u;
        int      compute_tiles;
        uint8_t  kin;
        uint8_t  kout;
        int      rcl;

        cs_zero(out_lay, sizeof(*out_lay));
        if (ctx->loaded == NULL) {
            return LITENPU_ERR_BAD_PLAN;
        }
        rcl = lp_layout_hw_geometry_extract(&ctx->loaded->header.hw_geometry,
                                             &hw_geom);
        if (rcl != LITENPU_OK) {
            return rcl;
        }
        out_lay->tile_m    = hw_geom.tile_m;
        out_lay->tile_n    = hw_geom.tile_n;
        out_lay->tile_k    = hw_geom.tile_k;
        out_lay->simd_k    = hw_geom.simd_k;
        out_lay->lanes_n   = hw_geom.lanes_n;
        out_lay->dma_bytes = hw_geom.dma_bytes;
        out_lay->m_padded  = (uint32_t)rec->m_padded;
        out_lay->n_padded  = (uint32_t)rec->n_padded;
        out_lay->k_padded  = (uint32_t)rec->k_padded;

        groups = 1u;
        if (rec->op_type == (uint8_t)LITENPU_OP_CONV2D ||
            rec->op_type == (uint8_t)LITENPU_OP_CONV_TRANSPOSE2D) {
            groups = (out_desc->groups > 0u) ? out_desc->groups : 1u;
        }
        out_lay->groups = groups;
        if (out_cols_eff == 0u) {
            out_cols_eff = out_layout.cols;
        }
        compute_tiles = (rec->op_type == (uint8_t)LITENPU_OP_GEMM ||
                         rec->op_type == (uint8_t)LITENPU_OP_CONV2D) ? 1 : 0;
        rcl = lp_layout_group_layout(out_cols_eff,
                                     (uint32_t)rec->n_padded,
                                     groups, hw_geom.tile_n,
                                     compute_tiles,
                                     &group_valid, &group_padded,
                                     &group_tiles);
        if (rcl != LITENPU_OK) {
            return rcl;
        }
        out_lay->group_valid_cols  = group_valid;
        out_lay->group_padded_cols = group_padded;
        out_lay->group_tiles       = group_tiles;

        kin  = (out_desc->tile_blocked_in &&
                (rec->op_type == (uint8_t)LITENPU_OP_GEMM ||
                 rec->op_type == (uint8_t)LITENPU_OP_CONV2D))
            ? (uint8_t)LP_LAYOUT_TILED_BLOCKED
            : in1_layout.layout_kind;
        kout = (out_desc->tile_blocked_out &&
                (rec->op_type == (uint8_t)LITENPU_OP_GEMM ||
                 rec->op_type == (uint8_t)LITENPU_OP_CONV2D))
            ? (uint8_t)LP_LAYOUT_TILED_BLOCKED
            : out_layout.layout_kind;

        if (have_in1_layout) {
            rcl = lp_layout_matrix_init(
                &out_lay->in1, in1_layout.dtype,
                (kin == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? in1_layout.rows : 0u,
                in1_layout.cols, in1_layout.row_stride_bytes,
                0u, 0u,
                (kin == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? out_lay->tile_m : 0u,
                (kin == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? out_lay->tile_k : 0u,
                1u, in1_layout.cols, 0u, kin, 0u,
                (uint64_t)in1_layout.span_len);
            if (rcl != LITENPU_OK) {
                return rcl;
            }
        }
        if (have_in2_layout) {
            rcl = lp_layout_matrix_init(
                &out_lay->in2, in2_layout.dtype, 0u, in2_layout.cols,
                in2_layout.row_stride_bytes,
                0u, 0u, 0u, 0u, 1u, in2_layout.cols, 0u,
                in2_layout.layout_kind, 0u,
                (uint64_t)in2_layout.span_len);
            if (rcl != LITENPU_OK) {
                return rcl;
            }
        }
        if (have_where_layout) {
            rcl = lp_layout_matrix_init(
                &out_lay->where_y, where_layout.dtype, 0u, where_layout.cols,
                where_layout.row_stride_bytes,
                0u, 0u, 0u, 0u, 1u, where_layout.cols, 0u,
                where_layout.layout_kind, 0u,
                (uint64_t)where_layout.span_len);
            if (rcl != LITENPU_OK) {
                return rcl;
            }
        }
        if (have_out_layout) {
            uint32_t tiled_groups = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D)
                ? groups : 1u;
            uint32_t gvalid = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D)
                ? out_lay->group_valid_cols : out_layout.cols;
            uint32_t gpadded = (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED)
                ? out_lay->group_padded_cols : 0u;
            uint32_t padded_cols = (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED)
                ? out_lay->n_padded : 0u;
            rcl = lp_layout_matrix_init(
                &out_lay->out, out_layout.dtype,
                (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? out_layout.rows : 0u,
                out_layout.cols, out_layout.row_stride_bytes,
                0u, padded_cols,
                (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? out_lay->tile_m : 0u,
                (kout == (uint8_t)LP_LAYOUT_TILED_BLOCKED) ? out_lay->tile_n : 0u,
                tiled_groups, gvalid, gpadded,
                kout, (uint8_t)(out_desc->strided_out_pad_zp ? 1u : 0u),
                (uint64_t)out_layout.span_len);
            if (rcl != LITENPU_OK) {
                return rcl;
            }
        }
    }
    return LITENPU_OK;
}

int litenpu_cpu_step_build_desc(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    litenpu_cpu_op_desc_t        *out_desc)
{
    return cs_build_desc_impl(rec, ctx, out_desc, NULL);
}

int litenpu_cpu_step_flatten_in_place_identity(
    const lp_op_record_t       *rec,
    const lp_loaded_package_t  *loaded,
    const lp_step_t            *step)
{
    litenpu_cpu_step_ctx_t ctx;

    if (rec == NULL || loaded == NULL) {
        return 0;
    }
    cs_zero(&ctx, sizeof(ctx));
    ctx.slot_ptrs  = NULL;
    ctx.slot_count = (uint32_t)loaded->buffer_count;
    ctx.caps       = NULL;
    ctx.loaded     = loaded;
    ctx.step       = step;
    return cs_flatten_identity_view(rec, &ctx);
}

int litenpu_cpu_exec_prepare_layout(
    const litenpu_cpu_op_desc_t *op,
    litenpu_cpu_exec_layout_t   *lay)
{
    lp_layout_direct_op_t   src;
    lp_layout_direct_exec_t out;
    int                     rc;

    if (op == NULL || lay == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    cs_zero(&src, sizeof(src));
    src.batch            = op->batch;
    src.in_h             = op->in_h;
    src.in_w             = op->in_w;
    src.in_c             = op->in_c;
    src.out_h            = op->out_h;
    src.out_w            = op->out_w;
    src.out_c            = op->out_c;
    src.kh               = op->kh;
    src.kw               = op->kw;
    src.groups           = op->groups;
    src.in1_row_stride   = op->in1_row_stride;
    src.in2_row_stride   = op->in2_row_stride;
    src.out_row_stride   = op->out_row_stride;
    src.where_y_row_stride = op->where_y_row_stride;
    src.k_padded_override = op->k_padded_override;
    src.where_bcast_mask = op->where_bcast_mask;
    src.where_sflags     = op->where_sflags;
    src.in1_dtype        = (uint8_t)op->in1_dtype;
    src.in2_dtype        = (uint8_t)op->in2_dtype;
    src.out_dtype        = (uint8_t)op->out_dtype;
    src.is_nop           = (op->op_type == LITENPU_OP_NOP) ? 1u : 0u;
    src.is_conv2d        = (op->op_type == LITENPU_OP_CONV2D) ? 1u : 0u;
    src.is_conv_transpose2d =
        (op->op_type == LITENPU_OP_CONV_TRANSPOSE2D) ? 1u : 0u;
    src.is_gemm          = (op->op_type == LITENPU_OP_GEMM) ? 1u : 0u;
    src.is_batched_matmul =
        (op->op_type == LITENPU_OP_BATCHED_MATMUL) ? 1u : 0u;
    src.is_elemwise      = (op->op_type == LITENPU_OP_ELEMWISE_ADD ||
                            op->op_type == LITENPU_OP_ELEMWISE_MUL) ? 1u : 0u;
    src.is_where         = (op->op_type == LITENPU_OP_WHERE_SELECT) ? 1u : 0u;
    src.in2_present      = (op->in2 != NULL) ? 1u : 0u;
    src.where_y_present  = (op->where_y != NULL) ? 1u : 0u;
    src.transpose_b      = op->transpose_b ? 1u : 0u;
    src.weights_packed   = op->weights_packed ? 1u : 0u;
    src.tile_blocked_in  = op->tile_blocked_in ? 1u : 0u;
    src.tile_blocked_out = op->tile_blocked_out ? 1u : 0u;
    src.spatial_im2col_packed = op->spatial_im2col_packed ? 1u : 0u;
    src.strided_out_pad_zp = op->strided_out_pad_zp ? 1u : 0u;
    if (op->caps != NULL) {
        src.has_caps       = 1u;
        src.cap_tile_m     = (uint32_t)op->caps->tile_m;
        src.cap_tile_n     = (uint32_t)op->caps->tile_n;
        src.cap_tile_k     = (uint32_t)op->caps->tile_k;
        src.cap_simd_k     = (uint32_t)op->caps->simd_k;
        src.cap_lanes_n    = (uint32_t)op->caps->lanes_n;
        src.cap_dma_bytes  = (uint32_t)op->caps->dma_bytes;
    }
    rc = lp_layout_direct_prepare(&src, &out);
    lay->in1               = out.in1;
    lay->in2               = out.in2;
    lay->out               = out.out;
    lay->where_y           = out.where_y;
    lay->m_padded          = out.m_padded;
    lay->n_padded          = out.n_padded;
    lay->k_padded          = out.k_padded;
    lay->tile_m            = out.tile_m;
    lay->tile_n            = out.tile_n;
    lay->tile_k            = out.tile_k;
    lay->simd_k            = out.simd_k;
    lay->lanes_n           = out.lanes_n;
    lay->dma_bytes         = out.dma_bytes;
    lay->groups            = out.groups;
    lay->group_padded_cols = out.group_padded_cols;
    lay->group_valid_cols  = out.group_valid_cols;
    lay->group_tiles       = out.group_tiles;
    return rc;
}

/* Operand Bounds Validation -------------------------------------------------------------------- */

static int cs_validate_operands(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx,
    const litenpu_cpu_op_desc_t  *op)
{
    uint32_t flags = rec->layer_flags;
    int      fused = (flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0;
    int      per_ch = (flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0;
    int      hw_accel = (flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0;
    uint32_t dst_str = op->out_row_stride;
    int      out_tail = op->strided_out_pad_zp ? 1 : 0;
    int      rc;

    if (op->out_row_stride == 0u || op->in1_row_stride == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }

    switch (rec->op_type) {
    case LITENPU_OP_NOP:
        return LITENPU_OK;

    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        uint32_t in_c = op->in_c;
        uint32_t out_c = op->out_c;
        uint32_t out_h = op->out_h;
        uint32_t out_w = op->out_w;
        uint32_t m_rows;
        uint32_t in_rows;
        uint32_t s1;
        uint32_t dstr;
        uint32_t groups = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D)
            ? (op->groups > 0u ? op->groups : 1u) : 1u;
        uint32_t c_in_g;
        uint32_t c_out_g;
        int      w_is_4b;
        int      grp_q;
        uint32_t epi_count = 0u;
        uint64_t epi_total = 0ULL;
        uint32_t lut_base;
        uint32_t read_bytes;
        uint32_t frozen_tk = 0u;

        if (in_c == 0u || out_c == 0u || out_h == 0u || out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if ((uint64_t)out_h * (uint64_t)out_w > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        m_rows = out_h * out_w;
        s1 = op->in1_row_stride;
        dstr = dst_str;
        if (op->tile_blocked_in) {
            rc = cs_check_span(ctx, rec->input_slot, rec->in_arena_off,
                               0ULL, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else if (rec->op_type == (uint8_t)LITENPU_OP_GEMM) {
            rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                               m_rows, in_c, s1, 1u, 0, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            if (op->in_h == 0u || op->in_w == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                               in_rows, in_c, s1, 1u, 0, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (op->tile_blocked_out) {
            rc = cs_check_span(ctx, rec->output_slot, rec->out_arena_off,
                               0ULL, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                               m_rows, out_c, dstr, 1u, out_tail, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }

        w_is_4b = (op->w_dtype == LITENPU_DTYPE_INT4 ||
                   op->w_dtype == LITENPU_DTYPE_UINT4);
        grp_q = (op->group_size > 0u);
        if (grp_q) {
            int group_ok = 0;
            if (ctx->loaded == NULL) {
                return LITENPU_ERR_BAD_PLAN;
            }
            frozen_tk = (uint32_t)ctx->loaded->header.hw_geometry.tile_k;
            (void)lp_layout_packed_weight_group_ok(frozen_tk,
                                                   op->group_size,
                                                   &group_ok);
            if (!op->weights_packed || !w_is_4b || frozen_tk == 0u ||
                group_ok == 0) {
                return LITENPU_ERR_INVALID_ARG;
            }
        }
        if (lp_layout_group_channels(in_c, out_c, groups,
                                     &c_in_g, &c_out_g) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        (void)c_in_g;
        (void)c_out_g;
        rc = cs_check_weights(ctx, rec, 0ULL, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }

        rc = lp_layout_epi_plan(out_c, (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_MAX, 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &epi_count, &epi_total);
        if (rc != LITENPU_OK) {
            return rc;
        }
        lut_base = (uint32_t)epi_total;
        if (rec->op_type == (uint8_t)LITENPU_OP_CONV2D && per_ch) {
            if (op->epi_group_padded && groups > 1u) {
                uint32_t n_pad_g = 0u;
                if (lp_layout_group_extent((uint32_t)rec->n_padded,
                                           groups, &n_pad_g) != LITENPU_OK ||
                    (uint32_t)rec->n_padded < (uint32_t)rec->out_c) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            rc = lp_layout_epi_plan(out_c, (uint32_t)rec->n_padded,
                                    LP_LAYOUT_EPI_MAX, 0, 1,
                                    LITENPU_CHANNEL_EPILOGUE_BYTES,
                                    &epi_count, &epi_total);
        } else if (per_ch) {
            rc = lp_layout_epi_plan(out_c, 0u, LP_LAYOUT_EPI_MAX, 0, 1,
                                    LITENPU_CHANNEL_EPILOGUE_BYTES,
                                    &epi_count, &epi_total);
        } else {
            rc = lp_layout_epi_bytes(1u, LITENPU_CHANNEL_EPILOGUE_BYTES,
                                     &epi_total);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
        read_bytes = (uint32_t)epi_total;
        rc = cs_check_epi_common(ctx, rec, read_bytes, lut_base,
                                 per_ch || fused);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_DEPTHWISE_CONV2D: {
        uint32_t ch = op->in_c;
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;
        uint32_t kh = (uint32_t)op->kh;
        uint32_t kw = (uint32_t)op->kw;
        uint64_t taps;
        uint32_t n_pad = 0u;
        uint64_t epi_total = 0ULL;
        uint32_t lut_base;

        if (ch == 0u || ch != op->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (kh == 0u || kw == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        taps = (uint64_t)kh * (uint64_t)kw;
        if (taps == 0ULL) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_weights(ctx, rec, 0ULL, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_epi_plan((uint32_t)rec->out_c,
                                (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_MAX, 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &n_pad, &epi_total);
        if (rc != LITENPU_OK) {
            return rc;
        }
        (void)n_pad;
        lut_base = (uint32_t)epi_total;
        rc = cs_check_epi_common(ctx, rec, lut_base, lut_base,
                                 per_ch || fused);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_CONV_TRANSPOSE2D: {
        uint32_t in_c = op->in_c;
        uint32_t out_c = op->out_c;
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (in_c == 0u || out_c == 0u || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < in_c || dstr < out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, in_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, out_c, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (op->deconv_interleave) {
            return LITENPU_OK;
        }
        {
            uint32_t groups = (op->groups > 0u) ? op->groups : 1u;
            uint32_t kh = (uint32_t)op->kh;
            uint32_t kw = (uint32_t)op->kw;
            uint32_t c_in_g;
            uint32_t c_out_g;
            uint32_t k_per_oc;
            lp_layout_wrow_t wgeom;
            uint64_t w_need;
            uint64_t epi_total = 0ULL;
            uint32_t epi_count = 0u;
            uint32_t read_bytes;
            int      w_is_4b = (op->w_dtype == LITENPU_DTYPE_INT4 ||
                                op->w_dtype == LITENPU_DTYPE_UINT4);
            int      grp_q = (op->group_size > 0u);

            if (kh == 0u || kw == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            if (lp_layout_group_channels(in_c, out_c, groups,
                                         &c_in_g, &c_out_g) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            (void)c_out_g;
            if (lp_layout_conv_weight_k_total(kh, kw, c_in_g,
                                              &k_per_oc) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            if (grp_q && !w_is_4b) {
                return LITENPU_ERR_INVALID_ARG;
            }
            rc = lp_layout_wrow_init(k_per_oc, w_is_4b ? 1 : 0,
                                     grp_q ? 1 : 0, op->group_size,
                                     &wgeom);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_wrow_total_bytes(&wgeom, out_c, &w_need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = cs_check_weights(ctx, rec, w_need, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_epi_plan(out_c, 0u, LP_LAYOUT_EPI_SELECT, 0,
                                    per_ch ? 1 : 0,
                                    LITENPU_CHANNEL_EPILOGUE_BYTES,
                                    &epi_count, &epi_total);
            if (rc != LITENPU_OK) {
                return rc;
            }
            (void)epi_count;
            read_bytes = (uint32_t)epi_total;
            rc = cs_check_epi_common(ctx, rec, read_bytes, read_bytes,
                                     per_ch || fused);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D: {
        uint32_t ch = op->in_c;
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;
        uint8_t  r1_lo = (uint8_t)(rec->param1 & 0x0Fu);
        int      req_flag = (r1_lo != 0u || (rec->param0 == 1u && r1_lo == 0u));
        int32_t  in_zpv = (rec->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->in_zp : (int32_t)rec->in_zp;
        int32_t  pre_zpv = ((uint8_t)op->pre_lut_dtype == (uint8_t)LITENPU_DTYPE_UINT8)
            ? (int32_t)(uint8_t)rec->out_zp : (int32_t)rec->out_zp;
        int      has_epi = (req_flag || (in_zpv != pre_zpv) ||
                            (rec->in_dtype != (uint8_t)op->pre_lut_dtype));
        int      is_max = (rec->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                           rec->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D);
        uint32_t epi_read = 0u;
        uint32_t lut_base = 0u;

        if (ch == 0u || op->out_c != ch || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (is_max) {
            epi_read = has_epi ? LITENPU_CHANNEL_EPILOGUE_BYTES : 0u;
            lut_base = req_flag ? LITENPU_CHANNEL_EPILOGUE_BYTES : 0u;
        } else {
            epi_read = has_epi ? LITENPU_CHANNEL_EPILOGUE_BYTES : 0u;
            lut_base = LITENPU_CHANNEL_EPILOGUE_BYTES;
        }
        rc = cs_check_epi_common(ctx, rec, epi_read, lut_base,
                                 has_epi || fused);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_ELEMWISE_ADD:
    case LITENPU_OP_ELEMWISE_MUL: {
        uint32_t m_rows;
        uint32_t ch = (op->out_c > 0u) ? op->out_c : op->in_c;
        uint32_t s1;
        uint32_t s2;
        uint32_t dstr;
        int      is_mul = (rec->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL);
        uint32_t rec_bytes = (uint32_t)(is_mul
            ? LITENPU_CHANNEL_EPILOGUE_BYTES
            : (2u * LITENPU_CHANNEL_EPILOGUE_BYTES));

        if (ch == 0u || op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &m_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        s1 = op->in1_row_stride;
        s2 = op->in2_row_stride;
        dstr = dst_str;
        if (s1 < ch || s2 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           m_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            return LITENPU_ERR_NULL_PTR;
        }
        rc = cs_check_rows(ctx, rec->input2_slot, rec->in2_arena_off,
                           op->broadcast_in2 ? 1u : m_rows, ch, s2, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           m_rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_epi_common(ctx, rec, rec_bytes, rec_bytes, 1);
    }

    case LITENPU_OP_LUT_ACT: {
        uint32_t m_rows;
        uint32_t ch = (op->out_c > 0u) ? op->out_c : op->in_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (ch == 0u || op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &m_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           m_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           m_rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_span(ctx, rec->epilogue_slot, rec->epilogue_pkg_off,
                             256ULL, 1);
    }

    case LITENPU_OP_CONCAT: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t in_c = op->in_c;
        uint32_t out_c = op->out_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (in_c == 0u || out_c == 0u || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, in_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, out_c, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (fused) {
            rc = cs_check_span(ctx, rec->epilogue_slot,
                               rec->epilogue_pkg_off, 256ULL, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_PAD: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t in_c = op->in_c;
        uint32_t out_c = op->out_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (in_c == 0u || out_c == 0u || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < in_c || dstr < out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, in_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                             out_rows, out_c, dstr, 1u, 0, 1);
    }

    case LITENPU_OP_RESIZE_NEAREST: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t ch = op->in_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (ch == 0u || op->out_c != ch || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                             out_rows, ch, dstr, 1u, 0, 1);
    }

    case LITENPU_OP_GATHER: {
        uint32_t m_rows;
        uint32_t out_c = op->out_c;
        uint32_t vocab = op->aux_param;
        uint32_t dstr = dst_str;
        uint32_t s1 = op->in1_row_stride;

        if (out_c == 0u || op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &m_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        if (vocab == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           m_rows, out_c, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if ((rec->param0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            uint64_t table_bytes;
            if (s1 < out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = cs_check_span(ctx, rec->input_slot, rec->in_arena_off,
                               (uint64_t)m_rows * 4ULL, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = lp_layout_rows_span_bytes(vocab, out_c, s1, 0,
                                            &table_bytes);
            if (rc != LITENPU_OK) {
                return rc;
            }
            return cs_check_weights(ctx, rec, table_bytes, 1);
        }
        if ((rec->param0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            if (s1 < out_c) {
                return LITENPU_ERR_BOUNDS;
            }
            rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                               vocab, out_c, s1, 1u, 0, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            return cs_check_weights(ctx, rec, (uint64_t)m_rows * 4ULL, 1);
        }
        if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (s1 < out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           vocab, out_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_span(ctx, rec->input2_slot, rec->in2_arena_off,
                             (uint64_t)m_rows * 4ULL, 1);
    }

    case LITENPU_OP_BATCHED_MATMUL: {
        uint32_t batch = op->batch;
        uint32_t oh = op->out_h;
        uint32_t ow = op->out_w;
        uint32_t m_per;
        uint32_t total_m;
        uint32_t k_cols = op->in_c;
        uint32_t n_cols = op->out_c;
        uint32_t b_cols;
        uint32_t b_rows;
        uint32_t s1;
        uint32_t s2;
        uint32_t dstr;
        uint32_t kv_repeat = (op->aux_param > 1u) ? op->aux_param : 1u;
        uint32_t b_batches;
        uint32_t in2_rows;
        uint32_t n_epi_b = 0u;
        uint32_t epi_count = 0u;
        uint64_t epi_total = 0ULL;
        uint32_t read_bytes;
        uint32_t lut_base;

        if (k_cols == 0u || n_cols == 0u || batch == 0u ||
            oh == 0u || ow == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32(oh, ow, &m_per) != LITENPU_OK ||
            cs_mul_u32(batch, m_per, &total_m) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        b_cols = op->transpose_b ? k_cols : n_cols;
        b_rows = op->transpose_b ? n_cols : k_cols;
        s1 = op->in1_row_stride;
        s2 = op->in2_row_stride;
        dstr = dst_str;
        if (s1 < k_cols || s2 < b_cols || dstr < n_cols) {
            return LITENPU_ERR_BOUNDS;
        }
        if (op->broadcast_in2) {
            b_batches = 1u;
        } else {
            uint32_t q = batch / kv_repeat;
            b_batches = (q > 0u) ? q : 1u;
        }
        if (cs_mul_u32(b_batches, b_rows, &in2_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           total_m, k_cols, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
            return LITENPU_ERR_NULL_PTR;
        }
        rc = cs_check_rows(ctx, rec->input2_slot, rec->in2_arena_off,
                           in2_rows, b_cols, s2, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           total_m, n_cols, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_epi_plan(n_cols, (uint32_t)rec->n_padded,
                                LP_LAYOUT_EPI_SELECT,
                                hw_accel ? 1 : 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &n_epi_b, &epi_total);
        if (rc != LITENPU_OK) {
            return rc;
        }
        lut_base = (uint32_t)epi_total;
        rc = lp_layout_epi_plan(n_cols, 0u, LP_LAYOUT_EPI_MAX, 0,
                                per_ch ? 1 : 0,
                                LITENPU_CHANNEL_EPILOGUE_BYTES,
                                &epi_count, &epi_total);
        if (rc != LITENPU_OK) {
            return rc;
        }
        (void)n_epi_b;
        (void)epi_count;
        read_bytes = (uint32_t)epi_total;
        return cs_check_epi_common(ctx, rec, read_bytes, lut_base,
                                   per_ch || fused);
    }

    case LITENPU_OP_TRANSPOSE_2D: {
        uint32_t batch = (op->batch > 0u) ? op->batch : 1u;
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t cols;
        uint32_t s1;
        uint32_t dstr;

        if (op->transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
            uint32_t d1 = op->swap_d1;
            uint32_t d2 = op->swap_d2;
            uint32_t ch = op->in_c;
            if (d1 == 0u || d2 == 0u || ch == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            s1 = op->in1_row_stride;
            dstr = dst_str;
            if (s1 < ch || dstr < ch) {
                return LITENPU_ERR_BOUNDS;
            }
            if (cs_mul_u32_3(batch, d1, d2, &in_rows) != LITENPU_OK ||
                cs_mul_u32_3(batch, d2, d1, &out_rows) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            cols = ch;
        } else if (op->transpose_subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint32_t m_rows = op->out_c;
            uint32_t n_cols = op->in_c;
            if (m_rows == 0u || n_cols == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            s1 = op->in1_row_stride;
            dstr = dst_str;
            if (s1 < n_cols || dstr < m_rows) {
                return LITENPU_ERR_BOUNDS;
            }
            if (cs_mul_u32(batch, m_rows, &in_rows) != LITENPU_OK ||
                cs_mul_u32(batch, n_cols, &out_rows) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            cols = n_cols;
            rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                               in_rows, cols, s1, 1u, 0, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
            return cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                                 out_rows, m_rows, dstr, 1u, out_tail, 1);
        } else {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, cols, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                             out_rows, cols, dstr, 1u, out_tail, 1);
    }

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM: {
        uint32_t batch = op->batch;
        uint32_t rows;
        uint32_t ch = op->in_c;
        uint32_t s1;
        uint32_t dstr;
        uint32_t n_aff = per_ch ? ch : 1u;
        uint32_t epi_recs = 1u + n_aff;
        uint64_t epi_bytes64 = 0ULL;
        uint32_t epi_bytes;

        if (ch == 0u || batch == 0u ||
            (op->out_c != 0u && op->out_c != ch) ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32_3(batch, (uint32_t)op->out_h,
                         (uint32_t)op->out_w, &rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        s1 = op->in1_row_stride;
        dstr = dst_str;
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_epi_bytes(epi_recs,
                                 LITENPU_CHANNEL_EPILOGUE_BYTES,
                                 &epi_bytes64);
        if (rc != LITENPU_OK) {
            return rc;
        }
        epi_bytes = (uint32_t)epi_bytes64;
        return cs_check_epi_common(ctx, rec, epi_bytes, epi_bytes, 1);
    }

    case LITENPU_OP_SOFTMAX: {
        uint32_t batch = op->batch;
        uint32_t oh = op->out_h;
        uint32_t ow = op->out_w;
        uint32_t rows;
        uint32_t ch = (op->in_c > 0u) ? op->in_c : op->out_c;
        uint32_t s1;
        uint32_t dstr;
        uint32_t c_base = (op->aux_param > 0u) ? op->aux_param : 1u;

        if (ch == 0u || batch == 0u || oh == 0u || ow == 0u ||
            (op->out_c != 0u && op->out_c != ch)) {
            return LITENPU_ERR_BOUNDS;
        }
        if (op->causal_mask && c_base > ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32_3(batch, oh, ow, &rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        s1 = op->in1_row_stride;
        dstr = dst_str;
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           rows, ch, dstr, 1u, out_tail, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_epi_common(ctx, rec,
                                   LITENPU_CHANNEL_EPILOGUE_BYTES,
                                   LITENPU_CHANNEL_EPILOGUE_BYTES, 1);
    }

    case LITENPU_OP_RESIZE_BILINEAR: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t ch = op->in_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (ch == 0u || op->out_c != ch || op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, ch, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (op->resize_requant) {
            return cs_check_epi_common(ctx, rec,
                                       LITENPU_CHANNEL_EPILOGUE_BYTES,
                                       0u, 1);
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_DEPTH_TO_SPACE: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (op->in_c == 0u || op->out_c == 0u || op->in_h == 0u ||
            op->in_w == 0u || op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < op->in_c || dstr < op->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, op->in_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                             out_rows, op->out_c, dstr, 1u, 0, 1);
    }

    case LITENPU_OP_GROUPNORM: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t ch = op->in_c;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;
        uint64_t w_need;

        if (ch == 0u || (op->out_c != 0u && op->out_c != ch) ||
            op->in_h == 0u || op->in_w == 0u ||
            op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, ch, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        w_need = 16ULL + (uint64_t)ch * 8ULL;
        return cs_check_weights(ctx, rec, w_need, 1);
    }

    case LITENPU_OP_REDUCE_OP: {
        uint32_t in_rows;
        uint32_t out_rows;
        uint32_t s1 = op->in1_row_stride;
        uint32_t dstr = dst_str;

        if (op->in_c == 0u || op->out_c == 0u || op->in_h == 0u ||
            op->in_w == 0u || op->out_h == 0u || op->out_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < op->in_c || dstr < op->out_c) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &in_rows) != LITENPU_OK ||
            cs_mul_u32((uint32_t)op->out_h, (uint32_t)op->out_w, &out_rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           in_rows, op->in_c, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           out_rows, op->out_c, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (op->epilogue != NULL) {
            rc = cs_check_span(ctx, rec->epilogue_slot,
                               rec->epilogue_pkg_off,
                               LITENPU_CHANNEL_EPILOGUE_BYTES, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_WHERE_SELECT: {
        uint32_t out_h = op->out_h;
        uint32_t out_w = op->out_w;
        uint32_t out_c = op->out_c;
        uint32_t total_hw;
        uint8_t  sflags = op->where_sflags;
        uint16_t bmask = op->where_bcast_mask;
        uint32_t cond_bcast = (uint32_t)(bmask & 0x3u);
        uint32_t x_bcast = (uint32_t)((bmask >> 2) & 0x3u);
        uint32_t y_bcast = (uint32_t)((bmask >> 4) & 0x3u);
        uint32_t cond_eb = ((sflags & 4u) != 0u) ? 4u : 1u;
        uint32_t cond_c = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : out_c;
        uint32_t c_str = op->in1_row_stride;
        uint64_t need;
        uint32_t cond_row_bytes = 0u;
        uint32_t x_c;
        uint32_t x_str;
        uint32_t y_c;
        uint32_t y_str;
        uint32_t dstr = dst_str;

        if (out_h == 0u || out_w == 0u || out_c == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = lp_layout_row_logical_bytes(cond_c, cond_eb, &cond_row_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (c_str < cond_row_bytes) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (cs_mul_u32(out_h, out_w, &total_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = lp_layout_where_row_span(total_hw, cond_c, cond_eb, c_str,
                                      cond_bcast, &need);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_span(ctx, rec->input_slot, rec->in_arena_off,
                           need, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if ((sflags & 1u) == 0u) {
            if (rec->input2_slot == LP_DEC_OP_RECORD_SLOT_NONE) {
                return LITENPU_ERR_NULL_PTR;
            }
            x_c = (x_bcast == 2u || x_bcast == 3u) ? 1u : out_c;
            x_str = op->in2_row_stride;
            if (x_str == 0u || x_str < x_c) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = lp_layout_where_row_span(total_hw, x_c, 1u, x_str,
                                          x_bcast, &need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = cs_check_span(ctx, rec->input2_slot, rec->in2_arena_off,
                               need, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if ((sflags & 2u) == 0u) {
            cs_operand_layout_t y_layout;
            uint32_t y_rows = 0u;
            uint32_t y_cols = 0u;
            uint8_t  y_dt = (rec->w_dtype != 0u)
                ? (uint8_t)rec->w_dtype : (uint8_t)op->out_dtype;
            if (op->where_y == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            cs_bcast_rows_cols(y_bcast, out_h * out_w, out_c,
                               &y_rows, &y_cols);
            rc = cs_resolve_operand_layout(
                ctx, CS_OPERAND_SLOT_ANY, rec->pads_packed, 0, y_dt,
                y_rows, y_cols, (uint8_t)LP_ACCESS_MODE_READ, &y_layout);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (y_layout.row_stride_elems != op->where_y_row_stride) {
                return LITENPU_ERR_BAD_PLAN;
            }
            y_c = (y_bcast == 2u || y_bcast == 3u) ? 1u : out_c;
            y_str = op->where_y_row_stride;
            if (y_str == 0u || y_str < y_c) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = lp_layout_where_row_span(total_hw, y_c, 1u, y_str,
                                          y_bcast, &need);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = cs_check_span(ctx, y_layout.slot, rec->pads_packed,
                               need, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           total_hw, out_c, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        {
            uint32_t epi_need = 0u;
            if ((rec->param5 & 1u) != 0u) {
                epi_need += 256u;
            }
            if ((rec->param5 & 2u) != 0u) {
                epi_need += 256u;
            }
            if (epi_need > 0u) {
                rc = cs_check_span(ctx, rec->epilogue_slot,
                                   rec->epilogue_pkg_off,
                                   (uint64_t)epi_need, 1);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_PRELU: {
        uint32_t batch = op->batch;
        uint32_t oh = op->out_h;
        uint32_t ow = op->out_w;
        uint32_t rows;
        uint32_t ch = (op->out_c > 0u) ? op->out_c : op->in_c;
        uint32_t s1;
        uint32_t dstr;

        if (ch == 0u || batch == 0u || oh == 0u || ow == 0u ||
            (op->in_c != 0u && op->in_c != ch)) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32_3(batch, oh, ow, &rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        s1 = op->in1_row_stride;
        dstr = dst_str;
        if (s1 < ch || dstr < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_rows(ctx, rec->output_slot, rec->out_arena_off,
                           rows, ch, dstr, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = cs_check_weights(ctx, rec, (uint64_t)ch * 4ULL, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (op->epilogue != NULL) {
            rc = cs_check_span(ctx, rec->epilogue_slot,
                               rec->epilogue_pkg_off,
                               LITENPU_CHANNEL_EPILOGUE_BYTES, 1);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_OP_ARGMAX: {
        uint32_t rows;
        uint32_t ch = op->in_c;
        uint32_t s1 = op->in1_row_stride;
        uint8_t  out_code = (uint8_t)(op->out_dtype);
        uint64_t out_need;

        if (ch == 0u || op->in_h == 0u || op->in_w == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        if (s1 < ch) {
            return LITENPU_ERR_BOUNDS;
        }
        if (cs_mul_u32((uint32_t)op->in_h, (uint32_t)op->in_w, &rows) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = cs_check_rows(ctx, rec->input_slot, rec->in_arena_off,
                           rows, ch, s1, 1u, 0, 1);
        if (rc != LITENPU_OK) {
            return rc;
        }
        out_need = (out_code == (uint8_t)LITENPU_DTYPE_INT32 ||
                    op->argmax_out_i32) ? ((uint64_t)rows * 4ULL) : (uint64_t)rows;
        return cs_check_span(ctx, rec->output_slot, rec->out_arena_off,
                             out_need, 1);
    }

    default:
        /* FLATTEN_RESHAPE / QUANTIZE_INPUT / DEQUANTIZE_OUTPUT / SLICE have
         * dedicated validators/execution paths below. */
        return LITENPU_OK;
    }
}

/* Public Step Executor -------------------------------------------------------------------------- */

int litenpu_cpu_step_exec(
    const lp_op_record_t         *rec,
    const litenpu_cpu_step_ctx_t *ctx)
{
    litenpu_cpu_op_desc_t       op;
    litenpu_cpu_exec_layout_t  lay;
    int                         rc;

    if (rec == NULL || ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_validate_op_record(rec);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (rec->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }
    if (cs_flatten_identity_view(rec, ctx) != 0) {
        /* In-place alias is a pure view change: resolved physical row geometry/bytes match. */
        return LITENPU_OK;
    }
    if (ctx->slot_ptrs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = cs_build_desc_impl(rec, ctx, &op, &lay);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (rec->op_type == (uint8_t)LITENPU_OP_QUANTIZE_INPUT ||
        rec->op_type == (uint8_t)LITENPU_OP_DEQUANTIZE_OUTPUT) {
        return cs_exec_quant_boundary(rec, ctx, &op);
    }
    if (rec->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE) {
        return cs_exec_flatten(rec, ctx, &op);
    }
    if (rec->op_type == (uint8_t)LITENPU_OP_SLICE) {
        return cs_exec_slice(rec, ctx, &op);
    }
    rc = cs_validate_operands(rec, ctx, &op);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return cf_exec_op_with_layout(&op, &lay);
}
