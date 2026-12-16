/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 emit helpers split from `litenpu_cmd_builder.c` for row
 * normalization (`LAYERNORM`/`RMSNORM`), row softmax (`ROW_SOFTMAX`), and 2D
 * streaming DMA (`COPY_2D`/`FILL_CONST`/`RESIZE_NN`/`GATHER_ROWS`).
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder_internal.h"

/* 9. Row Normalization (`LAYERNORM` / `RMSNORM`) ----------------------------------------------- */

int litenpu_emit_norm(litenpu_cmd_builder_t *b, const litenpu_norm_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t dst_str;
    uint8_t  hw_op;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t pad_zp;
    uint64_t epi_span;
    uint32_t r0;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->c_valid == 0u || p->c_valid > LITENPU_CMD_MAX_NORM_BYTES) {
        return cmdb_fail(b, LITENPU_ERR_BOUNDS);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    dma_b     = cmdb_cap_dma_bytes(b);
    num_rows  = (p->num_rows == 0u) ? 1u : p->num_rows;
    row_bytes = (p->row_bytes != 0u) ? p->row_bytes : cmdb_align_up_u32(p->c_valid, dma_b);
    if (row_bytes == 0u || row_bytes > LITENPU_CMD_MAX_NORM_BYTES ||
        (row_bytes % dma_b) != 0u || p->c_valid > row_bytes) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    s1_str   = (p->in_row_stride != 0u)  ? p->in_row_stride  : row_bytes;
    dst_str  = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;
    hw_op    = p->is_rmsnorm ? (uint8_t)LITENPU_HW_OP_RMSNORM : (uint8_t)LITENPU_HW_OP_LAYERNORM;
    epi_span = (1ULL + (p->per_channel ? (uint64_t)p->c_valid : 1ULL)) *
               (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;

    cmdb_record_features(b, LITENPU_FEAT_TRANSFORMER |
        ((p->in_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) ? LITENPU_FEAT_POINTWISE : 0u));

    base_flags = litenpu_pack_flags_word(
        false, false, p->per_channel,
        hw_op,
        (uint8_t)p->in_dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->out_dtype,
        false, false, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );
    pad_zp = (uint32_t)(uint8_t)p->in_zp;

    for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
        uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
            ? LITENPU_CMD_MAX_STREAM_ROWS
            : (num_rows - r0);
        uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
        uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
        cmdb_operand_t ops[3];
        uint32_t offs[3];
        litenpu_hw_tile_desc_t d;
        int rc;

        ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)r0 * (uint64_t)s1_str);
        ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
        ops[1].ref  = p->epilogue;
        ops[1].span = epi_span;
        ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
        ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = offs[1];
        d.out_base       = offs[2];
        d.in_row_stride  = hw_in_str;
        d.out_row_stride = hw_out_str;
        d.k_len          = row_bytes;
        d.quant_cfg      = quant_w;
        d.in2_base       = 0u;
        d.in2_stride     = 0u;
        d.spatial_cfg    = ((p->c_valid & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
        d.window_cfg     = 0u;
        d.pad_zp_cfg     = pad_zp;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
            0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        rc = cmdb_append_desc(b, &d, NULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* 10. Row-Wise Deterministic Integer Softmax (`ROW_SOFTMAX`, incl. `causal_row_inc`) ----------- */

int litenpu_emit_softmax(litenpu_cmd_builder_t *b, const litenpu_softmax_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t cv_base;
    uint32_t max_cv;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t dst_str;
    uint32_t base_flags;
    uint32_t quant_w;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    dma_b    = cmdb_cap_dma_bytes(b);
    num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;

    if (p->causal_row_inc) {
        max_cv  = (p->max_c_valid != 0u) ? p->max_c_valid : p->c_valid;
        cv_base = (p->c_valid_base != 0u) ? p->c_valid_base : 1u;
        if (max_cv == 0u || cv_base > max_cv || max_cv > LITENPU_CMD_MAX_NORM_BYTES) {
            return cmdb_fail(b, LITENPU_ERR_BOUNDS);
        }
    } else {
        cv_base = p->c_valid;
        max_cv  = p->c_valid;
        if (max_cv == 0u || max_cv > LITENPU_CMD_MAX_NORM_BYTES) {
            return cmdb_fail(b, LITENPU_ERR_BOUNDS);
        }
    }

    row_bytes = (p->row_bytes != 0u) ? p->row_bytes : cmdb_align_up_u32(max_cv, dma_b);
    if (row_bytes == 0u || row_bytes > LITENPU_CMD_MAX_NORM_BYTES ||
        (row_bytes % dma_b) != 0u || max_cv > row_bytes) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    s1_str  = (p->in_row_stride != 0u)  ? p->in_row_stride  : row_bytes;
    dst_str = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;

    cmdb_record_features(b, LITENPU_FEAT_TRANSFORMER |
        ((p->in_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) ? LITENPU_FEAT_POINTWISE : 0u));

    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX,
        (uint8_t)p->in_dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->out_dtype,
        false, false, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );

    if (p->causal_row_inc) {
        uint32_t s_q = (p->seq_rows_per_head != 0u) ? p->seq_rows_per_head : num_rows;
        uint32_t head_r0;

        for (head_r0 = 0u; head_r0 < num_rows; head_r0 += s_q) {
            uint32_t head_rows = ((num_rows - head_r0) > s_q) ? s_q : (num_rows - head_r0);
            uint32_t r0;

            for (r0 = 0u; r0 < head_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
                uint32_t r_chunk = ((head_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                    ? LITENPU_CMD_MAX_STREAM_ROWS
                    : (head_rows - r0);
                uint32_t c_start    = cv_base + r0;
                uint32_t g_row      = head_r0 + r0;
                uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
                uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
                cmdb_operand_t ops[3];
                uint32_t offs[3];
                litenpu_hw_tile_desc_t d;
                int rc;

                if (c_start > max_cv) {
                    c_start = max_cv;
                }

                ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)g_row * (uint64_t)s1_str);
                ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
                ops[1].ref  = p->epilogue;
                ops[1].span = (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)g_row * (uint64_t)dst_str);
                ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

                rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                d.flags          = base_flags;
                d.in_base        = offs[0];
                d.weight_base    = 0u;
                d.epi_base       = offs[1];
                d.out_base       = offs[2];
                d.in_row_stride  = hw_in_str;
                d.out_row_stride = hw_out_str;
                d.k_len          = row_bytes;
                d.quant_cfg      = quant_w;
                d.in2_base       = 0u;
                d.in2_stride     = 0u;
                d.spatial_cfg    = ((c_start & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
                d.window_cfg     = LITENPU_NORM_AUX_CAUSAL_ROW_INC;
                d.pad_zp_cfg     = 0u;
                d.tile_coord     = max_cv & 0xFFFFu;
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
                    0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    } else {
        uint32_t r0;
        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk    = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
            uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
            cmdb_operand_t ops[3];
            uint32_t offs[3];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)r0 * (uint64_t)s1_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
            ops[1].ref  = p->epilogue;
            ops[1].span = (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
            ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = offs[1];
            d.out_base       = offs[2];
            d.in_row_stride  = hw_in_str;
            d.out_row_stride = hw_out_str;
            d.k_len          = row_bytes;
            d.quant_cfg      = quant_w;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = ((cv_base & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
            d.window_cfg     = 0u;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    return LITENPU_OK;
}

/* 11. 2D Streaming DMA Engine (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`, `GATHER_ROWS`) ------------- */

int litenpu_emit_dma_2d(litenpu_cmd_builder_t *b, const litenpu_dma_2d_params_t *p)
{
    uint32_t dma_b;
    uint32_t base_flags;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->dst.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }

    dma_b      = cmdb_cap_dma_bytes(b);
    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_DMA_2D_OP,
        0u, 0u, 0u, 0u,
        false, false, false, false
    );

    if (p->submode == LITENPU_DMA_OP_COPY_2D) {
        uint32_t num_rows;
        uint32_t s_str;
        uint32_t d_str;
        uint32_t r0;

        if (p->src.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
        num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;
        s_str    = (p->src_row_stride != 0u) ? p->src_row_stride : p->row_bytes;
        d_str    = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            cmdb_operand_t ops[2];
            uint32_t offs[2];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->src, (uint64_t)r0 * (uint64_t)s_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)s_str;
            ops[1].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[1].span = (uint64_t)r_chunk * (uint64_t)d_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 2u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[1];
            d.in_row_stride  = s_str;
            d.out_row_stride = d_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_COPY_2D;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, 0u, ops[1].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    if (p->submode == LITENPU_DMA_OP_FILL_CONST) {
        uint32_t num_rows;
        uint32_t d_str;
        uint32_t r0;

        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
        num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;
        d_str    = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            cmdb_operand_t ops[1];
            uint32_t offs[1];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)d_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 1u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = 0u;
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[0];
            d.in_row_stride  = 0u;
            d.out_row_stride = d_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_FILL_CONST;
            d.pad_zp_cfg     = (uint32_t)p->fill_byte;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                0u, 0u, 0u, ops[0].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    if (p->submode == LITENPU_DMA_OP_RESIZE_NN) {
        uint32_t tm = cmdb_cap_tm(b);
        uint32_t tk = cmdb_cap_tk(b);
        uint32_t max_px = ((tm * tk) > LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES)
            ? (tm * tk)
            : LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES;
        uint32_t s_str;
        uint32_t d_str;
        cmdb_operand_t ops[2];
        uint32_t offs[2];
        litenpu_hw_tile_desc_t d;
        int rc;

        if (p->src.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->num_rows == 0u || p->num_rows > 0xFFFFu ||
            p->in_w == 0u || p->in_w > 0xFFFFu ||
            p->scale_h == 0u || p->scale_h > 15u ||
            p->scale_w == 0u || p->scale_w > 15u ||
            p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u ||
            p->row_bytes > max_px) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }

        s_str = (p->src_row_stride != 0u) ? p->src_row_stride : (p->in_w * p->row_bytes);
        d_str = (p->dst_row_stride != 0u) ? p->dst_row_stride : (p->in_w * (uint32_t)p->scale_w * p->row_bytes);

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        ops[0].ref  = p->src;
        ops[0].span = (uint64_t)p->num_rows * (uint64_t)s_str;
        ops[1].ref  = p->dst;
        ops[1].span = (uint64_t)p->num_rows * (uint64_t)p->scale_h * (uint64_t)d_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 2u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = 0u;
        d.out_base       = offs[1];
        d.in_row_stride  = s_str;
        d.out_row_stride = d_str;
        d.k_len          = p->row_bytes;
        d.quant_cfg      = 0u;
        d.in2_base       = 0u;
        d.in2_stride     = 0u;
        d.spatial_cfg    = ((p->num_rows & 0xFFFFu) << 16) | (p->in_w & 0xFFFFu);
        d.window_cfg     = (((uint32_t)p->scale_h & 0x0Fu) << 20) |
                           (((uint32_t)p->scale_w & 0x0Fu) << 16) |
                           (uint32_t)LITENPU_DMA_OP_RESIZE_NN;
        d.pad_zp_cfg     = 0u;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id, 0u, 0u, ops[1].ref.space_id,
            0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        return cmdb_append_desc(b, &d, NULL);
    }

    if (p->submode == LITENPU_DMA_OP_GATHER_ROWS) {
        uint32_t num_rows;
        uint32_t tbl_str;
        uint32_t d_str;
        uint32_t chunk_align;
        uint32_t max_gath_chk;
        uint64_t tbl_span;
        uint32_t r0;

        if (p->src.is_valid == 0u || p->indices.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }

        num_rows     = (p->num_rows == 0u) ? 1u : p->num_rows;
        tbl_str      = (p->src_row_stride != 0u) ? p->src_row_stride : p->row_bytes;
        d_str        = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;
        chunk_align  = (dma_b >= 4u) ? (dma_b / 4u) : 1u;
        max_gath_chk = (LITENPU_CMD_MAX_STREAM_ROWS / chunk_align) * chunk_align;
        if (max_gath_chk == 0u) {
            max_gath_chk = chunk_align;
        }
        tbl_span = (p->vocab_rows > 0u)
            ? ((uint64_t)p->vocab_rows * (uint64_t)tbl_str)
            : (uint64_t)tbl_str;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += max_gath_chk) {
            uint32_t r_chunk    = ((num_rows - r0) > max_gath_chk) ? max_gath_chk : (num_rows - r0);
            uint32_t hw_out_str = (r_chunk > 1u) ? d_str : p->row_bytes;
            cmdb_operand_t ops[3];
            uint32_t offs[3];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = p->src;
            ops[0].span = tbl_span;
            ops[1].ref  = cmdb_ptr_add(p->indices, (uint64_t)r0 * 4ULL);
            ops[1].span = (uint64_t)r_chunk * 4ULL;
            ops[2].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[2];
            d.in_row_stride  = tbl_str;
            d.out_row_stride = hw_out_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = offs[1];
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk & 0xFFFFu;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_GATHER_ROWS;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = p->vocab_rows;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, 0u, ops[2].ref.space_id,
                ops[1].ref.space_id, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_OP);
}
