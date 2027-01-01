/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 load-time tensor view/load hardening and generated
 * descriptor full-config evaluator bridge
 * (`litenpu_plan_validator_hardening.c`).
 *
 * Zero allocation, zero libc/POSIX/OS dependencies, zero mutable global state.
 * Numeric constants and wire offsets come solely from the generated contract
 * headers `litenpu_plan_contract_gen.h` and `litenpu_hw_desc_contract_gen.h`
 * (source: `spec/plan_contract.json`).
 */

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_hw_desc_contract_gen.h"

#include "litenpu_plan_loader_internal.h"
#include "litenpu_plan_validator_internal.h"
/*
 * Load-time view hardening moved from the loader's former second validation pass.
 * Runs only after the base/quant/step/reloc/template/descriptor/geometry/feature
 * gates succeed, preserving the previous validator-then-loader rejection order
 * and exact diagnostic fields for non-duplicate buffer accounting and tensor
 * dimensions/tails/strides checks (base duplicate checks stayed in the single
 * validator pass and were removed from the loader).
 */

static int lp_pv_validate_tensor_view_hardening(
    const lp_tensor_desc_t *t,
    uint32_t                tp_off,
    lp_load_diag_t         *diag)
{
    uint32_t bits;
    uint32_t elem_bytes;
    int      packed4;
    uint32_t i;
    uint32_t ndim = (uint32_t)t->ndim;
    uint64_t count;
    uint64_t trailing;
    uint64_t row_logical;
    int      rc;

    rc = lp_ldi_dtype_info(t->dtype, &bits, &elem_bytes, &packed4);
    (void)bits;
    if (rc != LITENPU_OK) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_DTYPE,
                           (uint64_t)LP_LD_DTYPE_INT8, t->dtype);
    }
    for (i = ndim; i < (uint32_t)LP_MAX_DIMS; ++i) {
        if (t->dims[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                               0u, t->dims[i]);
        }
        if (t->elem_strides[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                   i * 4u,
                               0u, t->elem_strides[i]);
        }
        if (t->byte_strides[i] != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                   i * 4u,
                               0u, t->byte_strides[i]);
        }
    }
    count = 1ULL;
    for (i = 0u; i < ndim; ++i) {
        if (t->dims[i] != 0u &&
            count > (UINT64_MAX / (uint64_t)t->dims[i])) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS + i * 4u,
                               UINT64_MAX, count);
        }
        count *= (uint64_t)t->dims[i];
    }
    if (ndim >= 1u && t->valid_m != 0u && t->valid_m > t->dims[0]) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_VALID_M,
                           (uint64_t)t->dims[0], (uint64_t)t->valid_m);
    }
    if (ndim >= 2u) {
        if (t->valid_n != 0u) {
            if (t->valid_n > t->dims[1]) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_VALID_N,
                                   (uint64_t)t->dims[1],
                                   (uint64_t)t->valid_n);
            }
        } else if (ndim == 2u && t->valid_k != 0u &&
                   t->valid_k > t->dims[1]) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                               (uint64_t)t->dims[1], (uint64_t)t->valid_k);
        }
    } else if (ndim == 1u) {
        if (t->valid_n != 0u || t->valid_k != 0u) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_VALID_N, 0u,
                               (uint64_t)(t->valid_n != 0u ?
                                              t->valid_n : t->valid_k));
        }
    }
    if (ndim >= 3u && t->valid_k != 0u && t->valid_k > t->dims[2]) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN, LP_SECTION_ID_TENSORS,
                           LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                           tp_off + LP_TENSOR_DESC_OFFSET_VALID_K,
                           (uint64_t)t->dims[2], (uint64_t)t->valid_k);
    }
    trailing = 1ULL;
    if (ndim >= 2u) {
        for (i = 1u; i < ndim; ++i) {
            if (t->dims[i] != 0u &&
                trailing > (UINT64_MAX / (uint64_t)t->dims[i])) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_DIMS +
                                       i * 4u,
                                   UINT64_MAX, trailing);
            }
            trailing *= (uint64_t)t->dims[i];
        }
    }
    if (packed4 != 0) {
        if (trailing > (UINT64_MAX - 1ULL)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                               UINT64_MAX, trailing);
        }
        row_logical = (trailing + 1ULL) / 2ULL;
    } else {
        if (trailing > (UINT64_MAX / (uint64_t)elem_bytes)) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_DIMS,
                               UINT64_MAX, trailing);
        }
        row_logical = trailing * (uint64_t)elem_bytes;
    }
    if (t->layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && ndim >= 2u) {
        if (row_logical > 0xFFFFFFFFULL) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                               0xFFFFFFFFULL, row_logical);
        }
        if (t->row_stride_bytes != 0u &&
            (uint64_t)t->row_stride_bytes < row_logical) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_ROW_STRIDE_BYTES,
                               row_logical, (uint64_t)t->row_stride_bytes);
        }
        if (t->row_stride_bytes != 0u && t->byte_strides[0] != 0u &&
            t->byte_strides[0] != t->row_stride_bytes) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_TENSORS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               tp_off + LP_TENSOR_DESC_OFFSET_BYTE_STRIDES,
                               (uint64_t)t->row_stride_bytes,
                               (uint64_t)t->byte_strides[0]);
        }
    }
    if (t->layout_kind != (uint8_t)LP_LAYOUT_TILED_BLOCKED && packed4 == 0) {
        uint64_t dense_elem = 1ULL;
        for (i = ndim; i > 0u; --i) {
            uint32_t idx = i - 1u;
            if (t->elem_strides[idx] != 0u &&
                (uint64_t)t->elem_strides[idx] != dense_elem) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_TENSORS,
                                   LP_LOAD_INDEX_NONE, LP_LOAD_INDEX_NONE,
                                   tp_off + LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                       idx * 4u,
                                   dense_elem,
                                   (uint64_t)t->elem_strides[idx]);
            }
            dense_elem *= (uint64_t)t->dims[idx];
        }
        for (i = 0u; i < ndim; ++i) {
            if (t->elem_strides[i] != 0u) {
                uint64_t bs = (uint64_t)t->elem_strides[i] *
                              (uint64_t)elem_bytes;
                if (bs > 0xFFFFFFFFULL) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_ELEM_STRIDES +
                                           i * 4u,
                                       0xFFFFFFFFULL, bs);
                }
                if (t->byte_strides[i] != 0u &&
                    (uint64_t)t->byte_strides[i] < bs) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                           i * 4u,
                                       bs, (uint64_t)t->byte_strides[i]);
                } else if (i > 0u && t->byte_strides[i] != 0u &&
                           (uint64_t)t->byte_strides[i] != bs) {
                    return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                       LP_SECTION_ID_TENSORS,
                                       LP_LOAD_INDEX_NONE,
                                       LP_LOAD_INDEX_NONE,
                                       tp_off +
                                           LP_TENSOR_DESC_OFFSET_BYTE_STRIDES +
                                           i * 4u,
                                       bs, (uint64_t)t->byte_strides[i]);
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_pv_validate_load_hardening(
    const uint8_t *buffers_raw,
    uint32_t       buffer_count,
    uint32_t       buffers_off,
    uint32_t       templates_size,
    uint32_t       reloc_count,
    const uint8_t *tensors_raw,
    uint32_t       tensor_count,
    uint32_t       tensors_off,
    lp_load_diag_t *diag)
{
    uint32_t i;
    uint64_t model_bytes = 0ULL;
    uint64_t workspace_bytes = 0ULL;

    for (i = 0u; i < buffer_count; ++i) {
        lp_buffer_slot_t b;
        uint64_t slot_bytes;
        uint32_t pos = buffers_off + i * LP_BUFFER_SLOT_BYTES;
        lp_ldi_unpack_buffer(buffers_raw + (size_t)i * LP_BUFFER_SLOT_BYTES,
                             &b);
        if (b.size > UINT64_MAX / (uint64_t)b.copies) {
            return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                               LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                               LP_LOAD_INDEX_NONE,
                               pos + LP_BUFFER_SLOT_OFFSET_SIZE,
                               UINT64_MAX, b.size);
        }
        slot_bytes = b.size * (uint64_t)b.copies;
        if (b.owner_class == (uint8_t)LP_BUF_OWNER_WEIGHTS ||
            b.owner_class == (uint8_t)LP_BUF_OWNER_CONSTANT) {
            if (model_bytes > UINT64_MAX - slot_bytes) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, pos,
                                   UINT64_MAX, model_bytes);
            }
            model_bytes += slot_bytes;
        } else {
            if (workspace_bytes > UINT64_MAX - slot_bytes) {
                return lp_ldi_fail(diag, LITENPU_ERR_BAD_PLAN,
                                   LP_SECTION_ID_BUFFERS, LP_LOAD_INDEX_NONE,
                                   LP_LOAD_INDEX_NONE, pos,
                                   UINT64_MAX, workspace_bytes);
            }
            workspace_bytes += slot_bytes;
        }
    }
    if (model_bytes > UINT64_MAX - (uint64_t)templates_size) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                           LP_SECTION_ID_TEMPLATES, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           UINT64_MAX, model_bytes);
    }
    model_bytes += (uint64_t)templates_size;
    if (model_bytes > UINT64_MAX - (uint64_t)reloc_count * (uint64_t)LP_RELOC_BYTES) {
        return lp_ldi_fail(diag, LITENPU_ERR_BAD_PACKAGE,
                           LP_SECTION_ID_RELOCS, LP_LOAD_INDEX_NONE,
                           LP_LOAD_INDEX_NONE, 0u,
                           UINT64_MAX, model_bytes);
    }
    for (i = 0u; i < tensor_count; ++i) {
        const uint8_t *tp = tensors_raw + (size_t)i * LP_TENSOR_DESC_BYTES;
        lp_tensor_desc_t t;
        int rc;
        lp_ldi_unpack_tensor(tp, &t);
        rc = lp_pv_validate_tensor_view_hardening(
            &t, tensors_off + i * LP_TENSOR_DESC_BYTES, diag);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* Generated Descriptor Full-Config Evaluator Bridge ------------------------------------------- */

int lp_ld_eval_desc_full_ctx(
    const uint8_t                      *desc,
    const lp_plan_validation_context_t *ctx,
    lp_hwd_eval_result_t               *res_out,
    int                                *eval_rc_out)
{
    uint32_t                words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t    in;
    lp_hwd_eval_result_t    local_res;
    lp_hwd_eval_result_t   *res = (res_out != NULL) ? res_out : &local_res;
    uint32_t                missing_dtype_cap = 0u;
    int                     rc;

    lp_hwd_desc_unpack(desc, words);
    in.tile_m       = ctx->hw_geometry.tile_m;
    in.tile_n       = ctx->hw_geometry.tile_n;
    in.tile_k       = ctx->hw_geometry.tile_k;
    in.simd_k       = ctx->hw_geometry.simd_k;
    in.lanes_n      = ctx->hw_geometry.lanes_n;
    in.dma_bytes    = ctx->hw_geometry.dma_bus_width / 8u;
    in.feature_mask = ctx->available_features;
    in.dtype_mask   = ctx->dtype_mask;
    in.onchip_bytes = ctx->onchip_bytes;
    rc = lp_hwd_eval_desc_ex(words, &in, res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
    if (eval_rc_out != NULL) {
        *eval_rc_out = rc;
    }
    if (rc == LP_HWD_RULE_ERR_EINVAL &&
        (res->required_features & ~ctx->available_features) == 0u &&
        ctx->dtype_mask != 0u &&
        (ctx->dtype_mask & (1u << LP_HWD_DTYPE_INT32)) == 0u &&
        lp_hwd_get_addr_space_cfg_opcode(words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD]) ==
            (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
        uint32_t fl = words[LP_HWD_FIELD_FLAGS_WORD];
        if (lp_hwd_get_flags_op_mode(fl) == (uint32_t)LP_HWD_OP_MODE_GEMM &&
            lp_hwd_get_flags_out_dtype(fl) == (uint32_t)LP_HWD_DTYPE_INT32) {
            lp_hwd_eval_inputs_t probe_in = in;
            lp_hwd_eval_result_t probe_res;
            probe_in.dtype_mask |= (1u << LP_HWD_DTYPE_INT32);
            if (lp_hwd_eval_desc_ex(words, &probe_in, &probe_res,
                                    LP_HWD_EVAL_FLAG_CHECK_CONFIG) !=
                LP_HWD_RULE_ERR_EINVAL) {
                missing_dtype_cap = (1u << LP_HWD_DTYPE_INT32);
            }
        }
    }
    return lp_ld_map_hwd_eval_failure(rc, res->required_features,
                                      ctx->available_features,
                                      missing_dtype_cap);
}
