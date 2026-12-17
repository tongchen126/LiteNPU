/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 session IO validation, shape-keyed cache/staging acquisition,
 * input prepack/quantization helpers, and output binding preparation split from
 * `litenpu_session.c`. Zero OS/libc headers and zero direct allocation.
 */

#include "litenpu_types.h"

#include "litenpu_session_internal.h"
#include "litenpu_runner_internal.h"


static int sess_prepack_input_view_meta(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    uint32_t                     rows,
    uint32_t                     ch,
    void                        *dst_void);

static int sess_view_native_prepack_check(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    uint32_t                    *storage_out);

void *sess_view_host_ptr(const litenpu_tensor_view_t *view)
{
    if (view == NULL) {
        return NULL;
    }
    if (view->data != NULL) {
        return view->data;
    }
    if (view->bo != NULL && litenpu_bo_host_ptr(view->bo) != NULL) {
        if (sizeof(size_t) >= 8u || view->bo_offset <= (uint64_t)(~(size_t)0u)) {
            return (void *)((uint8_t *)litenpu_bo_host_ptr(view->bo) + (size_t)view->bo_offset);
        }
    }
    return NULL;
}


static void sess_pack_strided(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_count,
    uint32_t                     elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t *dst = (uint8_t *)dst_contig;
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            const uint8_t *s = src_base + (size_t)off;
            if (elem_bytes == 1u) {
                dst[0] = s[0];
            } else {
                litenpu_drv_memcpy(dst, s, (size_t)elem_bytes);
            }
        }
        dst += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}

static void sess_unpack_strided(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int64_t idx[LITENPU_TENSOR_MAX_DIMS];
    const uint8_t *src = (const uint8_t *)src_contig;
    uint8_t *dst_base = (uint8_t *)sess_view_host_ptr(view);
    uint32_t ndim = view->ndim;
    uint32_t flat;
    uint32_t d;

    for (d = 0u; d < ndim; ++d) {
        idx[d] = 0;
    }

    for (flat = 0u; flat < elem_count; ++flat) {
        int64_t off = 0;
        for (d = 0u; d < ndim; ++d) {
            off += idx[d] * view->byte_strides[d];
        }
        {
            uint8_t *dp = dst_base + (size_t)off;
            if (elem_bytes == 1u) {
                dp[0] = src[0];
            } else {
                litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
            }
        }
        src += elem_bytes;

        for (d = ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            idx[ax] += 1;
            if (idx[ax] < view->shape[ax]) {
                break;
            }
            idx[ax] = 0;
        }
    }
}

static void sess_pack_layout_to_nhwc(
    const litenpu_tensor_view_t *view,
    void                        *dst_contig,
    uint32_t                     elem_bytes,
    uint8_t                      layout_xform)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    uint8_t       *dst      = (uint8_t *)dst_contig;

    if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        const uint8_t *sp = src_base + off_nhw + (c * s1);
                        if (elem_bytes == 1u) {
                            dst[0] = sp[0];
                            dst += 1u;
                        } else {
                            litenpu_drv_memcpy(dst, sp, (size_t)elem_bytes);
                            dst += (size_t)elem_bytes;
                        }
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    const uint8_t *sp = src_base + off_nl + (c * s1);
                    if (elem_bytes == 1u) {
                        dst[0] = sp[0];
                        dst += 1u;
                    } else {
                        litenpu_drv_memcpy(dst, sp, (size_t)elem_bytes);
                        dst += (size_t)elem_bytes;
                    }
                }
            }
        }
    }
}

static void sess_unpack_nhwc_to_layout(
    const void            *src_contig,
    litenpu_tensor_view_t *view,
    uint32_t               elem_bytes,
    uint8_t                layout_xform)
{
    const uint8_t *src      = (const uint8_t *)src_contig;
    uint8_t       *dst_base = (uint8_t *)sess_view_host_ptr(view);

    if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0 && view->byte_strides[3] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t H  = (size_t)view->shape[2];
        size_t W  = (size_t)view->shape[3];
        size_t s3 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[3];
        size_t s2 = all_zero ? (W * s3)           : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (H * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, h, w, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (h = 0u; h < H; ++h) {
                size_t off_nh = off_n + (h * s2);
                for (w = 0u; w < W; ++w) {
                    size_t off_nhw = off_nh + (w * s3);
                    for (c = 0u; c < C; ++c) {
                        uint8_t *dp = dst_base + off_nhw + (c * s1);
                        if (elem_bytes == 1u) {
                            dp[0] = src[0];
                            src += 1u;
                        } else {
                            litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
                            src += (size_t)elem_bytes;
                        }
                    }
                }
            }
        }
    } else if (layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC) {
        bool   all_zero = (view->byte_strides[0] == 0 && view->byte_strides[1] == 0 &&
                           view->byte_strides[2] == 0);
        size_t N  = (size_t)view->shape[0];
        size_t C  = (size_t)view->shape[1];
        size_t L  = (size_t)view->shape[2];
        size_t s2 = all_zero ? (size_t)elem_bytes : (size_t)view->byte_strides[2];
        size_t s1 = all_zero ? (L * s2)           : (size_t)view->byte_strides[1];
        size_t s0 = all_zero ? (C * s1)           : (size_t)view->byte_strides[0];
        size_t n, l, c;

        for (n = 0u; n < N; ++n) {
            size_t off_n = n * s0;
            for (l = 0u; l < L; ++l) {
                size_t off_nl = off_n + (l * s2);
                for (c = 0u; c < C; ++c) {
                    uint8_t *dp = dst_base + off_nl + (c * s1);
                    if (elem_bytes == 1u) {
                        dp[0] = src[0];
                        src += 1u;
                    } else {
                        litenpu_drv_memcpy(dp, src, (size_t)elem_bytes);
                        src += (size_t)elem_bytes;
                    }
                }
            }
        }
    }
}
int sess_prepare_input_binding(
    litenpu_session_t                 *sess,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *in_view,
    bool                               share_reusable_staging,
    size_t                            *static_bump_off_io,
    litenpu_runner_in_t               *run_in_out,
    sess_io_res_t                     *io_res,
    litenpu_runner_prepack_binding_t  *prepack_out,
    bool                               allow_fuse)
{
    const litenpu_io_info_t *info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    if (prepack_out != NULL) {
        litenpu_drv_memzero(prepack_out, sizeof(*prepack_out));
    }
    info = ltr_runner_input_info(sess->runner, io_idx);
    if (info == NULL) {
        rc = LITENPU_ERR_BOUNDS;
        sess_set_error(sess, "Failed to query runner input info", rc);
        return rc;
    }
    rc = sess_acquire_io_spec(
        sess, 0u, (uint8_t)io_idx, in_view, info, false,
        share_reusable_staging, allow_fuse && prepack_out != NULL,
        static_bump_off_io, io_res);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(in_view);
    {
        bool     prepack = false;
        uint32_t storage_b = info->byte_size;
        uint32_t prepack_rows = 0u;
        uint32_t prepack_ch = 0u;
        if (ltr_runner_input_prepack_meta(sess->runner, io_idx, &prepack,
                                          &storage_b, &prepack_rows,
                                          &prepack_ch) != LITENPU_OK) {
            sess_set_error(sess, "Invalid package input prepack metadata", LITENPU_ERR_BAD_ABI);
            return LITENPU_ERR_BAD_ABI;
        }
        if (prepack) {
            float        eff_scale = 0.0f;
            int32_t      eff_zp    = 0;
            uint32_t     native_storage = 0u;
            int          native = sess_view_native_prepack_check(
                in_view, info, &native_storage);

            if (native > 0 && native_storage == storage_b) {
                /* Caller BO already holds legal padded/permuted storage bytes;
                 * skip prepack and bind/copy the storage image directly. */
                if (io_res->needs_quant ||
                    io_res->layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE ||
                    !io_res->is_contiguous) {
                    sess_set_error(sess, "Native prepacked storage view metadata mismatch",
                                   LITENPU_ERR_BAD_ABI);
                    return LITENPU_ERR_BAD_ABI;
                }
                if (host_p == NULL) {
                    sess_set_error(sess, "Native prepacked storage BO has no host pointer",
                                   LITENPU_ERR_NULL_PTR);
                    return LITENPU_ERR_NULL_PTR;
                }
                run_in_out->data      = host_p;
                run_in_out->byte_size = storage_b;
                run_in_out->bo_opt    = NULL;
                if (allow_fuse && prepack_out != NULL) {
                    if (in_view->bo_offset == 0ULL) {
                        run_in_out->bo_opt = in_view->bo;
                    } else {
                        rc = litenpu_bo_subview(
                            sess->dev,
                            in_view->bo,
                            in_view->bo_offset,
                            (uint64_t)storage_b,
                            &io_res->subview_bo);
                        if (rc != LITENPU_OK) {
                            sess_set_error(sess, "Failed to create prepacked input BO subview", rc);
                            return rc;
                        }
                        io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
                        run_in_out->bo_opt = io_res->subview_bo;
                    }
                    prepack_out->view           = NULL;
                    prepack_out->src            = (const uint8_t *)host_p;
                    prepack_out->storage_bytes  = storage_b;
                    prepack_out->flags          = LITENPU_RUNNER_PREPACK_STORAGE;
                    prepack_out->src_elem_bytes = 1u;
                    prepack_out->scale          = 0.0f;
                    prepack_out->zero_point     = 0;
                }
                return LITENPU_OK;
            }

            if (io_res->needs_quant) {
                rc = sess_resolve_quant_params(in_view, info, &eff_scale, &eff_zp);
                if (rc != LITENPU_OK) {
                    sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
                    return rc;
                }
            }
            if (allow_fuse && prepack_out != NULL) {
                /* Stage the prepack directly into runner workspace: runner
                 * applies the approved layout primitive on the validated view
                 * descriptor with no intermediate staging write/copy. */
                if (host_p == NULL) {
                    sess_set_error(sess, "Staged/quantized/prepack tensor view requires host data pointer",
                                   LITENPU_ERR_NULL_PTR);
                    return LITENPU_ERR_NULL_PTR;
                }
                prepack_out->view = &io_res->view;
                prepack_out->src = (const uint8_t *)host_p;
                prepack_out->storage_bytes = storage_b;
                prepack_out->flags = LITENPU_RUNNER_PREPACK_VIEW |
                    (io_res->needs_quant ? LITENPU_RUNNER_PREPACK_NEEDS_QUANT : 0u) |
                    (io_res->is_contiguous ? LITENPU_RUNNER_PREPACK_CONTIG : 0u) |
                    (((uint32_t)io_res->layout_xform & 3u) << LITENPU_RUNNER_PREPACK_XFORM_SHIFT);
                prepack_out->src_elem_bytes = io_res->elem_bytes;
                prepack_out->scale = eff_scale;
                prepack_out->zero_point = eff_zp;
                run_in_out->data      = host_p;
                run_in_out->byte_size = info->byte_size;
                run_in_out->bo_opt    = NULL;
                return LITENPU_OK;
            }
            if (io_res->staging_host == NULL || io_res->staging_bytes < (size_t)storage_b) {
                sess_set_error(sess, "Prepack staging buffer unavailable or too small", LITENPU_ERR_NO_MEM);
                return LITENPU_ERR_NO_MEM;
            }
            rc = sess_prepack_input_view_meta(
                in_view, info, io_res->is_contiguous, io_res->needs_quant,
                io_res->layout_xform, eff_scale, eff_zp,
                prepack_rows, prepack_ch, io_res->staging_host);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Input channel-prepack/layout conversion failed", rc);
                return rc;
            }
            run_in_out->data      = io_res->staging_host;
            run_in_out->byte_size = storage_b;
            run_in_out->bo_opt    = NULL;
            return LITENPU_OK;
        }
    }
    if (in_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        litenpu_liveness_result_t lv;
        if (!sess_eval_direct_liveness(sess, 0u, io_idx, in_view, info, io_res,
                                       false, true, &lv)) {
            int lrc = litenpu_liveness_reason_rc(lv.reason_code);
            sess_set_error(sess, lv.reason != NULL ? lv.reason
                                                   : "Direct input BO rejected by liveness",
                           lrc != LITENPU_OK ? lrc : LITENPU_ERR_UNSUPPORTED_OP);
            return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (in_view->bo_offset == 0ULL) {
            run_in_out->bo_opt = in_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                in_view->bo,
                in_view->bo_offset,
                (uint64_t)info->byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create input BO subview", rc);
                return rc;
            }
            io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
            run_in_out->bo_opt = io_res->subview_bo;
        }
        run_in_out->data      = host_p;
        run_in_out->byte_size = info->byte_size;
        return LITENPU_OK;
    }

    if (in_view->bo == NULL &&
        sess_is_zero_copy_eligible(sess, 0u, io_idx, in_view, info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform, NULL)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            io_res,
            LITENPU_BO_INPUT,
            in_view->data,
            in_view->phys_addr,
            info->byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Zero-copy input BO import failed", rc);
            return rc;
        }
        run_in_out->data      = in_view->data;
        run_in_out->byte_size = info->byte_size;
        run_in_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        run_in_out->data      = host_p;
        run_in_out->byte_size = info->byte_size;
        run_in_out->bo_opt    = NULL;
        return LITENPU_OK;
    }

    if (io_res->needs_quant) {
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;

        rc = sess_resolve_quant_params(in_view, info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 input", rc);
            return rc;
        }
        if (io_res->is_contiguous && io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
            rc = litenpu_cpu_quantize_f32(
                (const float *)host_p,
                io_res->staging_host,
                (size_t)io_res->elem_count,
                eff_scale,
                eff_zp,
                (litenpu_dtype_t)info->dtype
            );
        } else {
            uint32_t dims[LP_MAX_DIMS];
            uint64_t strides[LP_MAX_DIMS];
            uint32_t d;

            if (host_p == NULL || io_res->staging_host == NULL) {
                sess_set_error(sess, "Input FP32 quantization failed", LITENPU_ERR_NULL_PTR);
                return LITENPU_ERR_NULL_PTR;
            }
            if (in_view->ndim == 0u || in_view->ndim > LP_MAX_DIMS) {
                sess_set_error(sess, "Input FP32 quantization failed", LITENPU_ERR_INVALID_ARG);
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < in_view->ndim; ++d) {
                dims[d]    = (uint32_t)in_view->shape[d];
                strides[d] = (uint64_t)in_view->byte_strides[d];
            }
            rc = lp_layout_quantize_f32_strided(
                (const uint8_t *)host_p,
                in_view->ndim,
                dims,
                strides,
                (lp_layout_xform_t)io_res->layout_xform,
                (uint8_t *)io_res->staging_host,
                (uint64_t)io_res->staging_bytes,
                info->dtype,
                eff_scale,
                eff_zp
            );
        }
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Input FP32 quantization failed", rc);
            return rc;
        }
    } else if (io_res->layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        sess_pack_layout_to_nhwc(in_view, io_res->staging_host, io_res->elem_bytes, io_res->layout_xform);
    } else {
        sess_pack_strided(in_view, io_res->staging_host, io_res->elem_count, io_res->elem_bytes);
    }

    run_in_out->data      = io_res->staging_host;
    run_in_out->byte_size = info->byte_size;
    run_in_out->bo_opt    = NULL;
    return LITENPU_OK;
}

int sess_unpack_output_view(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    const void            *staging_host,
    uint64_t               staging_bytes,
    uint64_t               dst_span_bytes,
    bool                   is_contig,
    bool                   needs_quant,
    uint8_t                layout_xform,
    uint32_t               elem_count,
    uint32_t               elem_bytes)
{
    int rc;
    if (is_contig && !needs_quant && layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        return LITENPU_OK;
    }
    if (needs_quant) {
        const litenpu_io_info_t *info;
        float eff_scale = 0.0f;
        int32_t eff_zp = 0;

        info = ltr_runner_output_info(sess->runner, io_idx);
        if (info == NULL) {
            rc = LITENPU_ERR_BOUNDS;
            sess_set_error(sess, "Failed to query output info for dequantize", rc);
            return rc;
        }
        rc = sess_resolve_quant_params(out_view, info, &eff_scale, &eff_zp);
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Invalid quantization scale <= 0 for FP32 output", rc);
            return rc;
        }
        if (is_contig && layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
            float *f32_dst = (float *)sess_view_host_ptr(out_view);
            rc = litenpu_cpu_dequantize_f32(
                staging_host,
                f32_dst,
                (size_t)elem_count,
                eff_scale,
                eff_zp,
                (litenpu_dtype_t)info->dtype
            );
        } else {
            uint32_t dims[LP_MAX_DIMS];
            uint64_t strides[LP_MAX_DIMS];
            uint32_t d;

            if (out_view == NULL || out_view->ndim == 0u ||
                out_view->ndim > (uint32_t)LP_MAX_DIMS) {
                sess_set_error(sess, "Output FP32 dequantization failed",
                               LITENPU_ERR_INVALID_ARG);
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < out_view->ndim; ++d) {
                dims[d]    = (uint32_t)out_view->shape[d];
                strides[d] = (uint64_t)out_view->byte_strides[d];
            }
            rc = lp_layout_dequantize_f32_strided(
                (const uint8_t *)staging_host,
                staging_bytes,
                out_view->ndim,
                dims,
                strides,
                (lp_layout_xform_t)layout_xform,
                (uint8_t *)sess_view_host_ptr(out_view),
                dst_span_bytes,
                info->dtype,
                eff_scale,
                eff_zp
            );
        }
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Output FP32 dequantization failed", rc);
            return rc;
        }
    } else if (layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        sess_unpack_nhwc_to_layout(staging_host, out_view, elem_bytes, layout_xform);
    } else {
        sess_unpack_strided(staging_host, out_view, elem_count, elem_bytes);
    }
    return LITENPU_OK;
}

static bool sess_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    uint64_t a_lo = a & 0xFFFFFFFFULL;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL;
    uint64_t b_hi = b >> 32;
    uint64_t p0, p1, p2, mid;
    if (a_hi != 0ULL && b_hi != 0ULL) {
        return false;
    }
    p0  = a_lo * b_lo;
    p1  = a_hi * b_lo;
    p2  = a_lo * b_hi;
    mid = p1 + p2;
    if (mid < p1 || mid > 0xFFFFFFFFULL) {
        return false;
    }
    mid <<= 32;
    if (p0 + mid < p0) {
        return false;
    }
    *out = p0 + mid;
    return true;
}

/*
 * Native prepacked-storage BO contract (additive RAW BO form): a caller BO
 * whose contiguous RAW view covers exactly `storage_bytes` (from V6IoRecord
 * prepack metadata) already contains the legal padded/permuted input bytes.
 * Returns 1 for a valid native storage view, -1 when the storage-sized shape
 * matches but byte_strides are not contiguous, and 0 when the view is not a
 * native prepacked-storage candidate (normal explicit LOGICAL/RAW handling).
 */
static int sess_view_native_prepack_check(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    uint32_t                    *storage_out)
{
    uint32_t storage = 0u;
    uint64_t count = 1ULL;
    bool     all_zero = true;
    uint32_t d;

    if (storage_out != NULL) {
        *storage_out = 0u;
    }
    if (view == NULL || info == NULL || view->bo == NULL ||
        view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
        view->dtype != info->dtype ||
        info->prepack_kind == (uint8_t)LITENPU_IO_PREPACK_NONE ||
        (info->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
         info->dtype != (uint8_t)LITENPU_DTYPE_UINT8)) {
        return 0;
    }
    if (lp_layout_io_storage_bytes(
            info->prepack_kind, info->dtype, info->ndim, info->shape,
            info->layout, info->row_stride_bytes, info->byte_size,
            &storage) != LITENPU_OK || storage == 0u) {
        return 0;
    }
    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        return 0;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
            return 0;
        }
        if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
            count > 0xFFFFFFFFULL) {
            return 0;
        }
        if (view->byte_strides[d] != 0) {
            all_zero = false;
        }
    }
    if (count != (uint64_t)storage) {
        return 0;
    }
    if (!all_zero) {
        int64_t expected = 1;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            if (view->byte_strides[ax] < 0) {
                return -1;
            }
            if (view->shape[ax] > 1 &&
                view->byte_strides[ax] != expected) {
                return -1;
            }
            if (view->shape[ax] > 1) {
                uint64_t next_exp = 0ULL;
                if (!sess_mul_u64((uint64_t)expected,
                                  (uint64_t)view->shape[ax], &next_exp) ||
                    next_exp > 0x7FFFFFFFFFFFFFFFULL) {
                    return -1;
                }
                expected = (int64_t)next_exp;
            }
        }
    }
    if (storage_out != NULL) {
        *storage_out = storage;
    }
    return 1;
}

/*
 * Explicit `NCHW` / `NCL` / `LOGICAL` views promise the model's logical layout, so a shape that differs from
 * the (non-trivially transposed) NCHW / NCL model IO shape must be rejected instead of silently running as
 * an untransposed NHWC / NLC buffer. `RAW` and `NHWC` views keep their legacy (shape-agnostic) handling.
 * Returns the offending model layout (`NCHW` / `NCL`), or `LITENPU_IO_LAYOUT_RAW` when the view is accepted.
 */
static uint8_t sess_explicit_layout_shape_mismatch(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info)
{
    uint32_t d;
    bool     explicit_nchw;
    bool     explicit_ncl;

    explicit_nchw = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);
    explicit_ncl  = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL) ||
                    (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL);

    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW && explicit_nchw &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        bool match = (view->ndim == 4u);
        for (d = 0u; match && d < 4u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCHW;
        }
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL && explicit_ncl &&
        info->shape[1] > 1u && info->shape[2] > 1u) {
        bool match = (view->ndim == 3u);
        for (d = 0u; match && d < 3u; ++d) {
            match = (view->shape[d] == (int64_t)info->shape[d]);
        }
        if (!match) {
            return (uint8_t)LITENPU_IO_LAYOUT_NCL;
        }
    }
    return (uint8_t)LITENPU_IO_LAYOUT_RAW;
}

static uint8_t sess_detect_layout_xform(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         needs_quant)
{
    bool want_logical;
    if (view == NULL || info == NULL) {
        return (uint8_t)SESS_LAYOUT_XFORM_NONE;
    }
    if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NHWC) {
        return (uint8_t)SESS_LAYOUT_XFORM_NONE;
    }
    want_logical = (view->layout == (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) ||
                   (view->layout == (uint8_t)LITENPU_IO_LAYOUT_RAW && needs_quant);
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW || want_logical) &&
        view->ndim == 4u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        view->shape[3] == (int64_t)info->shape[3] &&
        info->shape[1] > 1u &&
        ((uint64_t)info->shape[2] * (uint64_t)info->shape[3]) > 1ULL) {
        return (uint8_t)SESS_LAYOUT_XFORM_NCHW_NHWC;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
        (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL || want_logical) &&
        view->ndim == 3u &&
        view->shape[0] == (int64_t)info->shape[0] &&
        view->shape[1] == (int64_t)info->shape[1] &&
        view->shape[2] == (int64_t)info->shape[2] &&
        info->shape[1] > 1u &&
        info->shape[2] > 1u) {
        return (uint8_t)SESS_LAYOUT_XFORM_NCL_NLC;
    }
    return (uint8_t)SESS_LAYOUT_XFORM_NONE;
}

static bool sess_view_shape_matches_info(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view)
{
    uint32_t d;
    bool exact;

    if (info->ndim == 0u || info->ndim > 4u) {
        return false;
    }
    exact = (view->ndim == (uint32_t)info->ndim);
    for (d = 0u; exact && d < (uint32_t)info->ndim; ++d) {
        exact = (view->shape[d] == (int64_t)info->shape[d]);
    }
    if (exact) {
        return true;
    }
    if (view->layout != (uint8_t)LITENPU_IO_LAYOUT_RAW &&
        view->layout != (uint8_t)LITENPU_IO_LAYOUT_NHWC) {
        return false;
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
        info->ndim == 4u && view->ndim == 4u) {
        return (view->shape[0] == (int64_t)info->shape[0] &&
                view->shape[1] == (int64_t)info->shape[2] &&
                view->shape[2] == (int64_t)info->shape[3] &&
                view->shape[3] == (int64_t)info->shape[1]);
    }
    if (info->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
        info->ndim == 3u && view->ndim == 3u) {
        return (view->shape[0] == (int64_t)info->shape[0] &&
                view->shape[1] == (int64_t)info->shape[2] &&
                view->shape[2] == (int64_t)info->shape[1]);
    }
    return false;
}

static int sess_analyze_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         strict_bound_shape,
    bool                        *is_contig_out,
    bool                        *needs_quant_out,
    uint8_t                     *layout_xform_out,
    uint32_t                    *elem_count_out,
    uint32_t                    *elem_bytes_out,
    uint64_t                    *view_span_bytes_out,
    const char                 **err_msg_out)
{
    uint32_t elem_bytes;
    uint32_t model_elem_bytes;
    uint64_t count = 1ULL;
    bool all_zero_strides = true;
    bool contig = true;
    int64_t expected_stride;
    uint8_t layout_xform;
    uint32_t d;

    if (view == NULL || info == NULL) {
        *err_msg_out = "NULL tensor view or IO info";
        return LITENPU_ERR_NULL_PTR;
    }
    if (view_span_bytes_out != NULL) {
        *view_span_bytes_out = 0ULL;
    }
    if (view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        *err_msg_out = "Unsupported tensor view layout";
        return LITENPU_ERR_INVALID_ARG;
    }
    if (strict_bound_shape) {
        if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCHW &&
            info->layout != (uint8_t)LITENPU_IO_LAYOUT_NCHW) {
            *err_msg_out = "NCHW view layout incompatible with model IO layout";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (view->layout == (uint8_t)LITENPU_IO_LAYOUT_NCL &&
            info->layout != (uint8_t)LITENPU_IO_LAYOUT_NCL) {
            *err_msg_out = "NCL view layout incompatible with model IO layout";
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    *layout_xform_out = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    if (view->bo != NULL) {
        if (view->bo->in_use == 0u || view->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            *err_msg_out = "Tensor view BO is invalid or ONCHIP";
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((view->bo_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
            *err_msg_out = "Tensor view bo_offset must be 64-byte aligned";
            return LITENPU_ERR_ALIGNMENT;
        }
    } else if (view->data == NULL) {
        *err_msg_out = "Tensor view data pointer is NULL";
        return LITENPU_ERR_NULL_PTR;
    }

    if (view->dtype == info->dtype) {
        *needs_quant_out = false;
    } else if (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
               (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
        *needs_quant_out = true;
    } else {
        *err_msg_out = "Incompatible tensor view dtype for model IO";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    elem_bytes = sess_dtype_bytes(view->dtype);
    if (elem_bytes == 0u) {
        if ((view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
             view->dtype == (uint8_t)LITENPU_DTYPE_UINT4) &&
            view->dtype == info->dtype) {
            /* Packed 4-bit nibble stream: require contiguous byte view matching info->byte_size */
            if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
                *err_msg_out = "Invalid tensor ndim";
                return LITENPU_ERR_INVALID_ARG;
            }
            for (d = 0u; d < view->ndim; ++d) {
                if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
                    *err_msg_out = "Invalid tensor shape dimension";
                    return LITENPU_ERR_INVALID_ARG;
                }
                if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
                    count > 0xFFFFFFFFULL) {
                    *err_msg_out = "Tensor element count overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                if (view->byte_strides[d] != 0) {
                    all_zero_strides = false;
                }
            }
            if (!all_zero_strides) {
                *err_msg_out = "Packed INT4/UINT4 views must use contiguous zero byte_strides";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (strict_bound_shape && !sess_view_shape_matches_info(info, view)) {
                *err_msg_out = "Tensor ndim/shape does not match model IO metadata";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (((count + 1ULL) >> 1) != (uint64_t)info->byte_size) {
                *err_msg_out = strict_bound_shape
                    ? "Packed tensor byte size does not match model IO"
                    : "Packed INT4/UINT4 tensor byte count mismatch";
                return LITENPU_ERR_BOUNDS;
            }
            if (view->bo != NULL) {
                uint64_t bo_sz = litenpu_bo_size(view->bo);
                if (view->bo_offset > bo_sz || (uint64_t)info->byte_size > (bo_sz - view->bo_offset)) {
                    *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
                    return LITENPU_ERR_BOUNDS;
                }
            }
            *is_contig_out    = true;
            *layout_xform_out = (uint8_t)SESS_LAYOUT_XFORM_NONE;
            *elem_count_out   = (uint32_t)count;
            *elem_bytes_out   = 1u;
            if (view_span_bytes_out != NULL) {
                *view_span_bytes_out = (uint64_t)info->byte_size;
            }
            return LITENPU_OK;
        }
        *err_msg_out = "Unsupported tensor view dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    model_elem_bytes = sess_dtype_bytes(info->dtype);
    if (model_elem_bytes == 0u) {
        *err_msg_out = "Unsupported model IO dtype";
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }

    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        *err_msg_out = "Tensor ndim must be in 1..6";
        return LITENPU_ERR_INVALID_ARG;
    }

    for (d = 0u; d < view->ndim; ++d) {
        if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
            *err_msg_out = strict_bound_shape ? "Invalid tensor shape dimension"
                                              : "Tensor shape dimension must be > 0";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (!sess_mul_u64(count, (uint64_t)view->shape[d], &count) ||
            count > 0xFFFFFFFFULL) {
            *err_msg_out = strict_bound_shape ? "Tensor element count overflow"
                                              : "Tensor element count exceeds uint32";
            return LITENPU_ERR_BOUNDS;
        }
        if (view->byte_strides[d] != 0) {
            all_zero_strides = false;
        }
    }

    {
        uint32_t native_storage = 0u;
        int      native = sess_view_native_prepack_check(view, info, &native_storage);
        if (native < 0) {
            *err_msg_out = "Native prepacked storage view requires contiguous byte_strides";
            return LITENPU_ERR_INVALID_ARG;
        }
        if (native > 0) {
            uint64_t bo_sz;
            if (view->bo == NULL ||
                (uint64_t)native_storage < (uint64_t)info->byte_size) {
                *err_msg_out = "Invalid native prepacked storage metadata";
                return LITENPU_ERR_BAD_ABI;
            }
            bo_sz = litenpu_bo_size(view->bo);
            if (view->bo_offset > bo_sz ||
                (uint64_t)native_storage > (bo_sz - view->bo_offset)) {
                *err_msg_out = "Native prepacked tensor view bo_offset + storage_bytes exceeds BO size";
                return LITENPU_ERR_BOUNDS;
            }
            if (sess_view_host_ptr(view) == NULL) {
                *err_msg_out = "Native prepacked tensor view requires host data pointer";
                return LITENPU_ERR_NULL_PTR;
            }
            *is_contig_out    = true;
            *needs_quant_out  = false;
            *layout_xform_out = (uint8_t)SESS_LAYOUT_XFORM_NONE;
            *elem_count_out   = (uint32_t)count;
            *elem_bytes_out   = 1u;
            if (view_span_bytes_out != NULL) {
                *view_span_bytes_out = (uint64_t)native_storage;
            }
            return LITENPU_OK;
        }
    }

    if (strict_bound_shape && !sess_view_shape_matches_info(info, view)) {
        *err_msg_out = "Tensor ndim/shape does not match model IO metadata";
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((count * (uint64_t)model_elem_bytes) != (uint64_t)info->byte_size) {
        *err_msg_out = strict_bound_shape
            ? "Tensor byte size does not match model IO"
            : "Tensor element count does not match model IO byte_size";
        return LITENPU_ERR_BOUNDS;
    }

    switch (sess_explicit_layout_shape_mismatch(view, info)) {
    case (uint8_t)LITENPU_IO_LAYOUT_NCHW:
        *err_msg_out = "Explicit NCHW/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    case (uint8_t)LITENPU_IO_LAYOUT_NCL:
        *err_msg_out = "Explicit NCL/LOGICAL view shape does not match model IO shape";
        return LITENPU_ERR_INVALID_ARG;
    default:
        break;
    }

    layout_xform = sess_detect_layout_xform(view, info, *needs_quant_out);

    uint64_t max_strided_span = 0ULL;
    if (!all_zero_strides) {
        uint64_t max_off = 0ULL;
        expected_stride = (int64_t)elem_bytes;
        for (d = view->ndim; d > 0u; --d) {
            uint32_t ax = d - 1u;
            uint64_t ax_off = 0ULL;
            if (view->byte_strides[ax] < 0) {
                *err_msg_out = "Negative tensor byte_strides are not supported";
                return LITENPU_ERR_INVALID_ARG;
            }
            if (view->shape[ax] > 1 && view->byte_strides[ax] != expected_stride) {
                contig = false;
            }
            if (view->shape[ax] > 1) {
                if (!sess_mul_u64((uint64_t)(view->shape[ax] - 1),
                                  (uint64_t)view->byte_strides[ax], &ax_off) ||
                    max_off + ax_off < max_off) {
                    *err_msg_out = "Tensor strided byte offset overflow";
                    return LITENPU_ERR_BOUNDS;
                }
                max_off += ax_off;
            }
            if (contig && view->shape[ax] > 1) {
                uint64_t next_exp = 0ULL;
                if (!sess_mul_u64((uint64_t)expected_stride, (uint64_t)view->shape[ax], &next_exp) ||
                    next_exp > 0x7FFFFFFFFFFFFFFFULL) {
                    contig = false;
                } else {
                    expected_stride = (int64_t)next_exp;
                }
            }
        }
        if (max_off + (uint64_t)elem_bytes < max_off) {
            *err_msg_out = "Tensor strided byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
        max_strided_span = max_off + (uint64_t)elem_bytes;
    } else {
        if (!sess_mul_u64(count, (uint64_t)elem_bytes, &max_strided_span)) {
            *err_msg_out = "Tensor byte span overflow";
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint64_t req_b = (uint64_t)info->byte_size;
        if (view->data == NULL && max_strided_span > req_b) {
            req_b = max_strided_span;
        }
        if (view->bo_offset > bo_sz ||
            (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
            req_b > (bo_sz - view->bo_offset)) {
            *err_msg_out = "Tensor view bo_offset + strided span exceeds BO size";
            return LITENPU_ERR_BOUNDS;
        }
    }
    if ((!contig || *needs_quant_out || layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE ||
         litenpu_io_requires_prepack(info)) &&
        sess_view_host_ptr(view) == NULL) {
        *err_msg_out = "Staged/quantized/prepack tensor view requires host data pointer";
        return LITENPU_ERR_NULL_PTR;
    }

    *is_contig_out    = contig;
    *layout_xform_out = layout_xform;
    *elem_count_out   = (uint32_t)count;
    *elem_bytes_out   = elem_bytes;
    if (view_span_bytes_out != NULL) {
        *view_span_bytes_out = max_strided_span;
    }
    return LITENPU_OK;
}

void litenpu_session_describe_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *info_out)
{
    uint32_t elem_bytes;
    uint32_t d;
    uint64_t count = 1ULL;
    bool all_zero_strides = true;
    bool contig = true;
    bool shape_ok = true;

    if (info_out == NULL) {
        return;
    }
    litenpu_drv_memzero(info_out, sizeof(*info_out));
    if (info != NULL) {
        info_out->info_dtype      = info->dtype;
        info_out->info_layout     = info->layout;
        info_out->model_byte_size = info->byte_size;
    }
    if (view == NULL) {
        return;
    }
    info_out->view_dtype       = view->dtype;
    info_out->view_layout      = view->layout;
    info_out->layout_xform     = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    info_out->phys_addr        = view->phys_addr;
    info_out->phys_addr_valid  = (view->phys_addr != LITENPU_DEV_ADDR_INVALID);
    info_out->has_bo           = (view->bo != NULL);
    info_out->bo_offset        = view->bo_offset;
    if (info != NULL) {
        info_out->dtype_matches_info = (view->dtype == info->dtype);
        info_out->fp32_boundary_quant =
            (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
             (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
              info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) ? true : false;
    }
    info_out->needs_quant = info_out->fp32_boundary_quant;
    info_out->packed4 =
        (view->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
         view->dtype == (uint8_t)LITENPU_DTYPE_UINT4) ? true : false;
    elem_bytes = sess_dtype_bytes(view->dtype);
    info_out->elem_bytes = elem_bytes;

    if (view->ndim == 0u || view->ndim > LITENPU_TENSOR_MAX_DIMS) {
        info_out->is_contiguous = false;
    } else {
        for (d = 0u; d < view->ndim; ++d) {
            if (view->shape[d] <= 0 || view->shape[d] > 0x7FFFFFFFLL) {
                shape_ok = false;
            } else if (shape_ok) {
                if (count > (0xFFFFFFFFFFFFFFFFULL / (uint64_t)view->shape[d])) {
                    shape_ok = false;
                } else {
                    count *= (uint64_t)view->shape[d];
                }
            }
            if (view->byte_strides[d] != 0) {
                all_zero_strides = false;
            }
        }
        if (shape_ok && count <= 0xFFFFFFFFULL) {
            info_out->elem_count = (uint32_t)count;
        }
        if (elem_bytes == 0u) {
            info_out->is_contiguous = (all_zero_strides && shape_ok);
        } else if (!shape_ok) {
            info_out->is_contiguous = false;
        } else if (all_zero_strides) {
            info_out->is_contiguous = true;
        } else {
            int64_t expected_stride = (int64_t)elem_bytes;
            contig = true;
            for (d = view->ndim; d > 0u; --d) {
                uint32_t ax = d - 1u;
                if (view->byte_strides[ax] < 0) {
                    contig = false;
                    break;
                }
                if (view->shape[ax] > 1 &&
                    view->byte_strides[ax] != expected_stride) {
                    contig = false;
                }
                if (contig && view->shape[ax] > 1) {
                    int64_t next_exp;
                    if (expected_stride > 0x7FFFFFFFFFFFFFFFLL / view->shape[ax]) {
                        contig = false;
                        break;
                    }
                    next_exp = expected_stride * view->shape[ax];
                    expected_stride = next_exp;
                }
            }
            info_out->is_contiguous = contig;
        }
    }
    if (info != NULL) {
        info_out->layout_xform = sess_detect_layout_xform(
            view, info, info_out->needs_quant);
    }
}

int litenpu_session_analyze_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    litenpu_session_view_info_t *analysis_out,
    const char                 **err_msg_out)
{
    bool is_contig = true;
    bool needs_quant = false;
    uint8_t layout_xform = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    uint32_t elem_count = 0u;
    uint32_t elem_bytes = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg = NULL;
    int rc;

    if (analysis_out != NULL) {
        litenpu_session_describe_io_view(info, view, analysis_out);
    }
    rc = sess_analyze_view(
        view, info, false, &is_contig, &needs_quant, &layout_xform,
        &elem_count, &elem_bytes, &view_span_bytes, &err_msg
    );
    if (err_msg_out != NULL) {
        *err_msg_out = err_msg;
    }
    if (rc == LITENPU_OK && analysis_out != NULL) {
        analysis_out->is_contiguous   = is_contig;
        analysis_out->needs_quant     = needs_quant;
        analysis_out->layout_xform    = layout_xform;
        analysis_out->elem_count      = elem_count;
        analysis_out->elem_bytes      = elem_bytes;
        analysis_out->view_span_bytes = view_span_bytes;
    }
    return rc;
}

int litenpu_session_validate_io_view(
    const litenpu_io_info_t     *info,
    const litenpu_tensor_view_t *view,
    const char                 **err_msg_out)
{
    bool is_contig = true;
    bool needs_quant = false;
    uint8_t layout_xform = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    uint32_t elem_count = 0u;
    uint32_t elem_bytes = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg = NULL;
    int rc;

    rc = sess_analyze_view(
        view, info, true, &is_contig, &needs_quant, &layout_xform,
        &elem_count, &elem_bytes, &view_span_bytes, &err_msg
    );
    if (err_msg_out != NULL) {
        *err_msg_out = err_msg;
    }
    return rc;
}

static bool sess_cache_key_matches(
    const sess_shape_cache_entry_t *e,
    uint8_t                         is_output,
    uint8_t                         io_idx,
    uint8_t                         layout_xform,
    const litenpu_io_info_t        *info,
    const litenpu_tensor_view_t    *view)
{
    uint32_t d;
    bool     want_native;

    want_native = (!is_output &&
                   sess_view_native_prepack_check(view, info, NULL) > 0)
                      ? true : false;
    if (!e->valid || e->is_output != is_output || e->io_idx != io_idx ||
        e->dtype != view->dtype || e->layout != view->layout || e->ndim != view->ndim ||
        e->layout_xform != layout_xform ||
        e->model_bytes != info->byte_size ||
        e->info_dtype != info->dtype || e->info_layout != info->layout ||
        e->prepack_kind != info->prepack_kind ||
        e->prepack_storage != want_native ||
        view->ndim > (uint32_t)LITENPU_TENSOR_MAX_DIMS) {
        return false;
    }
    for (d = 0u; d < view->ndim; ++d) {
        if (e->shape[d] != view->shape[d] || e->byte_strides[d] != view->byte_strides[d]) {
            return false;
        }
    }
    return true;
}

/*
 * Re-validate the dynamic view-binding fields (BO validity/alignment/size,
 * host pointer presence) against an analyzed geometry cache entry. Shape,
 * stride, dtype and layout metadata are immutable cache-key fields; pointer
 * and BO bindings may change on every public call and are always re-checked
 * here without re-running the full shape/stride analysis scan.
 */
static int sess_cached_view_binding_check(
    const litenpu_tensor_view_t    *view,
    const litenpu_io_info_t        *info,
    const sess_shape_cache_entry_t *e,
    const char                    **err_msg_out)
{
    bool packed4;

    if (view == NULL || info == NULL || e == NULL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "NULL tensor view or IO info";
        }
        return LITENPU_ERR_NULL_PTR;
    }
    if (view->layout > (uint8_t)LITENPU_IO_LAYOUT_LOGICAL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Unsupported tensor view layout";
        }
        return LITENPU_ERR_INVALID_ARG;
    }
    if (view->bo != NULL) {
        if (view->bo->in_use == 0u ||
            view->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Tensor view BO is invalid or ONCHIP";
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        if ((view->bo_offset & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Tensor view bo_offset must be 64-byte aligned";
            }
            return LITENPU_ERR_ALIGNMENT;
        }
    } else if (view->data == NULL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Tensor view data pointer is NULL";
        }
        return LITENPU_ERR_NULL_PTR;
    }

    packed4 = (sess_dtype_bytes(e->dtype) == 0u) &&
              (e->dtype == info->dtype);
    if (view->bo != NULL) {
        uint64_t bo_sz = litenpu_bo_size(view->bo);
        uint32_t native_storage = 0u;
        int      native = sess_view_native_prepack_check(view, info, &native_storage);
        if (native < 0) {
            if (err_msg_out != NULL) {
                *err_msg_out = "Native prepacked storage view requires contiguous byte_strides";
            }
            return LITENPU_ERR_INVALID_ARG;
        }
        if (packed4) {
            if (view->bo_offset > bo_sz ||
                (uint64_t)info->byte_size > (bo_sz - view->bo_offset)) {
                if (err_msg_out != NULL) {
                    *err_msg_out = "Tensor view bo_offset + byte_size exceeds BO size";
                }
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            uint64_t req_b = (uint64_t)info->byte_size;
            if (native > 0 && (uint64_t)native_storage > req_b) {
                req_b = (uint64_t)native_storage;
            }
            if (view->data == NULL && e->view_span_bytes > req_b) {
                req_b = e->view_span_bytes;
            }
            if (view->bo_offset > bo_sz ||
                (uint64_t)info->byte_size > (bo_sz - view->bo_offset) ||
                req_b > (bo_sz - view->bo_offset)) {
                if (err_msg_out != NULL) {
                    *err_msg_out = "Tensor view bo_offset + strided span exceeds BO size";
                }
                return LITENPU_ERR_BOUNDS;
            }
        }
    }
    if (!packed4 &&
        (!e->is_contiguous || e->needs_quant ||
         e->layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE ||
         litenpu_io_requires_prepack(info)) &&
        sess_view_host_ptr(view) == NULL) {
        if (err_msg_out != NULL) {
            *err_msg_out = "Staged/quantized/prepack tensor view requires host data pointer";
        }
        return LITENPU_ERR_NULL_PTR;
    }
    return LITENPU_OK;
}

static bool sess_staging_in_active_async(
    const litenpu_session_t *sess,
    const void              *ptr)
{
    uint32_t s;

    if (sess == NULL || sess->async_slots == NULL || ptr == NULL) {
        return false;
    }
    for (s = 0u; s < sess->async_slot_cap; ++s) {
        const sess_async_slot_t *as = &sess->async_slots[s];
        const sess_io_res_t     *lists[2];
        uint32_t                 cnts[2];
        uint32_t                 li;

        if (!as->in_use) {
            continue;
        }
        lists[0] = as->ins;
        cnts[0]  = as->num_in;
        lists[1] = as->outs;
        cnts[1]  = as->num_out;
        for (li = 0u; li < 2u; ++li) {
            uint32_t j;
            if (lists[li] == NULL) {
                continue;
            }
            for (j = 0u; j < cnts[li]; ++j) {
                if (lists[li][j].staging_host == ptr) {
                    return true;
                }
            }
        }
    }
    return false;
}

int sess_acquire_io_spec(
    litenpu_session_t           *sess,
    uint8_t                      is_output,
    uint8_t                      io_idx,
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         for_async_out,
    bool                         share_reusable_staging,
    bool                         skip_prepack_staging,
    size_t                      *static_bump_off_io,
    sess_io_res_t               *res_out)
{
    uint32_t i;
    int32_t  hit          = -1;
    int32_t  free_idx     = -1;
    int32_t  evict_idx    = -1;
    uint64_t lru_seq      = 0xFFFFFFFFFFFFFFFFULL;
    bool     is_contig    = true;
    bool     needs_quant  = false;
    uint8_t  layout_xform = (uint8_t)SESS_LAYOUT_XFORM_NONE;
    uint32_t elem_count   = 0u;
    uint32_t elem_bytes   = 0u;
    uint64_t view_span_bytes = 0ULL;
    const char *err_msg   = NULL;
    size_t   need_staging = 0u;
    sess_shape_cache_entry_t *e = NULL;
    bool     cached_hit   = false;
    int rc;

    litenpu_drv_memzero(res_out, sizeof(*res_out));
    res_out->view = *view;

    /*
     * Warm shape-cache fast path: look up the analyzed view descriptor before
     * running the full shape/stride analysis. Only dynamic binding fields are
     * re-validated on hit; geometry/dtype/layout/prepack-flag changes miss and
     * fall through to the full analyzer.
     */
    if (sess->cfg.enable_shape_cache && view != NULL && info != NULL &&
        view->layout <= (uint8_t)LITENPU_IO_LAYOUT_LOGICAL &&
        view->ndim <= (uint32_t)LITENPU_TENSOR_MAX_DIMS) {
        bool    probe_lookup = true;
        bool    probe_quant  = false;
        uint8_t probe_xform  = (uint8_t)SESS_LAYOUT_XFORM_NONE;

        if (view->dtype == info->dtype) {
            probe_quant = false;
        } else if (view->dtype == (uint8_t)LITENPU_DTYPE_FP32 &&
                   (info->dtype == (uint8_t)LITENPU_DTYPE_INT8 ||
                    info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)) {
            probe_quant = true;
        } else {
            probe_lookup = false;
        }
        if (probe_lookup) {
            if (sess_dtype_bytes(view->dtype) == 0u) {
                probe_xform = (uint8_t)SESS_LAYOUT_XFORM_NONE;
            } else {
                probe_xform = sess_detect_layout_xform(view, info, probe_quant);
            }
            for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
                const sess_shape_cache_entry_t *ce = &sess->shape_cache[i];
                if (sess_cache_key_matches(ce, is_output, io_idx, probe_xform,
                                           info, view)) {
                    hit = (int32_t)i;
                    break;
                }
            }
        }
        if (hit >= 0) {
            const sess_shape_cache_entry_t *ce = &sess->shape_cache[(uint32_t)hit];
            rc = sess_cached_view_binding_check(view, info, ce, &err_msg);
            if (rc != LITENPU_OK) {
                sess_set_error(sess, err_msg, rc);
                return rc;
            }
            e                = &sess->shape_cache[(uint32_t)hit];
            e->last_used_seq = ++sess->cache_use_seq;
            e->pin_count    += 1u;
            is_contig        = e->is_contiguous;
            needs_quant      = e->needs_quant;
            layout_xform     = e->layout_xform;
            elem_count       = e->elem_count;
            elem_bytes       = e->elem_bytes;
            view_span_bytes  = e->view_span_bytes;
            cached_hit       = true;
        }
    }

    if (!cached_hit) {
        rc = sess_analyze_view(
            view, info, false, &is_contig, &needs_quant, &layout_xform, &elem_count, &elem_bytes,
            &view_span_bytes, &err_msg
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, err_msg, rc);
            return rc;
        }

        if (sess->cfg.enable_shape_cache) {
            for (i = 0u; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
                const sess_shape_cache_entry_t *ce = &sess->shape_cache[i];
                if (sess_cache_key_matches(ce, is_output, io_idx, layout_xform,
                                           info, view)) {
                    hit = (int32_t)i;
                    break;
                }
                if (!ce->valid && free_idx < 0) {
                    free_idx = (int32_t)i;
                }
                if (ce->valid && ce->pin_count == 0u && ce->last_used_seq < lru_seq) {
                    lru_seq   = ce->last_used_seq;
                    evict_idx = (int32_t)i;
                }
            }
            if (hit >= 0) {
                e                = &sess->shape_cache[(uint32_t)hit];
                e->last_used_seq = ++sess->cache_use_seq;
                e->pin_count    += 1u;
            } else {
                int32_t use_slot = (free_idx >= 0) ? free_idx : evict_idx;
                if (use_slot >= 0) {
                    e = &sess->shape_cache[(uint32_t)use_slot];
                    if (e->valid) {
                        sess_clear_cache_entry(sess->dev, e);
                    }
                    litenpu_drv_memzero(e, sizeof(*e));
                    e->valid         = true;
                    e->is_output     = is_output;
                    e->io_idx        = io_idx;
                    e->dtype         = view->dtype;
                    e->layout        = view->layout;
                    e->layout_xform  = layout_xform;
                    e->info_dtype    = info->dtype;
                    e->info_layout   = info->layout;
                    e->prepack_kind  = info->prepack_kind;
                    e->prepack_storage =
                        (!is_output &&
                         sess_view_native_prepack_check(view, info, NULL) > 0)
                            ? true : false;
                    e->ndim          = view->ndim;
                    e->is_contiguous = is_contig;
                    e->needs_quant   = needs_quant;
                    e->elem_count    = elem_count;
                    e->elem_bytes    = elem_bytes;
                    e->model_bytes   = info->byte_size;
                    e->view_span_bytes = view_span_bytes;
                    e->pin_count     = 1u;
                    e->last_used_seq = ++sess->cache_use_seq;
                    for (i = 0u; i < view->ndim; ++i) {
                        e->shape[i]        = view->shape[i];
                        e->byte_strides[i] = view->byte_strides[i];
                    }
                }
            }
        }
    }

    res_out->is_contiguous  = is_contig;
    res_out->needs_quant    = needs_quant;
    res_out->layout_xform   = layout_xform;
    res_out->elem_count     = elem_count;
    res_out->elem_bytes     = elem_bytes;
    res_out->view_span_bytes = view_span_bytes;
    res_out->cache_entry = e;

    {
        bool prepack_req = false;
        bool native_prepack = false;
        uint32_t storage_b = info->byte_size;
        if (!is_output) {
            if (ltr_runner_input_prepack_meta(sess->runner, (uint32_t)io_idx,
                                              &prepack_req, &storage_b,
                                              NULL, NULL) != LITENPU_OK) {
                sess_release_io_res_list(sess->dev, res_out, 1u);
                sess_set_error(sess, "Invalid package input prepack metadata", LITENPU_ERR_BAD_ABI);
                return LITENPU_ERR_BAD_ABI;
            }
            if (prepack_req) {
                uint32_t native_storage = 0u;
                if (sess_view_native_prepack_check(view, info,
                                                   &native_storage) > 0 &&
                    native_storage == storage_b) {
                    native_prepack = true;
                }
            }
        }
    if (!(!is_output && skip_prepack_staging && prepack_req && !native_prepack) &&
        ((prepack_req && !native_prepack) || !is_contig || needs_quant ||
         layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE)) {
        if (prepack_req && !native_prepack) {
            need_staging = sess_align_up_size((size_t)storage_b, (size_t)LITENPU_ALIGN_BYTES);
        } else {
            /* Both input FP32->INT8/UINT8 quantization (`lp_layout_quantize_f32_strided`)
             * and output INT8/UINT8->FP32 dequantization (direct contiguous
             * `litenpu_cpu_dequantize_f32` or fused layout/strided
             * `lp_layout_dequantize_f32_strided`) stage only quantized bytes in
             * `staging_host`; no trailing FP32 temporary buffer is required. */
            need_staging = sess_align_up_size((size_t)info->byte_size, (size_t)LITENPU_ALIGN_BYTES);
        }
        if (need_staging > 0u) {
            if (e != NULL && e->staging_host != NULL && !e->staging_is_static &&
                (e->pin_count == 1u || share_reusable_staging)) {
                res_out->staging_host  = e->staging_host;
                res_out->staging_bytes = e->staging_bytes;
                res_out->staging_owned = false;
            } else if (sess->dev->hooks.host_alloc != NULL) {
                if (e != NULL && e->staging_host == NULL && !e->staging_is_static &&
                    (e->pin_count == 1u || share_reusable_staging)) {
                    void *buf = sess->dev->hooks.host_alloc(
                        sess->dev->hooks.user_ctx,
                        need_staging,
                        (size_t)LITENPU_ALIGN_BYTES
                    );
                    if (buf == NULL) {
                        sess_release_io_res_list(sess->dev, res_out, 1u);
                        sess_set_error(sess, "Failed to allocate aligned staging buffer",
                                       LITENPU_ERR_NO_MEM);
                        return LITENPU_ERR_NO_MEM;
                    }
                    e->staging_host        = buf;
                    e->staging_bytes       = need_staging;
                    e->staging_is_static   = false;
                    res_out->staging_host  = buf;
                    res_out->staging_bytes = need_staging;
                    res_out->staging_owned = false;
                } else {
                    bool staging_active = sess_staging_in_active_async(
                        sess, sess->reusable_staging);
                    bool reuse_busy = staging_active && !share_reusable_staging;
                    bool can_reuse = for_async_out && sess->reusable_staging != NULL &&
                                     sess->reusable_staging_bytes >= need_staging && !reuse_busy;
                    bool can_grow = for_async_out &&
                                    (sess->reusable_staging == NULL ||
                                     (!staging_active &&
                                      sess->reusable_staging_bytes < need_staging));
                    if (can_reuse) {
                        res_out->staging_host  = sess->reusable_staging;
                        res_out->staging_bytes = sess->reusable_staging_bytes;
                        res_out->staging_owned = false;
                        res_out->staging_reuse = true;
                    } else {
                        void *buf = sess->dev->hooks.host_alloc(
                            sess->dev->hooks.user_ctx,
                            need_staging,
                            (size_t)LITENPU_ALIGN_BYTES
                        );
                        if (buf == NULL) {
                            sess_release_io_res_list(sess->dev, res_out, 1u);
                            sess_set_error(sess, "Failed to allocate aligned staging buffer",
                                           LITENPU_ERR_NO_MEM);
                            return LITENPU_ERR_NO_MEM;
                        }
                        if (can_grow) {
                            if (sess->reusable_staging != NULL &&
                                sess->dev->hooks.host_free != NULL) {
                                sess->dev->hooks.host_free(
                                    sess->dev->hooks.user_ctx,
                                    sess->reusable_staging);
                            }
                            sess->reusable_staging       = buf;
                            sess->reusable_staging_bytes = need_staging;
                            res_out->staging_host  = buf;
                            res_out->staging_bytes = need_staging;
                            res_out->staging_owned = false;
                            res_out->staging_reuse = true;
                        } else {
                            res_out->staging_host  = buf;
                            res_out->staging_bytes = need_staging;
                            res_out->staging_owned = true;
                        }
                    }
                }
            } else {
                rc = sess_alloc_static_staging_slice_locked(
                    sess, static_bump_off_io, need_staging, &res_out->staging_host);
                if (rc != LITENPU_OK) {
                    sess_release_io_res_list(sess->dev, res_out, 1u);
                    sess_set_error(sess, "Staging buffer unavailable without host_alloc", rc);
                    return rc;
                }
                res_out->staging_bytes = need_staging;
                res_out->staging_owned = false;
            }
        }
    }
    }

    return LITENPU_OK;
}

/* v6 V6IoRecord Input Prepack with Fused Layout Transpose & FP32 Quantization ------------------ */

static int sess_prepack_input_view_meta(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    uint32_t                     rows,
    uint32_t                     ch,
    void                        *dst_void)
{
    const uint8_t *src_base = (const uint8_t *)sess_view_host_ptr(view);
    lp_prepack_view_t pv;
    uint64_t       need;
    int            rc;

    if (view == NULL || info == NULL || src_base == NULL || dst_void == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    need = (uint64_t)rows * (uint64_t)info->row_stride_bytes;
    if (need > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(&pv, sizeof(pv));
    pv.shape            = view->shape;
    pv.byte_strides     = view->byte_strides;
    pv.rows             = rows;
    pv.channels         = ch;
    pv.row_stride_bytes = info->row_stride_bytes;
    pv.src_elem_bytes   = sess_dtype_bytes(view->dtype);
    pv.ndim             = view->ndim;
    pv.prepack_kind     = info->prepack_kind;
    pv.dst_dtype        = info->dtype;
    pv.pad_value        = info->prepack_pad_value;
    pv.layout_xform     = layout_xform;
    pv.needs_quant      = needs_quant ? 1u : 0u;
    pv.is_contiguous    = is_contig ? 1u : 0u;
    pv.scale            = eff_scale;
    pv.zero_point       = eff_zp;
    rc = lp_layout_prepack_view_u8(&pv, src_base, (uint8_t *)dst_void, need);
    return rc;
}

int sess_prepack_input_view(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    bool                         is_contig,
    bool                         needs_quant,
    uint8_t                      layout_xform,
    float                        eff_scale,
    int32_t                      eff_zp,
    void                        *dst_void)
{
    uint32_t rows = 0u;
    uint32_t ch = litenpu_io_logical_channels(info);

    if (litenpu_io_logical_rows(info, &rows) != 0) {
        rows = 0u;
    }
    return sess_prepack_input_view_meta(view, info, is_contig, needs_quant,
                                        layout_xform, eff_scale, eff_zp,
                                        rows, ch, dst_void);
}

int sess_resolve_quant_params(
    const litenpu_tensor_view_t *view,
    const litenpu_io_info_t     *info,
    float                       *scale_out,
    int32_t                     *zp_out)
{
    if (view->scale > 0.0f) {
        *scale_out = view->scale;
        *zp_out    = view->zero_point;
    } else {
        *scale_out = info->scale;
        *zp_out    = (info->dtype == (uint8_t)LITENPU_DTYPE_UINT8)
                         ? (int32_t)((uint8_t)info->zp)
                         : (int32_t)info->zp;
    }
    if (!(*scale_out > 0.0f)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return LITENPU_OK;
}

int sess_import_or_reuse_ext_bo(
    litenpu_session_t *sess,
    sess_io_res_t     *io_res,
    litenpu_bo_partition_t part,
    const void        *host_ptr,
    litenpu_dev_addr_t phys_addr,
    uint32_t           byte_size,
    litenpu_bo_t     **bo_out)
{
    sess_shape_cache_entry_t *e = io_res->cache_entry;
    int rc;

    *bo_out = NULL;
    if (e != NULL) {
        if (e->ext_bo != NULL && e->ext_bo_phys == phys_addr && e->ext_bo_host == host_ptr) {
            io_res->ext_bo       = e->ext_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = e->ext_bo;
            return LITENPU_OK;
        }
        if (e->ext_bo == NULL || e->pin_count <= 1u) {
            if (e->ext_bo != NULL) {
                (void)litenpu_bo_free(sess->dev, e->ext_bo);
                e->ext_bo      = NULL;
                e->ext_bo_phys = LITENPU_DEV_ADDR_INVALID;
                e->ext_bo_host = NULL;
            }
            rc = litenpu_bo_import_external(
                sess->dev,
                part,
                phys_addr,
                (void *)(uintptr_t)host_ptr,
                (uint64_t)byte_size,
                &e->ext_bo
            );
            if (rc != LITENPU_OK) {
                return rc;
            }
            e->ext_bo_phys       = phys_addr;
            e->ext_bo_host       = (void *)(uintptr_t)host_ptr;
            io_res->ext_bo       = e->ext_bo;
            io_res->ext_bo_owned = false;
            *bo_out              = e->ext_bo;
            return LITENPU_OK;
        }
    }

    rc = litenpu_bo_import_external(
        sess->dev,
        part,
        phys_addr,
        (void *)(uintptr_t)host_ptr,
        (uint64_t)byte_size,
        &io_res->ext_bo
    );
    if (rc != LITENPU_OK) {
        return rc;
    }
    io_res->ext_bo_owned = true;
    *bo_out              = io_res->ext_bo;
    return LITENPU_OK;
}

bool sess_eval_direct_liveness(
    const litenpu_session_t           *sess,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    const sess_io_res_t               *io_res,
    bool                               require_ext_phys,
    bool                               allow_padded_canonicalize,
    litenpu_liveness_result_t         *lv_out)
{
    litenpu_liveness_result_t   local;
    litenpu_liveness_view_req_t req;

    if (lv_out == NULL) {
        lv_out = &local;
    }
    litenpu_drv_memzero(lv_out, sizeof(*lv_out));
    if (sess == NULL || sess->model == NULL || sess->runner == NULL ||
        view == NULL || info == NULL || io_res == NULL) {
        return false;
    }
    litenpu_drv_memzero(&req, sizeof(req));
    litenpu_session_describe_io_view(info, view, &req.view_info);
    req.has_view_info = true;
    req.view_info.is_contiguous = io_res->is_contiguous;
    req.view_info.needs_quant = io_res->needs_quant;
    req.view_info.layout_xform = io_res->layout_xform;
    req.require_ext_phys = require_ext_phys;
    req.allow_padded_canonicalize = allow_padded_canonicalize;
    req.required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
    return litenpu_runner_liveness_cached(sess->runner, is_output, io_idx,
                                          view, info, &req, lv_out);
}

bool sess_is_zero_copy_eligible(
    const litenpu_session_t           *sess,
    uint8_t                            is_output,
    uint32_t                           io_idx,
    const litenpu_tensor_view_t       *view,
    const litenpu_io_info_t           *info,
    bool                               is_contiguous,
    bool                               needs_quant,
    uint8_t                            layout_xform,
    litenpu_liveness_result_t         *lv_out)
{
    const litenpu_device_t *dev = (sess != NULL) ? sess->dev : NULL;
    sess_io_res_t           tmp;
    litenpu_liveness_result_t lv;

    if (dev == NULL || view == NULL || info == NULL) {
        return false;
    }
    if (litenpu_get_kernel_backend_ops(dev->ops) != NULL ||
        sess->core_caps.mem_is_device_local != 0u ||
        view->phys_addr == LITENPU_DEV_ADDR_INVALID ||
        (view->phys_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL ||
        !is_contiguous ||
        needs_quant ||
        layout_xform != (uint8_t)SESS_LAYOUT_XFORM_NONE ||
        view->dtype != info->dtype) {
        if (lv_out != NULL) {
            litenpu_drv_memzero(lv_out, sizeof(*lv_out));
        }
        return false;
    }
    litenpu_drv_memzero(&tmp, sizeof(tmp));
    tmp.is_contiguous = is_contiguous;
    tmp.needs_quant = needs_quant;
    tmp.layout_xform = layout_xform;
    if (!sess_eval_direct_liveness(sess, is_output, io_idx, view, info, &tmp,
                                   true, true, &lv)) {
        if (lv_out != NULL) {
            *lv_out = lv;
        }
        return false;
    }
    if (lv_out != NULL) {
        *lv_out = lv;
    }
    return true;
}

int sess_prepare_output_binding(
    litenpu_session_t     *sess,
    uint32_t               io_idx,
    litenpu_tensor_view_t *out_view,
    bool                   for_async_out,
    bool                   share_reusable_staging,
    size_t                *static_bump_off_io,
    litenpu_runner_out_t  *run_out_out,
    sess_io_res_t         *io_res)
{
    const litenpu_io_info_t *info;
    void *host_p;
    int rc;

    litenpu_drv_memzero(io_res, sizeof(*io_res));
    info = ltr_runner_output_info(sess->runner, io_idx);
    if (info == NULL) {
        rc = LITENPU_ERR_BOUNDS;
        sess_set_error(sess, "Failed to query runner output info", rc);
        return rc;
    }
    rc = sess_acquire_io_spec(
        sess, 1u, (uint8_t)io_idx, out_view, info, for_async_out,
        share_reusable_staging, false, static_bump_off_io, io_res);
    if (rc != LITENPU_OK) {
        return rc;
    }

    host_p = sess_view_host_ptr(out_view);
    if (out_view->bo != NULL && io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        litenpu_liveness_result_t lv;
        if (!sess_eval_direct_liveness(sess, 1u, io_idx, out_view, info, io_res,
                                       false, true, &lv)) {
            int lrc = litenpu_liveness_reason_rc(lv.reason_code);
            sess_set_error(sess, lv.reason != NULL ? lv.reason
                                                   : "Direct output BO rejected by liveness",
                           lrc != LITENPU_OK ? lrc : LITENPU_ERR_UNSUPPORTED_OP);
            return (lrc != LITENPU_OK) ? lrc : LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (out_view->bo_offset == 0ULL) {
            run_out_out->bo_opt = out_view->bo;
        } else {
            rc = litenpu_bo_subview(
                sess->dev,
                out_view->bo,
                out_view->bo_offset,
                (uint64_t)info->byte_size,
                &io_res->subview_bo
            );
            if (rc != LITENPU_OK) {
                sess_set_error(sess, "Failed to create output BO subview", rc);
                return rc;
            }
            io_res->subview_bo->reserved = (uint8_t)LITENPU_BO_TAG_SESSION_SUBVIEW;
            run_out_out->bo_opt = io_res->subview_bo;
        }
        run_out_out->data      = host_p;
        run_out_out->byte_size = info->byte_size;
        return LITENPU_OK;
    }

    if (out_view->bo == NULL &&
        sess_is_zero_copy_eligible(sess, 1u, io_idx, out_view, info,
                                   io_res->is_contiguous, io_res->needs_quant,
                                   io_res->layout_xform, NULL)) {
        litenpu_bo_t *ext_bo = NULL;
        rc = sess_import_or_reuse_ext_bo(
            sess,
            io_res,
            LITENPU_BO_OUTPUT,
            out_view->data,
            out_view->phys_addr,
            info->byte_size,
            &ext_bo
        );
        if (rc != LITENPU_OK) {
            sess_set_error(sess, "Zero-copy output BO import failed", rc);
            return rc;
        }
        run_out_out->data      = out_view->data;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = ext_bo;
        return LITENPU_OK;
    }

    if (io_res->is_contiguous && !io_res->needs_quant &&
        io_res->layout_xform == (uint8_t)SESS_LAYOUT_XFORM_NONE) {
        run_out_out->data      = host_p;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = NULL;
    } else {
        run_out_out->data      = io_res->staging_host;
        run_out_out->byte_size = info->byte_size;
        run_out_out->bo_opt    = NULL;
    }
    return LITENPU_OK;
}

/* Conservative Direct-View Memory Alias Check (moved to session_io boundary) ------------------- */

static bool sess_alias_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL || a > (0xFFFFFFFFFFFFFFFFULL - b)) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool sess_alias_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1)
{
    return a0 < b1 && b0 < a1;
}

bool litenpu_liveness_views_alias(
    const litenpu_tensor_view_t *a,
    uint32_t                     a_bytes,
    const litenpu_tensor_view_t *b,
    uint32_t                     b_bytes)
{
    uint64_t a_end;
    uint64_t b_end;

    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    if (a->bo != NULL && b->bo != NULL) {
        litenpu_bo_t *ar = (a->bo->is_subview != 0u && a->bo->parent != NULL)
            ? a->bo->parent : a->bo;
        litenpu_bo_t *br = (b->bo->is_subview != 0u && b->bo->parent != NULL)
            ? b->bo->parent : b->bo;
        if (ar != br) {
            return false;
        }
        if (!sess_alias_add_u64(a->bo->dev_addr, (uint64_t)a_bytes, &a_end) ||
            !sess_alias_add_u64(b->bo->dev_addr, (uint64_t)b_bytes, &b_end)) {
            return true;
        }
        return sess_alias_overlap(a->bo->dev_addr, a_end, b->bo->dev_addr, b_end);
    }
    if (a->bo == NULL && b->bo == NULL && a->data != NULL && b->data != NULL) {
        uintptr_t ah = (uintptr_t)a->data;
        uintptr_t bh = (uintptr_t)b->data;
        if (ah > bh) {
            uint64_t diff = (uint64_t)(ah - bh);
            uint64_t bu;
            if (diff >= (uint64_t)b_bytes) {
                return false;
            }
            bu = (uint64_t)bh;
            if (!sess_alias_add_u64(bu, (uint64_t)b_bytes, &b_end)) {
                return true;
            }
            return (uint64_t)ah < b_end;
        }
        if (bh > ah) {
            uint64_t diff = (uint64_t)(bh - ah);
            uint64_t au;
            if (diff >= (uint64_t)a_bytes) {
                return false;
            }
            au = (uint64_t)ah;
            if (!sess_alias_add_u64(au, (uint64_t)a_bytes, &a_end)) {
                return true;
            }
            return (uint64_t)bh < a_end;
        }
        return true;
    }
    if (a->phys_addr != LITENPU_DEV_ADDR_INVALID &&
        b->phys_addr != LITENPU_DEV_ADDR_INVALID) {
        if (!sess_alias_add_u64(a->phys_addr, (uint64_t)a_bytes, &a_end) ||
            !sess_alias_add_u64(b->phys_addr, (uint64_t)b_bytes, &b_end)) {
            return true;
        }
        return sess_alias_overlap(a->phys_addr, a_end, b->phys_addr, b_end);
    }
    return false;
}
