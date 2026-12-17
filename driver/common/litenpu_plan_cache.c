/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Immutable per-model decoded v6 plan cache and shared full-validation helpers.
 * Built once at model load (host-hook allocation or static model-cache pool
 * slot), attached to the model's immutable `lp_loaded_package_t`, and read-only
 * for all contexts/runners sharing that model.
 *
 * Freestanding C99: no allocation, no POSIX/libc I/O, no mutable global state
 * (test-only counters are compiled out unless explicitly enabled), and no
 * 64-bit `/` or `%` operations.
 */

#include "litenpu_runtime.h"
#include "litenpu_plan_cache.h"
#include "litenpu_cpu_step.h"

#ifdef LITENPU_TEST_PLAN_CACHE_COUNTERS
uint32_t litenpu_test_plan_wire_unpack_step_calls = 0u;
uint32_t litenpu_test_plan_wire_unpack_access_calls = 0u;
uint32_t litenpu_test_plan_decode_constants_calls = 0u;
uint32_t litenpu_test_plan_decode_op_record_calls = 0u;
uint32_t litenpu_test_plan_inspect_plan_calls = 0u;
#endif

/* Deterministic Operation-Count Helpers -------------------------------------------------------- */

#define PC_KERNEL_PACK_MASK  0x0Fu
#define PC_KERNEL_EXT_ADD    0x10u
#define PC_KERNEL_KH_SHIFT   12u
#define PC_KERNEL_KW_SHIFT   8u
#define PC_KERNEL_SH_SHIFT   4u
#define PC_KERNEL_EXT_KH_BIT 0x80u
#define PC_KERNEL_EXT_KW_BIT 0x40u
#define PC_KERNEL_EXT_SH_BIT 0x20u
#define PC_KERNEL_EXT_SW_BIT 0x10u

static void pc_unpack_kernel(
    const lp_op_record_t *rec,
    uint32_t             *kh_out,
    uint32_t             *kw_out,
    uint32_t             *sh_out,
    uint32_t             *sw_out)
{
    uint16_t kp = rec->kernel_packed;
    int      ext5 = (rec->op_type == (uint8_t)LITENPU_OP_CONV2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                     rec->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D);
    uint8_t  r1 = ext5 ? rec->param1 : 0u;
    uint32_t kh = (uint32_t)((kp >> PC_KERNEL_KH_SHIFT) & PC_KERNEL_PACK_MASK) |
                  (((r1 & PC_KERNEL_EXT_KH_BIT) != 0u) ? PC_KERNEL_EXT_ADD : 0u);
    uint32_t kw = (uint32_t)((kp >> PC_KERNEL_KW_SHIFT) & PC_KERNEL_PACK_MASK) |
                  (((r1 & PC_KERNEL_EXT_KW_BIT) != 0u) ? PC_KERNEL_EXT_ADD : 0u);
    uint32_t sh = (uint32_t)((kp >> PC_KERNEL_SH_SHIFT) & PC_KERNEL_PACK_MASK) |
                  (((r1 & PC_KERNEL_EXT_SH_BIT) != 0u) ? PC_KERNEL_EXT_ADD : 0u);
    uint32_t sw = (uint32_t)(kp & PC_KERNEL_PACK_MASK) |
                  (((r1 & PC_KERNEL_EXT_SW_BIT) != 0u) ? PC_KERNEL_EXT_ADD : 0u);

    *kh_out = (kh == 0u) ? 1u : kh;
    *kw_out = (kw == 0u) ? 1u : kw;
    *sh_out = (sh == 0u) ? 1u : sh;
    *sw_out = (sw == 0u) ? 1u : sw;
}

void litenpu_plan_accum_ops(
    const lp_op_record_t *rec,
    uint64_t             *logical_ops,
    uint64_t             *padded_ops)
{
    uint64_t m  = (uint64_t)rec->out_h * (uint64_t)rec->out_w;
    uint64_t n  = (uint64_t)rec->out_c;
    uint64_t mp = (rec->m_padded != 0u) ? (uint64_t)rec->m_padded : m;
    uint64_t np = (rec->n_padded != 0u) ? (uint64_t)rec->n_padded : n;
    uint64_t kp = (rec->k_padded != 0u) ? (uint64_t)rec->k_padded : (uint64_t)rec->in_c;
    uint64_t ml = (m != 0ULL) ? m : 1ULL;
    uint64_t nl = (n != 0ULL) ? n : 1ULL;

    switch (rec->op_type) {
    case LITENPU_OP_GEMM: {
        uint64_t k = (rec->in_c != 0u) ? (uint64_t)rec->in_c : 1ULL;
        *logical_ops += 2ULL * ml * nl * k;
        *padded_ops  += 2ULL * mp * np * kp;
        break;
    }
    case LITENPU_OP_CONV2D: {
        uint32_t kh = 1u, kw = 1u, sh = 1u, sw = 1u;
        uint32_t groups = (uint32_t)rec->param3 | ((uint32_t)rec->param4 << 8);
        uint32_t in_c_g;
        uint64_t k;
        if (groups == 0u) {
            groups = 1u;
        }
        pc_unpack_kernel(rec, &kh, &kw, &sh, &sw);
        (void)sh;
        (void)sw;
        in_c_g = (uint32_t)rec->in_c / groups;
        if (in_c_g == 0u) {
            in_c_g = 1u;
        }
        k = (uint64_t)kh * (uint64_t)kw * (uint64_t)in_c_g;
        *logical_ops += 2ULL * ml * nl * k;
        *padded_ops  += 2ULL * mp * np * kp;
        break;
    }
    case LITENPU_OP_DEPTHWISE_CONV2D: {
        uint32_t kh = 1u, kw = 1u, sh = 1u, sw = 1u;
        uint64_t k;
        pc_unpack_kernel(rec, &kh, &kw, &sh, &sw);
        (void)sh;
        (void)sw;
        k = (uint64_t)kh * (uint64_t)kw;
        *logical_ops += 2ULL * ml * nl * k;
        *padded_ops  += 2ULL * mp * np * k;
        break;
    }
    case LITENPU_OP_BATCHED_MATMUL: {
        uint64_t k = (rec->in_c != 0u) ? (uint64_t)rec->in_c : 1ULL;
        *logical_ops += 2ULL * ml * nl * k;
        *padded_ops  += 2ULL * mp * np * kp;
        break;
    }
    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX: {
        uint64_t mult = (rec->op_type == (uint8_t)LITENPU_OP_LAYERNORM) ? 4ULL : 3ULL;
        uint64_t ops  = mult * ml * nl;
        *logical_ops += ops;
        *padded_ops  += ops;
        break;
    }
    case LITENPU_OP_TRANSPOSE_2D: {
        uint64_t rows = (uint64_t)rec->in_h * (uint64_t)rec->in_w;
        uint64_t cols = (rec->in_c != 0u) ? (uint64_t)rec->in_c : 1ULL;
        uint64_t ops  = ((rows != 0ULL) ? rows : 1ULL) * cols;
        *logical_ops += ops;
        *padded_ops  += ops;
        break;
    }
    case LITENPU_OP_NOP:
        break;
    default: {
        uint64_t ops = ml * nl;
        *logical_ops += ops;
        *padded_ops  += ops;
        break;
    }
    }
}

int litenpu_exec_hw_prepass_needed(
    const lp_op_record_t *rec,
    bool                 *needed_out)
{
    bool im2col;

    if (rec == NULL || needed_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *needed_out = false;
    im2col = ((rec->layer_flags &
               (uint16_t)LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u);
    if (!im2col) {
        return LITENPU_OK;
    }
    if (rec->op_type != (uint8_t)LITENPU_OP_CONV2D &&
        rec->op_type != (uint8_t)LITENPU_OP_GEMM) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if ((rec->layer_flags &
         (uint16_t)LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *needed_out = true;
    return LITENPU_OK;
}

/* Step Validation & Decode ---------------------------------------------------------------------- */

int litenpu_plan_validate_step_impl(
    const lp_loaded_package_t   *loaded,
    uint32_t                     step_index,
    const lp_step_t             *step,
    uint32_t                     templates_len,
    const lp_constants_header_t *hdr,
    lp_op_record_t              *op_record_out,
    bool                        *have_op_record_out)
{
    int rc;

    if (loaded == NULL || step == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (have_op_record_out != NULL) {
        *have_op_record_out = false;
    }
    if (step->kind > (uint8_t)LP_STEP_SYNC_RANGE) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->engine_id > (uint8_t)LP_ENGINE_SYNC) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->payload_kind > (uint8_t)LP_PAYLOAD_GEMM) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->tile_loop.pipe_depth > 0u) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (step->kind != (uint8_t)LP_STEP_COMPUTE_HW &&
        (step->tile_loop.tile_count != 0u ||
         step->tile_loop.stage_count != 0u ||
         step->tile_loop.pipe_depth != 0u)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
        uint64_t tend;
        if (step->template_size == 0u ||
            (step->template_size % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u ||
            (step->template_offset % (uint32_t)LP_HW_TILE_DESC_BYTES) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        tend = (uint64_t)step->template_offset + (uint64_t)step->template_size;
        if (tend > (uint64_t)templates_len) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if ((step->tile_loop.tile_count != 0u ||
             step->tile_loop.stage_count != 0u ||
             step->tile_loop.pipe_depth != 0u)) {
            if ((uint64_t)step->tile_loop.tile_count *
                    (uint64_t)LP_HW_TILE_DESC_BYTES !=
                (uint64_t)step->template_size) {
                return LITENPU_ERR_BAD_PLAN;
            }
            if (step->tile_loop.stage_count == 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        if (op_record_out != NULL) {
            if (hdr != NULL) {
                rc = lp_decode_step_op_record_hdr(loaded, hdr, step_index,
                                                  op_record_out);
            } else {
                rc = lp_decode_step_op_record(loaded, step_index,
                                              op_record_out);
            }
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if (step->payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
            lp_gemm_params_t gp;
            rc = lp_decode_step_gemm_params(loaded, step_index, &gp);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else if (step->payload_kind != (uint8_t)LP_PAYLOAD_NONE) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (have_op_record_out != NULL) {
            *have_op_record_out = true;
        }
        return LITENPU_OK;
    }
    if (step->template_size != 0u || step->template_offset != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->payload_kind != (uint8_t)LP_PAYLOAD_NONE) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (step->kind == (uint8_t)LP_STEP_SYNC_RANGE) {
        /* Serial barrier: HW segments are already waited/synced in declared order. */
        return LITENPU_OK;
    }
    if (step->kind == (uint8_t)LP_STEP_COMPACT_ROWS) {
        /* Frozen v6 compiler never emits COMPACT_ROWS; no frozen transform payload exists. */
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (op_record_out != NULL) {
        if (hdr != NULL) {
            rc = lp_decode_step_op_record_hdr(loaded, hdr, step_index,
                                              op_record_out);
        } else {
            rc = lp_decode_step_op_record(loaded, step_index, op_record_out);
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (have_op_record_out != NULL) {
        *have_op_record_out = true;
    }
    return LITENPU_OK;
}

/* Cache Fill & Allocation ----------------------------------------------------------------------- */

static void pc_free_block(litenpu_rt_model_t *rt, void *mem, int32_t pool_slot,
                          bool heap_allocated)
{
    litenpu_device_t *dev;

    if (mem == NULL) {
        return;
    }
    dev = (rt != NULL) ? rt->dev : NULL;
    if (heap_allocated) {
        if (dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, mem);
        }
    } else if (pool_slot >= 0 && dev != NULL) {
        litenpu_pool_release(dev->pool, LITENPU_POOL_MODEL_PLAN_CACHE, pool_slot);
    }
}

static int pc_fill_cache(litenpu_rt_model_t *rt, litenpu_plan_cache_t *cache)
{
    const lp_loaded_package_t *loaded = &rt->loaded;
    uint32_t                   templates_len;
    uint32_t                   hw_layers = 0u;
    uint32_t                   cpu_layers = 0u;
    uint32_t                   layout_layers = 0u;
    uint32_t                   segments = 0u;
    bool                       in_seg = false;
    bool                       has_prepass = false;
    uint32_t                   cur_end = 0u;
    uint32_t                   first_off = 0u;
    uint32_t                   first_len = 0u;
    uint64_t                   logical_ops = 0ULL;
    uint64_t                   padded_ops = 0ULL;
    uint32_t                   i;
    int                        rc;

    templates_len = loaded->templates_bytes;
    if (templates_len > 0u && loaded->templates_raw == NULL) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    rc = lp_decode_constants_for_package(loaded, &cache->constants_header);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (cache->step_count != loaded->step_count ||
        cache->access_count != loaded->access_count) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (i = 0u; i < cache->access_count; ++i) {
        rc = lp_load_read_access(loaded, i, &cache->accesses[i]);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0u; i < cache->step_count; ++i) {
        const lp_step_t *step = &cache->steps[i];
        lp_op_record_t  *oprec = &cache->op_records[i];
        bool             have_op = false;

        rc = lp_load_read_step(loaded, i, &cache->steps[i]);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = litenpu_plan_validate_step_impl(loaded, i, step, templates_len,
                                             &cache->constants_header,
                                             oprec, &have_op);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (have_op) {
            litenpu_plan_accum_ops(oprec, &logical_ops, &padded_ops);
        }
        if (step->kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            uint32_t seg_end = step->template_offset + step->template_size;
            bool     needs_prepass = false;
            if (!have_op) {
                return LITENPU_ERR_BAD_PLAN;
            }
            rc = litenpu_exec_hw_prepass_needed(oprec, &needs_prepass);
            if (rc != LITENPU_OK) {
                return rc;
            }
            if (needs_prepass) {
                has_prepass = true;
            }
            ++hw_layers;
            if (!in_seg) {
                ++segments;
                in_seg = true;
                cur_end = seg_end;
                if (segments == 1u) {
                    first_off = step->template_offset;
                    first_len = step->template_size;
                }
            } else if (step->template_offset == cur_end) {
                cur_end = seg_end;
                if (segments == 1u) {
                    first_len += step->template_size;
                }
            } else {
                ++segments;
                cur_end = seg_end;
            }
        } else {
            if (step->kind == (uint8_t)LP_STEP_COMPUTE_CPU) {
                ++cpu_layers;
            } else {
                ++layout_layers;
            }
            in_seg = false;
        }
    }

    cache->plan_info.total_layers        = loaded->step_count;
    cache->plan_info.hw_layers           = hw_layers;
    cache->plan_info.cpu_fallback_layers = cpu_layers;
    cache->plan_info.layout_layers       = layout_layers;
    cache->plan_info.hw_segments         = segments;
    cache->plan_info.logical_ops         = logical_ops;
    cache->plan_info.padded_ops          = padded_ops;
    cache->plan_info.pure_hw_single_seg  =
        (hw_layers > 0u && cpu_layers == 0u && layout_layers == 0u &&
         segments == 1u && !has_prepass);
    cache->plan_info.first_segment_offset_bytes = first_off;
    cache->plan_info.first_segment_bytes        = first_len;
    cache->flags = 0u;
    for (i = 0u; i < loaded->reloc_count; ++i) {
        lp_reloc_t rel;
        litenpu_drv_memzero(&rel, sizeof(rel));
        rc = lp_load_read_reloc(loaded, i, &rel);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (rel.width == (uint8_t)LP_RELOC_WIDTH_64) {
            cache->flags |= LITENPU_PLAN_CACHE_FLAG_WIDTH64_RELOC;
            break;
        }
    }
    return LITENPU_OK;
}

int litenpu_plan_cache_attach(litenpu_rt_model_t *rt)
{
    const lp_loaded_package_t *loaded;
    litenpu_device_t          *dev;
    uint64_t                   steps_off;
    uint64_t                   access_off;
    uint64_t                   oprec_off;
    uint64_t                   bytes64;
    size_t                     bytes;
    void                      *mem = NULL;
    int32_t                    pool_slot = -1;
    bool                       heap_allocated = false;
    litenpu_plan_cache_t      *cache;
    int                        rc;

    if (rt == NULL || rt->dev == NULL || rt->loaded.pkg == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    loaded = &rt->loaded;
    dev = rt->dev;
    if (loaded->plan_cache != NULL) {
        return LITENPU_OK;
    }
    if (loaded->step_count > (uint32_t)LP_MAX_STEPS ||
        loaded->access_count > 0x00100000u) {
        return LITENPU_ERR_BOUNDS;
    }
    bytes64 = (uint64_t)sizeof(litenpu_plan_cache_t);
    steps_off = (bytes64 + 7ULL) & ~7ULL;
    bytes64 = steps_off + (uint64_t)loaded->step_count * (uint64_t)sizeof(lp_step_t);
    access_off = (bytes64 + 7ULL) & ~7ULL;
    bytes64 = access_off + (uint64_t)loaded->access_count * (uint64_t)sizeof(lp_access_t);
    oprec_off = (bytes64 + 7ULL) & ~7ULL;
    bytes64 = oprec_off + (uint64_t)loaded->step_count * (uint64_t)sizeof(lp_op_record_t);
    if (bytes64 > (uint64_t)0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ < 8)
    if (bytes64 > (uint64_t)(~(size_t)0)) {
        return LITENPU_ERR_BOUNDS;
    }
#endif
    bytes = (size_t)bytes64;

    if (dev->hooks.host_alloc != NULL && dev->hooks.host_free != NULL) {
        mem = dev->hooks.host_alloc(dev->hooks.user_ctx, bytes, 64u);
        if (mem == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        heap_allocated = true;
    } else if (dev->pool != NULL) {
        rc = litenpu_pool_claim(dev->pool, LITENPU_POOL_MODEL_PLAN_CACHE,
                                bytes, &mem, &pool_slot);
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    litenpu_drv_memzero(mem, bytes);
    cache = (litenpu_plan_cache_t *)mem;
    cache->step_count   = loaded->step_count;
    cache->access_count = loaded->access_count;
    cache->cache_bytes  = (uint32_t)bytes64;
    cache->steps        = (lp_step_t *)((uint8_t *)mem + (size_t)steps_off);
    cache->accesses     = (lp_access_t *)((uint8_t *)mem + (size_t)access_off);
    cache->op_records   = (lp_op_record_t *)((uint8_t *)mem + (size_t)oprec_off);

    rc = pc_fill_cache(rt, cache);
    if (rc != LITENPU_OK) {
        pc_free_block(rt, mem, pool_slot, heap_allocated);
        return rc;
    }
    rt->loaded.plan_cache = cache;
    rt->plan_cache_pool_slot = pool_slot;
    rt->plan_cache_heap_allocated = heap_allocated;
    return LITENPU_OK;
}

void litenpu_plan_cache_release(litenpu_rt_model_t *rt)
{
    litenpu_plan_cache_t *cache;
    litenpu_device_t     *dev;

    if (rt == NULL) {
        return;
    }
    cache = (litenpu_plan_cache_t *)rt->loaded.plan_cache;
    if (cache == NULL) {
        rt->plan_cache_pool_slot = -1;
        rt->plan_cache_heap_allocated = false;
        return;
    }
    dev = rt->dev;
    if (rt->plan_cache_heap_allocated) {
        if (dev != NULL && dev->hooks.host_free != NULL) {
            dev->hooks.host_free(dev->hooks.user_ctx, cache);
        }
    } else if (rt->plan_cache_pool_slot >= 0 && dev != NULL) {
        litenpu_pool_release(dev->pool, LITENPU_POOL_MODEL_PLAN_CACHE,
                             rt->plan_cache_pool_slot);
    }
    rt->loaded.plan_cache = NULL;
    rt->plan_cache_pool_slot = -1;
    rt->plan_cache_heap_allocated = false;
}
