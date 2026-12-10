/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Cross-platform pure freestanding C99 demo workload & 0-ULP verification suite.
 * Zero libc headers (`<stdio.h>`, `<stdlib.h>`, `<string.h>`) and zero dynamic heap.
 */

#include "litexnn_demo_suite.h"

/* Compile-Time Constants & Static Scratch Descriptors (Zero `malloc`) -------------------------- */

#define DEMO_MAX_DESCS          256u
#define DEMO_MAX_RELOCS         64u
#define DEMO_MAX_PARALLEL_JOBS  (LITEXNN_MAX_CORES * 2u)
#define DEMO_WAIT_TIMEOUT_MS    5000u

#define DEMO_MLP_M              19u
#define DEMO_MLP_K1             48u
#define DEMO_MLP_N1             32u
#define DEMO_MLP_N2             16u

#define DEMO_MC_M               17u
#define DEMO_MC_K               32u
#define DEMO_MC_N               24u

#define DEMO_CNN_H              8u
#define DEMO_CNN_W              8u
#define DEMO_CNN_MAX_C          64u
#define DEMO_CNN_POOL_H         4u
#define DEMO_CNN_POOL_W         4u

#define DEMO_VIT_VOCAB          32u
#define DEMO_VIT_HEADS          4u
#define DEMO_VIT_KV_REPEAT      2u
#define DEMO_VIT_KV_HEADS       (DEMO_VIT_HEADS / DEMO_VIT_KV_REPEAT)
#define DEMO_VIT_SEQ            8u
#define DEMO_VIT_ROWS           (DEMO_VIT_HEADS * DEMO_VIT_SEQ)
#define DEMO_VIT_MAX_D          64u

/* Static `.bss` storage so stack frames stay small on bare-metal RV32 targets. */
static litexnn_hw_tile_desc_t g_demo_descs[DEMO_MAX_DESCS];
static litexnn_graph_reloc_t  g_demo_relocs[DEMO_MAX_RELOCS];

/* CPU golden scratch buffers (bounded by max supported tile/DMA alignment <= 64B). */
static int8_t g_cpu_buf_a[DEMO_VIT_ROWS * DEMO_VIT_MAX_D];
static int8_t g_cpu_buf_b[DEMO_VIT_ROWS * DEMO_VIT_MAX_D];
static int8_t g_cpu_buf_c[DEMO_VIT_ROWS * DEMO_VIT_MAX_D];
static int8_t g_cpu_buf_d[DEMO_CNN_H * DEMO_CNN_W * DEMO_CNN_MAX_C];
static int8_t g_cpu_buf_e[DEMO_CNN_H * DEMO_CNN_W * DEMO_CNN_MAX_C];

static int8_t g_raw_w1[DEMO_CNN_MAX_C * 9u * DEMO_CNN_MAX_C];
static int8_t g_raw_w2[DEMO_CNN_MAX_C * 9u];
static int8_t g_raw_w3[DEMO_CNN_MAX_C * DEMO_CNN_MAX_C];

/* Freestanding Memory, Math, PRNG & Formatting Helpers ----------------------------------------- */

static void demo_zero_bytes(void *dst, size_t bytes)
{
    volatile uint8_t *p = (volatile uint8_t *)dst;
    size_t i;
    for (i = 0u; i < bytes; ++i) {
        p[i] = 0u;
    }
}

static uint32_t demo_max_u32(uint32_t a, uint32_t b)
{
    return (a >= b) ? a : b;
}

static uint32_t demo_align_up_u32(uint32_t val, uint32_t align)
{
    if (align <= 1u) {
        return val;
    }
    return ((val + align - 1u) / align) * align;
}

static uint32_t demo_xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    if (x == 0u) {
        x = 0x6D2B79F5u;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int8_t demo_rand_i8(uint32_t *rng, int32_t bound_abs)
{
    uint32_t r = demo_xorshift32(rng);
    int32_t span = (2 * bound_abs) + 1;
    int32_t v = (int32_t)(r % (uint32_t)span) - bound_abs;
    return (int8_t)v;
}

static void demo_fill_i8_matrix(
    int8_t   *buf,
    uint32_t  rows,
    uint32_t  cols,
    uint32_t  row_stride,
    int32_t   bound_abs,
    uint32_t *rng)
{
    uint32_t r;
    uint32_t c;
    for (r = 0u; r < rows; ++r) {
        for (c = 0u; c < cols; ++c) {
            buf[r * row_stride + c] = demo_rand_i8(rng, bound_abs);
        }
        for (c = cols; c < row_stride; ++c) {
            buf[r * row_stride + c] = 0;
        }
    }
}

typedef struct {
    char   buf[256];
    size_t len;
} demo_strbuf_t;

static void sb_init(demo_strbuf_t *sb)
{
    sb->len = 0u;
    sb->buf[0] = '\0';
}

static void sb_putc(demo_strbuf_t *sb, char ch)
{
    if (sb->len + 1u < sizeof(sb->buf)) {
        sb->buf[sb->len++] = ch;
        sb->buf[sb->len] = '\0';
    }
}

static void sb_puts(demo_strbuf_t *sb, const char *s)
{
    if (s == NULL) {
        return;
    }
    while (*s != '\0' && sb->len + 1u < sizeof(sb->buf)) {
        sb->buf[sb->len++] = *s++;
    }
    sb->buf[sb->len] = '\0';
}

static void sb_put_u64(demo_strbuf_t *sb, uint64_t val)
{
    char tmp[24];
    size_t n = 0u;
    if (val == 0ULL) {
        sb_putc(sb, '0');
        return;
    }
    while (val > 0ULL && n < sizeof(tmp)) {
        tmp[n++] = (char)('0' + (val % 10ULL));
        val /= 10ULL;
    }
    while (n > 0u) {
        sb_putc(sb, tmp[--n]);
    }
}

static void sb_put_i64(demo_strbuf_t *sb, int64_t val)
{
    uint64_t mag;
    if (val < 0) {
        sb_putc(sb, '-');
        mag = (uint64_t)(-(val + 1)) + 1ULL;
    } else {
        mag = (uint64_t)val;
    }
    sb_put_u64(sb, mag);
}

static void sb_put_hex32(demo_strbuf_t *sb, uint32_t val)
{
    static const char hex[] = "0123456789ABCDEF";
    int shift;
    sb_puts(sb, "0x");
    for (shift = 28; shift >= 0; shift -= 4) {
        sb_putc(sb, hex[(val >> (unsigned)shift) & 0xFu]);
    }
}

static void demo_emit_log(
    litexnn_demo_log_fn log_fn,
    void               *log_ctx,
    const demo_strbuf_t *sb)
{
    if (log_fn != NULL) {
        log_fn(log_ctx, sb->buf);
    }
}

static void demo_log_rc(
    litexnn_demo_log_fn log_fn,
    void               *log_ctx,
    const char         *tag,
    int                 rc)
{
    demo_strbuf_t sb;
    sb_init(&sb);
    sb_puts(&sb, "[DEMO] ");
    sb_puts(&sb, tag);
    sb_puts(&sb, " rc=");
    sb_put_i64(&sb, (int64_t)rc);
    demo_emit_log(log_fn, log_ctx, &sb);
}

static void demo_normalize_caps(litexnn_core_caps_t *caps)
{
    if (caps->tile_m == 0u) {
        caps->tile_m = 16u;
    }
    if (caps->tile_n == 0u) {
        caps->tile_n = 16u;
    }
    if (caps->tile_k == 0u) {
        caps->tile_k = 16u;
    }
    if (caps->dma_bytes == 0u) {
        caps->dma_bytes = 16u;
    }
}

static int demo_verify_i8_0ulp(
    const int8_t           *hw,
    const int8_t           *ref,
    uint32_t                rows,
    uint32_t                cols,
    uint32_t                row_stride,
    litexnn_demo_summary_t *summary,
    uint32_t               *max_diff_out,
    uint32_t               *mismatch_count_out)
{
    uint32_t r;
    uint32_t c;
    uint32_t max_d = 0u;
    uint32_t mismatches = 0u;

    for (r = 0u; r < rows; ++r) {
        for (c = 0u; c < cols; ++c) {
            int32_t a = (int32_t)hw[r * row_stride + c];
            int32_t b = (int32_t)ref[r * row_stride + c];
            uint32_t d = (a >= b) ? (uint32_t)(a - b) : (uint32_t)(b - a);
            if (d > max_d) {
                max_d = d;
            }
            if (d != 0u) {
                ++mismatches;
            }
            summary->checked_bytes += 1ULL;
        }
    }

    if (max_d > summary->max_ulp_diff) {
        summary->max_ulp_diff = max_d;
    }
    if (max_diff_out != NULL) {
        *max_diff_out = max_d;
    }
    if (mismatch_count_out != NULL) {
        *mismatch_count_out = mismatches;
    }
    return (mismatches == 0u) ? LITEXNN_OK : LITEXNN_ERR_IO;
}

static void demo_fill_epi_arrays(
    uint32_t  n_channels,
    float     real_mult,
    int32_t   bias_range,
    int32_t  *bias_out,
    int32_t  *mult_out,
    uint8_t  *rshift_out,
    int8_t   *w_zp_out,
    uint32_t *rng)
{
    uint32_t i;
    int32_t m = 0;
    uint8_t s = 0u;

    for (i = 0u; i < n_channels; ++i) {
        float ch_mult = real_mult * (1.0f + 0.01f * (float)(i & 7u));
        (void)litexnn_quantize_multiplier_f32(ch_mult, &m, &s);
        bias_out[i]   = (bias_range > 0) ? (int32_t)demo_rand_i8(rng, 100) * (bias_range / 100 + 1) : 0;
        mult_out[i]   = m;
        rshift_out[i] = s;
        w_zp_out[i]   = 0;
    }
}

static void demo_init_cpu_op(litexnn_cpu_op_desc_t *op, const litexnn_core_caps_t *caps)
{
    demo_zero_bytes(op, sizeof(*op));
    op->caps       = caps;
    op->batch      = 1u;
    op->in1_dtype  = LITEXNN_DTYPE_INT8;
    op->in2_dtype  = LITEXNN_DTYPE_INT8;
    op->w_dtype    = LITEXNN_DTYPE_INT8;
    op->out_dtype  = LITEXNN_DTYPE_INT8;
    op->clamp_min  = -128;
    op->clamp_max  = 127;
}

/* Workload 1: `mlp_gemm_chain` (CORE_BASE + optional SpaceID=7 On-Chip BRAM) -------------------- */

static int demo_run_mlp_gemm_chain(
    litexnn_device_t          *dev,
    const litexnn_core_caps_t *caps,
    litexnn_demo_log_fn        log_fn,
    void                      *log_ctx,
    litexnn_demo_summary_t    *summary)
{
    int rc = LITEXNN_OK;
    uint32_t rng = 0x13572468u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t in_stride  = demo_align_up_u32(DEMO_MLP_K1, align_k);
    uint32_t mid_stride = demo_align_up_u32(DEMO_MLP_N1, demo_max_u32(align_k, align_n));
    uint32_t out_stride = demo_align_up_u32(DEMO_MLP_N2, align_n);

    uint64_t in_bytes   = LITEXNN_PAD64((uint64_t)DEMO_MLP_M * in_stride);
    uint64_t mid_bytes  = LITEXNN_PAD64((uint64_t)DEMO_MLP_M * mid_stride);
    uint64_t out_bytes  = LITEXNN_PAD64((uint64_t)DEMO_MLP_M * out_stride);
    uint64_t w1_bytes   = LITEXNN_PAD64(litexnn_packed_weights_i8_bytes(caps, DEMO_MLP_N1, DEMO_MLP_K1));
    uint64_t w2_bytes   = LITEXNN_PAD64(litexnn_packed_weights_i8_bytes(caps, DEMO_MLP_N2, DEMO_MLP_N1));
    uint64_t e1_bytes   = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, DEMO_MLP_N1, true));
    uint64_t e2_bytes   = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, DEMO_MLP_N2, true));

    bool use_onchip = (caps->onchip_bytes >= 4096ULL) && (mid_bytes <= caps->onchip_bytes);

    litexnn_bo_t *bo_in = NULL;
    litexnn_bo_t *bo_mid = NULL;
    litexnn_bo_t *bo_out = NULL;
    litexnn_bo_t *bo_w_root = NULL;
    litexnn_bo_t *bo_w1 = NULL;
    litexnn_bo_t *bo_w2 = NULL;
    litexnn_bo_t *bo_e_root = NULL;
    litexnn_bo_t *bo_e1 = NULL;
    litexnn_bo_t *bo_e2 = NULL;

    int32_t bias[DEMO_MLP_N1];
    int32_t mult[DEMO_MLP_N1];
    uint8_t rshift[DEMO_MLP_N1];
    int8_t  w_zp[DEMO_MLP_N1];

    litexnn_cmd_graph_t graph;
    litexnn_cmd_builder_t builder;
    litexnn_gemm_params_t g1;
    litexnn_gemm_params_t g2;
    litexnn_binding_table_t bt;
    litexnn_submit_opts_t opts;
    litexnn_fence_t fence;
    litexnn_cpu_op_desc_t cpu_op;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;

    if (use_onchip) {
        (void)litexnn_onchip_reset(dev, 0u);
        if (litexnn_onchip_avail_bytes(dev, 0u) < mid_bytes) {
            use_onchip = false;
        }
    }

    rc = litexnn_bo_alloc(dev, LITEXNN_BO_INPUT, in_bytes, &bo_in);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_OUTPUT, out_bytes, &bo_out);
    }
    if (rc == LITEXNN_OK) {
        if (use_onchip) {
            rc = litexnn_onchip_alloc(dev, 0u, mid_bytes, &bo_mid);
        } else {
            rc = litexnn_bo_alloc(dev, LITEXNN_BO_ARENA, mid_bytes, &bo_mid);
        }
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_WEIGHTS, w1_bytes + w2_bytes, &bo_w_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_w_root, 0ULL, w1_bytes, &bo_w1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_w_root, w1_bytes, w2_bytes, &bo_w2);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_AUX_KV, e1_bytes + e2_bytes, &bo_e_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, 0ULL, e1_bytes, &bo_e1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, e1_bytes, e2_bytes, &bo_e2);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litexnn_bo_host_ptr(bo_in), (size_t)in_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_out), (size_t)out_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_w_root), (size_t)(w1_bytes + w2_bytes));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_e_root), (size_t)(e1_bytes + e2_bytes));

    demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_in), DEMO_MLP_M, DEMO_MLP_K1, in_stride, 32, &rng);

    demo_fill_i8_matrix(g_raw_w1, DEMO_MLP_N1, DEMO_MLP_K1, DEMO_MLP_K1, 32, &rng);
    rc = litexnn_pack_weights_i8(caps, g_raw_w1, DEMO_MLP_N1, DEMO_MLP_K1,
                                 litexnn_bo_host_ptr(bo_w1), w1_bytes, NULL);
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack w1 failed", rc);
        goto cleanup;
    }

    demo_fill_i8_matrix(g_raw_w3, DEMO_MLP_N2, DEMO_MLP_N1, DEMO_MLP_N1, 32, &rng);
    rc = litexnn_pack_weights_i8(caps, g_raw_w3, DEMO_MLP_N2, DEMO_MLP_N1,
                                 litexnn_bo_host_ptr(bo_w2), w2_bytes, NULL);
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack w2 failed", rc);
        goto cleanup;
    }

    demo_fill_epi_arrays(DEMO_MLP_N1, 0.02f, 400, bias, mult, rshift, w_zp, &rng);
    rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, DEMO_MLP_N1, true,
                               litexnn_bo_host_ptr(bo_e1), e1_bytes);
    if (rc == LITEXNN_OK) {
        demo_fill_epi_arrays(DEMO_MLP_N2, 0.025f, 300, bias, mult, rshift, w_zp, &rng);
        rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, DEMO_MLP_N2, true,
                                   litexnn_bo_host_ptr(bo_e2), e2_bytes);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack epi failed", rc);
        goto cleanup;
    }

    rc = litexnn_bo_sync(dev, bo_in, LITEXNN_SYNC_TO_DEV);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_w_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_e_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain sync_to_dev failed", rc);
        goto cleanup;
    }

    rc = litexnn_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
    if (rc == LITEXNN_OK) {
        rc = litexnn_cmd_builder_init_graph(&builder, caps, &graph);
    }
    if (rc != LITEXNN_OK) {
        goto cleanup;
    }

    demo_zero_bytes(&g1, sizeof(g1));
    g1.input          = litexnn_ptr_bo(bo_in, 0ULL);
    g1.weights        = litexnn_ptr_bo(bo_w1, 0ULL);
    g1.epilogue       = litexnn_ptr_bo(bo_e1, 0ULL);
    g1.output         = litexnn_ptr_bo(bo_mid, 0ULL);
    g1.lut            = litexnn_ptr_null();
    g1.m              = DEMO_MLP_M;
    g1.n              = DEMO_MLP_N1;
    g1.k              = DEMO_MLP_K1;
    g1.in_row_stride  = in_stride;
    g1.out_row_stride = mid_stride;
    g1.in_dtype       = LITEXNN_DTYPE_INT8;
    g1.w_dtype        = LITEXNN_DTYPE_INT8;
    g1.out_dtype      = LITEXNN_DTYPE_INT8;
    g1.clamp_min      = -128;
    g1.clamp_max      = 127;
    g1.per_channel    = true;

    demo_zero_bytes(&g2, sizeof(g2));
    g2.input          = litexnn_ptr_bo(bo_mid, 0ULL);
    g2.weights        = litexnn_ptr_bo(bo_w2, 0ULL);
    g2.epilogue       = litexnn_ptr_bo(bo_e2, 0ULL);
    g2.output         = litexnn_ptr_bo(bo_out, 0ULL);
    g2.lut            = litexnn_ptr_null();
    g2.m              = DEMO_MLP_M;
    g2.n              = DEMO_MLP_N2;
    g2.k              = DEMO_MLP_N1;
    g2.in_row_stride  = mid_stride;
    g2.out_row_stride = out_stride;
    g2.in_dtype       = LITEXNN_DTYPE_INT8;
    g2.w_dtype        = LITEXNN_DTYPE_INT8;
    g2.out_dtype      = LITEXNN_DTYPE_INT8;
    g2.clamp_min      = -128;
    g2.clamp_max      = 127;
    g2.per_channel    = true;

    rc = litexnn_emit_gemm(&builder, &g1);
    if (rc == LITEXNN_OK) {
        rc = litexnn_emit_gemm(&builder, &g2);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain build failed", rc);
        goto cleanup;
    }

    litexnn_binding_init(&bt);
    (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_INPUT, bo_in);
    (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_OUTPUT, bo_out);
    (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_WEIGHTS, bo_w_root);
    (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_AUX_KV, bo_e_root);
    if (!use_onchip) {
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_ARENA, bo_mid);
    }

    litexnn_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fence);
    if (rc == LITEXNN_OK) {
        summary->total_jobs_submitted += 1ULL;
        rc = litexnn_wait(dev, fence, DEMO_WAIT_TIMEOUT_MS);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_out, LITEXNN_SYNC_FROM_DEV);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain exec failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(g_cpu_buf_a, (size_t)mid_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)out_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITEXNN_OP_GEMM;
    cpu_op.in1            = litexnn_bo_host_ptr(bo_in);
    cpu_op.weights        = litexnn_bo_host_ptr(bo_w1);
    cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e1);
    cpu_op.out            = g_cpu_buf_a;
    cpu_op.in_h           = DEMO_MLP_M;
    cpu_op.in_w           = 1u;
    cpu_op.in_c           = DEMO_MLP_K1;
    cpu_op.out_h          = DEMO_MLP_M;
    cpu_op.out_w          = 1u;
    cpu_op.out_c          = DEMO_MLP_N1;
    cpu_op.in1_row_stride = in_stride;
    cpu_op.out_row_stride = mid_stride;
    cpu_op.weights_packed = true;
    cpu_op.per_channel    = true;
    rc = litexnn_cpu_exec_op(&cpu_op);
    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_GEMM;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.weights        = litexnn_bo_host_ptr(bo_w2);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e2);
        cpu_op.out            = g_cpu_buf_b;
        cpu_op.in_h           = DEMO_MLP_M;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = DEMO_MLP_N1;
        cpu_op.out_h          = DEMO_MLP_M;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = DEMO_MLP_N2;
        cpu_op.in1_row_stride = mid_stride;
        cpu_op.out_row_stride = out_stride;
        cpu_op.weights_packed = true;
        cpu_op.per_channel    = true;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }
    if (rc == LITEXNN_OK) {
        rc = demo_verify_i8_0ulp((const int8_t *)litexnn_bo_host_ptr(bo_out), g_cpu_buf_b,
                                 DEMO_MLP_M, DEMO_MLP_N2, out_stride, summary, &max_diff, &mismatches);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=mlp_gemm_chain status=");
        sb_puts(&sb, (rc == LITEXNN_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " mid_space=");
        sb_puts(&sb, use_onchip ? "ONCHIP(7)" : "ARENA(2)");
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)graph.num_descs);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

cleanup:
    (void)litexnn_bo_free(dev, bo_e2);
    (void)litexnn_bo_free(dev, bo_e1);
    (void)litexnn_bo_free(dev, bo_e_root);
    (void)litexnn_bo_free(dev, bo_w2);
    (void)litexnn_bo_free(dev, bo_w1);
    (void)litexnn_bo_free(dev, bo_w_root);
    (void)litexnn_bo_free(dev, bo_mid);
    if (use_onchip) {
        (void)litexnn_onchip_reset(dev, 0u);
    }
    (void)litexnn_bo_free(dev, bo_out);
    (void)litexnn_bo_free(dev, bo_in);
    return rc;
}

/* Workload 2: `multicore_parallel_dispatch` (CORE_BASE + OP_SET_BASE + Load Balancing) ------- */

static int demo_run_multicore_parallel_dispatch(
    litexnn_device_t          *dev,
    const litexnn_core_caps_t *caps,
    uint32_t                   num_cores,
    litexnn_demo_log_fn        log_fn,
    void                      *log_ctx,
    litexnn_demo_summary_t    *summary)
{
    int rc = LITEXNN_OK;
    uint32_t rng = 0x2468ACE1u;
    uint32_t k_jobs = (num_cores >= 2u) ? (num_cores * 2u) : 2u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t in_stride  = demo_align_up_u32(DEMO_MC_K, align_k);
    uint32_t out_stride = demo_align_up_u32(DEMO_MC_N, align_n);
    uint64_t in_bytes   = LITEXNN_PAD64((uint64_t)DEMO_MC_M * in_stride);
    uint64_t out_bytes  = LITEXNN_PAD64((uint64_t)DEMO_MC_M * out_stride);
    uint64_t w_bytes    = LITEXNN_PAD64(litexnn_packed_weights_i8_bytes(caps, DEMO_MC_N, DEMO_MC_K));
    uint64_t e_bytes    = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, DEMO_MC_N, true));

    litexnn_bo_t *bo_w = NULL;
    litexnn_bo_t *bo_e = NULL;
    litexnn_bo_t *bo_in[DEMO_MAX_PARALLEL_JOBS];
    litexnn_bo_t *bo_out[DEMO_MAX_PARALLEL_JOBS];
    litexnn_fence_t fences[DEMO_MAX_PARALLEL_JOBS];

    int32_t bias[DEMO_MC_N];
    int32_t mult[DEMO_MC_N];
    uint8_t rshift[DEMO_MC_N];
    int8_t  w_zp[DEMO_MC_N];

    litexnn_cmd_graph_t graph;
    litexnn_cmd_builder_t builder;
    litexnn_gemm_params_t gp;
    litexnn_sched_stats_t stats_before;
    litexnn_sched_stats_t stats_after;
    uint32_t j;
    uint32_t c;
    uint32_t max_diff_all = 0u;
    uint32_t total_mismatches = 0u;
    bool balanced_ok = true;

    if (k_jobs > DEMO_MAX_PARALLEL_JOBS) {
        k_jobs = DEMO_MAX_PARALLEL_JOBS;
    }
    for (j = 0u; j < DEMO_MAX_PARALLEL_JOBS; ++j) {
        bo_in[j]  = NULL;
        bo_out[j] = NULL;
        demo_zero_bytes(&fences[j], sizeof(fences[j]));
    }

    rc = litexnn_bo_alloc(dev, LITEXNN_BO_WEIGHTS, w_bytes, &bo_w);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_AUX_KV, e_bytes, &bo_e);
    }
    for (j = 0u; j < k_jobs && rc == LITEXNN_OK; ++j) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_INPUT, in_bytes, &bo_in[j]);
        if (rc == LITEXNN_OK) {
            rc = litexnn_bo_alloc(dev, LITEXNN_BO_OUTPUT, out_bytes, &bo_out[j]);
        }
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litexnn_bo_host_ptr(bo_w), (size_t)w_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_e), (size_t)e_bytes);

    demo_fill_i8_matrix(g_raw_w1, DEMO_MC_N, DEMO_MC_K, DEMO_MC_K, 32, &rng);
    rc = litexnn_pack_weights_i8(caps, g_raw_w1, DEMO_MC_N, DEMO_MC_K,
                                 litexnn_bo_host_ptr(bo_w), w_bytes, NULL);
    if (rc == LITEXNN_OK) {
        demo_fill_epi_arrays(DEMO_MC_N, 0.025f, 350, bias, mult, rshift, w_zp, &rng);
        rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, DEMO_MC_N, true,
                                   litexnn_bo_host_ptr(bo_e), e_bytes);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_w, LITEXNN_SYNC_TO_DEV);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_e, LITEXNN_SYNC_TO_DEV);
    }
    for (j = 0u; j < k_jobs && rc == LITEXNN_OK; ++j) {
        demo_zero_bytes(litexnn_bo_host_ptr(bo_in[j]), (size_t)in_bytes);
        demo_zero_bytes(litexnn_bo_host_ptr(bo_out[j]), (size_t)out_bytes);
        demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_in[j]), DEMO_MC_M, DEMO_MC_K, in_stride, 32, &rng);
        rc = litexnn_bo_sync(dev, bo_in[j], LITEXNN_SYNC_TO_DEV);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore setup failed", rc);
        goto cleanup;
    }

    /* Record ONE position-independent graph; each job rebinds SPACE_INPUT/SPACE_OUTPUT via OP_SET_BASE. */
    rc = litexnn_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
    if (rc == LITEXNN_OK) {
        rc = litexnn_cmd_builder_init_graph(&builder, caps, &graph);
    }
    if (rc != LITEXNN_OK) {
        goto cleanup;
    }

    demo_zero_bytes(&gp, sizeof(gp));
    gp.input          = litexnn_ptr_ref((uint8_t)LITEXNN_SPACE_INPUT, 0ULL);
    gp.weights        = litexnn_ptr_bo(bo_w, 0ULL);
    gp.epilogue       = litexnn_ptr_bo(bo_e, 0ULL);
    gp.output         = litexnn_ptr_ref((uint8_t)LITEXNN_SPACE_OUTPUT, 0ULL);
    gp.lut            = litexnn_ptr_null();
    gp.m              = DEMO_MC_M;
    gp.n              = DEMO_MC_N;
    gp.k              = DEMO_MC_K;
    gp.in_row_stride  = in_stride;
    gp.out_row_stride = out_stride;
    gp.in_dtype       = LITEXNN_DTYPE_INT8;
    gp.w_dtype        = LITEXNN_DTYPE_INT8;
    gp.out_dtype      = LITEXNN_DTYPE_INT8;
    gp.clamp_min      = -128;
    gp.clamp_max      = 127;
    gp.per_channel    = true;

    rc = litexnn_emit_gemm(&builder, &gp);
    if (rc == LITEXNN_OK) {
        rc = litexnn_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore build failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(&stats_before, sizeof(stats_before));
    demo_zero_bytes(&stats_after, sizeof(stats_after));
    (void)litexnn_get_sched_stats(dev, &stats_before);

    /* Submit all K jobs concurrently BEFORE waiting on any fence. */
    for (j = 0u; j < k_jobs; ++j) {
        litexnn_binding_table_t bt;
        litexnn_submit_opts_t opts;
        litexnn_binding_init(&bt);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_WEIGHTS, bo_w);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_AUX_KV, bo_e);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_INPUT, bo_in[j]);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_OUTPUT, bo_out[j]);
        litexnn_submit_opts_init_default(&opts);
        opts.preferred_core = LITEXNN_CORE_ANY;

        rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fences[j]);
        if (rc != LITEXNN_OK) {
            demo_log_rc(log_fn, log_ctx, "multicore submit failed", rc);
            break;
        }
        summary->total_jobs_submitted += 1ULL;
    }

    /* Wait for all K fences and verify each output 0-ULP vs CPU golden. */
    for (j = 0u; j < k_jobs && rc == LITEXNN_OK; ++j) {
        rc = litexnn_wait(dev, fences[j], DEMO_WAIT_TIMEOUT_MS);
        if (rc == LITEXNN_OK) {
            rc = litexnn_bo_sync(dev, bo_out[j], LITEXNN_SYNC_FROM_DEV);
        }
        if (rc == LITEXNN_OK) {
            litexnn_cpu_op_desc_t cpu_op;
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;

            demo_zero_bytes(g_cpu_buf_a, (size_t)out_bytes);
            demo_init_cpu_op(&cpu_op, caps);
            cpu_op.op_type        = LITEXNN_OP_GEMM;
            cpu_op.in1            = litexnn_bo_host_ptr(bo_in[j]);
            cpu_op.weights        = litexnn_bo_host_ptr(bo_w);
            cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e);
            cpu_op.out            = g_cpu_buf_a;
            cpu_op.in_h           = DEMO_MC_M;
            cpu_op.in_w           = 1u;
            cpu_op.in_c           = DEMO_MC_K;
            cpu_op.out_h          = DEMO_MC_M;
            cpu_op.out_w          = 1u;
            cpu_op.out_c          = DEMO_MC_N;
            cpu_op.in1_row_stride = in_stride;
            cpu_op.out_row_stride = out_stride;
            cpu_op.weights_packed = true;
            cpu_op.per_channel    = true;
            rc = litexnn_cpu_exec_op(&cpu_op);
            if (rc == LITEXNN_OK) {
                (void)demo_verify_i8_0ulp((const int8_t *)litexnn_bo_host_ptr(bo_out[j]), g_cpu_buf_a,
                                          DEMO_MC_M, DEMO_MC_N, out_stride, summary, &job_diff, &job_mis);
                if (job_diff > max_diff_all) {
                    max_diff_all = job_diff;
                }
                total_mismatches += job_mis;
            }
        }
    }

    (void)litexnn_get_sched_stats(dev, &stats_after);
    if (num_cores >= 2u) {
        for (c = 0u; c < num_cores && c < LITEXNN_MAX_CORES; ++c) {
            uint64_t delta = stats_after.cores[c].completed_jobs - stats_before.cores[c].completed_jobs;
            if (delta == 0ULL) {
                balanced_ok = false;
            }
        }
    }

    if (rc == LITEXNN_OK && (total_mismatches != 0u || !balanced_ok)) {
        rc = LITEXNN_ERR_IO;
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=multicore_parallel_dispatch status=");
        sb_puts(&sb, (rc == LITEXNN_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " jobs=");
        sb_put_u64(&sb, (uint64_t)k_jobs);
        sb_puts(&sb, " cores=");
        sb_put_u64(&sb, (uint64_t)num_cores);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff_all);
        sb_puts(&sb, " core_jobs=[");
        for (c = 0u; c < num_cores && c < LITEXNN_MAX_CORES; ++c) {
            uint64_t delta = stats_after.cores[c].completed_jobs - stats_before.cores[c].completed_jobs;
            if (c > 0u) {
                sb_putc(&sb, ',');
            }
            sb_put_u64(&sb, delta);
        }
        sb_putc(&sb, ']');
        demo_emit_log(log_fn, log_ctx, &sb);
    }

cleanup:
    for (j = 0u; j < k_jobs; ++j) {
        (void)litexnn_bo_free(dev, bo_out[j]);
        (void)litexnn_bo_free(dev, bo_in[j]);
    }
    (void)litexnn_bo_free(dev, bo_e);
    (void)litexnn_bo_free(dev, bo_w);
    return rc;
}

/* Workload 3: `cnn_resnet_mobilenet_block` (SPATIAL2D | POINTWISE) ----------------------------- */

static int demo_run_cnn_block(
    litexnn_device_t          *dev,
    const litexnn_core_caps_t *caps,
    litexnn_demo_log_fn        log_fn,
    void                      *log_ctx,
    litexnn_demo_summary_t    *summary,
    bool                      *hw_executed_out)
{
    int rc = LITEXNN_OK;
    const uint32_t req_feat = LITEXNN_FEAT_SPATIAL2D | LITEXNN_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    uint32_t rng = 0x369CF147u;

    uint32_t c_align = demo_max_u32(demo_max_u32(caps->tile_k, caps->tile_n), caps->dma_bytes);
    uint32_t channels = demo_align_up_u32(16u, c_align);
    if (channels > DEMO_CNN_MAX_C) {
        channels = DEMO_CNN_MAX_C;
    }

    uint64_t act_bytes  = LITEXNN_PAD64((uint64_t)DEMO_CNN_H * DEMO_CNN_W * channels);
    uint64_t pool_bytes = LITEXNN_PAD64((uint64_t)DEMO_CNN_POOL_H * DEMO_CNN_POOL_W * channels);
    uint64_t w1_bytes   = LITEXNN_PAD64(litexnn_packed_weights_i8_bytes(caps, channels, 9u * channels));
    uint64_t w2_bytes   = LITEXNN_PAD64(litexnn_packed_dwconv_weights_bytes(caps, channels, 3u, 3u));
    uint64_t w3_bytes   = LITEXNN_PAD64(litexnn_packed_weights_i8_bytes(caps, channels, channels));
    uint64_t e_ch_bytes = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, channels, true));
    uint64_t e_add_bytes = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, 2u, true));
    uint64_t e_avg_bytes = LITEXNN_PAD64(litexnn_packed_epilogue_bytes(caps, 1u, false));

    litexnn_bo_t *bo_in = NULL;
    litexnn_bo_t *bo_out = NULL;
    litexnn_bo_t *bo_arena = NULL;
    litexnn_bo_t *bo_t1 = NULL;
    litexnn_bo_t *bo_t2 = NULL;
    litexnn_bo_t *bo_t3 = NULL;
    litexnn_bo_t *bo_w_root = NULL;
    litexnn_bo_t *bo_w1 = NULL;
    litexnn_bo_t *bo_w2 = NULL;
    litexnn_bo_t *bo_w3 = NULL;
    litexnn_bo_t *bo_e_root = NULL;
    litexnn_bo_t *bo_e1 = NULL;
    litexnn_bo_t *bo_e2 = NULL;
    litexnn_bo_t *bo_e3 = NULL;
    litexnn_bo_t *bo_e_add = NULL;
    litexnn_bo_t *bo_e_avg = NULL;

    int32_t bias[DEMO_CNN_MAX_C];
    int32_t mult[DEMO_CNN_MAX_C];
    uint8_t rshift[DEMO_CNN_MAX_C];
    int8_t  w_zp[DEMO_CNN_MAX_C];

    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    litexnn_cpu_op_desc_t cpu_op;

    *hw_executed_out = hw_supported;

    rc = litexnn_bo_alloc(dev, LITEXNN_BO_INPUT, act_bytes, &bo_in);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_OUTPUT, pool_bytes, &bo_out);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_ARENA, act_bytes * 3ULL, &bo_arena);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, 0ULL, act_bytes, &bo_t1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, act_bytes, act_bytes, &bo_t2);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, act_bytes * 2ULL, act_bytes, &bo_t3);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_WEIGHTS, w1_bytes + w2_bytes + w3_bytes, &bo_w_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_w_root, 0ULL, w1_bytes, &bo_w1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_w_root, w1_bytes, w2_bytes, &bo_w2);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_w_root, w1_bytes + w2_bytes, w3_bytes, &bo_w3);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_AUX_KV,
                              (e_ch_bytes * 3ULL) + e_add_bytes + e_avg_bytes, &bo_e_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, 0ULL, e_ch_bytes, &bo_e1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, e_ch_bytes, e_ch_bytes, &bo_e2);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, e_ch_bytes * 2ULL, e_ch_bytes, &bo_e3);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, e_ch_bytes * 3ULL, e_add_bytes, &bo_e_add);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, (e_ch_bytes * 3ULL) + e_add_bytes, e_avg_bytes, &bo_e_avg);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litexnn_bo_host_ptr(bo_in), (size_t)act_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_out), (size_t)pool_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_arena), (size_t)(act_bytes * 3ULL));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_w_root), (size_t)(w1_bytes + w2_bytes + w3_bytes));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_e_root), (size_t)((e_ch_bytes * 3ULL) + e_add_bytes + e_avg_bytes));

    demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_in), DEMO_CNN_H * DEMO_CNN_W, channels, channels, 32, &rng);
    demo_fill_i8_matrix(g_raw_w1, channels, 9u * channels, 9u * channels, 24, &rng);
    demo_fill_i8_matrix(g_raw_w2, channels, 9u, 9u, 24, &rng);
    demo_fill_i8_matrix(g_raw_w3, channels, channels, channels, 24, &rng);

    rc = litexnn_pack_weights_i8(caps, g_raw_w1, channels, 9u * channels,
                                 litexnn_bo_host_ptr(bo_w1), w1_bytes, NULL);
    if (rc == LITEXNN_OK) {
        rc = litexnn_pack_dwconv_weights_i8(caps, g_raw_w2, channels, 3u, 3u, 0,
                                            litexnn_bo_host_ptr(bo_w2), w2_bytes);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_pack_weights_i8(caps, g_raw_w3, channels, channels,
                                     litexnn_bo_host_ptr(bo_w3), w3_bytes, NULL);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block pack weights failed", rc);
        goto cleanup;
    }

    demo_fill_epi_arrays(channels, 0.01f, 200, bias, mult, rshift, w_zp, &rng);
    rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, channels, true,
                               litexnn_bo_host_ptr(bo_e1), e_ch_bytes);
    if (rc == LITEXNN_OK) {
        demo_fill_epi_arrays(channels, 0.04f, 200, bias, mult, rshift, w_zp, &rng);
        rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, channels, true,
                                   litexnn_bo_host_ptr(bo_e2), e_ch_bytes);
    }
    if (rc == LITEXNN_OK) {
        demo_fill_epi_arrays(channels, 0.02f, 200, bias, mult, rshift, w_zp, &rng);
        rc = litexnn_pack_epilogue(caps, bias, mult, rshift, w_zp, channels, true,
                                   litexnn_bo_host_ptr(bo_e3), e_ch_bytes);
    }
    if (rc == LITEXNN_OK) {
        int32_t add_b[2] = {0, 0};
        int32_t add_m[2];
        uint8_t add_s[2];
        int8_t  add_z[2] = {0, 0};
        (void)litexnn_quantize_multiplier_f32(0.5f, &add_m[0], &add_s[0]);
        add_m[1] = add_m[0];
        add_s[1] = add_s[0];
        rc = litexnn_pack_epilogue(caps, add_b, add_m, add_s, add_z, 2u, true,
                                   litexnn_bo_host_ptr(bo_e_add), e_add_bytes);
    }
    if (rc == LITEXNN_OK) {
        int32_t avg_b = 0;
        int32_t avg_m = 0;
        uint8_t avg_s = 0u;
        int8_t  avg_z = 0;
        (void)litexnn_quantize_multiplier_f32(0.25f, &avg_m, &avg_s);
        rc = litexnn_pack_epilogue(caps, &avg_b, &avg_m, &avg_s, &avg_z, 1u, false,
                                   litexnn_bo_host_ptr(bo_e_avg), e_avg_bytes);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block pack epilogue failed", rc);
        goto cleanup;
    }

    /* Compute CPU golden reference chain across all 5 stages. */
    demo_zero_bytes(g_cpu_buf_d, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_e, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_a, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_c, (size_t)pool_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITEXNN_OP_CONV2D;
    cpu_op.in1            = litexnn_bo_host_ptr(bo_in);
    cpu_op.weights        = litexnn_bo_host_ptr(bo_w1);
    cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e1);
    cpu_op.out            = g_cpu_buf_d;
    cpu_op.in_h           = DEMO_CNN_H;
    cpu_op.in_w           = DEMO_CNN_W;
    cpu_op.in_c           = channels;
    cpu_op.out_h          = DEMO_CNN_H;
    cpu_op.out_w          = DEMO_CNN_W;
    cpu_op.out_c          = channels;
    cpu_op.in1_row_stride = channels;
    cpu_op.out_row_stride = channels;
    cpu_op.kh             = 3u;
    cpu_op.kw             = 3u;
    cpu_op.stride_h       = 1u;
    cpu_op.stride_w       = 1u;
    cpu_op.dilation_h     = 1u;
    cpu_op.dilation_w     = 1u;
    cpu_op.pad_top        = 1u;
    cpu_op.pad_left       = 1u;
    cpu_op.pad_bottom     = 1u;
    cpu_op.pad_right      = 1u;
    cpu_op.weights_packed = true;
    cpu_op.per_channel    = true;
    rc = litexnn_cpu_exec_op(&cpu_op);

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_DEPTHWISE_CONV2D;
        cpu_op.in1            = g_cpu_buf_d;
        cpu_op.weights        = litexnn_bo_host_ptr(bo_w2);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e2);
        cpu_op.out            = g_cpu_buf_e;
        cpu_op.in_h           = DEMO_CNN_H;
        cpu_op.in_w           = DEMO_CNN_W;
        cpu_op.in_c           = channels;
        cpu_op.out_h          = DEMO_CNN_H;
        cpu_op.out_w          = DEMO_CNN_W;
        cpu_op.out_c          = channels;
        cpu_op.in1_row_stride = channels;
        cpu_op.out_row_stride = channels;
        cpu_op.kh             = 3u;
        cpu_op.kw             = 3u;
        cpu_op.stride_h       = 1u;
        cpu_op.stride_w       = 1u;
        cpu_op.dilation_h     = 1u;
        cpu_op.dilation_w     = 1u;
        cpu_op.pad_top        = 1u;
        cpu_op.pad_left       = 1u;
        cpu_op.pad_bottom     = 1u;
        cpu_op.pad_right      = 1u;
        cpu_op.weights_packed = true;
        cpu_op.per_channel    = true;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_CONV2D;
        cpu_op.in1            = g_cpu_buf_e;
        cpu_op.weights        = litexnn_bo_host_ptr(bo_w3);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e3);
        cpu_op.out            = g_cpu_buf_a;
        cpu_op.in_h           = DEMO_CNN_H;
        cpu_op.in_w           = DEMO_CNN_W;
        cpu_op.in_c           = channels;
        cpu_op.out_h          = DEMO_CNN_H;
        cpu_op.out_w          = DEMO_CNN_W;
        cpu_op.out_c          = channels;
        cpu_op.in1_row_stride = channels;
        cpu_op.out_row_stride = channels;
        cpu_op.kh             = 1u;
        cpu_op.kw             = 1u;
        cpu_op.stride_h       = 1u;
        cpu_op.stride_w       = 1u;
        cpu_op.dilation_h     = 1u;
        cpu_op.dilation_w     = 1u;
        cpu_op.weights_packed = true;
        cpu_op.per_channel    = true;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_ELEMWISE_ADD;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.in2            = litexnn_bo_host_ptr(bo_in);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_add);
        cpu_op.out            = g_cpu_buf_b;
        cpu_op.in_h           = DEMO_CNN_H * DEMO_CNN_W;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = channels;
        cpu_op.out_h          = DEMO_CNN_H * DEMO_CNN_W;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = channels;
        cpu_op.in1_row_stride = channels;
        cpu_op.in2_row_stride = channels;
        cpu_op.out_row_stride = channels;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_AVGPOOL2D;
        cpu_op.in1            = g_cpu_buf_b;
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_avg);
        cpu_op.out            = g_cpu_buf_c;
        cpu_op.in_h           = DEMO_CNN_H;
        cpu_op.in_w           = DEMO_CNN_W;
        cpu_op.in_c           = channels;
        cpu_op.out_h          = DEMO_CNN_POOL_H;
        cpu_op.out_w          = DEMO_CNN_POOL_W;
        cpu_op.out_c          = channels;
        cpu_op.in1_row_stride = channels;
        cpu_op.out_row_stride = channels;
        cpu_op.kh             = 2u;
        cpu_op.kw             = 2u;
        cpu_op.stride_h       = 2u;
        cpu_op.stride_w       = 2u;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block cpu golden failed", rc);
        goto cleanup;
    }

    if (!hw_supported) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=SKIPPED (feature gated, cpu_fallback=OK)");
        demo_emit_log(log_fn, log_ctx, &sb);
        goto cleanup;
    }

    rc = litexnn_bo_sync(dev, bo_in, LITEXNN_SYNC_TO_DEV);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_w_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_e_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc != LITEXNN_OK) {
        goto cleanup;
    }

    {
        litexnn_cmd_graph_t graph;
        litexnn_cmd_builder_t builder;
        litexnn_conv2d_params_t c1;
        litexnn_dwconv2d_params_t dw;
        litexnn_conv2d_params_t c3;
        litexnn_elemwise_params_t ew;
        litexnn_pool2d_params_t pl;
        litexnn_binding_table_t bt;
        litexnn_submit_opts_t opts;
        litexnn_fence_t fence;

        rc = litexnn_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
        if (rc == LITEXNN_OK) {
            rc = litexnn_cmd_builder_init_graph(&builder, caps, &graph);
        }
        if (rc != LITEXNN_OK) {
            goto cleanup;
        }

        demo_zero_bytes(&c1, sizeof(c1));
        c1.input        = litexnn_ptr_bo(bo_in, 0ULL);
        c1.weights      = litexnn_ptr_bo(bo_w1, 0ULL);
        c1.epilogue     = litexnn_ptr_bo(bo_e1, 0ULL);
        c1.output       = litexnn_ptr_bo(bo_t1, 0ULL);
        c1.lut          = litexnn_ptr_null();
        c1.batch        = 1u;
        c1.in_h         = DEMO_CNN_H;
        c1.in_w         = DEMO_CNN_W;
        c1.in_c         = channels;
        c1.out_h        = DEMO_CNN_H;
        c1.out_w        = DEMO_CNN_W;
        c1.out_c        = channels;
        c1.in_c_stride  = channels;
        c1.out_c_stride = channels;
        c1.kh           = 3u;
        c1.kw           = 3u;
        c1.stride_h     = 1u;
        c1.stride_w     = 1u;
        c1.dilation_h   = 1u;
        c1.dilation_w   = 1u;
        c1.pad_top      = 1u;
        c1.pad_left     = 1u;
        c1.in_dtype     = LITEXNN_DTYPE_INT8;
        c1.w_dtype      = LITEXNN_DTYPE_INT8;
        c1.out_dtype    = LITEXNN_DTYPE_INT8;
        c1.clamp_min    = -128;
        c1.clamp_max    = 127;
        c1.per_channel  = true;

        demo_zero_bytes(&dw, sizeof(dw));
        dw.input        = litexnn_ptr_bo(bo_t1, 0ULL);
        dw.weights      = litexnn_ptr_bo(bo_w2, 0ULL);
        dw.epilogue     = litexnn_ptr_bo(bo_e2, 0ULL);
        dw.output       = litexnn_ptr_bo(bo_t2, 0ULL);
        dw.lut          = litexnn_ptr_null();
        dw.batch        = 1u;
        dw.in_h         = DEMO_CNN_H;
        dw.in_w         = DEMO_CNN_W;
        dw.channels     = channels;
        dw.out_h        = DEMO_CNN_H;
        dw.out_w        = DEMO_CNN_W;
        dw.in_c_stride  = channels;
        dw.out_c_stride = channels;
        dw.kh           = 3u;
        dw.kw           = 3u;
        dw.stride_h     = 1u;
        dw.stride_w     = 1u;
        dw.dilation_h   = 1u;
        dw.dilation_w   = 1u;
        dw.pad_top      = 1u;
        dw.pad_left     = 1u;
        dw.in_dtype     = LITEXNN_DTYPE_INT8;
        dw.w_dtype      = LITEXNN_DTYPE_INT8;
        dw.out_dtype    = LITEXNN_DTYPE_INT8;
        dw.clamp_min    = -128;
        dw.clamp_max    = 127;
        dw.per_channel  = true;

        demo_zero_bytes(&c3, sizeof(c3));
        c3.input        = litexnn_ptr_bo(bo_t2, 0ULL);
        c3.weights      = litexnn_ptr_bo(bo_w3, 0ULL);
        c3.epilogue     = litexnn_ptr_bo(bo_e3, 0ULL);
        c3.output       = litexnn_ptr_bo(bo_t3, 0ULL);
        c3.lut          = litexnn_ptr_null();
        c3.batch        = 1u;
        c3.in_h         = DEMO_CNN_H;
        c3.in_w         = DEMO_CNN_W;
        c3.in_c         = channels;
        c3.out_h        = DEMO_CNN_H;
        c3.out_w        = DEMO_CNN_W;
        c3.out_c        = channels;
        c3.in_c_stride  = channels;
        c3.out_c_stride = channels;
        c3.kh           = 1u;
        c3.kw           = 1u;
        c3.stride_h     = 1u;
        c3.stride_w     = 1u;
        c3.dilation_h   = 1u;
        c3.dilation_w   = 1u;
        c3.in_dtype     = LITEXNN_DTYPE_INT8;
        c3.w_dtype      = LITEXNN_DTYPE_INT8;
        c3.out_dtype    = LITEXNN_DTYPE_INT8;
        c3.clamp_min    = -128;
        c3.clamp_max    = 127;
        c3.per_channel  = true;

        demo_zero_bytes(&ew, sizeof(ew));
        ew.in1            = litexnn_ptr_bo(bo_t3, 0ULL);
        ew.in2            = litexnn_ptr_bo(bo_in, 0ULL);
        ew.epilogue       = litexnn_ptr_bo(bo_e_add, 0ULL);
        ew.output         = litexnn_ptr_bo(bo_t1, 0ULL);
        ew.lut            = litexnn_ptr_null();
        ew.num_rows       = DEMO_CNN_H * DEMO_CNN_W;
        ew.channels       = channels;
        ew.in1_row_stride = channels;
        ew.in2_row_stride = channels;
        ew.out_row_stride = channels;
        ew.is_mul         = false;
        ew.in1_dtype      = LITEXNN_DTYPE_INT8;
        ew.in2_dtype      = LITEXNN_DTYPE_INT8;
        ew.out_dtype      = LITEXNN_DTYPE_INT8;
        ew.clamp_min      = -128;
        ew.clamp_max      = 127;

        demo_zero_bytes(&pl, sizeof(pl));
        pl.input        = litexnn_ptr_bo(bo_t1, 0ULL);
        pl.epilogue     = litexnn_ptr_bo(bo_e_avg, 0ULL);
        pl.output       = litexnn_ptr_bo(bo_out, 0ULL);
        pl.lut          = litexnn_ptr_null();
        pl.batch        = 1u;
        pl.in_h         = DEMO_CNN_H;
        pl.in_w         = DEMO_CNN_W;
        pl.channels     = channels;
        pl.out_h        = DEMO_CNN_POOL_H;
        pl.out_w        = DEMO_CNN_POOL_W;
        pl.in_c_stride  = channels;
        pl.out_c_stride = channels;
        pl.kh           = 2u;
        pl.kw           = 2u;
        pl.stride_h     = 2u;
        pl.stride_w     = 2u;
        pl.is_avgpool   = true;
        pl.in_dtype     = LITEXNN_DTYPE_INT8;
        pl.out_dtype    = LITEXNN_DTYPE_INT8;
        pl.clamp_min    = -128;
        pl.clamp_max    = 127;

        rc = litexnn_emit_conv2d(&builder, &c1);
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_dwconv2d(&builder, &dw);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_conv2d(&builder, &c3);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_elemwise(&builder, &ew);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_pool2d(&builder, &pl);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_cmd_graph_finalize(&graph, true);
        }
        if (rc != LITEXNN_OK) {
            demo_log_rc(log_fn, log_ctx, "cnn_block build failed", rc);
            goto cleanup;
        }

        litexnn_binding_init(&bt);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_INPUT, bo_in);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_OUTPUT, bo_out);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_ARENA, bo_arena);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_WEIGHTS, bo_w_root);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_AUX_KV, bo_e_root);

        litexnn_submit_opts_init_default(&opts);
        opts.preferred_core = LITEXNN_CORE_ANY;
        rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fence);
        if (rc == LITEXNN_OK) {
            summary->total_jobs_submitted += 1ULL;
            rc = litexnn_wait(dev, fence, DEMO_WAIT_TIMEOUT_MS);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_bo_sync(dev, bo_out, LITEXNN_SYNC_FROM_DEV);
        }
        if (rc == LITEXNN_OK) {
            rc = demo_verify_i8_0ulp((const int8_t *)litexnn_bo_host_ptr(bo_out), g_cpu_buf_c,
                                     DEMO_CNN_POOL_H * DEMO_CNN_POOL_W, channels, channels,
                                     summary, &max_diff, &mismatches);
        }

        {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=");
            sb_puts(&sb, (rc == LITEXNN_OK) ? "PASS" : "FAIL");
            sb_puts(&sb, " ch=");
            sb_put_u64(&sb, (uint64_t)channels);
            sb_puts(&sb, " descs=");
            sb_put_u64(&sb, (uint64_t)graph.num_descs);
            sb_puts(&sb, " max_ulp=");
            sb_put_u64(&sb, (uint64_t)max_diff);
            sb_puts(&sb, " mismatches=");
            sb_put_u64(&sb, (uint64_t)mismatches);
            demo_emit_log(log_fn, log_ctx, &sb);
        }
    }

cleanup:
    (void)litexnn_bo_free(dev, bo_e_avg);
    (void)litexnn_bo_free(dev, bo_e_add);
    (void)litexnn_bo_free(dev, bo_e3);
    (void)litexnn_bo_free(dev, bo_e2);
    (void)litexnn_bo_free(dev, bo_e1);
    (void)litexnn_bo_free(dev, bo_e_root);
    (void)litexnn_bo_free(dev, bo_w3);
    (void)litexnn_bo_free(dev, bo_w2);
    (void)litexnn_bo_free(dev, bo_w1);
    (void)litexnn_bo_free(dev, bo_w_root);
    (void)litexnn_bo_free(dev, bo_t3);
    (void)litexnn_bo_free(dev, bo_t2);
    (void)litexnn_bo_free(dev, bo_t1);
    (void)litexnn_bo_free(dev, bo_arena);
    (void)litexnn_bo_free(dev, bo_out);
    (void)litexnn_bo_free(dev, bo_in);
    return rc;
}

/* Workload 4: `vit_attention_block` (TRANSFORMER | POINTWISE, GQA + Causal Softmax) ------------- */

static int demo_run_vit_attention_block(
    litexnn_device_t          *dev,
    const litexnn_core_caps_t *caps,
    litexnn_demo_log_fn        log_fn,
    void                      *log_ctx,
    litexnn_demo_summary_t    *summary,
    bool                      *hw_executed_out)
{
    int rc = LITEXNN_OK;
    const uint32_t req_feat = LITEXNN_FEAT_TRANSFORMER | LITEXNN_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    uint32_t rng = 0x5A3C96E1u;

    uint32_t align_d = demo_max_u32(demo_max_u32(caps->tile_k, caps->tile_n), caps->dma_bytes);
    uint32_t head_dim = demo_align_up_u32(16u, align_d);
    uint32_t scores_stride = demo_align_up_u32(DEMO_VIT_SEQ, demo_max_u32(caps->tile_n, caps->dma_bytes));
    if (head_dim > DEMO_VIT_MAX_D) {
        head_dim = DEMO_VIT_MAX_D;
    }

    uint64_t emb_bytes    = LITEXNN_PAD64((uint64_t)DEMO_VIT_VOCAB * head_dim);
    uint64_t idx_bytes    = LITEXNN_PAD64((uint64_t)DEMO_VIT_ROWS * sizeof(int32_t));
    uint64_t q_bytes      = LITEXNN_PAD64((uint64_t)DEMO_VIT_ROWS * head_dim);
    uint64_t kv_bytes     = LITEXNN_PAD64((uint64_t)DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ * head_dim);
    uint64_t scores_bytes = LITEXNN_PAD64((uint64_t)DEMO_VIT_ROWS * scores_stride);
    uint64_t out_bytes    = q_bytes;

    uint64_t epi_norm_bytes = LITEXNN_PAD64(2ULL * sizeof(litexnn_channel_epilogue_t));
    uint64_t epi_1rec_bytes = LITEXNN_PAD64(sizeof(litexnn_channel_epilogue_t));

    litexnn_bo_t *bo_in_root = NULL;
    litexnn_bo_t *bo_emb = NULL;
    litexnn_bo_t *bo_idx = NULL;
    litexnn_bo_t *bo_out = NULL;
    litexnn_bo_t *bo_arena = NULL;
    litexnn_bo_t *bo_tok = NULL;
    litexnn_bo_t *bo_q = NULL;
    litexnn_bo_t *bo_scores = NULL;
    litexnn_bo_t *bo_attn = NULL;
    litexnn_bo_t *bo_kv_root = NULL;
    litexnn_bo_t *bo_k = NULL;
    litexnn_bo_t *bo_v = NULL;
    litexnn_bo_t *bo_e_root = NULL;
    litexnn_bo_t *bo_e_norm = NULL;
    litexnn_bo_t *bo_e_bmm1 = NULL;
    litexnn_bo_t *bo_e_sm = NULL;
    litexnn_bo_t *bo_e_bmm2 = NULL;

    litexnn_channel_epilogue_t *epi_rec = NULL;
    int32_t *idx_ptr = NULL;
    uint32_t i;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    litexnn_cpu_op_desc_t cpu_op;

    *hw_executed_out = hw_supported;

    rc = litexnn_bo_alloc(dev, LITEXNN_BO_INPUT, emb_bytes + idx_bytes, &bo_in_root);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_in_root, 0ULL, emb_bytes, &bo_emb);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_in_root, emb_bytes, idx_bytes, &bo_idx);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_OUTPUT, out_bytes, &bo_out);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_ARENA, (q_bytes * 2ULL) + (scores_bytes * 2ULL), &bo_arena);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, 0ULL, q_bytes, &bo_tok);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, q_bytes, q_bytes, &bo_q);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, q_bytes * 2ULL, scores_bytes, &bo_scores);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_arena, (q_bytes * 2ULL) + scores_bytes, scores_bytes, &bo_attn);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_AUX_KV, kv_bytes * 2ULL, &bo_kv_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_kv_root, 0ULL, kv_bytes, &bo_k);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_kv_root, kv_bytes, kv_bytes, &bo_v);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_alloc(dev, LITEXNN_BO_WEIGHTS,
                              epi_norm_bytes + (epi_1rec_bytes * 3ULL), &bo_e_root);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, 0ULL, epi_norm_bytes, &bo_e_norm);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, epi_norm_bytes, epi_1rec_bytes, &bo_e_bmm1);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, epi_norm_bytes + epi_1rec_bytes, epi_1rec_bytes, &bo_e_sm);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_subview(dev, bo_e_root, epi_norm_bytes + (epi_1rec_bytes * 2ULL),
                                epi_1rec_bytes, &bo_e_bmm2);
    }
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "vit_block alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litexnn_bo_host_ptr(bo_in_root), (size_t)(emb_bytes + idx_bytes));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_out), (size_t)out_bytes);
    demo_zero_bytes(litexnn_bo_host_ptr(bo_arena), (size_t)((q_bytes * 2ULL) + (scores_bytes * 2ULL)));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_kv_root), (size_t)(kv_bytes * 2ULL));
    demo_zero_bytes(litexnn_bo_host_ptr(bo_e_root), (size_t)(epi_norm_bytes + (epi_1rec_bytes * 3ULL)));

    demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_emb), DEMO_VIT_VOCAB, head_dim, head_dim, 48, &rng);
    idx_ptr = (int32_t *)litexnn_bo_host_ptr(bo_idx);
    for (i = 0u; i < DEMO_VIT_ROWS; ++i) {
        idx_ptr[i] = (int32_t)(demo_xorshift32(&rng) % DEMO_VIT_VOCAB);
    }
    demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_k),
                        DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ, head_dim, head_dim, 32, &rng);
    demo_fill_i8_matrix((int8_t *)litexnn_bo_host_ptr(bo_v),
                        DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ, head_dim, head_dim, 32, &rng);

    /* LayerNorm epilogue: header rec0=(eps_q16, out_mult, out_rshift), rec1=(beta_q16, gamma_q16, 0). */
    epi_rec = (litexnn_channel_epilogue_t *)litexnn_bo_host_ptr(bo_e_norm);
    epi_rec[0].effective_bias = 64;
    (void)litexnn_quantize_multiplier_f32(1.0f, &epi_rec[0].mult, &epi_rec[0].rshift);
    epi_rec[1].effective_bias = 0;
    epi_rec[1].mult           = 65536;
    epi_rec[1].rshift         = 0u;

    /* BMM1 epilogue (Q @ K^T). */
    epi_rec = (litexnn_channel_epilogue_t *)litexnn_bo_host_ptr(bo_e_bmm1);
    epi_rec[0].effective_bias = 0;
    (void)litexnn_quantize_multiplier_f32(0.015f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* ROW_SOFTMAX epilogue: inv_out_q16 = 127 << 16, exp_mult/exp_rshift for ~0.0625. */
    epi_rec = (litexnn_channel_epilogue_t *)litexnn_bo_host_ptr(bo_e_sm);
    epi_rec[0].effective_bias = (int32_t)(127u << 16);
    (void)litexnn_quantize_multiplier_f32(0.0625f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* BMM2 epilogue (Attn @ V). */
    epi_rec = (litexnn_channel_epilogue_t *)litexnn_bo_host_ptr(bo_e_bmm2);
    epi_rec[0].effective_bias = 0;
    (void)litexnn_quantize_multiplier_f32(0.01f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* Compute CPU golden reference chain across all 5 stages. */
    demo_zero_bytes(g_cpu_buf_a, (size_t)q_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)q_bytes);
    demo_zero_bytes(g_cpu_buf_c, (size_t)scores_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITEXNN_OP_GATHER;
    cpu_op.in1            = litexnn_bo_host_ptr(bo_emb);
    cpu_op.in2            = litexnn_bo_host_ptr(bo_idx);
    cpu_op.out            = g_cpu_buf_a;
    cpu_op.in_h           = DEMO_VIT_ROWS;
    cpu_op.in_w           = 1u;
    cpu_op.in_c           = head_dim;
    cpu_op.out_h          = DEMO_VIT_ROWS;
    cpu_op.out_w          = 1u;
    cpu_op.out_c          = head_dim;
    cpu_op.in1_row_stride = head_dim;
    cpu_op.out_row_stride = head_dim;
    cpu_op.aux_param      = DEMO_VIT_VOCAB;
    rc = litexnn_cpu_exec_op(&cpu_op);

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_LAYERNORM;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_norm);
        cpu_op.out            = g_cpu_buf_b;
        cpu_op.in_h           = DEMO_VIT_ROWS;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = head_dim;
        cpu_op.out_h          = DEMO_VIT_ROWS;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = head_dim;
        cpu_op.in1_row_stride = head_dim;
        cpu_op.out_row_stride = head_dim;
        cpu_op.per_channel    = false;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_BATCHED_MATMUL;
        cpu_op.in1            = g_cpu_buf_b;
        cpu_op.in2            = litexnn_bo_host_ptr(bo_k);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_bmm1);
        cpu_op.out            = g_cpu_buf_c;
        cpu_op.batch          = DEMO_VIT_HEADS;
        cpu_op.in_h           = DEMO_VIT_SEQ;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = head_dim;
        cpu_op.out_h          = DEMO_VIT_SEQ;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = DEMO_VIT_SEQ;
        cpu_op.in1_row_stride = head_dim;
        cpu_op.in2_row_stride = head_dim;
        cpu_op.out_row_stride = scores_stride;
        cpu_op.aux_param      = DEMO_VIT_KV_REPEAT;
        cpu_op.transpose_b    = true;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_zero_bytes(g_cpu_buf_a, (size_t)scores_bytes);
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_SOFTMAX;
        cpu_op.in1            = g_cpu_buf_c;
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_sm);
        cpu_op.out            = g_cpu_buf_a;
        cpu_op.batch          = DEMO_VIT_HEADS;
        cpu_op.in_h           = DEMO_VIT_SEQ;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = DEMO_VIT_SEQ;
        cpu_op.out_h          = DEMO_VIT_SEQ;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = DEMO_VIT_SEQ;
        cpu_op.in1_row_stride = scores_stride;
        cpu_op.out_row_stride = scores_stride;
        cpu_op.clamp_min      = 0;
        cpu_op.clamp_max      = 127;
        cpu_op.causal_mask    = true;
        cpu_op.aux_param      = 1u;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc == LITEXNN_OK) {
        demo_zero_bytes(g_cpu_buf_b, (size_t)out_bytes);
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITEXNN_OP_BATCHED_MATMUL;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.in2            = litexnn_bo_host_ptr(bo_v);
        cpu_op.epilogue       = litexnn_bo_host_ptr(bo_e_bmm2);
        cpu_op.out            = g_cpu_buf_b;
        cpu_op.batch          = DEMO_VIT_HEADS;
        cpu_op.in_h           = DEMO_VIT_SEQ;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = DEMO_VIT_SEQ;
        cpu_op.out_h          = DEMO_VIT_SEQ;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = head_dim;
        cpu_op.in1_row_stride = scores_stride;
        cpu_op.in2_row_stride = head_dim;
        cpu_op.out_row_stride = head_dim;
        cpu_op.aux_param      = DEMO_VIT_KV_REPEAT;
        cpu_op.transpose_b    = false;
        rc = litexnn_cpu_exec_op(&cpu_op);
    }

    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "vit_block cpu golden failed", rc);
        goto cleanup;
    }

    if (!hw_supported) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=vit_attention_block status=SKIPPED (feature gated, cpu_fallback=OK)");
        demo_emit_log(log_fn, log_ctx, &sb);
        goto cleanup;
    }

    rc = litexnn_bo_sync(dev, bo_in_root, LITEXNN_SYNC_TO_DEV);
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_kv_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc == LITEXNN_OK) {
        rc = litexnn_bo_sync(dev, bo_e_root, LITEXNN_SYNC_TO_DEV);
    }
    if (rc != LITEXNN_OK) {
        goto cleanup;
    }

    {
        litexnn_cmd_graph_t graph;
        litexnn_cmd_builder_t builder;
        litexnn_dma_2d_params_t gp_dma;
        litexnn_norm_params_t np;
        litexnn_bmm_params_t bm1;
        litexnn_softmax_params_t sm;
        litexnn_bmm_params_t bm2;
        litexnn_binding_table_t bt;
        litexnn_submit_opts_t opts;
        litexnn_fence_t fence;

        rc = litexnn_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
        if (rc == LITEXNN_OK) {
            rc = litexnn_cmd_builder_init_graph(&builder, caps, &graph);
        }
        if (rc != LITEXNN_OK) {
            goto cleanup;
        }

        demo_zero_bytes(&gp_dma, sizeof(gp_dma));
        gp_dma.submode        = LITEXNN_DMA_OP_GATHER_ROWS;
        gp_dma.src            = litexnn_ptr_bo(bo_emb, 0ULL);
        gp_dma.indices        = litexnn_ptr_bo(bo_idx, 0ULL);
        gp_dma.dst            = litexnn_ptr_bo(bo_tok, 0ULL);
        gp_dma.num_rows       = DEMO_VIT_ROWS;
        gp_dma.row_bytes      = head_dim;
        gp_dma.src_row_stride = head_dim;
        gp_dma.dst_row_stride = head_dim;
        gp_dma.vocab_rows     = DEMO_VIT_VOCAB;

        demo_zero_bytes(&np, sizeof(np));
        np.input          = litexnn_ptr_bo(bo_tok, 0ULL);
        np.epilogue       = litexnn_ptr_bo(bo_e_norm, 0ULL);
        np.output         = litexnn_ptr_bo(bo_q, 0ULL);
        np.num_rows       = DEMO_VIT_ROWS;
        np.c_valid        = head_dim;
        np.row_bytes      = head_dim;
        np.in_row_stride  = head_dim;
        np.out_row_stride = head_dim;
        np.is_rmsnorm     = false;
        np.per_channel    = false;
        np.in_dtype       = LITEXNN_DTYPE_INT8;
        np.out_dtype      = LITEXNN_DTYPE_INT8;
        np.clamp_min      = -128;
        np.clamp_max      = 127;

        demo_zero_bytes(&bm1, sizeof(bm1));
        bm1.a                      = litexnn_ptr_bo(bo_q, 0ULL);
        bm1.b                      = litexnn_ptr_bo(bo_k, 0ULL);
        bm1.epilogue               = litexnn_ptr_bo(bo_e_bmm1, 0ULL);
        bm1.output                 = litexnn_ptr_bo(bo_scores, 0ULL);
        bm1.lut                    = litexnn_ptr_null();
        bm1.batch                  = DEMO_VIT_HEADS;
        bm1.m                      = DEMO_VIT_SEQ;
        bm1.n                      = DEMO_VIT_SEQ;
        bm1.k                      = head_dim;
        bm1.a_row_stride           = head_dim;
        bm1.b_row_stride           = head_dim;
        bm1.out_row_stride         = scores_stride;
        bm1.kv_head_repeat         = DEMO_VIT_KV_REPEAT;
        bm1.a_batch_stride_bytes   = (uint64_t)DEMO_VIT_SEQ * head_dim;
        bm1.b_batch_stride_bytes   = (uint64_t)DEMO_VIT_SEQ * head_dim;
        bm1.out_batch_stride_bytes = (uint64_t)DEMO_VIT_SEQ * scores_stride;
        bm1.a_dtype                = LITEXNN_DTYPE_INT8;
        bm1.b_dtype                = LITEXNN_DTYPE_INT8;
        bm1.out_dtype              = LITEXNN_DTYPE_INT8;
        bm1.clamp_min              = -128;
        bm1.clamp_max              = 127;
        bm1.transpose_b            = true;

        demo_zero_bytes(&sm, sizeof(sm));
        sm.input             = litexnn_ptr_bo(bo_scores, 0ULL);
        sm.epilogue          = litexnn_ptr_bo(bo_e_sm, 0ULL);
        sm.output            = litexnn_ptr_bo(bo_attn, 0ULL);
        sm.num_rows          = DEMO_VIT_ROWS;
        sm.c_valid           = 1u;
        sm.row_bytes         = scores_stride;
        sm.in_row_stride     = scores_stride;
        sm.out_row_stride    = scores_stride;
        sm.causal_row_inc    = true;
        sm.c_valid_base      = 1u;
        sm.max_c_valid       = DEMO_VIT_SEQ;
        sm.seq_rows_per_head = DEMO_VIT_SEQ;
        sm.in_dtype          = LITEXNN_DTYPE_INT8;
        sm.out_dtype         = LITEXNN_DTYPE_INT8;
        sm.clamp_min         = 0;
        sm.clamp_max         = 127;

        demo_zero_bytes(&bm2, sizeof(bm2));
        bm2.a                      = litexnn_ptr_bo(bo_attn, 0ULL);
        bm2.b                      = litexnn_ptr_bo(bo_v, 0ULL);
        bm2.epilogue               = litexnn_ptr_bo(bo_e_bmm2, 0ULL);
        bm2.output                 = litexnn_ptr_bo(bo_out, 0ULL);
        bm2.lut                    = litexnn_ptr_null();
        bm2.batch                  = DEMO_VIT_HEADS;
        bm2.m                      = DEMO_VIT_SEQ;
        bm2.n                      = head_dim;
        bm2.k                      = DEMO_VIT_SEQ;
        bm2.a_row_stride           = scores_stride;
        bm2.b_row_stride           = head_dim;
        bm2.out_row_stride         = head_dim;
        bm2.kv_head_repeat         = DEMO_VIT_KV_REPEAT;
        bm2.a_batch_stride_bytes   = (uint64_t)DEMO_VIT_SEQ * scores_stride;
        bm2.b_batch_stride_bytes   = (uint64_t)DEMO_VIT_SEQ * head_dim;
        bm2.out_batch_stride_bytes = (uint64_t)DEMO_VIT_SEQ * head_dim;
        bm2.a_dtype                = LITEXNN_DTYPE_INT8;
        bm2.b_dtype                = LITEXNN_DTYPE_INT8;
        bm2.out_dtype              = LITEXNN_DTYPE_INT8;
        bm2.clamp_min              = -128;
        bm2.clamp_max              = 127;
        bm2.transpose_b            = false;

        rc = litexnn_emit_dma_2d(&builder, &gp_dma);
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_norm(&builder, &np);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_bmm(&builder, &bm1);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_softmax(&builder, &sm);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_emit_bmm(&builder, &bm2);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_cmd_graph_finalize(&graph, true);
        }
        if (rc != LITEXNN_OK) {
            demo_log_rc(log_fn, log_ctx, "vit_block build failed", rc);
            goto cleanup;
        }

        litexnn_binding_init(&bt);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_INPUT, bo_in_root);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_OUTPUT, bo_out);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_ARENA, bo_arena);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_AUX_KV, bo_kv_root);
        (void)litexnn_binding_set_bo(&bt, LITEXNN_SPACE_WEIGHTS, bo_e_root);

        litexnn_submit_opts_init_default(&opts);
        opts.preferred_core = LITEXNN_CORE_ANY;
        rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fence);
        if (rc == LITEXNN_OK) {
            summary->total_jobs_submitted += 1ULL;
            rc = litexnn_wait(dev, fence, DEMO_WAIT_TIMEOUT_MS);
        }
        if (rc == LITEXNN_OK) {
            rc = litexnn_bo_sync(dev, bo_out, LITEXNN_SYNC_FROM_DEV);
        }
        if (rc == LITEXNN_OK) {
            rc = demo_verify_i8_0ulp((const int8_t *)litexnn_bo_host_ptr(bo_out), g_cpu_buf_b,
                                     DEMO_VIT_ROWS, head_dim, head_dim,
                                     summary, &max_diff, &mismatches);
        }

        {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=vit_attention_block status=");
            sb_puts(&sb, (rc == LITEXNN_OK) ? "PASS" : "FAIL");
            sb_puts(&sb, " heads=");
            sb_put_u64(&sb, (uint64_t)DEMO_VIT_HEADS);
            sb_puts(&sb, " gqa=");
            sb_put_u64(&sb, (uint64_t)DEMO_VIT_KV_REPEAT);
            sb_puts(&sb, " descs=");
            sb_put_u64(&sb, (uint64_t)graph.num_descs);
            sb_puts(&sb, " max_ulp=");
            sb_put_u64(&sb, (uint64_t)max_diff);
            sb_puts(&sb, " mismatches=");
            sb_put_u64(&sb, (uint64_t)mismatches);
            demo_emit_log(log_fn, log_ctx, &sb);
        }
    }

cleanup:
    (void)litexnn_bo_free(dev, bo_e_bmm2);
    (void)litexnn_bo_free(dev, bo_e_sm);
    (void)litexnn_bo_free(dev, bo_e_bmm1);
    (void)litexnn_bo_free(dev, bo_e_norm);
    (void)litexnn_bo_free(dev, bo_e_root);
    (void)litexnn_bo_free(dev, bo_v);
    (void)litexnn_bo_free(dev, bo_k);
    (void)litexnn_bo_free(dev, bo_kv_root);
    (void)litexnn_bo_free(dev, bo_attn);
    (void)litexnn_bo_free(dev, bo_scores);
    (void)litexnn_bo_free(dev, bo_q);
    (void)litexnn_bo_free(dev, bo_tok);
    (void)litexnn_bo_free(dev, bo_arena);
    (void)litexnn_bo_free(dev, bo_out);
    (void)litexnn_bo_free(dev, bo_idx);
    (void)litexnn_bo_free(dev, bo_emb);
    (void)litexnn_bo_free(dev, bo_in_root);
    return rc;
}

/* Public Entrypoint (`litexnn_demo_run_all`) --------------------------------------------------- */

int litexnn_demo_run_all(
    litexnn_device_t       *dev,
    litexnn_demo_log_fn     log_fn,
    void                   *log_ctx,
    litexnn_demo_summary_t *summary_out)
{
    litexnn_demo_summary_t local_summary;
    litexnn_demo_summary_t *sum = (summary_out != NULL) ? summary_out : &local_summary;
    litexnn_core_caps_t caps;
    litexnn_sched_stats_t stats;
    uint32_t num_cores;
    uint32_t c;
    int rc;
    int first_err = LITEXNN_OK;
    bool hw_ran = false;

    if (dev == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    demo_zero_bytes(sum, sizeof(*sum));
    demo_zero_bytes(&caps, sizeof(caps));
    demo_zero_bytes(&stats, sizeof(stats));

    num_cores = litexnn_get_num_cores(dev);
    if (num_cores == 0u) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    rc = litexnn_get_core_caps(dev, 0u, &caps);
    if (rc != LITEXNN_OK) {
        demo_log_rc(log_fn, log_ctx, "get_core_caps(0) failed", rc);
        return rc;
    }
    demo_normalize_caps(&caps);

    sum->num_cores    = num_cores;
    sum->feature_mask = caps.feature_mask;

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] start num_cores=");
        sb_put_u64(&sb, (uint64_t)num_cores);
        sb_puts(&sb, " abi=");
        sb_put_u64(&sb, (uint64_t)caps.abi_version);
        sb_puts(&sb, " tile=");
        sb_put_u64(&sb, (uint64_t)caps.tile_m);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)caps.tile_n);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)caps.tile_k);
        sb_puts(&sb, " dma_bytes=");
        sb_put_u64(&sb, (uint64_t)caps.dma_bytes);
        sb_puts(&sb, " onchip_bytes=");
        sb_put_u64(&sb, caps.onchip_bytes);
        sb_puts(&sb, " feat=");
        sb_put_hex32(&sb, caps.feature_mask);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    /* 1) mlp_gemm_chain (CORE_BASE) */
    rc = demo_run_mlp_gemm_chain(dev, &caps, log_fn, log_ctx, sum);
    if (rc == LITEXNN_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITEXNN_OK) {
            first_err = rc;
        }
    }

    /* 2) multicore_parallel_dispatch (CORE_BASE) */
    rc = demo_run_multicore_parallel_dispatch(dev, &caps, num_cores, log_fn, log_ctx, sum);
    if (rc == LITEXNN_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITEXNN_OK) {
            first_err = rc;
        }
    }

    /* 3) cnn_resnet_mobilenet_block (SPATIAL2D | POINTWISE) */
    hw_ran = false;
    rc = demo_run_cnn_block(dev, &caps, log_fn, log_ctx, sum, &hw_ran);
    if (!hw_ran && rc == LITEXNN_OK) {
        sum->workloads_skipped += 1u;
    } else if (rc == LITEXNN_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITEXNN_OK) {
            first_err = rc;
        }
    }

    /* 4) vit_attention_block (TRANSFORMER | POINTWISE) */
    hw_ran = false;
    rc = demo_run_vit_attention_block(dev, &caps, log_fn, log_ctx, sum, &hw_ran);
    if (!hw_ran && rc == LITEXNN_OK) {
        sum->workloads_skipped += 1u;
    } else if (rc == LITEXNN_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITEXNN_OK) {
            first_err = rc;
        }
    }

    if (litexnn_get_sched_stats(dev, &stats) == LITEXNN_OK) {
        for (c = 0u; c < 8u && c < num_cores; ++c) {
            sum->per_core_completed[c] = stats.cores[c].completed_jobs;
        }
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] summary hw_passed=");
        sb_put_u64(&sb, (uint64_t)sum->workloads_hw_passed);
        sb_puts(&sb, " skipped=");
        sb_put_u64(&sb, (uint64_t)sum->workloads_skipped);
        sb_puts(&sb, " failed=");
        sb_put_u64(&sb, (uint64_t)sum->workloads_failed);
        sb_puts(&sb, " checked_bytes=");
        sb_put_u64(&sb, sum->checked_bytes);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)sum->max_ulp_diff);
        sb_puts(&sb, " jobs=");
        sb_put_u64(&sb, sum->total_jobs_submitted);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    return first_err;
}
