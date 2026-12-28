/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Cross-platform pure freestanding C99 demo workload & 0-ULP verification suite.
 * Zero libc headers (`<stdio.h>`, `<stdlib.h>`, `<string.h>`) and zero dynamic heap.
 *
 * All workloads execute deterministic compiler-generated v6 packages embedded from
 * `generated_demo_pkgs.h` through the production model/context APIs and verify
 * hardware output against independent GoldenTileEmulator golden bytes (0-ULP).
 */

#ifndef LITENPU_DEMO_NPU_HZ
#  if defined(__has_include)
#    if __has_include(<generated/soc.h>)
#      if defined(__GNUC__)
#        pragma GCC diagnostic push
#        pragma GCC diagnostic ignored "-Wunused-parameter"
#      endif
#      include <generated/soc.h>
#      if defined(__GNUC__)
#        pragma GCC diagnostic pop
#      endif
#    endif
#  endif
#  ifdef LITENPU_NPU_CLK_FREQ
#    define LITENPU_DEMO_NPU_HZ ((uint64_t)(LITENPU_NPU_CLK_FREQ))
#  else
#    define LITENPU_DEMO_NPU_HZ 100000000ULL
#  endif
#endif

#if !defined(LITENPU_FREESTANDING) && !defined(LITENPU_PROFILE_BAREMETAL) && \
    (!defined(__STDC_HOSTED__) || (__STDC_HOSTED__ != 0)) && \
    (defined(__linux__) || !defined(__riscv))
#  include <stdlib.h>
#  define LITENPU_DEMO_ALLOW_ENV_HZ 1
#endif

#include "litenpu_demo_suite.h"
#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "generated_demo_pkgs.h"

/* Compile-Time Constants & Static Workload Buffers (Zero `malloc`) ------------------------------ */

#define DEMO_MAX_PARALLEL_JOBS  (LITENPU_MAX_CORES * 2u)
#define DEMO_MAX_POST_JOBS      8u
#define DEMO_MAX_IO             8u
#define DEMO_WAIT_TIMEOUT_MS    5000u

#if defined(__GNUC__)
#define DEMO_NOINLINE __attribute__((noinline))
#else
#define DEMO_NOINLINE
#endif

static litenpu_sched_stats_t  g_demo_sched_stats_a;
static litenpu_sched_stats_t  g_demo_sched_stats_b;

/* Output staging buffers sized from the generated fixture metadata. */
static uint8_t g_demo_mlp_out[DEMO_MLP_OUT_STRIDE] LITENPU_DEMO_ALIGN64;
static uint8_t g_demo_mc_out[DEMO_MC_NUM_SAMPLES][DEMO_MC_OUT_STRIDE] LITENPU_DEMO_ALIGN64;
static uint8_t g_demo_cnn_out[DEMO_CNN_OUT_STRIDE] LITENPU_DEMO_ALIGN64;
static uint8_t g_demo_vit_out[DEMO_VIT_OUT_STRIDE] LITENPU_DEMO_ALIGN64;
static uint8_t g_demo_post_gemm_out[DEMO_POST_GEMM_REPEATS][DEMO_POST_GEMM_OUT_STRIDE] LITENPU_DEMO_ALIGN64;
static uint8_t g_demo_post_w4_out[DEMO_POST_W4_OUT_STRIDE] LITENPU_DEMO_ALIGN64;

/* Embedded Fixture Descriptor -------------------------------------------------------------------- */

typedef struct {
    const uint8_t  *pkg;
    uint32_t        pkg_bytes;
    const uint8_t  *inputs;
    const uint32_t *in_sizes;
    uint32_t        in_stride;
    const uint8_t  *golden;
    const uint32_t *out_sizes;
    uint32_t        out_stride;
    uint32_t        num_inputs;
    uint32_t        num_outputs;
    uint32_t        num_samples;
    uint32_t        template_count;
} demo_fixture_t;

static const demo_fixture_t g_fx_mlp = {
    g_demo_mlp_pkg, DEMO_MLP_PKG_BYTES,
    g_demo_mlp_inputs, g_demo_mlp_in_sizes, DEMO_MLP_IN_STRIDE,
    g_demo_mlp_golden, g_demo_mlp_out_sizes, DEMO_MLP_OUT_STRIDE,
    DEMO_MLP_NUM_INPUTS, DEMO_MLP_NUM_OUTPUTS, DEMO_MLP_NUM_SAMPLES, DEMO_MLP_TEMPLATE_COUNT
};

static const demo_fixture_t g_fx_mc = {
    g_demo_mc_pkg, DEMO_MC_PKG_BYTES,
    g_demo_mc_inputs, g_demo_mc_in_sizes, DEMO_MC_IN_STRIDE,
    g_demo_mc_golden, g_demo_mc_out_sizes, DEMO_MC_OUT_STRIDE,
    DEMO_MC_NUM_INPUTS, DEMO_MC_NUM_OUTPUTS, DEMO_MC_NUM_SAMPLES, DEMO_MC_TEMPLATE_COUNT
};

static const demo_fixture_t g_fx_cnn = {
    g_demo_cnn_pkg, DEMO_CNN_PKG_BYTES,
    g_demo_cnn_inputs, g_demo_cnn_in_sizes, DEMO_CNN_IN_STRIDE,
    g_demo_cnn_golden, g_demo_cnn_out_sizes, DEMO_CNN_OUT_STRIDE,
    DEMO_CNN_NUM_INPUTS, DEMO_CNN_NUM_OUTPUTS, DEMO_CNN_NUM_SAMPLES, DEMO_CNN_TEMPLATE_COUNT
};

static const demo_fixture_t g_fx_vit = {
    g_demo_vit_pkg, DEMO_VIT_PKG_BYTES,
    g_demo_vit_inputs, g_demo_vit_in_sizes, DEMO_VIT_IN_STRIDE,
    g_demo_vit_golden, g_demo_vit_out_sizes, DEMO_VIT_OUT_STRIDE,
    DEMO_VIT_NUM_INPUTS, DEMO_VIT_NUM_OUTPUTS, DEMO_VIT_NUM_SAMPLES, DEMO_VIT_TEMPLATE_COUNT
};

static const demo_fixture_t g_fx_post_gemm = {
    g_demo_post_gemm_pkg, DEMO_POST_GEMM_PKG_BYTES,
    g_demo_post_gemm_inputs, g_demo_post_gemm_in_sizes, DEMO_POST_GEMM_IN_STRIDE,
    g_demo_post_gemm_golden, g_demo_post_gemm_out_sizes, DEMO_POST_GEMM_OUT_STRIDE,
    DEMO_POST_GEMM_NUM_INPUTS, DEMO_POST_GEMM_NUM_OUTPUTS, DEMO_POST_GEMM_NUM_SAMPLES,
    DEMO_POST_GEMM_TEMPLATE_COUNT
};

static const demo_fixture_t g_fx_post_w4 = {
    g_demo_post_w4_pkg, DEMO_POST_W4_PKG_BYTES,
    g_demo_post_w4_inputs, g_demo_post_w4_in_sizes, DEMO_POST_W4_IN_STRIDE,
    g_demo_post_w4_golden, g_demo_post_w4_out_sizes, DEMO_POST_W4_OUT_STRIDE,
    DEMO_POST_W4_NUM_INPUTS, DEMO_POST_W4_NUM_OUTPUTS, DEMO_POST_W4_NUM_SAMPLES,
    DEMO_POST_W4_TEMPLATE_COUNT
};

/* Freestanding Memory, Math, PRNG & Formatting Helpers ----------------------------------------- */

static void demo_zero_bytes(void *dst, size_t bytes)
{
    volatile uint8_t *p = (volatile uint8_t *)dst;
    size_t i;
    for (i = 0u; i < bytes; ++i) {
        p[i] = 0u;
    }
}

static uint64_t demo_udivmod64(uint64_t num, uint64_t den, uint64_t *rem_out)
{
    uint64_t quot = 0ULL;
    uint64_t rem  = 0ULL;
    int bit;

    if (den == 0ULL) {
        if (rem_out != NULL) {
            *rem_out = 0ULL;
        }
        return 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        uint32_t d32 = (uint32_t)den;
        if (rem_out != NULL) {
            *rem_out = (uint64_t)(n32 % d32);
        }
        return (uint64_t)(n32 / d32);
    }
    if (num < den) {
        if (rem_out != NULL) {
            *rem_out = num;
        }
        return 0ULL;
    }
    for (bit = 63; bit >= 0; --bit) {
        rem = (rem << 1) | ((num >> (uint32_t)bit) & 1ULL);
        if (rem >= den) {
            rem  -= den;
            quot |= (1ULL << (uint32_t)bit);
        }
    }
    if (rem_out != NULL) {
        *rem_out = rem;
    }
    return quot;
}

typedef struct {
    char   buf[320];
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
        uint64_t rem = 0ULL;
        val = demo_udivmod64(val, 10ULL, &rem);
        tmp[n++] = (char)('0' + (uint32_t)rem);
    }
    while (n > 0u) {
        sb_putc(sb, tmp[--n]);
    }
}

static void sb_put_fixed_x100(demo_strbuf_t *sb, uint32_t val_x100)
{
    uint32_t whole = val_x100 / 100u;
    uint32_t frac  = val_x100 % 100u;
    sb_put_u64(sb, (uint64_t)whole);
    sb_putc(sb, '.');
    sb_putc(sb, (char)('0' + (frac / 10u)));
    sb_putc(sb, (char)('0' + (frac % 10u)));
}

static void sb_put_fixed_x10(demo_strbuf_t *sb, uint32_t val_x10)
{
    uint32_t whole = val_x10 / 10u;
    uint32_t frac  = val_x10 % 10u;
    sb_put_u64(sb, (uint64_t)whole);
    sb_putc(sb, '.');
    sb_putc(sb, (char)('0' + frac));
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

static void sb_put_hex64(demo_strbuf_t *sb, uint64_t val)
{
    static const char hex[] = "0123456789ABCDEF";
    int shift;
    sb_puts(sb, "0x");
    for (shift = 60; shift >= 0; shift -= 4) {
        sb_putc(sb, hex[(unsigned)((val >> (unsigned)shift) & 0xFULL)]);
    }
}

static void demo_emit_log(
    litenpu_demo_log_fn log_fn,
    void               *log_ctx,
    const demo_strbuf_t *sb)
{
    if (log_fn != NULL) {
        log_fn(log_ctx, sb->buf);
    }
}

static void demo_log_rc(
    litenpu_demo_log_fn log_fn,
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

static void demo_normalize_caps(litenpu_core_caps_t *caps)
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
    if (caps->simd_k == 0u) {
        caps->simd_k = 8u;
    }
    if (caps->lanes_n == 0u) {
        caps->lanes_n = 8u;
    }
}

typedef struct {
    uint64_t t0_us;
} demo_perf_mark_t;

static uint64_t demo_now_us(litenpu_device_t *dev)
{
    if (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL) {
        return dev->ops->now_us(dev->bctx);
    }
    return 0ULL;
}

static uint64_t demo_resolve_npu_hz(
    litenpu_device_t   *dev,
    litenpu_demo_log_fn log_fn,
    void               *log_ctx,
    const char        **source_out)
{
#ifdef LITENPU_DEMO_ALLOW_ENV_HZ
    const char *hz_env = getenv("LITENPU_NPU_HZ");
    if (hz_env != NULL && hz_env[0] != '\0') {
        char  *end = NULL;
        double parsed = strtod(hz_env, &end);
        if (end != hz_env && *end == '\0' && parsed >= 1000.0 && parsed < 1.0e13) {
            if (source_out != NULL) {
                *source_out = "env-override";
            }
            return (uint64_t)parsed;
        }
        if (log_fn != NULL) {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] WARN: invalid LITENPU_NPU_HZ; trying litenpu_get_hw_info()");
            demo_emit_log(log_fn, log_ctx, &sb);
        }
    }
#else
    (void)log_ctx;
#endif
    if (dev != NULL) {
        litenpu_hw_info_t hw_info;
        demo_zero_bytes(&hw_info, sizeof(hw_info));
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL) {
            if (source_out != NULL) {
                *source_out = "hw-info";
            }
            return hw_info.npu_clk_hz;
        }
    }
    if (log_fn != NULL) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] WARN: NPU clock unavailable from litenpu_get_hw_info(); using build-time fallback hz=");
        sb_put_u64(&sb, LITENPU_DEMO_NPU_HZ);
        demo_emit_log(log_fn, log_ctx, &sb);
    }
    if (source_out != NULL) {
        *source_out = "build-fallback";
    }
    return LITENPU_DEMO_NPU_HZ;
}

/*
 * POST GOPS/duty timing scope (`summary->elapsed_us`):
 * `demo_perf_begin`/`demo_perf_end` wrap ONLY device inference execution
 * (sync `litenpu_context_run`, or concurrent `litenpu_context_run_async`
 * submit + `litenpu_context_wait` drain). Model loading, package validation,
 * context create/destroy, tensor-view setup/binding, output verification,
 * stats aggregation, and cleanup remain outside the timed interval.
 */
static void demo_perf_begin(
    litenpu_device_t *dev,
    uint32_t          num_cores,
    demo_perf_mark_t *mark)
{
    (void)num_cores;
    mark->t0_us = demo_now_us(dev);
}

static void demo_perf_end(
    litenpu_device_t       *dev,
    demo_perf_mark_t       *mark,
    litenpu_demo_summary_t *summary)
{
    uint64_t t1_us = demo_now_us(dev);
    if (t1_us >= mark->t0_us) {
        summary->elapsed_us += (t1_us - mark->t0_us);
    }
}

static void demo_add_run_stats(
    litenpu_demo_summary_t    *summary,
    const litenpu_run_stats_t *stats)
{
    summary->total_logical_ops  += stats->logical_ops;
    summary->total_padded_ops   += stats->padded_ops;
    summary->total_hw_cycles    += stats->hw_cycles;
    summary->total_stall_cycles += stats->stall_cycles;
}

/* Hardware POST Capability Details Log ----------------------------------------------------------- */

static DEMO_NOINLINE void demo_emit_post_hw_details(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    uint32_t                   num_cores,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx)
{
    static const struct {
        uint32_t    bit;
        const char *name;
    } k_feats[] = {
        { LITENPU_FEAT_POINTWISE,   "POINTWISE" },
        { LITENPU_FEAT_SPATIAL2D,   "SPATIAL2D" },
        { LITENPU_FEAT_TRANSFORMER, "TRANSFORMER" },
        { LITENPU_FEAT_LOWBIT,      "LOWBIT" }
    };
    static const struct {
        uint8_t     dt;
        const char *name;
    } k_dtypes[] = {
        { (uint8_t)LITENPU_DTYPE_INT8,  "INT8" },
        { (uint8_t)LITENPU_DTYPE_UINT8, "UINT8" },
        { (uint8_t)LITENPU_DTYPE_INT16, "INT16" },
        { (uint8_t)LITENPU_DTYPE_INT32, "INT32" },
        { (uint8_t)LITENPU_DTYPE_INT4,  "INT4" },
        { (uint8_t)LITENPU_DTYPE_UINT4, "UINT4" },
        { (uint8_t)LITENPU_DTYPE_FP16,  "FP16" },
        { (uint8_t)LITENPU_DTYPE_BF16,  "BF16" },
        { (uint8_t)LITENPU_DTYPE_FP32,  "FP32" }
    };
    demo_strbuf_t sb;
    uint64_t int8_macs;
    uint64_t w4a8_macs;
    uint32_t c;
    size_t i;
    bool any_dt;

    /* 1. HW-ARCH */
    sb_init(&sb);
    sb_puts(&sb, "[LITENPU-POST] HW-ARCH: abi=v");
    sb_put_u64(&sb, (uint64_t)caps->abi_version);
    sb_puts(&sb, " cores=");
    sb_put_u64(&sb, (uint64_t)num_cores);
    sb_puts(&sb, " mem=");
    sb_puts(&sb, (caps->mem_is_device_local != 0u) ? "device-local-vram" : "shared-dram(zero-copy)");
    sb_puts(&sb, " phys_addr_bits=");
    sb_put_u64(&sb, (uint64_t)caps->phys_addr_bits);
    sb_puts(&sb, " dma_offset=");
    sb_put_hex64(&sb, caps->dma_phys_offset);
    sb_puts(&sb, " vram_mib=");
    sb_put_u64(&sb, caps->vram_bytes >> 20);
    sb_puts(&sb, " (");
    sb_put_hex64(&sb, caps->vram_bytes);
    sb_puts(&sb, " B)");
    demo_emit_log(log_fn, log_ctx, &sb);

    /* 2. HW-DATAPATH */
    int8_macs = (uint64_t)caps->simd_k * (uint64_t)caps->lanes_n;
    w4a8_macs = ((caps->feature_mask & LITENPU_FEAT_LOWBIT) != 0u) ? (2ULL * int8_macs) : 0ULL;
    sb_init(&sb);
    sb_puts(&sb, "[LITENPU-POST] HW-DATAPATH: tile=");
    sb_put_u64(&sb, (uint64_t)caps->tile_m);
    sb_putc(&sb, 'x');
    sb_put_u64(&sb, (uint64_t)caps->tile_n);
    sb_putc(&sb, 'x');
    sb_put_u64(&sb, (uint64_t)caps->tile_k);
    sb_puts(&sb, " pe=");
    sb_put_u64(&sb, (uint64_t)caps->simd_k);
    sb_putc(&sb, 'x');
    sb_put_u64(&sb, (uint64_t)caps->lanes_n);
    sb_puts(&sb, " int8_macs_per_cyc=");
    sb_put_u64(&sb, int8_macs);
    sb_puts(&sb, " int8_ops_per_cyc=");
    sb_put_u64(&sb, 2ULL * int8_macs);
    sb_puts(&sb, " w4a8_macs_per_cyc=");
    sb_put_u64(&sb, w4a8_macs);
    sb_puts(&sb, " dma_bus=");
    sb_put_u64(&sb, (uint64_t)caps->dma_bytes * 8ULL);
    sb_puts(&sb, "b (");
    sb_put_u64(&sb, (uint64_t)caps->dma_bytes);
    sb_puts(&sb, "B/beat) onchip_scratchpad=");
    sb_put_u64(&sb, (uint64_t)caps->onchip_kb);
    sb_puts(&sb, "KiB (SpaceID=7)");
    demo_emit_log(log_fn, log_ctx, &sb);

    /* 3. HW-FEATURES */
    sb_init(&sb);
    sb_puts(&sb, "[LITENPU-POST] HW-FEATURES: mask=");
    sb_put_hex32(&sb, caps->feature_mask);
    sb_puts(&sb, " [CORE_BASE");
    for (i = 0u; i < sizeof(k_feats) / sizeof(k_feats[0]); ++i) {
        if ((caps->feature_mask & k_feats[i].bit) != 0u) {
            sb_putc(&sb, ' ');
            sb_puts(&sb, k_feats[i].name);
        }
    }
    sb_puts(&sb, "] | dtypes=");
    sb_put_hex32(&sb, caps->dtype_mask);
    sb_puts(&sb, " [");
    any_dt = false;
    for (i = 0u; i < sizeof(k_dtypes) / sizeof(k_dtypes[0]); ++i) {
        if ((caps->dtype_mask & (1u << k_dtypes[i].dt)) != 0u) {
            if (any_dt) {
                sb_putc(&sb, ' ');
            }
            sb_puts(&sb, k_dtypes[i].name);
            any_dt = true;
        }
    }
    if (!any_dt) {
        sb_puts(&sb, "NONE");
    }
    sb_putc(&sb, ']');
    demo_emit_log(log_fn, log_ctx, &sb);

    /* 4. Per-core HW-CORE[c] */
    for (c = 0u; c < num_cores; ++c) {
        litenpu_core_caps_t cc;
        litenpu_core_snapshot_t snap;
        uint64_t slots;

        demo_zero_bytes(&cc, sizeof(cc));
        demo_zero_bytes(&snap, sizeof(snap));
        if (litenpu_get_core_caps(dev, c, &cc) != LITENPU_OK) {
            continue;
        }
        if (litenpu_diag_core_snapshot(dev, c, &snap) != LITENPU_OK) {
            continue;
        }
        slots = (snap.cmdq_ring_order < 31u) ? (1ULL << snap.cmdq_ring_order) : 0ULL;

        sb_init(&sb);
        sb_puts(&sb, "[LITENPU-POST] HW-CORE[");
        sb_put_u64(&sb, (uint64_t)c);
        sb_puts(&sb, "]: ring_order=");
        sb_put_u64(&sb, (uint64_t)snap.cmdq_ring_order);
        sb_puts(&sb, " (");
        sb_put_u64(&sb, slots);
        sb_puts(&sb, " slots @ ");
        sb_put_hex64(&sb, snap.cmdq_ring_base);
        sb_puts(&sb, ") fifo_depth=");
        sb_put_u64(&sb, (uint64_t)cc.cmdq_fifo_depth);
        sb_puts(&sb, " max_ring_order=");
        sb_put_u64(&sb, (uint64_t)cc.max_ring_order);
        sb_puts(&sb, " irq_en=");
        sb_put_hex32(&sb, snap.irq_enable);
        sb_puts(&sb, " watchdog_cyc=");
        sb_put_hex32(&sb, snap.dma_timeout_cycles);
        sb_puts(&sb, " cmdq_status=");
        sb_put_hex32(&sb, snap.cmdq_status);
        demo_emit_log(log_fn, log_ctx, &sb);
    }
}

/* Demo Model / Context / View Helpers (Public Model/Context APIs) ------------------------------- */

static uint32_t demo_dtype_elem_bytes(uint8_t dt)
{
    switch ((litenpu_dtype_t)dt) {
    case LITENPU_DTYPE_INT8:
    case LITENPU_DTYPE_UINT8:
        return 1u;
    case LITENPU_DTYPE_INT16:
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        return 2u;
    case LITENPU_DTYPE_INT32:
    case LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

static void demo_populate_view(
    litenpu_tensor_view_t   *view,
    void                    *data,
    const litenpu_io_info_t *info)
{
    uint32_t elem_b = demo_dtype_elem_bytes(info->dtype);
    uint64_t prod = 1ULL;
    uint32_t d;
    bool shape_ok = (info->ndim > 0u && info->ndim <= 4u);

    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;

    if (shape_ok) {
        for (d = 0u; d < info->ndim; ++d) {
            if (info->shape[d] == 0u) {
                shape_ok = false;
                break;
            }
            prod *= (uint64_t)info->shape[d];
        }
        if (shape_ok) {
            if (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                info->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
                shape_ok = (((prod + 1ULL) >> 1) == (uint64_t)info->byte_size);
            } else if (elem_b > 0u) {
                shape_ok = ((prod * (uint64_t)elem_b) == (uint64_t)info->byte_size);
            } else {
                shape_ok = false;
            }
        }
    }

    if (shape_ok) {
        view->ndim = info->ndim;
        for (d = 0u; d < info->ndim; ++d) {
            view->shape[d] = (int64_t)info->shape[d];
        }
    } else {
        view->ndim = 1u;
        if (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
            info->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
            view->shape[0] = (int64_t)info->byte_size * 2LL;
        } else {
            uint32_t eb = (elem_b > 0u) ? elem_b : 1u;
            view->shape[0] = (int64_t)(info->byte_size / eb);
        }
    }
}

/* API Helper Implementation ----------------------------------------------------------------------- */

static int demo_load_fixture_model(
    litenpu_device_t     *dev,
    const demo_fixture_t *fx,
    litenpu_fallback_policy_t fallback_policy,
    litenpu_model_t     **model_out,
    litenpu_io_info_t    *in_info,
    litenpu_io_info_t    *out_info,
    litenpu_model_info_t *minfo_out)
{
    litenpu_model_cfg_t mcfg;
    litenpu_model_t *model = NULL;
    uint32_t num_in, num_out, i;
    int rc;

    if (fx->num_inputs > DEMO_MAX_IO || fx->num_outputs > DEMO_MAX_IO) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy  = fallback_policy;
    mcfg.copy_pkg_blob    = false;
    mcfg.enable_hw_baking = true;
    mcfg.timeout_ms       = DEMO_WAIT_TIMEOUT_MS;

    rc = litenpu_model_load_buffer(dev, fx->pkg, (size_t)fx->pkg_bytes, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
    }
    num_in  = litenpu_model_num_inputs(model);
    num_out = litenpu_model_num_outputs(model);
    if (num_in != fx->num_inputs || num_out != fx->num_outputs) {
        litenpu_model_destroy(model);
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = 0u; i < num_in; ++i) {
        rc = litenpu_model_get_input_info(model, i, &in_info[i]);
        if (rc != LITENPU_OK || in_info[i].byte_size != fx->in_sizes[i]) {
            litenpu_model_destroy(model);
            return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
        }
    }
    for (i = 0u; i < num_out; ++i) {
        rc = litenpu_model_get_output_info(model, i, &out_info[i]);
        if (rc != LITENPU_OK || out_info[i].byte_size != fx->out_sizes[i]) {
            litenpu_model_destroy(model);
            return (rc != LITENPU_OK) ? rc : LITENPU_ERR_BAD_PACKAGE;
        }
    }
    if (minfo_out != NULL) {
        demo_zero_bytes(minfo_out, sizeof(*minfo_out));
        (void)litenpu_model_get_info(model, minfo_out);
    }
    *model_out = model;
    return LITENPU_OK;
}

static int demo_create_ctx(
    const litenpu_model_t    *model,
    litenpu_fallback_policy_t fallback_policy,
    uint32_t                  preferred_core,
    litenpu_context_t       **ctx_out)
{
    litenpu_context_cfg_t ccfg;
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.fallback_policy    = fallback_policy;
    ccfg.preferred_core     = preferred_core;
    ccfg.timeout_ms         = DEMO_WAIT_TIMEOUT_MS;
    ccfg.enable_hw_baking   = true;
    ccfg.enable_shape_cache = true;
    return litenpu_model_create_context(model, &ccfg, ctx_out);
}

static void demo_build_views(
    const demo_fixture_t    *fx,
    uint32_t                 sample_idx,
    const litenpu_io_info_t *in_info,
    const litenpu_io_info_t *out_info,
    uint8_t                 *out_buf,
    litenpu_tensor_view_t   *in_views,
    litenpu_tensor_view_t   *out_views)
{
    const uint8_t *in_base = fx->inputs + ((sample_idx % fx->num_samples) * fx->in_stride);
    uint32_t off = 0u;
    uint32_t i;

    for (i = 0u; i < fx->num_inputs; ++i) {
        void *ptr = (void *)(uintptr_t)(in_base + off);
        demo_populate_view(&in_views[i], ptr, &in_info[i]);
        off += fx->in_sizes[i];
    }
    off = 0u;
    for (i = 0u; i < fx->num_outputs; ++i) {
        demo_populate_view(&out_views[i], out_buf + off, &out_info[i]);
        off += fx->out_sizes[i];
    }
}

/*
 * Build and bind per-job tensor views onto `ctx` outside any timed region.
 * `litenpu_context_bind_io` copies the view descriptors into the context, so
 * the temporary view arrays here do not need to outlive this call.
 */
static int demo_bind_job_views(
    litenpu_context_t       *ctx,
    const demo_fixture_t    *fx,
    uint32_t                 sample_idx,
    const litenpu_io_info_t *in_info,
    const litenpu_io_info_t *out_info,
    uint8_t                 *out_buf)
{
    litenpu_tensor_view_t in_views[DEMO_MAX_IO];
    litenpu_tensor_view_t out_views[DEMO_MAX_IO];
    uint32_t i;
    int rc;

    demo_zero_bytes(in_views, sizeof(in_views));
    demo_zero_bytes(out_views, sizeof(out_views));
    demo_build_views(fx, sample_idx, in_info, out_info, out_buf, in_views, out_views);
    for (i = 0u; i < fx->num_inputs; ++i) {
        rc = litenpu_context_bind_io(ctx, in_info[i].name, &in_views[i]);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0u; i < fx->num_outputs; ++i) {
        rc = litenpu_context_bind_io(ctx, out_info[i].name, &out_views[i]);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

static int demo_verify_outputs(
    const demo_fixture_t   *fx,
    const uint8_t          *out_buf,
    uint32_t                sample_idx,
    litenpu_demo_summary_t *summary,
    bool                    account,
    uint32_t               *max_diff_out,
    uint32_t               *mismatch_count_out)
{
    const uint8_t *gold_base = fx->golden + ((sample_idx % fx->num_samples) * fx->out_stride);
    uint32_t max_d = 0u;
    uint32_t mismatches = 0u;
    uint32_t off = 0u;
    uint32_t i, j;

    for (i = 0u; i < fx->num_outputs; ++i) {
        uint32_t nbytes = fx->out_sizes[i];
        for (j = 0u; j < nbytes; ++j) {
            int32_t a = (int32_t)(int8_t)out_buf[off + j];
            int32_t b = (int32_t)(int8_t)gold_base[off + j];
            uint32_t d = (a >= b) ? (uint32_t)(a - b) : (uint32_t)(b - a);
            if (d > max_d) {
                max_d = d;
            }
            if (d != 0u) {
                ++mismatches;
            }
        }
        if (account && summary != NULL) {
            summary->checked_bytes += (uint64_t)nbytes;
        }
        off += nbytes;
    }
    if (summary != NULL) {
        if (max_d > summary->max_ulp_diff) {
            summary->max_ulp_diff = max_d;
        }
    }
    if (max_diff_out != NULL) {
        *max_diff_out = max_d;
    }
    if (mismatch_count_out != NULL) {
        *mismatch_count_out = mismatches;
    }
    return (mismatches == 0u) ? LITENPU_OK : LITENPU_ERR_IO;
}

static int demo_run_sync_job(
    litenpu_device_t         *dev,
    const litenpu_model_t    *model,
    const demo_fixture_t     *fx,
    uint32_t                  sample_idx,
    const litenpu_io_info_t  *in_info,
    const litenpu_io_info_t  *out_info,
    uint8_t                  *out_buf,
    litenpu_fallback_policy_t fallback_policy,
    uint32_t                  preferred_core,
    litenpu_demo_summary_t   *summary,
    bool                      account,
    uint32_t                 *max_diff_out,
    uint32_t                 *mismatch_count_out)
{
    litenpu_context_t *ctx = NULL;
    litenpu_run_stats_t rstats;
    demo_perf_mark_t mark;
    uint32_t local_max = 0u;
    uint32_t local_mis = 0u;
    int rc;

    demo_zero_bytes(&rstats, sizeof(rstats));
    rc = demo_create_ctx(model, fallback_policy, preferred_core, &ctx);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = demo_bind_job_views(ctx, fx, sample_idx, in_info, out_info, out_buf);
    if (rc != LITENPU_OK) {
        litenpu_context_destroy(ctx);
        return rc;
    }

    /* Timed interval: synchronous inference execution only (submit + wait/run). */
    demo_perf_begin(dev, summary->num_cores, &mark);
    rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, &rstats);
    demo_perf_end(dev, &mark, summary);

    /* Verification, stats aggregation, and context teardown stay outside elapsed_us. */
    if (rc == LITENPU_OK) {
        int verify_rc = demo_verify_outputs(fx, out_buf, sample_idx,
                                            account ? summary : NULL, account,
                                            &local_max, &local_mis);
        if (account && summary != NULL) {
            demo_add_run_stats(summary, &rstats);
        }
        rc = verify_rc;
    }
    litenpu_context_destroy(ctx);
    if (max_diff_out != NULL) {
        *max_diff_out = local_max;
    }
    if (mismatch_count_out != NULL) {
        *mismatch_count_out = local_mis;
    }
    return rc;
}

/* Workload 1: `mlp_gemm_chain` (CORE_BASE + optional SpaceID=7 On-Chip BRAM) -------------------- */

static DEMO_NOINLINE int demo_run_mlp_gemm_chain(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    bool mid_onchip;
    int rc;

    (void)caps;
    rc = demo_load_fixture_model(dev, &g_fx_mlp, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain load failed", rc);
        return rc;
    }
    mid_onchip = (minfo.onchip_arena_bytes > 0ULL);

    rc = demo_run_sync_job(dev, model, &g_fx_mlp, 0u, in_info, out_info, g_demo_mlp_out,
                           LITENPU_FALLBACK_AUTO_CPU, 0u, summary, true,
                           &max_diff, &mismatches);
    if (rc == LITENPU_OK) {
        summary->total_jobs_submitted += 1ULL;
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain exec failed", rc);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=mlp_gemm_chain status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " mid_space=");
        sb_puts(&sb, mid_onchip ? "ONCHIP(7)" : "ARENA(2)");
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)g_fx_mlp.template_count);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Workload 2: `multicore_parallel_dispatch` (CORE_BASE + multi-core dispatch) -------------------- */

static DEMO_NOINLINE int demo_run_multicore_parallel_dispatch(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    uint32_t                   num_cores,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    litenpu_context_t *ctxs[DEMO_MAX_PARALLEL_JOBS];
    litenpu_async_handle_t handles[DEMO_MAX_PARALLEL_JOBS];
    litenpu_run_stats_t job_stats[DEMO_MAX_PARALLEL_JOBS];
    int wait_rc[DEMO_MAX_PARALLEL_JOBS];
    bool submitted[DEMO_MAX_PARALLEL_JOBS];
    demo_perf_mark_t mark;
    uint32_t k_jobs = (num_cores >= 2u) ? (num_cores * 2u) : 2u;
    uint32_t created = 0u;
    uint32_t j, c;
    uint32_t max_diff_all = 0u;
    uint32_t total_mismatches = 0u;
    bool balanced_ok = true;
    bool concurrent_mode;
    int rc = LITENPU_OK;
    int first_err = LITENPU_OK;

    (void)caps;
    if (k_jobs > DEMO_MAX_PARALLEL_JOBS) {
        k_jobs = DEMO_MAX_PARALLEL_JOBS;
    }
    if (k_jobs > DEMO_MC_NUM_SAMPLES) {
        k_jobs = DEMO_MC_NUM_SAMPLES;
    }
    for (j = 0u; j < DEMO_MAX_PARALLEL_JOBS; ++j) {
        ctxs[j] = NULL;
        demo_zero_bytes(&handles[j], sizeof(handles[j]));
        demo_zero_bytes(&job_stats[j], sizeof(job_stats[j]));
        wait_rc[j] = LITENPU_OK;
        submitted[j] = false;
    }

    rc = demo_load_fixture_model(dev, &g_fx_mc, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore load failed", rc);
        return rc;
    }

    /* Create contexts and bind per-job tensor views outside the timed region. */
    for (j = 0u; j < k_jobs; ++j) {
        uint32_t core_sel = (num_cores >= 2u) ? (j % num_cores) : 0u;
        rc = demo_create_ctx(model, LITENPU_FALLBACK_AUTO_CPU, core_sel, &ctxs[j]);
        if (rc != LITENPU_OK) {
            break;
        }
        ++created;
        rc = demo_bind_job_views(ctxs[j], &g_fx_mc, j, in_info, out_info, g_demo_mc_out[j]);
        if (rc != LITENPU_OK) {
            break;
        }
    }
    if (rc != LITENPU_OK && rc != LITENPU_ERR_POOL_EXHAUSTED &&
        rc != LITENPU_ERR_BUSY) {
        for (j = 0u; j < created; ++j) {
            if (ctxs[j] != NULL) {
                litenpu_context_destroy(ctxs[j]);
                ctxs[j] = NULL;
            }
        }
        litenpu_model_destroy(model);
        demo_log_rc(log_fn, log_ctx, "multicore context create failed", rc);
        return rc;
    }

    demo_zero_bytes(&g_demo_sched_stats_a, sizeof(g_demo_sched_stats_a));
    demo_zero_bytes(&g_demo_sched_stats_b, sizeof(g_demo_sched_stats_b));
    (void)litenpu_get_sched_stats(dev, &g_demo_sched_stats_a);

    concurrent_mode = (created == k_jobs);
    if (concurrent_mode) {
        int submit_rc = LITENPU_OK;

        /* Timed wall span: concurrent submit + wait only (no verify/stats/lifecycle). */
        demo_perf_begin(dev, summary->num_cores, &mark);
        for (j = 0u; j < k_jobs; ++j) {
            submit_rc = litenpu_context_run_async(
                ctxs[j], NULL, 0u, NULL, 0u, &handles[j]);
            if (submit_rc != LITENPU_OK) {
                break;
            }
            submitted[j] = true;
        }
        for (j = 0u; j < k_jobs; ++j) {
            if (!submitted[j]) {
                continue;
            }
            wait_rc[j] = litenpu_context_wait(
                ctxs[j], handles[j], DEMO_WAIT_TIMEOUT_MS, &job_stats[j]);
        }
        demo_perf_end(dev, &mark, summary);

        if (submit_rc != LITENPU_OK && first_err == LITENPU_OK) {
            first_err = submit_rc;
        }
        /* Drain bookkeeping, verification, and stats aggregation stay outside timed region. */
        for (j = 0u; j < k_jobs; ++j) {
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;
            if (!submitted[j]) {
                continue;
            }
            summary->total_jobs_submitted += 1ULL;
            if (wait_rc[j] != LITENPU_OK) {
                demo_log_rc(log_fn, log_ctx, "multicore wait failed", wait_rc[j]);
                if (first_err == LITENPU_OK) {
                    first_err = wait_rc[j];
                }
                continue;
            }
            demo_add_run_stats(summary, &job_stats[j]);
            rc = demo_verify_outputs(&g_fx_mc, g_demo_mc_out[j], j, summary, true,
                                     &job_diff, &job_mis);
            if (job_diff > max_diff_all) {
                max_diff_all = job_diff;
            }
            total_mismatches += job_mis;
            if (rc != LITENPU_OK && first_err == LITENPU_OK) {
                first_err = rc;
            }
        }
    } else {
        /* Pool-limited freestanding path: per-job timing excludes lifecycle/verify. */
        for (j = 0u; j < created; ++j) {
            if (ctxs[j] != NULL) {
                litenpu_context_destroy(ctxs[j]);
                ctxs[j] = NULL;
            }
        }
        created = 0u;
        for (j = 0u; j < k_jobs; ++j) {
            uint32_t core_sel = (num_cores >= 2u) ? (j % num_cores) : 0u;
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;
            rc = demo_run_sync_job(dev, model, &g_fx_mc, j, in_info, out_info,
                                   g_demo_mc_out[j], LITENPU_FALLBACK_AUTO_CPU, core_sel,
                                   summary, true, &job_diff, &job_mis);
            if (rc != LITENPU_OK) {
                if (first_err == LITENPU_OK) {
                    first_err = rc;
                }
                continue;
            }
            summary->total_jobs_submitted += 1ULL;
            if (job_diff > max_diff_all) {
                max_diff_all = job_diff;
            }
            total_mismatches += job_mis;
        }
    }

    for (j = 0u; j < created; ++j) {
        if (ctxs[j] != NULL) {
            litenpu_context_destroy(ctxs[j]);
            ctxs[j] = NULL;
        }
    }

    (void)litenpu_get_sched_stats(dev, &g_demo_sched_stats_b);
    if (num_cores >= 2u) {
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            uint64_t delta = g_demo_sched_stats_b.cores[c].completed_jobs -
                             g_demo_sched_stats_a.cores[c].completed_jobs;
            if (delta == 0ULL) {
                balanced_ok = false;
            }
        }
    }

    rc = first_err;
    if (rc == LITENPU_OK && (total_mismatches != 0u || !balanced_ok)) {
        rc = LITENPU_ERR_IO;
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=multicore_parallel_dispatch status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " jobs=");
        sb_put_u64(&sb, (uint64_t)k_jobs);
        sb_puts(&sb, " cores=");
        sb_put_u64(&sb, (uint64_t)num_cores);
        sb_puts(&sb, " mode=");
        sb_puts(&sb, concurrent_mode ? "concurrent" : "sequential_fallback");
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff_all);
        sb_puts(&sb, " core_jobs=[");
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            uint64_t delta = g_demo_sched_stats_b.cores[c].completed_jobs -
                             g_demo_sched_stats_a.cores[c].completed_jobs;
            if (c > 0u) {
                sb_putc(&sb, ',');
            }
            sb_put_u64(&sb, delta);
        }
        sb_putc(&sb, ']');
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Workload 3: `cnn_resnet_mobilenet_block` (SPATIAL2D | POINTWISE) ----------------------------- */

static DEMO_NOINLINE int demo_run_cnn_block(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary,
    bool                      *hw_executed_out)
{
    const uint32_t req_feat = LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    int rc;

    *hw_executed_out = hw_supported;

    if (!hw_supported) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=SKIPPED (feature gated, cpu_fallback=OK)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    rc = demo_load_fixture_model(dev, &g_fx_cnn, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block load failed", rc);
        return rc;
    }

    rc = demo_run_sync_job(dev, model, &g_fx_cnn, 0u, in_info, out_info, g_demo_cnn_out,
                           LITENPU_FALLBACK_AUTO_CPU, LITENPU_CORE_ANY, summary, true,
                           &max_diff, &mismatches);
    if (rc == LITENPU_OK) {
        summary->total_jobs_submitted += 1ULL;
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block exec failed", rc);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " ch=");
        sb_put_u64(&sb, (uint64_t)DEMO_CNN_CHANNELS);
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)g_fx_cnn.template_count);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Workload 4: `vit_attention_block` (TRANSFORMER | POINTWISE, GQA + Causal Softmax) ------------- */

static DEMO_NOINLINE int demo_run_vit_attention_block(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary,
    bool                      *hw_executed_out)
{
    const uint32_t req_feat = LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    int rc;

    *hw_executed_out = hw_supported;

    if (!hw_supported) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=vit_attention_block status=SKIPPED (feature gated, cpu_fallback=OK)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    rc = demo_load_fixture_model(dev, &g_fx_vit, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "vit_block load failed", rc);
        return rc;
    }

    rc = demo_run_sync_job(dev, model, &g_fx_vit, 0u, in_info, out_info, g_demo_vit_out,
                           LITENPU_FALLBACK_AUTO_CPU, LITENPU_CORE_ANY, summary, true,
                           &max_diff, &mismatches);
    if (rc == LITENPU_OK) {
        summary->total_jobs_submitted += 1ULL;
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "vit_block exec failed", rc);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=vit_attention_block status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " heads=");
        sb_put_u64(&sb, (uint64_t)DEMO_VIT_HEADS);
        sb_puts(&sb, " gqa=");
        sb_put_u64(&sb, (uint64_t)DEMO_VIT_GQA);
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)g_fx_vit.template_count);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Workload 5 (POST Benchmark): Tiled INT8 GEMM Sustained GOPS & 0-ULP Check -------------------- */

static DEMO_NOINLINE int demo_run_post_gemm_bench(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    litenpu_context_t *ctxs[DEMO_POST_GEMM_REPEATS];
    litenpu_async_handle_t handles[DEMO_POST_GEMM_REPEATS];
    litenpu_run_stats_t job_stats[DEMO_POST_GEMM_REPEATS];
    int wait_rc[DEMO_POST_GEMM_REPEATS];
    bool submitted[DEMO_POST_GEMM_REPEATS];
    demo_perf_mark_t mark;
    const uint32_t repeats = DEMO_POST_GEMM_REPEATS;
    uint32_t created = 0u;
    uint32_t rep;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    bool concurrent_mode;
    int rc = LITENPU_OK;
    int first_err = LITENPU_OK;

    (void)caps;
    if (repeats > DEMO_MAX_POST_JOBS) {
        return LITENPU_ERR_BOUNDS;
    }
    for (rep = 0u; rep < repeats; ++rep) {
        ctxs[rep] = NULL;
        demo_zero_bytes(&handles[rep], sizeof(handles[rep]));
        demo_zero_bytes(&job_stats[rep], sizeof(job_stats[rep]));
        wait_rc[rep] = LITENPU_OK;
        submitted[rep] = false;
    }

    rc = demo_load_fixture_model(dev, &g_fx_post_gemm, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_gemm_bench load failed", rc);
        return rc;
    }

    /* Create contexts and bind per-repeat tensor views outside the timed region. */
    for (rep = 0u; rep < repeats; ++rep) {
        rc = demo_create_ctx(model, LITENPU_FALLBACK_AUTO_CPU, 0u, &ctxs[rep]);
        if (rc != LITENPU_OK) {
            break;
        }
        ++created;
        rc = demo_bind_job_views(ctxs[rep], &g_fx_post_gemm, 0u, in_info, out_info,
                                 g_demo_post_gemm_out[rep]);
        if (rc != LITENPU_OK) {
            break;
        }
    }
    if (rc != LITENPU_OK && rc != LITENPU_ERR_POOL_EXHAUSTED &&
        rc != LITENPU_ERR_BUSY) {
        for (rep = 0u; rep < created; ++rep) {
            if (ctxs[rep] != NULL) {
                litenpu_context_destroy(ctxs[rep]);
                ctxs[rep] = NULL;
            }
        }
        litenpu_model_destroy(model);
        demo_log_rc(log_fn, log_ctx, "post_gemm_bench context create failed", rc);
        return rc;
    }

    concurrent_mode = (created == repeats);
    if (concurrent_mode) {
        int submit_rc = LITENPU_OK;

        /* Timed wall span: concurrent submit + wait only (no verify/stats/lifecycle). */
        demo_perf_begin(dev, summary->num_cores, &mark);
        for (rep = 0u; rep < repeats; ++rep) {
            submit_rc = litenpu_context_run_async(
                ctxs[rep], NULL, 0u, NULL, 0u, &handles[rep]);
            if (submit_rc != LITENPU_OK) {
                break;
            }
            submitted[rep] = true;
        }
        for (rep = 0u; rep < repeats; ++rep) {
            if (!submitted[rep]) {
                continue;
            }
            wait_rc[rep] = litenpu_context_wait(
                ctxs[rep], handles[rep], DEMO_WAIT_TIMEOUT_MS, &job_stats[rep]);
        }
        demo_perf_end(dev, &mark, summary);

        if (submit_rc != LITENPU_OK && first_err == LITENPU_OK) {
            first_err = submit_rc;
        }
        /* Drain bookkeeping, verification, and stats aggregation stay outside timed region. */
        for (rep = 0u; rep < repeats; ++rep) {
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;
            if (!submitted[rep]) {
                continue;
            }
            summary->total_jobs_submitted += 1ULL;
            if (wait_rc[rep] != LITENPU_OK) {
                demo_log_rc(log_fn, log_ctx, "post_gemm_bench wait failed", wait_rc[rep]);
                if (first_err == LITENPU_OK) {
                    first_err = wait_rc[rep];
                }
                continue;
            }
            demo_add_run_stats(summary, &job_stats[rep]);
            rc = demo_verify_outputs(&g_fx_post_gemm, g_demo_post_gemm_out[rep], 0u,
                                     summary, true, &job_diff, &job_mis);
            if (job_diff > max_diff) {
                max_diff = job_diff;
            }
            mismatches += job_mis;
            if (rc != LITENPU_OK && first_err == LITENPU_OK) {
                first_err = rc;
            }
        }
    } else {
        /* Pool-limited freestanding path: per-job timing excludes lifecycle/verify. */
        for (rep = 0u; rep < created; ++rep) {
            if (ctxs[rep] != NULL) {
                litenpu_context_destroy(ctxs[rep]);
                ctxs[rep] = NULL;
            }
        }
        created = 0u;
        for (rep = 0u; rep < repeats; ++rep) {
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;
            rc = demo_run_sync_job(dev, model, &g_fx_post_gemm, 0u, in_info, out_info,
                                   g_demo_post_gemm_out[rep], LITENPU_FALLBACK_AUTO_CPU, 0u,
                                   summary, true, &job_diff, &job_mis);
            if (rc != LITENPU_OK) {
                if (first_err == LITENPU_OK) {
                    first_err = rc;
                }
                continue;
            }
            summary->total_jobs_submitted += 1ULL;
            if (job_diff > max_diff) {
                max_diff = job_diff;
            }
            mismatches += job_mis;
        }
    }

    for (rep = 0u; rep < created; ++rep) {
        if (ctxs[rep] != NULL) {
            litenpu_context_destroy(ctxs[rep]);
            ctxs[rep] = NULL;
        }
    }
    rc = first_err;
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_gemm_bench exec failed", rc);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=post_gemm_gops_bench status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " shape=");
        sb_put_u64(&sb, (uint64_t)DEMO_POST_GEMM_M);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_POST_GEMM_N);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_POST_GEMM_K);
        sb_puts(&sb, "x");
        sb_put_u64(&sb, (uint64_t)repeats);
        sb_puts(&sb, " mode=");
        sb_puts(&sb, concurrent_mode ? "concurrent" : "sequential_fallback");
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)g_fx_post_gemm.template_count);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Workload 6 (POST LOWBIT Check): W4A8 INT4 GEMM (`LITENPU_FEAT_LOWBIT`) ----------------------- */

static DEMO_NOINLINE int demo_run_post_w4a8_gemm(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    bool has_lowbit = ((caps->feature_mask & LITENPU_FEAT_LOWBIT) != 0u);
    litenpu_model_t *model = NULL;
    litenpu_io_info_t in_info[DEMO_MAX_IO];
    litenpu_io_info_t out_info[DEMO_MAX_IO];
    litenpu_model_info_t minfo;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    int rc;

    if (!has_lowbit) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=post_w4a8_gemm status=SKIPPED (LOWBIT not in feature_mask)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    rc = demo_load_fixture_model(dev, &g_fx_post_w4, LITENPU_FALLBACK_AUTO_CPU,
                                 &model, in_info, out_info, &minfo);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm load failed", rc);
        return rc;
    }

    rc = demo_run_sync_job(dev, model, &g_fx_post_w4, 0u, in_info, out_info, g_demo_post_w4_out,
                           LITENPU_FALLBACK_AUTO_CPU, 0u, summary, true,
                           &max_diff, &mismatches);
    if (rc == LITENPU_OK) {
        summary->total_jobs_submitted += 1ULL;
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm exec failed", rc);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=post_w4a8_gemm status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " shape=");
        sb_put_u64(&sb, (uint64_t)DEMO_POST_W4_M);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_POST_W4_N);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_POST_W4_K);
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)g_fx_post_w4.template_count);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    litenpu_model_destroy(model);
    return rc;
}

/* Public Entrypoint (`litenpu_demo_run_all`) --------------------------------------------------- */

int litenpu_demo_run_all(
    litenpu_device_t       *dev,
    litenpu_demo_log_fn     log_fn,
    void                   *log_ctx,
    litenpu_demo_summary_t *summary_out)
{
    litenpu_demo_summary_t local_summary;
    litenpu_demo_summary_t *sum = (summary_out != NULL) ? summary_out : &local_summary;
    litenpu_core_caps_t caps;
    litenpu_device_stats_t dstats;
    uint32_t num_cores;
    uint32_t c;
    uint64_t npu_hz;
    const char *npu_hz_src = "unknown";
    int rc;
    int first_err = LITENPU_OK;
    bool hw_ran = false;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    npu_hz = demo_resolve_npu_hz(dev, log_fn, log_ctx, &npu_hz_src);

    demo_zero_bytes(sum, sizeof(*sum));
    demo_zero_bytes(&caps, sizeof(caps));
    demo_zero_bytes(&g_demo_sched_stats_a, sizeof(g_demo_sched_stats_a));
    demo_zero_bytes(&dstats, sizeof(dstats));

    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = litenpu_get_core_caps(dev, 0u, &caps);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "get_core_caps(0) failed", rc);
        return rc;
    }
    demo_normalize_caps(&caps);

    sum->num_cores    = num_cores;
    sum->feature_mask = caps.feature_mask;

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[LITENPU-POST] BIOS Hardware Power-On Self-Test | cores=");
        sb_put_u64(&sb, (uint64_t)num_cores);
        sb_puts(&sb, " feature_mask=");
        sb_put_hex32(&sb, caps.feature_mask);
        sb_puts(&sb, " tile=");
        sb_put_u64(&sb, (uint64_t)caps.tile_m);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)caps.tile_n);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)caps.tile_k);
        sb_puts(&sb, " pe=");
        sb_put_u64(&sb, (uint64_t)caps.simd_k);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)caps.lanes_n);
        sb_puts(&sb, " dma_bytes=");
        sb_put_u64(&sb, (uint64_t)caps.dma_bytes);
        sb_puts(&sb, " onchip_kb=");
        sb_put_u64(&sb, (uint64_t)caps.onchip_kb);
        sb_puts(&sb, " mem=");
        sb_puts(&sb, (caps.mem_is_device_local != 0u) ? "local" : "shared");
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    demo_emit_post_hw_details(dev, &caps, num_cores, log_fn, log_ctx);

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

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] timing_scope=inference_only (GOPS/duty elapsed excludes model load, context lifecycle, view binding, verification, stats)");
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    /* 1) mlp_gemm_chain (CORE_BASE) */
    rc = demo_run_mlp_gemm_chain(dev, &caps, log_fn, log_ctx, sum);
    if (rc == LITENPU_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    /* 2) multicore_parallel_dispatch (CORE_BASE) */
    rc = demo_run_multicore_parallel_dispatch(dev, &caps, num_cores, log_fn, log_ctx, sum);
    if (rc == LITENPU_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    /* 3) cnn_resnet_mobilenet_block (SPATIAL2D | POINTWISE) */
    hw_ran = false;
    rc = demo_run_cnn_block(dev, &caps, log_fn, log_ctx, sum, &hw_ran);
    if (!hw_ran && rc == LITENPU_OK) {
        sum->workloads_skipped += 1u;
    } else if (rc == LITENPU_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    /* 4) vit_attention_block (TRANSFORMER | POINTWISE) */
    hw_ran = false;
    rc = demo_run_vit_attention_block(dev, &caps, log_fn, log_ctx, sum, &hw_ran);
    if (!hw_ran && rc == LITENPU_OK) {
        sum->workloads_skipped += 1u;
    } else if (rc == LITENPU_OK) {
        sum->workloads_hw_passed += 1u;
    } else {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    /* 5) POST tiled INT8 GEMM sustained GOPS + 0-ULP benchmark */
    rc = demo_run_post_gemm_bench(dev, &caps, log_fn, log_ctx, sum);
    if (rc != LITENPU_OK) {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    /* 6) POST W4A8 INT4 GEMM check (when LITENPU_FEAT_LOWBIT is synthesized) */
    rc = demo_run_post_w4a8_gemm(dev, &caps, log_fn, log_ctx, sum);
    if (rc != LITENPU_OK) {
        sum->workloads_failed += 1u;
        if (first_err == LITENPU_OK) {
            first_err = rc;
        }
    }

    if (litenpu_get_sched_stats(dev, &g_demo_sched_stats_a) == LITENPU_OK) {
        for (c = 0u; c < 8u && c < num_cores; ++c) {
            sum->per_core_completed[c] = g_demo_sched_stats_a.cores[c].completed_jobs;
        }
    }
    if (litenpu_get_device_stats(dev, &dstats) == LITENPU_OK) {
        sum->peak_qdepth = dstats.peak_qdepth;
    }

    if (sum->elapsed_us > 0ULL) {
        uint64_t denom_us10 = sum->elapsed_us * 10ULL;
        if (sum->total_logical_ops > 0ULL) {
            uint64_t g_log = demo_udivmod64(sum->total_logical_ops, denom_us10, NULL);
            sum->measured_gops_x100 = (g_log > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)g_log;
        }
        if (sum->total_padded_ops > 0ULL) {
            uint64_t g_pad = demo_udivmod64(sum->total_padded_ops, denom_us10, NULL);
            sum->padded_gops_x100 = (g_pad > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)g_pad;
        }
    }
    if (sum->total_hw_cycles > 0ULL) {
        uint64_t st_x10    = demo_udivmod64(sum->total_stall_cycles * 1000ULL, sum->total_hw_cycles, NULL);
        uint64_t npu_mhz10 = demo_udivmod64(npu_hz, 100000ULL, NULL);
        sum->stall_pct_x10 = (st_x10 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)st_x10;
        if (npu_mhz10 > 0ULL && sum->total_logical_ops > 0ULL) {
            uint64_t g_busy = demo_udivmod64(sum->total_logical_ops * npu_mhz10,
                                             sum->total_hw_cycles * 100ULL, NULL);
            sum->busy_gops_x100 = (g_busy > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)g_busy;
        }
        if (sum->elapsed_us > 0ULL && npu_hz > 0ULL) {
            uint64_t busy_us_x10 = demo_udivmod64(sum->total_hw_cycles * 10000000ULL, npu_hz, NULL);
            uint64_t d_x10       = demo_udivmod64(busy_us_x10 * 100ULL, sum->elapsed_us, NULL);
            sum->duty_pct_x10    = (d_x10 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)d_x10;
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

    {
        bool post_ok = (first_err == LITENPU_OK &&
                        sum->workloads_failed == 0u &&
                        sum->max_ulp_diff == 0u &&
                        sum->workloads_hw_passed > 0u);
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[LITENPU-POST] BIOS SELFTEST: ");
        sb_puts(&sb, post_ok ? "PASS (0-ULP)" : "FAIL");
        sb_puts(&sb, " | ops=");
        sb_put_u64(&sb, sum->total_logical_ops);
        sb_puts(&sb, " hw_cyc=");
        sb_put_u64(&sb, sum->total_hw_cycles);
        sb_puts(&sb, " stall=");
        sb_put_fixed_x10(&sb, sum->stall_pct_x10);
        sb_puts(&sb, "% elapsed_us=");
        sb_put_u64(&sb, sum->elapsed_us);
        sb_puts(&sb, " | logical=");
        sb_put_fixed_x100(&sb, sum->measured_gops_x100);
        sb_puts(&sb, " GOPS padded=");
        sb_put_fixed_x100(&sb, sum->padded_gops_x100);
        sb_puts(&sb, " GOPS");
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[NPU-PERF] GOPS_wall=");
        sb_put_fixed_x100(&sb, sum->measured_gops_x100);
        sb_puts(&sb, " GOPS_busy=");
        sb_put_fixed_x100(&sb, sum->busy_gops_x100);
        sb_puts(&sb, " duty=");
        sb_put_fixed_x10(&sb, sum->duty_pct_x10);
        sb_puts(&sb, "% qdepth=");
        sb_put_u64(&sb, (uint64_t)sum->peak_qdepth);
        sb_puts(&sb, " npu_hz=");
        sb_put_u64(&sb, npu_hz);
        sb_puts(&sb, " npu_hz_src=");
        sb_puts(&sb, npu_hz_src);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    return first_err;
}
