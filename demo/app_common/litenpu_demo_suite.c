/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Cross-platform pure freestanding C99 demo workload & 0-ULP verification suite.
 * Zero libc headers (`<stdio.h>`, `<stdlib.h>`, `<string.h>`) and zero dynamic heap.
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

/* Compile-Time Constants & Static Scratch Descriptors (Zero `malloc`) -------------------------- */

#define DEMO_MAX_DESCS          512u
#define DEMO_MAX_RELOCS         64u
#define DEMO_MAX_PARALLEL_JOBS  (LITENPU_MAX_CORES * 2u)
#define DEMO_MAX_POST_JOBS      8u
#define DEMO_WAIT_TIMEOUT_MS    5000u

#define DEMO_POST_M             32u
#define DEMO_POST_N             128u
#define DEMO_POST_K             64u
#define DEMO_POST_REPEATS       4u

#define DEMO_W4_M               16u
#define DEMO_W4_N               32u
#define DEMO_W4_K               64u

#define DEMO_MLP_M              19u
#define DEMO_MLP_K1             48u
#define DEMO_MLP_N1             32u
#define DEMO_MLP_N2             16u

#define DEMO_MC_M               17u
#define DEMO_MC_K               32u
#define DEMO_MC_N               24u

#define DEMO_CNN_H              8u
#define DEMO_CNN_W              8u
#define DEMO_CNN_MAX_C          128u
#define DEMO_CNN_POOL_H         4u
#define DEMO_CNN_POOL_W         4u

#define DEMO_VIT_VOCAB          32u
#define DEMO_VIT_HEADS          4u
#define DEMO_VIT_KV_REPEAT      2u
#define DEMO_VIT_KV_HEADS       (DEMO_VIT_HEADS / DEMO_VIT_KV_REPEAT)
#define DEMO_VIT_SEQ            8u
#define DEMO_VIT_ROWS           (DEMO_VIT_HEADS * DEMO_VIT_SEQ)
#define DEMO_VIT_MAX_D          128u

#define DEMO_CNN_BUF_BYTES      (DEMO_CNN_H * DEMO_CNN_W * DEMO_CNN_MAX_C)
#define DEMO_VIT_BUF_BYTES      (DEMO_VIT_ROWS * DEMO_VIT_MAX_D)
#define DEMO_POST_BUF_BYTES     (DEMO_POST_M * DEMO_POST_N)
#define DEMO_CPU_BUF_BYTES \
    ((DEMO_CNN_BUF_BYTES >= DEMO_VIT_BUF_BYTES) ? \
     ((DEMO_CNN_BUF_BYTES >= DEMO_POST_BUF_BYTES) ? DEMO_CNN_BUF_BYTES : DEMO_POST_BUF_BYTES) : \
     ((DEMO_VIT_BUF_BYTES >= DEMO_POST_BUF_BYTES) ? DEMO_VIT_BUF_BYTES : DEMO_POST_BUF_BYTES))

#if defined(__GNUC__)
#define DEMO_NOINLINE __attribute__((noinline))
#else
#define DEMO_NOINLINE
#endif

/* Static `.bss` storage so stack frames stay small on bare-metal RV32 targets (8 KiB SRAM). */
#define DEMO_EPI_SCRATCH_MAX    256u
static litenpu_hw_tile_desc_t g_demo_descs[DEMO_MAX_DESCS];
static litenpu_graph_reloc_t  g_demo_relocs[DEMO_MAX_RELOCS];
static litenpu_sched_stats_t  g_demo_sched_stats_a;
static litenpu_sched_stats_t  g_demo_sched_stats_b;
static int32_t                g_demo_epi_bias[DEMO_EPI_SCRATCH_MAX];
static int32_t                g_demo_epi_mult[DEMO_EPI_SCRATCH_MAX];
static uint8_t                g_demo_epi_rshift[DEMO_EPI_SCRATCH_MAX];
static int8_t                 g_demo_epi_wzp[DEMO_EPI_SCRATCH_MAX];

/* CPU golden scratch buffers sized to fit the largest CNN/ViT/POST workload activation. */
static int8_t g_cpu_buf_a[DEMO_CPU_BUF_BYTES];
static int8_t g_cpu_buf_b[DEMO_CPU_BUF_BYTES];
static int8_t g_cpu_buf_c[DEMO_CPU_BUF_BYTES];
static int8_t g_cpu_buf_d[DEMO_CPU_BUF_BYTES];
static int8_t g_cpu_buf_e[DEMO_CPU_BUF_BYTES];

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
    uint32_t seq0[LITENPU_MAX_CORES];
    uint32_t num_cores;
} demo_perf_mark_t;

static uint64_t demo_resolve_npu_hz(void)
{
#ifdef LITENPU_DEMO_ALLOW_ENV_HZ
    const char *hz_env = getenv("LITENPU_NPU_HZ");
    if (hz_env != NULL && hz_env[0] != '\0') {
        char  *end = NULL;
        double parsed = strtod(hz_env, &end);
        if (end != hz_env && *end == '\0' && parsed >= 1000.0 && parsed < 1.0e13) {
            return (uint64_t)parsed;
        }
    }
#endif
    return LITENPU_DEMO_NPU_HZ;
}

static void demo_perf_begin(
    litenpu_device_t *dev,
    uint32_t          num_cores,
    demo_perf_mark_t *mark)
{
    uint32_t c;
    uint32_t n = (num_cores <= LITENPU_MAX_CORES) ? num_cores : LITENPU_MAX_CORES;
    bool has_reg = (dev != NULL && dev->ops != NULL && dev->ops->reg_read32 != NULL);
    mark->num_cores = n;
    for (c = 0u; c < n; ++c) {
        mark->seq0[c] = has_reg
            ? dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_COMPLETED_SEQ)
            : 0u;
    }
    mark->t0_us = (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL)
        ? dev->ops->now_us(dev->bctx)
        : 0ULL;
}

/* Sample completed idle cores before a subsequent submit overwrites or resets `PERF_CYCLES`. */
static void demo_perf_sample_idle_cores(
    litenpu_device_t       *dev,
    demo_perf_mark_t       *mark,
    litenpu_demo_summary_t *summary)
{
    uint32_t c;
    if (dev == NULL || dev->ops == NULL || dev->ops->reg_read32 == NULL) {
        return;
    }
    for (c = 0u; c < mark->num_cores; ++c) {
        uint32_t seq1 = dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_COMPLETED_SEQ);
        if (seq1 != mark->seq0[c]) {
            uint32_t cmdq_st = dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_STATUS);
            uint32_t wptr    = dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_WPTR);
            uint32_t rptr    = dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_RPTR);
            if ((cmdq_st & LITENPU_CMDQ_STATUS_BUSY) == 0u &&
                (cmdq_st & LITENPU_CMDQ_STATUS_IDLE) != 0u &&
                wptr == rptr) {
                summary->total_hw_cycles    += (uint64_t)dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_PERF_CYCLES);
                summary->total_stall_cycles += (uint64_t)dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_PERF_STALL_CYCLES);
                mark->seq0[c] = seq1;
            }
        }
    }
}

static int demo_wait_and_accum_perf(
    litenpu_device_t       *dev,
    litenpu_fence_t         fence,
    uint32_t                timeout_ms,
    demo_perf_mark_t       *mark,
    litenpu_demo_summary_t *summary)
{
    uint64_t job_hw  = 0ULL;
    uint64_t job_stl = 0ULL;
    int wrc = litenpu_wait_with_stats(dev, fence, timeout_ms, &job_hw, &job_stl);
    if (wrc == LITENPU_OK) {
        if (dev == NULL || dev->ops == NULL || dev->ops->reg_read32 == NULL) {
            summary->total_hw_cycles    += job_hw;
            summary->total_stall_cycles += job_stl;
        } else {
            demo_perf_sample_idle_cores(dev, mark, summary);
        }
    }
    return wrc;
}

static void demo_perf_end(
    litenpu_device_t       *dev,
    demo_perf_mark_t       *mark,
    litenpu_demo_summary_t *summary)
{
    uint64_t t1_us = (dev != NULL && dev->ops != NULL && dev->ops->now_us != NULL)
        ? dev->ops->now_us(dev->bctx)
        : mark->t0_us;
    uint32_t c;
    if (t1_us >= mark->t0_us) {
        summary->elapsed_us += (t1_us - mark->t0_us);
    }
    if (dev == NULL || dev->ops == NULL || dev->ops->reg_read32 == NULL) {
        return;
    }
    /* Sample any core whose sequence counter advanced and was not yet folded when idle. */
    for (c = 0u; c < mark->num_cores; ++c) {
        uint32_t seq1 = dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_CMDQ_COMPLETED_SEQ);
        if (seq1 != mark->seq0[c]) {
            summary->total_hw_cycles    += (uint64_t)dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_PERF_CYCLES);
            summary->total_stall_cycles += (uint64_t)dev->ops->reg_read32(dev->bctx, c, LITENPU_REG_PERF_STALL_CYCLES);
            mark->seq0[c] = seq1;
        }
    }
}

static void demo_accum_gemm_ops(
    const litenpu_core_caps_t *caps,
    uint32_t                   m,
    uint32_t                   n,
    uint32_t                   k,
    uint32_t                   repeats,
    litenpu_demo_summary_t    *summary)
{
    uint32_t mp = demo_align_up_u32(m, caps->tile_m);
    uint32_t np = demo_align_up_u32(n, caps->tile_n);
    uint32_t kp = demo_align_up_u32(k, caps->tile_k);
    summary->total_logical_ops += (uint64_t)repeats * 2ULL * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    summary->total_padded_ops  += (uint64_t)repeats * 2ULL * (uint64_t)mp * (uint64_t)np * (uint64_t)kp;
}

static int demo_verify_i8_0ulp(
    const int8_t           *hw,
    const int8_t           *ref,
    uint32_t                rows,
    uint32_t                cols,
    uint32_t                row_stride,
    litenpu_demo_summary_t *summary,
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
    return (mismatches == 0u) ? LITENPU_OK : LITENPU_ERR_IO;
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
        (void)litenpu_quantize_multiplier_f32(ch_mult, &m, &s);
        bias_out[i]   = (bias_range > 0) ? (int32_t)demo_rand_i8(rng, 100) * (bias_range / 100 + 1) : 0;
        mult_out[i]   = m;
        rshift_out[i] = s;
        w_zp_out[i]   = 0;
    }
}

static void demo_init_cpu_op(litenpu_cpu_op_desc_t *op, const litenpu_core_caps_t *caps)
{
    demo_zero_bytes(op, sizeof(*op));
    op->caps       = caps;
    op->batch      = 1u;
    op->in1_dtype  = LITENPU_DTYPE_INT8;
    op->in2_dtype  = LITENPU_DTYPE_INT8;
    op->w_dtype    = LITENPU_DTYPE_INT8;
    op->out_dtype  = LITENPU_DTYPE_INT8;
    op->clamp_min  = -128;
    op->clamp_max  = 127;
}

/* Workload 1: `mlp_gemm_chain` (CORE_BASE + optional SpaceID=7 On-Chip BRAM) -------------------- */

static DEMO_NOINLINE int demo_run_mlp_gemm_chain(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    int rc = LITENPU_OK;
    uint32_t rng = 0x13572468u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t in_stride  = demo_align_up_u32(DEMO_MLP_K1, align_k);
    uint32_t mid_stride = demo_align_up_u32(DEMO_MLP_N1, demo_max_u32(align_k, align_n));
    uint32_t out_stride = demo_align_up_u32(DEMO_MLP_N2, align_n);

    uint64_t in_bytes   = LITENPU_PAD64((uint64_t)DEMO_MLP_M * in_stride);
    uint64_t mid_bytes  = LITENPU_PAD64((uint64_t)DEMO_MLP_M * mid_stride);
    uint64_t out_bytes  = LITENPU_PAD64((uint64_t)DEMO_MLP_M * out_stride);
    uint64_t w1_bytes   = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, DEMO_MLP_N1, DEMO_MLP_K1));
    uint64_t w2_bytes   = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, DEMO_MLP_N2, DEMO_MLP_N1));
    uint64_t e1_bytes   = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, DEMO_MLP_N1, true));
    uint64_t e2_bytes   = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, DEMO_MLP_N2, true));

    bool use_onchip = (caps->onchip_bytes >= 4096ULL) && (mid_bytes <= caps->onchip_bytes);

    litenpu_bo_t *bo_in = NULL;
    litenpu_bo_t *bo_mid = NULL;
    litenpu_bo_t *bo_out = NULL;
    litenpu_bo_t *bo_w_root = NULL;
    litenpu_bo_t *bo_w1 = NULL;
    litenpu_bo_t *bo_w2 = NULL;
    litenpu_bo_t *bo_e_root = NULL;
    litenpu_bo_t *bo_e1 = NULL;
    litenpu_bo_t *bo_e2 = NULL;

    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t builder;
    litenpu_gemm_params_t g1;
    litenpu_gemm_params_t g2;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    litenpu_cpu_op_desc_t cpu_op;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;

    if (use_onchip) {
        (void)litenpu_onchip_reset(dev, 0u);
        if (litenpu_onchip_avail_bytes(dev, 0u) < mid_bytes) {
            use_onchip = false;
        }
    }

    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_bytes, &bo_in);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_bytes, &bo_out);
    }
    if (rc == LITENPU_OK) {
        if (use_onchip) {
            rc = litenpu_onchip_alloc(dev, 0u, mid_bytes, &bo_mid);
        } else {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, mid_bytes, &bo_mid);
        }
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w1_bytes + w2_bytes, &bo_w_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_w_root, 0ULL, w1_bytes, &bo_w1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_w_root, w1_bytes, w2_bytes, &bo_w2);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, e1_bytes + e2_bytes, &bo_e_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, 0ULL, e1_bytes, &bo_e1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, e1_bytes, e2_bytes, &bo_e2);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litenpu_bo_host_ptr(bo_in), (size_t)in_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_out), (size_t)out_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_w_root), (size_t)(w1_bytes + w2_bytes));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_e_root), (size_t)(e1_bytes + e2_bytes));

    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_in), DEMO_MLP_M, DEMO_MLP_K1, in_stride, 32, &rng);

    demo_fill_i8_matrix(g_raw_w1, DEMO_MLP_N1, DEMO_MLP_K1, DEMO_MLP_K1, 32, &rng);
    rc = litenpu_pack_weights_i8(caps, g_raw_w1, DEMO_MLP_N1, DEMO_MLP_K1,
                                 litenpu_bo_host_ptr(bo_w1), w1_bytes, NULL);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack w1 failed", rc);
        goto cleanup;
    }

    demo_fill_i8_matrix(g_raw_w3, DEMO_MLP_N2, DEMO_MLP_N1, DEMO_MLP_N1, 32, &rng);
    rc = litenpu_pack_weights_i8(caps, g_raw_w3, DEMO_MLP_N2, DEMO_MLP_N1,
                                 litenpu_bo_host_ptr(bo_w2), w2_bytes, NULL);
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack w2 failed", rc);
        goto cleanup;
    }

    demo_fill_epi_arrays(DEMO_MLP_N1, 0.02f, 400,
                         g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
    rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                               DEMO_MLP_N1, true,
                               litenpu_bo_host_ptr(bo_e1), e1_bytes);
    if (rc == LITENPU_OK) {
        demo_fill_epi_arrays(DEMO_MLP_N2, 0.025f, 300,
                             g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
        rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                   DEMO_MLP_N2, true,
                                   litenpu_bo_host_ptr(bo_e2), e2_bytes);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain pack epi failed", rc);
        goto cleanup;
    }

    rc = litenpu_bo_sync(dev, bo_in, LITENPU_SYNC_TO_DEV);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_w_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_e_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain sync_to_dev failed", rc);
        goto cleanup;
    }

    rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
    }
    if (rc != LITENPU_OK) {
        goto cleanup;
    }

    demo_zero_bytes(&g1, sizeof(g1));
    g1.input          = litenpu_ptr_bo(bo_in, 0ULL);
    g1.weights        = litenpu_ptr_bo(bo_w1, 0ULL);
    g1.epilogue       = litenpu_ptr_bo(bo_e1, 0ULL);
    g1.output         = litenpu_ptr_bo(bo_mid, 0ULL);
    g1.lut            = litenpu_ptr_null();
    g1.m              = DEMO_MLP_M;
    g1.n              = DEMO_MLP_N1;
    g1.k              = DEMO_MLP_K1;
    g1.in_row_stride  = in_stride;
    g1.out_row_stride = mid_stride;
    g1.in_dtype       = LITENPU_DTYPE_INT8;
    g1.w_dtype        = LITENPU_DTYPE_INT8;
    g1.out_dtype      = LITENPU_DTYPE_INT8;
    g1.clamp_min      = -128;
    g1.clamp_max      = 127;
    g1.per_channel    = true;

    demo_zero_bytes(&g2, sizeof(g2));
    g2.input          = litenpu_ptr_bo(bo_mid, 0ULL);
    g2.weights        = litenpu_ptr_bo(bo_w2, 0ULL);
    g2.epilogue       = litenpu_ptr_bo(bo_e2, 0ULL);
    g2.output         = litenpu_ptr_bo(bo_out, 0ULL);
    g2.lut            = litenpu_ptr_null();
    g2.m              = DEMO_MLP_M;
    g2.n              = DEMO_MLP_N2;
    g2.k              = DEMO_MLP_N1;
    g2.in_row_stride  = mid_stride;
    g2.out_row_stride = out_stride;
    g2.in_dtype       = LITENPU_DTYPE_INT8;
    g2.w_dtype        = LITENPU_DTYPE_INT8;
    g2.out_dtype      = LITENPU_DTYPE_INT8;
    g2.clamp_min      = -128;
    g2.clamp_max      = 127;
    g2.per_channel    = true;

    rc = litenpu_emit_gemm(&builder, &g1);
    if (rc == LITENPU_OK) {
        rc = litenpu_emit_gemm(&builder, &g2);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain build failed", rc);
        goto cleanup;
    }

    litenpu_binding_init(&bt);
    rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in);
    if (rc == LITENPU_OK) {
        rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_w_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_e_root);
    }
    if (rc == LITENPU_OK) {
        if (use_onchip) {
            rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_ONCHIP, bo_mid);
        } else {
            rc = litenpu_binding_set_bo(&bt, LITENPU_SPACE_ARENA, bo_mid);
        }
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain bind failed", rc);
        goto cleanup;
    }

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    {
        demo_perf_mark_t mark;
        demo_perf_begin(dev, summary->num_cores, &mark);
        rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
        if (rc == LITENPU_OK) {
            summary->total_jobs_submitted += 1ULL;
            rc = demo_wait_and_accum_perf(dev, fence, DEMO_WAIT_TIMEOUT_MS, &mark, summary);
        }
        demo_perf_end(dev, &mark, summary);
    }
    if (rc == LITENPU_OK) {
        demo_accum_gemm_ops(caps, DEMO_MLP_M, DEMO_MLP_N1, DEMO_MLP_K1, 1u, summary);
        demo_accum_gemm_ops(caps, DEMO_MLP_M, DEMO_MLP_N2, DEMO_MLP_N1, 1u, summary);
        rc = litenpu_bo_sync(dev, bo_out, LITENPU_SYNC_FROM_DEV);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain exec failed", rc);
        goto cleanup;
    }

    if (mid_bytes > (uint64_t)sizeof(g_cpu_buf_a) || out_bytes > (uint64_t)sizeof(g_cpu_buf_b)) {
        rc = LITENPU_ERR_BOUNDS;
        demo_log_rc(log_fn, log_ctx, "mlp_gemm_chain cpu buf bounds", rc);
        goto cleanup;
    }

    demo_zero_bytes(g_cpu_buf_a, (size_t)mid_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)out_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITENPU_OP_GEMM;
    cpu_op.in1            = litenpu_bo_host_ptr(bo_in);
    cpu_op.weights        = litenpu_bo_host_ptr(bo_w1);
    cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e1);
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
    rc = litenpu_cpu_exec_op(&cpu_op);
    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_GEMM;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.weights        = litenpu_bo_host_ptr(bo_w2);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e2);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }
    if (rc == LITENPU_OK) {
        rc = demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out), g_cpu_buf_b,
                                 DEMO_MLP_M, DEMO_MLP_N2, out_stride, summary, &max_diff, &mismatches);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=mlp_gemm_chain status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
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
    (void)litenpu_bo_free(dev, bo_e2);
    (void)litenpu_bo_free(dev, bo_e1);
    (void)litenpu_bo_free(dev, bo_e_root);
    (void)litenpu_bo_free(dev, bo_w2);
    (void)litenpu_bo_free(dev, bo_w1);
    (void)litenpu_bo_free(dev, bo_w_root);
    (void)litenpu_bo_free(dev, bo_mid);
    if (use_onchip) {
        (void)litenpu_onchip_reset(dev, 0u);
    }
    (void)litenpu_bo_free(dev, bo_out);
    (void)litenpu_bo_free(dev, bo_in);
    return rc;
}

/* Workload 2: `multicore_parallel_dispatch` (CORE_BASE + OP_SET_BASE + Load Balancing) ------- */

static DEMO_NOINLINE int demo_run_multicore_parallel_dispatch(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    uint32_t                   num_cores,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    int rc = LITENPU_OK;
    uint32_t rng = 0x2468ACE1u;
    uint32_t k_jobs = (num_cores >= 2u) ? (num_cores * 2u) : 2u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t in_stride  = demo_align_up_u32(DEMO_MC_K, align_k);
    uint32_t out_stride = demo_align_up_u32(DEMO_MC_N, align_n);
    uint64_t in_bytes   = LITENPU_PAD64((uint64_t)DEMO_MC_M * in_stride);
    uint64_t out_bytes  = LITENPU_PAD64((uint64_t)DEMO_MC_M * out_stride);
    uint64_t w_bytes    = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, DEMO_MC_N, DEMO_MC_K));
    uint64_t e_bytes    = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, DEMO_MC_N, true));

    litenpu_bo_t *bo_w = NULL;
    litenpu_bo_t *bo_e = NULL;
    litenpu_bo_t *bo_in[DEMO_MAX_PARALLEL_JOBS];
    litenpu_bo_t *bo_out[DEMO_MAX_PARALLEL_JOBS];
    litenpu_fence_t fences[DEMO_MAX_PARALLEL_JOBS];

    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t builder;
    litenpu_gemm_params_t gp;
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

    rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_bytes, &bo_w);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, e_bytes, &bo_e);
    }
    for (j = 0u; j < k_jobs && rc == LITENPU_OK; ++j) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_bytes, &bo_in[j]);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_bytes, &bo_out[j]);
        }
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litenpu_bo_host_ptr(bo_w), (size_t)w_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_e), (size_t)e_bytes);

    demo_fill_i8_matrix(g_raw_w1, DEMO_MC_N, DEMO_MC_K, DEMO_MC_K, 32, &rng);
    rc = litenpu_pack_weights_i8(caps, g_raw_w1, DEMO_MC_N, DEMO_MC_K,
                                 litenpu_bo_host_ptr(bo_w), w_bytes, NULL);
    if (rc == LITENPU_OK) {
        demo_fill_epi_arrays(DEMO_MC_N, 0.025f, 350,
                             g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
        rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                   DEMO_MC_N, true,
                                   litenpu_bo_host_ptr(bo_e), e_bytes);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_w, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_e, LITENPU_SYNC_TO_DEV);
    }
    for (j = 0u; j < k_jobs && rc == LITENPU_OK; ++j) {
        demo_zero_bytes(litenpu_bo_host_ptr(bo_in[j]), (size_t)in_bytes);
        demo_zero_bytes(litenpu_bo_host_ptr(bo_out[j]), (size_t)out_bytes);
        demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_in[j]), DEMO_MC_M, DEMO_MC_K, in_stride, 32, &rng);
        rc = litenpu_bo_sync(dev, bo_in[j], LITENPU_SYNC_TO_DEV);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore setup failed", rc);
        goto cleanup;
    }

    /* Record ONE position-independent graph; each job rebinds SPACE_INPUT/SPACE_OUTPUT via OP_SET_BASE. */
    rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
    }
    if (rc != LITENPU_OK) {
        goto cleanup;
    }

    demo_zero_bytes(&gp, sizeof(gp));
    gp.input          = litenpu_ptr_ref((uint8_t)LITENPU_SPACE_INPUT, 0ULL);
    gp.weights        = litenpu_ptr_bo(bo_w, 0ULL);
    gp.epilogue       = litenpu_ptr_bo(bo_e, 0ULL);
    gp.output         = litenpu_ptr_ref((uint8_t)LITENPU_SPACE_OUTPUT, 0ULL);
    gp.lut            = litenpu_ptr_null();
    gp.m              = DEMO_MC_M;
    gp.n              = DEMO_MC_N;
    gp.k              = DEMO_MC_K;
    gp.in_row_stride  = in_stride;
    gp.out_row_stride = out_stride;
    gp.in_dtype       = LITENPU_DTYPE_INT8;
    gp.w_dtype        = LITENPU_DTYPE_INT8;
    gp.out_dtype      = LITENPU_DTYPE_INT8;
    gp.clamp_min      = -128;
    gp.clamp_max      = 127;
    gp.per_channel    = true;

    rc = litenpu_emit_gemm(&builder, &gp);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "multicore build failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(&g_demo_sched_stats_a, sizeof(g_demo_sched_stats_a));
    demo_zero_bytes(&g_demo_sched_stats_b, sizeof(g_demo_sched_stats_b));
    (void)litenpu_get_sched_stats(dev, &g_demo_sched_stats_a);

    /* Submit all K jobs concurrently BEFORE waiting on any fence. */
    {
        demo_perf_mark_t mark;
        uint32_t submitted_count = 0u;
        demo_perf_begin(dev, summary->num_cores, &mark);
        for (j = 0u; j < k_jobs; ++j) {
            litenpu_binding_table_t bt;
            litenpu_submit_opts_t opts;
            demo_perf_sample_idle_cores(dev, &mark, summary);
            litenpu_binding_init(&bt);
            (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_w);
            (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_e);
            (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in[j]);
            (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out[j]);
            litenpu_submit_opts_init_default(&opts);
            opts.preferred_core = LITENPU_CORE_ANY;

            rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fences[j]);
            if (rc != LITENPU_OK) {
                demo_log_rc(log_fn, log_ctx, "multicore submit failed", rc);
                break;
            }
            submitted_count += 1u;
            summary->total_jobs_submitted += 1ULL;
            demo_perf_sample_idle_cores(dev, &mark, summary);
        }

        /* Drain ALL submitted fences even on mid-loop failure to prevent DMA UAF in cleanup. */
        for (j = 0u; j < submitted_count; ++j) {
            int wrc = demo_wait_and_accum_perf(dev, fences[j], DEMO_WAIT_TIMEOUT_MS, &mark, summary);
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            }
        }
        demo_perf_end(dev, &mark, summary);
    }
    if (rc == LITENPU_OK) {
        demo_accum_gemm_ops(caps, DEMO_MC_M, DEMO_MC_N, DEMO_MC_K, k_jobs, summary);
    }
    for (j = 0u; j < k_jobs && rc == LITENPU_OK; ++j) {
        rc = litenpu_bo_sync(dev, bo_out[j], LITENPU_SYNC_FROM_DEV);
        if (rc == LITENPU_OK) {
            litenpu_cpu_op_desc_t cpu_op;
            uint32_t job_diff = 0u;
            uint32_t job_mis = 0u;

            if (out_bytes > (uint64_t)sizeof(g_cpu_buf_a)) {
                rc = LITENPU_ERR_BOUNDS;
                demo_log_rc(log_fn, log_ctx, "multicore cpu buf bounds", rc);
                break;
            }

            demo_zero_bytes(g_cpu_buf_a, (size_t)out_bytes);
            demo_init_cpu_op(&cpu_op, caps);
            cpu_op.op_type        = LITENPU_OP_GEMM;
            cpu_op.in1            = litenpu_bo_host_ptr(bo_in[j]);
            cpu_op.weights        = litenpu_bo_host_ptr(bo_w);
            cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e);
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
            rc = litenpu_cpu_exec_op(&cpu_op);
            if (rc == LITENPU_OK) {
                (void)demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out[j]), g_cpu_buf_a,
                                          DEMO_MC_M, DEMO_MC_N, out_stride, summary, &job_diff, &job_mis);
                if (job_diff > max_diff_all) {
                    max_diff_all = job_diff;
                }
                total_mismatches += job_mis;
            }
        }
    }

    (void)litenpu_get_sched_stats(dev, &g_demo_sched_stats_b);
    if (num_cores >= 2u) {
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            uint64_t delta = g_demo_sched_stats_b.cores[c].completed_jobs - g_demo_sched_stats_a.cores[c].completed_jobs;
            if (delta == 0ULL) {
                balanced_ok = false;
            }
        }
    }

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
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff_all);
        sb_puts(&sb, " core_jobs=[");
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            uint64_t delta = g_demo_sched_stats_b.cores[c].completed_jobs - g_demo_sched_stats_a.cores[c].completed_jobs;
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
        (void)litenpu_bo_free(dev, bo_out[j]);
        (void)litenpu_bo_free(dev, bo_in[j]);
    }
    (void)litenpu_bo_free(dev, bo_e);
    (void)litenpu_bo_free(dev, bo_w);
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
    int rc = LITENPU_OK;
    const uint32_t req_feat = LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    uint32_t rng = 0x369CF147u;

    uint32_t c_align = demo_max_u32(demo_max_u32(caps->tile_k, caps->tile_n), caps->dma_bytes);
    uint32_t channels = demo_align_up_u32(16u, c_align);
    if (channels > DEMO_CNN_MAX_C) {
        demo_strbuf_t sb;
        *hw_executed_out = false;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=SKIPPED (alignment exceeds static scratch)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    uint64_t act_bytes  = LITENPU_PAD64((uint64_t)DEMO_CNN_H * DEMO_CNN_W * channels);
    uint64_t pool_bytes = LITENPU_PAD64((uint64_t)DEMO_CNN_POOL_H * DEMO_CNN_POOL_W * channels);
    uint64_t w1_bytes   = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, channels, 9u * channels));
    uint64_t w2_bytes   = LITENPU_PAD64(litenpu_packed_dwconv_weights_bytes(caps, channels, 3u, 3u));
    uint64_t w3_bytes   = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, channels, channels));
    uint64_t e_ch_bytes = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, channels, true));
    uint64_t e_add_bytes = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, 2u, true));
    uint64_t e_avg_bytes = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, 1u, false));

    litenpu_bo_t *bo_in = NULL;
    litenpu_bo_t *bo_out = NULL;
    litenpu_bo_t *bo_arena = NULL;
    litenpu_bo_t *bo_t1 = NULL;
    litenpu_bo_t *bo_t2 = NULL;
    litenpu_bo_t *bo_t3 = NULL;
    litenpu_bo_t *bo_w_root = NULL;
    litenpu_bo_t *bo_w1 = NULL;
    litenpu_bo_t *bo_w2 = NULL;
    litenpu_bo_t *bo_w3 = NULL;
    litenpu_bo_t *bo_e_root = NULL;
    litenpu_bo_t *bo_e1 = NULL;
    litenpu_bo_t *bo_e2 = NULL;
    litenpu_bo_t *bo_e3 = NULL;
    litenpu_bo_t *bo_e_add = NULL;
    litenpu_bo_t *bo_e_avg = NULL;

    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    litenpu_cpu_op_desc_t cpu_op;

    *hw_executed_out = hw_supported;

    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, act_bytes, &bo_in);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, pool_bytes, &bo_out);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, act_bytes * 3ULL, &bo_arena);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, 0ULL, act_bytes, &bo_t1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, act_bytes, act_bytes, &bo_t2);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, act_bytes * 2ULL, act_bytes, &bo_t3);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w1_bytes + w2_bytes + w3_bytes, &bo_w_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_w_root, 0ULL, w1_bytes, &bo_w1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_w_root, w1_bytes, w2_bytes, &bo_w2);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_w_root, w1_bytes + w2_bytes, w3_bytes, &bo_w3);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV,
                              (e_ch_bytes * 3ULL) + e_add_bytes + e_avg_bytes, &bo_e_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, 0ULL, e_ch_bytes, &bo_e1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, e_ch_bytes, e_ch_bytes, &bo_e2);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, e_ch_bytes * 2ULL, e_ch_bytes, &bo_e3);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, e_ch_bytes * 3ULL, e_add_bytes, &bo_e_add);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, (e_ch_bytes * 3ULL) + e_add_bytes, e_avg_bytes, &bo_e_avg);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litenpu_bo_host_ptr(bo_in), (size_t)act_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_out), (size_t)pool_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_arena), (size_t)(act_bytes * 3ULL));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_w_root), (size_t)(w1_bytes + w2_bytes + w3_bytes));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_e_root), (size_t)((e_ch_bytes * 3ULL) + e_add_bytes + e_avg_bytes));

    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_in), DEMO_CNN_H * DEMO_CNN_W, channels, channels, 32, &rng);
    demo_fill_i8_matrix(g_raw_w1, channels, 9u * channels, 9u * channels, 24, &rng);
    demo_fill_i8_matrix(g_raw_w2, channels, 9u, 9u, 24, &rng);
    demo_fill_i8_matrix(g_raw_w3, channels, channels, channels, 24, &rng);

    rc = litenpu_pack_weights_i8(caps, g_raw_w1, channels, 9u * channels,
                                 litenpu_bo_host_ptr(bo_w1), w1_bytes, NULL);
    if (rc == LITENPU_OK) {
        rc = litenpu_pack_dwconv_weights_i8(caps, g_raw_w2, channels, 3u, 3u, 0,
                                            litenpu_bo_host_ptr(bo_w2), w2_bytes);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_pack_weights_i8(caps, g_raw_w3, channels, channels,
                                     litenpu_bo_host_ptr(bo_w3), w3_bytes, NULL);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block pack weights failed", rc);
        goto cleanup;
    }

    demo_fill_epi_arrays(channels, 0.01f, 200,
                         g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
    rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                               channels, true,
                               litenpu_bo_host_ptr(bo_e1), e_ch_bytes);
    if (rc == LITENPU_OK) {
        demo_fill_epi_arrays(channels, 0.04f, 200,
                             g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
        rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                   channels, true,
                                   litenpu_bo_host_ptr(bo_e2), e_ch_bytes);
    }
    if (rc == LITENPU_OK) {
        demo_fill_epi_arrays(channels, 0.02f, 200,
                             g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
        rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                   channels, true,
                                   litenpu_bo_host_ptr(bo_e3), e_ch_bytes);
    }
    if (rc == LITENPU_OK) {
        int32_t add_b[2] = {0, 0};
        int32_t add_m[2];
        uint8_t add_s[2];
        int8_t  add_z[2] = {0, 0};
        (void)litenpu_quantize_multiplier_f32(0.5f, &add_m[0], &add_s[0]);
        add_m[1] = add_m[0];
        add_s[1] = add_s[0];
        rc = litenpu_pack_epilogue(caps, add_b, add_m, add_s, add_z, 2u, true,
                                   litenpu_bo_host_ptr(bo_e_add), e_add_bytes);
    }
    if (rc == LITENPU_OK) {
        int32_t avg_b = 0;
        int32_t avg_m = 0;
        uint8_t avg_s = 0u;
        int8_t  avg_z = 0;
        (void)litenpu_quantize_multiplier_f32(0.25f, &avg_m, &avg_s);
        rc = litenpu_pack_epilogue(caps, &avg_b, &avg_m, &avg_s, &avg_z, 1u, false,
                                   litenpu_bo_host_ptr(bo_e_avg), e_avg_bytes);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "cnn_block pack epilogue failed", rc);
        goto cleanup;
    }

    /* Compute CPU golden reference chain across all 5 stages. */
    if (act_bytes > (uint64_t)sizeof(g_cpu_buf_d) ||
        act_bytes > (uint64_t)sizeof(g_cpu_buf_e) ||
        act_bytes > (uint64_t)sizeof(g_cpu_buf_a) ||
        act_bytes > (uint64_t)sizeof(g_cpu_buf_b) ||
        pool_bytes > (uint64_t)sizeof(g_cpu_buf_c)) {
        rc = LITENPU_ERR_BOUNDS;
        demo_log_rc(log_fn, log_ctx, "cnn_block cpu buf bounds", rc);
        goto cleanup;
    }

    demo_zero_bytes(g_cpu_buf_d, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_e, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_a, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)act_bytes);
    demo_zero_bytes(g_cpu_buf_c, (size_t)pool_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITENPU_OP_CONV2D;
    cpu_op.in1            = litenpu_bo_host_ptr(bo_in);
    cpu_op.weights        = litenpu_bo_host_ptr(bo_w1);
    cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e1);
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
    rc = litenpu_cpu_exec_op(&cpu_op);

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_DEPTHWISE_CONV2D;
        cpu_op.in1            = g_cpu_buf_d;
        cpu_op.weights        = litenpu_bo_host_ptr(bo_w2);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e2);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_CONV2D;
        cpu_op.in1            = g_cpu_buf_e;
        cpu_op.weights        = litenpu_bo_host_ptr(bo_w3);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e3);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_ELEMWISE_ADD;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.in2            = litenpu_bo_host_ptr(bo_in);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_add);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_AVGPOOL2D;
        cpu_op.in1            = g_cpu_buf_b;
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_avg);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc != LITENPU_OK) {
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

    rc = litenpu_bo_sync(dev, bo_in, LITENPU_SYNC_TO_DEV);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_w_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_e_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc != LITENPU_OK) {
        goto cleanup;
    }

    {
        litenpu_cmd_graph_t graph;
        litenpu_cmd_builder_t builder;
        litenpu_conv2d_params_t c1;
        litenpu_dwconv2d_params_t dw;
        litenpu_conv2d_params_t c3;
        litenpu_elemwise_params_t ew;
        litenpu_pool2d_params_t pl;
        litenpu_binding_table_t bt;
        litenpu_submit_opts_t opts;
        litenpu_fence_t fence;

        rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
        }
        if (rc != LITENPU_OK) {
            goto cleanup;
        }

        demo_zero_bytes(&c1, sizeof(c1));
        c1.input        = litenpu_ptr_bo(bo_in, 0ULL);
        c1.weights      = litenpu_ptr_bo(bo_w1, 0ULL);
        c1.epilogue     = litenpu_ptr_bo(bo_e1, 0ULL);
        c1.output       = litenpu_ptr_bo(bo_t1, 0ULL);
        c1.lut          = litenpu_ptr_null();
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
        c1.in_dtype     = LITENPU_DTYPE_INT8;
        c1.w_dtype      = LITENPU_DTYPE_INT8;
        c1.out_dtype    = LITENPU_DTYPE_INT8;
        c1.clamp_min    = -128;
        c1.clamp_max    = 127;
        c1.per_channel  = true;

        demo_zero_bytes(&dw, sizeof(dw));
        dw.input        = litenpu_ptr_bo(bo_t1, 0ULL);
        dw.weights      = litenpu_ptr_bo(bo_w2, 0ULL);
        dw.epilogue     = litenpu_ptr_bo(bo_e2, 0ULL);
        dw.output       = litenpu_ptr_bo(bo_t2, 0ULL);
        dw.lut          = litenpu_ptr_null();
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
        dw.in_dtype     = LITENPU_DTYPE_INT8;
        dw.w_dtype      = LITENPU_DTYPE_INT8;
        dw.out_dtype    = LITENPU_DTYPE_INT8;
        dw.clamp_min    = -128;
        dw.clamp_max    = 127;
        dw.per_channel  = true;

        demo_zero_bytes(&c3, sizeof(c3));
        c3.input        = litenpu_ptr_bo(bo_t2, 0ULL);
        c3.weights      = litenpu_ptr_bo(bo_w3, 0ULL);
        c3.epilogue     = litenpu_ptr_bo(bo_e3, 0ULL);
        c3.output       = litenpu_ptr_bo(bo_t3, 0ULL);
        c3.lut          = litenpu_ptr_null();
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
        c3.in_dtype     = LITENPU_DTYPE_INT8;
        c3.w_dtype      = LITENPU_DTYPE_INT8;
        c3.out_dtype    = LITENPU_DTYPE_INT8;
        c3.clamp_min    = -128;
        c3.clamp_max    = 127;
        c3.per_channel  = true;

        demo_zero_bytes(&ew, sizeof(ew));
        ew.in1            = litenpu_ptr_bo(bo_t3, 0ULL);
        ew.in2            = litenpu_ptr_bo(bo_in, 0ULL);
        ew.epilogue       = litenpu_ptr_bo(bo_e_add, 0ULL);
        ew.output         = litenpu_ptr_bo(bo_t1, 0ULL);
        ew.lut            = litenpu_ptr_null();
        ew.num_rows       = DEMO_CNN_H * DEMO_CNN_W;
        ew.channels       = channels;
        ew.in1_row_stride = channels;
        ew.in2_row_stride = channels;
        ew.out_row_stride = channels;
        ew.is_mul         = false;
        ew.in1_dtype      = LITENPU_DTYPE_INT8;
        ew.in2_dtype      = LITENPU_DTYPE_INT8;
        ew.out_dtype      = LITENPU_DTYPE_INT8;
        ew.clamp_min      = -128;
        ew.clamp_max      = 127;

        demo_zero_bytes(&pl, sizeof(pl));
        pl.input        = litenpu_ptr_bo(bo_t1, 0ULL);
        pl.epilogue     = litenpu_ptr_bo(bo_e_avg, 0ULL);
        pl.output       = litenpu_ptr_bo(bo_out, 0ULL);
        pl.lut          = litenpu_ptr_null();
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
        pl.in_dtype     = LITENPU_DTYPE_INT8;
        pl.out_dtype    = LITENPU_DTYPE_INT8;
        pl.clamp_min    = -128;
        pl.clamp_max    = 127;

        rc = litenpu_emit_conv2d(&builder, &c1);
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_dwconv2d(&builder, &dw);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_conv2d(&builder, &c3);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_elemwise(&builder, &ew);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_pool2d(&builder, &pl);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_graph_finalize(&graph, true);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "cnn_block build failed", rc);
            goto cleanup;
        }

        litenpu_binding_init(&bt);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_ARENA, bo_arena);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_w_root);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_e_root);

        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = LITENPU_CORE_ANY;
        {
            demo_perf_mark_t mark;
            demo_perf_begin(dev, summary->num_cores, &mark);
            rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
            if (rc == LITENPU_OK) {
                summary->total_jobs_submitted += 1ULL;
                rc = demo_wait_and_accum_perf(dev, fence, DEMO_WAIT_TIMEOUT_MS, &mark, summary);
            }
            demo_perf_end(dev, &mark, summary);
        }
        if (rc == LITENPU_OK) {
            uint32_t m_hw = (uint32_t)DEMO_CNN_H * (uint32_t)DEMO_CNN_W;
            uint32_t mp   = demo_align_up_u32(m_hw, caps->tile_m);
            uint32_t cp   = demo_align_up_u32(channels, caps->tile_n);
            uint32_t k1p  = demo_align_up_u32(9u * channels, caps->tile_k);
            uint32_t k3p  = demo_align_up_u32(channels, caps->tile_k);
            summary->total_logical_ops += 2ULL * (uint64_t)m_hw * (uint64_t)channels * (uint64_t)(9u * channels);
            summary->total_padded_ops  += 2ULL * (uint64_t)mp * (uint64_t)cp * (uint64_t)k1p;
            summary->total_logical_ops += 2ULL * (uint64_t)m_hw * (uint64_t)channels * 9ULL;
            summary->total_padded_ops  += 2ULL * (uint64_t)mp * (uint64_t)cp * 9ULL;
            summary->total_logical_ops += 2ULL * (uint64_t)m_hw * (uint64_t)channels * (uint64_t)channels;
            summary->total_padded_ops  += 2ULL * (uint64_t)mp * (uint64_t)cp * (uint64_t)k3p;
            summary->total_logical_ops += (uint64_t)m_hw * (uint64_t)channels;
            summary->total_padded_ops  += (uint64_t)m_hw * (uint64_t)channels;
            summary->total_logical_ops += (uint64_t)DEMO_CNN_POOL_H * (uint64_t)DEMO_CNN_POOL_W * (uint64_t)channels;
            summary->total_padded_ops  += (uint64_t)DEMO_CNN_POOL_H * (uint64_t)DEMO_CNN_POOL_W * (uint64_t)channels;
            rc = litenpu_bo_sync(dev, bo_out, LITENPU_SYNC_FROM_DEV);
        }
        if (rc == LITENPU_OK) {
            rc = demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out), g_cpu_buf_c,
                                     DEMO_CNN_POOL_H * DEMO_CNN_POOL_W, channels, channels,
                                     summary, &max_diff, &mismatches);
        }

        {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=cnn_resnet_mobilenet_block status=");
            sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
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
    (void)litenpu_bo_free(dev, bo_e_avg);
    (void)litenpu_bo_free(dev, bo_e_add);
    (void)litenpu_bo_free(dev, bo_e3);
    (void)litenpu_bo_free(dev, bo_e2);
    (void)litenpu_bo_free(dev, bo_e1);
    (void)litenpu_bo_free(dev, bo_e_root);
    (void)litenpu_bo_free(dev, bo_w3);
    (void)litenpu_bo_free(dev, bo_w2);
    (void)litenpu_bo_free(dev, bo_w1);
    (void)litenpu_bo_free(dev, bo_w_root);
    (void)litenpu_bo_free(dev, bo_t3);
    (void)litenpu_bo_free(dev, bo_t2);
    (void)litenpu_bo_free(dev, bo_t1);
    (void)litenpu_bo_free(dev, bo_arena);
    (void)litenpu_bo_free(dev, bo_out);
    (void)litenpu_bo_free(dev, bo_in);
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
    int rc = LITENPU_OK;
    const uint32_t req_feat = LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_POINTWISE;
    bool hw_supported = ((caps->feature_mask & req_feat) == req_feat);
    uint32_t rng = 0x5A3C96E1u;

    uint32_t align_d = demo_max_u32(demo_max_u32(caps->tile_k, caps->tile_n), caps->dma_bytes);
    uint32_t head_dim = demo_align_up_u32(16u, align_d);
    uint32_t scores_stride = demo_align_up_u32(DEMO_VIT_SEQ, demo_max_u32(caps->tile_n, caps->dma_bytes));
    if (head_dim > DEMO_VIT_MAX_D || scores_stride > DEMO_VIT_MAX_D) {
        demo_strbuf_t sb;
        *hw_executed_out = false;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=vit_attention_block status=SKIPPED (alignment exceeds static scratch)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    uint64_t emb_bytes    = LITENPU_PAD64((uint64_t)DEMO_VIT_VOCAB * head_dim);
    uint64_t idx_bytes    = LITENPU_PAD64((uint64_t)DEMO_VIT_ROWS * sizeof(int32_t));
    uint64_t q_bytes      = LITENPU_PAD64((uint64_t)DEMO_VIT_ROWS * head_dim);
    uint64_t kv_bytes     = LITENPU_PAD64((uint64_t)DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ * head_dim);
    uint64_t scores_bytes = LITENPU_PAD64((uint64_t)DEMO_VIT_ROWS * scores_stride);
    uint64_t out_bytes    = q_bytes;

    uint64_t epi_norm_bytes = LITENPU_PAD64(2ULL * sizeof(litenpu_channel_epilogue_t));
    uint64_t epi_1rec_bytes = LITENPU_PAD64(sizeof(litenpu_channel_epilogue_t));

    litenpu_bo_t *bo_in_root = NULL;
    litenpu_bo_t *bo_emb = NULL;
    litenpu_bo_t *bo_idx = NULL;
    litenpu_bo_t *bo_out = NULL;
    litenpu_bo_t *bo_arena = NULL;
    litenpu_bo_t *bo_tok = NULL;
    litenpu_bo_t *bo_q = NULL;
    litenpu_bo_t *bo_scores = NULL;
    litenpu_bo_t *bo_attn = NULL;
    litenpu_bo_t *bo_kv_root = NULL;
    litenpu_bo_t *bo_k = NULL;
    litenpu_bo_t *bo_v = NULL;
    litenpu_bo_t *bo_e_root = NULL;
    litenpu_bo_t *bo_e_norm = NULL;
    litenpu_bo_t *bo_e_bmm1 = NULL;
    litenpu_bo_t *bo_e_sm = NULL;
    litenpu_bo_t *bo_e_bmm2 = NULL;

    litenpu_channel_epilogue_t *epi_rec = NULL;
    int32_t *idx_ptr = NULL;
    uint32_t i;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;
    litenpu_cpu_op_desc_t cpu_op;

    *hw_executed_out = hw_supported;

    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, emb_bytes + idx_bytes, &bo_in_root);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_in_root, 0ULL, emb_bytes, &bo_emb);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_in_root, emb_bytes, idx_bytes, &bo_idx);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_bytes, &bo_out);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, (q_bytes * 2ULL) + (scores_bytes * 2ULL), &bo_arena);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, 0ULL, q_bytes, &bo_tok);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, q_bytes, q_bytes, &bo_q);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, q_bytes * 2ULL, scores_bytes, &bo_scores);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_arena, (q_bytes * 2ULL) + scores_bytes, scores_bytes, &bo_attn);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, kv_bytes * 2ULL, &bo_kv_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_kv_root, 0ULL, kv_bytes, &bo_k);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_kv_root, kv_bytes, kv_bytes, &bo_v);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS,
                              epi_norm_bytes + (epi_1rec_bytes * 3ULL), &bo_e_root);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, 0ULL, epi_norm_bytes, &bo_e_norm);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, epi_norm_bytes, epi_1rec_bytes, &bo_e_bmm1);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, epi_norm_bytes + epi_1rec_bytes, epi_1rec_bytes, &bo_e_sm);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_subview(dev, bo_e_root, epi_norm_bytes + (epi_1rec_bytes * 2ULL),
                                epi_1rec_bytes, &bo_e_bmm2);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "vit_block alloc failed", rc);
        goto cleanup;
    }

    demo_zero_bytes(litenpu_bo_host_ptr(bo_in_root), (size_t)(emb_bytes + idx_bytes));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_out), (size_t)out_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_arena), (size_t)((q_bytes * 2ULL) + (scores_bytes * 2ULL)));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_kv_root), (size_t)(kv_bytes * 2ULL));
    demo_zero_bytes(litenpu_bo_host_ptr(bo_e_root), (size_t)(epi_norm_bytes + (epi_1rec_bytes * 3ULL)));

    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_emb), DEMO_VIT_VOCAB, head_dim, head_dim, 48, &rng);
    idx_ptr = (int32_t *)litenpu_bo_host_ptr(bo_idx);
    for (i = 0u; i < DEMO_VIT_ROWS; ++i) {
        idx_ptr[i] = (int32_t)(demo_xorshift32(&rng) % DEMO_VIT_VOCAB);
    }
    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_k),
                        DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ, head_dim, head_dim, 32, &rng);
    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_v),
                        DEMO_VIT_KV_HEADS * DEMO_VIT_SEQ, head_dim, head_dim, 32, &rng);

    /* LayerNorm epilogue: header rec0=(eps_q16, out_mult, out_rshift), rec1=(beta_q16, gamma_q16, 0). */
    epi_rec = (litenpu_channel_epilogue_t *)litenpu_bo_host_ptr(bo_e_norm);
    epi_rec[0].effective_bias = 64;
    (void)litenpu_quantize_multiplier_f32(1.0f, &epi_rec[0].mult, &epi_rec[0].rshift);
    epi_rec[1].effective_bias = 0;
    epi_rec[1].mult           = 65536;
    epi_rec[1].rshift         = 0u;

    /* BMM1 epilogue (Q @ K^T). */
    epi_rec = (litenpu_channel_epilogue_t *)litenpu_bo_host_ptr(bo_e_bmm1);
    epi_rec[0].effective_bias = 0;
    (void)litenpu_quantize_multiplier_f32(0.015f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* ROW_SOFTMAX epilogue: inv_out_q16 = 127 << 16, exp_mult/exp_rshift for ~0.0625. */
    epi_rec = (litenpu_channel_epilogue_t *)litenpu_bo_host_ptr(bo_e_sm);
    epi_rec[0].effective_bias = (int32_t)(127u << 16);
    (void)litenpu_quantize_multiplier_f32(0.0625f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* BMM2 epilogue (Attn @ V). */
    epi_rec = (litenpu_channel_epilogue_t *)litenpu_bo_host_ptr(bo_e_bmm2);
    epi_rec[0].effective_bias = 0;
    (void)litenpu_quantize_multiplier_f32(0.01f, &epi_rec[0].mult, &epi_rec[0].rshift);

    /* Compute CPU golden reference chain across all 5 stages. */
    if (q_bytes > (uint64_t)sizeof(g_cpu_buf_a) ||
        q_bytes > (uint64_t)sizeof(g_cpu_buf_b) ||
        scores_bytes > (uint64_t)sizeof(g_cpu_buf_c) ||
        scores_bytes > (uint64_t)sizeof(g_cpu_buf_a) ||
        out_bytes > (uint64_t)sizeof(g_cpu_buf_b)) {
        rc = LITENPU_ERR_BOUNDS;
        demo_log_rc(log_fn, log_ctx, "vit_block cpu buf bounds", rc);
        goto cleanup;
    }

    demo_zero_bytes(g_cpu_buf_a, (size_t)q_bytes);
    demo_zero_bytes(g_cpu_buf_b, (size_t)q_bytes);
    demo_zero_bytes(g_cpu_buf_c, (size_t)scores_bytes);

    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITENPU_OP_GATHER;
    cpu_op.in1            = litenpu_bo_host_ptr(bo_emb);
    cpu_op.in2            = litenpu_bo_host_ptr(bo_idx);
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
    rc = litenpu_cpu_exec_op(&cpu_op);

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_LAYERNORM;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_norm);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_BATCHED_MATMUL;
        cpu_op.in1            = g_cpu_buf_b;
        cpu_op.in2            = litenpu_bo_host_ptr(bo_k);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_bmm1);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_zero_bytes(g_cpu_buf_a, (size_t)scores_bytes);
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_SOFTMAX;
        cpu_op.in1            = g_cpu_buf_c;
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_sm);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc == LITENPU_OK) {
        demo_zero_bytes(g_cpu_buf_b, (size_t)out_bytes);
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_BATCHED_MATMUL;
        cpu_op.in1            = g_cpu_buf_a;
        cpu_op.in2            = litenpu_bo_host_ptr(bo_v);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e_bmm2);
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
        rc = litenpu_cpu_exec_op(&cpu_op);
    }

    if (rc != LITENPU_OK) {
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

    rc = litenpu_bo_sync(dev, bo_in_root, LITENPU_SYNC_TO_DEV);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_kv_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_e_root, LITENPU_SYNC_TO_DEV);
    }
    if (rc != LITENPU_OK) {
        goto cleanup;
    }

    {
        litenpu_cmd_graph_t graph;
        litenpu_cmd_builder_t builder;
        litenpu_dma_2d_params_t gp_dma;
        litenpu_norm_params_t np;
        litenpu_bmm_params_t bm1;
        litenpu_softmax_params_t sm;
        litenpu_bmm_params_t bm2;
        litenpu_binding_table_t bt;
        litenpu_submit_opts_t opts;
        litenpu_fence_t fence;

        rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
        }
        if (rc != LITENPU_OK) {
            goto cleanup;
        }

        demo_zero_bytes(&gp_dma, sizeof(gp_dma));
        gp_dma.submode        = LITENPU_DMA_OP_GATHER_ROWS;
        gp_dma.src            = litenpu_ptr_bo(bo_emb, 0ULL);
        gp_dma.indices        = litenpu_ptr_bo(bo_idx, 0ULL);
        gp_dma.dst            = litenpu_ptr_bo(bo_tok, 0ULL);
        gp_dma.num_rows       = DEMO_VIT_ROWS;
        gp_dma.row_bytes      = head_dim;
        gp_dma.src_row_stride = head_dim;
        gp_dma.dst_row_stride = head_dim;
        gp_dma.vocab_rows     = DEMO_VIT_VOCAB;

        demo_zero_bytes(&np, sizeof(np));
        np.input          = litenpu_ptr_bo(bo_tok, 0ULL);
        np.epilogue       = litenpu_ptr_bo(bo_e_norm, 0ULL);
        np.output         = litenpu_ptr_bo(bo_q, 0ULL);
        np.num_rows       = DEMO_VIT_ROWS;
        np.c_valid        = head_dim;
        np.row_bytes      = head_dim;
        np.in_row_stride  = head_dim;
        np.out_row_stride = head_dim;
        np.is_rmsnorm     = false;
        np.per_channel    = false;
        np.in_dtype       = LITENPU_DTYPE_INT8;
        np.out_dtype      = LITENPU_DTYPE_INT8;
        np.clamp_min      = -128;
        np.clamp_max      = 127;

        demo_zero_bytes(&bm1, sizeof(bm1));
        bm1.a                      = litenpu_ptr_bo(bo_q, 0ULL);
        bm1.b                      = litenpu_ptr_bo(bo_k, 0ULL);
        bm1.epilogue               = litenpu_ptr_bo(bo_e_bmm1, 0ULL);
        bm1.output                 = litenpu_ptr_bo(bo_scores, 0ULL);
        bm1.lut                    = litenpu_ptr_null();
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
        bm1.a_dtype                = LITENPU_DTYPE_INT8;
        bm1.b_dtype                = LITENPU_DTYPE_INT8;
        bm1.out_dtype              = LITENPU_DTYPE_INT8;
        bm1.clamp_min              = -128;
        bm1.clamp_max              = 127;
        bm1.transpose_b            = true;

        demo_zero_bytes(&sm, sizeof(sm));
        sm.input             = litenpu_ptr_bo(bo_scores, 0ULL);
        sm.epilogue          = litenpu_ptr_bo(bo_e_sm, 0ULL);
        sm.output            = litenpu_ptr_bo(bo_attn, 0ULL);
        sm.num_rows          = DEMO_VIT_ROWS;
        sm.c_valid           = 1u;
        sm.row_bytes         = scores_stride;
        sm.in_row_stride     = scores_stride;
        sm.out_row_stride    = scores_stride;
        sm.causal_row_inc    = true;
        sm.c_valid_base      = 1u;
        sm.max_c_valid       = DEMO_VIT_SEQ;
        sm.seq_rows_per_head = DEMO_VIT_SEQ;
        sm.in_dtype          = LITENPU_DTYPE_INT8;
        sm.out_dtype         = LITENPU_DTYPE_INT8;
        sm.clamp_min         = 0;
        sm.clamp_max         = 127;

        demo_zero_bytes(&bm2, sizeof(bm2));
        bm2.a                      = litenpu_ptr_bo(bo_attn, 0ULL);
        bm2.b                      = litenpu_ptr_bo(bo_v, 0ULL);
        bm2.epilogue               = litenpu_ptr_bo(bo_e_bmm2, 0ULL);
        bm2.output                 = litenpu_ptr_bo(bo_out, 0ULL);
        bm2.lut                    = litenpu_ptr_null();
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
        bm2.a_dtype                = LITENPU_DTYPE_INT8;
        bm2.b_dtype                = LITENPU_DTYPE_INT8;
        bm2.out_dtype              = LITENPU_DTYPE_INT8;
        bm2.clamp_min              = -128;
        bm2.clamp_max              = 127;
        bm2.transpose_b            = false;

        rc = litenpu_emit_dma_2d(&builder, &gp_dma);
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_norm(&builder, &np);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_bmm(&builder, &bm1);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_softmax(&builder, &sm);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_emit_bmm(&builder, &bm2);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_graph_finalize(&graph, true);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "vit_block build failed", rc);
            goto cleanup;
        }

        litenpu_binding_init(&bt);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in_root);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_ARENA, bo_arena);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_kv_root);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_e_root);

        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = LITENPU_CORE_ANY;
        {
            demo_perf_mark_t mark;
            demo_perf_begin(dev, summary->num_cores, &mark);
            rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
            if (rc == LITENPU_OK) {
                summary->total_jobs_submitted += 1ULL;
                rc = demo_wait_and_accum_perf(dev, fence, DEMO_WAIT_TIMEOUT_MS, &mark, summary);
            }
            demo_perf_end(dev, &mark, summary);
        }
        if (rc == LITENPU_OK) {
            uint32_t m_pad_bmm = DEMO_VIT_HEADS * demo_align_up_u32(DEMO_VIT_SEQ, caps->tile_m);
            uint32_t seq_np    = demo_align_up_u32(DEMO_VIT_SEQ, caps->tile_n);
            uint32_t seq_kp    = demo_align_up_u32(DEMO_VIT_SEQ, caps->tile_k);
            uint32_t hd_np     = demo_align_up_u32(head_dim, caps->tile_n);
            uint32_t hd_kp     = demo_align_up_u32(head_dim, caps->tile_k);
            summary->total_logical_ops += 4ULL * (uint64_t)DEMO_VIT_ROWS * (uint64_t)head_dim;
            summary->total_padded_ops  += 4ULL * (uint64_t)DEMO_VIT_ROWS * (uint64_t)head_dim;
            summary->total_logical_ops += 2ULL * (uint64_t)DEMO_VIT_HEADS * (uint64_t)DEMO_VIT_SEQ * (uint64_t)DEMO_VIT_SEQ * (uint64_t)head_dim;
            summary->total_padded_ops  += 2ULL * (uint64_t)m_pad_bmm * (uint64_t)seq_np * (uint64_t)hd_kp;
            summary->total_logical_ops += 3ULL * (uint64_t)DEMO_VIT_ROWS * (uint64_t)DEMO_VIT_SEQ;
            summary->total_padded_ops  += 3ULL * (uint64_t)DEMO_VIT_ROWS * (uint64_t)DEMO_VIT_SEQ;
            summary->total_logical_ops += 2ULL * (uint64_t)DEMO_VIT_HEADS * (uint64_t)DEMO_VIT_SEQ * (uint64_t)head_dim * (uint64_t)DEMO_VIT_SEQ;
            summary->total_padded_ops  += 2ULL * (uint64_t)m_pad_bmm * (uint64_t)hd_np * (uint64_t)seq_kp;
            rc = litenpu_bo_sync(dev, bo_out, LITENPU_SYNC_FROM_DEV);
        }
        if (rc == LITENPU_OK) {
            rc = demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out), g_cpu_buf_b,
                                     DEMO_VIT_ROWS, head_dim, head_dim,
                                     summary, &max_diff, &mismatches);
        }

        {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=vit_attention_block status=");
            sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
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
    (void)litenpu_bo_free(dev, bo_e_bmm2);
    (void)litenpu_bo_free(dev, bo_e_sm);
    (void)litenpu_bo_free(dev, bo_e_bmm1);
    (void)litenpu_bo_free(dev, bo_e_norm);
    (void)litenpu_bo_free(dev, bo_e_root);
    (void)litenpu_bo_free(dev, bo_v);
    (void)litenpu_bo_free(dev, bo_k);
    (void)litenpu_bo_free(dev, bo_kv_root);
    (void)litenpu_bo_free(dev, bo_attn);
    (void)litenpu_bo_free(dev, bo_scores);
    (void)litenpu_bo_free(dev, bo_q);
    (void)litenpu_bo_free(dev, bo_tok);
    (void)litenpu_bo_free(dev, bo_arena);
    (void)litenpu_bo_free(dev, bo_out);
    (void)litenpu_bo_free(dev, bo_idx);
    (void)litenpu_bo_free(dev, bo_emb);
    (void)litenpu_bo_free(dev, bo_in_root);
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
    int rc = LITENPU_OK;
    uint32_t rng = 0x7E5A31C9u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t m = DEMO_POST_M;
    uint32_t n = DEMO_POST_N;
    uint32_t k = DEMO_POST_K;
    uint32_t in_stride = demo_align_up_u32(k, align_k);
    uint32_t out_stride = demo_align_up_u32(n, align_n);

    if (LITENPU_PAD64((uint64_t)m * (uint64_t)out_stride) > (uint64_t)sizeof(g_cpu_buf_d)) {
        while (m > 1u && LITENPU_PAD64((uint64_t)m * (uint64_t)out_stride) > (uint64_t)sizeof(g_cpu_buf_d)) {
            m /= 2u;
        }
        if (LITENPU_PAD64((uint64_t)m * (uint64_t)out_stride) > (uint64_t)sizeof(g_cpu_buf_d)) {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=post_gemm_gops_bench status=SKIPPED (stride exceeds static scratch)");
            demo_emit_log(log_fn, log_ctx, &sb);
            return LITENPU_OK;
        }
    }

    {
        uint32_t mt = (m + caps->tile_m - 1u) / caps->tile_m;
        uint32_t nt = (n + caps->tile_n - 1u) / caps->tile_n;
        uint32_t kt = (k + caps->tile_k - 1u) / caps->tile_k;
        uint32_t tiles_per_gemm = mt * nt * kt;
        uint32_t repeats = DEMO_POST_REPEATS;
        if (tiles_per_gemm == 0u) {
            tiles_per_gemm = 1u;
        }
        if (repeats > DEMO_MAX_POST_JOBS) {
            repeats = DEMO_MAX_POST_JOBS;
        }

        uint64_t in_bytes  = LITENPU_PAD64((uint64_t)m * in_stride);
        uint64_t out_bytes = LITENPU_PAD64((uint64_t)m * out_stride);
        uint64_t w_bytes   = LITENPU_PAD64(litenpu_packed_weights_i8_bytes(caps, n, k));
        uint64_t e_bytes   = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, n, true));

        litenpu_bo_t *bo_in  = NULL;
        litenpu_bo_t *bo_out = NULL;
        litenpu_bo_t *bo_w   = NULL;
        litenpu_bo_t *bo_e   = NULL;

        litenpu_cmd_graph_t graph;
        litenpu_cmd_builder_t builder;
        litenpu_gemm_params_t gp;
        litenpu_binding_table_t bt;
        litenpu_submit_opts_t opts;
        litenpu_fence_t fences[DEMO_MAX_POST_JOBS];
        litenpu_core_snapshot_t snap;
        litenpu_cpu_op_desc_t cpu_op;
        uint32_t ring_slots;
        uint32_t descs_per_job;
        uint32_t max_conc;
        uint32_t rep;
        uint32_t max_diff = 0u;
        uint32_t mismatches = 0u;

        demo_zero_bytes(fences, sizeof(fences));
        demo_zero_bytes(&snap, sizeof(snap));

        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_bytes, &bo_in);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_bytes, &bo_out);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_bytes, &bo_w);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, e_bytes, &bo_e);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench alloc failed", rc);
            goto bench_cleanup;
        }

        demo_zero_bytes(litenpu_bo_host_ptr(bo_in), (size_t)in_bytes);
        demo_zero_bytes(litenpu_bo_host_ptr(bo_out), (size_t)out_bytes);
        demo_zero_bytes(litenpu_bo_host_ptr(bo_w), (size_t)w_bytes);
        demo_zero_bytes(litenpu_bo_host_ptr(bo_e), (size_t)e_bytes);

        if ((uint64_t)n * (uint64_t)k > (uint64_t)sizeof(g_raw_w1)) {
            rc = LITENPU_ERR_BOUNDS;
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench raw_w bounds", rc);
            goto bench_cleanup;
        }

        demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_in), m, k, in_stride, 32, &rng);
        demo_fill_i8_matrix(g_raw_w1, n, k, k, 32, &rng);
        rc = litenpu_pack_weights_i8(caps, g_raw_w1, n, k,
                                     litenpu_bo_host_ptr(bo_w), w_bytes, NULL);
        if (rc == LITENPU_OK) {
            demo_fill_epi_arrays(n, 0.015f, 300,
                                 g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
            rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                       n, true,
                                       litenpu_bo_host_ptr(bo_e), e_bytes);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_sync(dev, bo_in, LITENPU_SYNC_TO_DEV);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_sync(dev, bo_w, LITENPU_SYNC_TO_DEV);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_sync(dev, bo_e, LITENPU_SYNC_TO_DEV);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench setup failed", rc);
            goto bench_cleanup;
        }

        rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
        }
        if (rc != LITENPU_OK) {
            goto bench_cleanup;
        }

        demo_zero_bytes(&gp, sizeof(gp));
        gp.input          = litenpu_ptr_bo(bo_in, 0ULL);
        gp.weights        = litenpu_ptr_bo(bo_w, 0ULL);
        gp.epilogue       = litenpu_ptr_bo(bo_e, 0ULL);
        gp.output         = litenpu_ptr_bo(bo_out, 0ULL);
        gp.lut            = litenpu_ptr_null();
        gp.m              = m;
        gp.n              = n;
        gp.k              = k;
        gp.in_row_stride  = in_stride;
        gp.out_row_stride = out_stride;
        gp.in_dtype       = LITENPU_DTYPE_INT8;
        gp.w_dtype        = LITENPU_DTYPE_INT8;
        gp.out_dtype      = LITENPU_DTYPE_INT8;
        gp.clamp_min      = -128;
        gp.clamp_max      = 127;
        gp.per_channel    = true;

        rc = litenpu_emit_gemm(&builder, &gp);
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_graph_finalize(&graph, true);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench build failed", rc);
            goto bench_cleanup;
        }

        litenpu_binding_init(&bt);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_w);
        (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_e);

        ring_slots = 32u;
        if (litenpu_diag_core_snapshot(dev, 0u, &snap) == LITENPU_OK &&
            snap.cmdq_ring_order > 0u && snap.cmdq_ring_order < 31u) {
            ring_slots = 1u << snap.cmdq_ring_order;
        }
        descs_per_job = graph.num_descs + 7u;
        max_conc = (ring_slots > 1u && descs_per_job > 0u)
            ? ((ring_slots - 1u) / descs_per_job)
            : 1u;
        if (max_conc == 0u) {
            max_conc = 1u;
        }
        if (max_conc > repeats) {
            max_conc = repeats;
        }

        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        opts.flags          = LITENPU_SUBMIT_FLAG_KEEP_BASES;
        {
            demo_perf_mark_t mark;
            uint32_t         in_flight = 0u;
            uint32_t         head      = 0u;
            uint32_t         tail      = 0u;

            demo_perf_begin(dev, summary->num_cores, &mark);
            for (rep = 0u; rep < repeats; ++rep) {
                if (in_flight == max_conc) {
                    rc = demo_wait_and_accum_perf(dev, fences[head], DEMO_WAIT_TIMEOUT_MS, &mark, summary);
                    head = (head + 1u) % max_conc;
                    in_flight -= 1u;
                    if (rc != LITENPU_OK) {
                        break;
                    }
                }
                demo_perf_sample_idle_cores(dev, &mark, summary);
                rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fences[tail]);
                if (rc != LITENPU_OK) {
                    break;
                }
                summary->total_jobs_submitted += 1ULL;
                tail = (tail + 1u) % max_conc;
                in_flight += 1u;
                demo_perf_sample_idle_cores(dev, &mark, summary);
            }
            while (in_flight > 0u) {
                int wrc = demo_wait_and_accum_perf(dev, fences[head], DEMO_WAIT_TIMEOUT_MS, &mark, summary);
                head = (head + 1u) % max_conc;
                in_flight -= 1u;
                if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                    rc = wrc;
                }
            }
            demo_perf_end(dev, &mark, summary);
        }
        if (rc == LITENPU_OK) {
            demo_accum_gemm_ops(caps, m, n, k, repeats, summary);
            rc = litenpu_bo_sync(dev, bo_out, LITENPU_SYNC_FROM_DEV);
        }
        if (rc != LITENPU_OK) {
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench exec failed", rc);
            goto bench_cleanup;
        }

        if (out_bytes > (uint64_t)sizeof(g_cpu_buf_d)) {
            rc = LITENPU_ERR_BOUNDS;
            demo_log_rc(log_fn, log_ctx, "post_gemm_bench cpu buf bounds", rc);
            goto bench_cleanup;
        }

        demo_zero_bytes(g_cpu_buf_d, (size_t)out_bytes);
        demo_init_cpu_op(&cpu_op, caps);
        cpu_op.op_type        = LITENPU_OP_GEMM;
        cpu_op.in1            = litenpu_bo_host_ptr(bo_in);
        cpu_op.weights        = litenpu_bo_host_ptr(bo_w);
        cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e);
        cpu_op.out            = g_cpu_buf_d;
        cpu_op.in_h           = m;
        cpu_op.in_w           = 1u;
        cpu_op.in_c           = k;
        cpu_op.out_h          = m;
        cpu_op.out_w          = 1u;
        cpu_op.out_c          = n;
        cpu_op.in1_row_stride = in_stride;
        cpu_op.out_row_stride = out_stride;
        cpu_op.weights_packed = true;
        cpu_op.per_channel    = true;
        rc = litenpu_cpu_exec_op(&cpu_op);
        if (rc == LITENPU_OK) {
            rc = demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out), g_cpu_buf_d,
                                     m, n, out_stride, summary, &max_diff, &mismatches);
        }

        {
            demo_strbuf_t sb;
            sb_init(&sb);
            sb_puts(&sb, "[DEMO] workload=post_gemm_gops_bench status=");
            sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
            sb_puts(&sb, " shape=");
            sb_put_u64(&sb, (uint64_t)m);
            sb_putc(&sb, 'x');
            sb_put_u64(&sb, (uint64_t)n);
            sb_putc(&sb, 'x');
            sb_put_u64(&sb, (uint64_t)k);
            sb_puts(&sb, "x");
            sb_put_u64(&sb, (uint64_t)repeats);
            sb_puts(&sb, " descs=");
            sb_put_u64(&sb, (uint64_t)graph.num_descs);
            sb_puts(&sb, " max_ulp=");
            sb_put_u64(&sb, (uint64_t)max_diff);
            sb_puts(&sb, " mismatches=");
            sb_put_u64(&sb, (uint64_t)mismatches);
            demo_emit_log(log_fn, log_ctx, &sb);
        }

bench_cleanup:
        (void)litenpu_bo_free(dev, bo_e);
        (void)litenpu_bo_free(dev, bo_w);
        (void)litenpu_bo_free(dev, bo_out);
        (void)litenpu_bo_free(dev, bo_in);
        return rc;
    }
}

/* Workload 6 (POST LOWBIT Check): W4A8 INT4 GEMM (`LITENPU_FEAT_LOWBIT`) ----------------------- */

static DEMO_NOINLINE int demo_run_post_w4a8_gemm(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    litenpu_demo_log_fn        log_fn,
    void                      *log_ctx,
    litenpu_demo_summary_t    *summary)
{
    int rc = LITENPU_OK;
    bool has_lowbit = ((caps->feature_mask & LITENPU_FEAT_LOWBIT) != 0u);
    uint32_t rng = 0x9E3779B9u;
    uint32_t align_k = demo_max_u32(caps->tile_k, caps->dma_bytes);
    uint32_t align_n = demo_max_u32(caps->tile_n, caps->dma_bytes);
    uint32_t in_stride  = demo_align_up_u32(DEMO_W4_K, align_k);
    uint32_t out_stride = demo_align_up_u32(DEMO_W4_N, align_n);
    uint64_t in_bytes   = LITENPU_PAD64((uint64_t)DEMO_W4_M * in_stride);
    uint64_t out_bytes  = LITENPU_PAD64((uint64_t)DEMO_W4_M * out_stride);
    uint64_t w_bytes    = LITENPU_PAD64(litenpu_packed_weights_w4_bytes(caps, DEMO_W4_N, DEMO_W4_K, 0u));
    uint64_t e_bytes    = LITENPU_PAD64(litenpu_packed_epilogue_bytes(caps, DEMO_W4_N, true));

    litenpu_bo_t *bo_in  = NULL;
    litenpu_bo_t *bo_out = NULL;
    litenpu_bo_t *bo_w   = NULL;
    litenpu_bo_t *bo_e   = NULL;

    litenpu_cmd_graph_t graph;
    litenpu_cmd_builder_t builder;
    litenpu_gemm_params_t gp;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    litenpu_cpu_op_desc_t cpu_op;
    uint32_t max_diff = 0u;
    uint32_t mismatches = 0u;

    if (!has_lowbit) {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=post_w4a8_gemm status=SKIPPED (LOWBIT not in feature_mask)");
        demo_emit_log(log_fn, log_ctx, &sb);
        return LITENPU_OK;
    }

    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, in_bytes, &bo_in);
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_bytes, &bo_out);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_bytes, &bo_w);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, e_bytes, &bo_e);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm alloc failed", rc);
        goto w4_cleanup;
    }

    demo_zero_bytes(litenpu_bo_host_ptr(bo_in), (size_t)in_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_out), (size_t)out_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_w), (size_t)w_bytes);
    demo_zero_bytes(litenpu_bo_host_ptr(bo_e), (size_t)e_bytes);

    demo_fill_i8_matrix((int8_t *)litenpu_bo_host_ptr(bo_in), DEMO_W4_M, DEMO_W4_K, in_stride, 32, &rng);
    demo_fill_i8_matrix(g_raw_w1, DEMO_W4_N, DEMO_W4_K, DEMO_W4_K, 7, &rng);
    rc = litenpu_pack_weights_w4(caps, g_raw_w1, false, false, DEMO_W4_N, DEMO_W4_K, 0u, NULL,
                                 litenpu_bo_host_ptr(bo_w), w_bytes);
    if (rc == LITENPU_OK) {
        demo_fill_epi_arrays(DEMO_W4_N, 0.03f, 200,
                             g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp, &rng);
        rc = litenpu_pack_epilogue(caps, g_demo_epi_bias, g_demo_epi_mult, g_demo_epi_rshift, g_demo_epi_wzp,
                                   DEMO_W4_N, true,
                                   litenpu_bo_host_ptr(bo_e), e_bytes);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_in, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_w, LITENPU_SYNC_TO_DEV);
    }
    if (rc == LITENPU_OK) {
        rc = litenpu_bo_sync(dev, bo_e, LITENPU_SYNC_TO_DEV);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm setup failed", rc);
        goto w4_cleanup;
    }

    rc = litenpu_cmd_graph_init(&graph, g_demo_descs, DEMO_MAX_DESCS, g_demo_relocs, DEMO_MAX_RELOCS);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_builder_init_graph(&builder, caps, &graph);
    }
    if (rc != LITENPU_OK) {
        goto w4_cleanup;
    }

    demo_zero_bytes(&gp, sizeof(gp));
    gp.input          = litenpu_ptr_bo(bo_in, 0ULL);
    gp.weights        = litenpu_ptr_bo(bo_w, 0ULL);
    gp.epilogue       = litenpu_ptr_bo(bo_e, 0ULL);
    gp.output         = litenpu_ptr_bo(bo_out, 0ULL);
    gp.lut            = litenpu_ptr_null();
    gp.m              = DEMO_W4_M;
    gp.n              = DEMO_W4_N;
    gp.k              = DEMO_W4_K;
    gp.in_row_stride  = in_stride;
    gp.out_row_stride = out_stride;
    gp.in_dtype       = LITENPU_DTYPE_INT8;
    gp.w_dtype        = LITENPU_DTYPE_INT4;
    gp.out_dtype      = LITENPU_DTYPE_INT8;
    gp.clamp_min      = -128;
    gp.clamp_max      = 127;
    gp.group_size     = 0u;
    gp.per_channel    = true;

    rc = litenpu_emit_gemm(&builder, &gp);
    if (rc == LITENPU_OK) {
        rc = litenpu_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm build failed", rc);
        goto w4_cleanup;
    }

    litenpu_binding_init(&bt);
    (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_INPUT, bo_in);
    (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_OUTPUT, bo_out);
    (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_WEIGHTS, bo_w);
    (void)litenpu_binding_set_bo(&bt, LITENPU_SPACE_AUX_KV, bo_e);

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    {
        demo_perf_mark_t mark;
        demo_perf_begin(dev, summary->num_cores, &mark);
        rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
        if (rc == LITENPU_OK) {
            summary->total_jobs_submitted += 1ULL;
            rc = demo_wait_and_accum_perf(dev, fence, DEMO_WAIT_TIMEOUT_MS, &mark, summary);
        }
        demo_perf_end(dev, &mark, summary);
    }
    if (rc == LITENPU_OK) {
        demo_accum_gemm_ops(caps, DEMO_W4_M, DEMO_W4_N, DEMO_W4_K, 1u, summary);
        rc = litenpu_bo_sync(dev, bo_out, LITENPU_SYNC_FROM_DEV);
    }
    if (rc != LITENPU_OK) {
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm exec failed", rc);
        goto w4_cleanup;
    }

    if (out_bytes > (uint64_t)sizeof(g_cpu_buf_a)) {
        rc = LITENPU_ERR_BOUNDS;
        demo_log_rc(log_fn, log_ctx, "post_w4a8_gemm cpu buf bounds", rc);
        goto w4_cleanup;
    }

    demo_zero_bytes(g_cpu_buf_a, (size_t)out_bytes);
    demo_init_cpu_op(&cpu_op, caps);
    cpu_op.op_type        = LITENPU_OP_GEMM;
    cpu_op.in1            = litenpu_bo_host_ptr(bo_in);
    cpu_op.weights        = litenpu_bo_host_ptr(bo_w);
    cpu_op.epilogue       = litenpu_bo_host_ptr(bo_e);
    cpu_op.out            = g_cpu_buf_a;
    cpu_op.in_h           = DEMO_W4_M;
    cpu_op.in_w           = 1u;
    cpu_op.in_c           = DEMO_W4_K;
    cpu_op.out_h          = DEMO_W4_M;
    cpu_op.out_w          = 1u;
    cpu_op.out_c          = DEMO_W4_N;
    cpu_op.in1_row_stride = in_stride;
    cpu_op.out_row_stride = out_stride;
    cpu_op.w_dtype        = LITENPU_DTYPE_INT4;
    cpu_op.group_size     = 0u;
    cpu_op.weights_packed = true;
    cpu_op.per_channel    = true;
    rc = litenpu_cpu_exec_op(&cpu_op);
    if (rc == LITENPU_OK) {
        rc = demo_verify_i8_0ulp((const int8_t *)litenpu_bo_host_ptr(bo_out), g_cpu_buf_a,
                                 DEMO_W4_M, DEMO_W4_N, out_stride, summary, &max_diff, &mismatches);
    }

    {
        demo_strbuf_t sb;
        sb_init(&sb);
        sb_puts(&sb, "[DEMO] workload=post_w4a8_gemm status=");
        sb_puts(&sb, (rc == LITENPU_OK) ? "PASS" : "FAIL");
        sb_puts(&sb, " shape=");
        sb_put_u64(&sb, (uint64_t)DEMO_W4_M);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_W4_N);
        sb_putc(&sb, 'x');
        sb_put_u64(&sb, (uint64_t)DEMO_W4_K);
        sb_puts(&sb, " descs=");
        sb_put_u64(&sb, (uint64_t)graph.num_descs);
        sb_puts(&sb, " max_ulp=");
        sb_put_u64(&sb, (uint64_t)max_diff);
        sb_puts(&sb, " mismatches=");
        sb_put_u64(&sb, (uint64_t)mismatches);
        demo_emit_log(log_fn, log_ctx, &sb);
    }

w4_cleanup:
    (void)litenpu_bo_free(dev, bo_e);
    (void)litenpu_bo_free(dev, bo_w);
    (void)litenpu_bo_free(dev, bo_out);
    (void)litenpu_bo_free(dev, bo_in);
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
    int rc;
    int first_err = LITENPU_OK;
    bool hw_ran = false;

    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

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
        uint64_t npu_hz    = demo_resolve_npu_hz();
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
        demo_emit_log(log_fn, log_ctx, &sb);
    }

    return first_err;
}
