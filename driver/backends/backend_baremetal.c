/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 Bare-Metal LiteX SoC Backend (`litenpu_backend_ops_t`):
 *   - Canonical URI `baremetal://` (scheme dispatch centralized in `litenpu_bo.c`).
 *   - Auto-discovers 1..8 LiteNPUCore CSR banks from <generated/csr.h>.
 *   - Translates CPU physical addresses via 64-bit dma_phys_offset.
 *   - Zero-malloc 64B-aligned coalescing block allocator over static DDR/BSS arena.
 *   - Range-aware dual-cache maintenance (CPU D-Cache + optional L2) & RISC-V rdcycle timer.
 */

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITENPU_HAS_GENERATED_CSR 1
#  endif
#  if __has_include(<generated/mem.h>)
#    define LITENPU_HAS_GENERATED_MEM 1
#  endif
#endif

#ifdef LITENPU_HAS_GENERATED_CSR
#  if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#  endif
#  if defined(__STRICT_ANSI__) && !defined(asm)
#    define asm __asm__
#    define LITENPU_BM_UNDEF_ASM 1
#  endif
#  include <generated/soc.h>
#  include <generated/csr.h>
#  include <system.h>
#  ifdef CONFIG_CPU_HAS_INTERRUPT
#    include <irq.h>
#  endif
#  ifdef LITENPU_BM_UNDEF_ASM
#    undef asm
#    undef LITENPU_BM_UNDEF_ASM
#  endif
#  if defined(__GNUC__)
#    pragma GCC diagnostic pop
#  endif
#endif

#ifdef LITENPU_HAS_GENERATED_MEM
#include <generated/mem.h>
#endif

#include "litenpu_baremetal.h"

/* Cache Maintenance Compile-Time Capability Matrix ----------------------------------------------
 *
 * `bm_mem_sync64` performs range-aware maintenance on the exact `[host_ptr, host_ptr + size)` span:
 *   - CPU D-cache: enabled only when LiteX configures `CONFIG_CPU_HAS_DCACHE` (either empty
 *     `#define CONFIG_CPU_HAS_DCACHE` as emitted by LiteX, or explicit `1`; absent/`0` = no cache
 *     -> fence only). True range APIs are used when the CPU `<system.h>` advertises them with
 *     `HAS_CLEAN_CPU_DCACHE_RANGE` / `HAS_FLUSH_CPU_DCACHE_RANGE` / `HAS_INVD_CPU_DCACHE_RANGE`.
 *     If range APIs are absent (for example standard VexRiscv), fall back to whole-cache
 *     `flush_cpu_dcache()`; null/zero-size ranges skip cache calls and still issue the fence.
 *   - L2 cache: enabled only when `CONFIG_L2_SIZE` is defined and > 0 (absent/`0` = no L2, never
 *     call `flush_l2_cache()`). LiteX upstream exposes only whole-cache `flush_l2_cache()`; a SoC
 *     with a range L2 primitive may define `HAS_FLUSH_L2_CACHE_RANGE` and provide
 *     `flush_l2_cache_range(void *, size_t)` to use exact ranges instead.
 *   - Ordering: TO_DEV = D-cache clean/flush -> L2 flush -> fence; FROM_DEV = L2 flush ->
 *     D-cache invalidate/flush -> fence. Both directions still fence when no cache exists.
 */

#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_CPU_HAS_DCACHE)
#  define LITENPU_BM_PP_CAT_(a, b) a##b
#  define LITENPU_BM_CFG_FLAG_  1
#  define LITENPU_BM_CFG_FLAG_0 0
#  define LITENPU_BM_CFG_FLAG_1 1
#  define LITENPU_BM_CFG_VALUE_I(x) LITENPU_BM_CFG_VALUE_P(x)
#  define LITENPU_BM_CFG_VALUE_P(x) LITENPU_BM_PP_CAT_(LITENPU_BM_CFG_FLAG_, x)
#  define LITENPU_BM_CFG_VALUE(x)   LITENPU_BM_CFG_VALUE_I(x)
#  define LITENPU_BM_CPU_DCACHE_ENABLED LITENPU_BM_CFG_VALUE(CONFIG_CPU_HAS_DCACHE)
#else
#  define LITENPU_BM_CPU_DCACHE_ENABLED 0
#endif

#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_CPU_HAS_DCACHE) && \
    LITENPU_BM_CPU_DCACHE_ENABLED
#  define LITENPU_BM_HAS_DCACHE 1
#else
#  define LITENPU_BM_HAS_DCACHE 0
#endif

#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_L2_SIZE) && ((CONFIG_L2_SIZE + 0) > 0)
#  define LITENPU_BM_HAS_L2 1
#else
#  define LITENPU_BM_HAS_L2 0
#endif

/*
 * Whole-cache fallback capability hint reported through the link-time sync-caps section.
 * A direction qualifies only when every active cache layer performs whole-cache maintenance
 * (no exact range primitive), so coalescing a plan's ranges into one call is semantically exact.
 */
#if (LITENPU_BM_HAS_DCACHE || LITENPU_BM_HAS_L2)
#  if LITENPU_BM_HAS_DCACHE
#    if defined(HAS_CLEAN_CPU_DCACHE_RANGE) || defined(HAS_FLUSH_CPU_DCACHE_RANGE)
#      define LITENPU_BM_DCACHE_TO_WHOLE 0
#    else
#      define LITENPU_BM_DCACHE_TO_WHOLE 1
#    endif
#    if defined(HAS_INVD_CPU_DCACHE_RANGE) || defined(HAS_FLUSH_CPU_DCACHE_RANGE)
#      define LITENPU_BM_DCACHE_FROM_WHOLE 0
#    else
#      define LITENPU_BM_DCACHE_FROM_WHOLE 1
#    endif
#  else
#    define LITENPU_BM_DCACHE_TO_WHOLE 0
#    define LITENPU_BM_DCACHE_FROM_WHOLE 0
#  endif
#  if LITENPU_BM_HAS_L2
#    if defined(HAS_FLUSH_L2_CACHE_RANGE)
#      define LITENPU_BM_L2_WHOLE 0
#    else
#      define LITENPU_BM_L2_WHOLE 1
#    endif
#  else
#    define LITENPU_BM_L2_WHOLE 0
#  endif
#  define LITENPU_BM_SYNC_CAP_TO \
      (((!LITENPU_BM_HAS_DCACHE || LITENPU_BM_DCACHE_TO_WHOLE) && \
        (!LITENPU_BM_HAS_L2 || LITENPU_BM_L2_WHOLE)) \
        ? (uint32_t)LITENPU_SYNC_CAP_TO_FULL_CACHE : 0u)
#  define LITENPU_BM_SYNC_CAP_FROM \
      (((!LITENPU_BM_HAS_DCACHE || LITENPU_BM_DCACHE_FROM_WHOLE) && \
        (!LITENPU_BM_HAS_L2 || LITENPU_BM_L2_WHOLE)) \
        ? (uint32_t)LITENPU_SYNC_CAP_FROM_FULL_CACHE : 0u)
#  define LITENPU_BM_SYNC_CAPS (LITENPU_BM_SYNC_CAP_TO | LITENPU_BM_SYNC_CAP_FROM)
#else
#  define LITENPU_BM_SYNC_CAPS 0u
#endif

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

#ifndef LITENPU_CSR_MMIO_FALLBACK
#define LITENPU_CSR_MMIO_FALLBACK 0xF0008000UL
#endif

#ifndef CONFIG_CLOCK_FREQUENCY
#define CONFIG_CLOCK_FREQUENCY 100000000UL
#endif

#ifndef LITENPU_BM_DEFAULT_ARENA_BYTES
#define LITENPU_BM_DEFAULT_ARENA_BYTES (256u * 1024u)
#endif

#ifndef LITENPU_BM_MAX_ALLOC_BLOCKS
#define LITENPU_BM_MAX_ALLOC_BLOCKS 128u
#endif

#if defined(__riscv) && defined(MAIN_RAM_SIZE) && ((MAIN_RAM_SIZE + 0UL) >= 0x00400000UL)
#define LITENPU_BM_USE_HIGH_DRAM_ARENA 1
#else
#define LITENPU_BM_USE_HIGH_DRAM_ARENA 0
static uint8_t g_bm_default_arena[LITENPU_BM_DEFAULT_ARENA_BYTES] __attribute__((aligned(64)));
#endif

typedef struct {
    uintptr_t offset;
    size_t    size;
    uint8_t   used;
} litenpu_bm_block_t;

typedef struct {
    uint8_t            in_use;
    uint32_t           num_cores;
    uintptr_t          csr_bases[LITENPU_MAX_CORES];
    litenpu_dev_addr_t dma_phys_offset;
    uint32_t           clock_hz;
    uint8_t           *arena_base;
    size_t             arena_bytes;
    litenpu_bm_block_t blocks[LITENPU_BM_MAX_ALLOC_BLOCKS];
    uint32_t           num_blocks;
    uint32_t           timer_last32;
    uint64_t           timer_acc_us;
    uint64_t           timer_frac;
    uint32_t           us_mult;
    uint8_t            us_shift;
    uint8_t            timer0_ready;
    uint64_t           sw_tick;
} litenpu_bm_ctx_t;

static litenpu_bm_ctx_t g_bm_ctx;
static volatile uint32_t g_bm_irq_events = 0u;

#if defined(__riscv) || (defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_TIMER0_BASE))
static uint64_t bm_udivmod64_32(uint64_t num, uint32_t den, uint32_t *rem_out)
{
    if ((num >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        if (rem_out != NULL) {
            *rem_out = n32 % den;
        }
        return (uint64_t)(n32 / den);
    } else {
        uint64_t quot = 0ULL;
        uint64_t rem  = 0ULL;
        int bit;
        for (bit = 63; bit >= 0; --bit) {
            rem = (rem << 1) | ((num >> (uint32_t)bit) & 1ULL);
            if (rem >= (uint64_t)den) {
                rem  -= (uint64_t)den;
                quot |= (1ULL << (uint32_t)bit);
            }
        }
        if (rem_out != NULL) {
            *rem_out = (uint32_t)rem;
        }
        return quot;
    }
}
#endif

#if defined(__riscv) || (defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_TIMER0_BASE))
/* Precompute fixed-point cycles->microseconds reciprocal once per open (no divisor per poll). */
static void bm_timebase_init(litenpu_bm_ctx_t *ctx)
{
    uint32_t hz;
    int shift;

    if (ctx == NULL) {
        return;
    }
    hz = (ctx->clock_hz != 0u) ? ctx->clock_hz : 100000000u;
    ctx->timer_last32 = 0u;
    ctx->timer_acc_us = 0ULL;
    ctx->timer_frac   = 0ULL;
    ctx->timer0_ready = 0u;
    ctx->us_mult      = 0u;
    ctx->us_shift     = 0u;
    for (shift = 32; shift >= 0; --shift) {
        uint64_t scaled = (uint64_t)1000000ULL << (uint32_t)shift;
        uint32_t rem    = 0u;
        uint64_t mult   = bm_udivmod64_32(scaled, hz, &rem);
        if ((uint64_t)rem * 2ULL >= (uint64_t)hz) {
            mult += 1ULL;
        }
        if (mult <= 0xFFFFFFFFULL) {
            ctx->us_mult  = (uint32_t)mult;
            ctx->us_shift = (uint8_t)shift;
            return;
        }
    }
    ctx->us_mult = 1u;
    ctx->us_shift = 0u;
}
#endif

void litenpu_bm_notify_irq(uint32_t core_mask)
{
    g_bm_irq_events |= core_mask;
}

/* Default ordering barrier; standalone host tests may override to observe fence placement. */
#ifndef LITENPU_BM_MEMORY_FENCE
#if defined(__riscv)
#define LITENPU_BM_MEMORY_FENCE() __asm__ __volatile__("fence iorw, iorw" : : : "memory")
#else
#define LITENPU_BM_MEMORY_FENCE() __asm__ __volatile__("" : : : "memory")
#endif
#endif

static inline void bm_memory_fence(void)
{
    LITENPU_BM_MEMORY_FENCE();
}

#if LITENPU_BM_HAS_DCACHE || LITENPU_BM_HAS_L2
static int bm_sync_range_clip(void *host_ptr, uint64_t size, void **base_out, size_t *len_out)
{
    uintptr_t base;
    uint64_t max_len;

    if (host_ptr == NULL || size == 0ULL) {
        *base_out = NULL;
        *len_out = 0u;
        return 0;
    }
    base = (uintptr_t)host_ptr;
    max_len = (uint64_t)(~(uintptr_t)0) - (uint64_t)base + 1ULL;
    if (size > max_len) {
        size = max_len;
    }
    if (size > (uint64_t)(~(size_t)0)) {
        size = (uint64_t)(~(size_t)0);
    }
    if (size == 0ULL) {
        *base_out = NULL;
        *len_out = 0u;
        return 0;
    }
    *base_out = host_ptr;
    *len_out = (size_t)size;
    return 1;
}
#endif

#if LITENPU_BM_HAS_DCACHE
static void bm_dcache_clean_range(void *base, size_t len)
{
#if defined(HAS_CLEAN_CPU_DCACHE_RANGE)
    clean_cpu_dcache_range(base, len);
#elif defined(HAS_FLUSH_CPU_DCACHE_RANGE)
    flush_cpu_dcache_range(base, len);
#else
    (void)base;
    (void)len;
    flush_cpu_dcache();
#endif
}

static void bm_dcache_invalidate_range(void *base, size_t len)
{
#if defined(HAS_INVD_CPU_DCACHE_RANGE)
    invd_cpu_dcache_range(base, len);
#elif defined(HAS_FLUSH_CPU_DCACHE_RANGE)
    flush_cpu_dcache_range(base, len);
#else
    (void)base;
    (void)len;
    flush_cpu_dcache();
#endif
}
#endif

#if LITENPU_BM_HAS_L2
static void bm_l2_cache_maintain(void *base, size_t len)
{
#if defined(HAS_FLUSH_L2_CACHE_RANGE)
    flush_l2_cache_range(base, len);
#else
    (void)base;
    (void)len;
    flush_l2_cache();
#endif
}
#endif

static litenpu_dev_addr_t bm_default_dma_offset(void)
{
#if defined(LITENPU_DMA_PHYS_OFFSET_LO) && defined(LITENPU_DMA_PHYS_OFFSET_HI)
    return (((uint64_t)(uint32_t)LITENPU_DMA_PHYS_OFFSET_HI) << 32) |
           (uint64_t)(uint32_t)LITENPU_DMA_PHYS_OFFSET_LO;
#elif defined(LITENPU_DMA_WISHBONE)
    return 0ULL;
#else
    return (litenpu_dev_addr_t)(uintptr_t)MAIN_RAM_BASE;
#endif
}

static uint32_t bm_discover_cores(uintptr_t bases[LITENPU_MAX_CORES])
{
    uint32_t n = 0u;
#ifdef CSR_LITENPU_BASE
    bases[n++] = (uintptr_t)CSR_LITENPU_BASE;
#endif
#ifdef CSR_LITENPU1_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU1_BASE; }
#endif
#ifdef CSR_LITENPU2_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU2_BASE; }
#endif
#ifdef CSR_LITENPU3_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU3_BASE; }
#endif
#ifdef CSR_LITENPU4_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU4_BASE; }
#endif
#ifdef CSR_LITENPU5_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU5_BASE; }
#endif
#ifdef CSR_LITENPU6_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU6_BASE; }
#endif
#ifdef CSR_LITENPU7_BASE
    if (n < LITENPU_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITENPU7_BASE; }
#endif
    if (n == 0u) {
        bases[0] = (uintptr_t)LITENPU_CSR_MMIO_FALLBACK;
        n = 1u;
    }
    return n;
}

static int bm_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    const litenpu_baremetal_cfg_t *cfg = (const litenpu_baremetal_cfg_t *)backend_cfg;
    litenpu_bm_ctx_t *ctx = &g_bm_ctx;
    uint32_t i;

    (void)uri;
    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ctx->in_use != 0u) {
        return LITENPU_ERR_BUSY;
    }

    ctx->in_use          = 1u;
    ctx->timer_last32    = 0u;
    ctx->timer_acc_us    = 0ULL;
    ctx->timer_frac      = 0ULL;
    ctx->timer0_ready    = 0u;
    ctx->sw_tick         = 0ULL;
    g_bm_irq_events      = 0u;
    ctx->clock_hz        = (uint32_t)CONFIG_CLOCK_FREQUENCY;
    ctx->dma_phys_offset = bm_default_dma_offset();
    ctx->num_cores       = bm_discover_cores(ctx->csr_bases);

    if (cfg != NULL) {
        if (cfg->clock_hz != 0u) {
            ctx->clock_hz = cfg->clock_hz;
        }
        if (cfg->use_custom_dma_offset != 0u) {
            ctx->dma_phys_offset = cfg->dma_phys_offset;
        }
        if (cfg->num_cores != 0u) {
            uint32_t cnt = (cfg->num_cores > LITENPU_MAX_CORES) ? LITENPU_MAX_CORES : cfg->num_cores;
            ctx->num_cores = cnt;
            for (i = 0u; i < cnt; ++i) {
                ctx->csr_bases[i] = cfg->csr_bases[i];
            }
        }
    }
    if (ctx->clock_hz == 0u) {
        ctx->clock_hz = 100000000u;
    }
#if defined(__riscv) || (defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_TIMER0_BASE))
    bm_timebase_init(ctx);
#endif

    if (cfg != NULL && cfg->arena_base != NULL && cfg->arena_bytes >= LITENPU_ALIGN_BYTES) {
        uintptr_t raw = (uintptr_t)cfg->arena_base;
        uintptr_t aligned = (raw + (LITENPU_ALIGN_BYTES - 1u)) & ~((uintptr_t)LITENPU_ALIGN_BYTES - 1u);
        size_t    trim = (size_t)(aligned - raw);
        ctx->arena_base  = (uint8_t *)aligned;
        ctx->arena_bytes = (cfg->arena_bytes > trim) ? (cfg->arena_bytes - trim) : 0u;
    } else {
#if LITENPU_BM_USE_HIGH_DRAM_ARENA
        /* LiteX `mem.h` spells MAIN_RAM_BASE/SIZE as signed `long`/`int`; sum in `uintptr_t` to avoid
         * signed overflow when RAM top reaches 0x80000000 (e.g. 1 GiB @ 0x40000000 on RV32). */
        ctx->arena_base  = (uint8_t *)((uintptr_t)MAIN_RAM_BASE + (uintptr_t)MAIN_RAM_SIZE - (uintptr_t)0x00400000UL);
        ctx->arena_bytes = 0x00300000UL; /* 3 MiB below top-1 MiB HAL descriptor scratch */
#else
        ctx->arena_base  = g_bm_default_arena;
        ctx->arena_bytes = sizeof(g_bm_default_arena);
#endif
    }

    ctx->num_blocks        = 1u;
    ctx->blocks[0].offset  = 0u;
    ctx->blocks[0].size    = ctx->arena_bytes;
    ctx->blocks[0].used    = 0u;

    *bctx_out = ctx;
    return LITENPU_OK;
}

static void bm_close(void *bctx)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    if (ctx != NULL) {
        ctx->in_use     = 0u;
        ctx->num_blocks = 0u;
    }
}

static uint32_t bm_get_num_cores(void *bctx)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    return (ctx != NULL) ? ctx->num_cores : 0u;
}

static uint32_t bm_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    uintptr_t addr;
    if (ctx == NULL || core_id >= ctx->num_cores) {
        return 0u;
    }
    addr = ctx->csr_bases[core_id] + (uintptr_t)reg_offset;
#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_ACCESSORS_DEFINED)
    return csr_read_simple((unsigned long)addr);
#else
    return *(volatile const uint32_t *)addr;
#endif
}

static void bm_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    uintptr_t addr;
    if (ctx == NULL || core_id >= ctx->num_cores) {
        return;
    }
    addr = ctx->csr_bases[core_id] + (uintptr_t)reg_offset;
#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_ACCESSORS_DEFINED)
    csr_write_simple(val, (unsigned long)addr);
#else
    *(volatile uint32_t *)addr = val;
#endif
}

static int bm_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= ctx->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_decode_core_caps_csrs(
        core_id,
        bm_reg_read32(bctx, core_id, LITENPU_REG_CAPS0),
        bm_reg_read32(bctx, core_id, LITENPU_REG_CAPS1),
        bm_reg_read32(bctx, core_id, LITENPU_REG_DTYPE_MASK),
        bm_reg_read32(bctx, core_id, LITENPU_REG_FEATURE_MASK),
        bm_reg_read32(bctx, core_id, LITENPU_REG_TOPOLOGY_INFO),
        bm_reg_read32(bctx, core_id, LITENPU_REG_CMDQ_STATUS),
        bm_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_LO),
        bm_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_HI),
        ctx->dma_phys_offset,
        out);
    return LITENPU_OK;
}

static int bm_insert_block(litenpu_bm_ctx_t *ctx, uint32_t idx, uintptr_t off, size_t sz, uint8_t used)
{
    uint32_t k;
    if (ctx->num_blocks >= LITENPU_BM_MAX_ALLOC_BLOCKS) {
        return LITENPU_ERR_POOL_EXHAUSTED;
    }
    for (k = ctx->num_blocks; k > idx; --k) {
        ctx->blocks[k] = ctx->blocks[k - 1u];
    }
    ctx->blocks[idx].offset = off;
    ctx->blocks[idx].size   = sz;
    ctx->blocks[idx].used   = used;
    ctx->num_blocks += 1u;
    return LITENPU_OK;
}

static int bm_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    size_t req_align = LITENPU_ALIGN_BYTES;
    size_t req_size;
    uint32_t i;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size == 0ULL || size > (uint64_t)ctx->arena_bytes) {
        return LITENPU_ERR_NO_MEM;
    }
    if (align > (uint64_t)req_align) {
        if ((align & (align - 1ULL)) != 0ULL || align > (uint64_t)ctx->arena_bytes) {
            return LITENPU_ERR_ALIGNMENT;
        }
        req_align = (size_t)align;
    }
    req_size = (size_t)((size + (LITENPU_ALIGN_BYTES - 1ULL)) & ~((uint64_t)LITENPU_ALIGN_BYTES - 1ULL));

    for (i = 0u; i < ctx->num_blocks; ++i) {
        uintptr_t base_addr;
        uintptr_t aligned_addr;
        size_t    pad;
        if (ctx->blocks[i].used != 0u) {
            continue;
        }
        base_addr    = (uintptr_t)ctx->arena_base + ctx->blocks[i].offset;
        aligned_addr = (base_addr + (req_align - 1u)) & ~((uintptr_t)req_align - 1u);
        pad          = (size_t)(aligned_addr - base_addr);
        if (ctx->blocks[i].size < pad + req_size) {
            continue;
        }
        if ((uint64_t)aligned_addr < ctx->dma_phys_offset) {
            return LITENPU_ERR_BOUNDS;
        }
        if (pad > 0u) {
            if (bm_insert_block(ctx, i, ctx->blocks[i].offset, pad, 0u) != LITENPU_OK) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            i += 1u;
            ctx->blocks[i].offset += pad;
            ctx->blocks[i].size   -= pad;
        }
        if (ctx->blocks[i].size > req_size) {
            if (bm_insert_block(ctx, i + 1u, ctx->blocks[i].offset + req_size,
                                ctx->blocks[i].size - req_size, 0u) != LITENPU_OK) {
                return LITENPU_ERR_POOL_EXHAUSTED;
            }
            ctx->blocks[i].size = req_size;
        }
        ctx->blocks[i].used = 1u;
        *host_ptr_out = (void *)((uintptr_t)ctx->arena_base + ctx->blocks[i].offset);
        *dev_addr_out = (uint64_t)(uintptr_t)(*host_ptr_out) - ctx->dma_phys_offset;
        return LITENPU_OK;
    }

    return LITENPU_ERR_NO_MEM;
}

static void bm_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    uintptr_t off;
    uint32_t i;

    (void)dev_addr;
    (void)size;
    if (ctx == NULL || host_ptr == NULL) {
        return;
    }
    if ((uintptr_t)host_ptr < (uintptr_t)ctx->arena_base ||
        (uintptr_t)host_ptr >= (uintptr_t)ctx->arena_base + ctx->arena_bytes) {
        return;
    }
    off = (uintptr_t)host_ptr - (uintptr_t)ctx->arena_base;

    for (i = 0u; i < ctx->num_blocks; ++i) {
        if (ctx->blocks[i].offset == off && ctx->blocks[i].used != 0u) {
            ctx->blocks[i].used = 0u;
            if (i + 1u < ctx->num_blocks && ctx->blocks[i + 1u].used == 0u) {
                uint32_t k;
                ctx->blocks[i].size += ctx->blocks[i + 1u].size;
                for (k = i + 1u; k + 1u < ctx->num_blocks; ++k) {
                    ctx->blocks[k] = ctx->blocks[k + 1u];
                }
                ctx->num_blocks -= 1u;
            }
            if (i > 0u && ctx->blocks[i - 1u].used == 0u) {
                uint32_t k;
                ctx->blocks[i - 1u].size += ctx->blocks[i].size;
                for (k = i; k + 1u < ctx->num_blocks; ++k) {
                    ctx->blocks[k] = ctx->blocks[k + 1u];
                }
                ctx->num_blocks -= 1u;
            }
            return;
        }
    }
}

static int bm_mem_sync64(
    void               *bctx,
    litenpu_dev_addr_t  dev_addr,
    void               *host_ptr,
    uint64_t            size,
    uint32_t            dir)
{
#if LITENPU_BM_HAS_DCACHE || LITENPU_BM_HAS_L2
    void  *range_base = NULL;
    size_t range_len  = 0u;
    int    have_range;
#endif

    (void)bctx;
    (void)dev_addr;
#if !(LITENPU_BM_HAS_DCACHE || LITENPU_BM_HAS_L2)
    (void)host_ptr;
    (void)size;
#else
    have_range = bm_sync_range_clip(host_ptr, size, &range_base, &range_len);
#endif

    if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
#if LITENPU_BM_HAS_DCACHE
        if (have_range != 0) {
            bm_dcache_clean_range(range_base, range_len);
        }
#endif
#if LITENPU_BM_HAS_L2
        if (have_range != 0) {
            bm_l2_cache_maintain(range_base, range_len);
        }
#endif
        bm_memory_fence();
    }
    if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
#if LITENPU_BM_HAS_L2
        if (have_range != 0) {
            bm_l2_cache_maintain(range_base, range_len);
        }
#endif
#if LITENPU_BM_HAS_DCACHE
        if (have_range != 0) {
            bm_dcache_invalidate_range(range_base, range_len);
        }
#endif
        bm_memory_fence();
    }
    return LITENPU_OK;
}

#if defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen >= 64)
static uint64_t bm_now_us_rv64(uint64_t cyc, uint32_t hz)
{
    uint32_t rem = 0u;
    uint64_t sec = bm_udivmod64_32(cyc, hz, &rem);
    return sec * 1000000ULL + bm_udivmod64_32((uint64_t)rem * 1000000ULL, hz, NULL);
}
#endif

#if (defined(__riscv) || (defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_TIMER0_BASE))) && \
    !(defined(__riscv_xlen) && (__riscv_xlen >= 64))
static uint64_t bm_now_us_acc(litenpu_bm_ctx_t *ctx, uint32_t cur32, uint32_t hz)
{
    uint32_t delta32;
    uint64_t frac;
    uint64_t mask;

    if (ctx == NULL) {
        uint32_t rem = 0u;
        uint64_t cyc = (uint64_t)cur32;
        uint64_t sec = bm_udivmod64_32(cyc, hz, &rem);
        return sec * 1000000ULL + bm_udivmod64_32((uint64_t)rem * 1000000ULL, hz, NULL);
    }
    delta32           = (uint32_t)(cur32 - ctx->timer_last32);
    ctx->timer_last32 = cur32;
    frac = (uint64_t)delta32 * (uint64_t)ctx->us_mult + ctx->timer_frac;
    if (ctx->us_shift == 0u) {
        ctx->timer_acc_us += frac;
        ctx->timer_frac    = 0ULL;
    } else {
        ctx->timer_acc_us += (frac >> ctx->us_shift);
        mask               = (1ULL << ctx->us_shift) - 1ULL;
        ctx->timer_frac    = frac & mask;
    }
    return ctx->timer_acc_us;
}
#endif

static uint64_t bm_now_us(void *bctx)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    uint32_t hz = (ctx != NULL && ctx->clock_hz != 0u) ? ctx->clock_hz : (uint32_t)CONFIG_CLOCK_FREQUENCY;
#if defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen >= 64)
    uint64_t cyc;
    __asm__ __volatile__("rdcycle %0" : "=r"(cyc));
    return bm_now_us_rv64(cyc, hz);
#elif defined(__riscv)
    uint32_t lo;
    /* Standard RV32 VexRiscv provides `rdcycle` (0xC00) without `rdcycleh` (0xC80). */
    __asm__ __volatile__("rdcycle %0" : "=r"(lo));
    return bm_now_us_acc(ctx, lo, hz);
#elif defined(LITENPU_HAS_GENERATED_CSR) && defined(CSR_TIMER0_BASE)
    uint32_t cur32;

    if (ctx == NULL || ctx->timer0_ready == 0u) {
        timer0_en_write(0u);
        timer0_reload_write(0xFFFFFFFFu);
        timer0_load_write(0xFFFFFFFFu);
        timer0_en_write(1u);
        if (ctx != NULL) {
            ctx->timer_last32 = 0u;
            ctx->timer0_ready = 1u;
        }
    }
    timer0_update_value_write(1u);
    cur32 = 0xFFFFFFFFu - timer0_value_read();
    return bm_now_us_acc(ctx, cur32, hz);
#else
    (void)hz;
    if (ctx != NULL) {
        ctx->sw_tick += 1ULL;
        return ctx->sw_tick;
    }
    return 0ULL;
#endif
}

#ifndef LITENPU_BM_IRQ_SPIN_ITERS
#define LITENPU_BM_IRQ_SPIN_ITERS 64u
#endif

static uint32_t bm_check_ready_cores(void *bctx, const litenpu_bm_ctx_t *ctx, uint32_t core_mask)
{
    uint32_t ready = (g_bm_irq_events & core_mask);
    uint32_t c;

    if (ready != core_mask) {
        for (c = 0u; c < ctx->num_cores; ++c) {
            uint32_t bit = (1u << c);
            if ((core_mask & bit) != 0u && (ready & bit) == 0u) {
                uint32_t irq = bm_reg_read32(bctx, c, LITENPU_REG_IRQ_STATUS);
                uint32_t st  = bm_reg_read32(bctx, c, LITENPU_REG_STATUS);
                if (irq != 0u || (st & LITENPU_STATUS_ERR_MASK) != 0u) {
                    ready |= bit;
                }
            }
        }
    }
    if (ready != 0u) {
#if defined(__riscv) && defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_CPU_HAS_INTERRUPT)
        unsigned int prev_ie = irq_getie();
        irq_setie(0u);
        g_bm_irq_events &= ~ready;
        irq_setie(prev_ie);
#else
        g_bm_irq_events &= ~ready;
#endif
    }
    return ready;
}

#if defined(__riscv) && defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_CPU_HAS_INTERRUPT) && \
    (defined(LITENPU_INTERRUPT) || (defined(LITENPU_BAREMETAL_USE_WFI) && (LITENPU_BAREMETAL_USE_WFI > 0)))
static uint32_t bm_irq_mask_for_cores(uint32_t core_mask)
{
    uint32_t pic_mask = 0u;
#ifdef LITENPU_INTERRUPT
    if ((core_mask & (1u << 0)) != 0u) { pic_mask |= (1u << LITENPU_INTERRUPT); }
#endif
#ifdef LITENPU1_INTERRUPT
    if ((core_mask & (1u << 1)) != 0u) { pic_mask |= (1u << LITENPU1_INTERRUPT); }
#endif
#ifdef LITENPU2_INTERRUPT
    if ((core_mask & (1u << 2)) != 0u) { pic_mask |= (1u << LITENPU2_INTERRUPT); }
#endif
#ifdef LITENPU3_INTERRUPT
    if ((core_mask & (1u << 3)) != 0u) { pic_mask |= (1u << LITENPU3_INTERRUPT); }
#endif
#ifdef LITENPU4_INTERRUPT
    if ((core_mask & (1u << 4)) != 0u) { pic_mask |= (1u << LITENPU4_INTERRUPT); }
#endif
#ifdef LITENPU5_INTERRUPT
    if ((core_mask & (1u << 5)) != 0u) { pic_mask |= (1u << LITENPU5_INTERRUPT); }
#endif
#ifdef LITENPU6_INTERRUPT
    if ((core_mask & (1u << 6)) != 0u) { pic_mask |= (1u << LITENPU6_INTERRUPT); }
#endif
#ifdef LITENPU7_INTERRUPT
    if ((core_mask & (1u << 7)) != 0u) { pic_mask |= (1u << LITENPU7_INTERRUPT); }
#endif
    (void)core_mask;
    return pic_mask;
}
#endif

static int bm_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    litenpu_bm_ctx_t *ctx = (litenpu_bm_ctx_t *)bctx;
    uint64_t start_us;
    uint64_t timeout_us;
    uint32_t ready;

    if (ctx == NULL || ready_mask_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    start_us   = (timeout_ms != 0u) ? bm_now_us(bctx) : 0ULL;
    timeout_us = (uint64_t)timeout_ms * 1000ULL;

#if defined(__riscv) && defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_CPU_HAS_INTERRUPT) && \
    (defined(LITENPU_INTERRUPT) || (defined(LITENPU_BAREMETAL_USE_WFI) && (LITENPU_BAREMETAL_USE_WFI > 0)))
    {
        uint32_t spin;
        uint32_t pic_mask = bm_irq_mask_for_cores(core_mask);

        for (spin = 0u; spin < LITENPU_BM_IRQ_SPIN_ITERS; ++spin) {
            ready = bm_check_ready_cores(bctx, ctx, core_mask);
            if (ready != 0u) {
                *ready_mask_out = ready;
                return LITENPU_OK;
            }
            if (timeout_ms == 0u || (bm_now_us(bctx) - start_us) >= timeout_us) {
                *ready_mask_out = 0u;
                return LITENPU_ERR_HAL_TIMEOUT;
            }
        }

        for (;;) {
            if (pic_mask != 0u && irq_getie() != 0u && (irq_getmask() & pic_mask) != 0u) {
                irq_setie(0u);
                ready = bm_check_ready_cores(bctx, ctx, core_mask);
                if (ready != 0u) {
                    irq_setie(1u);
                    *ready_mask_out = ready;
                    return LITENPU_OK;
                }
                if (timeout_ms == 0u || (bm_now_us(bctx) - start_us) >= timeout_us) {
                    irq_setie(1u);
                    *ready_mask_out = 0u;
                    return LITENPU_ERR_HAL_TIMEOUT;
                }
                __asm__ __volatile__("wfi");
                irq_setie(1u);
            } else {
                ready = bm_check_ready_cores(bctx, ctx, core_mask);
                if (ready != 0u) {
                    *ready_mask_out = ready;
                    return LITENPU_OK;
                }
                if (timeout_ms == 0u || (bm_now_us(bctx) - start_us) >= timeout_us) {
                    *ready_mask_out = 0u;
                    return LITENPU_ERR_HAL_TIMEOUT;
                }
                __asm__ __volatile__("nop");
            }
        }
    }
#else
    for (;;) {
        ready = bm_check_ready_cores(bctx, ctx, core_mask);
        if (ready != 0u) {
            *ready_mask_out = ready;
            return LITENPU_OK;
        }
        if (timeout_ms == 0u || (bm_now_us(bctx) - start_us) >= timeout_us) {
            *ready_mask_out = 0u;
            return LITENPU_ERR_HAL_TIMEOUT;
        }
#if defined(__riscv)
        __asm__ __volatile__("nop");
#endif
    }
#endif
}

static const litenpu_backend_ops_t g_bm_backend_ops = {
    "baremetal",
    bm_open,
    bm_close,
    bm_get_num_cores,
    bm_get_core_topology,
    bm_reg_read32,
    bm_reg_write32,
    bm_mem_alloc64,
    bm_mem_free64,
    bm_mem_sync64,
    bm_wait_irq,
    bm_now_us
};

const litenpu_backend_ops_t *litenpu_backend_baremetal_ops(void)
{
    return &g_bm_backend_ops;
}

static const litenpu_backend_sync_caps_registration_t g_litenpu_baremetal_sync_caps_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_SYNC_CAPS_SECTION) = {
        &g_bm_backend_ops,
        (uint32_t)LITENPU_BM_SYNC_CAPS
    };

static const litenpu_backend_registration_t g_litenpu_baremetal_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "baremetal",
        litenpu_backend_baremetal_ops,
        NULL
    };
