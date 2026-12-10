/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 Bare-Metal LiteX SoC Backend (`litexnn_backend_ops_t`):
 *   - Auto-discovers 1..8 LiteXNNCore CSR banks from <generated/csr.h>.
 *   - Translates CPU physical addresses via 64-bit dma_phys_offset.
 *   - Zero-malloc 64B-aligned coalescing block allocator over static DDR/BSS arena.
 *   - Dual-cache maintenance (CPU D-Cache + optional L2) & RISC-V rdcycle timer.
 */

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITEXNN_HAS_GENERATED_CSR 1
#  endif
#  if __has_include(<generated/mem.h>)
#    define LITEXNN_HAS_GENERATED_MEM 1
#  endif
#endif

#ifdef LITEXNN_HAS_GENERATED_CSR
#  if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#  endif
#  if defined(__STRICT_ANSI__) && !defined(asm)
#    define asm __asm__
#    define LITEXNN_BM_UNDEF_ASM 1
#  endif
#  include <generated/soc.h>
#  include <generated/csr.h>
#  include <system.h>
#  ifdef LITEXNN_BM_UNDEF_ASM
#    undef asm
#    undef LITEXNN_BM_UNDEF_ASM
#  endif
#  if defined(__GNUC__)
#    pragma GCC diagnostic pop
#  endif
#endif

#ifdef LITEXNN_HAS_GENERATED_MEM
#include <generated/mem.h>
#endif

#include "litexnn_baremetal.h"

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

#ifndef LITEXNN_CSR_MMIO_FALLBACK
#define LITEXNN_CSR_MMIO_FALLBACK 0xF0008000UL
#endif

#ifndef CONFIG_CLOCK_FREQUENCY
#define CONFIG_CLOCK_FREQUENCY 100000000UL
#endif

#ifndef LITEXNN_BM_DEFAULT_ARENA_BYTES
#define LITEXNN_BM_DEFAULT_ARENA_BYTES (256u * 1024u)
#endif

#ifndef LITEXNN_BM_MAX_ALLOC_BLOCKS
#define LITEXNN_BM_MAX_ALLOC_BLOCKS 128u
#endif

#if defined(__riscv) && defined(MAIN_RAM_SIZE) && ((MAIN_RAM_SIZE + 0UL) >= 0x00400000UL)
#define LITEXNN_BM_USE_HIGH_DRAM_ARENA 1
#else
#define LITEXNN_BM_USE_HIGH_DRAM_ARENA 0
static uint8_t g_bm_default_arena[LITEXNN_BM_DEFAULT_ARENA_BYTES] __attribute__((aligned(64)));
#endif

typedef struct {
    uintptr_t offset;
    size_t    size;
    uint8_t   used;
} litexnn_bm_block_t;

typedef struct {
    uint8_t            in_use;
    uint32_t           num_cores;
    uintptr_t          csr_bases[LITEXNN_MAX_CORES];
    litexnn_dev_addr_t dma_phys_offset;
    uint32_t           clock_hz;
    uint8_t           *arena_base;
    size_t             arena_bytes;
    litexnn_bm_block_t blocks[LITEXNN_BM_MAX_ALLOC_BLOCKS];
    uint32_t           num_blocks;
    uint64_t           sw_tick;
} litexnn_bm_ctx_t;

static litexnn_bm_ctx_t g_bm_ctx;

static inline void bm_memory_fence(void)
{
#if defined(__riscv)
    __asm__ __volatile__("fence iorw, iorw" : : : "memory");
#else
    __asm__ __volatile__("" : : : "memory");
#endif
}

static litexnn_dev_addr_t bm_default_dma_offset(void)
{
#if defined(LITEXNN_DMA_PHYS_OFFSET_LO) && defined(LITEXNN_DMA_PHYS_OFFSET_HI)
    return (((uint64_t)(uint32_t)LITEXNN_DMA_PHYS_OFFSET_HI) << 32) |
           (uint64_t)(uint32_t)LITEXNN_DMA_PHYS_OFFSET_LO;
#elif defined(LITEXNN_DMA_WISHBONE)
    return 0ULL;
#else
    return (litexnn_dev_addr_t)(uintptr_t)MAIN_RAM_BASE;
#endif
}

static uint32_t bm_discover_cores(uintptr_t bases[LITEXNN_MAX_CORES])
{
    uint32_t n = 0u;
#ifdef CSR_LITEXNN_BASE
    bases[n++] = (uintptr_t)CSR_LITEXNN_BASE;
#endif
#ifdef CSR_LITEXNN1_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN1_BASE; }
#endif
#ifdef CSR_LITEXNN2_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN2_BASE; }
#endif
#ifdef CSR_LITEXNN3_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN3_BASE; }
#endif
#ifdef CSR_LITEXNN4_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN4_BASE; }
#endif
#ifdef CSR_LITEXNN5_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN5_BASE; }
#endif
#ifdef CSR_LITEXNN6_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN6_BASE; }
#endif
#ifdef CSR_LITEXNN7_BASE
    if (n < LITEXNN_MAX_CORES) { bases[n++] = (uintptr_t)CSR_LITEXNN7_BASE; }
#endif
    if (n == 0u) {
        bases[0] = (uintptr_t)LITEXNN_CSR_MMIO_FALLBACK;
        n = 1u;
    }
    return n;
}

static int bm_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    const litexnn_baremetal_cfg_t *cfg = (const litexnn_baremetal_cfg_t *)backend_cfg;
    litexnn_bm_ctx_t *ctx = &g_bm_ctx;
    uint32_t i;

    (void)uri;
    if (bctx_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (ctx->in_use != 0u) {
        return LITEXNN_ERR_BUSY;
    }

    ctx->in_use          = 1u;
    ctx->sw_tick         = 0ULL;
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
            uint32_t cnt = (cfg->num_cores > LITEXNN_MAX_CORES) ? LITEXNN_MAX_CORES : cfg->num_cores;
            ctx->num_cores = cnt;
            for (i = 0u; i < cnt; ++i) {
                ctx->csr_bases[i] = cfg->csr_bases[i];
            }
        }
    }
    if (ctx->clock_hz == 0u) {
        ctx->clock_hz = 100000000u;
    }

    if (cfg != NULL && cfg->arena_base != NULL && cfg->arena_bytes >= LITEXNN_ALIGN_BYTES) {
        uintptr_t raw = (uintptr_t)cfg->arena_base;
        uintptr_t aligned = (raw + (LITEXNN_ALIGN_BYTES - 1u)) & ~((uintptr_t)LITEXNN_ALIGN_BYTES - 1u);
        size_t    trim = (size_t)(aligned - raw);
        ctx->arena_base  = (uint8_t *)aligned;
        ctx->arena_bytes = (cfg->arena_bytes > trim) ? (cfg->arena_bytes - trim) : 0u;
    } else {
#if LITEXNN_BM_USE_HIGH_DRAM_ARENA
        ctx->arena_base  = (uint8_t *)(uintptr_t)(MAIN_RAM_BASE + MAIN_RAM_SIZE - 0x00400000UL);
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
    return LITEXNN_OK;
}

static void bm_close(void *bctx)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    if (ctx != NULL) {
        ctx->in_use     = 0u;
        ctx->num_blocks = 0u;
    }
}

static uint32_t bm_get_num_cores(void *bctx)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    return (ctx != NULL) ? ctx->num_cores : 0u;
}

static uint32_t bm_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    uintptr_t addr;
    if (ctx == NULL || core_id >= ctx->num_cores) {
        return 0u;
    }
    addr = ctx->csr_bases[core_id] + (uintptr_t)reg_offset;
#if defined(LITEXNN_HAS_GENERATED_CSR) && defined(CSR_ACCESSORS_DEFINED)
    return csr_read_simple((unsigned long)addr);
#else
    return *(volatile const uint32_t *)addr;
#endif
}

static void bm_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    uintptr_t addr;
    if (ctx == NULL || core_id >= ctx->num_cores) {
        return;
    }
    addr = ctx->csr_bases[core_id] + (uintptr_t)reg_offset;
#if defined(LITEXNN_HAS_GENERATED_CSR) && defined(CSR_ACCESSORS_DEFINED)
    csr_write_simple(val, (unsigned long)addr);
#else
    *(volatile uint32_t *)addr = val;
#endif
}

static int bm_get_core_topology(void *bctx, uint32_t core_id, litexnn_core_caps_t *out)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    if (ctx == NULL || out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (core_id >= ctx->num_cores) {
        return LITEXNN_ERR_INVALID_ARG;
    }
    litexnn_decode_core_caps_csrs(
        core_id,
        bm_reg_read32(bctx, core_id, LITEXNN_REG_CAPS0),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_CAPS1),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_DTYPE_MASK),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_FEATURE_MASK),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_TOPOLOGY_INFO),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_CMDQ_STATUS),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_VRAM_BYTES_LO),
        bm_reg_read32(bctx, core_id, LITEXNN_REG_VRAM_BYTES_HI),
        ctx->dma_phys_offset,
        out);
    return LITEXNN_OK;
}

static int bm_insert_block(litexnn_bm_ctx_t *ctx, uint32_t idx, uintptr_t off, size_t sz, uint8_t used)
{
    uint32_t k;
    if (ctx->num_blocks >= LITEXNN_BM_MAX_ALLOC_BLOCKS) {
        return LITEXNN_ERR_POOL_EXHAUSTED;
    }
    for (k = ctx->num_blocks; k > idx; --k) {
        ctx->blocks[k] = ctx->blocks[k - 1u];
    }
    ctx->blocks[idx].offset = off;
    ctx->blocks[idx].size   = sz;
    ctx->blocks[idx].used   = used;
    ctx->num_blocks += 1u;
    return LITEXNN_OK;
}

static int bm_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litexnn_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    size_t req_align = LITEXNN_ALIGN_BYTES;
    size_t req_size;
    uint32_t i;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (size == 0ULL || size > (uint64_t)ctx->arena_bytes) {
        return LITEXNN_ERR_NO_MEM;
    }
    if (align > (uint64_t)req_align) {
        if ((align & (align - 1ULL)) != 0ULL || align > (uint64_t)ctx->arena_bytes) {
            return LITEXNN_ERR_ALIGNMENT;
        }
        req_align = (size_t)align;
    }
    req_size = (size_t)((size + (LITEXNN_ALIGN_BYTES - 1ULL)) & ~((uint64_t)LITEXNN_ALIGN_BYTES - 1ULL));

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
        if (pad > 0u) {
            if (bm_insert_block(ctx, i, ctx->blocks[i].offset, pad, 0u) != LITEXNN_OK) {
                return LITEXNN_ERR_POOL_EXHAUSTED;
            }
            i += 1u;
            ctx->blocks[i].offset += pad;
            ctx->blocks[i].size   -= pad;
        }
        if (ctx->blocks[i].size > req_size) {
            if (bm_insert_block(ctx, i + 1u, ctx->blocks[i].offset + req_size,
                                ctx->blocks[i].size - req_size, 0u) != LITEXNN_OK) {
                return LITEXNN_ERR_POOL_EXHAUSTED;
            }
            ctx->blocks[i].size = req_size;
        }
        ctx->blocks[i].used = 1u;
        *host_ptr_out = (void *)((uintptr_t)ctx->arena_base + ctx->blocks[i].offset);
        *dev_addr_out = (uint64_t)(uintptr_t)(*host_ptr_out) - ctx->dma_phys_offset;
        return LITEXNN_OK;
    }

    return LITEXNN_ERR_NO_MEM;
}

static void bm_mem_free64(void *bctx, litexnn_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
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
    litexnn_dev_addr_t  dev_addr,
    void               *host_ptr,
    uint64_t            size,
    uint32_t            dir)
{
    (void)bctx;
    (void)dev_addr;
    (void)host_ptr;
    (void)size;

    if ((dir & LITEXNN_SYNC_TO_DEV) != 0u) {
#if defined(LITEXNN_HAS_GENERATED_CSR)
        flush_cpu_dcache();
#  if defined(CONFIG_L2_SIZE) && ((CONFIG_L2_SIZE + 0) > 0)
        flush_l2_cache();
#  endif
#endif
        bm_memory_fence();
    }
    if ((dir & LITEXNN_SYNC_FROM_DEV) != 0u) {
#if defined(LITEXNN_HAS_GENERATED_CSR)
#  if defined(CONFIG_L2_SIZE) && ((CONFIG_L2_SIZE + 0) > 0)
        flush_l2_cache();
#  endif
        flush_cpu_dcache();
#endif
        bm_memory_fence();
    }
    return LITEXNN_OK;
}

#if defined(__riscv)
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

static uint64_t bm_now_us(void *bctx)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    uint32_t hz = (ctx != NULL && ctx->clock_hz != 0u) ? ctx->clock_hz : (uint32_t)CONFIG_CLOCK_FREQUENCY;
#if defined(__riscv)
    uint32_t hi0, lo, hi1, rem = 0u;
    uint64_t cyc, sec;
    do {
        __asm__ __volatile__("rdcycleh %0" : "=r"(hi0));
        __asm__ __volatile__("rdcycle  %0" : "=r"(lo));
        __asm__ __volatile__("rdcycleh %0" : "=r"(hi1));
    } while (hi0 != hi1);
    cyc = (((uint64_t)hi0) << 32) | (uint64_t)lo;
    sec = bm_udivmod64_32(cyc, hz, &rem);
    return sec * 1000000ULL + bm_udivmod64_32((uint64_t)rem * 1000000ULL, hz, NULL);
#else
    (void)hz;
    if (ctx != NULL) {
        ctx->sw_tick += 1ULL;
        return ctx->sw_tick;
    }
    return 0ULL;
#endif
}

static int bm_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    litexnn_bm_ctx_t *ctx = (litexnn_bm_ctx_t *)bctx;
    uint64_t start_us;
    uint64_t timeout_us;

    if (ctx == NULL || ready_mask_out == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    start_us   = bm_now_us(bctx);
    timeout_us = (uint64_t)timeout_ms * 1000ULL;

    for (;;) {
        uint32_t ready = 0u;
        uint32_t c;

        for (c = 0u; c < ctx->num_cores; ++c) {
            if ((core_mask & (1u << c)) != 0u) {
                uint32_t irq = bm_reg_read32(bctx, c, LITEXNN_REG_IRQ_STATUS);
                uint32_t st  = bm_reg_read32(bctx, c, LITEXNN_REG_STATUS);
                if (irq != 0u || (st & LITEXNN_STATUS_ERR_MASK) != 0u) {
                    ready |= (1u << c);
                }
            }
        }
        if (ready != 0u) {
            *ready_mask_out = ready;
            return LITEXNN_OK;
        }
        if (timeout_ms == 0u || (bm_now_us(bctx) - start_us) >= timeout_us) {
            *ready_mask_out = 0u;
            return LITEXNN_ERR_HAL_TIMEOUT;
        }
#if defined(__riscv) && defined(LITEXNN_BAREMETAL_USE_WFI) && (LITEXNN_BAREMETAL_USE_WFI > 0) && \
    defined(CONFIG_CPU_HAS_INTERRUPT) && defined(LITEXNN_INTERRUPT)
        __asm__ __volatile__("wfi");
#elif defined(__riscv)
        __asm__ __volatile__("nop");
#endif
    }
}

static const litexnn_backend_ops_t g_bm_backend_ops = {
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

const litexnn_backend_ops_t *litexnn_backend_baremetal_ops(void)
{
    return &g_bm_backend_ops;
}
