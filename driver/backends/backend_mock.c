/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Multi-core ABI v3 software mock backend (`mock://`) implementing sparse 64-bit
 * VRAM slabs (`>4 GiB` safe), discrete `device_local` H2C/C2H staging, full per-core
 * CSR bank (`0x00..0xFC`), `CommandRing v2` execution, and fault injection.
 */

#if !defined(__riscv) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if !defined(__riscv)
#include <fcntl.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#include "litenpu_internal.h"
#include "mock_tile_exec.h"
#include "litenpu_hw_desc_contract_gen.h"

#define MOCK_CMDQ_STATUS_OVERFLOW (1u << 6)

/* Per-Context Slab & Core State Structures ----------------------------------------------------- */

typedef struct {
    uint8_t *buf;
    uint64_t size;
    uint32_t ref_count;
} mock_shared_buf_t;

typedef struct {
    int                fd;
    mock_shared_buf_t *shared_buf;
    uint64_t           size;
    bool               non_contig;
    bool               misaligned;
    bool               is_os_fd;
    bool               in_use;
} mock_dmabuf_entry_t;

typedef struct {
    litenpu_dev_addr_t dev_addr;
    uint64_t           size;
    uint8_t           *dev_buf;
    uint8_t           *host_buf;
    mock_shared_buf_t *shared_buf;
    uint32_t           handle_id;
    uint32_t           usage;
    uint32_t           flags;
    litenpu_mem_kind_t mem_kind;
    bool               external_host;
    bool               device_writable;
    bool               in_use;
} mock_slab_t;

typedef struct {
    litenpu_core_caps_t       caps;
    uint8_t                  *onchip_buf;
    litenpu_mock_tile_state_t tile_state;

    /* Single-tile CSR shadow (`0x10..0x5C`) */
    uint32_t                  status;
    uint32_t                  perf_cycles;
    uint32_t                  perf_stall_cycles;
    litenpu_hw_tile_desc_t    single_desc;

    /* 64-bit relocation base registers (`0x60..0x9C`) & watchdog (`0xA0`) */
    uint64_t                  base_regs[8];
    uint32_t                  dma_timeout_cycles;

    /* W1C interrupt registers (`0xA4..0xA8`) */
    uint32_t                  irq_status;
    uint32_t                  irq_enable;

    /* `CommandRing v2` CSRs (`0xB8..0xD8`) */
    uint64_t                  cmdq_ring_base;
    uint32_t                  cmdq_ring_order;
    uint32_t                  cmdq_wptr;
    uint32_t                  cmdq_rptr;
    uint32_t                  cmdq_completed_seq;
    uint32_t                  cmdq_err_idx;
    uint32_t                  cmdq_err_mask;
    bool                      cmdq_halted;

    /* Per-core fault injection countdown */
    bool                      fault_armed;
    uint32_t                  fault_err_mask;
    uint32_t                  fault_countdown;

    /* Monotonic lifetime telemetry totals (`0xEC..0xF8`, never reset by per-act resets) */
    uint64_t                  total_busy_cycles;
    uint64_t                  total_stall_cycles;
} mock_core_t;

typedef struct {
#if !defined(__riscv)
    pthread_mutex_t    mtx;
    pthread_cond_t     irq_cv;
#else
    uint32_t           spin;
#endif
    uint32_t           num_cores;
    litenpu_dev_addr_t dev_base_addr;
    litenpu_dev_addr_t dma_phys_offset;
    uint64_t           vram_bytes;
    uint8_t            mem_is_device_local;
    uint8_t            phys_addr_bits;
    bool               info_valid;

    mock_slab_t       *slabs;
    size_t             slab_cap;
    uint32_t           next_handle_id;

    mock_dmabuf_entry_t *dmabufs;
    size_t               dmabuf_cap;
    int                  next_synth_fd;
    uint32_t             active_imported_userptr_count;
    uint32_t             active_imported_dmabuf_count;

    mock_core_t        cores[LITENPU_MAX_CORES];
} mock_ctx_t;

#if !LITENPU_BACKEND_MEM_EXT_USE_SECTION
static const litenpu_backend_ops_t         g_litenpu_mock_ops;
static const litenpu_backend_mem_ext_ops_t g_litenpu_mock_mem_ext_ops;
#endif

/* Synchronization & Utility Helpers ------------------------------------------------------------ */

static inline void mock_lock(mock_ctx_t *ctx)
{
#if !defined(__riscv)
    (void)pthread_mutex_lock(&ctx->mtx);
#else
    litenpu_drv_spin_lock(&ctx->spin);
#endif
}

static inline void mock_unlock(mock_ctx_t *ctx)
{
#if !defined(__riscv)
    (void)pthread_mutex_unlock(&ctx->mtx);
#else
    litenpu_drv_spin_unlock(&ctx->spin);
#endif
}

static inline void mock_wake_irqs(mock_ctx_t *ctx)
{
#if !defined(__riscv)
    (void)pthread_cond_broadcast(&ctx->irq_cv);
#else
    (void)ctx;
#endif
}

static bool mock_key_eq(const char *s, size_t len, const char *key)
{
    return litenpu_drv_scheme_eq(s, len, key);
}

static bool mock_parse_u64(const char *s, size_t len, uint64_t *out)
{
    uint64_t val = 0ULL;
    uint32_t base = 10u;
    size_t i = 0u;
    if (s == NULL || len == 0u) {
        return false;
    }
    if (len > 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16u;
        i = 2u;
    }
    for (; i < len; ++i) {
        char c = s[i];
        uint32_t d;
        if (c == '_') {
            continue;
        } else if (c >= '0' && c <= '9') {
            d = (uint32_t)(c - '0');
        } else if (base == 16u && c >= 'a' && c <= 'f') {
            d = 10u + (uint32_t)(c - 'a');
        } else if (base == 16u && c >= 'A' && c <= 'F') {
            d = 10u + (uint32_t)(c - 'A');
        } else {
            return false;
        }
        if (val > (~(uint64_t)0ULL - (uint64_t)d) / (uint64_t)base) {
            return false;
        }
        val = (val * (uint64_t)base) + (uint64_t)d;
    }
    *out = val;
    return true;
}

static int mock_parse_config(const char *uri, const litenpu_mock_cfg_t *in_cfg, litenpu_mock_cfg_t *cfg)
{
    litenpu_mock_cfg_init_default(cfg);
    if (in_cfg != NULL) {
        if (in_cfg->num_cores != 0u)           cfg->num_cores         = in_cfg->num_cores;
        if (in_cfg->has_dev_base_addr || in_cfg->dev_base_addr != 0ULL) cfg->dev_base_addr = in_cfg->dev_base_addr;
        if (in_cfg->vram_bytes != 0ULL)        cfg->vram_bytes        = in_cfg->vram_bytes;
        if (in_cfg->use_zero_onchip)           cfg->onchip_kb         = 0u;
        else if (in_cfg->onchip_kb != 0u)      cfg->onchip_kb         = in_cfg->onchip_kb;
        if (in_cfg->has_mem_local || in_cfg->mem_is_device_local != 0u) cfg->mem_is_device_local = (uint8_t)(in_cfg->mem_is_device_local ? 1u : 0u);
        if (in_cfg->has_feature_mask || in_cfg->feature_mask != 0u)     cfg->feature_mask        = in_cfg->feature_mask;
        if (in_cfg->dtype_mask != 0u)          cfg->dtype_mask        = in_cfg->dtype_mask;
        if (in_cfg->simd_k != 0u)              cfg->simd_k            = in_cfg->simd_k;
        if (in_cfg->lanes_n != 0u)             cfg->lanes_n           = in_cfg->lanes_n;
        if (in_cfg->dma_bytes != 0u)           cfg->dma_bytes         = in_cfg->dma_bytes;
        if (in_cfg->tile_m != 0u)              cfg->tile_m            = in_cfg->tile_m;
        if (in_cfg->tile_n != 0u)              cfg->tile_n            = in_cfg->tile_n;
        if (in_cfg->tile_k != 0u)              cfg->tile_k            = in_cfg->tile_k;
        if (in_cfg->cmdq_fifo_depth != 0u)     cfg->cmdq_fifo_depth   = in_cfg->cmdq_fifo_depth;
        if (in_cfg->max_ring_order != 0u)      cfg->max_ring_order    = in_cfg->max_ring_order;
        if (in_cfg->phys_addr_bits != 0u)      cfg->phys_addr_bits    = in_cfg->phys_addr_bits;
        cfg->dma_phys_offset = in_cfg->dma_phys_offset;
        if (in_cfg->info_flags != 0u)           cfg->info_flags        = in_cfg->info_flags;
        if (in_cfg->npu_clk_hz != 0u)           cfg->npu_clk_hz        = in_cfg->npu_clk_hz;
        if (in_cfg->sys_clk_hz != 0u)           cfg->sys_clk_hz        = in_cfg->sys_clk_hz;
        if (in_cfg->hw_config_id != 0u)         cfg->hw_config_id      = in_cfg->hw_config_id;
        if (in_cfg->legacy_info)                cfg->legacy_info       = true;
    }

    if (uri != NULL && uri[0] != '\0') {
        const char *p = uri;
        size_t i = 0u;
        while (p[i] != '\0' && p[i] != ':' && p[i] != '?') {
            ++i;
        }
        if (p[i] == ':') {
            if (!litenpu_drv_scheme_eq(p, i, "mock")) {
                return LITENPU_ERR_INVALID_ARG;
            }
            p += i + 1u;
            if (p[0] == '/' && p[1] == '/') {
                p += 2u;
            }
        } else if (litenpu_drv_scheme_eq(p, i, "mock")) {
            p += i;
        }

        /* Optional authority core count `mock://N` (overridden if query has `cores=`) */
        {
            size_t host_len = 0u;
            while (p[host_len] != '\0' && p[host_len] != '?' && p[host_len] != '/') {
                ++host_len;
            }
            if (host_len > 0u) {
                uint64_t n = 0ULL;
                if (!mock_parse_u64(p, host_len, &n) || n == 0ULL || n > LITENPU_MAX_CORES) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                cfg->num_cores = (uint32_t)n;
            }
            p += host_len;
            while (*p == '/') {
                ++p;
            }
        }

        if (*p == '?') {
            ++p;
            while (*p != '\0') {
                const char *eq = p;
                const char *amp;
                uint64_t v = 0ULL;
                size_t klen, vlen;
                while (*eq != '\0' && *eq != '=' && *eq != '&') {
                    ++eq;
                }
                if (*eq != '=') {
                    return LITENPU_ERR_INVALID_ARG;
                }
                klen = (size_t)(eq - p);
                amp = eq + 1;
                while (*amp != '\0' && *amp != '&') {
                    ++amp;
                }
                vlen = (size_t)(amp - (eq + 1));
                if (!mock_parse_u64(eq + 1, vlen, &v)) {
                    return LITENPU_ERR_INVALID_ARG;
                }
                if (mock_key_eq(p, klen, "cores")) {
                    cfg->num_cores = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "base")) {
                    cfg->dev_base_addr = (litenpu_dev_addr_t)v;
                } else if (mock_key_eq(p, klen, "vram")) {
                    cfg->vram_bytes = v;
                } else if (mock_key_eq(p, klen, "onchip_kb")) {
                    if (v > LITENPU_TOPOLOGY_ONCHIP_KB_MASK) return LITENPU_ERR_INVALID_ARG;
                    cfg->onchip_kb = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "device_local") || mock_key_eq(p, klen, "mem_local")) {
                    if (v > 1ULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->mem_is_device_local = (uint8_t)v;
                } else if (mock_key_eq(p, klen, "features")) {
                    cfg->feature_mask = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "dtypes")) {
                    cfg->dtype_mask = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "dma_phys_offset")) {
                    cfg->dma_phys_offset = (litenpu_dev_addr_t)v;
                } else if (mock_key_eq(p, klen, "phys_addr_bits")) {
                    cfg->phys_addr_bits = (uint8_t)v;
                } else if (mock_key_eq(p, klen, "info_flags")) {
                    if (v > 0xFFFFFFFFULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->info_flags = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "npu_clk_hz")) {
                    if (v > 0xFFFFFFFFULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->npu_clk_hz = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "sys_clk_hz")) {
                    if (v > 0xFFFFFFFFULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->sys_clk_hz = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "hw_config_id")) {
                    if (v > 0xFFFFFFFFULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->hw_config_id = (uint32_t)v;
                } else if (mock_key_eq(p, klen, "legacy_info")) {
                    if (v > 1ULL) return LITENPU_ERR_INVALID_ARG;
                    cfg->legacy_info = (v != 0ULL);
                } else {
                    return LITENPU_ERR_INVALID_ARG;
                }
                p = (*amp == '&') ? (amp + 1) : amp;
            }
        }
    }

    if (cfg->num_cores == 0u || cfg->num_cores > LITENPU_MAX_CORES || cfg->vram_bytes == 0ULL ||
        cfg->phys_addr_bits < 16u || cfg->phys_addr_bits > 64u ||
        cfg->onchip_kb > LITENPU_TOPOLOGY_ONCHIP_KB_MASK ||
        cfg->max_ring_order < LITENPU_CMDQ_MIN_RING_ORDER || cfg->max_ring_order > LITENPU_CMDQ_MAX_RING_ORDER) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg->dev_base_addr + cfg->vram_bytes < cfg->dev_base_addr) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg->phys_addr_bits < 64u && (cfg->dev_base_addr + cfg->vram_bytes) > (1ULL << cfg->phys_addr_bits)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (cfg->dtype_mask == 0u) {
        uint32_t dm = (1u << LP_HWD_DTYPE_INT8) | (1u << LP_HWD_DTYPE_INT32);
        if ((cfg->feature_mask & LP_HWD_FEAT_POINTWISE) != 0u) dm |= (1u << LP_HWD_DTYPE_UINT8);
        if ((cfg->feature_mask & LP_HWD_FEAT_LOWBIT) != 0u)    dm |= (1u << LP_HWD_DTYPE_INT4) | (1u << LP_HWD_DTYPE_UINT4);
        cfg->dtype_mask = dm;
    }
    return LITENPU_OK;
}

/* Sparse 64-Bit Slab Lookup & DMA Address Resolution ------------------------------------------- */

static mock_slab_t *mock_find_slab_range(mock_ctx_t *ctx, litenpu_dev_addr_t addr, uint64_t bytes)
{
    size_t i;
    for (i = 0u; i < ctx->slab_cap; ++i) {
        mock_slab_t *s = &ctx->slabs[i];
        if (!s->in_use) {
            continue;
        }
        if (addr >= s->dev_addr && bytes <= s->size && (addr - s->dev_addr) <= (s->size - bytes)) {
            return s;
        }
    }
    return NULL;
}

static void *mock_resolve_dma_raw_access(
    mock_ctx_t        *ctx,
    const mock_core_t *core,
    uint64_t           dma_addr,
    uint64_t           bytes,
    bool               is_write)
{
    uint64_t phys_addr = dma_addr + core->caps.dma_phys_offset;
    mock_slab_t *s;
    if (phys_addr < dma_addr || phys_addr + bytes < phys_addr) {
        return NULL;
    }
    if (ctx->phys_addr_bits < 64u && (phys_addr + bytes) > (1ULL << ctx->phys_addr_bits)) {
        return NULL;
    }
    s = mock_find_slab_range(ctx, phys_addr, bytes);
    if (s == NULL) {
        return NULL;
    }
    if (is_write && s->mem_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR && !s->device_writable) {
        return NULL;
    }
    return s->dev_buf + (size_t)(phys_addr - s->dev_addr);
}

static void *mock_resolve_dma_raw(mock_ctx_t *ctx, const mock_core_t *core, uint64_t dma_addr, uint64_t bytes)
{
    return mock_resolve_dma_raw_access(ctx, core, dma_addr, bytes, false);
}

static void *mock_resolve_tile_ptr(
    void     *resolve_ctx,
    uint32_t  core_id,
    uint8_t   space_id,
    uint32_t  offset32,
    uint64_t  access_bytes,
    bool      is_write,
    uint32_t *err_status_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)resolve_ctx;
    mock_core_t *core = &ctx->cores[core_id];
    void *ptr;

    if (space_id == (uint8_t)LP_HWD_SPACE_ONCHIP) {
        uint64_t off = core->base_regs[LP_HWD_SPACE_ONCHIP] + (uint64_t)offset32;
        if (off < core->base_regs[LP_HWD_SPACE_ONCHIP] ||
            core->onchip_buf == NULL || access_bytes > core->caps.onchip_bytes ||
            off > (core->caps.onchip_bytes - access_bytes)) {
            if (err_status_out != NULL) *err_status_out = LITENPU_STATUS_DMA_ERR;
            return NULL;
        }
        return core->onchip_buf + (size_t)off;
    }

    if (space_id > (uint8_t)LP_HWD_SPACE_ONCHIP) {
        if (err_status_out != NULL) *err_status_out = LITENPU_STATUS_CFG_ERR;
        return NULL;
    }
    if (core->base_regs[space_id] + (uint64_t)offset32 < core->base_regs[space_id]) {
        if (err_status_out != NULL) *err_status_out = LITENPU_STATUS_DMA_ERR;
        return NULL;
    }
    ptr = mock_resolve_dma_raw_access(
        ctx, core, core->base_regs[space_id] + (uint64_t)offset32, access_bytes, is_write);
    if (ptr == NULL && err_status_out != NULL) {
        *err_status_out = LITENPU_STATUS_DMA_ERR;
    }
    return ptr;
}

/* Synthesized Read-Only Capability CSRs & `CommandRing v2` Stepper ----------------------------- */

static uint32_t mock_synth_caps0(const litenpu_core_caps_t *c)
{
    return (((uint32_t)c->abi_version & 0xFFu) << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
           (((uint32_t)c->simd_k      & 0xFFu) << LITENPU_CAPS0_SIMD_K_SHIFT)      |
           (((uint32_t)c->lanes_n     & 0xFFu) << LITENPU_CAPS0_LANES_N_SHIFT)     |
           (((uint32_t)c->dma_bytes   & 0xFFu) << LITENPU_CAPS0_DMA_BYTES_SHIFT);
}

static uint32_t mock_synth_caps1(const litenpu_core_caps_t *c)
{
    return (((uint32_t)c->tile_m      & 0xFFu) << LITENPU_CAPS1_TILE_M_SHIFT)      |
           (((uint32_t)c->tile_n      & 0xFFu) << LITENPU_CAPS1_TILE_N_SHIFT)      |
           (((uint32_t)c->tile_k      & 0xFFu) << LITENPU_CAPS1_TILE_K_SHIFT)      |
           (((uint32_t)c->num_engines & 0xFFu) << LITENPU_CAPS1_NUM_ENGINES_SHIFT);
}

static uint32_t mock_synth_topology(const litenpu_core_caps_t *c)
{
    return (c->mem_is_device_local ? LITENPU_TOPOLOGY_MEM_LOCAL_BIT : 0u) |
           (((uint32_t)c->phys_addr_bits  & LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK) << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
           (((uint32_t)c->cmdq_fifo_depth & LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK)     << LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT)     |
           (((uint32_t)c->max_ring_order  & LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK) << LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT) |
           (((uint32_t)c->onchip_kb       & LITENPU_TOPOLOGY_ONCHIP_KB_MASK)      << LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT);
}

static uint32_t mock_synth_info_hw_info(const mock_ctx_t *ctx, const litenpu_core_caps_t *c)
{
    uint32_t abi;

    if (ctx == NULL || c == NULL || !ctx->info_valid) {
        return 0u;
    }
    abi = ((uint32_t)LITENPU_INFO_ABI_VERSION & LITENPU_INFO_ABI_VERSION_MASK)
          << LITENPU_INFO_ABI_VERSION_SHIFT;
    return abi | (c->info_flags & LITENPU_INFO_FLAGS_MASK);
}

static void mock_perf_add(mock_core_t *core, uint32_t cycles)
{
    core->perf_cycles       += cycles;
    core->total_busy_cycles += (uint64_t)cycles;
}

static uint32_t mock_synth_cmdq_status(const mock_core_t *core)
{
    uint32_t st = (((uint32_t)core->caps.cmdq_fifo_depth & LITENPU_CMDQ_STATUS_DEPTH_MASK)     << LITENPU_CMDQ_STATUS_DEPTH_SHIFT) |
                  (((uint32_t)core->caps.onchip_kb       & LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK) << LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT) |
                  core->cmdq_err_mask;
    if (!core->cmdq_halted && core->cmdq_rptr == core->cmdq_wptr) {
        st |= LITENPU_CMDQ_STATUS_IDLE;
    } else if (!core->cmdq_halted) {
        st |= LITENPU_CMDQ_STATUS_BUSY;
    }
    return st;
}

static void mock_latch_cmdq_error(mock_core_t *core, uint32_t status_err, uint32_t err_rptr, uint32_t extra_cmdq_bits)
{
    uint32_t eff = status_err & LITENPU_STATUS_ERR_MASK;
    uint32_t ce  = LITENPU_CMDQ_STATUS_ERR | extra_cmdq_bits;
    if (eff == 0u) {
        eff = LITENPU_STATUS_CFG_ERR;
    }
    if ((eff & LITENPU_STATUS_DMA_ERR) != 0u)     ce |= LITENPU_CMDQ_STATUS_DMA_ERR;
    if ((eff & LITENPU_STATUS_CFG_ERR) != 0u)     ce |= LITENPU_CMDQ_STATUS_CFG_ERR;
    if ((eff & LITENPU_STATUS_DMA_TIMEOUT) != 0u) ce |= LITENPU_CMDQ_STATUS_DMA_TIMEOUT;

    core->status        = (core->status & ~(LITENPU_STATUS_BUSY | LITENPU_STATUS_DONE)) | eff;
    core->cmdq_err_mask |= ce;
    core->cmdq_err_idx  = err_rptr;
    core->cmdq_halted   = true;
    core->irq_status   |= LITENPU_IRQ_ERR_HALT;
}

static void mock_desc_words(const litenpu_hw_tile_desc_t *desc, uint32_t words[LP_HWD_FIELD_COUNT])
{
    lp_hwd_set_field_word(words, LP_HWD_FIELD_FLAGS_WORD, desc->flags);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_IN_BASE_WORD, desc->in_base);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_WEIGHT_BASE_WORD, desc->weight_base);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_EPI_BASE_WORD, desc->epi_base);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_OUT_BASE_WORD, desc->out_base);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_IN_ROW_STRIDE_WORD, desc->in_row_stride);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_OUT_ROW_STRIDE_WORD, desc->out_row_stride);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_K_LEN_WORD, desc->k_len);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_QUANT_CFG_WORD, desc->quant_cfg);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_IN2_BASE_WORD, desc->in2_base);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_IN2_STRIDE_WORD, desc->in2_stride);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_SPATIAL_CFG_WORD, desc->spatial_cfg);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_WINDOW_CFG_WORD, desc->window_cfg);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_PAD_ZP_CFG_WORD, desc->pad_zp_cfg);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_TILE_COORD_WORD, desc->tile_coord);
    lp_hwd_set_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD, desc->addr_space_cfg);
}

static int mock_eval_pseudo_desc(const litenpu_core_caps_t *caps, const litenpu_hw_tile_desc_t *desc)
{
    uint32_t words[LP_HWD_FIELD_COUNT];
    lp_hwd_eval_inputs_t in;
    lp_hwd_eval_result_t res;
    uint32_t tk = (caps->tile_k == 0u) ? (uint32_t)caps->tile_m : (uint32_t)caps->tile_k;

    mock_desc_words(desc, words);
    in.tile_m       = (uint32_t)caps->tile_m;
    in.tile_n       = (uint32_t)caps->tile_n;
    in.tile_k       = tk;
    in.simd_k       = (uint32_t)caps->simd_k;
    in.lanes_n      = (caps->lanes_n == 0u) ? 1u : (uint32_t)caps->lanes_n;
    in.dma_bytes    = (caps->dma_bytes == 0u) ? 16u : (uint32_t)caps->dma_bytes;
    in.feature_mask = caps->feature_mask;
    in.dtype_mask   = caps->dtype_mask;
    in.onchip_bytes = caps->onchip_bytes;
    return (lp_hwd_eval_desc(words, &in, &res) == LP_HWD_RULE_OK) ? 1 : 0;
}

static void mock_step_cmdq(mock_ctx_t *ctx, uint32_t core_id)
{
    mock_core_t *core = &ctx->cores[core_id];
    uint32_t ring_size, ring_mask;

    if (core->cmdq_halted || core->cmdq_rptr == core->cmdq_wptr) {
        return;
    }
    if (core->cmdq_ring_order < LITENPU_CMDQ_MIN_RING_ORDER ||
        core->cmdq_ring_order > core->caps.max_ring_order ||
        (core->cmdq_ring_base & ((uint64_t)LITENPU_HW_DESC_BYTES - 1ULL)) != 0ULL) {
        mock_latch_cmdq_error(core, LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, 0u);
        if ((core->irq_status & core->irq_enable) != 0u) mock_wake_irqs(ctx);
        return;
    }

    ring_size = 1u << core->cmdq_ring_order;
    ring_mask = ring_size - 1u;
    if ((uint32_t)(core->cmdq_wptr - core->cmdq_rptr) > ring_size) {
        mock_latch_cmdq_error(core, LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, MOCK_CMDQ_STATUS_OVERFLOW);
        if ((core->irq_status & core->irq_enable) != 0u) mock_wake_irqs(ctx);
        return;
    }

    if (!core->cmdq_halted && core->cmdq_rptr != core->cmdq_wptr) {
        core->perf_cycles       = 0u;
        core->perf_stall_cycles = 0u;
    }

    while (!core->cmdq_halted && core->cmdq_rptr != core->cmdq_wptr) {
        uint64_t desc_dma = core->cmdq_ring_base + ((uint64_t)(core->cmdq_rptr & ring_mask) * LITENPU_HW_DESC_BYTES);
        const void *desc_ptr = mock_resolve_dma_raw(ctx, core, desc_dma, LITENPU_HW_DESC_BYTES);
        litenpu_hw_tile_desc_t desc;
        uint8_t opcode;

        if (desc_ptr == NULL) {
            mock_latch_cmdq_error(core, LITENPU_STATUS_DMA_ERR, core->cmdq_rptr, 0u);
            break;
        }
        litenpu_drv_memcpy(&desc, desc_ptr, sizeof(desc));

        if (core->fault_armed) {
            if (core->fault_countdown == 0u) {
                uint32_t fmask = core->fault_err_mask;
                core->fault_armed    = false;
                core->fault_err_mask = 0u;
                mock_latch_cmdq_error(core, fmask, core->cmdq_rptr, 0u);
                break;
            }
            core->fault_countdown -= 1u;
        }

        opcode = (uint8_t)lp_hwd_get_addr_space_cfg_opcode(desc.addr_space_cfg);
        if (opcode == (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            uint8_t sp;
            if (!mock_eval_pseudo_desc(&core->caps, &desc)) {
                mock_latch_cmdq_error(core, LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, 0u);
                break;
            }
            sp = (uint8_t)lp_hwd_get_addr_space_cfg_op_space_id(desc.addr_space_cfg);
            core->base_regs[sp] = (((uint64_t)lp_hwd_get_weight_base_value(desc.weight_base)) << 32) |
                                  (uint64_t)lp_hwd_get_in_base_value(desc.in_base);
            litenpu_mock_tile_state_reset(&core->tile_state, true);
            mock_perf_add(core, 1u);
        } else if (opcode == (uint8_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE) {
            if (!mock_eval_pseudo_desc(&core->caps, &desc)) {
                mock_latch_cmdq_error(core, LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, 0u);
                break;
            }
            mock_perf_add(core, 1u);
        } else if (opcode == (uint8_t)LP_HWD_DESC_OPCODE_TILE) {
            uint32_t hw_err = 0u, cyc = 0u;
            int rc = litenpu_mock_exec_tile_desc(
                &core->tile_state, &core->caps, core_id, &desc,
                mock_resolve_tile_ptr, ctx, &hw_err, &cyc);
            mock_perf_add(core, cyc);
            if (rc != LITENPU_OK || hw_err != 0u) {
                mock_latch_cmdq_error(core, (hw_err != 0u) ? hw_err : LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, 0u);
                break;
            }
            core->status = (core->status & ~LITENPU_STATUS_ERR_MASK) | LITENPU_STATUS_DONE;
        } else {
            mock_latch_cmdq_error(core, LITENPU_STATUS_CFG_ERR, core->cmdq_rptr, 0u);
            break;
        }

        core->cmdq_rptr += 1u;
        if (lp_hwd_get_addr_space_cfg_irq_fence(desc.addr_space_cfg) != 0u) {
            core->cmdq_completed_seq += 1u;
            core->irq_status         |= LITENPU_IRQ_FENCE_DONE;
        }
    }

    if ((core->irq_status & core->irq_enable) != 0u) {
        mock_wake_irqs(ctx);
    }
}

/* Backend Virtual Function Table Implementation ------------------------------------------------ */

static void mock_close(void *bctx);

static int mock_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    litenpu_mock_cfg_t cfg;
    mock_ctx_t *ctx;
    uint32_t c;
    int rc;

    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bctx_out = NULL;

    rc = mock_parse_config(uri, (const litenpu_mock_cfg_t *)backend_cfg, &cfg);
    if (rc != LITENPU_OK) {
        return rc;
    }

    ctx = (mock_ctx_t *)calloc(1u, sizeof(*ctx));
    if (ctx == NULL) {
        return LITENPU_ERR_NO_MEM;
    }

#if !defined(__riscv)
    {
        pthread_condattr_t cattr;
        if (pthread_mutex_init(&ctx->mtx, NULL) != 0) {
            free(ctx);
            return LITENPU_ERR_BACKEND;
        }
        (void)pthread_condattr_init(&cattr);
        (void)pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
        if (pthread_cond_init(&ctx->irq_cv, &cattr) != 0) {
            (void)pthread_condattr_destroy(&cattr);
            (void)pthread_mutex_destroy(&ctx->mtx);
            free(ctx);
            return LITENPU_ERR_BACKEND;
        }
        (void)pthread_condattr_destroy(&cattr);
    }
#else
    litenpu_drv_spin_init(&ctx->spin);
#endif

    ctx->num_cores           = cfg.num_cores;
    ctx->dev_base_addr       = cfg.dev_base_addr;
    ctx->dma_phys_offset     = cfg.dma_phys_offset;
    ctx->vram_bytes          = cfg.vram_bytes;
    ctx->mem_is_device_local = cfg.mem_is_device_local;
    ctx->phys_addr_bits      = cfg.phys_addr_bits;
    ctx->info_valid          = !cfg.legacy_info;

    for (c = 0u; c < cfg.num_cores; ++c) {
        mock_core_t *core = &ctx->cores[c];
        core->caps.core_id             = c;
        core->caps.abi_version         = (uint8_t)LITENPU_ABI_VERSION;
        core->caps.simd_k              = cfg.simd_k;
        core->caps.lanes_n             = cfg.lanes_n;
        core->caps.dma_bytes           = cfg.dma_bytes;
        core->caps.tile_m              = cfg.tile_m;
        core->caps.tile_n              = cfg.tile_n;
        core->caps.tile_k              = cfg.tile_k;
        core->caps.num_engines         = 1u;
        core->caps.dtype_mask          = cfg.dtype_mask;
        core->caps.feature_mask        = cfg.feature_mask;
        core->caps.mem_is_device_local = cfg.mem_is_device_local;
        core->caps.phys_addr_bits      = cfg.phys_addr_bits;
        core->caps.cmdq_fifo_depth     = cfg.cmdq_fifo_depth;
        core->caps.max_ring_order      = cfg.max_ring_order;
        core->caps.onchip_kb           = cfg.onchip_kb;
        core->caps.onchip_bytes        = (uint64_t)cfg.onchip_kb * 1024ULL;
        core->caps.vram_bytes          = cfg.vram_bytes;
        core->caps.dma_phys_offset     = cfg.dma_phys_offset;
        if (ctx->info_valid) {
            uint32_t flags = cfg.info_flags & LITENPU_INFO_FLAGS_MASK;

            core->caps.info_flags      = flags;
            core->caps.npu_clk_hz      = (flags & LITENPU_INFO_CLOCKS_VALID)
                ? (uint64_t)cfg.npu_clk_hz : 0ULL;
            core->caps.sys_clk_hz      = (flags & LITENPU_INFO_CLOCKS_VALID)
                ? (uint64_t)cfg.sys_clk_hz : 0ULL;
            core->caps.hw_config_id    = (flags & LITENPU_INFO_CONFIG_ID_VALID)
                ? cfg.hw_config_id : 0u;
        } else {
            core->caps.info_flags      = 0u;
            core->caps.npu_clk_hz      = 0ULL;
            core->caps.sys_clk_hz      = 0ULL;
            core->caps.hw_config_id    = 0u;
        }
        core->dma_timeout_cycles       = LITENPU_DMA_TIMEOUT_DEFAULT;
        core->cmdq_ring_order          = LITENPU_CMDQ_DEFAULT_RING_ORDER;
        litenpu_mock_tile_state_reset(&core->tile_state, false);

        if (cfg.onchip_kb > 0u) {
            core->onchip_buf = (uint8_t *)calloc(1u, (size_t)core->caps.onchip_bytes);
            if (core->onchip_buf == NULL) {
                mock_close(ctx);
                return LITENPU_ERR_NO_MEM;
            }
        }
    }

#if !LITENPU_BACKEND_MEM_EXT_USE_SECTION
    (void)litenpu_backend_mem_ext_register_explicit(
        &g_litenpu_mock_ops, &g_litenpu_mock_mem_ext_ops);
#endif
    *bctx_out = ctx;
    return LITENPU_OK;
}

static void mock_shared_buf_put_locked(mock_shared_buf_t *sb)
{
    if (sb == NULL) {
        return;
    }
    if (sb->ref_count > 1u) {
        sb->ref_count -= 1u;
        return;
    }
    free(sb->buf);
    free(sb);
}

static void mock_release_slab_locked(mock_ctx_t *ctx, mock_slab_t *s)
{
    if (s == NULL || !s->in_use) {
        return;
    }
    if (ctx != NULL) {
        if (s->mem_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR &&
            ctx->active_imported_userptr_count > 0u) {
            ctx->active_imported_userptr_count -= 1u;
        } else if (s->mem_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF &&
                   ctx->active_imported_dmabuf_count > 0u) {
            ctx->active_imported_dmabuf_count -= 1u;
        }
    }
    if (s->shared_buf != NULL) {
        if (!s->external_host && s->host_buf != NULL && s->host_buf != s->dev_buf) {
            free(s->host_buf);
        }
        mock_shared_buf_put_locked(s->shared_buf);
    } else {
        if (!s->external_host && s->host_buf != NULL && s->host_buf != s->dev_buf) {
            free(s->host_buf);
        }
        if (s->dev_buf != NULL && (!s->external_host || s->dev_buf != s->host_buf)) {
            free(s->dev_buf);
        }
    }
    litenpu_drv_memzero(s, sizeof(*s));
}

static void mock_close(void *bctx)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    size_t i;
    uint32_t c;
    if (ctx == NULL) {
        return;
    }
    for (i = 0u; i < ctx->slab_cap; ++i) {
        mock_release_slab_locked(ctx, &ctx->slabs[i]);
    }
    free(ctx->slabs);
    if (ctx->dmabufs != NULL) {
        for (i = 0u; i < ctx->dmabuf_cap; ++i) {
            if (ctx->dmabufs[i].in_use) {
                mock_shared_buf_put_locked(ctx->dmabufs[i].shared_buf);
                ctx->dmabufs[i].shared_buf = NULL;
                ctx->dmabufs[i].in_use = false;
            }
        }
        free(ctx->dmabufs);
        ctx->dmabufs = NULL;
        ctx->dmabuf_cap = 0u;
    }
    for (c = 0u; c < ctx->num_cores; ++c) {
        free(ctx->cores[c].onchip_buf);
    }
#if !defined(__riscv)
    (void)pthread_cond_destroy(&ctx->irq_cv);
    (void)pthread_mutex_destroy(&ctx->mtx);
#endif
    free(ctx);
}

static uint32_t mock_get_num_cores(void *bctx)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    return (ctx != NULL) ? ctx->num_cores : 0u;
}

static int mock_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    const mock_core_t *core;
    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    mock_lock(ctx);
    if (core_id >= ctx->num_cores) {
        mock_unlock(ctx);
        return LITENPU_ERR_BOUNDS;
    }
    core = &ctx->cores[core_id];
    litenpu_decode_core_caps_csrs(
        core_id,
        mock_synth_caps0(&core->caps),
        mock_synth_caps1(&core->caps),
        core->caps.dtype_mask,
        core->caps.feature_mask,
        mock_synth_topology(&core->caps),
        mock_synth_cmdq_status(core),
        (uint32_t)(core->caps.vram_bytes & 0xFFFFFFFFULL),
        (uint32_t)(core->caps.vram_bytes >> 32),
        core->caps.dma_phys_offset,
        out);
    litenpu_decode_hw_info_csrs(
        mock_synth_info_hw_info(ctx, &core->caps),
        (uint32_t)core->caps.npu_clk_hz,
        (uint32_t)core->caps.sys_clk_hz,
        core->caps.hw_config_id,
        out);
    mock_unlock(ctx);
    return LITENPU_OK;
}

static uint32_t mock_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    const mock_core_t *core;
    uint32_t val = 0u;

    if (ctx == NULL) return 0u;
    mock_lock(ctx);
    if (core_id >= ctx->num_cores) {
        mock_unlock(ctx);
        return 0u;
    }
    core = &ctx->cores[core_id];

    if (reg_offset >= LITENPU_REG_BASE_REG0_LO && reg_offset <= LITENPU_REG_BASE_REG7_HI && ((reg_offset & 3u) == 0u)) {
        uint32_t idx = (reg_offset - LITENPU_REG_BASE_REG0_LO) >> 3;
        val = ((reg_offset & 4u) != 0u) ? (uint32_t)(core->base_regs[idx] >> 32)
                                        : (uint32_t)(core->base_regs[idx] & 0xFFFFFFFFULL);
    } else {
        switch (reg_offset) {
            case LITENPU_REG_CAPS0:              val = mock_synth_caps0(&core->caps); break;
            case LITENPU_REG_CAPS1:              val = mock_synth_caps1(&core->caps); break;
            case LITENPU_REG_DTYPE_MASK:         val = core->caps.dtype_mask; break;
            case LITENPU_REG_STATUS:             val = core->status; break;
            case LITENPU_REG_FLAGS:              val = core->single_desc.flags; break;
            case LITENPU_REG_IN_BASE:            val = core->single_desc.in_base; break;
            case LITENPU_REG_WEIGHT_BASE:        val = core->single_desc.weight_base; break;
            case LITENPU_REG_EPI_BASE:           val = core->single_desc.epi_base; break;
            case LITENPU_REG_OUT_BASE:           val = core->single_desc.out_base; break;
            case LITENPU_REG_IN_ROW_STRIDE:      val = core->single_desc.in_row_stride; break;
            case LITENPU_REG_OUT_ROW_STRIDE:     val = core->single_desc.out_row_stride; break;
            case LITENPU_REG_K_LEN:              val = core->single_desc.k_len; break;
            case LITENPU_REG_QUANT_CFG:          val = core->single_desc.quant_cfg; break;
            case LITENPU_REG_PERF_CYCLES:        val = core->perf_cycles; break;
            case LITENPU_REG_PERF_STALL_CYCLES:  val = core->perf_stall_cycles; break;
            case LITENPU_REG_FEATURE_MASK:       val = core->caps.feature_mask; break;
            case LITENPU_REG_IN2_BASE:           val = core->single_desc.in2_base; break;
            case LITENPU_REG_IN2_STRIDE:         val = core->single_desc.in2_stride; break;
            case LITENPU_REG_SPATIAL_CFG:        val = core->single_desc.spatial_cfg; break;
            case LITENPU_REG_WINDOW_CFG:         val = core->single_desc.window_cfg; break;
            case LITENPU_REG_PAD_ZP_CFG:         val = core->single_desc.pad_zp_cfg; break;
            case LITENPU_REG_TILE_COORD:         val = core->single_desc.tile_coord; break;
            case LITENPU_REG_ADDR_SPACE_CFG:     val = core->single_desc.addr_space_cfg; break;
            case LITENPU_REG_DMA_TIMEOUT_CYCLES: val = core->dma_timeout_cycles; break;
            case LITENPU_REG_IRQ_STATUS:         val = core->irq_status; break;
            case LITENPU_REG_IRQ_ENABLE:         val = core->irq_enable; break;
            case LITENPU_REG_TOPOLOGY_INFO:      val = mock_synth_topology(&core->caps); break;
            case LITENPU_REG_VRAM_BYTES_LO:      val = (uint32_t)(core->caps.vram_bytes & 0xFFFFFFFFULL); break;
            case LITENPU_REG_VRAM_BYTES_HI:      val = (uint32_t)(core->caps.vram_bytes >> 32); break;
            case LITENPU_REG_INFO_HW_INFO:       val = mock_synth_info_hw_info(ctx, &core->caps); break;
            case LITENPU_REG_INFO_NPU_CLK_HZ:    val = (uint32_t)core->caps.npu_clk_hz; break;
            case LITENPU_REG_INFO_SYS_CLK_HZ:    val = (uint32_t)core->caps.sys_clk_hz; break;
            case LITENPU_REG_INFO_HW_CONFIG_ID:  val = core->caps.hw_config_id; break;
            case LITENPU_REG_TOTAL_BUSY_CYCLES_LO:
                if (ctx->info_valid &&
                    (core->caps.info_flags & LITENPU_INFO_MONOTONIC_TELEMETRY) != 0u)
                    val = (uint32_t)(core->total_busy_cycles & 0xFFFFFFFFULL);
                break;
            case LITENPU_REG_TOTAL_BUSY_CYCLES_HI:
                if (ctx->info_valid &&
                    (core->caps.info_flags & LITENPU_INFO_MONOTONIC_TELEMETRY) != 0u)
                    val = (uint32_t)(core->total_busy_cycles >> 32);
                break;
            case LITENPU_REG_TOTAL_STALL_CYCLES_LO:
                if (ctx->info_valid &&
                    (core->caps.info_flags & LITENPU_INFO_MONOTONIC_TELEMETRY) != 0u)
                    val = (uint32_t)(core->total_stall_cycles & 0xFFFFFFFFULL);
                break;
            case LITENPU_REG_TOTAL_STALL_CYCLES_HI:
                if (ctx->info_valid &&
                    (core->caps.info_flags & LITENPU_INFO_MONOTONIC_TELEMETRY) != 0u)
                    val = (uint32_t)(core->total_stall_cycles >> 32);
                break;
            case LITENPU_REG_CMDQ_STATUS:        val = mock_synth_cmdq_status(core); break;
            case LITENPU_REG_CMDQ_RING_BASE_LO:  val = (uint32_t)(core->cmdq_ring_base & 0xFFFFFFFFULL); break;
            case LITENPU_REG_CMDQ_RING_BASE_HI:  val = (uint32_t)(core->cmdq_ring_base >> 32); break;
            case LITENPU_REG_CMDQ_RING_ORDER:    val = core->cmdq_ring_order; break;
            case LITENPU_REG_CMDQ_WPTR:          val = core->cmdq_wptr; break;
            case LITENPU_REG_CMDQ_RPTR:          val = core->cmdq_rptr; break;
            case LITENPU_REG_CMDQ_COMPLETED_SEQ: val = core->cmdq_completed_seq; break;
            case LITENPU_REG_CMDQ_ERR_IDX:       val = core->cmdq_err_idx; break;
            case LITENPU_MOCK_REG_FAULT_INJECT:  val = core->fault_armed ? core->fault_err_mask : 0u; break;
            default:                             val = 0u; break;
        }
    }
    mock_unlock(ctx);
    return val;
}

static void mock_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    mock_core_t *core;

    if (ctx == NULL) return;
    mock_lock(ctx);
    if (core_id >= ctx->num_cores) {
        mock_unlock(ctx);
        return;
    }
    core = &ctx->cores[core_id];

    if (reg_offset >= LITENPU_REG_BASE_REG0_LO && reg_offset <= LITENPU_REG_BASE_REG7_HI && ((reg_offset & 3u) == 0u)) {
        uint32_t idx = (reg_offset - LITENPU_REG_BASE_REG0_LO) >> 3;
        if ((reg_offset & 4u) != 0u) {
            core->base_regs[idx] = (core->base_regs[idx] & 0xFFFFFFFFULL) | (((uint64_t)val) << 32);
        } else {
            core->base_regs[idx] = (core->base_regs[idx] & 0xFFFFFFFF00000000ULL) | (uint64_t)val;
        }
        litenpu_mock_tile_state_reset(&core->tile_state, true);
        mock_unlock(ctx);
        return;
    }

    switch (reg_offset) {
        case LITENPU_REG_CTRL:
            if ((val & LITENPU_CTRL_SOFT_RESET) != 0u) {
                core->status             = 0u;
                core->perf_cycles        = 0u;
                core->perf_stall_cycles  = 0u;
                core->irq_status         = 0u;
                core->cmdq_wptr          = 0u;
                core->cmdq_rptr          = 0u;
                core->cmdq_completed_seq = 0u;
                core->cmdq_err_idx       = 0u;
                core->cmdq_err_mask      = 0u;
                core->cmdq_halted        = false;
                litenpu_mock_tile_state_reset(&core->tile_state, false);
            } else if ((val & LITENPU_CTRL_START) != 0u) {
                uint32_t hw_err = 0u, cyc = 0u;
                if (core->fault_armed && core->fault_countdown == 0u) {
                    hw_err = core->fault_err_mask;
                    core->fault_armed    = false;
                    core->fault_err_mask = 0u;
                } else {
                    if (core->fault_armed) core->fault_countdown -= 1u;
                    (void)litenpu_mock_exec_tile_desc(
                        &core->tile_state, &core->caps, core_id, &core->single_desc,
                        mock_resolve_tile_ptr, ctx, &hw_err, &cyc);
                }
                core->perf_cycles       = cyc;
                core->perf_stall_cycles = 0u;
                core->total_busy_cycles += (uint64_t)cyc;
                if (hw_err != 0u) {
                    core->status      = hw_err & LITENPU_STATUS_ERR_MASK;
                    core->irq_status |= LITENPU_IRQ_ERR_HALT;
                } else {
                    core->status = LITENPU_STATUS_DONE;
                    if (lp_hwd_get_addr_space_cfg_irq_fence(core->single_desc.addr_space_cfg) != 0u) {
                        core->irq_status |= LITENPU_IRQ_FENCE_DONE;
                    }
                }
                if ((core->irq_status & core->irq_enable) != 0u) mock_wake_irqs(ctx);
            }
            break;
        case LITENPU_REG_FLAGS:              core->single_desc.flags          = val; break;
        case LITENPU_REG_IN_BASE:            core->single_desc.in_base        = val; break;
        case LITENPU_REG_WEIGHT_BASE:        core->single_desc.weight_base    = val; break;
        case LITENPU_REG_EPI_BASE:           core->single_desc.epi_base       = val; break;
        case LITENPU_REG_OUT_BASE:           core->single_desc.out_base       = val; break;
        case LITENPU_REG_IN_ROW_STRIDE:      core->single_desc.in_row_stride  = val; break;
        case LITENPU_REG_OUT_ROW_STRIDE:     core->single_desc.out_row_stride = val; break;
        case LITENPU_REG_K_LEN:              core->single_desc.k_len          = val; break;
        case LITENPU_REG_QUANT_CFG:          core->single_desc.quant_cfg      = val; break;
        case LITENPU_REG_IN2_BASE:           core->single_desc.in2_base       = val; break;
        case LITENPU_REG_IN2_STRIDE:         core->single_desc.in2_stride     = val; break;
        case LITENPU_REG_SPATIAL_CFG:        core->single_desc.spatial_cfg    = val; break;
        case LITENPU_REG_WINDOW_CFG:         core->single_desc.window_cfg     = val; break;
        case LITENPU_REG_PAD_ZP_CFG:         core->single_desc.pad_zp_cfg     = val; break;
        case LITENPU_REG_TILE_COORD:         core->single_desc.tile_coord     = val; break;
        case LITENPU_REG_ADDR_SPACE_CFG:     core->single_desc.addr_space_cfg = val; break;
        case LITENPU_REG_DMA_TIMEOUT_CYCLES: core->dma_timeout_cycles         = val; break;
        case LITENPU_REG_IRQ_STATUS:         core->irq_status                &= ~val; break;
        case LITENPU_REG_IRQ_ENABLE:
            core->irq_enable = val & LITENPU_IRQ_ALL_MASK;
            if ((core->irq_status & core->irq_enable) != 0u) mock_wake_irqs(ctx);
            break;
        case LITENPU_REG_CMDQ_CTRL:
            if (val != 0u) {
                core->cmdq_wptr     = 0u;
                core->cmdq_rptr     = 0u;
                core->cmdq_err_mask = 0u;
                core->cmdq_halted   = false;
                core->status       &= ~LITENPU_STATUS_ERR_MASK;
                litenpu_mock_tile_state_reset(&core->tile_state, true);
            }
            break;
        case LITENPU_REG_CMDQ_RING_BASE_LO:
            core->cmdq_ring_base = (core->cmdq_ring_base & 0xFFFFFFFF00000000ULL) | (uint64_t)val;
            break;
        case LITENPU_REG_CMDQ_RING_BASE_HI:
            core->cmdq_ring_base = (core->cmdq_ring_base & 0xFFFFFFFFULL) | (((uint64_t)val) << 32);
            break;
        case LITENPU_REG_CMDQ_RING_ORDER:
            core->cmdq_ring_order = val;
            break;
        case LITENPU_REG_CMDQ_WPTR:
            core->cmdq_wptr = val;
            mock_step_cmdq(ctx, core_id);
            break;
        case LITENPU_MOCK_REG_FAULT_INJECT:
            core->fault_armed     = (val != 0u);
            core->fault_err_mask  = val;
            core->fault_countdown = 0u;
            break;
        default:
            break;
    }
    mock_unlock(ctx);
}

static void mock_memmove(void *dst, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    if (d == s || n == 0u) {
        return;
    }
    if (d < s || d >= (s + n)) {
        for (i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        for (i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
    }
}

static uint32_t mock_alloc_handle_id_locked(mock_ctx_t *ctx)
{
    for (;;) {
        uint32_t id = ctx->next_handle_id + 1u;
        bool conflict = false;
        size_t i;
        if (id == 0u) {
            id = 1u;
        }
        ctx->next_handle_id = id;
        for (i = 0u; i < ctx->slab_cap; ++i) {
            if (ctx->slabs[i].in_use && ctx->slabs[i].handle_id == id) {
                conflict = true;
                break;
            }
        }
        if (!conflict) {
            return id;
        }
    }
}

static mock_slab_t *mock_find_slab_by_handle_locked(mock_ctx_t *ctx, void *mem_handle)
{
    uint32_t hid;
    size_t i;
    if (ctx == NULL || mem_handle == NULL) {
        return NULL;
    }
    hid = (uint32_t)(uintptr_t)mem_handle;
    if (hid == 0u) {
        return NULL;
    }
    for (i = 0u; i < ctx->slab_cap; ++i) {
        if (ctx->slabs[i].in_use && ctx->slabs[i].handle_id == hid) {
            return &ctx->slabs[i];
        }
    }
    return NULL;
}

static int mock_find_free_vram_range_locked(
    const mock_ctx_t   *ctx,
    uint64_t            size,
    uint64_t            eff_align,
    litenpu_dev_addr_t *phys_addr_out)
{
    uint64_t vram_end = ctx->dev_base_addr + ctx->vram_bytes;
    uint64_t cand     = (ctx->dev_base_addr + (eff_align - 1ULL)) & ~(eff_align - 1ULL);
    bool moved;
    size_t i;

    if (cand < ctx->dev_base_addr) {
        return LITENPU_ERR_NO_MEM;
    }
    if (cand < ctx->dma_phys_offset) {
        uint64_t off_cand = (ctx->dma_phys_offset + (eff_align - 1ULL)) & ~(eff_align - 1ULL);
        if (off_cand < ctx->dma_phys_offset) {
            return LITENPU_ERR_NO_MEM;
        }
        cand = off_cand;
    }

    do {
        if (cand > vram_end || size > (vram_end - cand) ||
            (ctx->phys_addr_bits < 64u && (cand + size) > (1ULL << ctx->phys_addr_bits))) {
            return LITENPU_ERR_NO_MEM;
        }
        moved = false;
        for (i = 0u; i < ctx->slab_cap; ++i) {
            const mock_slab_t *s = &ctx->slabs[i];
            if (!s->in_use) {
                continue;
            }
            if (cand < (s->dev_addr + s->size) && s->dev_addr < (cand + size)) {
                uint64_t end  = s->dev_addr + s->size;
                uint64_t next = (end + (eff_align - 1ULL)) & ~(eff_align - 1ULL);
                if (end < s->dev_addr || next < end || next <= cand) {
                    return LITENPU_ERR_NO_MEM;
                }
                cand  = next;
                moved = true;
                break;
            }
        }
    } while (moved);

    *phys_addr_out = cand;
    return LITENPU_OK;
}

static int mock_reserve_slab_slot_locked(mock_ctx_t *ctx, size_t *slot_idx_out)
{
    size_t i;
    for (i = 0u; i < ctx->slab_cap; ++i) {
        if (!ctx->slabs[i].in_use) {
            *slot_idx_out = i;
            return LITENPU_OK;
        }
    }
    {
        size_t new_cap = (ctx->slab_cap == 0u) ? 16u : (ctx->slab_cap * 2u);
        mock_slab_t *ns = (mock_slab_t *)realloc(ctx->slabs, new_cap * sizeof(*ns));
        if (ns == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(&ns[ctx->slab_cap], (new_cap - ctx->slab_cap) * sizeof(*ns));
        *slot_idx_out = ctx->slab_cap;
        ctx->slabs    = ns;
        ctx->slab_cap = new_cap;
        return LITENPU_OK;
    }
}

static uint8_t *mock_alloc_aligned_zero(uint64_t size, uint64_t align)
{
    void *ptr = NULL;
    size_t sz = (size_t)size;
#if !defined(__riscv)
    size_t al = (align > (uint64_t)LITENPU_ALIGN_BYTES) ? (size_t)align : (size_t)LITENPU_ALIGN_BYTES;
    if (posix_memalign(&ptr, al, sz) != 0) {
        return NULL;
    }
    litenpu_drv_memzero(ptr, sz);
#else
    (void)align;
    ptr = calloc(1u, sz);
#endif
    return (uint8_t *)ptr;
}

static int mock_alloc_slab_internal(
    mock_ctx_t         *ctx,
    uint64_t            size,
    uint64_t            align,
    uint32_t            usage,
    uint32_t            flags,
    litenpu_mem_kind_t  kind,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out,
    void              **mem_handle_out)
{
    uint64_t eff_align = (align == 0ULL) ? (uint64_t)LITENPU_ALIGN_BYTES : align;
    litenpu_dev_addr_t cand = 0ULL;
    size_t slot_idx = 0u;
    uint8_t *dev_buf = NULL;
    uint8_t *host_buf = NULL;
    uint32_t handle_id;
    int rc;

    if (size == 0ULL || size > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((eff_align & (eff_align - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (eff_align < (uint64_t)LITENPU_ALIGN_BYTES) {
        eff_align = (uint64_t)LITENPU_ALIGN_BYTES;
    }

    mock_lock(ctx);
    rc = mock_find_free_vram_range_locked(ctx, size, eff_align, &cand);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }
    rc = mock_reserve_slab_slot_locked(ctx, &slot_idx);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }

    dev_buf = mock_alloc_aligned_zero(size, eff_align);
    if (dev_buf == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_NO_MEM;
    }
    if (kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
        host_buf = NULL;
    } else if (ctx->mem_is_device_local != 0u) {
        host_buf = mock_alloc_aligned_zero(size, eff_align);
        if (host_buf == NULL) {
            free(dev_buf);
            mock_unlock(ctx);
            return LITENPU_ERR_NO_MEM;
        }
    } else {
        host_buf = dev_buf;
    }

    handle_id = mock_alloc_handle_id_locked(ctx);
    ctx->slabs[slot_idx].dev_addr        = cand;
    ctx->slabs[slot_idx].size            = size;
    ctx->slabs[slot_idx].dev_buf         = dev_buf;
    ctx->slabs[slot_idx].host_buf        = host_buf;
    ctx->slabs[slot_idx].handle_id       = handle_id;
    ctx->slabs[slot_idx].usage           = usage;
    ctx->slabs[slot_idx].flags           = flags;
    ctx->slabs[slot_idx].mem_kind        = kind;
    ctx->slabs[slot_idx].external_host   = false;
    ctx->slabs[slot_idx].device_writable = true;
    ctx->slabs[slot_idx].in_use          = true;

    *dev_addr_out = cand - ctx->dma_phys_offset;
    *host_ptr_out = host_buf;
    if (mem_handle_out != NULL) {
        *mem_handle_out = (void *)(uintptr_t)handle_id;
    }
    mock_unlock(ctx);
    return LITENPU_OK;
}

static int mock_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_addr_out = LITENPU_DEV_ADDR_INVALID;
    *host_ptr_out = NULL;

    return mock_alloc_slab_internal(
        ctx, size, align, 0u, 0u, LITENPU_MEM_KIND_HOST_VISIBLE,
        dev_addr_out, host_ptr_out, NULL);
}

static void mock_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    size_t i;
    uint64_t phys_addr;
    (void)host_ptr;
    (void)size;
    if (ctx == NULL) return;
    phys_addr = dev_addr + ctx->dma_phys_offset;
    if (phys_addr < dev_addr) return;
    mock_lock(ctx);
    for (i = 0u; i < ctx->slab_cap; ++i) {
        mock_slab_t *s = &ctx->slabs[i];
        if (s->in_use && s->dev_addr == phys_addr) {
            mock_release_slab_locked(ctx, s);
            break;
        }
    }
    mock_unlock(ctx);
}

static mock_slab_t *mock_register_external_slab_locked(
    mock_ctx_t        *ctx,
    litenpu_dev_addr_t dev_addr,
    void              *host_ptr,
    uint64_t           size)
{
    size_t i, slot_idx;
    uint8_t *dev_buf;

    if (host_ptr == NULL || size < (uint64_t)LITENPU_ALIGN_BYTES || size > (uint64_t)(~(size_t)0u)) {
        return NULL;
    }
    if (((dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
        ((size & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
        (dev_addr + size < dev_addr)) {
        return NULL;
    }
    if (ctx->phys_addr_bits < 64u && (dev_addr + size) > (1ULL << ctx->phys_addr_bits)) {
        return NULL;
    }
    for (i = 0u; i < ctx->slab_cap; ++i) {
        const mock_slab_t *s = &ctx->slabs[i];
        if (s->in_use && dev_addr < (s->dev_addr + s->size) && s->dev_addr < (dev_addr + size)) {
            return NULL;
        }
    }

    if (mock_reserve_slab_slot_locked(ctx, &slot_idx) != LITENPU_OK) {
        return NULL;
    }

    if (ctx->mem_is_device_local != 0u) {
        dev_buf = mock_alloc_aligned_zero(size, (uint64_t)LITENPU_ALIGN_BYTES);
        if (dev_buf == NULL) {
            return NULL;
        }
    } else {
        dev_buf = (uint8_t *)host_ptr;
    }

    ctx->slabs[slot_idx].dev_addr        = dev_addr;
    ctx->slabs[slot_idx].size            = size;
    ctx->slabs[slot_idx].dev_buf         = dev_buf;
    ctx->slabs[slot_idx].host_buf        = (uint8_t *)host_ptr;
    ctx->slabs[slot_idx].handle_id       = mock_alloc_handle_id_locked(ctx);
    ctx->slabs[slot_idx].usage           = 0u;
    ctx->slabs[slot_idx].flags           = 0u;
    ctx->slabs[slot_idx].mem_kind        = LITENPU_MEM_KIND_HOST_VISIBLE;
    ctx->slabs[slot_idx].external_host   = true;
    ctx->slabs[slot_idx].device_writable = true;
    ctx->slabs[slot_idx].in_use          = true;
    return &ctx->slabs[slot_idx];
}

static int mock_mem_sync64(
    void              *bctx,
    litenpu_dev_addr_t dev_addr,
    void              *host_ptr,
    uint64_t           size,
    uint32_t           dir)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    mock_slab_t *s;
    uint64_t phys_addr;
    size_t off;

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dir == 0u || (dir & ~(LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    phys_addr = dev_addr + ctx->dma_phys_offset;
    if (size == 0ULL) {
        if (phys_addr >= dev_addr) {
            mock_lock(ctx);
            s = mock_find_slab_range(ctx, phys_addr, 1ULL);
            if (s != NULL && s->mem_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
                mock_unlock(ctx);
                return LITENPU_ERR_UNSUPPORTED_OP;
            }
            mock_unlock(ctx);
        }
        return LITENPU_OK;
    }
    if (phys_addr < dev_addr) {
        return LITENPU_ERR_BOUNDS;
    }

    mock_lock(ctx);
    s = mock_find_slab_range(ctx, phys_addr, size);
    if (s != NULL && s->mem_kind == LITENPU_MEM_KIND_DEVICE_ONLY) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (s != NULL && s->mem_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        /* Imported DMA-BUF has host_ptr == NULL; cache sync is valid on shared memory. */
        int sync_rc = (ctx->mem_is_device_local != 0u)
            ? LITENPU_ERR_UNSUPPORTED_OP
            : LITENPU_OK;
        mock_unlock(ctx);
        return sync_rc;
    }
    if (host_ptr == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_NULL_PTR;
    }
    if (s == NULL && (dir & (LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV)) != 0u &&
        (dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) == 0ULL) {
        s = mock_register_external_slab_locked(ctx, phys_addr, host_ptr, size);
    }
    if (s == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_BOUNDS;
    }
    if (ctx->mem_is_device_local != 0u) {
        off = (size_t)(phys_addr - s->dev_addr);
        if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
            litenpu_drv_memcpy(s->dev_buf + off, host_ptr, (size_t)size);
        }
        if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
            litenpu_drv_memcpy(host_ptr, s->dev_buf + off, (size_t)size);
        }
    }
    mock_unlock(ctx);
    return LITENPU_OK;
}

/* Versioned Backend Memory Extension (`litenpu_backend_mem_ext_ops_t`, ADR-0016) --------------- */

static int mock_get_alloc_caps(void *backend_ctx, litenpu_bo_alloc_caps_t *caps_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    uint32_t caps_bits;
    uint32_t import_flags;
    uint32_t userptr_align;
    uint32_t is_local;
    uint64_t max_alloc;

    if (ctx == NULL || caps_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    mock_lock(ctx);
    is_local  = (ctx->mem_is_device_local != 0u) ? 1u : 0u;
    max_alloc = ctx->vram_bytes;
    mock_unlock(ctx);

    caps_bits = (uint32_t)(LITENPU_BO_CAP_HOST_VISIBLE |
                           LITENPU_BO_CAP_DEVICE_ONLY |
                           LITENPU_BO_CAP_SUBVIEW |
                           LITENPU_BO_CAP_BO_RW |
                           LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO);
    if (is_local == 0u) {
        caps_bits    |= (uint32_t)LITENPU_BO_CAP_IMPORT_USERPTR;
        import_flags  = (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE;
        userptr_align = (uint32_t)LITENPU_ALIGN_BYTES;
    } else {
        import_flags  = 0u;
        userptr_align = 0u;
    }

    litenpu_drv_memzero(caps_out, sizeof(*caps_out));
    caps_out->abi_version            = (uint32_t)LITENPU_BO_ALLOC_CAPS_ABI_VERSION;
    caps_out->struct_size            = (uint32_t)sizeof(litenpu_bo_alloc_caps_t);
    caps_out->caps                   = caps_bits;
    caps_out->supported_alloc_flags  = (uint32_t)LITENPU_BO_FLAG_DEVICE_ONLY;
    caps_out->supported_import_flags = import_flags;
    caps_out->min_align_bytes        = (uint32_t)LITENPU_ALIGN_BYTES;
    caps_out->userptr_align_bytes    = userptr_align;
    caps_out->mem_is_device_local    = is_local;
    caps_out->max_alloc_bytes        = max_alloc;
    return LITENPU_OK;
}

static int mock_mem_alloc_ex(
    void               *backend_ctx,
    uint64_t            size,
    uint64_t            align,
    uint32_t            usage,
    uint32_t            flags,
    litenpu_mem_kind_t *kind_out,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out,
    void              **mem_handle_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    litenpu_mem_kind_t kind = LITENPU_MEM_KIND_HOST_VISIBLE;
    int rc;

    if (ctx == NULL || kind_out == NULL || dev_addr_out == NULL ||
        host_ptr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *kind_out       = LITENPU_MEM_KIND_HOST_VISIBLE;
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *host_ptr_out   = NULL;
    *mem_handle_out = NULL;

    rc = litenpu_bo_alloc_flags_to_mem_kind(flags, &kind);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = mock_alloc_slab_internal(
        ctx, size, align, usage, flags, kind, dev_addr_out, host_ptr_out, mem_handle_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *kind_out = kind;
    return LITENPU_OK;
}

static void mock_mem_free_ex(
    void               *backend_ctx,
    void               *mem_handle,
    litenpu_mem_kind_t  kind)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    mock_slab_t *s;

    (void)kind;
    if (ctx == NULL || mem_handle == NULL) {
        return;
    }
    mock_lock(ctx);
    s = mock_find_slab_by_handle_locked(ctx, mem_handle);
    if (s != NULL) {
        mock_release_slab_locked(ctx, s);
    }
    mock_unlock(ctx);
}

static int mock_mem_write(
    void       *backend_ctx,
    void       *mem_handle,
    uint64_t    dst_offset,
    const void *src_host,
    uint64_t    size_bytes)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    mock_slab_t *s;

    if (ctx == NULL || mem_handle == NULL || src_host == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    mock_lock(ctx);
    s = mock_find_slab_by_handle_locked(ctx, mem_handle);
    if (s == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_NOT_FOUND;
    }
    if (s->mem_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF ||
        (s->mem_kind == LITENPU_MEM_KIND_IMPORTED_USERPTR && !s->device_writable)) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (size_bytes > s->size || dst_offset > (s->size - size_bytes)) {
        mock_unlock(ctx);
        return LITENPU_ERR_BOUNDS;
    }
    mock_memmove(s->dev_buf + (size_t)dst_offset, src_host, (size_t)size_bytes);
    if (s->host_buf != NULL && s->host_buf != s->dev_buf) {
        mock_memmove(
            s->host_buf + (size_t)dst_offset,
            s->dev_buf + (size_t)dst_offset,
            (size_t)size_bytes);
    }
    mock_unlock(ctx);
    return LITENPU_OK;
}

static int mock_mem_read(
    void     *backend_ctx,
    void     *mem_handle,
    uint64_t  src_offset,
    void     *dst_host,
    uint64_t  size_bytes)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    mock_slab_t *s;

    if (ctx == NULL || mem_handle == NULL || dst_host == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size_bytes == 0ULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_BOUNDS;
    }

    mock_lock(ctx);
    s = mock_find_slab_by_handle_locked(ctx, mem_handle);
    if (s == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_NOT_FOUND;
    }
    if (s->mem_kind == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (size_bytes > s->size || src_offset > (s->size - size_bytes)) {
        mock_unlock(ctx);
        return LITENPU_ERR_BOUNDS;
    }
    mock_memmove(dst_host, s->dev_buf + (size_t)src_offset, (size_t)size_bytes);
    mock_unlock(ctx);
    return LITENPU_OK;
}

static int mock_mem_import_userptr(
    void               *backend_ctx,
    uint32_t            usage,
    void               *host_ptr,
    uint64_t            size_bytes,
    uint32_t            flags,
    litenpu_dev_addr_t *dev_addr_out,
    void              **mem_handle_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    litenpu_dev_addr_t cand = 0ULL;
    size_t slot_idx = 0u;
    uint32_t handle_id;
    int rc;

    if (ctx == NULL || host_ptr == NULL || dev_addr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *mem_handle_out = NULL;

    if ((flags & ~((uint32_t)LITENPU_BO_IMPORT_FLAGS_KNOWN_MASK)) != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (size_bytes == 0ULL || size_bytes > (uint64_t)(~(size_t)0u)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((((uintptr_t)host_ptr) & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (((uintptr_t)host_ptr + (size_t)size_bytes) < (uintptr_t)host_ptr) {
        return LITENPU_ERR_BOUNDS;
    }

    mock_lock(ctx);
    if (ctx->mem_is_device_local != 0u) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    rc = mock_find_free_vram_range_locked(ctx, size_bytes, (uint64_t)LITENPU_ALIGN_BYTES, &cand);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }
    rc = mock_reserve_slab_slot_locked(ctx, &slot_idx);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }

    handle_id = mock_alloc_handle_id_locked(ctx);
    ctx->slabs[slot_idx].dev_addr        = cand;
    ctx->slabs[slot_idx].size            = size_bytes;
    ctx->slabs[slot_idx].dev_buf         = (uint8_t *)host_ptr;
    ctx->slabs[slot_idx].host_buf        = (uint8_t *)host_ptr;
    ctx->slabs[slot_idx].shared_buf      = NULL;
    ctx->slabs[slot_idx].handle_id       = handle_id;
    ctx->slabs[slot_idx].usage           = usage;
    ctx->slabs[slot_idx].flags           = flags;
    ctx->slabs[slot_idx].mem_kind        = LITENPU_MEM_KIND_IMPORTED_USERPTR;
    ctx->slabs[slot_idx].external_host   = true;
    ctx->slabs[slot_idx].device_writable = ((flags & (uint32_t)LITENPU_BO_IMPORT_FLAG_WRITE) != 0u);
    ctx->slabs[slot_idx].in_use          = true;
    ctx->active_imported_userptr_count  += 1u;

    *dev_addr_out   = cand - ctx->dma_phys_offset;
    *mem_handle_out = (void *)(uintptr_t)handle_id;
    mock_unlock(ctx);
    return LITENPU_OK;
}

static int mock_reserve_dmabuf_slot_locked(mock_ctx_t *ctx, size_t *slot_idx_out)
{
    size_t i;
    for (i = 0u; i < ctx->dmabuf_cap; ++i) {
        if (!ctx->dmabufs[i].in_use) {
            *slot_idx_out = i;
            return LITENPU_OK;
        }
    }
    {
        size_t new_cap = (ctx->dmabuf_cap == 0u) ? 16u : (ctx->dmabuf_cap * 2u);
        mock_dmabuf_entry_t *nd = (mock_dmabuf_entry_t *)realloc(
            ctx->dmabufs, new_cap * sizeof(*nd));
        if (nd == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(&nd[ctx->dmabuf_cap],
                            (new_cap - ctx->dmabuf_cap) * sizeof(*nd));
        *slot_idx_out   = ctx->dmabuf_cap;
        ctx->dmabufs    = nd;
        ctx->dmabuf_cap = new_cap;
        return LITENPU_OK;
    }
}

static int mock_alloc_dmabuf_fd_locked(mock_ctx_t *ctx, int *fd_out, bool *is_os_fd_out)
{
#if !defined(__riscv)
    int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        *fd_out = fd;
        *is_os_fd_out = true;
        return LITENPU_OK;
    }
#endif
    {
        int cand = (ctx->next_synth_fd < 10000) ? 10000 : (ctx->next_synth_fd + 1);
        ctx->next_synth_fd = cand;
        *fd_out = cand;
        *is_os_fd_out = false;
        return LITENPU_OK;
    }
}

static mock_dmabuf_entry_t *mock_find_dmabuf_by_fd_locked(mock_ctx_t *ctx, int fd)
{
    size_t i;
    if (ctx == NULL || fd < 0) {
        return NULL;
    }
    /* Scan backwards so a recycled OS fd always resolves to the newest registration. */
    for (i = ctx->dmabuf_cap; i > 0u; --i) {
        mock_dmabuf_entry_t *e = &ctx->dmabufs[i - 1u];
        if (e->in_use && e->fd == fd) {
            return e;
        }
    }
    return NULL;
}

static int mock_mem_export_dmabuf(
    void     *backend_ctx,
    void     *mem_handle,
    uint32_t  flags,
    int      *fd_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    mock_slab_t *s;
    size_t d_idx = 0u;
    int fd = -1;
    bool is_os_fd = false;
    int rc;

    if (ctx == NULL || mem_handle == NULL || fd_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *fd_out = -1;
    if (flags != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    mock_lock(ctx);
    if (ctx->mem_is_device_local != 0u) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    s = mock_find_slab_by_handle_locked(ctx, mem_handle);
    if (s == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_NOT_FOUND;
    }
    if (s->mem_kind != LITENPU_MEM_KIND_HOST_VISIBLE || s->external_host) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (s->shared_buf == NULL) {
        mock_shared_buf_t *sb = (mock_shared_buf_t *)calloc(1u, sizeof(*sb));
        if (sb == NULL) {
            mock_unlock(ctx);
            return LITENPU_ERR_NO_MEM;
        }
        sb->buf       = s->dev_buf;
        sb->size      = s->size;
        sb->ref_count = 1u;
        s->shared_buf = sb;
    }
    rc = mock_reserve_dmabuf_slot_locked(ctx, &d_idx);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }
    rc = mock_alloc_dmabuf_fd_locked(ctx, &fd, &is_os_fd);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }

    s->shared_buf->ref_count        += 1u;
    ctx->dmabufs[d_idx].fd           = fd;
    ctx->dmabufs[d_idx].shared_buf   = s->shared_buf;
    ctx->dmabufs[d_idx].size         = s->size;
    ctx->dmabufs[d_idx].non_contig   = false;
    ctx->dmabufs[d_idx].misaligned   = false;
    ctx->dmabufs[d_idx].is_os_fd     = is_os_fd;
    ctx->dmabufs[d_idx].in_use       = true;

    *fd_out = fd;
    mock_unlock(ctx);
    return LITENPU_OK;
}

static int mock_mem_import_dmabuf(
    void               *backend_ctx,
    int                 fd,
    uint32_t            flags,
    uint64_t           *size_out,
    litenpu_dev_addr_t *dev_addr_out,
    void              **mem_handle_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)backend_ctx;
    mock_dmabuf_entry_t *entry;
    uint64_t padded_size;
    litenpu_dev_addr_t cand = 0ULL;
    size_t slot_idx = 0u;
    uint32_t handle_id;
    int rc;

    if (ctx == NULL || size_out == NULL || dev_addr_out == NULL || mem_handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *size_out       = 0ULL;
    *dev_addr_out   = LITENPU_DEV_ADDR_INVALID;
    *mem_handle_out = NULL;

    if (fd < 0 || flags != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    mock_lock(ctx);
    if (ctx->mem_is_device_local != 0u) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    entry = mock_find_dmabuf_by_fd_locked(ctx, fd);
    if (entry == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_INVALID_ARG;
    }
#if !defined(__riscv)
    if (entry->is_os_fd && fcntl(fd, F_GETFD) == -1) {
        mock_unlock(ctx);
        return LITENPU_ERR_INVALID_ARG;
    }
#endif
    if (entry->non_contig) {
        mock_unlock(ctx);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (entry->size == 0ULL || entry->shared_buf == NULL || entry->shared_buf->buf == NULL) {
        mock_unlock(ctx);
        return LITENPU_ERR_INVALID_ARG;
    }
    if (entry->misaligned) {
        mock_unlock(ctx);
        return LITENPU_ERR_ALIGNMENT;
    }
    padded_size = LITENPU_PAD64(entry->size);
    if (padded_size < entry->size) {
        mock_unlock(ctx);
        return LITENPU_ERR_NO_MEM;
    }
    rc = mock_find_free_vram_range_locked(ctx, padded_size, (uint64_t)LITENPU_ALIGN_BYTES, &cand);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }
    rc = mock_reserve_slab_slot_locked(ctx, &slot_idx);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }

    handle_id = mock_alloc_handle_id_locked(ctx);
    entry->shared_buf->ref_count        += 1u;
    ctx->slabs[slot_idx].dev_addr        = cand;
    ctx->slabs[slot_idx].size            = entry->size;
    ctx->slabs[slot_idx].dev_buf         = entry->shared_buf->buf;
    ctx->slabs[slot_idx].host_buf        = NULL;
    ctx->slabs[slot_idx].shared_buf      = entry->shared_buf;
    ctx->slabs[slot_idx].handle_id       = handle_id;
    ctx->slabs[slot_idx].usage           = 0u;
    ctx->slabs[slot_idx].flags           = 0u;
    ctx->slabs[slot_idx].mem_kind        = LITENPU_MEM_KIND_IMPORTED_DMABUF;
    ctx->slabs[slot_idx].external_host   = false;
    ctx->slabs[slot_idx].device_writable = true;
    ctx->slabs[slot_idx].in_use          = true;
    ctx->active_imported_dmabuf_count   += 1u;

    *size_out       = entry->size;
    *dev_addr_out   = cand - ctx->dma_phys_offset;
    *mem_handle_out = (void *)(uintptr_t)handle_id;
    mock_unlock(ctx);
    return LITENPU_OK;
}

static uint32_t mock_scan_ready_irqs(const mock_ctx_t *ctx, uint32_t core_mask)
{
    uint32_t ready = 0u, c;
    for (c = 0u; c < ctx->num_cores; ++c) {
        if ((core_mask & (1u << c)) != 0u &&
            (ctx->cores[c].irq_status & ctx->cores[c].irq_enable) != 0u) {
            ready |= (1u << c);
        }
    }
    return ready;
}

static int mock_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    uint32_t ready;

    if (ctx == NULL || ready_mask_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    mock_lock(ctx);
    ready = mock_scan_ready_irqs(ctx, core_mask);
    if (ready != 0u) {
        *ready_mask_out = ready;
        mock_unlock(ctx);
        return LITENPU_OK;
    }
    if (timeout_ms == 0u || (core_mask & ((1u << ctx->num_cores) - 1u)) == 0u) {
        *ready_mask_out = 0u;
        mock_unlock(ctx);
        return LITENPU_ERR_HAL_TIMEOUT;
    }

#if !defined(__riscv)
    {
        struct timespec deadline;
        (void)clock_gettime(CLOCK_MONOTONIC, &deadline);
        deadline.tv_sec  += (time_t)(timeout_ms / 1000u);
        deadline.tv_nsec += (long)(timeout_ms % 1000u) * 1000000L;
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec  += 1;
            deadline.tv_nsec -= 1000000000L;
        }
        while ((ready = mock_scan_ready_irqs(ctx, core_mask)) == 0u) {
            if (pthread_cond_timedwait(&ctx->irq_cv, &ctx->mtx, &deadline) != 0) {
                ready = mock_scan_ready_irqs(ctx, core_mask);
                break;
            }
        }
    }
#endif

    *ready_mask_out = ready;
    mock_unlock(ctx);
    return (ready != 0u) ? LITENPU_OK : LITENPU_ERR_HAL_TIMEOUT;
}

static uint64_t mock_now_us(void *bctx)
{
    (void)bctx;
#if !defined(__riscv)
    {
        struct timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            return ((uint64_t)ts.tv_sec * 1000000ULL) + ((uint64_t)ts.tv_nsec / 1000ULL);
        }
    }
#endif
    return 0ULL;
}

/* Public Mock Backend Ops & Fault-Injection Hooks ---------------------------------------------- */

static const litenpu_backend_ops_t g_litenpu_mock_ops = {
    "mock",
    mock_open,
    mock_close,
    mock_get_num_cores,
    mock_get_core_topology,
    mock_reg_read32,
    mock_reg_write32,
    mock_mem_alloc64,
    mock_mem_free64,
    mock_mem_sync64,
    mock_wait_irq,
    mock_now_us
};

static const litenpu_backend_mem_ext_ops_t g_litenpu_mock_mem_ext_ops = {
    (uint32_t)LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    (uint32_t)LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    (uint32_t)(LITENPU_BO_CAP_HOST_VISIBLE |
               LITENPU_BO_CAP_DEVICE_ONLY |
               LITENPU_BO_CAP_SUBVIEW |
               LITENPU_BO_CAP_BO_RW |
               LITENPU_BO_CAP_IMPORT_USERPTR |
               LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO),
    0u,
    mock_get_alloc_caps,
    mock_mem_alloc_ex,
    mock_mem_free_ex,
    mock_mem_write,
    mock_mem_read,
    mock_mem_import_userptr,
    mock_mem_import_dmabuf,
    mock_mem_export_dmabuf
};

const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);

const litenpu_backend_ops_t *litenpu_backend_mock_ops(void)
{
#if !LITENPU_BACKEND_MEM_EXT_USE_SECTION
    (void)litenpu_backend_mem_ext_register_explicit(
        &g_litenpu_mock_ops, &g_litenpu_mock_mem_ext_ops);
#endif
    return &g_litenpu_mock_ops;
}

const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void)
{
    return &g_litenpu_mock_mem_ext_ops;
}

LITENPU_REGISTER_BACKEND_MEM_EXT(
    g_litenpu_mock_mem_ext_registration,
    &g_litenpu_mock_ops,
    &g_litenpu_mock_mem_ext_ops);

static const litenpu_backend_registration_t g_litenpu_mock_backend_registration
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "mock",
        litenpu_backend_mock_ops,
        NULL
    };

int litenpu_mock_bctx_inject_error(
    void    *bctx,
    uint32_t core_id,
    uint32_t err_status_mask,
    uint32_t trigger_after_descs)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    mock_core_t *core;
    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    mock_lock(ctx);
    if (core_id >= ctx->num_cores) {
        mock_unlock(ctx);
        return LITENPU_ERR_BOUNDS;
    }
    core = &ctx->cores[core_id];
    core->fault_armed     = (err_status_mask != 0u);
    core->fault_err_mask  = err_status_mask;
    core->fault_countdown = trigger_after_descs;
    mock_unlock(ctx);
    return LITENPU_OK;
}

int litenpu_mock_inject_error(
    litenpu_device_t *dev,
    uint32_t          core_id,
    uint32_t          err_status_mask,
    uint32_t          trigger_after_descs)
{
    if (dev == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dev->ops != &g_litenpu_mock_ops || dev->bctx == NULL) {
        return LITENPU_ERR_INVALID_ARG;
    }
    return litenpu_mock_bctx_inject_error(dev->bctx, core_id, err_status_mask, trigger_after_descs);
}

/*
 * Test-only internal mock DMA-BUF helpers (never declared in public headers or
 * `liblitenpu.map`). Flags: bit 0 = non-contiguous, bit 1 = misaligned.
 */
int litenpu_mock_bctx_dmabuf_create(
    void     *bctx,
    uint64_t  size_bytes,
    uint32_t  mock_flags,
    int      *fd_out,
    void    **backing_ptr_out)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    mock_shared_buf_t *sb = NULL;
    size_t d_idx = 0u;
    int fd = -1;
    bool is_os_fd = false;
    int rc;

    if (ctx == NULL || fd_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *fd_out = -1;
    if (backing_ptr_out != NULL) {
        *backing_ptr_out = NULL;
    }

    mock_lock(ctx);
    rc = mock_reserve_dmabuf_slot_locked(ctx, &d_idx);
    if (rc != LITENPU_OK) {
        mock_unlock(ctx);
        return rc;
    }
    if (size_bytes > 0ULL) {
        uint64_t padded = LITENPU_PAD64(size_bytes);
        if (padded < size_bytes || padded > (uint64_t)(~(size_t)0u)) {
            mock_unlock(ctx);
            return LITENPU_ERR_NO_MEM;
        }
        sb = (mock_shared_buf_t *)calloc(1u, sizeof(*sb));
        if (sb == NULL) {
            mock_unlock(ctx);
            return LITENPU_ERR_NO_MEM;
        }
        sb->buf = mock_alloc_aligned_zero(padded, (uint64_t)LITENPU_ALIGN_BYTES);
        if (sb->buf == NULL) {
            free(sb);
            mock_unlock(ctx);
            return LITENPU_ERR_NO_MEM;
        }
        sb->size      = size_bytes;
        sb->ref_count = 1u;
    }
    rc = mock_alloc_dmabuf_fd_locked(ctx, &fd, &is_os_fd);
    if (rc != LITENPU_OK) {
        mock_shared_buf_put_locked(sb);
        mock_unlock(ctx);
        return rc;
    }

    ctx->dmabufs[d_idx].fd         = fd;
    ctx->dmabufs[d_idx].shared_buf = sb;
    ctx->dmabufs[d_idx].size       = size_bytes;
    ctx->dmabufs[d_idx].non_contig = ((mock_flags & 1u) != 0u);
    ctx->dmabufs[d_idx].misaligned = ((mock_flags & 2u) != 0u);
    ctx->dmabufs[d_idx].is_os_fd   = is_os_fd;
    ctx->dmabufs[d_idx].in_use     = true;

    *fd_out = fd;
    if (backing_ptr_out != NULL && sb != NULL) {
        *backing_ptr_out = sb->buf;
    }
    mock_unlock(ctx);
    return LITENPU_OK;
}

uint32_t litenpu_mock_bctx_active_imported_handles(
    void               *bctx,
    litenpu_mem_kind_t  kind_filter)
{
    mock_ctx_t *ctx = (mock_ctx_t *)bctx;
    uint32_t count = 0u;

    if (ctx == NULL) {
        return 0u;
    }
    mock_lock(ctx);
    if (kind_filter == LITENPU_MEM_KIND_IMPORTED_USERPTR) {
        count = ctx->active_imported_userptr_count;
    } else if (kind_filter == LITENPU_MEM_KIND_IMPORTED_DMABUF) {
        count = ctx->active_imported_dmabuf_count;
    } else {
        count = ctx->active_imported_userptr_count + ctx->active_imported_dmabuf_count;
    }
    mock_unlock(ctx);
    return count;
}
