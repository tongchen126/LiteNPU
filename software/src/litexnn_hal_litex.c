/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Bare-Metal LiteX CSR + Dual-Cache Coherency HAL Backend (Unit U6).
 *
 * Follows the LiteDRAM NativePort addressing and cache coherency rules from
 * `example_custom_ip_dma.py`:
 *   1. NativePort byte addresses start at 0x00000000 (`cpu_addr - MAIN_RAM_BASE`),
 *      whereas Wishbone DMA uses full CPU physical addresses (`LITEXNN_DMA_WISHBONE`).
 *   2. CPU -> DMA (`sync_for_device`): `flush_cpu_dcache()` BEFORE `flush_l2_cache()`.
 *   3. DMA -> CPU (`sync_for_cpu`):    `flush_l2_cache()` BEFORE `flush_cpu_dcache()`.
 */

#include <stddef.h>

#include "litexnn_hal.h"

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITEXNN_HAS_GENERATED_CSR 1
#  endif
#endif

#ifdef LITEXNN_HAS_GENERATED_CSR
#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <system.h>
#endif

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

/*
 * DMA base address translation:
 *   - Default (`LiteDRAMNativePort`): subtract `MAIN_RAM_BASE` (`0x40000000`).
 *   - `LITEXNN_DMA_WISHBONE`: subtract `0` (Wishbone sees CPU physical address map).
 */
#ifndef LITEXNN_DMA_BASE_OFFSET
#  ifdef LITEXNN_DMA_WISHBONE
#    define LITEXNN_DMA_BASE_OFFSET ((uintptr_t)0UL)
#  else
#    define LITEXNN_DMA_BASE_OFFSET ((uintptr_t)MAIN_RAM_BASE)
#  endif
#endif

#ifndef LITEXNN_HAL_POLL_LIMIT
#define LITEXNN_HAL_POLL_LIMIT 100000000UL
#endif

/* Multi-engine CSR window stride & fallback MMIO map for standalone freestanding builds */
#ifndef LITEXNN_CSR_MMIO_BASE
#  ifdef CSR_LITEXNN_BASE
#    define LITEXNN_CSR_MMIO_BASE ((uintptr_t)CSR_LITEXNN_BASE)
#  else
#    define LITEXNN_CSR_MMIO_BASE ((uintptr_t)0xF0008000UL)
#  endif
#endif

#ifndef LITEXNN_ENGINE_CSR_STRIDE
#define LITEXNN_ENGINE_CSR_STRIDE ((uintptr_t)0x100UL)
#endif

/* Fallback register byte offsets inside a Tile Engine CSR bank */
#define LITEXNN_REG_CAPS0_OFF             0x00u
#define LITEXNN_REG_CAPS1_OFF             0x04u
#define LITEXNN_REG_DTYPE_MASK_OFF        0x08u
#define LITEXNN_REG_CTRL_OFF              0x0Cu
#define LITEXNN_REG_STATUS_OFF            0x10u
#define LITEXNN_REG_FLAGS_OFF             0x14u
#define LITEXNN_REG_IN_BASE_OFF           0x18u
#define LITEXNN_REG_WEIGHT_BASE_OFF       0x1Cu
#define LITEXNN_REG_EPI_BASE_OFF          0x20u
#define LITEXNN_REG_OUT_BASE_OFF          0x24u
#define LITEXNN_REG_IN_ROW_STRIDE_OFF     0x28u
#define LITEXNN_REG_OUT_ROW_STRIDE_OFF    0x2Cu
#define LITEXNN_REG_K_LEN_OFF             0x30u
#define LITEXNN_REG_QUANT_CFG_OFF         0x34u
#define LITEXNN_REG_PERF_CYCLES_OFF       0x38u
#define LITEXNN_REG_PERF_STALL_CYCLES_OFF 0x3Cu

static litexnn_hal_perf_t g_litex_perf;

static inline uint32_t mmio_read32(uintptr_t addr)
{
    return *(volatile const uint32_t *)addr;
}

static inline void mmio_write32(uintptr_t addr, uint32_t val)
{
    *(volatile uint32_t *)addr = val;
}

/*
 * CSR Accessor Dispatch:
 * Uses LiteX auto-generated inline accessors (`litexnn_<reg>_read/write`) when present in
 * `<generated/csr.h>` for engine 0, and falls back cleanly to MMIO window addressing for
 * secondary cluster engines (`engine_id > 0`) or standalone `-ffreestanding` builds.
 */
#if defined(CSR_LITEXNN_CAPS0_ADDR)
#define LITEXNN_ENG0_READ(reg, off)       litexnn_##reg##_read()
#define LITEXNN_ENG0_WRITE(reg, off, val) litexnn_##reg##_write(val)
#elif defined(CSR_LITEXNN_ENGINE_CAPS0_ADDR)
#define LITEXNN_ENG0_READ(reg, off)       litexnn_engine_##reg##_read()
#define LITEXNN_ENG0_WRITE(reg, off, val) litexnn_engine_##reg##_write(val)
#else
#define LITEXNN_ENG0_READ(reg, off)       mmio_read32(LITEXNN_CSR_MMIO_BASE + (off))
#define LITEXNN_ENG0_WRITE(reg, off, val) mmio_write32(LITEXNN_CSR_MMIO_BASE + (off), (val))
#endif

static inline uint32_t engine_csr_read(uint8_t engine_id, uint32_t reg_off)
{
    uintptr_t base = LITEXNN_CSR_MMIO_BASE + ((uintptr_t)engine_id * LITEXNN_ENGINE_CSR_STRIDE);
    return mmio_read32(base + reg_off);
}

static inline void engine_csr_write(uint8_t engine_id, uint32_t reg_off, uint32_t val)
{
    uintptr_t base = LITEXNN_CSR_MMIO_BASE + ((uintptr_t)engine_id * LITEXNN_ENGINE_CSR_STRIDE);
    mmio_write32(base + reg_off, val);
}

static inline int cpu_ptr_to_dma_addr(const void *ptr, uint32_t *dma_addr_out)
{
    uintptr_t raw = (uintptr_t)ptr;
    uintptr_t off = (uintptr_t)LITEXNN_DMA_BASE_OFFSET;
    if (off != 0u && raw < off) {
        return LITEXNN_ERR_HAL_CFG;
    }
    *dma_addr_out = (uint32_t)(raw - off);
    return LITEXNN_OK;
}

int litexnn_hal_read_caps(litexnn_hw_caps_t *caps)
{
    if (caps == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t caps0      = LITEXNN_ENG0_READ(caps0,      LITEXNN_REG_CAPS0_OFF);
    uint32_t caps1      = LITEXNN_ENG0_READ(caps1,      LITEXNN_REG_CAPS1_OFF);
    uint32_t dtype_mask = LITEXNN_ENG0_READ(dtype_mask, LITEXNN_REG_DTYPE_MASK_OFF);

    caps->abi_version = (uint8_t)((caps0 >> 24) & 0xFFu);
    caps->simd_k      = (uint8_t)((caps0 >> 16) & 0xFFu);
    caps->lanes_n     = (uint8_t)((caps0 >> 8)  & 0xFFu);
    caps->dma_bytes   = (uint8_t)(caps0         & 0xFFu);

    caps->tile_m      = (uint8_t)((caps1 >> 24) & 0xFFu);
    caps->tile_n      = (uint8_t)((caps1 >> 16) & 0xFFu);
    caps->tile_k      = (uint8_t)((caps1 >> 8)  & 0xFFu);
    caps->num_engines = (uint8_t)(caps1         & 0xFFu);
    if (caps->num_engines == 0u) {
        caps->num_engines = 1u;
    }
    caps->dtype_mask  = dtype_mask;
    return LITEXNN_OK;
}

int litexnn_hal_run_tile(
    uint8_t engine_id,
    const litexnn_tile_desc_t *desc,
    uint32_t *cycles_out,
    uint32_t *stall_cycles_out)
{
    if (desc == NULL || desc->in_base == NULL || desc->weight_base == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint32_t in_dma  = 0u;
    uint32_t w_dma   = 0u;
    uint32_t epi_dma = 0u;
    uint32_t out_dma = 0u;

    int rc = cpu_ptr_to_dma_addr(desc->in_base, &in_dma);
    if (rc != LITEXNN_OK) {
        return rc;
    }
    rc = cpu_ptr_to_dma_addr(desc->weight_base, &w_dma);
    if (rc != LITEXNN_OK) {
        return rc;
    }
    if (desc->epi_base != NULL) {
        rc = cpu_ptr_to_dma_addr(desc->epi_base, &epi_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }
    if (desc->out_base != NULL) {
        rc = cpu_ptr_to_dma_addr(desc->out_base, &out_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    uint32_t flags_val =
        ((desc->accum_init  != 0u) ? LITEXNN_FLAG_ACCUM_INIT  : 0u) |
        ((desc->accum_out   != 0u) ? LITEXNN_FLAG_ACCUM_OUT   : 0u) |
        ((desc->per_channel != 0u) ? LITEXNN_FLAG_PER_CHANNEL : 0u) |
        (((uint32_t)desc->in_dtype & 0x0Fu) << 8) |
        (((uint32_t)desc->w_dtype  & 0x0Fu) << 12);

    uint32_t quant_cfg_val =
        ((uint32_t)(uint8_t)desc->out_zp) |
        (((uint32_t)(uint8_t)desc->clamp_min) << 8) |
        (((uint32_t)(uint8_t)desc->clamp_max) << 16);

    if (engine_id == 0u) {
        LITEXNN_ENG0_WRITE(flags,          LITEXNN_REG_FLAGS_OFF,          flags_val);
        LITEXNN_ENG0_WRITE(in_base,        LITEXNN_REG_IN_BASE_OFF,        in_dma);
        LITEXNN_ENG0_WRITE(weight_base,    LITEXNN_REG_WEIGHT_BASE_OFF,    w_dma);
        LITEXNN_ENG0_WRITE(epi_base,       LITEXNN_REG_EPI_BASE_OFF,       epi_dma);
        LITEXNN_ENG0_WRITE(out_base,       LITEXNN_REG_OUT_BASE_OFF,       out_dma);
        LITEXNN_ENG0_WRITE(in_row_stride,  LITEXNN_REG_IN_ROW_STRIDE_OFF,  desc->in_row_stride);
        LITEXNN_ENG0_WRITE(out_row_stride, LITEXNN_REG_OUT_ROW_STRIDE_OFF, desc->out_row_stride);
        LITEXNN_ENG0_WRITE(k_len,          LITEXNN_REG_K_LEN_OFF,          desc->k_len);
        LITEXNN_ENG0_WRITE(quant_cfg,      LITEXNN_REG_QUANT_CFG_OFF,      quant_cfg_val);
        LITEXNN_ENG0_WRITE(ctrl,           LITEXNN_REG_CTRL_OFF,           LITEXNN_CTRL_START);
    } else {
        engine_csr_write(engine_id, LITEXNN_REG_FLAGS_OFF,          flags_val);
        engine_csr_write(engine_id, LITEXNN_REG_IN_BASE_OFF,        in_dma);
        engine_csr_write(engine_id, LITEXNN_REG_WEIGHT_BASE_OFF,    w_dma);
        engine_csr_write(engine_id, LITEXNN_REG_EPI_BASE_OFF,       epi_dma);
        engine_csr_write(engine_id, LITEXNN_REG_OUT_BASE_OFF,       out_dma);
        engine_csr_write(engine_id, LITEXNN_REG_IN_ROW_STRIDE_OFF,  desc->in_row_stride);
        engine_csr_write(engine_id, LITEXNN_REG_OUT_ROW_STRIDE_OFF, desc->out_row_stride);
        engine_csr_write(engine_id, LITEXNN_REG_K_LEN_OFF,          desc->k_len);
        engine_csr_write(engine_id, LITEXNN_REG_QUANT_CFG_OFF,      quant_cfg_val);
        engine_csr_write(engine_id, LITEXNN_REG_CTRL_OFF,           LITEXNN_CTRL_START);
    }

    uint32_t status = 0u;
    uint32_t polls  = 0u;
    for (;;) {
        status = (engine_id == 0u)
            ? LITEXNN_ENG0_READ(status, LITEXNN_REG_STATUS_OFF)
            : engine_csr_read(engine_id, LITEXNN_REG_STATUS_OFF);

        if ((status & LITEXNN_STATUS_CFG_ERR) != 0u) {
            return LITEXNN_ERR_HAL_CFG;
        }
        if ((status & LITEXNN_STATUS_DMA_ERR) != 0u) {
            return LITEXNN_ERR_HAL_DMA;
        }
        if ((status & LITEXNN_STATUS_DONE) != 0u) {
            break;
        }
        if (++polls >= (uint32_t)LITEXNN_HAL_POLL_LIMIT) {
            return LITEXNN_ERR_HAL_TIMEOUT;
        }
    }

    uint32_t cyc = (engine_id == 0u)
        ? LITEXNN_ENG0_READ(perf_cycles, LITEXNN_REG_PERF_CYCLES_OFF)
        : engine_csr_read(engine_id, LITEXNN_REG_PERF_CYCLES_OFF);
    uint32_t stalls = (engine_id == 0u)
        ? LITEXNN_ENG0_READ(perf_stall_cycles, LITEXNN_REG_PERF_STALL_CYCLES_OFF)
        : engine_csr_read(engine_id, LITEXNN_REG_PERF_STALL_CYCLES_OFF);

    g_litex_perf.hw_cycles += cyc;
    g_litex_perf.hw_stall_cycles += stalls;
    g_litex_perf.tile_dispatches += 1u;

    if (cycles_out != NULL) {
        *cycles_out = cyc;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = stalls;
    }
    return LITEXNN_OK;
}

void litexnn_hal_sync_for_device(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
#ifdef LITEXNN_HAS_GENERATED_CSR
    flush_cpu_dcache();
#  ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#  endif
#elif defined(__riscv)
    /* VexRiscv custom D-Cache flush instruction (0x500F) + compiler fence */
    __asm__ volatile(".word 0x500F\n" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
    g_litex_perf.cache_flushes += 1u;
}

void litexnn_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
#ifdef LITEXNN_HAS_GENERATED_CSR
#  ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#  endif
    flush_cpu_dcache();
#elif defined(__riscv)
    __asm__ volatile(".word 0x500F\n" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
    g_litex_perf.cache_flushes += 1u;
}

void litexnn_hal_get_perf(litexnn_hal_perf_t *perf_out)
{
    if (perf_out != NULL) {
        *perf_out = g_litex_perf;
    }
}

void litexnn_hal_reset_perf(void)
{
    g_litex_perf.hw_cycles       = 0u;
    g_litex_perf.hw_stall_cycles = 0u;
    g_litex_perf.tile_dispatches = 0u;
    g_litex_perf.cache_flushes   = 0u;
}
