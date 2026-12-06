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
 *   2. CPU -> DMA (`sync_for_device`): `flush_cpu_dcache()`, plus `flush_l2_cache()` when `CONFIG_L2_SIZE` is enabled.
 *   3. DMA -> CPU (`sync_for_cpu`):    `flush_l2_cache()` (when `CONFIG_L2_SIZE` is enabled) -> `flush_cpu_dcache()`.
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
#define LITEXNN_REG_FEATURE_MASK_OFF      0x40u
#define LITEXNN_REG_IN2_BASE_OFF          0x44u
#define LITEXNN_REG_IN2_STRIDE_OFF        0x48u
#define LITEXNN_REG_SPATIAL_CFG_OFF       0x4Cu
#define LITEXNN_REG_WINDOW_CFG_OFF        0x50u
#define LITEXNN_REG_PAD_ZP_CFG_OFF        0x54u
#define LITEXNN_REG_TILE_COORD_OFF        0x58u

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

    uint32_t caps0        = LITEXNN_ENG0_READ(caps0,        LITEXNN_REG_CAPS0_OFF);
    uint32_t caps1        = LITEXNN_ENG0_READ(caps1,        LITEXNN_REG_CAPS1_OFF);
    uint32_t dtype_mask   = LITEXNN_ENG0_READ(dtype_mask,   LITEXNN_REG_DTYPE_MASK_OFF);
    uint32_t feature_mask = LITEXNN_ENG0_READ(feature_mask, LITEXNN_REG_FEATURE_MASK_OFF);

    caps->abi_version  = (uint8_t)((caps0 >> 24) & 0xFFu);
    caps->simd_k       = (uint8_t)((caps0 >> 16) & 0xFFu);
    caps->lanes_n      = (uint8_t)((caps0 >> 8)  & 0xFFu);
    caps->dma_bytes    = (uint8_t)(caps0         & 0xFFu);

    caps->tile_m       = (uint8_t)((caps1 >> 24) & 0xFFu);
    caps->tile_n       = (uint8_t)((caps1 >> 16) & 0xFFu);
    caps->tile_k       = (uint8_t)((caps1 >> 8)  & 0xFFu);
    caps->num_engines  = (uint8_t)(caps1         & 0xFFu);
    if (caps->num_engines == 0u) {
        caps->num_engines = 1u;
    }
    caps->dtype_mask   = dtype_mask;
    caps->feature_mask = feature_mask;
    return LITEXNN_OK;
}

int litexnn_hal_run_tile(
    uint8_t engine_id,
    const litexnn_tile_desc_t *desc,
    uint32_t *cycles_out,
    uint32_t *stall_cycles_out)
{
    if (desc == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint8_t op_mode    = desc->op_mode;
    uint8_t is_sp_red  = (op_mode == (uint8_t)LITEXNN_HW_OP_DW_CONV ||
                          op_mode == (uint8_t)LITEXNN_HW_OP_MAXPOOL ||
                          op_mode == (uint8_t)LITEXNN_HW_OP_AVGPOOL) ? 1u : 0u;
    uint8_t is_norm_op = (op_mode == (uint8_t)LITEXNN_HW_OP_LAYERNORM ||
                          op_mode == (uint8_t)LITEXNN_HW_OP_RMSNORM ||
                          op_mode == (uint8_t)LITEXNN_HW_OP_ROW_SOFTMAX) ? 1u : 0u;
    uint8_t reuse_lut  = ((is_sp_red == 0u) &&
                          (desc->spatial_im2col == 0u) &&
                          ((desc->window_cfg & LITEXNN_WINDOW_REUSE_LUT) != 0u)) ? 1u : 0u;

    if (op_mode == (uint8_t)LITEXNN_HW_OP_GEMM) {
        if (desc->in_base == NULL || desc->weight_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (is_sp_red != 0u) {
        if (desc->in_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (op_mode == (uint8_t)LITEXNN_HW_OP_DW_CONV && desc->weight_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        uint8_t pool_bypass = (op_mode == (uint8_t)LITEXNN_HW_OP_MAXPOOL &&
                               ((desc->window_cfg & LITEXNN_SPATIAL_AUX_POOL_BYPASS) != 0u)) ? 1u : 0u;
        if (desc->accum_out != 0u && (desc->out_base == NULL || (pool_bypass == 0u && desc->epi_base == NULL))) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && desc->lut_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITEXNN_HW_OP_ELEMWISE_ADD ||
               op_mode == (uint8_t)LITEXNN_HW_OP_ELEMWISE_MUL) {
        if (desc->in_base == NULL || desc->in2_base == NULL ||
            desc->epi_base == NULL || desc->out_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITEXNN_HW_OP_LUT_ACT) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (reuse_lut == 0u && desc->lut_base == NULL && desc->epi_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITEXNN_HW_OP_DMA_2D_OP) {
        uint8_t submode = (uint8_t)(desc->window_cfg & 0xFFu);
        if (desc->out_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (submode != (uint8_t)LITEXNN_DMA_OP_FILL_CONST && desc->in_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITEXNN_HW_OP_TRANSPOSE_2D) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITEXNN_HW_OP_BMM_DYN) {
        if (desc->in_base == NULL || desc->in2_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u &&
            desc->lut_base == NULL && desc->weight_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    } else if (is_norm_op != 0u) {
        if (desc->in_base == NULL || desc->epi_base == NULL || desc->out_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
        if (desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITEXNN_ERR_NULL_PTR;
        }
    }

    uint32_t in_dma  = 0u;
    uint32_t w_dma   = 0u;
    uint32_t epi_dma = 0u;
    uint32_t out_dma = 0u;
    uint32_t in2_dma = 0u;
    uint32_t lut_dma = 0u;
    int      rc      = LITEXNN_OK;

    if (desc->in_base != NULL) {
        rc = cpu_ptr_to_dma_addr(desc->in_base, &in_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }
    if (desc->weight_base != NULL) {
        rc = cpu_ptr_to_dma_addr(desc->weight_base, &w_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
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
    if (desc->in2_base != NULL) {
        rc = cpu_ptr_to_dma_addr(desc->in2_base, &in2_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    } else if (desc->spatial_im2col != 0u || is_sp_red != 0u) {
        in2_dma = desc->in2_raw_u32;
    }
    const void *eff_lut_ptr = (desc->lut_base != NULL)
        ? desc->lut_base
        : ((op_mode == (uint8_t)LITEXNN_HW_OP_LUT_ACT) ? desc->epi_base : NULL);
    if (eff_lut_ptr != NULL) {
        rc = cpu_ptr_to_dma_addr(eff_lut_ptr, &lut_dma);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    /*
     * Match TileEngine `lut_req_addr` (`core/engine.py`):
     *   - `ELEMWISE_ADD` / `ELEMWISE_MUL`: `in2_stride` CSR carries secondary row stride, and
     *     fused 256B LUT is fetched from `epi_base + 64`.
     *   - `BMM_DYN` (`fused_lut == 1`): `in2_stride` CSR carries matrix `B` row stride, and
     *     `weight_base` CSR carries `lut_dma`.
     *   - `GEMM` / `DW_CONV` / `MAXPOOL` / `AVGPOOL` / `LAYERNORM` / `RMSNORM` / `ROW_SOFTMAX`
     *     (`fused_lut == 1`) / `LUT_ACT`: `in2_stride` CSR carries `lut_dma`.
     */
    uint32_t in2_stride_csr = desc->in2_stride;
    if (op_mode == (uint8_t)LITEXNN_HW_OP_BMM_DYN) {
        if (desc->fused_lut != 0u && eff_lut_ptr != NULL) {
            w_dma = lut_dma;
        }
    } else if ((op_mode == (uint8_t)LITEXNN_HW_OP_LUT_ACT) ||
               ((op_mode == (uint8_t)LITEXNN_HW_OP_GEMM || is_sp_red != 0u || is_norm_op != 0u) &&
                desc->fused_lut != 0u)) {
        in2_stride_csr = lut_dma;
    }

    uint32_t flags_val =
        ((desc->accum_init     != 0u) ? LITEXNN_FLAG_ACCUM_INIT     : 0u) |
        ((desc->accum_out      != 0u) ? LITEXNN_FLAG_ACCUM_OUT      : 0u) |
        ((desc->per_channel    != 0u) ? LITEXNN_FLAG_PER_CHANNEL    : 0u) |
        (((uint32_t)op_mode           & 0x1Fu) << 3)  |
        (((uint32_t)desc->in_dtype    & 0x0Fu) << 8)  |
        (((uint32_t)desc->w_dtype     & 0x0Fu) << 12) |
        (((uint32_t)desc->m_valid     & 0xFFu) << 16) |
        (((uint32_t)desc->out_dtype   & 0x0Fu) << 24) |
        ((desc->fused_lut      != 0u) ? LITEXNN_FLAG_FUSED_LUT      : 0u) |
        ((desc->asym_w_zp      != 0u) ? LITEXNN_FLAG_ASYM_W_ZP      : 0u) |
        ((desc->modifier_flag  != 0u) ? LITEXNN_FLAG_MODIFIER       : 0u) |
        ((desc->spatial_im2col != 0u) ? LITEXNN_FLAG_SPATIAL_IM2COL : 0u);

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
        LITEXNN_ENG0_WRITE(in2_base,       LITEXNN_REG_IN2_BASE_OFF,       in2_dma);
        LITEXNN_ENG0_WRITE(in2_stride,     LITEXNN_REG_IN2_STRIDE_OFF,     in2_stride_csr);
        LITEXNN_ENG0_WRITE(spatial_cfg,    LITEXNN_REG_SPATIAL_CFG_OFF,    desc->spatial_cfg);
        LITEXNN_ENG0_WRITE(window_cfg,     LITEXNN_REG_WINDOW_CFG_OFF,     desc->window_cfg);
        LITEXNN_ENG0_WRITE(pad_zp_cfg,     LITEXNN_REG_PAD_ZP_CFG_OFF,     desc->pad_zp_cfg);
        LITEXNN_ENG0_WRITE(tile_coord,     LITEXNN_REG_TILE_COORD_OFF,     desc->tile_coord);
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
        engine_csr_write(engine_id, LITEXNN_REG_IN2_BASE_OFF,       in2_dma);
        engine_csr_write(engine_id, LITEXNN_REG_IN2_STRIDE_OFF,     in2_stride_csr);
        engine_csr_write(engine_id, LITEXNN_REG_SPATIAL_CFG_OFF,    desc->spatial_cfg);
        engine_csr_write(engine_id, LITEXNN_REG_WINDOW_CFG_OFF,     desc->window_cfg);
        engine_csr_write(engine_id, LITEXNN_REG_PAD_ZP_CFG_OFF,     desc->pad_zp_cfg);
        engine_csr_write(engine_id, LITEXNN_REG_TILE_COORD_OFF,     desc->tile_coord);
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

#if defined(LITEXNN_HAS_GENERATED_CSR) && defined(CONFIG_L2_SIZE) && defined(LITEXNN_ENABLE_RANGE_L2_FLUSH)
/*
 * Opt-in range eviction for LiteX's 1-way direct-mapped Wishbone L2 cache (`wishbone.Cache`).
 * Assumes a 1-way direct-mapped `wishbone.Cache` and is disabled by default in favor of the
 * official LiteX `flush_l2_cache()` API unless `-DLITEXNN_ENABLE_RANGE_L2_FLUSH` is defined.
 */
#  if defined(LITEXNN_DMA_NATIVE) && defined(LITEXNN_DMA_BUS_WIDTH) && ((LITEXNN_DMA_BUS_WIDTH / 8) >= 4)
#    define LITEXNN_L2_LINE_BYTES ((uintptr_t)(LITEXNN_DMA_BUS_WIDTH / 8))
#  else
#    define LITEXNN_L2_LINE_BYTES ((uintptr_t)4u)
#  endif

static void litexnn_sync_l2_range(const void *addr, uint32_t bytes)
{
    uintptr_t l2_sz    = (uintptr_t)CONFIG_L2_SIZE;
    uintptr_t ram_base = (uintptr_t)MAIN_RAM_BASE;
    uintptr_t line_sz  = LITEXNN_L2_LINE_BYTES;
    uintptr_t line_msk = line_sz - 1u;

    if (l2_sz == 0u || addr == NULL || bytes == 0u) {
        return;
    }
    if ((uintptr_t)addr < ram_base) {
        return;
    }
    if ((l2_sz & (l2_sz - 1u)) != 0u || (line_sz & line_msk) != 0u) {
        flush_l2_cache();
        return;
    }

    uintptr_t start = (uintptr_t)addr & ~line_msk;
    uintptr_t end   = ((uintptr_t)addr + (uintptr_t)bytes + line_msk) & ~line_msk;

    if (start >= ram_base && end > start && (end - start) < l2_sz) {
        for (uintptr_t p = start; p < end; p += line_sz) {
            uintptr_t off   = p - ram_base;
            uintptr_t alias = (off < l2_sz)
                ? (ram_base + l2_sz + off)
                : (ram_base + (off & (l2_sz - 1u)));
            (void)*(volatile const uint32_t *)alias;
        }
    } else {
        for (uintptr_t off = 0u; off < (2u * l2_sz); off += line_sz) {
            (void)*(volatile const uint32_t *)(ram_base + off);
        }
    }
}
#endif

void litexnn_hal_sync_for_device(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
#ifdef LITEXNN_HAS_GENERATED_CSR
    flush_cpu_dcache();
#  ifdef CONFIG_L2_SIZE
#    ifdef LITEXNN_ENABLE_RANGE_L2_FLUSH
    litexnn_sync_l2_range(addr, bytes);
#    else
    flush_l2_cache();
#    endif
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
#    ifdef LITEXNN_ENABLE_RANGE_L2_FLUSH
    flush_cpu_dcache();
    litexnn_sync_l2_range(addr, bytes);
#    else
    flush_l2_cache();
#    endif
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

#if !defined(CSR_LITEXNN_SCHED_PENDING_ADDR)
static volatile int32_t   g_litex_sched_pending    = 0;
static volatile uintptr_t g_litex_sched_table_base = 0u;
static volatile uint32_t  g_litex_sched_status     = 0u;
#endif

int32_t litexnn_hal_sched_get_pending(void)
{
#if defined(CSR_LITEXNN_SCHED_PENDING_ADDR)
    int32_t val = (int32_t)litexnn_sched_pending_read();
    return (val < 0) ? 0 : val;
#else
    int32_t val = g_litex_sched_pending;
    return (val < 0) ? 0 : val;
#endif
}

void litexnn_hal_sched_set_pending(int32_t count)
{
    int32_t clamped = (count < 0) ? 0 : count;
#if defined(CSR_LITEXNN_SCHED_PENDING_ADDR)
    litexnn_sched_pending_set_write((uint32_t)clamped);
#else
    g_litex_sched_pending = clamped;
#  if defined(CSR_CTRL_SCRATCH_ADDR)
    ctrl_scratch_write((uint32_t)clamped);
#  endif
#endif
}

int32_t litexnn_hal_sched_add_pending(int32_t delta)
{
#if defined(CSR_LITEXNN_SCHED_PENDING_ADDR)
    litexnn_sched_pending_delta_write((uint32_t)delta);
    int32_t val = (int32_t)litexnn_sched_pending_read();
    return (val < 0) ? 0 : val;
#else
    int64_t next = (int64_t)g_litex_sched_pending + (int64_t)delta;
    if (next < 0) {
        next = 0;
    }
    if (next > 0x7FFFFFFF) {
        next = 0x7FFFFFFF;
    }
    g_litex_sched_pending = (int32_t)next;
#  if defined(CSR_CTRL_SCRATCH_ADDR)
    ctrl_scratch_write((uint32_t)g_litex_sched_pending);
#  endif
    return g_litex_sched_pending;
#endif
}

uintptr_t litexnn_hal_sched_get_table_base(void)
{
#if defined(CSR_LITEXNN_SCHED_TABLE_BASE_ADDR)
    return (uintptr_t)litexnn_sched_table_base_read();
#else
    return g_litex_sched_table_base;
#endif
}

void litexnn_hal_sched_set_table_base(uintptr_t addr)
{
#if defined(CSR_LITEXNN_SCHED_TABLE_BASE_ADDR)
    litexnn_sched_table_base_write((uint32_t)addr);
#else
    g_litex_sched_table_base = addr;
#endif
}

uint32_t litexnn_hal_sched_get_status(void)
{
#if defined(CSR_LITEXNN_SCHED_STATUS_ADDR)
    return litexnn_sched_status_read();
#else
    return g_litex_sched_status;
#endif
}

void litexnn_hal_sched_set_status(uint32_t status_word)
{
#if defined(CSR_LITEXNN_SCHED_STATUS_ADDR)
    litexnn_sched_status_write(status_word);
#else
    g_litex_sched_status = status_word;
#endif
}

uint32_t litexnn_hal_read_cycles32(void)
{
#if defined(CSR_TIMER0_BASE)
    if (timer0_en_read() == 0u || timer0_reload_read() != 0xFFFFFFFFu) {
        timer0_en_write(0u);
        timer0_reload_write(0xFFFFFFFFu);
        timer0_load_write(0xFFFFFFFFu);
        timer0_en_write(1u);
    }
    timer0_update_value_write(1u);
    return 0xFFFFFFFFu - timer0_value_read();
#else
    return 0u;
#endif
}
