/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Bare-Metal LiteX CSR + Dual-Cache Coherency HAL Backend (Unit U6).
 *
 * Follows the LiteDRAM NativePort addressing and cache coherency rules:
 *   1. NativePort byte addresses start at 0x00000000 (`cpu_addr - MAIN_RAM_BASE`),
 *      whereas Wishbone DMA uses full CPU physical addresses (`LITENPU_DMA_WISHBONE`).
 *   2. CPU -> DMA (`sync_for_device`): `flush_cpu_dcache()`, plus `flush_l2_cache()` when `CONFIG_L2_SIZE` is enabled.
 *   3. DMA -> CPU (`sync_for_cpu`):    `flush_l2_cache()` (when `CONFIG_L2_SIZE` is enabled) -> `flush_cpu_dcache()`.
 */

#include <stddef.h>

#include "litenpu_hal.h"

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITENPU_HAS_GENERATED_CSR 1
#  endif
#  if __has_include(<generated/mem.h>)
#    define LITENPU_HAS_GENERATED_MEM 1
#  endif
#endif

#ifdef LITENPU_HAS_GENERATED_CSR
#include <generated/csr.h>
#include <generated/soc.h>
#include <system.h>
#endif

#ifdef LITENPU_HAS_GENERATED_MEM
#include <generated/mem.h>
#endif

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

/*
 * DMA base address translation:
 *   - Default (`LiteDRAMNativePort`): subtract `MAIN_RAM_BASE` (`0x40000000`).
 *   - `LITENPU_DMA_WISHBONE`: subtract `0` (Wishbone sees CPU physical address map).
 */
#ifndef LITENPU_DMA_BASE_OFFSET
#  ifdef LITENPU_DMA_WISHBONE
#    define LITENPU_DMA_BASE_OFFSET ((uint64_t)0ULL)
#  elif defined(LITENPU_DMA_PHYS_OFFSET_LO) && defined(LITENPU_DMA_PHYS_OFFSET_HI)
#    define LITENPU_DMA_BASE_OFFSET ((((uint64_t)(uint32_t)LITENPU_DMA_PHYS_OFFSET_HI) << 32) | \
                                     (uint64_t)(uint32_t)LITENPU_DMA_PHYS_OFFSET_LO)
#  else
#    define LITENPU_DMA_BASE_OFFSET ((uint64_t)(uintptr_t)MAIN_RAM_BASE)
#  endif
#endif

#ifndef LITENPU_HAL_POLL_LIMIT
#define LITENPU_HAL_POLL_LIMIT 100000000UL
#endif

/* Multi-engine CSR window stride & fallback MMIO map for standalone freestanding builds */
#ifndef LITENPU_CSR_MMIO_BASE
#  ifdef CSR_LITENPU_BASE
#    define LITENPU_CSR_MMIO_BASE ((uintptr_t)CSR_LITENPU_BASE)
#  else
#    define LITENPU_CSR_MMIO_BASE ((uintptr_t)0xF0008000UL)
#  endif
#endif

#ifndef LITENPU_ENGINE_CSR_STRIDE
#define LITENPU_ENGINE_CSR_STRIDE ((uintptr_t)0x800UL)
#endif

/* Fallback register byte offsets inside a Tile Engine CSR bank (`0x00..0xD8`) */
#define LITENPU_REG_CAPS0_OFF              0x00u
#define LITENPU_REG_CAPS1_OFF              0x04u
#define LITENPU_REG_DTYPE_MASK_OFF         0x08u
#define LITENPU_REG_CTRL_OFF               0x0Cu
#define LITENPU_REG_STATUS_OFF             0x10u
#define LITENPU_REG_FLAGS_OFF              0x14u
#define LITENPU_REG_IN_BASE_OFF            0x18u
#define LITENPU_REG_WEIGHT_BASE_OFF        0x1Cu
#define LITENPU_REG_EPI_BASE_OFF           0x20u
#define LITENPU_REG_OUT_BASE_OFF           0x24u
#define LITENPU_REG_IN_ROW_STRIDE_OFF      0x28u
#define LITENPU_REG_OUT_ROW_STRIDE_OFF     0x2Cu
#define LITENPU_REG_K_LEN_OFF              0x30u
#define LITENPU_REG_QUANT_CFG_OFF          0x34u
#define LITENPU_REG_PERF_CYCLES_OFF        0x38u
#define LITENPU_REG_PERF_STALL_CYCLES_OFF  0x3Cu
#define LITENPU_REG_FEATURE_MASK_OFF       0x40u
#define LITENPU_REG_IN2_BASE_OFF           0x44u
#define LITENPU_REG_IN2_STRIDE_OFF         0x48u
#define LITENPU_REG_SPATIAL_CFG_OFF        0x4Cu
#define LITENPU_REG_WINDOW_CFG_OFF         0x50u
#define LITENPU_REG_PAD_ZP_CFG_OFF         0x54u
#define LITENPU_REG_TILE_COORD_OFF         0x58u
#define LITENPU_REG_ADDR_SPACE_CFG_OFF     0x5Cu
#define LITENPU_REG_BASE_REG0_LO_OFF       0x60u
#define LITENPU_REG_BASE_REG0_HI_OFF       0x64u
#define LITENPU_REG_DMA_TIMEOUT_CYCLES_OFF 0xA0u
#define LITENPU_REG_IRQ_STATUS_OFF         0xA4u
#define LITENPU_REG_IRQ_ENABLE_OFF         0xA8u
#define LITENPU_REG_TOPOLOGY_INFO_OFF      0xACu
#define LITENPU_REG_VRAM_BYTES_LO_OFF      0xB0u
#define LITENPU_REG_VRAM_BYTES_HI_OFF      0xB4u
#define LITENPU_REG_CMDQ_CTRL_OFF          0xB8u
#define LITENPU_REG_CMDQ_STATUS_OFF        0xBCu
#define LITENPU_REG_CMDQ_RING_BASE_LO_OFF  0xC0u
#define LITENPU_REG_CMDQ_RING_BASE_HI_OFF  0xC4u
#define LITENPU_REG_CMDQ_RING_ORDER_OFF    0xC8u
#define LITENPU_REG_CMDQ_WPTR_OFF          0xCCu
#define LITENPU_REG_CMDQ_RPTR_OFF          0xD0u
#define LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF 0xD4u
#define LITENPU_REG_CMDQ_ERR_IDX_OFF       0xD8u

static litenpu_hal_perf_t g_litex_perf;
static int32_t            g_cached_cmdq_depth = -1;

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
 * Uses LiteX auto-generated inline accessors (`litenpu_<reg>_read/write`) when present in
 * `<generated/csr.h>` for engine 0, and falls back cleanly to MMIO window addressing for
 * secondary cluster engines (`engine_id > 0`) or standalone `-ffreestanding` builds.
 */
#if defined(CSR_LITENPU_CAPS0_ADDR)
#define LITENPU_ENG0_READ(reg, off)       litenpu_##reg##_read()
#define LITENPU_ENG0_WRITE(reg, off, val) litenpu_##reg##_write(val)
#elif defined(CSR_LITENPU_ENGINE_CAPS0_ADDR)
#define LITENPU_ENG0_READ(reg, off)       litenpu_engine_##reg##_read()
#define LITENPU_ENG0_WRITE(reg, off, val) litenpu_engine_##reg##_write(val)
#else
#define LITENPU_ENG0_READ(reg, off)       mmio_read32(LITENPU_CSR_MMIO_BASE + (off))
#define LITENPU_ENG0_WRITE(reg, off, val) mmio_write32(LITENPU_CSR_MMIO_BASE + (off), (val))
#endif

#if defined(CSR_LITENPU_CMDQ_STATUS_ADDR)
#define LITENPU_HAS_HW_CMDQ 1
#define LITENPU_CMDQ_READ(reg, off)       litenpu_##reg##_read()
#define LITENPU_CMDQ_WRITE(reg, off, val) litenpu_##reg##_write(val)
#elif defined(CSR_LITENPU_ENGINE_CMDQ_STATUS_ADDR)
#define LITENPU_HAS_HW_CMDQ 1
#define LITENPU_CMDQ_READ(reg, off)       litenpu_engine_##reg##_read()
#define LITENPU_CMDQ_WRITE(reg, off, val) litenpu_engine_##reg##_write(val)
#elif !defined(LITENPU_HAS_GENERATED_CSR)
#define LITENPU_HAS_HW_CMDQ 1
#define LITENPU_CMDQ_READ(reg, off)       mmio_read32(LITENPU_CSR_MMIO_BASE + (off))
#define LITENPU_CMDQ_WRITE(reg, off, val) mmio_write32(LITENPU_CSR_MMIO_BASE + (off), (val))
#else
#define LITENPU_HAS_HW_CMDQ 0
#endif

#if defined(CSR_LITENPU_BASE_REG0_LO_ADDR) && defined(CSR_LITENPU_BASE_REG0_HI_ADDR)
#define LITENPU_ENG0_BASE_REG0_LO_ADDR CSR_LITENPU_BASE_REG0_LO_ADDR
#define LITENPU_ENG0_BASE_REG0_HI_ADDR CSR_LITENPU_BASE_REG0_HI_ADDR
#elif defined(CSR_LITENPU_ENGINE_BASE_REG0_LO_ADDR) && defined(CSR_LITENPU_ENGINE_BASE_REG0_HI_ADDR)
#define LITENPU_ENG0_BASE_REG0_LO_ADDR CSR_LITENPU_ENGINE_BASE_REG0_LO_ADDR
#define LITENPU_ENG0_BASE_REG0_HI_ADDR CSR_LITENPU_ENGINE_BASE_REG0_HI_ADDR
#endif

static uint8_t g_litex_num_engines = 0u;

static inline uint8_t hal_compiletime_num_engines(void)
{
#ifdef CSR_LITENPU7_BASE
    return 8u;
#elif defined(CSR_LITENPU6_BASE)
    return 7u;
#elif defined(CSR_LITENPU5_BASE)
    return 6u;
#elif defined(CSR_LITENPU4_BASE)
    return 5u;
#elif defined(CSR_LITENPU3_BASE)
    return 4u;
#elif defined(CSR_LITENPU2_BASE)
    return 3u;
#elif defined(CSR_LITENPU1_BASE)
    return 2u;
#elif defined(CSR_LITENPU_BASE)
    return 1u;
#else
    return 0u;
#endif
}

static inline uint8_t hal_num_engines(void)
{
    uint8_t n = g_litex_num_engines;
    if (n == 0u) {
        n = hal_compiletime_num_engines();
        if (n == 0u) {
            uint32_t caps1 = LITENPU_ENG0_READ(caps1, LITENPU_REG_CAPS1_OFF);
            n = (uint8_t)(caps1 & 0xFFu);
            if (n == 0u) {
                n = 1u;
            }
        }
        if (n > (uint8_t)LITENPU_MAX_ENGINES) {
            n = (uint8_t)LITENPU_MAX_ENGINES;
        }
        g_litex_num_engines = n;
    }
    return n;
}

static inline uintptr_t engine_csr_base(uint8_t engine_id)
{
    if (engine_id >= hal_num_engines()) {
        return (uintptr_t)0u;
    }
    switch (engine_id) {
#ifdef CSR_LITENPU_BASE
    case 0u:
        return (uintptr_t)CSR_LITENPU_BASE;
#endif
#ifdef CSR_LITENPU1_BASE
    case 1u:
        return (uintptr_t)CSR_LITENPU1_BASE;
#endif
#ifdef CSR_LITENPU2_BASE
    case 2u:
        return (uintptr_t)CSR_LITENPU2_BASE;
#endif
#ifdef CSR_LITENPU3_BASE
    case 3u:
        return (uintptr_t)CSR_LITENPU3_BASE;
#endif
#ifdef CSR_LITENPU4_BASE
    case 4u:
        return (uintptr_t)CSR_LITENPU4_BASE;
#endif
#ifdef CSR_LITENPU5_BASE
    case 5u:
        return (uintptr_t)CSR_LITENPU5_BASE;
#endif
#ifdef CSR_LITENPU6_BASE
    case 6u:
        return (uintptr_t)CSR_LITENPU6_BASE;
#endif
#ifdef CSR_LITENPU7_BASE
    case 7u:
        return (uintptr_t)CSR_LITENPU7_BASE;
#endif
    default:
        break;
    }
#ifdef CSR_LITENPU_BASE
    return (uintptr_t)0u;
#else
    return LITENPU_CSR_MMIO_BASE + ((uintptr_t)engine_id * LITENPU_ENGINE_CSR_STRIDE);
#endif
}

static inline uint32_t engine_csr_read(uint8_t engine_id, uint32_t reg_off)
{
    uintptr_t base = engine_csr_base(engine_id);
    return (base != (uintptr_t)0u) ? mmio_read32(base + reg_off) : 0u;
}

static inline void engine_csr_write(uint8_t engine_id, uint32_t reg_off, uint32_t val)
{
    uintptr_t base = engine_csr_base(engine_id);
    if (base != (uintptr_t)0u) {
        mmio_write32(base + reg_off, val);
    }
}

static inline int cpu_ptr_to_dma_loc(
    const void *ptr,
    uint8_t     default_space,
    uint32_t   *dma_off_out,
    uint8_t    *space_id_out)
{
    if (litenpu_is_onchip_ptr(ptr)) {
        *dma_off_out  = litenpu_onchip_off_from_ptr(ptr);
        *space_id_out = (uint8_t)LITENPU_SPACE_ONCHIP;
        return LITENPU_OK;
    }
    uint64_t raw = (uint64_t)(uintptr_t)ptr;
    uint64_t off = (uint64_t)LITENPU_DMA_BASE_OFFSET;
    if (off != 0ULL && raw < off) {
        return LITENPU_ERR_HAL_CFG;
    }
    if ((raw - off) > 0xFFFFFFFFULL) {
        return LITENPU_ERR_HAL_CFG;
    }
    *dma_off_out  = (uint32_t)(raw - off);
    *space_id_out = (uint8_t)(default_space & LITENPU_W15_SPACE_MASK);
    return LITENPU_OK;
}

int litenpu_hal_ptr_to_dma_loc(const void *ptr, uint32_t *dma_off_out, uint8_t *space_id_out)
{
    if (dma_off_out == NULL || space_id_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ptr == NULL) {
        *dma_off_out  = 0u;
        *space_id_out = (uint8_t)LITENPU_SPACE_RAW;
        return LITENPU_OK;
    }
    return cpu_ptr_to_dma_loc(ptr, (uint8_t)LITENPU_SPACE_RAW, dma_off_out, space_id_out);
}

int litenpu_hal_ptr_to_dma_addr(const void *ptr, uint32_t *dma_addr_out)
{
    if (dma_addr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ptr == NULL) {
        *dma_addr_out = 0u;
        return LITENPU_OK;
    }
    if (litenpu_is_onchip_ptr(ptr)) {
        /* ABI v3 abolishes `0x80000000` DMA bit; callers must use `litenpu_hal_ptr_to_dma_loc`. */
        return LITENPU_ERR_HAL_CFG;
    }
    uint8_t sp = 0u;
    return cpu_ptr_to_dma_loc(ptr, (uint8_t)LITENPU_SPACE_RAW, dma_addr_out, &sp);
}

/*
 * Bare-Metal RV32 Descriptor Scratch Placement:
 *   - Keep RV32 `.bss` strictly below `MAIN_RAM_BASE + 0x0003f000` so `crt0` `.bss` zeroing and
 *     runtime globals never touch `JobTable` (`+0x40000`) or `default_arena` (`+0x80000`).
 *   - On RV32 boards with `MAIN_RAM_SIZE >= 4 MiB` (`0x00400000`, e.g. 8 MiB SDRAM or 256 MiB DDR2),
 *     place the `128 KiB` CommandRing (`2,048` x 64B) + `4 x 128 KiB` Prebaked Segment Cache (`512 KiB`)
 *     in the dedicated top 1 MiB of `MAIN_RAM` (`MAIN_RAM_BASE + MAIN_RAM_SIZE - 0x00100000UL`),
 *     consuming zero `.bss` bytes and zero `crt0` boot-wipe cycles.
 *   - On tiny `< 4 MiB` BRAM/SRAM SoCs (or non-RISC-V RTL bridge builds), fall back to a compact
 *     `64`-descriptor (`4 KiB`) `.bss` ring with prebaking disabled unless a custom buffer is set.
 */
#define LITENPU_DRAM_SCRATCH_RESERVE_BYTES 0x00100000UL

#if defined(__riscv) && defined(MAIN_RAM_SIZE) && ((MAIN_RAM_SIZE + 0UL) >= 0x00400000UL)
#define LITENPU_USE_HIGH_DRAM_SCRATCH 1
#else
#define LITENPU_USE_HIGH_DRAM_SCRATCH 0
#define LITENPU_TINY_CMD_RING_CAP     64u
static litenpu_hw_tile_desc_t g_litex_tiny_cmd_ring[LITENPU_TINY_CMD_RING_CAP]
    __attribute__((aligned(64)));
#endif

void litenpu_hal_get_desc_scratch(
    litenpu_hw_tile_desc_t **default_ring_out,
    uint32_t                *ring_cap_out,
    litenpu_hw_tile_desc_t **bake_pools_out,
    uint32_t                *bake_slot_cap_out)
{
#if LITENPU_USE_HIGH_DRAM_SCRATCH
    uintptr_t base = ((uintptr_t)MAIN_RAM_BASE + (uintptr_t)MAIN_RAM_SIZE -
                      (uintptr_t)LITENPU_DRAM_SCRATCH_RESERVE_BYTES) &
                     ~((uintptr_t)LITENPU_ALIGN_BYTES - 1u);
    uintptr_t ring_bytes = (uintptr_t)LITENPU_CMD_RING_DEFAULT_CAP * sizeof(litenpu_hw_tile_desc_t);
    if (default_ring_out != NULL) {
        *default_ring_out = (litenpu_hw_tile_desc_t *)base;
    }
    if (ring_cap_out != NULL) {
        *ring_cap_out = LITENPU_CMD_RING_DEFAULT_CAP;
    }
    if (bake_pools_out != NULL) {
        *bake_pools_out = (litenpu_hw_tile_desc_t *)(base + ring_bytes);
    }
    if (bake_slot_cap_out != NULL) {
        *bake_slot_cap_out = LITENPU_CMD_RING_DEFAULT_CAP;
    }
#else
    if (default_ring_out != NULL) {
        *default_ring_out = g_litex_tiny_cmd_ring;
    }
    if (ring_cap_out != NULL) {
        *ring_cap_out = LITENPU_TINY_CMD_RING_CAP;
    }
    if (bake_pools_out != NULL) {
        *bake_pools_out = NULL;
    }
    if (bake_slot_cap_out != NULL) {
        *bake_slot_cap_out = 0u;
    }
#endif
}

int litenpu_hal_read_caps(litenpu_hw_caps_t *caps)
{
    if (caps == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t caps0        = LITENPU_ENG0_READ(caps0,        LITENPU_REG_CAPS0_OFF);
    uint32_t caps1        = LITENPU_ENG0_READ(caps1,        LITENPU_REG_CAPS1_OFF);
    uint32_t dtype_mask   = LITENPU_ENG0_READ(dtype_mask,   LITENPU_REG_DTYPE_MASK_OFF);
    uint32_t feature_mask = LITENPU_ENG0_READ(feature_mask, LITENPU_REG_FEATURE_MASK_OFF);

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
    uint8_t ct_n = hal_compiletime_num_engines();
    uint8_t n_e  = caps->num_engines;
    if (ct_n > 0u && n_e > ct_n) {
        n_e = ct_n;
    }
    if (n_e > (uint8_t)LITENPU_MAX_ENGINES) {
        n_e = (uint8_t)LITENPU_MAX_ENGINES;
    }
    g_litex_num_engines = n_e;
    caps->dtype_mask   = dtype_mask;
    caps->feature_mask = feature_mask;
#if LITENPU_HAS_HW_CMDQ
    uint32_t qst       = LITENPU_CMDQ_READ(cmdq_status, LITENPU_REG_CMDQ_STATUS_OFF);
    uint32_t onchip_kb = (qst >> LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT) & LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK;
    caps->onchip_arena_bytes = onchip_kb * 1024u;
#elif defined(LITENPU_ONCHIP_ARENA_BYTES)
    caps->onchip_arena_bytes = (uint32_t)(LITENPU_ONCHIP_ARENA_BYTES);
#else
    caps->onchip_arena_bytes = 0u;
#endif
    g_cached_cmdq_depth = -1;
    return LITENPU_OK;
}

int litenpu_hal_read_topology(litenpu_hw_topology_t *topo_out)
{
    if (topo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    uint32_t tword = LITENPU_ENG0_READ(topology_info, LITENPU_REG_TOPOLOGY_INFO_OFF);
    uint32_t vlo   = LITENPU_ENG0_READ(vram_bytes_lo, LITENPU_REG_VRAM_BYTES_LO_OFF);
    uint32_t vhi   = LITENPU_ENG0_READ(vram_bytes_hi, LITENPU_REG_VRAM_BYTES_HI_OFF);

    topo_out->mem_is_device_local = ((tword & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) != 0u) ? 1u : 0u;
    topo_out->phys_addr_bits      = (uint8_t)((tword >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
                                              LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK);
    topo_out->cmdq_fifo_depth     = (uint8_t)((tword >> LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) &
                                              LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK);
    topo_out->max_ring_order      = (uint8_t)((tword >> LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT) &
                                              LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK);
    topo_out->onchip_kb           = (tword >> LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT) &
                                    LITENPU_TOPOLOGY_ONCHIP_KB_MASK;
#if LITENPU_HAS_HW_CMDQ
    uint32_t qst = LITENPU_CMDQ_READ(cmdq_status, LITENPU_REG_CMDQ_STATUS_OFF);
    uint32_t qkb = (qst >> LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT) & LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK;
    if (qkb > topo_out->onchip_kb) {
        topo_out->onchip_kb = qkb;
    }
#endif
    topo_out->vram_bytes = ((uint64_t)vhi << 32) | (uint64_t)vlo;
    return LITENPU_OK;
}

int litenpu_hal_set_base_reg(uint8_t engine_id, uint8_t space_id, uint64_t base_addr)
{
    if (engine_id >= hal_num_engines() || space_id >= 7u) {
        return LITENPU_ERR_HAL_CFG;
    }
    uint32_t lo = (uint32_t)(base_addr & 0xFFFFFFFFULL);
    uint32_t hi = (uint32_t)((base_addr >> 32) & 0xFFFFFFFFULL);
#if defined(LITENPU_ENG0_BASE_REG0_LO_ADDR) && defined(LITENPU_ENG0_BASE_REG0_HI_ADDR)
    if (engine_id == 0u) {
        uintptr_t step = (uintptr_t)(LITENPU_ENG0_BASE_REG0_HI_ADDR - LITENPU_ENG0_BASE_REG0_LO_ADDR);
        uintptr_t base = (uintptr_t)LITENPU_ENG0_BASE_REG0_LO_ADDR + ((uintptr_t)space_id * 2u * step);
        mmio_write32(base,        lo);
        mmio_write32(base + step, hi);
        return LITENPU_OK;
    }
#endif
    uint32_t off_lo = LITENPU_REG_BASE_REG0_LO_OFF + ((uint32_t)space_id * 8u);
    engine_csr_write(engine_id, off_lo,      lo);
    engine_csr_write(engine_id, off_lo + 4u, hi);
    return LITENPU_OK;
}

uint64_t litenpu_hal_get_base_reg(uint8_t engine_id, uint8_t space_id)
{
    if (engine_id >= hal_num_engines() || space_id >= 8u) {
        return 0ULL;
    }
#if defined(LITENPU_ENG0_BASE_REG0_LO_ADDR) && defined(LITENPU_ENG0_BASE_REG0_HI_ADDR)
    if (engine_id == 0u) {
        uintptr_t step = (uintptr_t)(LITENPU_ENG0_BASE_REG0_HI_ADDR - LITENPU_ENG0_BASE_REG0_LO_ADDR);
        uintptr_t base = (uintptr_t)LITENPU_ENG0_BASE_REG0_LO_ADDR + ((uintptr_t)space_id * 2u * step);
        uint32_t  lo   = mmio_read32(base);
        uint32_t  hi   = mmio_read32(base + step);
        return ((uint64_t)hi << 32) | (uint64_t)lo;
    }
#endif
    uint32_t off_lo = LITENPU_REG_BASE_REG0_LO_OFF + ((uint32_t)space_id * 8u);
    uint32_t lo     = engine_csr_read(engine_id, off_lo);
    uint32_t hi     = engine_csr_read(engine_id, off_lo + 4u);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

uint32_t litenpu_hal_read_irq_status(uint8_t engine_id)
{
    if (engine_id >= hal_num_engines()) {
        return 0u;
    }
    if (engine_id == 0u) {
        return LITENPU_ENG0_READ(irq_status, LITENPU_REG_IRQ_STATUS_OFF);
    }
    return engine_csr_read(engine_id, LITENPU_REG_IRQ_STATUS_OFF);
}

void litenpu_hal_clear_irq_status(uint8_t engine_id, uint32_t w1c_mask)
{
    if (engine_id >= hal_num_engines()) {
        return;
    }
    if (engine_id == 0u) {
        LITENPU_ENG0_WRITE(irq_status, LITENPU_REG_IRQ_STATUS_OFF, w1c_mask);
    } else {
        engine_csr_write(engine_id, LITENPU_REG_IRQ_STATUS_OFF, w1c_mask);
    }
}

void litenpu_hal_set_irq_enable(uint8_t engine_id, uint32_t enable_mask)
{
    if (engine_id >= hal_num_engines()) {
        return;
    }
    if (engine_id == 0u) {
        LITENPU_ENG0_WRITE(irq_enable, LITENPU_REG_IRQ_ENABLE_OFF, enable_mask);
    } else {
        engine_csr_write(engine_id, LITENPU_REG_IRQ_ENABLE_OFF, enable_mask);
    }
}

uint32_t litenpu_hal_get_cmd_ring_depth(uint8_t engine_id)
{
#if LITENPU_HAS_HW_CMDQ
    if (engine_id >= hal_num_engines()) {
        return 0u;
    }
    if (engine_id == 0u) {
        if (g_cached_cmdq_depth < 0) {
            uint32_t st = LITENPU_CMDQ_READ(cmdq_status, LITENPU_REG_CMDQ_STATUS_OFF);
            g_cached_cmdq_depth = (int32_t)((st >> LITENPU_CMDQ_STATUS_DEPTH_SHIFT) & LITENPU_CMDQ_STATUS_DEPTH_MASK);
        }
        return (uint32_t)g_cached_cmdq_depth;
    }
    uint32_t st = engine_csr_read(engine_id, LITENPU_REG_CMDQ_STATUS_OFF);
    return (st >> LITENPU_CMDQ_STATUS_DEPTH_SHIFT) & LITENPU_CMDQ_STATUS_DEPTH_MASK;
#else
    (void)engine_id;
    return 0u;
#endif
}

int litenpu_hal_pack_hw_desc(
    uint8_t                    engine_id,
    const litenpu_tile_desc_t *desc,
    litenpu_hw_tile_desc_t    *hw_desc_out)
{
    if (desc == NULL || hw_desc_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    (void)engine_id;
    uint8_t op_mode    = desc->op_mode;
    uint8_t is_sp_red  = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV ||
                          op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL ||
                          op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL) ? 1u : 0u;
    uint8_t is_norm_op = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM ||
                          op_mode == (uint8_t)LITENPU_HW_OP_RMSNORM ||
                          op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) ? 1u : 0u;
    uint8_t reuse_lut  = (desc->reuse_lut != 0u) ? 1u : 0u;

    if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
        if (desc->in_base == NULL || desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (is_sp_red != 0u) {
        if (desc->in_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV && desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        uint8_t pool_bypass = (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL &&
                               ((desc->window_cfg & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u)) ? 1u : 0u;
        if (desc->accum_out != 0u && (desc->out_base == NULL || (pool_bypass == 0u && desc->epi_base == NULL))) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
               op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) {
        if (desc->in_base == NULL || desc->in2_base == NULL ||
            desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (reuse_lut == 0u && desc->lut_base == NULL && desc->epi_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_DMA_2D_OP) {
        uint8_t submode = (uint8_t)(desc->window_cfg & 0xFFu);
        if (desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (submode != (uint8_t)LITENPU_DMA_OP_FILL_CONST && desc->in_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (submode == (uint8_t)LITENPU_DMA_OP_GATHER_ROWS && desc->in2_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) {
        if (desc->in_base == NULL || desc->in2_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u &&
            desc->lut_base == NULL && desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (is_norm_op != 0u) {
        if (desc->in_base == NULL || desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    }

    uint32_t cfg_w15 = desc->addr_space_cfg;
    uint8_t  in_sp   = (uint8_t)((cfg_w15 >> LITENPU_W15_IN_SPACE_SHIFT)     & LITENPU_W15_SPACE_MASK);
    uint8_t  w_sp    = (uint8_t)((cfg_w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK);
    uint8_t  epi_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_EPI_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  out_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_OUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  in2_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_IN2_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  lut_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_LUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);

    uint32_t in_dma  = 0u;
    uint32_t w_dma   = 0u;
    uint32_t epi_dma = 0u;
    uint32_t out_dma = 0u;
    uint32_t in2_dma = 0u;
    uint32_t lut_dma = 0u;
    int      rc      = LITENPU_OK;

    if (desc->in_base != NULL) {
        rc = cpu_ptr_to_dma_loc(desc->in_base, in_sp, &in_dma, &in_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (desc->weight_base != NULL) {
        rc = cpu_ptr_to_dma_loc(desc->weight_base, w_sp, &w_dma, &w_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (desc->epi_base != NULL) {
        rc = cpu_ptr_to_dma_loc(desc->epi_base, epi_sp, &epi_dma, &epi_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (desc->out_base != NULL) {
        rc = cpu_ptr_to_dma_loc(desc->out_base, out_sp, &out_dma, &out_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    if (desc->in2_base != NULL) {
        rc = cpu_ptr_to_dma_loc(desc->in2_base, in2_sp, &in2_dma, &in2_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    } else if (desc->spatial_im2col != 0u || is_sp_red != 0u) {
        in2_dma = desc->in2_raw_u32;
        in2_sp  = 0u;
    }
    const void *eff_lut_ptr = (desc->lut_base != NULL)
        ? desc->lut_base
        : ((op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) ? desc->epi_base : NULL);
    if (eff_lut_ptr != NULL) {
        rc = cpu_ptr_to_dma_loc(eff_lut_ptr, lut_sp, &lut_dma, &lut_sp);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }

    uint32_t in2_stride_csr = desc->in2_stride;
    if (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) {
        if (desc->fused_lut != 0u && eff_lut_ptr != NULL) {
            w_dma = lut_dma;
            w_sp  = lut_sp;
        }
        lut_sp = 0u;
    } else if ((op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) ||
               ((op_mode == (uint8_t)LITENPU_HW_OP_GEMM || is_sp_red != 0u || is_norm_op != 0u) &&
                desc->fused_lut != 0u)) {
        in2_stride_csr = lut_dma;
    } else {
        lut_sp = 0u;
    }

    hw_desc_out->flags =
        ((desc->accum_init     != 0u) ? LITENPU_FLAG_ACCUM_INIT     : 0u) |
        ((desc->accum_out      != 0u) ? LITENPU_FLAG_ACCUM_OUT      : 0u) |
        ((desc->per_channel    != 0u) ? LITENPU_FLAG_PER_CHANNEL    : 0u) |
        (((uint32_t)op_mode           & 0x1Fu) << 3)  |
        (((uint32_t)desc->in_dtype    & 0x0Fu) << 8)  |
        (((uint32_t)desc->w_dtype     & 0x0Fu) << 12) |
        (((uint32_t)desc->m_valid     & 0xFFu) << 16) |
        (((uint32_t)desc->out_dtype   & 0x0Fu) << 24) |
        ((desc->fused_lut      != 0u) ? LITENPU_FLAG_FUSED_LUT      : 0u) |
        ((desc->asym_w_zp      != 0u) ? LITENPU_FLAG_ASYM_W_ZP      : 0u) |
        ((desc->modifier_flag  != 0u) ? LITENPU_FLAG_MODIFIER       : 0u) |
        ((desc->spatial_im2col != 0u) ? LITENPU_FLAG_SPATIAL_IM2COL : 0u);

    hw_desc_out->in_base        = in_dma;
    hw_desc_out->weight_base    = w_dma;
    hw_desc_out->epi_base       = epi_dma;
    hw_desc_out->out_base       = out_dma;
    hw_desc_out->in_row_stride  = desc->in_row_stride;
    hw_desc_out->out_row_stride = desc->out_row_stride;
    hw_desc_out->k_len          = desc->k_len;
    hw_desc_out->quant_cfg      =
        ((uint32_t)(uint8_t)desc->out_zp) |
        (((uint32_t)(uint8_t)desc->clamp_min) << 8) |
        (((uint32_t)(uint8_t)desc->clamp_max) << 16) |
        ((desc->reuse_epi       != 0u) ? LITENPU_QUANT_REUSE_EPI       : 0u) |
        ((desc->sp_cache_reset  != 0u) ? LITENPU_QUANT_SP_CACHE_RESET  : 0u) |
        ((desc->tile_blocked_in != 0u) ? LITENPU_QUANT_TILE_BLOCKED_IN : 0u) |
        ((reuse_lut             != 0u) ? LITENPU_QUANT_REUSE_LUT       : 0u) |
        (((uint32_t)(desc->win_hi4 & 0x0Fu)) << 28);
    hw_desc_out->in2_base       = in2_dma;
    hw_desc_out->in2_stride     = in2_stride_csr;
    hw_desc_out->spatial_cfg    = desc->spatial_cfg;
    hw_desc_out->window_cfg     = desc->window_cfg;
    hw_desc_out->pad_zp_cfg     = desc->pad_zp_cfg;
    hw_desc_out->tile_coord     = desc->tile_coord;
    hw_desc_out->addr_space_cfg = litenpu_pack_addr_space_cfg(
        in_sp, w_sp, epi_sp, out_sp, in2_sp, lut_sp,
        ((cfg_w15 & LITENPU_W15_IRQ_FENCE) != 0u) ? 1u : 0u,
        (uint8_t)((cfg_w15 >> LITENPU_W15_OP_SPACE_ID_SHIFT) & LITENPU_W15_SPACE_MASK),
        (uint8_t)((cfg_w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK)
    );
    return LITENPU_OK;
}

int litenpu_hal_run_tile(
    uint8_t engine_id,
    const litenpu_tile_desc_t *desc,
    uint32_t *cycles_out,
    uint32_t *stall_cycles_out)
{
    if (engine_id >= hal_num_engines()) {
        return LITENPU_ERR_HAL_CFG;
    }
    litenpu_hw_tile_desc_t hwd;
    int rc = litenpu_hal_pack_hw_desc(engine_id, desc, &hwd);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (engine_id == 0u) {
        LITENPU_ENG0_WRITE(flags,          LITENPU_REG_FLAGS_OFF,          hwd.flags);
        LITENPU_ENG0_WRITE(in_base,        LITENPU_REG_IN_BASE_OFF,        hwd.in_base);
        LITENPU_ENG0_WRITE(weight_base,    LITENPU_REG_WEIGHT_BASE_OFF,    hwd.weight_base);
        LITENPU_ENG0_WRITE(epi_base,       LITENPU_REG_EPI_BASE_OFF,       hwd.epi_base);
        LITENPU_ENG0_WRITE(out_base,       LITENPU_REG_OUT_BASE_OFF,       hwd.out_base);
        LITENPU_ENG0_WRITE(in_row_stride,  LITENPU_REG_IN_ROW_STRIDE_OFF,  hwd.in_row_stride);
        LITENPU_ENG0_WRITE(out_row_stride, LITENPU_REG_OUT_ROW_STRIDE_OFF, hwd.out_row_stride);
        LITENPU_ENG0_WRITE(k_len,          LITENPU_REG_K_LEN_OFF,          hwd.k_len);
        LITENPU_ENG0_WRITE(quant_cfg,      LITENPU_REG_QUANT_CFG_OFF,      hwd.quant_cfg);
        LITENPU_ENG0_WRITE(in2_base,       LITENPU_REG_IN2_BASE_OFF,       hwd.in2_base);
        LITENPU_ENG0_WRITE(in2_stride,     LITENPU_REG_IN2_STRIDE_OFF,     hwd.in2_stride);
        LITENPU_ENG0_WRITE(spatial_cfg,    LITENPU_REG_SPATIAL_CFG_OFF,    hwd.spatial_cfg);
        LITENPU_ENG0_WRITE(window_cfg,     LITENPU_REG_WINDOW_CFG_OFF,     hwd.window_cfg);
        LITENPU_ENG0_WRITE(pad_zp_cfg,     LITENPU_REG_PAD_ZP_CFG_OFF,     hwd.pad_zp_cfg);
        LITENPU_ENG0_WRITE(tile_coord,     LITENPU_REG_TILE_COORD_OFF,     hwd.tile_coord);
        LITENPU_ENG0_WRITE(addr_space_cfg, LITENPU_REG_ADDR_SPACE_CFG_OFF, hwd.addr_space_cfg);
        LITENPU_ENG0_WRITE(ctrl,           LITENPU_REG_CTRL_OFF,           LITENPU_CTRL_START);
    } else {
        engine_csr_write(engine_id, LITENPU_REG_FLAGS_OFF,          hwd.flags);
        engine_csr_write(engine_id, LITENPU_REG_IN_BASE_OFF,        hwd.in_base);
        engine_csr_write(engine_id, LITENPU_REG_WEIGHT_BASE_OFF,    hwd.weight_base);
        engine_csr_write(engine_id, LITENPU_REG_EPI_BASE_OFF,       hwd.epi_base);
        engine_csr_write(engine_id, LITENPU_REG_OUT_BASE_OFF,       hwd.out_base);
        engine_csr_write(engine_id, LITENPU_REG_IN_ROW_STRIDE_OFF,  hwd.in_row_stride);
        engine_csr_write(engine_id, LITENPU_REG_OUT_ROW_STRIDE_OFF, hwd.out_row_stride);
        engine_csr_write(engine_id, LITENPU_REG_K_LEN_OFF,          hwd.k_len);
        engine_csr_write(engine_id, LITENPU_REG_QUANT_CFG_OFF,      hwd.quant_cfg);
        engine_csr_write(engine_id, LITENPU_REG_IN2_BASE_OFF,       hwd.in2_base);
        engine_csr_write(engine_id, LITENPU_REG_IN2_STRIDE_OFF,     hwd.in2_stride);
        engine_csr_write(engine_id, LITENPU_REG_SPATIAL_CFG_OFF,    hwd.spatial_cfg);
        engine_csr_write(engine_id, LITENPU_REG_WINDOW_CFG_OFF,     hwd.window_cfg);
        engine_csr_write(engine_id, LITENPU_REG_PAD_ZP_CFG_OFF,     hwd.pad_zp_cfg);
        engine_csr_write(engine_id, LITENPU_REG_TILE_COORD_OFF,     hwd.tile_coord);
        engine_csr_write(engine_id, LITENPU_REG_ADDR_SPACE_CFG_OFF, hwd.addr_space_cfg);
        engine_csr_write(engine_id, LITENPU_REG_CTRL_OFF,           LITENPU_CTRL_START);
    }

    uint32_t status = 0u;
    uint32_t polls  = 0u;
    for (;;) {
        status = (engine_id == 0u)
            ? LITENPU_ENG0_READ(status, LITENPU_REG_STATUS_OFF)
            : engine_csr_read(engine_id, LITENPU_REG_STATUS_OFF);

        if ((status & LITENPU_STATUS_CFG_ERR) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if ((status & LITENPU_STATUS_DMA_TIMEOUT) != 0u) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
        if ((status & LITENPU_STATUS_DMA_ERR) != 0u) {
            return LITENPU_ERR_HAL_DMA;
        }
        if ((status & LITENPU_STATUS_DONE) != 0u) {
            break;
        }
        if (++polls >= (uint32_t)LITENPU_HAL_POLL_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }

    uint32_t cyc = (engine_id == 0u)
        ? LITENPU_ENG0_READ(perf_cycles, LITENPU_REG_PERF_CYCLES_OFF)
        : engine_csr_read(engine_id, LITENPU_REG_PERF_CYCLES_OFF);
    uint32_t stalls = (engine_id == 0u)
        ? LITENPU_ENG0_READ(perf_stall_cycles, LITENPU_REG_PERF_STALL_CYCLES_OFF)
        : engine_csr_read(engine_id, LITENPU_REG_PERF_STALL_CYCLES_OFF);

    g_litex_perf.hw_cycles += cyc;
    g_litex_perf.hw_stall_cycles += stalls;
    g_litex_perf.tile_dispatches += 1u;

    if (cycles_out != NULL) {
        *cycles_out = cyc;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = stalls;
    }
    return LITENPU_OK;
}

#if LITENPU_HAS_HW_CMDQ
static inline uint32_t cmdq_read_reg(uint8_t engine_id, uint32_t off)
{
    if (engine_id == 0u) {
        switch (off) {
        case LITENPU_REG_CMDQ_STATUS_OFF:        return LITENPU_CMDQ_READ(cmdq_status,        off);
        case LITENPU_REG_CMDQ_RING_BASE_LO_OFF:  return LITENPU_CMDQ_READ(cmdq_ring_base_lo,  off);
        case LITENPU_REG_CMDQ_RING_BASE_HI_OFF:  return LITENPU_CMDQ_READ(cmdq_ring_base_hi,  off);
        case LITENPU_REG_CMDQ_RING_ORDER_OFF:    return LITENPU_CMDQ_READ(cmdq_ring_order,    off);
        case LITENPU_REG_CMDQ_WPTR_OFF:          return LITENPU_CMDQ_READ(cmdq_wptr,          off);
        case LITENPU_REG_CMDQ_RPTR_OFF:          return LITENPU_CMDQ_READ(cmdq_rptr,          off);
        case LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF: return LITENPU_CMDQ_READ(cmdq_completed_seq, off);
        case LITENPU_REG_CMDQ_ERR_IDX_OFF:       return LITENPU_CMDQ_READ(cmdq_err_idx,       off);
        default:                                 return engine_csr_read(0u, off);
        }
    }
    return engine_csr_read(engine_id, off);
}

static inline void cmdq_write_reg(uint8_t engine_id, uint32_t off, uint32_t val)
{
    if (engine_id == 0u) {
        switch (off) {
        case LITENPU_REG_CMDQ_CTRL_OFF:         LITENPU_CMDQ_WRITE(cmdq_ctrl,         off, val); return;
        case LITENPU_REG_CMDQ_RING_BASE_LO_OFF: LITENPU_CMDQ_WRITE(cmdq_ring_base_lo, off, val); return;
        case LITENPU_REG_CMDQ_RING_BASE_HI_OFF: LITENPU_CMDQ_WRITE(cmdq_ring_base_hi, off, val); return;
        case LITENPU_REG_CMDQ_RING_ORDER_OFF:   LITENPU_CMDQ_WRITE(cmdq_ring_order,   off, val); return;
        case LITENPU_REG_CMDQ_WPTR_OFF:         LITENPU_CMDQ_WRITE(cmdq_wptr,         off, val); return;
        default:                                engine_csr_write(0u, off, val);                  return;
        }
    }
    engine_csr_write(engine_id, off, val);
}
#endif

int litenpu_hal_cmdq_reset(uint8_t engine_id)
{
#if LITENPU_HAS_HW_CMDQ
    if (engine_id >= hal_num_engines()) {
        return LITENPU_ERR_HAL_CFG;
    }
    cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_CTRL_OFF, LITENPU_CMDQ_CTRL_ABORT);
    uint32_t polls = 0u;
    while ((cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_STATUS_OFF) & LITENPU_CMDQ_STATUS_BUSY) != 0u) {
        if (++polls >= (uint32_t)LITENPU_HAL_POLL_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }
    litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
    return LITENPU_OK;
#else
    (void)engine_id;
    return LITENPU_ERR_UNSUPPORTED_OP;
#endif
}

int litenpu_hal_cmdq_configure_ring(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *ring_base,
    uint8_t                       ring_order)
{
    if (engine_id >= hal_num_engines()) {
        return LITENPU_ERR_HAL_CFG;
    }
    if (ring_base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((uintptr_t)ring_base & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (ring_order < LITENPU_CMDQ_MIN_RING_ORDER || ring_order > LITENPU_CMDQ_MAX_RING_ORDER) {
        return LITENPU_ERR_HAL_CFG;
    }
#if LITENPU_HAS_HW_CMDQ
    uint32_t ring_dma = 0u;
    uint8_t  ring_sp  = 0u;
    int rc = cpu_ptr_to_dma_loc(ring_base, (uint8_t)LITENPU_SPACE_RAW, &ring_dma, &ring_sp);
    if (rc != LITENPU_OK || ring_sp == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_HAL_CFG;
    }
    rc = litenpu_hal_cmdq_reset(engine_id);
    if (rc != LITENPU_OK) {
        return rc;
    }
    cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_BASE_LO_OFF, ring_dma);
    cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_BASE_HI_OFF, 0u);
    cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_ORDER_OFF,   (uint32_t)ring_order);
    return LITENPU_OK;
#else
    (void)engine_id;
    return LITENPU_ERR_UNSUPPORTED_OP;
#endif
}

int litenpu_hal_submit_cmd_ring(
    uint8_t   engine_id,
    uint32_t  new_wptr,
    uint32_t  target_fence_seq,
    int       wait_completion,
    uint32_t *rptr_out,
    uint32_t *completed_seq_out,
    uint32_t *err_idx_out)
{
#if LITENPU_HAS_HW_CMDQ
    if (engine_id >= hal_num_engines()) {
        return LITENPU_ERR_HAL_CFG;
    }
    cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_WPTR_OFF, new_wptr);
    if (wait_completion == 0) {
        if (rptr_out != NULL) {
            *rptr_out = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_RPTR_OFF);
        }
        if (completed_seq_out != NULL) {
            *completed_seq_out = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF);
        }
        if (err_idx_out != NULL) {
            *err_idx_out = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_ERR_IDX_OFF);
        }
        return LITENPU_OK;
    }

    uint32_t status = 0u;
    uint32_t rptr   = 0u;
    uint32_t seq    = 0u;
    uint32_t polls  = 0u;
    for (;;) {
        status = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_STATUS_OFF);
        rptr   = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_RPTR_OFF);
        seq    = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF);

        if ((status & LITENPU_CMDQ_STATUS_ERR) != 0u &&
            (status & LITENPU_CMDQ_STATUS_BUSY) == 0u) {
            break;
        }
        int seq_ok  = (target_fence_seq == 0u) || ((int32_t)(seq - target_fence_seq) >= 0);
        int rptr_ok = (rptr == new_wptr) && ((status & LITENPU_CMDQ_STATUS_BUSY) == 0u);
        if (seq_ok && (target_fence_seq != 0u || rptr_ok)) {
            if (target_fence_seq != 0u) {
                litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE);
            }
            break;
        }
        if (++polls >= (uint32_t)LITENPU_HAL_POLL_LIMIT) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
    }

    if (rptr_out != NULL) {
        *rptr_out = rptr;
    }
    if (completed_seq_out != NULL) {
        *completed_seq_out = seq;
    }
    if (err_idx_out != NULL) {
        *err_idx_out = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_ERR_IDX_OFF);
    }

    if ((status & LITENPU_CMDQ_STATUS_ERR) != 0u) {
        litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_ERR_HALT | LITENPU_IRQ_FENCE_DONE);
        if ((status & LITENPU_CMDQ_STATUS_DMA_TIMEOUT) != 0u) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
        if ((status & LITENPU_CMDQ_STATUS_DMA_ERR) != 0u) {
            return LITENPU_ERR_HAL_DMA;
        }
        return LITENPU_ERR_HAL_CFG;
    }
    return LITENPU_OK;
#else
    (void)engine_id;
    (void)new_wptr;
    (void)target_fence_seq;
    (void)wait_completion;
    (void)rptr_out;
    (void)completed_seq_out;
    (void)err_idx_out;
    return LITENPU_ERR_UNSUPPORTED_OP;
#endif
}

int litenpu_hal_submit_desc_batch_ex(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count,
    int                           flush_descs,
    uint32_t                     *completed_out,
    uint32_t                     *err_idx_out,
    uint32_t                     *cycles_out,
    uint32_t                     *stall_cycles_out)
{
    if (completed_out != NULL) {
        *completed_out = 0u;
    }
    if (err_idx_out != NULL) {
        *err_idx_out = 0u;
    }
    if (cycles_out != NULL) {
        *cycles_out = 0u;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 0u;
    }
    if (descs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (engine_id >= hal_num_engines()) {
        return LITENPU_ERR_HAL_CFG;
    }
    if (((uintptr_t)descs & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (count == 0u) {
        return LITENPU_ERR_HAL_CFG;
    }

#if LITENPU_HAS_HW_CMDQ
    uint32_t desc_dma = 0u;
    uint8_t  desc_sp  = 0u;
    int rc = cpu_ptr_to_dma_loc(descs, (uint8_t)LITENPU_SPACE_RAW, &desc_dma, &desc_sp);
    if (rc != LITENPU_OK || desc_sp == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_HAL_CFG;
    }

    if (flush_descs != 0) {
        litenpu_hal_sync_for_device(descs, count * (uint32_t)sizeof(litenpu_hw_tile_desc_t));
    }

    const uint32_t max_ring_sz = 1u << LITENPU_CMDQ_MAX_RING_ORDER; /* 65536 */
    const uint32_t ring_mask   = max_ring_sz - 1u;
    uint32_t       tot_done    = 0u;
    uint32_t       tot_cyc     = 0u;
    uint32_t       tot_stalls  = 0u;
    uint32_t       rem         = count;
    uint32_t       off_descs   = 0u;

    while (rem > 0u) {
        uint32_t chunk_cnt = (rem > max_ring_sz) ? max_ring_sz : rem;
        uint64_t chunk_dma = (uint64_t)desc_dma + ((uint64_t)off_descs * (uint64_t)LITENPU_HW_DESC_BYTES);

        uint32_t pre_st = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_STATUS_OFF);
        if ((pre_st & (LITENPU_CMDQ_STATUS_ERR | LITENPU_CMDQ_STATUS_BUSY)) != 0u) {
            int rrc = litenpu_hal_cmdq_reset(engine_id);
            if (rrc != LITENPU_OK) {
                return rrc;
            }
        }

        uint32_t cur_rptr = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_RPTR_OFF);
        uint32_t cur_slot = cur_rptr & ring_mask;
        uint64_t slot_off = (uint64_t)cur_slot * (uint64_t)LITENPU_HW_DESC_BYTES;

        /* Avoid `CMDQ_CTRL_ABORT` whenever `chunk_dma >= slot_off` and chunk doesn't wrap `ring_mask`
         * so resident `EpilogueParamBuffer`, `LutTableBuffer`, and `Spatial2DUnit` caches stay warm! */
        if (chunk_dma < slot_off || (cur_slot + chunk_cnt) > max_ring_sz) {
            int rrc = litenpu_hal_cmdq_reset(engine_id);
            if (rrc != LITENPU_OK) {
                return rrc;
            }
            cur_rptr = 0u;
            slot_off = 0ULL;
        }

        uint64_t adj_base    = chunk_dma - slot_off;
        uint32_t prev_seq    = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF);
        uint32_t fence_descs = 0u;
        for (uint32_t i = 0u; i < chunk_cnt; ++i) {
            if ((descs[off_descs + i].addr_space_cfg & LITENPU_W15_IRQ_FENCE) != 0u) {
                fence_descs += 1u;
            }
        }
        uint32_t target_seq  = (fence_descs > 0u) ? (prev_seq + fence_descs) : 0u;
        uint32_t target_wptr = cur_rptr + chunk_cnt;

        litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
        cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_BASE_LO_OFF, (uint32_t)(adj_base & 0xFFFFFFFFULL));
        cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_BASE_HI_OFF, (uint32_t)((adj_base >> 32) & 0xFFFFFFFFULL));
        cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_RING_ORDER_OFF,   LITENPU_CMDQ_MAX_RING_ORDER);
        cmdq_write_reg(engine_id, LITENPU_REG_CMDQ_WPTR_OFF,         target_wptr);

        uint32_t status = 0u;
        uint32_t polls  = 0u;
        for (;;) {
            status = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_STATUS_OFF);
            if ((status & LITENPU_CMDQ_STATUS_ERR) != 0u &&
                (status & LITENPU_CMDQ_STATUS_BUSY) == 0u) {
                break;
            }
            uint32_t now_rptr = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_RPTR_OFF);
            if (now_rptr == target_wptr && (status & LITENPU_CMDQ_STATUS_BUSY) == 0u) {
                if (fence_descs > 0u) {
                    uint32_t now_seq = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_COMPLETED_SEQ_OFF);
                    if ((int32_t)(now_seq - target_seq) < 0) {
                        if (++polls >= (uint32_t)LITENPU_HAL_POLL_LIMIT) {
                            return LITENPU_ERR_HAL_TIMEOUT;
                        }
                        continue;
                    }
                    litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE);
                }
                break;
            }
            if (++polls >= (uint32_t)LITENPU_HAL_POLL_LIMIT) {
                return LITENPU_ERR_HAL_TIMEOUT;
            }
        }

        uint32_t end_rptr = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_RPTR_OFF);
        uint32_t end_eidx = cmdq_read_reg(engine_id, LITENPU_REG_CMDQ_ERR_IDX_OFF);
        uint32_t cyc      = (engine_id == 0u)
            ? LITENPU_ENG0_READ(perf_cycles, LITENPU_REG_PERF_CYCLES_OFF)
            : engine_csr_read(engine_id, LITENPU_REG_PERF_CYCLES_OFF);
        uint32_t stalls   = (engine_id == 0u)
            ? LITENPU_ENG0_READ(perf_stall_cycles, LITENPU_REG_PERF_STALL_CYCLES_OFF)
            : engine_csr_read(engine_id, LITENPU_REG_PERF_STALL_CYCLES_OFF);

        uint32_t done_cnt = end_rptr - cur_rptr;
        tot_done   += done_cnt;
        tot_cyc    += cyc;
        tot_stalls += stalls;

        g_litex_perf.hw_cycles       += cyc;
        g_litex_perf.hw_stall_cycles += stalls;
        g_litex_perf.tile_dispatches += done_cnt;

        if ((status & LITENPU_CMDQ_STATUS_ERR) != 0u) {
            uint32_t rel_eidx = off_descs + (end_eidx - cur_rptr);
            if (completed_out != NULL) {
                *completed_out = tot_done;
            }
            if (err_idx_out != NULL) {
                *err_idx_out = rel_eidx;
            }
            if (cycles_out != NULL) {
                *cycles_out = tot_cyc;
            }
            if (stall_cycles_out != NULL) {
                *stall_cycles_out = tot_stalls;
            }
            (void)litenpu_hal_cmdq_reset(engine_id);
            if ((status & LITENPU_CMDQ_STATUS_DMA_TIMEOUT) != 0u) {
                return LITENPU_ERR_HAL_TIMEOUT;
            }
            if ((status & LITENPU_CMDQ_STATUS_DMA_ERR) != 0u) {
                return LITENPU_ERR_HAL_DMA;
            }
            return LITENPU_ERR_HAL_CFG;
        }

        off_descs += chunk_cnt;
        rem       -= chunk_cnt;
    }

    if (completed_out != NULL) {
        *completed_out = tot_done;
    }
    if (cycles_out != NULL) {
        *cycles_out = tot_cyc;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = tot_stalls;
    }
    return LITENPU_OK;
#else
    (void)engine_id;
    (void)flush_descs;
    return LITENPU_ERR_UNSUPPORTED_OP;
#endif
}

int litenpu_hal_submit_desc_batch(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count,
    uint32_t                     *completed_out,
    uint32_t                     *err_idx_out,
    uint32_t                     *cycles_out,
    uint32_t                     *stall_cycles_out)
{
    return litenpu_hal_submit_desc_batch_ex(
        engine_id, descs, count, 1,
        completed_out, err_idx_out, cycles_out, stall_cycles_out
    );
}

#if defined(LITENPU_HAS_GENERATED_CSR) && defined(CONFIG_L2_SIZE) && defined(LITENPU_ENABLE_RANGE_L2_FLUSH)
/*
 * Opt-in range eviction for LiteX's 1-way direct-mapped Wishbone L2 cache (`wishbone.Cache`).
 * Assumes a 1-way direct-mapped `wishbone.Cache` and is disabled by default in favor of the
 * official LiteX `flush_l2_cache()` API unless `-DLITENPU_ENABLE_RANGE_L2_FLUSH` is defined.
 */
#  if defined(LITENPU_DMA_NATIVE) && defined(LITENPU_DMA_BUS_WIDTH) && ((LITENPU_DMA_BUS_WIDTH / 8) >= 4)
#    define LITENPU_L2_LINE_BYTES ((uintptr_t)(LITENPU_DMA_BUS_WIDTH / 8))
#  else
#    define LITENPU_L2_LINE_BYTES ((uintptr_t)4u)
#  endif

static void litenpu_sync_l2_range(const void *addr, uint32_t bytes)
{
    uintptr_t l2_sz    = (uintptr_t)CONFIG_L2_SIZE;
    uintptr_t ram_base = (uintptr_t)MAIN_RAM_BASE;
    uintptr_t line_sz  = LITENPU_L2_LINE_BYTES;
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

void litenpu_hal_sync_for_device(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
#ifdef LITENPU_HAS_GENERATED_CSR
    flush_cpu_dcache();
#  ifdef CONFIG_L2_SIZE
#    ifdef LITENPU_ENABLE_RANGE_L2_FLUSH
    litenpu_sync_l2_range(addr, bytes);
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

void litenpu_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
#ifdef LITENPU_HAS_GENERATED_CSR
#  ifdef CONFIG_L2_SIZE
#    ifdef LITENPU_ENABLE_RANGE_L2_FLUSH
    flush_cpu_dcache();
    litenpu_sync_l2_range(addr, bytes);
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

void litenpu_hal_get_perf(litenpu_hal_perf_t *perf_out)
{
    if (perf_out != NULL) {
        *perf_out = g_litex_perf;
    }
}

void litenpu_hal_reset_perf(void)
{
    g_litex_perf.hw_cycles       = 0u;
    g_litex_perf.hw_stall_cycles = 0u;
    g_litex_perf.tile_dispatches = 0u;
    g_litex_perf.cache_flushes   = 0u;
}

static volatile int32_t   g_litex_sched_pending    = 0;
static volatile uintptr_t g_litex_sched_table_base = 0u;
static volatile uint32_t  g_litex_sched_status     = 0u;

int32_t litenpu_hal_sched_get_pending(void)
{
    int32_t val = g_litex_sched_pending;
    return (val < 0) ? 0 : val;
}

void litenpu_hal_sched_set_pending(int32_t count)
{
    int32_t clamped = (count < 0) ? 0 : count;
    g_litex_sched_pending = clamped;
#if defined(CSR_CTRL_SCRATCH_ADDR)
    ctrl_scratch_write((uint32_t)clamped);
#endif
}

int32_t litenpu_hal_sched_add_pending(int32_t delta)
{
    int64_t next = (int64_t)g_litex_sched_pending + (int64_t)delta;
    if (next < 0) {
        next = 0;
    }
    if (next > 0x7FFFFFFF) {
        next = 0x7FFFFFFF;
    }
    g_litex_sched_pending = (int32_t)next;
#if defined(CSR_CTRL_SCRATCH_ADDR)
    ctrl_scratch_write((uint32_t)g_litex_sched_pending);
#endif
    return g_litex_sched_pending;
}

uintptr_t litenpu_hal_sched_get_table_base(void)
{
    return g_litex_sched_table_base;
}

void litenpu_hal_sched_set_table_base(uintptr_t addr)
{
    g_litex_sched_table_base = addr;
}

uint32_t litenpu_hal_sched_get_status(void)
{
    return g_litex_sched_status;
}

void litenpu_hal_sched_set_status(uint32_t status_word)
{
    g_litex_sched_status = status_word;
}

uint32_t litenpu_hal_read_cycles32(void)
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
