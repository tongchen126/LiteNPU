/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Single-source Freestanding C99 hardware CSR offsets (`0x00..0xF8`), bitfields,
 * `HWTileDesc` (`litenpu_hw_tile_desc_t`, 64B), `AddrSpaceID` (`0..7`), and
 * `CommandRing v2` pseudo-opcode helpers matching `common.py`, `core/csr_defs.py`,
 * and `soc/integration.py` 1:1.
 *
 * Model package ABI/IO/layer/epilogue schema lives in `litenpu_package.h` and is
 * included here so existing includes of `litenpu_hw_regs.h` stay self-contained.
 * `HWTileDesc` field/bitfield constants and inline accessors come from the generated
 * descriptor contract header `litenpu_hw_desc_contract_gen.h`; the legacy
 * `LITENPU_*` macros below are thin compatibility aliases over `LP_HWD_*`.
 */

#ifndef LITENPU_DRV_HW_REGS_H
#define LITENPU_DRV_HW_REGS_H

#include "litenpu_types.h"
#if defined(__KERNEL__)
#ifndef UINT32_MAX
#define UINT32_MAX 0xFFFFFFFFU
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 0xFFFFFFFFFFFFFFFFULL
#endif
#endif
#include "litenpu_hw_desc_contract_gen.h"
#include "litenpu_plan_contract_gen.h"
#include "litenpu_capability_gen.h"
#include "litenpu_package.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#ifndef LITENPU_STATIC_ASSERT
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif
#endif

/* Hardware ABI & Geometry Constants (`litenpu_capability_gen.h`) ------------------------------- */

/* Generated descriptor contract is included via `litenpu_hw_desc_contract_gen.h`; generated
 * capability/geometry constants via `litenpu_capability_gen.h`. */

/* Shared Driver / HAL Return & Error Codes ----------------------------------------------------- */

#ifndef LITENPU_OK
#define LITENPU_OK                      0
#define LITENPU_ERR_NULL_PTR           (-1)
#define LITENPU_ERR_ALIGNMENT          (-2)
#define LITENPU_ERR_BAD_MAGIC          (-3)
#define LITENPU_ERR_BAD_ABI            (-4)
#define LITENPU_ERR_PKG_TRUNCATED      (-5)
#define LITENPU_ERR_CRC_MISMATCH       (-6)
#define LITENPU_ERR_ARENA_TOO_SMALL    (-7)
#define LITENPU_ERR_HW_CAPS_MISMATCH   (-8)
#define LITENPU_ERR_UNSUPPORTED_OP     (-9)
#define LITENPU_ERR_UNSUPPORTED_DTYPE  (-10)
#define LITENPU_ERR_HAL_DMA            (-11)
#define LITENPU_ERR_HAL_CFG            (-12)
#define LITENPU_ERR_HAL_TIMEOUT        (-13)
#define LITENPU_ERR_BOUNDS             (-14)
#define LITENPU_ERR_IO                 (-15)
#define LITENPU_ERR_JOB_TABLE_FULL     (-16)
#define LITENPU_ERR_JOB_NOT_FOUND      (-17)
#define LITENPU_ERR_JOB_BUSY           (-18)
#endif

#ifndef LITENPU_ERR_INVALID_ARG
#define LITENPU_ERR_INVALID_ARG        (-19)
#endif
#ifndef LITENPU_ERR_NO_MEM
#define LITENPU_ERR_NO_MEM             (-20)
#endif
#ifndef LITENPU_ERR_POOL_EXHAUSTED
#define LITENPU_ERR_POOL_EXHAUSTED     (-21)
#endif
#ifndef LITENPU_ERR_NOT_FOUND
#define LITENPU_ERR_NOT_FOUND          (-22)
#endif
#ifndef LITENPU_ERR_BUSY
#define LITENPU_ERR_BUSY               (-23)
#endif
#ifndef LITENPU_ERR_BACKEND
#define LITENPU_ERR_BACKEND            (-24)
#endif
#ifndef LITENPU_ERR_CORE_RESET
#define LITENPU_ERR_CORE_RESET         (-25)
#endif
#ifndef LITENPU_ERR_BAD_PACKAGE
#define LITENPU_ERR_BAD_PACKAGE        (-26)
#endif
#ifndef LITENPU_ERR_BAD_PLAN
#define LITENPU_ERR_BAD_PLAN           (-27)
#endif
#ifndef LITENPU_ERR_PLAN_COUNT
#define LITENPU_ERR_PLAN_COUNT         (-28)
#endif

/* Single-Source TileEngine + CommandRing v2 CSR Byte Offsets (`0x00 .. 0xF8`) ------------------ */

/* 1. Capability CSRs (Read-Only, `0x00..0x08`) */
#define LITENPU_REG_CAPS0                   0x00u
#define LITENPU_REG_CAPS1                   0x04u
#define LITENPU_REG_DTYPE_MASK              0x08u

/* 2. Control, Status & Flags CSRs (`0x0C..0x14`) */
#define LITENPU_REG_CTRL                    0x0Cu
#define LITENPU_REG_STATUS                  0x10u
#define LITENPU_REG_FLAGS                   0x14u

/* 3. Single-Tile Address, Stride, Length & Quant CSRs (`0x18..0x34`) */
#define LITENPU_REG_IN_BASE                 0x18u
#define LITENPU_REG_WEIGHT_BASE             0x1Cu
#define LITENPU_REG_EPI_BASE                0x20u
#define LITENPU_REG_OUT_BASE                0x24u
#define LITENPU_REG_IN_ROW_STRIDE           0x28u
#define LITENPU_REG_OUT_ROW_STRIDE          0x2Cu
#define LITENPU_REG_K_LEN                   0x30u
#define LITENPU_REG_QUANT_CFG               0x34u

/* 4. Performance Telemetry CSRs (Read-Only, `0x38..0x3C`) */
#define LITENPU_REG_PERF_CYCLES             0x38u
#define LITENPU_REG_PERF_STALL_CYCLES       0x3Cu

/* 5. Extended Capability & Sub-Engine Parameter CSRs (`0x40..0x5C`) */
#define LITENPU_REG_FEATURE_MASK            0x40u
#define LITENPU_REG_IN2_BASE                0x44u
#define LITENPU_REG_IN2_STRIDE              0x48u
#define LITENPU_REG_SPATIAL_CFG             0x4Cu
#define LITENPU_REG_WINDOW_CFG              0x50u
#define LITENPU_REG_PAD_ZP_CFG              0x54u
#define LITENPU_REG_TILE_COORD              0x58u
#define LITENPU_REG_ADDR_SPACE_CFG          0x5Cu

/* 6. 64-Bit Relocation Base Registers (`BASE_REG[0..7]_LO / HI`, `0x60..0x9C`) & Watchdog (`0xA0`) */
#define LITENPU_REG_BASE_REG0_LO            0x60u
#define LITENPU_REG_BASE_REG0_HI            0x64u
#define LITENPU_REG_BASE_REG1_LO            0x68u
#define LITENPU_REG_BASE_REG1_HI            0x6Cu
#define LITENPU_REG_BASE_REG2_LO            0x70u
#define LITENPU_REG_BASE_REG2_HI            0x74u
#define LITENPU_REG_BASE_REG3_LO            0x78u
#define LITENPU_REG_BASE_REG3_HI            0x7Cu
#define LITENPU_REG_BASE_REG4_LO            0x80u
#define LITENPU_REG_BASE_REG4_HI            0x84u
#define LITENPU_REG_BASE_REG5_LO            0x88u
#define LITENPU_REG_BASE_REG5_HI            0x8Cu
#define LITENPU_REG_BASE_REG6_LO            0x90u
#define LITENPU_REG_BASE_REG6_HI            0x94u
#define LITENPU_REG_BASE_REG7_LO            0x98u
#define LITENPU_REG_BASE_REG7_HI            0x9Cu
#define LITENPU_REG_BASE_LO(space_id)       (0x60u + (((uint32_t)(space_id) & LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK) * 8u))
#define LITENPU_REG_BASE_HI(space_id)       (0x64u + (((uint32_t)(space_id) & LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK) * 8u))

#define LITENPU_REG_DMA_TIMEOUT_CYCLES      0xA0u

/* 7. Standard Write-1-to-Clear (`W1C`) Interrupt Registers (`0xA4..0xA8`) */
#define LITENPU_REG_IRQ_STATUS              0xA4u
#define LITENPU_REG_IRQ_ENABLE              0xA8u

/* 8. Self-Describing `HW_TOPOLOGY` & 64-Bit VRAM Capacity CSRs (Read-Only, `0xAC..0xB4`) */
#define LITENPU_REG_TOPOLOGY_INFO           0xACu
#define LITENPU_REG_VRAM_BYTES_LO           0xB0u
#define LITENPU_REG_VRAM_BYTES_HI           0xB4u

/* 9. Streaming Circular `CommandRing v2` CSRs (`0xB8..0xD8`) */
#define LITENPU_REG_CMDQ_CTRL               0xB8u
#define LITENPU_REG_CMDQ_STATUS             0xBCu
#define LITENPU_REG_CMDQ_RING_BASE_LO       0xC0u
#define LITENPU_REG_CMDQ_RING_BASE_HI       0xC4u
#define LITENPU_REG_CMDQ_RING_ORDER         0xC8u
#define LITENPU_REG_CMDQ_WPTR               0xCCu
#define LITENPU_REG_CMDQ_RPTR               0xD0u
#define LITENPU_REG_CMDQ_COMPLETED_SEQ      0xD4u
#define LITENPU_REG_CMDQ_ERR_IDX            0xD8u

/* 10. Hardware Info & Monotonic Telemetry CSRs (`0xDC..0xF8`, Read-Only) */
#define LITENPU_REG_INFO_HW_INFO            0xDCu
#define LITENPU_REG_INFO_NPU_CLK_HZ         0xE0u
#define LITENPU_REG_INFO_SYS_CLK_HZ         0xE4u
#define LITENPU_REG_INFO_HW_CONFIG_ID       0xE8u
#define LITENPU_REG_TOTAL_BUSY_CYCLES_LO    0xECu
#define LITENPU_REG_TOTAL_BUSY_CYCLES_HI    0xF0u
#define LITENPU_REG_TOTAL_STALL_CYCLES_LO   0xF4u
#define LITENPU_REG_TOTAL_STALL_CYCLES_HI   0xF8u

#define LITENPU_REG_BANK_BYTES              0xFCu
#define LITENPU_CORE_CSR_STRIDE_DEFAULT     0x800u

/* CSR Bitfields, Shifts & Masks ---------------------------------------------------------------- */

/* `CAPS0` (`0x00`): [31:24]=abi_version, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes */
#define LITENPU_CAPS0_DMA_BYTES_SHIFT       0u
#define LITENPU_CAPS0_LANES_N_SHIFT         8u
#define LITENPU_CAPS0_SIMD_K_SHIFT          16u
#define LITENPU_CAPS0_ABI_VERSION_SHIFT     24u
#define LITENPU_CAPS0_FIELD_MASK            0xFFu

/* `CAPS1` (`0x04`): [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines */
#define LITENPU_CAPS1_NUM_ENGINES_SHIFT     0u
#define LITENPU_CAPS1_TILE_K_SHIFT          8u
#define LITENPU_CAPS1_TILE_N_SHIFT          16u
#define LITENPU_CAPS1_TILE_M_SHIFT          24u
#define LITENPU_CAPS1_FIELD_MASK            0xFFu

/* `CTRL` (`0x0C`) pulse bits */
#ifndef LITENPU_CTRL_START
#define LITENPU_CTRL_START                  (1u << 0)
#define LITENPU_CTRL_SOFT_RESET             (1u << 1)
#endif

/* `STATUS` (`0x10`) status bits */
#ifndef LITENPU_STATUS_BUSY
#define LITENPU_STATUS_BUSY                 (1u << 0)
#define LITENPU_STATUS_DONE                 (1u << 1)
#define LITENPU_STATUS_DMA_ERR              (1u << 2)
#define LITENPU_STATUS_CFG_ERR              (1u << 3)
#define LITENPU_STATUS_DMA_TIMEOUT          (1u << 4)
#endif
#define LITENPU_STATUS_ERR_MASK             (LITENPU_STATUS_DMA_ERR | LITENPU_STATUS_CFG_ERR | LITENPU_STATUS_DMA_TIMEOUT)

/* `FLAGS` (`0x14`) & `HWTileDesc.w0` bitfields (generated descriptor contract) */
#ifndef LITENPU_FLAG_ACCUM_INIT
#define LITENPU_FLAG_ACCUM_INIT             (LP_HWD_FLAGS_ACCUM_INIT_MASK << LP_HWD_FLAGS_ACCUM_INIT_SHIFT)
#define LITENPU_FLAG_ACCUM_OUT              (LP_HWD_FLAGS_ACCUM_OUT_MASK << LP_HWD_FLAGS_ACCUM_OUT_SHIFT)
#define LITENPU_FLAG_PER_CHANNEL            (LP_HWD_FLAGS_PER_CHANNEL_MASK << LP_HWD_FLAGS_PER_CHANNEL_SHIFT)
#define LITENPU_FLAG_FUSED_LUT              (LP_HWD_FLAGS_FUSED_LUT_MASK << LP_HWD_FLAGS_FUSED_LUT_SHIFT)
#define LITENPU_FLAG_ASYM_W_ZP              (LP_HWD_FLAGS_ASYM_W_ZP_MASK << LP_HWD_FLAGS_ASYM_W_ZP_SHIFT)
#define LITENPU_FLAG_MODIFIER               (LP_HWD_FLAGS_MODIFIER_MASK << LP_HWD_FLAGS_MODIFIER_SHIFT)
#define LITENPU_FLAG_SPATIAL_IM2COL         (LP_HWD_FLAGS_SPATIAL_IM2COL_MASK << LP_HWD_FLAGS_SPATIAL_IM2COL_SHIFT)
#endif
#define LITENPU_FLAG_OP_MODE_SHIFT          LP_HWD_FLAGS_OP_MODE_SHIFT
#define LITENPU_FLAG_OP_MODE_MASK           LP_HWD_FLAGS_OP_MODE_MASK
#define LITENPU_FLAG_IN_DTYPE_SHIFT         LP_HWD_FLAGS_IN_DTYPE_SHIFT
#define LITENPU_FLAG_IN_DTYPE_MASK          LP_HWD_FLAGS_IN_DTYPE_MASK
#define LITENPU_FLAG_W_DTYPE_SHIFT          LP_HWD_FLAGS_W_DTYPE_SHIFT
#define LITENPU_FLAG_W_DTYPE_MASK           LP_HWD_FLAGS_W_DTYPE_MASK
#define LITENPU_FLAG_M_VALID_SHIFT          LP_HWD_FLAGS_M_VALID_SHIFT
#define LITENPU_FLAG_M_VALID_MASK           LP_HWD_FLAGS_M_VALID_MASK
#define LITENPU_FLAG_OUT_DTYPE_SHIFT        LP_HWD_FLAGS_OUT_DTYPE_SHIFT
#define LITENPU_FLAG_OUT_DTYPE_MASK         LP_HWD_FLAGS_OUT_DTYPE_MASK

/* `QUANT_CFG` (`0x34`) & `HWTileDesc.w8` bitfields (`REUSE_LUT` in `quant_cfg[27]`) */
#define LITENPU_QUANT_OUT_ZP_SHIFT          LP_HWD_QUANT_CFG_OUT_ZP_SHIFT
#define LITENPU_QUANT_CLAMP_MIN_SHIFT       LP_HWD_QUANT_CFG_CLAMP_MIN_SHIFT
#define LITENPU_QUANT_CLAMP_MAX_SHIFT       LP_HWD_QUANT_CFG_CLAMP_MAX_SHIFT
#ifndef LITENPU_QUANT_REUSE_EPI
#define LITENPU_QUANT_REUSE_EPI             (LP_HWD_QUANT_CFG_REUSE_EPI_MASK << LP_HWD_QUANT_CFG_REUSE_EPI_SHIFT)
#define LITENPU_QUANT_SP_CACHE_RESET        (LP_HWD_QUANT_CFG_SP_CACHE_RESET_MASK << LP_HWD_QUANT_CFG_SP_CACHE_RESET_SHIFT)
#define LITENPU_QUANT_TILE_BLOCKED_IN       (LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_MASK << LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_SHIFT)
#define LITENPU_QUANT_REUSE_LUT             (LP_HWD_QUANT_CFG_REUSE_LUT_MASK << LP_HWD_QUANT_CFG_REUSE_LUT_SHIFT)
#endif
#ifndef LITENPU_QUANT_WIN_SW_HI
#define LITENPU_QUANT_WIN_SW_HI             (LP_HWD_QUANT_CFG_WIN_SW_HI_MASK << LP_HWD_QUANT_CFG_WIN_SW_HI_SHIFT)
#define LITENPU_QUANT_WIN_SH_HI             (LP_HWD_QUANT_CFG_WIN_SH_HI_MASK << LP_HWD_QUANT_CFG_WIN_SH_HI_SHIFT)
#define LITENPU_QUANT_WIN_KW_HI             (LP_HWD_QUANT_CFG_WIN_KW_HI_MASK << LP_HWD_QUANT_CFG_WIN_KW_HI_SHIFT)
#define LITENPU_QUANT_WIN_KH_HI             (LP_HWD_QUANT_CFG_WIN_KH_HI_MASK << LP_HWD_QUANT_CFG_WIN_KH_HI_SHIFT)
#endif

/* `WINDOW_CFG` (`0x50`) & `HWTileDesc.w12` auxiliary bits */
#ifndef LITENPU_SPATIAL_AUX_GLOBAL_POOL
#define LITENPU_SPATIAL_AUX_GLOBAL_POOL     (1u << 0)
#define LITENPU_SPATIAL_AUX_EXCLUDE_PAD     (1u << 1)
#define LITENPU_SPATIAL_AUX_POOL_BYPASS     (1u << 2)
#define LITENPU_SPATIAL_AUX_CACHE_RESET     (1u << 3)
#endif
#ifndef LITENPU_NORM_AUX_CAUSAL_ROW_INC
#define LITENPU_NORM_AUX_CAUSAL_ROW_INC     (1u << 0)
#endif
/* `LITENPU_WIN_GRP_KT_SHIFT_OFF/MASK` are generated in `litenpu_capability_gen.h`. */

/* `IRQ_STATUS` (`0xA4`, W1C) & `IRQ_ENABLE` (`0xA8`) bitmasks */
#ifndef LITENPU_IRQ_FENCE_DONE
#define LITENPU_IRQ_FENCE_DONE              (1u << 0)
#define LITENPU_IRQ_ERR_HALT                (1u << 1)
#endif
#define LITENPU_IRQ_ALL_MASK                (LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT)

/* `TOPOLOGY_INFO` (`0xAC`) self-describing CSR bitfields */
#ifndef LITENPU_TOPOLOGY_MEM_LOCAL_BIT
#define LITENPU_TOPOLOGY_MEM_LOCAL_BIT        (1u << 0)
#define LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT 1u
#define LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK  0x7Fu
#define LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT     8u
#define LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK      0xFFu
#define LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT 16u
#define LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK  0x1Fu
#define LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT      21u
#define LITENPU_TOPOLOGY_ONCHIP_KB_MASK       0x7FFu
#endif

/* `CMDQ_CTRL` (`0xB8`) & `CMDQ_STATUS` (`0xBC`) bitfields */
#ifndef LITENPU_CMDQ_CTRL_ABORT
#define LITENPU_CMDQ_CTRL_ABORT               (1u << 0)
#define LITENPU_CMDQ_STATUS_BUSY              (1u << 0)
#define LITENPU_CMDQ_STATUS_IDLE              (1u << 1)
#define LITENPU_CMDQ_STATUS_ERR               (1u << 2)
#define LITENPU_CMDQ_STATUS_DMA_ERR           (1u << 3)
#define LITENPU_CMDQ_STATUS_CFG_ERR           (1u << 4)
#define LITENPU_CMDQ_STATUS_DMA_TIMEOUT       (1u << 5)
#define LITENPU_CMDQ_STATUS_DEPTH_SHIFT       8u
#define LITENPU_CMDQ_STATUS_DEPTH_MASK        0xFFu
#define LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT   16u
#define LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK    0xFFFFu
#endif

/* `INFO_HW_INFO` (`0xDC`) self-describing flags & ABI version bitfields */
#ifndef LITENPU_INFO_CLOCKS_VALID
#define LITENPU_INFO_CLOCKS_VALID             (1u << 0)
#define LITENPU_INFO_MONOTONIC_TELEMETRY      (1u << 1)
#define LITENPU_INFO_CLOCK_DOMAIN_ASYNC       (1u << 2)
#define LITENPU_INFO_CONFIG_ID_VALID          (1u << 3)
#define LITENPU_INFO_ABI_VERSION_SHIFT        8u
#define LITENPU_INFO_ABI_VERSION_MASK         0xFFu
#define LITENPU_INFO_ABI_VERSION              1u
#define LITENPU_INFO_FLAGS_MASK               0x0Fu
#endif

/* Safe 64-bit CSR Read Helper (hi-lo-hi retry, up to 4 attempts) ------------------------------ */

typedef uint32_t (*litenpu_csr_read32_fn)(void *ctx, uint32_t offset);

static inline uint64_t litenpu_read_csr_u64_safe(
    litenpu_csr_read32_fn read32,
    void                 *ctx,
    uint32_t              lo_offset,
    uint32_t              hi_offset)
{
    uint32_t hi = 0u;
    uint32_t lo = 0u;
    uint32_t hi2 = 0u;
    uint32_t attempt;

    if (read32 == NULL) {
        return 0ULL;
    }
    for (attempt = 0u; attempt < 4u; ++attempt) {
        hi  = read32(ctx, hi_offset);
        lo  = read32(ctx, lo_offset);
        hi2 = read32(ctx, hi_offset);
        if (hi == hi2) {
            break;
        }
    }
    return (((uint64_t)hi2) << 32) | (uint64_t)lo;
}

/* `HWTileDesc` Word 15 (`addr_space_cfg` / `0x5C`) 6x 3-bit `AddrSpaceID`, `IRQ_FENCE`, & `DescOpcode` */
#ifndef LITENPU_W15_IN_SPACE_SHIFT
#define LITENPU_W15_IN_SPACE_SHIFT          LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT
#define LITENPU_W15_WEIGHT_SPACE_SHIFT      LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT
#define LITENPU_W15_EPI_SPACE_SHIFT         LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT
#define LITENPU_W15_OUT_SPACE_SHIFT         LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT
#define LITENPU_W15_IN2_SPACE_SHIFT         LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT
#define LITENPU_W15_LUT_SPACE_SHIFT         LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT
#define LITENPU_W15_SPACE_MASK              LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK
#define LITENPU_W15_IRQ_FENCE               (LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK << LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT)
#define LITENPU_W15_OP_SPACE_ID_SHIFT       LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT
#define LITENPU_W15_DESC_OPCODE_SHIFT       LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT
#define LITENPU_W15_DESC_OPCODE_MASK        LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK
#endif

/* Hardware Capability Feature Bits & Presets (`litenpu_capability_gen.h`) --------------------- */

/* Cross-check generated capability feature masks against the descriptor contract feature bits. */
LITENPU_STATIC_ASSERT((LITENPU_FEAT_CORE_BASE == LP_HWD_FEAT_CORE_BASE) &&
                      (LITENPU_FEAT_POINTWISE == LP_HWD_FEAT_POINTWISE) &&
                      (LITENPU_FEAT_SPATIAL2D == LP_HWD_FEAT_SPATIAL2D) &&
                      (LITENPU_FEAT_TRANSFORMER == LP_HWD_FEAT_TRANSFORMER) &&
                      (LITENPU_FEAT_LOWBIT == LP_HWD_FEAT_LOWBIT),
                      lp_hwd_feature_mask_parity);

/* Enumerations Matching `common.py` & `litenpu_abi.h` 1:1 -------------------------------------- */

#ifndef LITENPU_ABI_H

/* 3-bit logical address space identifier (`0..7`) in `HWTileDesc.addr_space_cfg` */
#ifndef LITENPU_ADDR_SPACE_ID_T_DEFINED
#define LITENPU_ADDR_SPACE_ID_T_DEFINED
typedef enum {
    LITENPU_SPACE_RAW     = LP_HWD_SPACE_RAW,     /* `BASE_REG[0]` (resets to 0, raw physical DMA byte offset) */
    LITENPU_SPACE_WEIGHTS = LP_HWD_SPACE_WEIGHTS, /* Resident model weights / parameter tables */
    LITENPU_SPACE_ARENA   = LP_HWD_SPACE_ARENA,   /* Dynamic activation scratch arena */
    LITENPU_SPACE_INPUT   = LP_HWD_SPACE_INPUT,   /* Primary input buffer */
    LITENPU_SPACE_OUTPUT  = LP_HWD_SPACE_OUTPUT,  /* Primary output buffer */
    LITENPU_SPACE_AUX_KV  = LP_HWD_SPACE_AUX_KV,  /* Auxiliary / persistent KV-Cache state space */
    LITENPU_SPACE_LUT     = LP_HWD_SPACE_LUT,     /* Lookup table / auxiliary parameter space */
    LITENPU_SPACE_ONCHIP  = LP_HWD_SPACE_ONCHIP   /* On-Chip synchronous BRAM `OnChipArenaScratchpad` */
} litenpu_addr_space_id_t;
#endif

/* 4-bit hardware descriptor opcode in `w15[31:28]` (`HWTileDesc.addr_space_cfg`) */
#ifndef LITENPU_DESC_OPCODE_T_DEFINED
#define LITENPU_DESC_OPCODE_T_DEFINED
typedef enum {
    LITENPU_DESC_OP_TILE      = LP_HWD_DESC_OPCODE_TILE,      /* Standard 64B `TileEngine` operator descriptor */
    LITENPU_DESC_OP_SET_BASE  = LP_HWD_DESC_OPCODE_OP_SET_BASE, /* Inline 64-bit `BASE_REG[op_space_id]` update + cache invalidate */
    LITENPU_DESC_OP_NOP_FENCE = LP_HWD_DESC_OPCODE_OP_NOP_FENCE /* No-op barrier pseudo-descriptor (`rptr++`, optional `IRQ_FENCE`) */
} litenpu_desc_opcode_t;
#endif

/* Topological operator codes (generated `LP_OP_TYPE_*` aliases; no numeric mirror) */
#ifndef LITENPU_OP_T_DEFINED
#define LITENPU_OP_T_DEFINED
typedef uint32_t litenpu_op_t;
#endif
#ifndef LITENPU_OP_NOP
#define LITENPU_OP_NOP               LP_OP_TYPE_NOP
#define LITENPU_OP_GEMM              LP_OP_TYPE_GEMM
#define LITENPU_OP_CONV2D            LP_OP_TYPE_CONV2D
#define LITENPU_OP_DEPTHWISE_CONV2D  LP_OP_TYPE_DEPTHWISE_CONV2D
#define LITENPU_OP_CONV_TRANSPOSE2D  LP_OP_TYPE_CONV_TRANSPOSE2D
#define LITENPU_OP_BATCHED_MATMUL    LP_OP_TYPE_BATCHED_MATMUL
#define LITENPU_OP_QUANTIZE_INPUT    LP_OP_TYPE_QUANTIZE_INPUT
#define LITENPU_OP_DEQUANTIZE_OUTPUT LP_OP_TYPE_DEQUANTIZE_OUTPUT
#define LITENPU_OP_MAXPOOL2D         LP_OP_TYPE_MAXPOOL2D
#define LITENPU_OP_AVGPOOL2D         LP_OP_TYPE_AVGPOOL2D
#define LITENPU_OP_GLOBAL_AVGPOOL2D  LP_OP_TYPE_GLOBAL_AVGPOOL2D
#define LITENPU_OP_FLATTEN_RESHAPE   LP_OP_TYPE_FLATTEN_RESHAPE
#define LITENPU_OP_ELEMWISE_ADD      LP_OP_TYPE_ELEMWISE_ADD
#define LITENPU_OP_ARGMAX            LP_OP_TYPE_ARGMAX
#define LITENPU_OP_SOFTMAX_FP32      LP_OP_TYPE_SOFTMAX_FP32
#define LITENPU_OP_SOFTMAX           LP_OP_TYPE_SOFTMAX
#define LITENPU_OP_ELEMWISE_MUL      LP_OP_TYPE_ELEMWISE_MUL
#define LITENPU_OP_LUT_ACT           LP_OP_TYPE_LUT_ACT
#define LITENPU_OP_CONCAT            LP_OP_TYPE_CONCAT
#define LITENPU_OP_SLICE             LP_OP_TYPE_SLICE
#define LITENPU_OP_RESIZE_NEAREST    LP_OP_TYPE_RESIZE_NEAREST
#define LITENPU_OP_PAD               LP_OP_TYPE_PAD
#define LITENPU_OP_TRANSPOSE_2D      LP_OP_TYPE_TRANSPOSE_2D
#define LITENPU_OP_LAYERNORM         LP_OP_TYPE_LAYERNORM
#define LITENPU_OP_RMSNORM           LP_OP_TYPE_RMSNORM
#define LITENPU_OP_GATHER            LP_OP_TYPE_GATHER
#define LITENPU_OP_GLOBAL_MAXPOOL2D  LP_OP_TYPE_GLOBAL_MAXPOOL2D
#define LITENPU_OP_RESIZE_BILINEAR   LP_OP_TYPE_RESIZE_BILINEAR
#define LITENPU_OP_DEPTH_TO_SPACE    LP_OP_TYPE_DEPTH_TO_SPACE
#define LITENPU_OP_GROUPNORM         LP_OP_TYPE_GROUPNORM
#define LITENPU_OP_REDUCE_OP         LP_OP_TYPE_REDUCE_OP
#define LITENPU_OP_WHERE_SELECT      LP_OP_TYPE_WHERE_SELECT
#define LITENPU_OP_PRELU             LP_OP_TYPE_PRELU
#endif

/* Deterministic operator sub-mode / attribute constants (`0x1D..0x29`) */
#ifndef LITENPU_REDUCE_MODE_MEAN
#define LITENPU_REDUCE_MODE_MEAN           LP_REDUCE_MODE_MEAN
#define LITENPU_REDUCE_MODE_MAX            LP_REDUCE_MODE_MAX
#define LITENPU_REDUCE_MODE_MIN            LP_REDUCE_MODE_MIN
#define LITENPU_REDUCE_MODE_SUM            LP_REDUCE_MODE_SUM
#endif

#ifndef LITENPU_RESIZE_MODE_BILINEAR
#define LITENPU_RESIZE_MODE_BILINEAR       LP_RESIZE_MODE_BILINEAR
#define LITENPU_RESIZE_COORD_HALF_PIXEL    LP_RESIZE_COORD_HALF_PIXEL
#define LITENPU_RESIZE_COORD_ALIGN_CORNERS LP_RESIZE_COORD_ALIGN_CORNERS
#define LITENPU_RESIZE_COORD_ASYMMETRIC    LP_RESIZE_COORD_ASYMMETRIC
#endif

#ifndef LITENPU_PAD_MODE_CONSTANT
#define LITENPU_PAD_MODE_CONSTANT          LP_PAD_MODE_CONSTANT
#define LITENPU_PAD_MODE_EDGE              LP_PAD_MODE_EDGE
#define LITENPU_PAD_MODE_REFLECT           LP_PAD_MODE_REFLECT
#endif

#ifndef LITENPU_D2S_FLAG_CRD
#define LITENPU_D2S_FLAG_CRD               LP_D2S_FLAG_CRD
#define LITENPU_D2S_FLAG_S2D               LP_D2S_FLAG_S2D
#endif

#if !defined(LITENPU_IO_DIR_DEFINED) && !defined(LITENPU_IO_DIR_INPUT)
#define LITENPU_IO_DIR_INPUT               LP_IO_DIR_INPUT
#define LITENPU_IO_DIR_OUTPUT              LP_IO_DIR_OUTPUT
#define LITENPU_IO_DIR_STATE_INOUT         LP_IO_DIR_STATE_INOUT
#endif

/* Fused activation / clamp modes (matches `litenpu.common.ActType`) */
#ifndef LITENPU_ACT_T_DEFINED
#define LITENPU_ACT_T_DEFINED
typedef enum {
    LITENPU_ACT_NONE  = LP_ACT_TYPE_NONE,
    LITENPU_ACT_RELU  = LP_ACT_TYPE_RELU,
    LITENPU_ACT_RELU6 = LP_ACT_TYPE_RELU6,
    LITENPU_ACT_CLAMP = LP_ACT_TYPE_CLAMP
} litenpu_act_t;
#endif

#ifndef LITENPU_PACK_ADDR_SPACE_CFG_DEFINED
#define LITENPU_PACK_ADDR_SPACE_CFG_DEFINED
static inline uint32_t litenpu_pack_addr_space_cfg(
    uint8_t in_space,
    uint8_t weight_space,
    uint8_t epi_space,
    uint8_t out_space,
    uint8_t in2_space,
    uint8_t lut_space,
    uint8_t irq_fence,
    uint8_t op_space_id,
    uint8_t desc_opcode)
{
    return lp_hwd_pack_addr_space_cfg(
        in_space, weight_space, epi_space, out_space, in2_space, lut_space,
        (uint8_t)(irq_fence != 0u), op_space_id, desc_opcode);
}
#endif /* !LITENPU_PACK_ADDR_SPACE_CFG_DEFINED */

#endif /* !LITENPU_ABI_H */

#define LITENPU_OP_SET_BASE  ((uint8_t)LITENPU_DESC_OP_SET_BASE)
#define LITENPU_OP_NOP_FENCE ((uint8_t)LITENPU_DESC_OP_NOP_FENCE)

#ifndef LITENPU_HAL_H

/* `TileEngine` `flags.op_mode` (`bits[7:3]`, matches `litenpu.common.HWOpMode`) */
typedef enum {
    LITENPU_HW_OP_GEMM         = LP_HWD_OP_MODE_GEMM,
    LITENPU_HW_OP_DW_CONV      = LP_HWD_OP_MODE_DW_CONV,
    LITENPU_HW_OP_MAXPOOL      = LP_HWD_OP_MODE_MAXPOOL,
    LITENPU_HW_OP_AVGPOOL      = LP_HWD_OP_MODE_AVGPOOL,
    LITENPU_HW_OP_ELEMWISE_ADD = LP_HWD_OP_MODE_ELEMWISE_ADD,
    LITENPU_HW_OP_ELEMWISE_MUL = LP_HWD_OP_MODE_ELEMWISE_MUL,
    LITENPU_HW_OP_LUT_ACT      = LP_HWD_OP_MODE_LUT_ACT,
    LITENPU_HW_OP_DMA_2D_OP    = LP_HWD_OP_MODE_DMA_2D_OP,
    LITENPU_HW_OP_TRANSPOSE_2D = LP_HWD_OP_MODE_TRANSPOSE_2D,
    LITENPU_HW_OP_BMM_DYN      = LP_HWD_OP_MODE_BMM_DYN,
    LITENPU_HW_OP_LAYERNORM    = LP_HWD_OP_MODE_LAYERNORM,
    LITENPU_HW_OP_RMSNORM      = LP_HWD_OP_MODE_RMSNORM,
    LITENPU_HW_OP_ROW_SOFTMAX  = LP_HWD_OP_MODE_ROW_SOFTMAX
} litenpu_hw_op_mode_t;

/* `DMA_2D_OP` sub-modes (`window_cfg[7:0]`, matches `litenpu.common.DMAOpSubMode`) */
typedef enum {
    LITENPU_DMA_OP_COPY_2D     = LP_HWD_DMA_SUBMODE_COPY_2D,
    LITENPU_DMA_OP_FILL_CONST  = LP_HWD_DMA_SUBMODE_FILL_CONST,
    LITENPU_DMA_OP_RESIZE_NN   = LP_HWD_DMA_SUBMODE_RESIZE_NN,
    LITENPU_DMA_OP_GATHER_ROWS = LP_HWD_DMA_SUBMODE_GATHER_ROWS
} litenpu_dma_submode_t;

/*
 * 64-byte (`16 x uint32`, `512-bit`) little-endian `CommandRing v2` descriptor (`w0..w15`).
 * Strictly ISO C99 (no unnamed union) and naturally 4-byte aligned.
 */
typedef struct {
    uint32_t flags;          /* w0  (`0x14`): op_mode, dtypes, m_valid, accum/lut/zp/spatial flags */
    uint32_t in_base;        /* w1  (`0x18`): primary input 32-bit offset (or `OP_SET_BASE` lo32) */
    uint32_t weight_base;    /* w2  (`0x1C`): weight / BMM-LUT offset (or `OP_SET_BASE` hi32) */
    uint32_t epi_base;       /* w3  (`0x20`): epilogue table 32-bit offset */
    uint32_t out_base;       /* w4  (`0x24`): output sub-matrix 32-bit offset */
    uint32_t in_row_stride;  /* w5  (`0x28`): primary input row stride in bytes */
    uint32_t out_row_stride; /* w6  (`0x2C`): output row stride in bytes */
    uint32_t k_len;          /* w7  (`0x30`): reduction depth K or streaming row_bytes */
    uint32_t quant_cfg;      /* w8  (`0x34`): [7:0]=out_zp, [15:8]=cmin, [23:16]=cmax, [27:24]=REUSE/SP/TB */
    uint32_t in2_base;       /* w9  (`0x44`): secondary input offset or SPATIAL2D `[31:16]=ow_start,[15:0]=c_blocks` */
    uint32_t in2_stride;     /* w10 (`0x48`): secondary stride or 256B LUT offset on GEMM/SPATIAL2D/LUT_ACT */
    uint32_t spatial_cfg;    /* w11 (`0x4C`): [31:16]=in_h/c_valid, [15:0]=in_w/num_rows */
    uint32_t window_cfg;     /* w12 (`0x50`): [31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux */
    uint32_t pad_zp_cfg;     /* w13 (`0x54`): [31:24]=pad_t, [23:16]=pad_l, [15:8]=in2_zp, [7:0]=in_zp */
    uint32_t tile_coord;     /* w14 (`0x58`): [31:16]=out_w, [15:0]=oh_start / eff_n / max_c_valid / vocab_rows */
    uint32_t addr_space_cfg; /* w15 (`0x5C`): 6x 3-bit `AddrSpaceID`, `[24]=IRQ_FENCE`, `[27:25]=op_space`, `[31:28]=opcode` */
} litenpu_hw_tile_desc_t;

#endif /* !LITENPU_HAL_H */

LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == LP_HWD_BYTES,
                      hw_tile_desc_must_be_64_bytes);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, flags) ==
                      LP_HWD_FIELD_FLAGS_OFFSET, hw_tile_desc_flags_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in_base) ==
                      LP_HWD_FIELD_IN_BASE_OFFSET, hw_tile_desc_in_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, weight_base) ==
                      LP_HWD_FIELD_WEIGHT_BASE_OFFSET, hw_tile_desc_weight_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, epi_base) ==
                      LP_HWD_FIELD_EPI_BASE_OFFSET, hw_tile_desc_epi_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, out_base) ==
                      LP_HWD_FIELD_OUT_BASE_OFFSET, hw_tile_desc_out_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in_row_stride) ==
                      LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET, hw_tile_desc_in_row_stride_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, out_row_stride) ==
                      LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET, hw_tile_desc_out_row_stride_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, k_len) ==
                      LP_HWD_FIELD_K_LEN_OFFSET, hw_tile_desc_k_len_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, quant_cfg) ==
                      LP_HWD_FIELD_QUANT_CFG_OFFSET, hw_tile_desc_quant_cfg_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_base) ==
                      LP_HWD_FIELD_IN2_BASE_OFFSET, hw_tile_desc_in2_base_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, in2_stride) ==
                      LP_HWD_FIELD_IN2_STRIDE_OFFSET, hw_tile_desc_in2_stride_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, spatial_cfg) ==
                      LP_HWD_FIELD_SPATIAL_CFG_OFFSET, hw_tile_desc_spatial_cfg_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, window_cfg) ==
                      LP_HWD_FIELD_WINDOW_CFG_OFFSET, hw_tile_desc_window_cfg_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, pad_zp_cfg) ==
                      LP_HWD_FIELD_PAD_ZP_CFG_OFFSET, hw_tile_desc_pad_zp_cfg_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, tile_coord) ==
                      LP_HWD_FIELD_TILE_COORD_OFFSET, hw_tile_desc_tile_coord_off);
LITENPU_STATIC_ASSERT(offsetof(litenpu_hw_tile_desc_t, addr_space_cfg) ==
                      LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET, hw_tile_desc_addr_space_cfg_off);

/* Inline Bitfield Packing & `CommandRing v2` Pseudo-Opcode Helpers ----------------------------- */

static inline uint32_t litenpu_pack_flags_word(
    bool     accum_init,
    bool     accum_out,
    bool     per_channel,
    uint8_t  op_mode,
    uint8_t  in_dtype,
    uint8_t  w_dtype,
    uint8_t  m_valid,
    uint8_t  out_dtype,
    bool     fused_lut,
    bool     asym_w_zp,
    bool     modifier_flag,
    bool     spatial_im2col)
{
    uint32_t w = 0u;

    w = lp_hwd_set_flags_accum_init(w, accum_init ? 1u : 0u);
    w = lp_hwd_set_flags_accum_out(w, accum_out ? 1u : 0u);
    w = lp_hwd_set_flags_per_channel(w, per_channel ? 1u : 0u);
    w = lp_hwd_set_flags_op_mode(w, op_mode);
    w = lp_hwd_set_flags_in_dtype(w, in_dtype);
    w = lp_hwd_set_flags_w_dtype(w, w_dtype);
    w = lp_hwd_set_flags_m_valid(w, m_valid);
    w = lp_hwd_set_flags_out_dtype(w, out_dtype);
    w = lp_hwd_set_flags_fused_lut(w, fused_lut ? 1u : 0u);
    w = lp_hwd_set_flags_asym_w_zp(w, asym_w_zp ? 1u : 0u);
    w = lp_hwd_set_flags_modifier(w, modifier_flag ? 1u : 0u);
    w = lp_hwd_set_flags_spatial_im2col(w, spatial_im2col ? 1u : 0u);
    return w;
}

static inline uint32_t litenpu_pack_window_cfg_word(
    uint8_t kh,
    uint8_t kw,
    uint8_t sh,
    uint8_t sw,
    uint8_t dh,
    uint8_t dw,
    uint8_t aux_mode)
{
    uint32_t w = 0u;

    w = lp_hwd_set_window_cfg_aux(w, aux_mode);
    w = lp_hwd_set_window_cfg_dw(w, dw);
    w = lp_hwd_set_window_cfg_dh(w, dh);
    w = lp_hwd_set_window_cfg_sw_lo(w, sw);
    w = lp_hwd_set_window_cfg_sh_lo(w, sh);
    w = lp_hwd_set_window_cfg_kw_lo(w, kw);
    w = lp_hwd_set_window_cfg_kh_lo(w, kh);
    return w;
}

static inline void litenpu_hw_desc_zero(litenpu_hw_tile_desc_t *desc)
{
    desc->flags          = 0u;
    desc->in_base        = 0u;
    desc->weight_base    = 0u;
    desc->epi_base       = 0u;
    desc->out_base       = 0u;
    desc->in_row_stride  = 0u;
    desc->out_row_stride = 0u;
    desc->k_len          = 0u;
    desc->quant_cfg      = 0u;
    desc->in2_base       = 0u;
    desc->in2_stride     = 0u;
    desc->spatial_cfg    = 0u;
    desc->window_cfg     = 0u;
    desc->pad_zp_cfg     = 0u;
    desc->tile_coord     = 0u;
    desc->addr_space_cfg = 0u;
}

static inline void litenpu_hw_desc_make_set_base(
    litenpu_hw_tile_desc_t *desc,
    uint8_t                 space_id,
    uint64_t                base_addr64,
    bool                    irq_fence)
{
    litenpu_hw_desc_zero(desc);
    desc->in_base = (uint32_t)(base_addr64 &
                               (uint64_t)LP_HWD_IN_BASE_VALUE_MASK);
    desc->weight_base = (uint32_t)((base_addr64 >> 32) &
                                   (uint64_t)LP_HWD_WEIGHT_BASE_VALUE_MASK);
    desc->addr_space_cfg = lp_hwd_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        (uint8_t)(irq_fence ? 1u : 0u),
        space_id,
        (uint8_t)LP_HWD_DESC_OPCODE_OP_SET_BASE);
}

static inline void litenpu_hw_desc_make_nop_fence(
    litenpu_hw_tile_desc_t *desc,
    bool                    irq_fence)
{
    litenpu_hw_desc_zero(desc);
    desc->addr_space_cfg = lp_hwd_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        (uint8_t)(irq_fence ? 1u : 0u),
        0u,
        (uint8_t)LP_HWD_DESC_OPCODE_OP_NOP_FENCE);
}

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_HW_REGS_H */
