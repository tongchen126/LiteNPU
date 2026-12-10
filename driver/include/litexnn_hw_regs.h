/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Single-source Freestanding C99 hardware CSR offsets (`0x00..0xD8`), bitfields,
 * `HWTileDesc` (`litexnn_hw_tile_desc_t`, 64B), `ChannelEpilogue` (`12B`),
 * `AddrSpaceID` (`0..7`), and `CommandRing v2` pseudo-opcode helpers matching
 * `common.py`, `core/csr_defs.py`, and `soc/integration.py` 1:1.
 */

#ifndef LITEXNN_DRV_HW_REGS_H
#define LITEXNN_DRV_HW_REGS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITEXNN_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITEXNN_STATIC_ASSERT(cond, ident) typedef char litexnn_static_assert_##ident[(cond) ? 1 : -1]
#endif

/* Core ABI & Hardware Alignment Constants ------------------------------------------------------ */

#ifndef LITEXNN_PKG_MAGIC
#define LITEXNN_PKG_MAGIC               0x4E4E584Cu /* Little-endian "LXNN" */
#endif
#ifndef LITEXNN_ABI_VERSION
#define LITEXNN_ABI_VERSION             3u          /* v4 ABI v3 (64-bit BASE_REG + AddrSpaceID + REUSE_LUT) */
#endif
#ifndef LITEXNN_ALIGN_BYTES
#define LITEXNN_ALIGN_BYTES             64u         /* 64-byte cache-line & burst DMA alignment */
#endif
#ifndef LITEXNN_PHYS_ADDR_BITS
#define LITEXNN_PHYS_ADDR_BITS          48u         /* Default 48-bit physical DMA byte address width */
#endif
#ifndef LITEXNN_DMA_TIMEOUT_DEFAULT
#define LITEXNN_DMA_TIMEOUT_DEFAULT     0x00100000u /* Default DMA watchdog stall cycles (0 = disabled) */
#endif

#ifndef LITEXNN_HW_DESC_BYTES
#define LITEXNN_HW_DESC_BYTES           64u
#endif
#ifndef LITEXNN_HW_DESC_WORDS
#define LITEXNN_HW_DESC_WORDS           16u
#endif
#define LITEXNN_CHANNEL_EPILOGUE_BYTES  12u
#define LITEXNN_LUT_BYTES               256u

#ifndef LITEXNN_PAD64_MIN_STRIDE
#define LITEXNN_PAD64_MIN_STRIDE        1024u
#define LITEXNN_PAD64_CONFLICT_MOD      512u
#define LITEXNN_PAD64_EXTRA_BYTES       64u
#endif

#ifndef LITEXNN_CMDQ_MIN_RING_ORDER
#define LITEXNN_CMDQ_MIN_RING_ORDER     5u  /* 2^5  = 32 descriptors (2 KiB) */
#define LITEXNN_CMDQ_MAX_RING_ORDER     16u /* 2^16 = 65536 descriptors (4 MiB) */
#define LITEXNN_CMDQ_DEFAULT_RING_ORDER 10u /* 2^10 = 1024 descriptors (64 KiB) */
#endif

#define LITEXNN_LOWBIT_GROUP_ENTRY_BYTES 2u
#define LITEXNN_LOWBIT_GROUP_MAX_MULT    1023u

/* Shared Driver / HAL Return & Error Codes ----------------------------------------------------- */

#ifndef LITEXNN_OK
#define LITEXNN_OK                      0
#define LITEXNN_ERR_NULL_PTR           (-1)
#define LITEXNN_ERR_ALIGNMENT          (-2)
#define LITEXNN_ERR_BAD_MAGIC          (-3)
#define LITEXNN_ERR_BAD_ABI            (-4)
#define LITEXNN_ERR_PKG_TRUNCATED      (-5)
#define LITEXNN_ERR_CRC_MISMATCH       (-6)
#define LITEXNN_ERR_ARENA_TOO_SMALL    (-7)
#define LITEXNN_ERR_HW_CAPS_MISMATCH   (-8)
#define LITEXNN_ERR_UNSUPPORTED_OP     (-9)
#define LITEXNN_ERR_UNSUPPORTED_DTYPE  (-10)
#define LITEXNN_ERR_HAL_DMA            (-11)
#define LITEXNN_ERR_HAL_CFG            (-12)
#define LITEXNN_ERR_HAL_TIMEOUT        (-13)
#define LITEXNN_ERR_BOUNDS             (-14)
#define LITEXNN_ERR_IO                 (-15)
#define LITEXNN_ERR_JOB_TABLE_FULL     (-16)
#define LITEXNN_ERR_JOB_NOT_FOUND      (-17)
#define LITEXNN_ERR_JOB_BUSY           (-18)
#endif

#define LITEXNN_ERR_INVALID_ARG        (-19)
#define LITEXNN_ERR_NO_MEM             (-20)
#define LITEXNN_ERR_POOL_EXHAUSTED     (-21)
#define LITEXNN_ERR_NOT_FOUND          (-22)
#define LITEXNN_ERR_BUSY               (-23)
#define LITEXNN_ERR_BACKEND            (-24)
#define LITEXNN_ERR_CORE_RESET         (-25)

/* Single-Source TileEngine + CommandRing v2 CSR Byte Offsets (`0x00 .. 0xD8`) ------------------ */

/* 1. Capability CSRs (Read-Only, `0x00..0x08`) */
#define LITEXNN_REG_CAPS0                   0x00u
#define LITEXNN_REG_CAPS1                   0x04u
#define LITEXNN_REG_DTYPE_MASK              0x08u

/* 2. Control, Status & Flags CSRs (`0x0C..0x14`) */
#define LITEXNN_REG_CTRL                    0x0Cu
#define LITEXNN_REG_STATUS                  0x10u
#define LITEXNN_REG_FLAGS                   0x14u

/* 3. Single-Tile Address, Stride, Length & Quant CSRs (`0x18..0x34`) */
#define LITEXNN_REG_IN_BASE                 0x18u
#define LITEXNN_REG_WEIGHT_BASE             0x1Cu
#define LITEXNN_REG_EPI_BASE                0x20u
#define LITEXNN_REG_OUT_BASE                0x24u
#define LITEXNN_REG_IN_ROW_STRIDE           0x28u
#define LITEXNN_REG_OUT_ROW_STRIDE          0x2Cu
#define LITEXNN_REG_K_LEN                   0x30u
#define LITEXNN_REG_QUANT_CFG               0x34u

/* 4. Performance Telemetry CSRs (Read-Only, `0x38..0x3C`) */
#define LITEXNN_REG_PERF_CYCLES             0x38u
#define LITEXNN_REG_PERF_STALL_CYCLES       0x3Cu

/* 5. Extended Capability & Sub-Engine Parameter CSRs (`0x40..0x5C`) */
#define LITEXNN_REG_FEATURE_MASK            0x40u
#define LITEXNN_REG_IN2_BASE                0x44u
#define LITEXNN_REG_IN2_STRIDE              0x48u
#define LITEXNN_REG_SPATIAL_CFG             0x4Cu
#define LITEXNN_REG_WINDOW_CFG              0x50u
#define LITEXNN_REG_PAD_ZP_CFG              0x54u
#define LITEXNN_REG_TILE_COORD              0x58u
#define LITEXNN_REG_ADDR_SPACE_CFG          0x5Cu

/* 6. 64-Bit Relocation Base Registers (`BASE_REG[0..7]_LO / HI`, `0x60..0x9C`) & Watchdog (`0xA0`) */
#define LITEXNN_REG_BASE_REG0_LO            0x60u
#define LITEXNN_REG_BASE_REG0_HI            0x64u
#define LITEXNN_REG_BASE_REG1_LO            0x68u
#define LITEXNN_REG_BASE_REG1_HI            0x6Cu
#define LITEXNN_REG_BASE_REG2_LO            0x70u
#define LITEXNN_REG_BASE_REG2_HI            0x74u
#define LITEXNN_REG_BASE_REG3_LO            0x78u
#define LITEXNN_REG_BASE_REG3_HI            0x7Cu
#define LITEXNN_REG_BASE_REG4_LO            0x80u
#define LITEXNN_REG_BASE_REG4_HI            0x84u
#define LITEXNN_REG_BASE_REG5_LO            0x88u
#define LITEXNN_REG_BASE_REG5_HI            0x8Cu
#define LITEXNN_REG_BASE_REG6_LO            0x90u
#define LITEXNN_REG_BASE_REG6_HI            0x94u
#define LITEXNN_REG_BASE_REG7_LO            0x98u
#define LITEXNN_REG_BASE_REG7_HI            0x9Cu
#define LITEXNN_REG_BASE_LO(space_id)       (0x60u + (((uint32_t)(space_id) & 0x7u) * 8u))
#define LITEXNN_REG_BASE_HI(space_id)       (0x64u + (((uint32_t)(space_id) & 0x7u) * 8u))

#define LITEXNN_REG_DMA_TIMEOUT_CYCLES      0xA0u

/* 7. Standard Write-1-to-Clear (`W1C`) Interrupt Registers (`0xA4..0xA8`) */
#define LITEXNN_REG_IRQ_STATUS              0xA4u
#define LITEXNN_REG_IRQ_ENABLE              0xA8u

/* 8. Self-Describing `HW_TOPOLOGY` & 64-Bit VRAM Capacity CSRs (Read-Only, `0xAC..0xB4`) */
#define LITEXNN_REG_TOPOLOGY_INFO           0xACu
#define LITEXNN_REG_VRAM_BYTES_LO           0xB0u
#define LITEXNN_REG_VRAM_BYTES_HI           0xB4u

/* 9. Streaming Circular `CommandRing v2` CSRs (`0xB8..0xD8`) */
#define LITEXNN_REG_CMDQ_CTRL               0xB8u
#define LITEXNN_REG_CMDQ_STATUS             0xBCu
#define LITEXNN_REG_CMDQ_RING_BASE_LO       0xC0u
#define LITEXNN_REG_CMDQ_RING_BASE_HI       0xC4u
#define LITEXNN_REG_CMDQ_RING_ORDER         0xC8u
#define LITEXNN_REG_CMDQ_WPTR               0xCCu
#define LITEXNN_REG_CMDQ_RPTR               0xD0u
#define LITEXNN_REG_CMDQ_COMPLETED_SEQ      0xD4u
#define LITEXNN_REG_CMDQ_ERR_IDX            0xD8u

#define LITEXNN_REG_BANK_BYTES              0xDCu
#define LITEXNN_CORE_CSR_STRIDE_DEFAULT     0x200u

/* CSR Bitfields, Shifts & Masks ---------------------------------------------------------------- */

/* `CAPS0` (`0x00`): [31:24]=abi_version, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes */
#define LITEXNN_CAPS0_DMA_BYTES_SHIFT       0u
#define LITEXNN_CAPS0_LANES_N_SHIFT         8u
#define LITEXNN_CAPS0_SIMD_K_SHIFT          16u
#define LITEXNN_CAPS0_ABI_VERSION_SHIFT     24u
#define LITEXNN_CAPS0_FIELD_MASK            0xFFu

/* `CAPS1` (`0x04`): [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines */
#define LITEXNN_CAPS1_NUM_ENGINES_SHIFT     0u
#define LITEXNN_CAPS1_TILE_K_SHIFT          8u
#define LITEXNN_CAPS1_TILE_N_SHIFT          16u
#define LITEXNN_CAPS1_TILE_M_SHIFT          24u
#define LITEXNN_CAPS1_FIELD_MASK            0xFFu

/* `CTRL` (`0x0C`) pulse bits */
#ifndef LITEXNN_CTRL_START
#define LITEXNN_CTRL_START                  (1u << 0)
#define LITEXNN_CTRL_SOFT_RESET             (1u << 1)
#endif

/* `STATUS` (`0x10`) status bits */
#ifndef LITEXNN_STATUS_BUSY
#define LITEXNN_STATUS_BUSY                 (1u << 0)
#define LITEXNN_STATUS_DONE                 (1u << 1)
#define LITEXNN_STATUS_DMA_ERR              (1u << 2)
#define LITEXNN_STATUS_CFG_ERR              (1u << 3)
#define LITEXNN_STATUS_DMA_TIMEOUT          (1u << 4)
#endif
#define LITEXNN_STATUS_ERR_MASK             (LITEXNN_STATUS_DMA_ERR | LITEXNN_STATUS_CFG_ERR | LITEXNN_STATUS_DMA_TIMEOUT)

/* `FLAGS` (`0x14`) & `HWTileDesc.w0` bitfields */
#ifndef LITEXNN_FLAG_ACCUM_INIT
#define LITEXNN_FLAG_ACCUM_INIT             (1u << 0)
#define LITEXNN_FLAG_ACCUM_OUT              (1u << 1)
#define LITEXNN_FLAG_PER_CHANNEL            (1u << 2)
#define LITEXNN_FLAG_FUSED_LUT              (1u << 28)
#define LITEXNN_FLAG_ASYM_W_ZP              (1u << 29)
#define LITEXNN_FLAG_MODIFIER               (1u << 30)
#define LITEXNN_FLAG_SPATIAL_IM2COL         (1u << 31)
#endif
#define LITEXNN_FLAG_OP_MODE_SHIFT          3u
#define LITEXNN_FLAG_OP_MODE_MASK           0x1Fu
#define LITEXNN_FLAG_IN_DTYPE_SHIFT         8u
#define LITEXNN_FLAG_IN_DTYPE_MASK          0x0Fu
#define LITEXNN_FLAG_W_DTYPE_SHIFT          12u
#define LITEXNN_FLAG_W_DTYPE_MASK           0x0Fu
#define LITEXNN_FLAG_M_VALID_SHIFT          16u
#define LITEXNN_FLAG_M_VALID_MASK           0xFFu
#define LITEXNN_FLAG_OUT_DTYPE_SHIFT        24u
#define LITEXNN_FLAG_OUT_DTYPE_MASK         0x0Fu

/* `QUANT_CFG` (`0x34`) & `HWTileDesc.w8` bitfields (`REUSE_LUT` in `quant_cfg[27]`) */
#define LITEXNN_QUANT_OUT_ZP_SHIFT          0u
#define LITEXNN_QUANT_CLAMP_MIN_SHIFT       8u
#define LITEXNN_QUANT_CLAMP_MAX_SHIFT       16u
#ifndef LITEXNN_QUANT_REUSE_EPI
#define LITEXNN_QUANT_REUSE_EPI             (1u << 24)
#define LITEXNN_QUANT_SP_CACHE_RESET        (1u << 25)
#define LITEXNN_QUANT_TILE_BLOCKED_IN       (1u << 26)
#define LITEXNN_QUANT_REUSE_LUT             (1u << 27)
#endif

/* `WINDOW_CFG` (`0x50`) & `HWTileDesc.w12` auxiliary bits */
#ifndef LITEXNN_SPATIAL_AUX_GLOBAL_POOL
#define LITEXNN_SPATIAL_AUX_GLOBAL_POOL     (1u << 0)
#define LITEXNN_SPATIAL_AUX_EXCLUDE_PAD     (1u << 1)
#define LITEXNN_SPATIAL_AUX_POOL_BYPASS     (1u << 2)
#define LITEXNN_SPATIAL_AUX_CACHE_RESET     (1u << 3)
#endif
#ifndef LITEXNN_NORM_AUX_CAUSAL_ROW_INC
#define LITEXNN_NORM_AUX_CAUSAL_ROW_INC     (1u << 0)
#endif
#define LITEXNN_WIN_GRP_KT_SHIFT_OFF        4u
#define LITEXNN_WIN_GRP_KT_SHIFT_MASK       0x0Fu

/* `IRQ_STATUS` (`0xA4`, W1C) & `IRQ_ENABLE` (`0xA8`) bitmasks */
#ifndef LITEXNN_IRQ_FENCE_DONE
#define LITEXNN_IRQ_FENCE_DONE              (1u << 0)
#define LITEXNN_IRQ_ERR_HALT                (1u << 1)
#endif
#define LITEXNN_IRQ_ALL_MASK                (LITEXNN_IRQ_FENCE_DONE | LITEXNN_IRQ_ERR_HALT)

/* `TOPOLOGY_INFO` (`0xAC`) self-describing CSR bitfields */
#ifndef LITEXNN_TOPOLOGY_MEM_LOCAL_BIT
#define LITEXNN_TOPOLOGY_MEM_LOCAL_BIT        (1u << 0)
#define LITEXNN_TOPOLOGY_PHYS_ADDR_BITS_SHIFT 1u
#define LITEXNN_TOPOLOGY_PHYS_ADDR_BITS_MASK  0x7Fu
#define LITEXNN_TOPOLOGY_CMDQ_DEPTH_SHIFT     8u
#define LITEXNN_TOPOLOGY_CMDQ_DEPTH_MASK      0xFFu
#define LITEXNN_TOPOLOGY_MAX_RING_ORDER_SHIFT 16u
#define LITEXNN_TOPOLOGY_MAX_RING_ORDER_MASK  0x1Fu
#define LITEXNN_TOPOLOGY_ONCHIP_KB_SHIFT      21u
#define LITEXNN_TOPOLOGY_ONCHIP_KB_MASK       0x7FFu
#endif

/* `CMDQ_CTRL` (`0xB8`) & `CMDQ_STATUS` (`0xBC`) bitfields */
#ifndef LITEXNN_CMDQ_CTRL_ABORT
#define LITEXNN_CMDQ_CTRL_ABORT               (1u << 0)
#define LITEXNN_CMDQ_STATUS_BUSY              (1u << 0)
#define LITEXNN_CMDQ_STATUS_IDLE              (1u << 1)
#define LITEXNN_CMDQ_STATUS_ERR               (1u << 2)
#define LITEXNN_CMDQ_STATUS_DMA_ERR           (1u << 3)
#define LITEXNN_CMDQ_STATUS_CFG_ERR           (1u << 4)
#define LITEXNN_CMDQ_STATUS_DMA_TIMEOUT       (1u << 5)
#define LITEXNN_CMDQ_STATUS_DEPTH_SHIFT       8u
#define LITEXNN_CMDQ_STATUS_DEPTH_MASK        0xFFu
#define LITEXNN_CMDQ_STATUS_ONCHIP_KB_SHIFT   16u
#define LITEXNN_CMDQ_STATUS_ONCHIP_KB_MASK    0xFFFFu
#endif

/* `HWTileDesc` Word 15 (`addr_space_cfg` / `0x5C`) 6x 3-bit `AddrSpaceID`, `IRQ_FENCE`, & `DescOpcode` */
#ifndef LITEXNN_W15_IN_SPACE_SHIFT
#define LITEXNN_W15_IN_SPACE_SHIFT          0u
#define LITEXNN_W15_WEIGHT_SPACE_SHIFT      3u
#define LITEXNN_W15_EPI_SPACE_SHIFT         6u
#define LITEXNN_W15_OUT_SPACE_SHIFT         9u
#define LITEXNN_W15_IN2_SPACE_SHIFT         12u
#define LITEXNN_W15_LUT_SPACE_SHIFT         15u
#define LITEXNN_W15_SPACE_MASK              0x7u
#define LITEXNN_W15_IRQ_FENCE               (1u << 24)
#define LITEXNN_W15_OP_SPACE_ID_SHIFT       25u
#define LITEXNN_W15_DESC_OPCODE_SHIFT       28u
#define LITEXNN_W15_DESC_OPCODE_MASK        0xFu
#endif

/* Hardware Capability Feature Bits & Presets (matches `litexnn.common.HWFeature`) -------------- */

#ifndef LITEXNN_FEAT_CORE_BASE
#define LITEXNN_FEAT_CORE_BASE   0x00u
#define LITEXNN_FEAT_POINTWISE   (1u << 0) /* 0x01: 256B LUT, UINT8/asym ZP, HW ADD/MUL, 2D DMA ops */
#define LITEXNN_FEAT_SPATIAL2D   (1u << 1) /* 0x02: On-the-fly 2D sliding window, DWConv, Pool */
#define LITEXNN_FEAT_TRANSFORMER (1u << 2) /* 0x04: 2D Transpose, dynamic BMM, LayerNorm/RMSNorm/Softmax */
#define LITEXNN_FEAT_LOWBIT      (1u << 3) /* 0x08: W4A8 INT4/UINT4 2x-K unpack + group-wise scale */

#define LITEXNN_FEAT_CNN         (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D)
#define LITEXNN_FEAT_SEQ_TF      (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_TRANSFORMER)
#define LITEXNN_FEAT_VIT         (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D | LITEXNN_FEAT_TRANSFORMER)
#define LITEXNN_FEAT_FULL        (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D | LITEXNN_FEAT_TRANSFORMER | LITEXNN_FEAT_LOWBIT)
#endif

/* Enumerations Matching `common.py` & `litexnn_abi.h` 1:1 -------------------------------------- */

#ifndef LITEXNN_ABI_H

/* 3-bit logical address space identifier (`0..7`) in `HWTileDesc.addr_space_cfg` */
typedef enum {
    LITEXNN_SPACE_RAW     = 0, /* `BASE_REG[0]` (resets to 0, raw physical DMA byte offset) */
    LITEXNN_SPACE_WEIGHTS = 1, /* Resident model weights / parameter tables */
    LITEXNN_SPACE_ARENA   = 2, /* Dynamic activation scratch arena */
    LITEXNN_SPACE_INPUT   = 3, /* Primary input buffer */
    LITEXNN_SPACE_OUTPUT  = 4, /* Primary output buffer */
    LITEXNN_SPACE_AUX_KV  = 5, /* Auxiliary / persistent KV-Cache state space */
    LITEXNN_SPACE_LUT     = 6, /* Lookup table / auxiliary parameter space */
    LITEXNN_SPACE_ONCHIP  = 7  /* On-Chip synchronous BRAM `OnChipArenaScratchpad` */
} litexnn_addr_space_id_t;

/* 4-bit hardware descriptor opcode in `w15[31:28]` (`HWTileDesc.addr_space_cfg`) */
typedef enum {
    LITEXNN_DESC_OP_TILE      = 0x0, /* Standard 64B `TileEngine` operator descriptor */
    LITEXNN_DESC_OP_SET_BASE  = 0x1, /* Inline 64-bit `BASE_REG[op_space_id]` update + cache invalidate */
    LITEXNN_DESC_OP_NOP_FENCE = 0x2  /* No-op barrier pseudo-descriptor (`rptr++`, optional `IRQ_FENCE`) */
} litexnn_desc_opcode_t;

/* Element data types (matches `litexnn.common.DType`) */
typedef enum {
    LITEXNN_DTYPE_INT8  = 0x01,
    LITEXNN_DTYPE_UINT8 = 0x02,
    LITEXNN_DTYPE_INT16 = 0x03,
    LITEXNN_DTYPE_INT32 = 0x04,
    LITEXNN_DTYPE_INT4  = 0x05,
    LITEXNN_DTYPE_UINT4 = 0x06,
    LITEXNN_DTYPE_FP16  = 0x07,
    LITEXNN_DTYPE_BF16  = 0x08,
    LITEXNN_DTYPE_FP32  = 0x09
} litexnn_dtype_t;

/* Topological operator codes (matches `litexnn.common.OpType`) */
typedef enum {
    LITEXNN_OP_NOP               = 0x00,
    LITEXNN_OP_GEMM              = 0x01,
    LITEXNN_OP_CONV2D            = 0x02,
    LITEXNN_OP_DEPTHWISE_CONV2D  = 0x03,
    LITEXNN_OP_CONV_TRANSPOSE2D  = 0x04,
    LITEXNN_OP_BATCHED_MATMUL    = 0x05,
    LITEXNN_OP_QUANTIZE_INPUT    = 0x10,
    LITEXNN_OP_DEQUANTIZE_OUTPUT = 0x11,
    LITEXNN_OP_MAXPOOL2D         = 0x12,
    LITEXNN_OP_AVGPOOL2D         = 0x13,
    LITEXNN_OP_GLOBAL_AVGPOOL2D  = 0x14,
    LITEXNN_OP_FLATTEN_RESHAPE   = 0x15,
    LITEXNN_OP_ELEMWISE_ADD      = 0x16,
    LITEXNN_OP_ARGMAX            = 0x17,
    LITEXNN_OP_SOFTMAX_FP32      = 0x18,
    LITEXNN_OP_SOFTMAX           = 0x18,
    LITEXNN_OP_ELEMWISE_MUL      = 0x19,
    LITEXNN_OP_LUT_ACT           = 0x1A,
    LITEXNN_OP_CONCAT            = 0x1B,
    LITEXNN_OP_SLICE             = 0x1C,
    LITEXNN_OP_RESIZE_NEAREST    = 0x1D,
    LITEXNN_OP_PAD               = 0x1E,
    LITEXNN_OP_TRANSPOSE_2D      = 0x1F,
    LITEXNN_OP_LAYERNORM         = 0x20,
    LITEXNN_OP_RMSNORM           = 0x21,
    LITEXNN_OP_GATHER            = 0x22
} litexnn_op_t;

/* Fused activation / clamp modes (matches `litexnn.common.ActType`) */
typedef enum {
    LITEXNN_ACT_NONE  = 0,
    LITEXNN_ACT_RELU  = 1,
    LITEXNN_ACT_RELU6 = 2,
    LITEXNN_ACT_CLAMP = 3
} litexnn_act_t;

/* 12-byte per-output-channel requantization record in `EpilogueParamBuffer` (`12 * TN` bytes/tile) */
typedef struct {
    int32_t effective_bias;
    int32_t mult;
    uint8_t rshift;
    int8_t  w_zp;
    uint8_t reserved[2];
} litexnn_channel_epilogue_t;

static inline uint32_t litexnn_pack_addr_space_cfg(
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
    return (((uint32_t)in_space     & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_IN_SPACE_SHIFT)     |
           (((uint32_t)weight_space & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_WEIGHT_SPACE_SHIFT) |
           (((uint32_t)epi_space    & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_EPI_SPACE_SHIFT)    |
           (((uint32_t)out_space    & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_OUT_SPACE_SHIFT)    |
           (((uint32_t)in2_space    & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_IN2_SPACE_SHIFT)    |
           (((uint32_t)lut_space    & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_LUT_SPACE_SHIFT)    |
           ((irq_fence != 0u) ? LITEXNN_W15_IRQ_FENCE : 0u)                                            |
           (((uint32_t)op_space_id  & LITEXNN_W15_SPACE_MASK)       << LITEXNN_W15_OP_SPACE_ID_SHIFT)  |
           (((uint32_t)desc_opcode  & LITEXNN_W15_DESC_OPCODE_MASK) << LITEXNN_W15_DESC_OPCODE_SHIFT);
}

#endif /* !LITEXNN_ABI_H */

#define LITEXNN_OP_SET_BASE  ((uint8_t)LITEXNN_DESC_OP_SET_BASE)
#define LITEXNN_OP_NOP_FENCE ((uint8_t)LITEXNN_DESC_OP_NOP_FENCE)

#ifndef LITEXNN_HAL_H

/* `TileEngine` `flags.op_mode` (`bits[7:3]`, matches `litexnn.common.HWOpMode`) */
typedef enum {
    LITEXNN_HW_OP_GEMM         = 0,
    LITEXNN_HW_OP_DW_CONV      = 1,
    LITEXNN_HW_OP_MAXPOOL      = 2,
    LITEXNN_HW_OP_AVGPOOL      = 3,
    LITEXNN_HW_OP_ELEMWISE_ADD = 4,
    LITEXNN_HW_OP_ELEMWISE_MUL = 5,
    LITEXNN_HW_OP_LUT_ACT      = 6,
    LITEXNN_HW_OP_DMA_2D_OP    = 7,
    LITEXNN_HW_OP_TRANSPOSE_2D = 8,
    LITEXNN_HW_OP_BMM_DYN      = 9,
    LITEXNN_HW_OP_LAYERNORM    = 10,
    LITEXNN_HW_OP_RMSNORM      = 11,
    LITEXNN_HW_OP_ROW_SOFTMAX  = 12
} litexnn_hw_op_mode_t;

/* `DMA_2D_OP` sub-modes (`window_cfg[7:0]`, matches `litexnn.common.DMAOpSubMode`) */
typedef enum {
    LITEXNN_DMA_OP_COPY_2D     = 0,
    LITEXNN_DMA_OP_FILL_CONST  = 1,
    LITEXNN_DMA_OP_RESIZE_NN   = 2,
    LITEXNN_DMA_OP_GATHER_ROWS = 3
} litexnn_dma_submode_t;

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
} litexnn_hw_tile_desc_t;

#endif /* !LITEXNN_HAL_H */

LITEXNN_STATIC_ASSERT(sizeof(litexnn_hw_tile_desc_t)     == 64u, hw_tile_desc_must_be_64_bytes);
LITEXNN_STATIC_ASSERT(sizeof(litexnn_channel_epilogue_t) == 12u, channel_epilogue_must_be_12_bytes);

/* Inline Bitfield Packing & `CommandRing v2` Pseudo-Opcode Helpers ----------------------------- */

static inline uint32_t litexnn_pack_flags_word(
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
    return (accum_init     ? LITEXNN_FLAG_ACCUM_INIT     : 0u) |
           (accum_out      ? LITEXNN_FLAG_ACCUM_OUT      : 0u) |
           (per_channel    ? LITEXNN_FLAG_PER_CHANNEL    : 0u) |
           (((uint32_t)op_mode   & LITEXNN_FLAG_OP_MODE_MASK)   << LITEXNN_FLAG_OP_MODE_SHIFT)   |
           (((uint32_t)in_dtype  & LITEXNN_FLAG_IN_DTYPE_MASK)  << LITEXNN_FLAG_IN_DTYPE_SHIFT)  |
           (((uint32_t)w_dtype   & LITEXNN_FLAG_W_DTYPE_MASK)   << LITEXNN_FLAG_W_DTYPE_SHIFT)   |
           (((uint32_t)m_valid   & LITEXNN_FLAG_M_VALID_MASK)   << LITEXNN_FLAG_M_VALID_SHIFT)   |
           (((uint32_t)out_dtype & LITEXNN_FLAG_OUT_DTYPE_MASK) << LITEXNN_FLAG_OUT_DTYPE_SHIFT) |
           (fused_lut      ? LITEXNN_FLAG_FUSED_LUT      : 0u) |
           (asym_w_zp      ? LITEXNN_FLAG_ASYM_W_ZP      : 0u) |
           (modifier_flag  ? LITEXNN_FLAG_MODIFIER       : 0u) |
           (spatial_im2col ? LITEXNN_FLAG_SPATIAL_IM2COL : 0u);
}

static inline uint32_t litexnn_pack_quant_cfg_word(
    uint8_t  out_zp_raw,
    uint8_t  clamp_min_raw,
    uint8_t  clamp_max_raw,
    bool     reuse_epi,
    bool     sp_cache_reset,
    bool     tile_blocked_in,
    bool     reuse_lut)
{
    return ((uint32_t)out_zp_raw    << LITEXNN_QUANT_OUT_ZP_SHIFT)    |
           ((uint32_t)clamp_min_raw << LITEXNN_QUANT_CLAMP_MIN_SHIFT) |
           ((uint32_t)clamp_max_raw << LITEXNN_QUANT_CLAMP_MAX_SHIFT) |
           (reuse_epi       ? LITEXNN_QUANT_REUSE_EPI       : 0u)     |
           (sp_cache_reset  ? LITEXNN_QUANT_SP_CACHE_RESET  : 0u)     |
           (tile_blocked_in ? LITEXNN_QUANT_TILE_BLOCKED_IN : 0u)     |
           (reuse_lut       ? LITEXNN_QUANT_REUSE_LUT       : 0u);
}

static inline uint32_t litexnn_pack_window_cfg_word(
    uint8_t kh,
    uint8_t kw,
    uint8_t sh,
    uint8_t sw,
    uint8_t dh,
    uint8_t dw,
    uint8_t aux_mode)
{
    return (((uint32_t)kh & 0x0Fu) << 28) |
           (((uint32_t)kw & 0x0Fu) << 24) |
           (((uint32_t)sh & 0x0Fu) << 20) |
           (((uint32_t)sw & 0x0Fu) << 16) |
           (((uint32_t)dh & 0x0Fu) << 12) |
           (((uint32_t)dw & 0x0Fu) << 8)  |
           ((uint32_t)aux_mode & 0xFFu);
}

static inline uint32_t litexnn_pack_pad_zp_cfg_word(
    uint8_t pad_t,
    uint8_t pad_l,
    uint8_t in2_zp_raw,
    uint8_t in_zp_raw)
{
    return ((uint32_t)pad_t      << 24) |
           ((uint32_t)pad_l      << 16) |
           ((uint32_t)in2_zp_raw << 8)  |
           (uint32_t)in_zp_raw;
}

static inline void litexnn_hw_desc_zero(litexnn_hw_tile_desc_t *desc)
{
    uint32_t *w = &desc->flags;
    size_t i;
    for (i = 0u; i < LITEXNN_HW_DESC_WORDS; ++i) {
        w[i] = 0u;
    }
}

static inline void litexnn_hw_desc_make_set_base(
    litexnn_hw_tile_desc_t *desc,
    uint8_t                 space_id,
    uint64_t                base_addr64,
    bool                    irq_fence)
{
    litexnn_hw_desc_zero(desc);
    desc->in_base        = (uint32_t)(base_addr64 & 0xFFFFFFFFULL);
    desc->weight_base    = (uint32_t)((base_addr64 >> 32) & 0xFFFFFFFFULL);
    desc->addr_space_cfg = litexnn_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence ? 1u : 0u,
        space_id,
        (uint8_t)LITEXNN_DESC_OP_SET_BASE
    );
}

static inline void litexnn_hw_desc_make_nop_fence(
    litexnn_hw_tile_desc_t *desc,
    bool                    irq_fence)
{
    litexnn_hw_desc_zero(desc);
    desc->addr_space_cfg = litexnn_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence ? 1u : 0u,
        0u,
        (uint8_t)LITEXNN_DESC_OP_NOP_FENCE
    );
}

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DRV_HW_REGS_H */
