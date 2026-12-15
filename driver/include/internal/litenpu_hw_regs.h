/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Single-source Freestanding C99 hardware CSR offsets (`0x00..0xD8`), bitfields,
 * `HWTileDesc` (`litenpu_hw_tile_desc_t`, 64B), `ChannelEpilogue` (`12B`),
 * `AddrSpaceID` (`0..7`), and `CommandRing v2` pseudo-opcode helpers matching
 * `common.py`, `core/csr_defs.py`, and `soc/integration.py` 1:1.
 */

#ifndef LITENPU_DRV_HW_REGS_H
#define LITENPU_DRV_HW_REGS_H

#include "litenpu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif

/* Core ABI & Hardware Alignment Constants ------------------------------------------------------ */

#ifndef LITENPU_PKG_MAGIC
#define LITENPU_PKG_MAGIC               0x4E4E584Cu /* Little-endian "LXNN" */
#endif
/* Hardware ABI (`CAPS0[31:24]`) is decoupled from the model package ABI. */
#ifndef LITENPU_HW_ABI_VERSION
#define LITENPU_HW_ABI_VERSION          3u          /* HW ABI v3 (64-bit BASE_REG + AddrSpaceID + REUSE_LUT) */
#endif
#ifndef LITENPU_ABI_VERSION
#define LITENPU_ABI_VERSION             LITENPU_HW_ABI_VERSION /* Alias: CSR / hw-caps checks only */
#endif
#ifndef LITENPU_PKG_ABI_VERSION
#define LITENPU_PKG_ABI_VERSION         5u          /* `litenpu_pkg_header_t.abi_version` (package layout v5) */
#endif
#ifndef LITENPU_PKG_ABI_VERSION_MIN
#define LITENPU_PKG_ABI_VERSION_MIN     4u          /* v4 packages still supported (graph CPU PAD fallback) */
#endif
#ifndef LITENPU_ALIGN_BYTES
#define LITENPU_ALIGN_BYTES             64u         /* 64-byte cache-line & burst DMA alignment */
#endif
#ifndef LITENPU_PHYS_ADDR_BITS
#define LITENPU_PHYS_ADDR_BITS          48u         /* Default 48-bit physical DMA byte address width */
#endif
#ifndef LITENPU_DMA_TIMEOUT_DEFAULT
#define LITENPU_DMA_TIMEOUT_DEFAULT     0x00100000u /* Default DMA watchdog stall cycles (0 = disabled) */
#endif

#ifndef LITENPU_HW_DESC_BYTES
#define LITENPU_HW_DESC_BYTES           64u
#endif
#ifndef LITENPU_HW_DESC_WORDS
#define LITENPU_HW_DESC_WORDS           16u
#endif
#define LITENPU_CHANNEL_EPILOGUE_BYTES  12u
#define LITENPU_LUT_BYTES               256u

#ifndef LITENPU_PAD64_MIN_STRIDE
#define LITENPU_PAD64_MIN_STRIDE        1024u
#define LITENPU_PAD64_CONFLICT_MOD      512u
#define LITENPU_PAD64_EXTRA_BYTES       64u
#endif

#ifndef LITENPU_CMDQ_MIN_RING_ORDER
#define LITENPU_CMDQ_MIN_RING_ORDER     5u  /* 2^5  = 32 descriptors (2 KiB) */
#define LITENPU_CMDQ_MAX_RING_ORDER     16u /* 2^16 = 65536 descriptors (4 MiB) */
#define LITENPU_CMDQ_DEFAULT_RING_ORDER 10u /* 2^10 = 1024 descriptors (64 KiB) */
#endif

#define LITENPU_LOWBIT_GROUP_ENTRY_BYTES     2u
#define LITENPU_LOWBIT_GROUP_MAX_MULT        1023u
#ifndef LITENPU_DEFAULT_NORM_MAX_ROW_BYTES
#define LITENPU_DEFAULT_NORM_MAX_ROW_BYTES   4096u
#endif
#ifndef LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES
#define LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES 1024u
#endif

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

#define LITENPU_ERR_INVALID_ARG        (-19)
#define LITENPU_ERR_NO_MEM             (-20)
#define LITENPU_ERR_POOL_EXHAUSTED     (-21)
#define LITENPU_ERR_NOT_FOUND          (-22)
#define LITENPU_ERR_BUSY               (-23)
#define LITENPU_ERR_BACKEND            (-24)
#define LITENPU_ERR_CORE_RESET         (-25)

/* Single-Source TileEngine + CommandRing v2 CSR Byte Offsets (`0x00 .. 0xD8`) ------------------ */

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
#define LITENPU_REG_BASE_LO(space_id)       (0x60u + (((uint32_t)(space_id) & 0x7u) * 8u))
#define LITENPU_REG_BASE_HI(space_id)       (0x64u + (((uint32_t)(space_id) & 0x7u) * 8u))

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

#define LITENPU_REG_BANK_BYTES              0xDCu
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

/* `FLAGS` (`0x14`) & `HWTileDesc.w0` bitfields */
#ifndef LITENPU_FLAG_ACCUM_INIT
#define LITENPU_FLAG_ACCUM_INIT             (1u << 0)
#define LITENPU_FLAG_ACCUM_OUT              (1u << 1)
#define LITENPU_FLAG_PER_CHANNEL            (1u << 2)
#define LITENPU_FLAG_FUSED_LUT              (1u << 28)
#define LITENPU_FLAG_ASYM_W_ZP              (1u << 29)
#define LITENPU_FLAG_MODIFIER               (1u << 30)
#define LITENPU_FLAG_SPATIAL_IM2COL         (1u << 31)
#endif
#define LITENPU_FLAG_OP_MODE_SHIFT          3u
#define LITENPU_FLAG_OP_MODE_MASK           0x1Fu
#define LITENPU_FLAG_IN_DTYPE_SHIFT         8u
#define LITENPU_FLAG_IN_DTYPE_MASK          0x0Fu
#define LITENPU_FLAG_W_DTYPE_SHIFT          12u
#define LITENPU_FLAG_W_DTYPE_MASK           0x0Fu
#define LITENPU_FLAG_M_VALID_SHIFT          16u
#define LITENPU_FLAG_M_VALID_MASK           0xFFu
#define LITENPU_FLAG_OUT_DTYPE_SHIFT        24u
#define LITENPU_FLAG_OUT_DTYPE_MASK         0x0Fu

/* `QUANT_CFG` (`0x34`) & `HWTileDesc.w8` bitfields (`REUSE_LUT` in `quant_cfg[27]`) */
#define LITENPU_QUANT_OUT_ZP_SHIFT          0u
#define LITENPU_QUANT_CLAMP_MIN_SHIFT       8u
#define LITENPU_QUANT_CLAMP_MAX_SHIFT       16u
#ifndef LITENPU_QUANT_REUSE_EPI
#define LITENPU_QUANT_REUSE_EPI             (1u << 24)
#define LITENPU_QUANT_SP_CACHE_RESET        (1u << 25)
#define LITENPU_QUANT_TILE_BLOCKED_IN       (1u << 26)
#define LITENPU_QUANT_REUSE_LUT             (1u << 27)
#endif
#ifndef LITENPU_QUANT_WIN_SW_HI
#define LITENPU_QUANT_WIN_SW_HI             (1u << 28)
#define LITENPU_QUANT_WIN_SH_HI             (1u << 29)
#define LITENPU_QUANT_WIN_KW_HI             (1u << 30)
#define LITENPU_QUANT_WIN_KH_HI             (1u << 31)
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
#define LITENPU_WIN_GRP_KT_SHIFT_OFF        4u
#define LITENPU_WIN_GRP_KT_SHIFT_MASK       0x0Fu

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

/* `HWTileDesc` Word 15 (`addr_space_cfg` / `0x5C`) 6x 3-bit `AddrSpaceID`, `IRQ_FENCE`, & `DescOpcode` */
#ifndef LITENPU_W15_IN_SPACE_SHIFT
#define LITENPU_W15_IN_SPACE_SHIFT          0u
#define LITENPU_W15_WEIGHT_SPACE_SHIFT      3u
#define LITENPU_W15_EPI_SPACE_SHIFT         6u
#define LITENPU_W15_OUT_SPACE_SHIFT         9u
#define LITENPU_W15_IN2_SPACE_SHIFT         12u
#define LITENPU_W15_LUT_SPACE_SHIFT         15u
#define LITENPU_W15_SPACE_MASK              0x7u
#define LITENPU_W15_IRQ_FENCE               (1u << 24)
#define LITENPU_W15_OP_SPACE_ID_SHIFT       25u
#define LITENPU_W15_DESC_OPCODE_SHIFT       28u
#define LITENPU_W15_DESC_OPCODE_MASK        0xFu
#endif

/* Hardware Capability Feature Bits & Presets (matches `litenpu.common.HWFeature`) -------------- */

#ifndef LITENPU_FEAT_CORE_BASE
#define LITENPU_FEAT_CORE_BASE   0x00u
#define LITENPU_FEAT_POINTWISE   (1u << 0) /* 0x01: 256B LUT, UINT8/asym ZP, HW ADD/MUL, 2D DMA ops */
#define LITENPU_FEAT_SPATIAL2D   (1u << 1) /* 0x02: On-the-fly 2D sliding window, DWConv, Pool */
#define LITENPU_FEAT_TRANSFORMER (1u << 2) /* 0x04: 2D Transpose, dynamic BMM, LayerNorm/RMSNorm/Softmax */
#define LITENPU_FEAT_LOWBIT      (1u << 3) /* 0x08: W4A8 INT4/UINT4 2x-K unpack + group-wise scale */

#define LITENPU_FEAT_CNN         (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D)
#define LITENPU_FEAT_SEQ_TF      (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_VIT         (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_FULL        (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_LOWBIT)
#endif

/* Enumerations Matching `common.py` & `litenpu_abi.h` 1:1 -------------------------------------- */

#ifndef LITENPU_IO_LAYOUT_RAW
#define LITENPU_IO_LAYOUT_RAW     (0u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCHW
#define LITENPU_IO_LAYOUT_NCHW    (1u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCL
#define LITENPU_IO_LAYOUT_NCL     (2u)
#endif
#ifndef LITENPU_IO_LAYOUT_NHWC
#define LITENPU_IO_LAYOUT_NHWC    (3u)
#endif
#ifndef LITENPU_IO_LAYOUT_LOGICAL
#define LITENPU_IO_LAYOUT_LOGICAL (4u)
#endif

#ifndef LITENPU_ABI_H

/* 3-bit logical address space identifier (`0..7`) in `HWTileDesc.addr_space_cfg` */
typedef enum {
    LITENPU_SPACE_RAW     = 0, /* `BASE_REG[0]` (resets to 0, raw physical DMA byte offset) */
    LITENPU_SPACE_WEIGHTS = 1, /* Resident model weights / parameter tables */
    LITENPU_SPACE_ARENA   = 2, /* Dynamic activation scratch arena */
    LITENPU_SPACE_INPUT   = 3, /* Primary input buffer */
    LITENPU_SPACE_OUTPUT  = 4, /* Primary output buffer */
    LITENPU_SPACE_AUX_KV  = 5, /* Auxiliary / persistent KV-Cache state space */
    LITENPU_SPACE_LUT     = 6, /* Lookup table / auxiliary parameter space */
    LITENPU_SPACE_ONCHIP  = 7  /* On-Chip synchronous BRAM `OnChipArenaScratchpad` */
} litenpu_addr_space_id_t;

/* 4-bit hardware descriptor opcode in `w15[31:28]` (`HWTileDesc.addr_space_cfg`) */
typedef enum {
    LITENPU_DESC_OP_TILE      = 0x0, /* Standard 64B `TileEngine` operator descriptor */
    LITENPU_DESC_OP_SET_BASE  = 0x1, /* Inline 64-bit `BASE_REG[op_space_id]` update + cache invalidate */
    LITENPU_DESC_OP_NOP_FENCE = 0x2  /* No-op barrier pseudo-descriptor (`rptr++`, optional `IRQ_FENCE`) */
} litenpu_desc_opcode_t;

/* Element data types (matches `litenpu.common.DType`) */
#ifndef LITENPU_DTYPE_DEFINED
#define LITENPU_DTYPE_DEFINED
typedef enum {
    LITENPU_DTYPE_INT8  = 0x01,
    LITENPU_DTYPE_UINT8 = 0x02,
    LITENPU_DTYPE_INT16 = 0x03,
    LITENPU_DTYPE_INT32 = 0x04,
    LITENPU_DTYPE_INT4  = 0x05,
    LITENPU_DTYPE_UINT4 = 0x06,
    LITENPU_DTYPE_FP16  = 0x07,
    LITENPU_DTYPE_BF16  = 0x08,
    LITENPU_DTYPE_FP32  = 0x09
} litenpu_dtype_t;
#endif

/* Topological operator codes (matches `litenpu.common.OpType`) */
typedef enum {
    LITENPU_OP_NOP               = 0x00,
    LITENPU_OP_GEMM              = 0x01,
    LITENPU_OP_CONV2D            = 0x02,
    LITENPU_OP_DEPTHWISE_CONV2D  = 0x03,
    LITENPU_OP_CONV_TRANSPOSE2D  = 0x04,
    LITENPU_OP_BATCHED_MATMUL    = 0x05,
    LITENPU_OP_QUANTIZE_INPUT    = 0x10,
    LITENPU_OP_DEQUANTIZE_OUTPUT = 0x11,
    LITENPU_OP_MAXPOOL2D         = 0x12,
    LITENPU_OP_AVGPOOL2D         = 0x13,
    LITENPU_OP_GLOBAL_AVGPOOL2D  = 0x14,
    LITENPU_OP_FLATTEN_RESHAPE   = 0x15,
    LITENPU_OP_ELEMWISE_ADD      = 0x16,
    LITENPU_OP_ARGMAX            = 0x17,
    LITENPU_OP_SOFTMAX_FP32      = 0x18,
    LITENPU_OP_SOFTMAX           = 0x18,
    LITENPU_OP_ELEMWISE_MUL      = 0x19,
    LITENPU_OP_LUT_ACT           = 0x1A,
    LITENPU_OP_CONCAT            = 0x1B,
    LITENPU_OP_SLICE             = 0x1C,
    LITENPU_OP_RESIZE_NEAREST    = 0x1D,
    LITENPU_OP_PAD               = 0x1E,
    LITENPU_OP_TRANSPOSE_2D      = 0x1F,
    LITENPU_OP_LAYERNORM         = 0x20,
    LITENPU_OP_RMSNORM           = 0x21,
    LITENPU_OP_GATHER            = 0x22,
    LITENPU_OP_GLOBAL_MAXPOOL2D  = 0x23,
    LITENPU_OP_RESIZE_BILINEAR   = 0x24,
    LITENPU_OP_DEPTH_TO_SPACE    = 0x25,
    LITENPU_OP_GROUPNORM         = 0x26,
    LITENPU_OP_REDUCE_OP         = 0x27,
    LITENPU_OP_WHERE_SELECT      = 0x28,
    LITENPU_OP_PRELU             = 0x29
} litenpu_op_t;

/* Deterministic operator sub-mode / attribute constants (`0x1D..0x29`) */
#ifndef LITENPU_REDUCE_MODE_MEAN
#define LITENPU_REDUCE_MODE_MEAN           0u
#define LITENPU_REDUCE_MODE_MAX            1u
#define LITENPU_REDUCE_MODE_MIN            2u
#define LITENPU_REDUCE_MODE_SUM            3u
#endif

#ifndef LITENPU_RESIZE_MODE_BILINEAR
#define LITENPU_RESIZE_MODE_BILINEAR       1u
#define LITENPU_RESIZE_COORD_HALF_PIXEL    0u
#define LITENPU_RESIZE_COORD_ALIGN_CORNERS 2u
#define LITENPU_RESIZE_COORD_ASYMMETRIC    4u
#endif

#ifndef LITENPU_PAD_MODE_CONSTANT
#define LITENPU_PAD_MODE_CONSTANT          0u
#define LITENPU_PAD_MODE_EDGE              1u
#define LITENPU_PAD_MODE_REFLECT           2u
#endif

#ifndef LITENPU_D2S_FLAG_CRD
#define LITENPU_D2S_FLAG_CRD               1u
#define LITENPU_D2S_FLAG_S2D               2u
#endif

#if !defined(LITENPU_IO_DIR_DEFINED) && !defined(LITENPU_IO_DIR_INPUT)
#define LITENPU_IO_DIR_INPUT               0u
#define LITENPU_IO_DIR_OUTPUT              1u
#define LITENPU_IO_DIR_STATE_INOUT         2u
#endif

#ifndef LITENPU_LAYER_SPACE_IN_ONCHIP
#define LITENPU_LAYER_SPACE_IN_ONCHIP      (1u << 13)
#define LITENPU_LAYER_SPACE_IN2_ONCHIP     (1u << 14)
#define LITENPU_LAYER_SPACE_OUT_ONCHIP     (1u << 15)
#endif

#ifndef LITENPU_LAYER_FLAG_HW_ACCEL
#define LITENPU_LAYER_FLAG_HW_ACCEL        (1u << 0)
#define LITENPU_LAYER_FLAG_PER_CHANNEL_REQ (1u << 1)
#define LITENPU_LAYER_FLAG_IM2COL_NEEDED   (1u << 2)
#define LITENPU_LAYER_FLAG_IN_PLACE_ALIAS  (1u << 3)
#define LITENPU_LAYER_FLAG_FUSED_LUT       (1u << 4)
#define LITENPU_LAYER_FLAG_STRIDED_IN      (1u << 5)
#define LITENPU_LAYER_FLAG_STRIDED_OUT     (1u << 6)
#define LITENPU_LAYER_FLAG_BROADCAST_IN2   (1u << 7)
#define LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP  (1u << 8)
#define LITENPU_LAYER_FLAG_GROUP_QUANT     (1u << 9)
#define LITENPU_LAYER_FLAG_TRANSPOSE_B     (1u << 10)
#define LITENPU_LAYER_FLAG_SPATIAL_IM2COL  (1u << 11)
#define LITENPU_LAYER_FLAG_PAD64_IN        (1u << 12)
#define LITENPU_LAYER_FLAG_PAD64_OUT       (1u << 13)
#define LITENPU_LAYER_FLAG_TILE_BLOCKED_IN  (1u << 14)
#define LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT (1u << 15)
#endif

#ifndef LITENPU_R0_PAD64_IN2
#define LITENPU_R0_PAD64_IN2               (1u << 0)
#endif
#ifndef LITENPU_SOFTMAX_R0_CAUSAL_MASK
#define LITENPU_SOFTMAX_R0_CAUSAL_MASK     (1u << 0)
#endif
#ifndef LITENPU_GATHER_R0_WEIGHT_TABLE
#define LITENPU_GATHER_R0_WEIGHT_TABLE     (1u << 0)
#define LITENPU_GATHER_R0_CONST_INDICES    (1u << 1)
#endif
#ifndef LITENPU_TRANSPOSE_SUBOP_MAT2D
#define LITENPU_TRANSPOSE_SUBOP_MAT2D      0u
#define LITENPU_TRANSPOSE_SUBOP_SWAP_MID   1u
#endif
#ifndef LITENPU_SUBFLAG_IN2_UINT8
#define LITENPU_SUBFLAG_IN2_UINT8          (1u << 0)
#define LITENPU_SUBFLAG_STRIDED_IN2        (1u << 1)
#define LITENPU_SUBFLAG_PRE_LUT_UINT8      (1u << 2)
#define LITENPU_SUBFLAG_POOL_EXCLUDE_PAD   (1u << 3)
#define LITENPU_SUBFLAG_AXIS_H             (1u << 4)
#define LITENPU_SUBFLAG_AXIS_W             (1u << 5)
#define LITENPU_SUBFLAG_FLAT_STREAM        (1u << 6)
#define LITENPU_SUBFLAG_DECONV_INTERLEAVE  (1u << 7)
#endif

/* Fused activation / clamp modes (matches `litenpu.common.ActType`) */
typedef enum {
    LITENPU_ACT_NONE  = 0,
    LITENPU_ACT_RELU  = 1,
    LITENPU_ACT_RELU6 = 2,
    LITENPU_ACT_CLAMP = 3
} litenpu_act_t;

/* 12-byte per-output-channel requantization record in `EpilogueParamBuffer` (`12 * TN` bytes/tile) */
typedef struct {
    int32_t effective_bias;
    int32_t mult;
    uint8_t rshift;
    int8_t  w_zp;
    uint8_t reserved[2];
} litenpu_channel_epilogue_t;

#ifndef LITENPU_PKG_ABI_STRUCTS_DEFINED
#define LITENPU_PKG_ABI_STRUCTS_DEFINED

/* 64-byte package header (matches `litenpu.common.PackageHeader`; layer table follows at offset 64) */
typedef struct {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t arena_bytes;
    uint32_t input_offset;
    uint32_t input_bytes;
    uint32_t output_offset;
    uint32_t output_bytes;
    int8_t   tile_m;
    int8_t   tile_n;
    int8_t   tile_k;
    uint8_t  reserved_u8;   /* num_io_bindings (offset 39) */
    uint8_t  input_dtype;
    uint8_t  output_dtype;
    int8_t   input_zp;
    int8_t   output_zp;
    uint32_t weights_offset;
    uint32_t weights_bytes;
    uint32_t epilogue_offset;
    uint32_t epilogue_bytes;
    uint32_t payload_crc32;
} litenpu_pkg_header_t;

/* 64-byte per-layer descriptor (matches `litenpu.common.LayerDesc`) */
typedef struct {
    uint8_t  op_type;
    uint8_t  act_type;
    uint8_t  in_dtype;
    uint8_t  w_dtype;
    uint16_t out_dtype;
    uint16_t flags;
    uint16_t in_h;
    uint16_t in_w;
    uint16_t in_c;
    uint16_t out_h;
    uint16_t out_w;
    uint16_t out_c;
    uint16_t m_padded;
    uint16_t n_padded;
    uint16_t k_padded;
    uint16_t kernel_packed;
    uint32_t in_arena_off;
    uint32_t in2_arena_off;
    uint32_t out_arena_off;
    uint32_t weight_pkg_off;
    uint32_t epilogue_pkg_off;
    uint32_t pads_packed;
    int16_t  clamp_min;
    int16_t  clamp_max;
    int8_t   in_zp;
    int8_t   out_zp;
    uint8_t  reserved0;
    uint8_t  reserved1;
    uint8_t  reserved2;
    uint8_t  reserved3;
    uint8_t  reserved4;
    uint8_t  reserved5;
} litenpu_layer_desc_t;

/* 64-byte Multi-IO package trailer binding descriptor (matches `litenpu.common.PackageIOBinding`) */
typedef struct {
    uint8_t  direction;
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
#ifdef __KERNEL__
    uint32_t scale_bits;
#else
    float    scale;
#endif
    uint32_t shape[4];
    char     name[24];
    uint8_t  reserved[4]; /* [0]=LITENPU_IO_LAYOUT_*, [1]=prepack_kind, [2]=prepack_pad_value, [3]=prepack_flags */
} litenpu_pkg_io_binding_t;

LITENPU_STATIC_ASSERT(sizeof(litenpu_pkg_header_t)     == 64u, pkg_header_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_layer_desc_t)     == 64u, layer_desc_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_pkg_io_binding_t) == 64u, pkg_io_binding_must_be_64_bytes);

#endif /* !LITENPU_PKG_ABI_STRUCTS_DEFINED */
/* Package ABI v5 IO-Binding Prepack Helpers (kept in lockstep with `software/include/litenpu_abi.h`) */
#ifndef LITENPU_IO_RESERVED_LAYOUT
#define LITENPU_IO_RESERVED_LAYOUT        0u
#define LITENPU_IO_RESERVED_PREPACK_KIND  1u
#define LITENPU_IO_RESERVED_PREPACK_PAD   2u
#define LITENPU_IO_RESERVED_PREPACK_FLAGS 3u
#define LITENPU_IO_PREPACK_NONE           0u
#define LITENPU_IO_PREPACK_CH_PAD_NHWC    1u
#endif

#ifndef LITENPU_PKG_IO_HELPERS_DEFINED
#define LITENPU_PKG_IO_HELPERS_DEFINED

static inline int litenpu_pkg_abi_supported(uint32_t abi_version)
{
    return (abi_version >= LITENPU_PKG_ABI_VERSION_MIN &&
            abi_version <= LITENPU_PKG_ABI_VERSION) ? 1 : 0;
}

static inline uint32_t litenpu_io_dtype_bytes(uint8_t dtype)
{
    switch (dtype) {
    case 1u: case 2u: case 5u: case 6u:
        return 1u;
    case 3u: case 7u: case 8u:
        return 2u;
    case 4u: case 9u:
        return 4u;
    default:
        return 0u;
    }
}

static inline uint8_t litenpu_io_binding_prepack_kind(const litenpu_pkg_io_binding_t *b)
{
    return (b != 0) ? (uint8_t)b->reserved[LITENPU_IO_RESERVED_PREPACK_KIND] : (uint8_t)0u;
}

static inline uint8_t litenpu_io_binding_prepack_pad(const litenpu_pkg_io_binding_t *b)
{
    return (b != 0) ? (uint8_t)b->reserved[LITENPU_IO_RESERVED_PREPACK_PAD] : (uint8_t)0u;
}

static inline uint32_t litenpu_io_binding_logical_channels(const litenpu_pkg_io_binding_t *b)
{
    uint32_t layout;
    if (b == 0 || b->ndim == 0u || b->ndim > 4u) {
        return 0u;
    }
    layout = (uint32_t)b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    if ((layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW ||
         layout == (uint32_t)LITENPU_IO_LAYOUT_NCL) && b->ndim >= 2u) {
        return b->shape[1];
    }
    return b->shape[(uint32_t)b->ndim - 1u];
}

static inline int litenpu_io_binding_logical_rows(const litenpu_pkg_io_binding_t *b, uint32_t *rows_out)
{
    uint32_t layout;
    uint64_t rows = 1ULL;
    uint32_t i;
    if (b == 0 || rows_out == 0 || b->ndim == 0u || b->ndim > 4u) {
        return -1;
    }
    layout = (uint32_t)b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW && b->ndim >= 4u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2] * (uint64_t)b->shape[3];
    } else if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCHW && b->ndim == 3u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2];
    } else if (layout == (uint32_t)LITENPU_IO_LAYOUT_NCL && b->ndim >= 3u) {
        rows = (uint64_t)b->shape[0] * (uint64_t)b->shape[2];
    } else {
        uint32_t ch = litenpu_io_binding_logical_channels(b);
        if (ch == 0u) {
            return -1;
        }
        for (i = 0u; i < (uint32_t)b->ndim; ++i) {
            rows *= (uint64_t)b->shape[i];
        }
        if ((rows % (uint64_t)ch) != 0ULL) {
            return -1;
        }
        rows /= (uint64_t)ch;
    }
    if (rows == 0ULL || rows > 0xFFFFFFFFULL) {
        return -1;
    }
    *rows_out = (uint32_t)rows;
    return 0;
}

static inline int litenpu_io_binding_storage_bytes(const litenpu_pkg_io_binding_t *b, uint32_t *out_bytes)
{
    uint8_t kind;
    uint32_t rows = 0u;
    uint32_t ch;
    uint32_t elem;
    uint32_t rs;
    uint64_t storage;
    uint64_t logical;
    if (b == 0 || out_bytes == 0) {
        return -1;
    }
    kind = litenpu_io_binding_prepack_kind(b);
    if (kind == (uint8_t)LITENPU_IO_PREPACK_NONE) {
        *out_bytes = b->byte_size;
        return 0;
    }
    if (kind != (uint8_t)LITENPU_IO_PREPACK_CH_PAD_NHWC) {
        return -1;
    }
    if (b->dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        b->dtype != (uint8_t)LITENPU_DTYPE_UINT8) {
        return -1;
    }
    elem = litenpu_io_dtype_bytes(b->dtype);
    if (elem != 1u) {
        return -1;
    }
    if (litenpu_io_binding_logical_rows(b, &rows) != 0) {
        return -1;
    }
    ch = litenpu_io_binding_logical_channels(b);
    rs = b->row_stride_bytes;
    if (ch == 0u || rs < (ch * elem) || rows == 0u) {
        return -1;
    }
    logical = (uint64_t)rows * (uint64_t)ch * (uint64_t)elem;
    if ((uint64_t)b->byte_size != logical) {
        return -1;
    }
    storage = (uint64_t)rows * (uint64_t)rs;
    if (storage > 0xFFFFFFFFULL) {
        return -1;
    }
    *out_bytes = (uint32_t)storage;
    return 0;
}

#endif /* !LITENPU_PKG_IO_HELPERS_DEFINED */



/*
 * `litenpu_pkg_header_t.flags` layout (package ABI v4/v5): [7:0]=required_features, [15:8]=simd_k
 * (0 = unspecified / wildcard, 1..127), [31:16]=required_onchip_kb.
 */
#ifndef LITENPU_PKG_FLAGS_FEATURES_MASK
#define LITENPU_PKG_FLAGS_FEATURES_MASK   0xFFu
#define LITENPU_PKG_FLAGS_SIMD_K_SHIFT    8u
#define LITENPU_PKG_FLAGS_SIMD_K_MASK     0xFFu
#define LITENPU_PKG_FLAGS_ONCHIP_KB_SHIFT 16u
#define LITENPU_PKG_FLAGS_ONCHIP_KB_MASK  0xFFFFu
#define LITENPU_PKG_REQUIRED_FEATURES(flags) ((uint32_t)(flags) & LITENPU_PKG_FLAGS_FEATURES_MASK)
#define LITENPU_PKG_SIMD_K(flags)            (((uint32_t)(flags) >> LITENPU_PKG_FLAGS_SIMD_K_SHIFT) & LITENPU_PKG_FLAGS_SIMD_K_MASK)
#define LITENPU_PKG_REQUIRED_ONCHIP_KB(flags) (((uint32_t)(flags) >> LITENPU_PKG_FLAGS_ONCHIP_KB_SHIFT) & LITENPU_PKG_FLAGS_ONCHIP_KB_MASK)
#define LITENPU_PKG_MAX_IO_BINDINGS       127u
#endif

/* Result codes of `litenpu_pkg_layout64()` (callers map them to `LITENPU_ERR_*`). */
#define LITENPU_PKG_LAYOUT_OK        0
#define LITENPU_PKG_LAYOUT_BOUNDS   (-1) /* weights/epilogue blob overlaps the layer table */
#define LITENPU_PKG_LAYOUT_TRUNCATED (-2) /* io_cnt > 127 or total size exceeds 32 bits */

/*
 * Canonical package layout rule (shared with `litenpu.common.package_expected_bytes`, the packer, the golden
 * emulator and the bare-metal runtime); all arithmetic is 64-bit:
 *   base_end    = max(64 + num_layers*64, weights_offset + weights_bytes, epilogue_offset + epilogue_bytes)
 *   trailer_off = align_up(base_end, 64)
 *   io_cnt      = (uint8_t)reserved_u8   (<= 127)
 *   total_bytes = trailer_off + io_cnt*64            (payload CRC32 covers [64, total_bytes))
 */
static inline int litenpu_pkg_layout64(
    const litenpu_pkg_header_t *hdr,
    uint64_t                   *trailer_off_out,
    uint32_t                   *io_cnt_out,
    uint64_t                   *total_bytes_out)
{
    uint64_t layers_end = 64ULL + ((uint64_t)hdr->num_layers * 64ULL);
    uint64_t w_end      = (uint64_t)hdr->weights_offset  + (uint64_t)hdr->weights_bytes;
    uint64_t epi_end    = (uint64_t)hdr->epilogue_offset + (uint64_t)hdr->epilogue_bytes;
    uint64_t base_end   = layers_end;
    uint64_t trailer_off;
    uint32_t io_cnt;
    uint64_t total;

    if ((hdr->weights_bytes  != 0u && (uint64_t)hdr->weights_offset  < layers_end) ||
        (hdr->epilogue_bytes != 0u && (uint64_t)hdr->epilogue_offset < layers_end)) {
        return LITENPU_PKG_LAYOUT_BOUNDS;
    }
    if (w_end > base_end) {
        base_end = w_end;
    }
    if (epi_end > base_end) {
        base_end = epi_end;
    }
    trailer_off = (base_end + 63ULL) & ~63ULL;
    io_cnt      = (uint32_t)(uint8_t)hdr->reserved_u8;
    if (io_cnt > LITENPU_PKG_MAX_IO_BINDINGS) {
        return LITENPU_PKG_LAYOUT_TRUNCATED;
    }
    total = trailer_off + ((uint64_t)io_cnt * 64ULL);
    if (total > 0xFFFFFFFFULL) {
        return LITENPU_PKG_LAYOUT_TRUNCATED;
    }
    if (trailer_off_out != 0) {
        *trailer_off_out = trailer_off;
    }
    if (io_cnt_out != 0) {
        *io_cnt_out = io_cnt;
    }
    if (total_bytes_out != 0) {
        *total_bytes_out = total;
    }
    return LITENPU_PKG_LAYOUT_OK;
}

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
    return (((uint32_t)in_space     & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_IN_SPACE_SHIFT)     |
           (((uint32_t)weight_space & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_WEIGHT_SPACE_SHIFT) |
           (((uint32_t)epi_space    & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_EPI_SPACE_SHIFT)    |
           (((uint32_t)out_space    & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_OUT_SPACE_SHIFT)    |
           (((uint32_t)in2_space    & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_IN2_SPACE_SHIFT)    |
           (((uint32_t)lut_space    & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_LUT_SPACE_SHIFT)    |
           ((irq_fence != 0u) ? LITENPU_W15_IRQ_FENCE : 0u)                                            |
           (((uint32_t)op_space_id  & LITENPU_W15_SPACE_MASK)       << LITENPU_W15_OP_SPACE_ID_SHIFT)  |
           (((uint32_t)desc_opcode  & LITENPU_W15_DESC_OPCODE_MASK) << LITENPU_W15_DESC_OPCODE_SHIFT);
}

#endif /* !LITENPU_ABI_H */

#define LITENPU_OP_SET_BASE  ((uint8_t)LITENPU_DESC_OP_SET_BASE)
#define LITENPU_OP_NOP_FENCE ((uint8_t)LITENPU_DESC_OP_NOP_FENCE)

#ifndef LITENPU_HAL_H

/* `TileEngine` `flags.op_mode` (`bits[7:3]`, matches `litenpu.common.HWOpMode`) */
typedef enum {
    LITENPU_HW_OP_GEMM         = 0,
    LITENPU_HW_OP_DW_CONV      = 1,
    LITENPU_HW_OP_MAXPOOL      = 2,
    LITENPU_HW_OP_AVGPOOL      = 3,
    LITENPU_HW_OP_ELEMWISE_ADD = 4,
    LITENPU_HW_OP_ELEMWISE_MUL = 5,
    LITENPU_HW_OP_LUT_ACT      = 6,
    LITENPU_HW_OP_DMA_2D_OP    = 7,
    LITENPU_HW_OP_TRANSPOSE_2D = 8,
    LITENPU_HW_OP_BMM_DYN      = 9,
    LITENPU_HW_OP_LAYERNORM    = 10,
    LITENPU_HW_OP_RMSNORM      = 11,
    LITENPU_HW_OP_ROW_SOFTMAX  = 12
} litenpu_hw_op_mode_t;

/* `DMA_2D_OP` sub-modes (`window_cfg[7:0]`, matches `litenpu.common.DMAOpSubMode`) */
typedef enum {
    LITENPU_DMA_OP_COPY_2D     = 0,
    LITENPU_DMA_OP_FILL_CONST  = 1,
    LITENPU_DMA_OP_RESIZE_NN   = 2,
    LITENPU_DMA_OP_GATHER_ROWS = 3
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

LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t)     == 64u, hw_tile_desc_must_be_64_bytes);
LITENPU_STATIC_ASSERT(sizeof(litenpu_channel_epilogue_t) == 12u, channel_epilogue_must_be_12_bytes);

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
    return (accum_init     ? LITENPU_FLAG_ACCUM_INIT     : 0u) |
           (accum_out      ? LITENPU_FLAG_ACCUM_OUT      : 0u) |
           (per_channel    ? LITENPU_FLAG_PER_CHANNEL    : 0u) |
           (((uint32_t)op_mode   & LITENPU_FLAG_OP_MODE_MASK)   << LITENPU_FLAG_OP_MODE_SHIFT)   |
           (((uint32_t)in_dtype  & LITENPU_FLAG_IN_DTYPE_MASK)  << LITENPU_FLAG_IN_DTYPE_SHIFT)  |
           (((uint32_t)w_dtype   & LITENPU_FLAG_W_DTYPE_MASK)   << LITENPU_FLAG_W_DTYPE_SHIFT)   |
           (((uint32_t)m_valid   & LITENPU_FLAG_M_VALID_MASK)   << LITENPU_FLAG_M_VALID_SHIFT)   |
           (((uint32_t)out_dtype & LITENPU_FLAG_OUT_DTYPE_MASK) << LITENPU_FLAG_OUT_DTYPE_SHIFT) |
           (fused_lut      ? LITENPU_FLAG_FUSED_LUT      : 0u) |
           (asym_w_zp      ? LITENPU_FLAG_ASYM_W_ZP      : 0u) |
           (modifier_flag  ? LITENPU_FLAG_MODIFIER       : 0u) |
           (spatial_im2col ? LITENPU_FLAG_SPATIAL_IM2COL : 0u);
}

static inline uint32_t litenpu_pack_quant_cfg_word(
    uint8_t  out_zp_raw,
    uint8_t  clamp_min_raw,
    uint8_t  clamp_max_raw,
    bool     reuse_epi,
    bool     sp_cache_reset,
    bool     tile_blocked_in,
    bool     reuse_lut)
{
    return ((uint32_t)out_zp_raw    << LITENPU_QUANT_OUT_ZP_SHIFT)    |
           ((uint32_t)clamp_min_raw << LITENPU_QUANT_CLAMP_MIN_SHIFT) |
           ((uint32_t)clamp_max_raw << LITENPU_QUANT_CLAMP_MAX_SHIFT) |
           (reuse_epi       ? LITENPU_QUANT_REUSE_EPI       : 0u)     |
           (sp_cache_reset  ? LITENPU_QUANT_SP_CACHE_RESET  : 0u)     |
           (tile_blocked_in ? LITENPU_QUANT_TILE_BLOCKED_IN : 0u)     |
           (reuse_lut       ? LITENPU_QUANT_REUSE_LUT       : 0u);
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
    return (((uint32_t)kh & 0x0Fu) << 28) |
           (((uint32_t)kw & 0x0Fu) << 24) |
           (((uint32_t)sh & 0x0Fu) << 20) |
           (((uint32_t)sw & 0x0Fu) << 16) |
           (((uint32_t)dh & 0x0Fu) << 12) |
           (((uint32_t)dw & 0x0Fu) << 8)  |
           ((uint32_t)aux_mode & 0xFFu);
}

static inline uint32_t litenpu_pack_pad_zp_cfg_word(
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

static inline void litenpu_hw_desc_zero(litenpu_hw_tile_desc_t *desc)
{
    uint32_t *w = &desc->flags;
    size_t i;
    for (i = 0u; i < LITENPU_HW_DESC_WORDS; ++i) {
        w[i] = 0u;
    }
}

static inline void litenpu_hw_desc_make_set_base(
    litenpu_hw_tile_desc_t *desc,
    uint8_t                 space_id,
    uint64_t                base_addr64,
    bool                    irq_fence)
{
    litenpu_hw_desc_zero(desc);
    desc->in_base        = (uint32_t)(base_addr64 & 0xFFFFFFFFULL);
    desc->weight_base    = (uint32_t)((base_addr64 >> 32) & 0xFFFFFFFFULL);
    desc->addr_space_cfg = litenpu_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence ? 1u : 0u,
        space_id,
        (uint8_t)LITENPU_DESC_OP_SET_BASE
    );
}

static inline void litenpu_hw_desc_make_nop_fence(
    litenpu_hw_tile_desc_t *desc,
    bool                    irq_fence)
{
    litenpu_hw_desc_zero(desc);
    desc->addr_space_cfg = litenpu_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence ? 1u : 0u,
        0u,
        (uint8_t)LITENPU_DESC_OP_NOP_FENCE
    );
}

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_HW_REGS_H */
