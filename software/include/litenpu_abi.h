/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Binary ABI definitions shared between Python packer (`litenpu/common.py`) and
 * VexRiscv bare-metal C runtime (`litenpu/software/`).
 */

#ifndef LITENPU_ABI_H
#define LITENPU_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_PKG_MAGIC
#define LITENPU_PKG_MAGIC           0x4E4E584Cu /* "LXNN" */
#endif
/*
 * Two independent ABI versions:
 *   LITENPU_HW_ABI_VERSION  = hardware `CAPS0[31:24]` ABI (tile engine / CSR / HWTileDesc layout). Fixed by RTL (3).
 *   LITENPU_ABI_VERSION     = legacy alias of the HW ABI; used ONLY for CSR / hw-caps comparisons.
 *   LITENPU_PKG_ABI_VERSION = model package binary layout ABI (v6-only; 128B `lp_pkg_v6_header_t` +
 *                             section directory per `spec/plan_contract.json`).
 */
#ifndef LITENPU_HW_ABI_VERSION
#define LITENPU_HW_ABI_VERSION      3u
#endif
#ifndef LITENPU_ABI_VERSION
#define LITENPU_ABI_VERSION         LITENPU_HW_ABI_VERSION
#endif
#ifndef LITENPU_PKG_ABI_VERSION
#define LITENPU_PKG_ABI_VERSION     6u
#endif
#ifndef LITENPU_ALIGN_BYTES
#define LITENPU_ALIGN_BYTES         64u
#endif
#ifndef LITENPU_PHYS_ADDR_BITS
#define LITENPU_PHYS_ADDR_BITS      48u
#endif
#ifndef LITENPU_DMA_TIMEOUT_DEFAULT
#define LITENPU_DMA_TIMEOUT_DEFAULT 0x00100000u
#endif

/* 3-bit logical address space identifier (`0..7`) in `HWTileDesc` `w15` (`addr_space_cfg`) */
#ifndef LITENPU_ADDR_SPACE_ID_T_DEFINED
#define LITENPU_ADDR_SPACE_ID_T_DEFINED
typedef enum {
    LITENPU_SPACE_RAW     = 0, /* `BASE_REG[0]` (default 0, raw physical offset) */
    LITENPU_SPACE_WEIGHTS = 1, /* Resident model weights / parameter tables */
    LITENPU_SPACE_ARENA   = 2, /* Dynamic activation scratch arena */
    LITENPU_SPACE_INPUT   = 3, /* Primary input buffer */
    LITENPU_SPACE_OUTPUT  = 4, /* Primary output buffer */
    LITENPU_SPACE_AUX_KV  = 5, /* Auxiliary / persistent KV-Cache state space */
    LITENPU_SPACE_LUT     = 6, /* Lookup table / auxiliary parameter space */
    LITENPU_SPACE_ONCHIP  = 7  /* On-Chip synchronous BRAM `OnChipArenaScratchpad` */
} litenpu_addr_space_id_t;
#endif

/* 4-bit hardware descriptor opcode in `w15[31:28]` (`HWTileDesc.addr_space_cfg`) */
#ifndef LITENPU_DESC_OPCODE_T_DEFINED
#define LITENPU_DESC_OPCODE_T_DEFINED
typedef enum {
    LITENPU_DESC_OP_TILE      = 0x0, /* Execute standard 64B `TileEngine` operator descriptor */
    LITENPU_DESC_OP_SET_BASE  = 0x1, /* Inline 64-bit `BASE_REG[op_space_id]` update + cache invalidate */
    LITENPU_DESC_OP_NOP_FENCE = 0x2  /* No-op barrier pseudo-descriptor (`rptr++`, optional `IRQ_FENCE`) */
} litenpu_desc_opcode_t;
#endif

/* `CommandRing v2` ring order limits & default */
#ifndef LITENPU_CMDQ_MIN_RING_ORDER
#define LITENPU_CMDQ_MIN_RING_ORDER     5u  /* 2^5  = 32 descriptors (2 KiB) */
#define LITENPU_CMDQ_MAX_RING_ORDER     16u /* 2^16 = 65536 descriptors (4 MiB) */
#define LITENPU_CMDQ_DEFAULT_RING_ORDER 10u /* 2^10 = 1024 descriptors (64 KiB) */
#endif

/* Standard W1C `irq_status` / `irq_enable` bit definitions */
#ifndef LITENPU_IRQ_FENCE_DONE
#define LITENPU_IRQ_FENCE_DONE          (1u << 0)
#define LITENPU_IRQ_ERR_HALT            (1u << 1)
#endif

/* `topology_info` (`HW_TOPOLOGY`) read-only self-describing CSR layout */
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

/* `HWTileDesc` Word 15 (`addr_space_cfg`) bitfield constants */
#ifndef LITENPU_W15_IN_SPACE_SHIFT
#define LITENPU_W15_IN_SPACE_SHIFT     0u
#define LITENPU_W15_WEIGHT_SPACE_SHIFT 3u
#define LITENPU_W15_EPI_SPACE_SHIFT    6u
#define LITENPU_W15_OUT_SPACE_SHIFT    9u
#define LITENPU_W15_IN2_SPACE_SHIFT    12u
#define LITENPU_W15_LUT_SPACE_SHIFT    15u
#define LITENPU_W15_SPACE_MASK         0x7u
#define LITENPU_W15_IRQ_FENCE          (1u << 24)
#define LITENPU_W15_OP_SPACE_ID_SHIFT  25u
#define LITENPU_W15_DESC_OPCODE_SHIFT  28u
#define LITENPU_W15_DESC_OPCODE_MASK   0xFu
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
#endif

#ifndef LITENPU_PAD64_MIN_STRIDE
#define LITENPU_PAD64_MIN_STRIDE   1024u
#define LITENPU_PAD64_CONFLICT_MOD 512u
#define LITENPU_PAD64_EXTRA_BYTES  64u
#endif

/* Explicit data types (matches litenpu.common.DType) */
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

/* Operator codes (matches litenpu.common.OpType) */
#ifndef LITENPU_OP_T_DEFINED
#define LITENPU_OP_T_DEFINED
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
#endif

/* Deterministic operator sub-mode / attribute constants (`0x1D..0x29`) */
#ifndef LITENPU_REDUCE_MODE_MEAN
#define LITENPU_REDUCE_MODE_MEAN          0u
#define LITENPU_REDUCE_MODE_MAX           1u
#define LITENPU_REDUCE_MODE_MIN           2u
#define LITENPU_REDUCE_MODE_SUM           3u
#endif

#ifndef LITENPU_RESIZE_MODE_BILINEAR
#define LITENPU_RESIZE_MODE_BILINEAR      1u
#define LITENPU_RESIZE_COORD_HALF_PIXEL   0u
#define LITENPU_RESIZE_COORD_ALIGN_CORNERS 2u
#define LITENPU_RESIZE_COORD_ASYMMETRIC   4u
#endif

#ifndef LITENPU_PAD_MODE_CONSTANT
#define LITENPU_PAD_MODE_CONSTANT         0u
#define LITENPU_PAD_MODE_EDGE             1u
#define LITENPU_PAD_MODE_REFLECT          2u
#endif

#ifndef LITENPU_D2S_FLAG_CRD
#define LITENPU_D2S_FLAG_CRD              1u
#define LITENPU_D2S_FLAG_S2D              2u
#endif

/* Fused activation / clamp modes (matches litenpu.common.ActType) */
#ifndef LITENPU_ACT_T_DEFINED
#define LITENPU_ACT_T_DEFINED
typedef enum {
    LITENPU_ACT_NONE  = 0,
    LITENPU_ACT_RELU  = 1,
    LITENPU_ACT_RELU6 = 2,
    LITENPU_ACT_CLAMP = 3
} litenpu_act_t;
#endif

/* Hardware capability feature bits & composite presets (matches litenpu.common.HWFeature) */
#ifndef LITENPU_FEAT_CORE_BASE
#define LITENPU_FEAT_CORE_BASE   0x00u
#define LITENPU_FEAT_POINTWISE   (1u << 0)
#define LITENPU_FEAT_SPATIAL2D   (1u << 1)
#define LITENPU_FEAT_TRANSFORMER (1u << 2)
#define LITENPU_FEAT_LOWBIT      (1u << 3)

#define LITENPU_FEAT_CNN         (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D)
#define LITENPU_FEAT_SEQ_TF      (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_VIT         (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_FULL        (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_LOWBIT)
#endif

/* Model package loading sources (matches litenpu.common.ModelSource) */
typedef enum {
    LITENPU_SOURCE_EMBEDDED_C_ARRAY = 0,
    LITENPU_SOURCE_HOST_UPLOAD      = 1,
    LITENPU_SOURCE_SPI_FLASH_MMAP   = 2,
    LITENPU_SOURCE_SDCARD_FAT32     = 3
} litenpu_model_source_t;

/* 12-byte per-output-channel requantization record in epilogue table */
#ifndef LITENPU_CHANNEL_EPILOGUE_T_DEFINED
#define LITENPU_CHANNEL_EPILOGUE_T_DEFINED
typedef struct __attribute__((packed)) {
    int32_t  effective_bias;
    int32_t  mult;
    uint8_t  rshift;
    int8_t   w_zp;
    uint8_t  reserved[2];
} litenpu_channel_epilogue_t;
#endif

/* Package ABI version check: v6-only single supported version */
#ifndef LITENPU_PKG_ABI_SUPPORTED_DEFINED
#define LITENPU_PKG_ABI_SUPPORTED_DEFINED
static inline int litenpu_pkg_abi_supported(uint32_t abi_version)
{
    return (abi_version == LITENPU_PKG_ABI_VERSION) ? 1 : 0;
}
#endif

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(litenpu_channel_epilogue_t) == 12, "litenpu_channel_epilogue_t must be 12 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ABI_H */
