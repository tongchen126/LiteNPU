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
 *   LITENPU_PKG_ABI_VERSION = `litenpu_pkg_header_t.abi_version` (model package binary layout).
 *                             v4: `reserved_u8` = num_io_bindings, `flags[15:8]` = simd_k,
 *                             unified trailer rule (see `litenpu_pkg_header_t`).
 *                             v5: adds input-prepack metadata in `litenpu_pkg_io_binding_t.reserved[1..3]`.
 */
#ifndef LITENPU_HW_ABI_VERSION
#define LITENPU_HW_ABI_VERSION      3u
#endif
#ifndef LITENPU_ABI_VERSION
#define LITENPU_ABI_VERSION         LITENPU_HW_ABI_VERSION
#endif
#ifndef LITENPU_PKG_ABI_VERSION
#define LITENPU_PKG_ABI_VERSION     5u
#endif
#ifndef LITENPU_PKG_ABI_VERSION_MIN
#define LITENPU_PKG_ABI_VERSION_MIN 4u /* v4 packages still supported (graph CPU PAD fallback) */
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

/* `litenpu_layer_desc_t.out_dtype` (`uint16`) high bits `[15:13]` selecting `LITENPU_SPACE_ONCHIP` */
#ifndef LITENPU_LAYER_SPACE_IN_ONCHIP
#define LITENPU_LAYER_SPACE_IN_ONCHIP  (1u << 13)
#define LITENPU_LAYER_SPACE_IN2_ONCHIP (1u << 14)
#define LITENPU_LAYER_SPACE_OUT_ONCHIP (1u << 15)
#endif

#ifndef LITENPU_PAD64_MIN_STRIDE
#define LITENPU_PAD64_MIN_STRIDE   1024u
#define LITENPU_PAD64_CONFLICT_MOD 512u
#define LITENPU_PAD64_EXTRA_BYTES  64u
#endif

#define LITENPU_JOB_MAGIC       0x424A584Cu /* "LXJB" */
#define LITENPU_JOB_ABI_VERSION 2u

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

/* Layer flags (matches litenpu.common.LayerFlags) */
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

/* `LayerDesc.reserved0` auxiliary bit on `ELEMWISE_ADD / ELEMWISE_MUL / BATCHED_MATMUL` */
#ifndef LITENPU_R0_PAD64_IN2
#define LITENPU_R0_PAD64_IN2               (1u << 0)
#endif

/* `LayerDesc.reserved0` causal mask bit on `LITENPU_OP_SOFTMAX` (`aux_u16` = `c_valid_base`) */
#ifndef LITENPU_SOFTMAX_R0_CAUSAL_MASK
#define LITENPU_SOFTMAX_R0_CAUSAL_MASK     (1u << 0)
#endif

/* `LayerDesc.reserved0` source-location flags on `LITENPU_OP_GATHER` */
#ifndef LITENPU_GATHER_R0_WEIGHT_TABLE
#define LITENPU_GATHER_R0_WEIGHT_TABLE     (1u << 0)
#define LITENPU_GATHER_R0_CONST_INDICES    (1u << 1)
#endif

/* LayerDesc `reserved5` (`sub_flags`) bits */
#ifndef LITENPU_SUBFLAG_IN2_UINT8
#define LITENPU_SUBFLAG_IN2_UINT8         (1u << 0)
#define LITENPU_SUBFLAG_STRIDED_IN2       (1u << 1)
#define LITENPU_SUBFLAG_PRE_LUT_UINT8     (1u << 2)
#define LITENPU_SUBFLAG_POOL_EXCLUDE_PAD  (1u << 3)
#define LITENPU_SUBFLAG_AXIS_H            (1u << 4)
#define LITENPU_SUBFLAG_AXIS_W            (1u << 5)
#define LITENPU_SUBFLAG_FLAT_STREAM       (1u << 6)
#define LITENPU_SUBFLAG_DECONV_INTERLEAVE (1u << 7)
#endif

/* `LayerDesc.reserved0` sub-op codes for `LITENPU_OP_TRANSPOSE_2D` */
#ifndef LITENPU_TRANSPOSE_SUBOP_MAT2D
#define LITENPU_TRANSPOSE_SUBOP_MAT2D    0u
#define LITENPU_TRANSPOSE_SUBOP_SWAP_MID 1u
#endif

/* Model package loading sources (matches litenpu.common.ModelSource) */
typedef enum {
    LITENPU_SOURCE_EMBEDDED_C_ARRAY = 0,
    LITENPU_SOURCE_HOST_UPLOAD      = 1,
    LITENPU_SOURCE_SPI_FLASH_MMAP   = 2,
    LITENPU_SOURCE_SDCARD_FAT32     = 3,
    LITENPU_SOURCE_SERIAL_UART      = 4
} litenpu_model_source_t;

/* Framed runtime UART hot-load & scheduler control protocol ("LXSL") constants */
#define LITENPU_SERIAL_SYNC             0x4C58534Cu /* "LXSL" */
#define LITENPU_SERIAL_CMD_PING         0x01u
#define LITENPU_SERIAL_CMD_LOAD_PKG     0x02u
#define LITENPU_SERIAL_CMD_LOAD_IN      0x03u
#define LITENPU_SERIAL_CMD_RUN          0x04u
#define LITENPU_SERIAL_ACK              0x06u
#define LITENPU_SERIAL_CMD_WRITE_MEM    0x10u
#define LITENPU_SERIAL_CMD_READ_MEM     0x11u
#define LITENPU_SERIAL_CMD_ADD_JOB      0x12u
#define LITENPU_SERIAL_CMD_REMOVE_JOB   0x13u
#define LITENPU_SERIAL_CMD_QUERY_STATUS 0x14u
#define LITENPU_SERIAL_CMD_SET_TABLE    0x15u
#define LITENPU_SERIAL_NAK              0x15u
#define LITENPU_SERIAL_CMD_REBOOT       0x1Fu
#define LITENPU_SERIAL_CMD_REPLY        0x80u

/* Job scheduler slot states (matches litenpu.common.JobState) */
typedef enum {
    LITENPU_JOB_FREE      = 0,
    LITENPU_JOB_WRITING   = 1,
    LITENPU_JOB_PENDING   = 2,
    LITENPU_JOB_RUNNING   = 3,
    LITENPU_JOB_DONE      = 4,
    LITENPU_JOB_ERROR     = 5,
    LITENPU_JOB_CANCELLED = 6
} litenpu_job_state_t;

/* Job descriptor flags (matches litenpu.common.JobFlags) */
#define LITENPU_JOB_FLAG_NONE        0u
#define LITENPU_JOB_FLAG_AUTO_FREE   (1u << 0)
#define LITENPU_JOB_FLAG_NO_CMD_RING (1u << 1)
#define LITENPU_JOB_FLAG_MULTI_IO    (1u << 2) /* Job uses multi-input/output pointer tables (consumers added in later phases) */

/*
 * Scheduler console telemetry & profiling verbosity levels (matches litenpu.common.SchedDebugLevel):
 *   LITENPU_SCHED_DEBUG_SILENT  = Suppress all boot/stage/telemetry text output (pure binary LXSL)
 *   LITENPU_SCHED_DEBUG_INFO    = Default stage transitions, completion progress & bottleneck summary
 *   LITENPU_SCHED_DEBUG_PROFILE = Verbose per-layer shape, tile utilization & cycle/stall profiler
 */
#define LITENPU_SCHED_DEBUG_SILENT  0
#define LITENPU_SCHED_DEBUG_INFO    1
#define LITENPU_SCHED_DEBUG_PROFILE 2

#ifndef LITENPU_SCHED_DEBUG
#define LITENPU_SCHED_DEBUG LITENPU_SCHED_DEBUG_INFO
#endif

/*
 * `litenpu_pkg_header_t.flags` layout (matches litenpu.common.PackageHeader):
 *   [7:0]   required_features (`LITENPU_FEAT_*`, narrow 8-bit mask)
 *   [15:8]  simd_k the weights were packed for (0 = unspecified / wildcard, 1..127)
 *   [31:16] required_onchip_kb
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

/*
 * Include-order compatibility with `driver/include/internal/litenpu_package.h`: all shared
 * package structs are guarded together by `LITENPU_PKG_ABI_STRUCTS_DEFINED`.
 */
#ifndef LITENPU_PKG_ABI_STRUCTS_DEFINED
#define LITENPU_PKG_ABI_STRUCTS_DEFINED

/*
 * 64-byte package header (matches litenpu.common.PackageHeader; layer table follows at offset 64).
 *
 * Canonical package layout (one rule shared by packer, emulator, bare-metal runtime and driver):
 *   base_end    = max(64 + num_layers*64, weights_offset + weights_bytes, epilogue_offset + epilogue_bytes)
 *   trailer_off = align_up(base_end, 64)
 *   io_cnt      = (uint8_t)reserved_u8   (<= 127; 0 = legacy 1-in/1-out, no trailer)
 *   total_bytes = trailer_off + io_cnt * 64
 *   payload_crc32 = IEEE CRC32 over bytes [64, total_bytes)
 */
typedef struct __attribute__((packed)) {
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

/* 64-byte per-layer descriptor (matches litenpu.common.LayerDesc) */
typedef struct __attribute__((packed)) {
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

/* 12-byte per-output-channel requantization record in epilogue table */
typedef struct __attribute__((packed)) {
    int32_t  effective_bias;
    int32_t  mult;
    uint8_t  rshift;
    int8_t   w_zp;
    uint8_t  reserved[2];
} litenpu_channel_epilogue_t;

/* 64-byte Multi-IO package trailer binding descriptor (matches `litenpu.common.PackageIOBinding`) */
typedef struct __attribute__((packed)) {
    uint8_t  direction;
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;         /* logical external tensor bytes (v5; padded input storage is derived) */
    uint32_t row_stride_bytes;  /* internal row stride bytes (padded channel stride when prepack_kind != NONE) */
    float    scale;
    uint32_t shape[4];
    char     name[24];
    uint8_t  reserved[4]; /* [0]=layout, [1]=prepack_kind, [2]=prepack_pad_value, [3]=prepack_flags */
} litenpu_pkg_io_binding_t;

#endif /* !LITENPU_PKG_ABI_STRUCTS_DEFINED */

/* Multi-IO package trailer directions, layouts & reserved/prepack byte assignments */
#if !defined(LITENPU_IO_DIR_DEFINED) && !defined(LITENPU_IO_DIR_INPUT)
#define LITENPU_IO_DIR_INPUT       0u
#define LITENPU_IO_DIR_OUTPUT      1u
#define LITENPU_IO_DIR_STATE_INOUT 2u
#endif

#ifndef LITENPU_IO_LAYOUT_RAW
#define LITENPU_IO_LAYOUT_RAW      (0u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCHW
#define LITENPU_IO_LAYOUT_NCHW     (1u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCL
#define LITENPU_IO_LAYOUT_NCL      (2u)
#endif
#ifndef LITENPU_IO_LAYOUT_NHWC
#define LITENPU_IO_LAYOUT_NHWC     (3u)
#endif
#ifndef LITENPU_IO_LAYOUT_LOGICAL
#define LITENPU_IO_LAYOUT_LOGICAL  (4u)
#endif

/* ABI v5 `PackageIOBinding.reserved[0..3]` byte assignments */
#ifndef LITENPU_IO_RESERVED_LAYOUT
#define LITENPU_IO_RESERVED_LAYOUT        0u
#define LITENPU_IO_RESERVED_PREPACK_KIND  1u
#define LITENPU_IO_RESERVED_PREPACK_PAD   2u
#define LITENPU_IO_RESERVED_PREPACK_FLAGS 3u
#endif

/* ABI v5 input-prepack kinds (`reserved[1]`; v4 records decode as 0 = NONE) */
#ifndef LITENPU_IO_PREPACK_NONE
#define LITENPU_IO_PREPACK_NONE        0u
#define LITENPU_IO_PREPACK_CH_PAD_NHWC 1u /* logical rows [rows, C] -> padded rows [rows, row_stride_bytes], pad byte */
#endif

#ifndef LITENPU_PKG_IO_HELPERS_DEFINED
#define LITENPU_PKG_IO_HELPERS_DEFINED

/* Package ABI / IO-Binding Prepack Helpers ----------------------------------------------------- */

static inline int litenpu_pkg_abi_supported(uint32_t abi_version)
{
    return (abi_version >= LITENPU_PKG_ABI_VERSION_MIN &&
            abi_version <= LITENPU_PKG_ABI_VERSION) ? 1 : 0;
}

static inline uint32_t litenpu_io_dtype_bytes(uint8_t dtype)
{
    switch (dtype) {
    case 1u: /* INT8 */
    case 2u: /* UINT8 */
    case 5u: /* INT4 (packed, 1 byte per 2 elems; not prepack target) */
    case 6u: /* UINT4 */
        return 1u;
    case 3u: /* INT16 */
    case 7u: /* FP16 */
    case 8u: /* BF16 */
        return 2u;
    case 4u: /* INT32 */
    case 9u: /* FP32 */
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

/* Returns 0 on success and writes logical row count to `rows_out`. */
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

/*
 * Return bytes occupied by a binding in the internal arena/staging buffer (0 = ok).
 * No-prepack: equals logical `byte_size`; CH_PAD_NHWC: `rows * row_stride_bytes`.
 */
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

/* 64-byte DDR job scheduler table header (matches litenpu.common.JobTableHeader; slots at offset 64) */
typedef struct __attribute__((packed)) {
    uint32_t magic;               /*  0: 0x424A584C ("LXJB") */
    uint32_t abi_version;         /*  4: 2 */
    uint32_t capacity;            /*  8: Number of 64B job slots at byte offset 64 */
    int32_t  boot_pending;        /* 12: Pre-staged pending jobs on boot (moved to sched_pending CSR once) */
    uint32_t default_arena_addr;  /* 16: Default 64B-aligned DDR arena address */
    uint32_t default_arena_bytes; /* 20: Default arena size in bytes */
    int32_t  active_slot;         /* 24: Currently RUNNING slot index (-1 when idle) */
    int32_t  active_job_id;       /* 28: Currently RUNNING job_id (-1 when idle) */
    uint32_t next_seq;            /* 32: Monotonic FIFO sequence counter */
    uint32_t completed_jobs;      /* 36: Cumulative DONE count */
    uint32_t failed_jobs;         /* 40: Cumulative ERROR count */
    uint32_t cancelled_jobs;      /* 44: Cumulative CANCELLED count */
    uint32_t flags;               /* 48: Reserved flags */
    uint32_t reserved0;           /* 52 */
    uint32_t reserved1;           /* 56 */
    uint32_t reserved2;           /* 60 */
} litenpu_job_table_t;

/* 64-byte per-job scheduler slot descriptor (matches litenpu.common.JobDesc) */
typedef struct __attribute__((packed)) {
    uint32_t job_id;          /*  0: Caller job identifier */
    uint8_t  state;           /*  4: litenpu_job_state_t */
    int8_t   priority;        /*  5: Higher priority runs first; ties FIFO by submit_seq */
    uint16_t flags;           /*  6: LITENPU_JOB_FLAG_* */
    uint32_t submit_seq;      /*  8: Assigned monotonic sequence number */
    uint32_t pkg_addr;        /* 12: 64B-aligned DDR address of litenpu_pkg.bin */
    uint32_t pkg_bytes;       /* 16: Package buffer bytes (bound for validation/CRC; must be >= 64, 0 is rejected with PKG_TRUNCATED) */
    uint32_t input_addr;      /* 20: Input tensor DDR address */
    uint32_t output_addr;     /* 24: Output tensor DDR address */
    uint32_t arena_addr;      /* 28: Per-job 64B-aligned arena address (0 = use table default) */
    uint32_t arena_bytes;     /* 32: Per-job arena bytes (0 = use table default) */
    uint32_t max_k_chunk;     /* 36: Optional K-chunk override (0 = default) */
    int32_t  result_rc;       /* 40: Completion return code */
    uint32_t cpu_cycles;      /* 44: Elapsed soft-core cycles */
    uint64_t hw_cycles;       /* 48: Elapsed TileEngine cycles */
    uint64_t hw_stall_cycles; /* 56: Elapsed TileEngine stall cycles */
} litenpu_job_desc_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(litenpu_pkg_header_t)       == 64, "litenpu_pkg_header_t must be 64 bytes");
_Static_assert(sizeof(litenpu_layer_desc_t)       == 64, "litenpu_layer_desc_t must be 64 bytes");
_Static_assert(sizeof(litenpu_channel_epilogue_t) == 12, "litenpu_channel_epilogue_t must be 12 bytes");
_Static_assert(sizeof(litenpu_pkg_io_binding_t)   == 64, "litenpu_pkg_io_binding_t must be 64 bytes");
_Static_assert(sizeof(litenpu_job_table_t)        == 64, "litenpu_job_table_t must be 64 bytes");
_Static_assert(sizeof(litenpu_job_desc_t)         == 64, "litenpu_job_desc_t must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ABI_H */
