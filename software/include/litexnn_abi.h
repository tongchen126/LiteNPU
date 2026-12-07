/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Binary ABI definitions shared between Python packer (`litexnn/common.py`) and
 * VexRiscv bare-metal C runtime (`litexnn/software/`).
 */

#ifndef LITEXNN_ABI_H
#define LITEXNN_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LITEXNN_PKG_MAGIC       0x4E4E584Cu /* "LXNN" */
#define LITEXNN_ABI_VERSION     2u
#define LITEXNN_ALIGN_BYTES     64u

#define LITEXNN_ONCHIP_DMA_FLAG    0x80000000u
#define LITEXNN_ONCHIP_OFFSET_MASK 0x7FFFFFFFu

#define LITEXNN_PAD64_MIN_STRIDE   1024u
#define LITEXNN_PAD64_CONFLICT_MOD 512u
#define LITEXNN_PAD64_EXTRA_BYTES  64u

#define LITEXNN_JOB_MAGIC       0x424A584Cu /* "LXJB" */
#define LITEXNN_JOB_ABI_VERSION 2u

/* Explicit data types (matches litexnn.common.DType) */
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

/* Operator codes (matches litexnn.common.OpType) */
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
    LITEXNN_OP_RMSNORM           = 0x21
} litexnn_op_t;

/* Fused activation / clamp modes (matches litexnn.common.ActType) */
typedef enum {
    LITEXNN_ACT_NONE  = 0,
    LITEXNN_ACT_RELU  = 1,
    LITEXNN_ACT_RELU6 = 2,
    LITEXNN_ACT_CLAMP = 3
} litexnn_act_t;

/* Hardware capability feature bits & composite presets (matches litexnn.common.HWFeature) */
#define LITEXNN_FEAT_CORE_BASE   0x00u
#define LITEXNN_FEAT_POINTWISE   (1u << 0)
#define LITEXNN_FEAT_SPATIAL2D   (1u << 1)
#define LITEXNN_FEAT_TRANSFORMER (1u << 2)
#define LITEXNN_FEAT_LOWBIT      (1u << 3)

#define LITEXNN_FEAT_CNN         (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D)
#define LITEXNN_FEAT_SEQ_TF      (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_TRANSFORMER)
#define LITEXNN_FEAT_VIT         (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D | LITEXNN_FEAT_TRANSFORMER)
#define LITEXNN_FEAT_FULL        (LITEXNN_FEAT_POINTWISE | LITEXNN_FEAT_SPATIAL2D | LITEXNN_FEAT_TRANSFORMER | LITEXNN_FEAT_LOWBIT)

/* Layer flags (matches litexnn.common.LayerFlags) */
#define LITEXNN_LAYER_FLAG_HW_ACCEL        (1u << 0)
#define LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ (1u << 1)
#define LITEXNN_LAYER_FLAG_IM2COL_NEEDED   (1u << 2)
#define LITEXNN_LAYER_FLAG_IN_PLACE_ALIAS  (1u << 3)
#define LITEXNN_LAYER_FLAG_FUSED_LUT       (1u << 4)
#define LITEXNN_LAYER_FLAG_STRIDED_IN      (1u << 5)
#define LITEXNN_LAYER_FLAG_STRIDED_OUT     (1u << 6)
#define LITEXNN_LAYER_FLAG_BROADCAST_IN2   (1u << 7)
#define LITEXNN_LAYER_FLAG_ASYM_WEIGHT_ZP  (1u << 8)
#define LITEXNN_LAYER_FLAG_GROUP_QUANT     (1u << 9)
#define LITEXNN_LAYER_FLAG_TRANSPOSE_B     (1u << 10)
#define LITEXNN_LAYER_FLAG_SPATIAL_IM2COL  (1u << 11)
#define LITEXNN_LAYER_FLAG_PAD64_IN        (1u << 12)
#define LITEXNN_LAYER_FLAG_PAD64_OUT       (1u << 13)
#define LITEXNN_LAYER_FLAG_TILE_BLOCKED_IN  (1u << 14)
#define LITEXNN_LAYER_FLAG_TILE_BLOCKED_OUT (1u << 15)

/* `LayerDesc.reserved0` auxiliary bit on `ELEMWISE_ADD / ELEMWISE_MUL / BATCHED_MATMUL` */
#define LITEXNN_R0_PAD64_IN2               (1u << 0)

/* LayerDesc `reserved5` (`sub_flags`) bits */
#define LITEXNN_SUBFLAG_IN2_UINT8         (1u << 0)
#define LITEXNN_SUBFLAG_STRIDED_IN2       (1u << 1)
#define LITEXNN_SUBFLAG_PRE_LUT_UINT8     (1u << 2)
#define LITEXNN_SUBFLAG_POOL_EXCLUDE_PAD  (1u << 3)
#define LITEXNN_SUBFLAG_AXIS_H            (1u << 4)
#define LITEXNN_SUBFLAG_AXIS_W            (1u << 5)
#define LITEXNN_SUBFLAG_FLAT_STREAM       (1u << 6)
#define LITEXNN_SUBFLAG_DECONV_INTERLEAVE (1u << 7)

/* `LayerDesc.reserved0` sub-op codes for `LITEXNN_OP_TRANSPOSE_2D` */
#define LITEXNN_TRANSPOSE_SUBOP_MAT2D    0u
#define LITEXNN_TRANSPOSE_SUBOP_SWAP_MID 1u

/* Model package loading sources (matches litexnn.common.ModelSource) */
typedef enum {
    LITEXNN_SOURCE_EMBEDDED_C_ARRAY = 0,
    LITEXNN_SOURCE_HOST_UPLOAD      = 1,
    LITEXNN_SOURCE_SPI_FLASH_MMAP   = 2,
    LITEXNN_SOURCE_SDCARD_FAT32     = 3,
    LITEXNN_SOURCE_SERIAL_UART      = 4
} litexnn_model_source_t;

/* Framed runtime UART hot-load & scheduler control protocol ("LXSL") constants */
#define LITEXNN_SERIAL_SYNC             0x4C58534Cu /* "LXSL" */
#define LITEXNN_SERIAL_CMD_PING         0x01u
#define LITEXNN_SERIAL_CMD_LOAD_PKG     0x02u
#define LITEXNN_SERIAL_CMD_LOAD_IN      0x03u
#define LITEXNN_SERIAL_CMD_RUN          0x04u
#define LITEXNN_SERIAL_ACK              0x06u
#define LITEXNN_SERIAL_CMD_WRITE_MEM    0x10u
#define LITEXNN_SERIAL_CMD_READ_MEM     0x11u
#define LITEXNN_SERIAL_CMD_ADD_JOB      0x12u
#define LITEXNN_SERIAL_CMD_REMOVE_JOB   0x13u
#define LITEXNN_SERIAL_CMD_QUERY_STATUS 0x14u
#define LITEXNN_SERIAL_CMD_SET_TABLE    0x15u
#define LITEXNN_SERIAL_NAK              0x15u
#define LITEXNN_SERIAL_CMD_REBOOT       0x1Fu
#define LITEXNN_SERIAL_CMD_REPLY        0x80u

/* Job scheduler slot states (matches litexnn.common.JobState) */
typedef enum {
    LITEXNN_JOB_FREE      = 0,
    LITEXNN_JOB_WRITING   = 1,
    LITEXNN_JOB_PENDING   = 2,
    LITEXNN_JOB_RUNNING   = 3,
    LITEXNN_JOB_DONE      = 4,
    LITEXNN_JOB_ERROR     = 5,
    LITEXNN_JOB_CANCELLED = 6
} litexnn_job_state_t;

/* Job descriptor flags (matches litexnn.common.JobFlags) */
#define LITEXNN_JOB_FLAG_NONE        0u
#define LITEXNN_JOB_FLAG_AUTO_FREE   (1u << 0)
#define LITEXNN_JOB_FLAG_NO_CMD_RING (1u << 1)

/*
 * Scheduler console telemetry & profiling verbosity levels (matches litexnn.common.SchedDebugLevel):
 *   LITEXNN_SCHED_DEBUG_SILENT  = Suppress all boot/stage/telemetry text output (pure binary LXSL)
 *   LITEXNN_SCHED_DEBUG_INFO    = Default stage transitions, completion progress & bottleneck summary
 *   LITEXNN_SCHED_DEBUG_PROFILE = Verbose per-layer shape, tile utilization & cycle/stall profiler
 */
#define LITEXNN_SCHED_DEBUG_SILENT  0
#define LITEXNN_SCHED_DEBUG_INFO    1
#define LITEXNN_SCHED_DEBUG_PROFILE 2

#ifndef LITEXNN_SCHED_DEBUG
#define LITEXNN_SCHED_DEBUG LITEXNN_SCHED_DEBUG_INFO
#endif

/* 64-byte package header (matches litexnn.common.PackageHeader; layer table follows at offset 64) */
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
    int8_t   reserved_u8;
    uint8_t  input_dtype;
    uint8_t  output_dtype;
    int8_t   input_zp;
    int8_t   output_zp;
    uint32_t weights_offset;
    uint32_t weights_bytes;
    uint32_t epilogue_offset;
    uint32_t epilogue_bytes;
    uint32_t payload_crc32;
} litexnn_pkg_header_t;

/* 64-byte per-layer descriptor (matches litexnn.common.LayerDesc) */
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
} litexnn_layer_desc_t;

/* 12-byte per-output-channel requantization record in epilogue table */
typedef struct __attribute__((packed)) {
    int32_t  effective_bias;
    int32_t  mult;
    uint8_t  rshift;
    int8_t   w_zp;
    uint8_t  reserved[2];
} litexnn_channel_epilogue_t;

/* 64-byte DDR job scheduler table header (matches litexnn.common.JobTableHeader; slots at offset 64) */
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
} litexnn_job_table_t;

/* 64-byte per-job scheduler slot descriptor (matches litexnn.common.JobDesc) */
typedef struct __attribute__((packed)) {
    uint32_t job_id;          /*  0: Caller job identifier */
    uint8_t  state;           /*  4: litexnn_job_state_t */
    int8_t   priority;        /*  5: Higher priority runs first; ties FIFO by submit_seq */
    uint16_t flags;           /*  6: LITEXNN_JOB_FLAG_* */
    uint32_t submit_seq;      /*  8: Assigned monotonic sequence number */
    uint32_t pkg_addr;        /* 12: 64B-aligned DDR address of litexnn_pkg.bin */
    uint32_t pkg_bytes;       /* 16: Max package bytes (0 = derive from header) */
    uint32_t input_addr;      /* 20: Input tensor DDR address */
    uint32_t output_addr;     /* 24: Output tensor DDR address */
    uint32_t arena_addr;      /* 28: Per-job 64B-aligned arena address (0 = use table default) */
    uint32_t arena_bytes;     /* 32: Per-job arena bytes (0 = use table default) */
    uint32_t max_k_chunk;     /* 36: Optional K-chunk override (0 = default) */
    int32_t  result_rc;       /* 40: Completion return code */
    uint32_t cpu_cycles;      /* 44: Elapsed soft-core cycles */
    uint64_t hw_cycles;       /* 48: Elapsed TileEngine cycles */
    uint64_t hw_stall_cycles; /* 56: Elapsed TileEngine stall cycles */
} litexnn_job_desc_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(litexnn_pkg_header_t)       == 64, "litexnn_pkg_header_t must be 64 bytes");
_Static_assert(sizeof(litexnn_layer_desc_t)       == 64, "litexnn_layer_desc_t must be 64 bytes");
_Static_assert(sizeof(litexnn_channel_epilogue_t) == 12, "litexnn_channel_epilogue_t must be 12 bytes");
_Static_assert(sizeof(litexnn_job_table_t)        == 64, "litexnn_job_table_t must be 64 bytes");
_Static_assert(sizeof(litexnn_job_desc_t)         == 64, "litexnn_job_desc_t must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_ABI_H */
