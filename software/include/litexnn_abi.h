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

#define LITEXNN_PKG_MAGIC   0x4E4E584Cu /* "LXNN" */
#define LITEXNN_ABI_VERSION 2u
#define LITEXNN_ALIGN_BYTES 64u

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
    LITEXNN_OP_QUANTIZE_INPUT    = 0x10,
    LITEXNN_OP_DEQUANTIZE_OUTPUT = 0x11,
    LITEXNN_OP_MAXPOOL2D         = 0x12,
    LITEXNN_OP_AVGPOOL2D         = 0x13,
    LITEXNN_OP_GLOBAL_AVGPOOL2D  = 0x14,
    LITEXNN_OP_FLATTEN_RESHAPE   = 0x15,
    LITEXNN_OP_ELEMWISE_ADD      = 0x16,
    LITEXNN_OP_ARGMAX            = 0x17,
    LITEXNN_OP_SOFTMAX_FP32      = 0x18
} litexnn_op_t;

/* Fused activation / clamp modes (matches litexnn.common.ActType) */
typedef enum {
    LITEXNN_ACT_NONE  = 0,
    LITEXNN_ACT_RELU  = 1,
    LITEXNN_ACT_RELU6 = 2,
    LITEXNN_ACT_CLAMP = 3
} litexnn_act_t;

/* Layer flags (matches litexnn.common.LayerFlags) */
#define LITEXNN_LAYER_FLAG_HW_ACCEL        (1u << 0)
#define LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ (1u << 1)
#define LITEXNN_LAYER_FLAG_IM2COL_NEEDED   (1u << 2)
#define LITEXNN_LAYER_FLAG_IN_PLACE_ALIAS  (1u << 3)

/* Model package loading sources (matches litexnn.common.ModelSource) */
typedef enum {
    LITEXNN_SOURCE_EMBEDDED_C_ARRAY = 0,
    LITEXNN_SOURCE_HOST_UPLOAD      = 1,
    LITEXNN_SOURCE_SPI_FLASH_MMAP   = 2,
    LITEXNN_SOURCE_SDCARD_FAT32     = 3,
    LITEXNN_SOURCE_SERIAL_UART      = 4
} litexnn_model_source_t;

/* Framed runtime UART hot-load protocol ("LXSL") constants */
#define LITEXNN_SERIAL_SYNC         0x4C58534Cu /* "LXSL" */
#define LITEXNN_SERIAL_CMD_PING     0x01u
#define LITEXNN_SERIAL_CMD_LOAD_PKG 0x02u
#define LITEXNN_SERIAL_CMD_LOAD_IN  0x03u
#define LITEXNN_SERIAL_CMD_RUN      0x04u
#define LITEXNN_SERIAL_ACK          0x06u
#define LITEXNN_SERIAL_NAK          0x15u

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
    uint8_t  reserved[3];
} litexnn_channel_epilogue_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(litexnn_pkg_header_t)       == 64, "litexnn_pkg_header_t must be 64 bytes");
_Static_assert(sizeof(litexnn_layer_desc_t)       == 64, "litexnn_layer_desc_t must be 64 bytes");
_Static_assert(sizeof(litexnn_channel_epilogue_t) == 12, "litexnn_channel_epilogue_t must be 12 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_ABI_H */
