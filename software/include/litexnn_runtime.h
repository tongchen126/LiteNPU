/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Public VexRiscv bare-metal & host C99/C11 runtime API (Unit U6).
 */

#ifndef LITEXNN_RUNTIME_H
#define LITEXNN_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include "litexnn_abi.h"
#include "litexnn_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Default max K reduction length per Tile Engine pass (<= 132,104 INT32 overflow bound) */
#ifndef LITEXNN_DEFAULT_MAX_K_CHUNK
#define LITEXNN_DEFAULT_MAX_K_CHUNK 65536u
#endif

/* Maximum layers recorded in optional per-layer profiling buffer */
#ifndef LITEXNN_MAX_LAYER_PROF
#define LITEXNN_MAX_LAYER_PROF 64u
#endif

/* Per-layer execution & bottleneck telemetry record */
typedef struct {
    uint32_t total_cycles;
    uint32_t hw_cycles;
    uint32_t hw_stall_cycles;
    uint32_t im2col_cycles;
    uint32_t compact_cycles;
    uint32_t cpu_op_cycles;
    uint32_t cache_sync_cycles;
    uint32_t tile_dispatches;
} litexnn_layer_prof_t;

/* Per-inference runtime execution & bottleneck breakdown statistics */
typedef struct {
    uint64_t hw_cycles;
    uint64_t hw_stall_cycles;
    uint32_t total_cycles;
    uint32_t hw_wall_cycles;
    uint32_t im2col_cycles;
    uint32_t compact_cycles;
    uint32_t cpu_op_cycles;
    uint32_t cache_sync_cycles;
    uint32_t io_copy_cycles;
    uint32_t tile_dispatches;
    uint32_t cache_sync_count;
    uint32_t hw_layers;
    uint32_t cpu_layers;
    uint32_t profiled_layers;
} litexnn_run_stats_t;

/* Zero-malloc LiteXNN execution context */
typedef struct {
    const litexnn_pkg_header_t *hdr;
    const litexnn_layer_desc_t *layers;
    const int8_t               *weights_blob;
    const uint8_t              *epilogue_blob;
    uint8_t                    *arena;
    litexnn_layer_prof_t       *layer_prof;
    uint32_t                    layer_prof_cap;
    uint32_t                    arena_capacity;
    uint32_t                    pkg_total_bytes;
    uint32_t                    max_k_chunk;
    uint32_t                    arena_dirty_cpu_lo;
    uint32_t                    arena_dirty_cpu_hi;
    litexnn_hw_caps_t           hw_caps;
    litexnn_run_stats_t         last_stats;
} litexnn_context_t;

/* Byte-level UART I/O callbacks for framed "LXSL" runtime hot-loading */
typedef int  (*litexnn_uart_getc_fn)(uint8_t *ch, uint32_t timeout_loops);
typedef void (*litexnn_uart_putc_fn)(uint8_t ch);

/* CRC32 & Package Validation */
uint32_t litexnn_crc32(const void *data, size_t len);
size_t   litexnn_pkg_expected_bytes(const litexnn_pkg_header_t *hdr);

/* Core Runtime Lifecycle & Execution */
int  litexnn_init(
    litexnn_context_t *ctx,
    const void        *pkg_addr,
    size_t             pkg_max_bytes,
    void              *arena_addr,
    size_t             arena_capacity);

void litexnn_set_max_k_chunk(litexnn_context_t *ctx, uint32_t max_k_chunk);

void litexnn_set_layer_prof_buffer(
    litexnn_context_t    *ctx,
    litexnn_layer_prof_t *prof_buf,
    uint32_t              prof_capacity);

int  litexnn_run(
    litexnn_context_t *ctx,
    const void        *input_data,
    void              *output_data);

void litexnn_get_last_stats(const litexnn_context_t *ctx, litexnn_run_stats_t *stats_out);

/* Hardware Tile Descriptor Ring (`CommandRing`) Runtime Controls */
void litexnn_set_cmd_ring_enabled(int enabled);
int  litexnn_get_cmd_ring_enabled(void);
int  litexnn_set_cmd_ring_buffer(litexnn_hw_tile_desc_t *buf_64b_aligned, uint32_t capacity);
void litexnn_invalidate_baked_cache(void);

/* CPU Lowering & Fallback Operators (litexnn_ops_cpu.c) */
int      litexnn_im2col_nhwc(const litexnn_layer_desc_t *layer, const int8_t *src, int8_t *dst);
int      litexnn_im2col_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    int8_t                     *dst);
int      litexnn_pad_2d(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      m_padded,
    uint32_t      k_padded,
    const int8_t *src,
    int8_t       *dst);
int      litexnn_pad_2d_ex(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      src_row_stride,
    uint32_t      m_padded,
    uint32_t      k_padded,
    uint8_t       pad_byte,
    const int8_t *src,
    int8_t       *dst);
void     litexnn_compact_rows_inplace(
    int8_t  *buf,
    uint32_t m_rows,
    uint32_t src_stride,
    uint32_t dst_stride);
int      litexnn_maxpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_maxpool2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_avgpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_avgpool2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_global_avgpool2d_nhwc(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_global_avgpool2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litexnn_gemm_ex(
    const litexnn_layer_desc_t *layer,
    const litexnn_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_conv2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    const litexnn_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_depthwise_conv2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_conv_transpose2d_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_deconv_interleave_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litexnn_elemwise_add_i8(
    const litexnn_layer_desc_t *layer,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records);
int      litexnn_elemwise_add_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_elemwise_mul_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_record,
    const uint8_t              *lut256);
int      litexnn_lut_act_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256);
int      litexnn_concat_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256);
int      litexnn_slice_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litexnn_pad_nhwc_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litexnn_resize_nearest_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litexnn_gather_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    tbl_row_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *tbl_base,
    const void                 *idx_base,
    int8_t                     *dst);
int      litexnn_softmax_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
int      litexnn_bmm_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litexnn_transpose_2d_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litexnn_layernorm_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
int      litexnn_rmsnorm_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
uint32_t litexnn_softmax_exp_q16(int64_t idx);
int      litexnn_argmax_i8(const litexnn_layer_desc_t *layer, const int8_t *src, int8_t *dst);
int      litexnn_argmax_ex(
    const litexnn_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
uint32_t litexnn_argmax_1d_i8(const int8_t *vec, uint32_t len);

/* Model Loaders (litexnn_loader.c) */
int litexnn_load_from_memory(
    const void *src_addr,
    size_t      src_max_bytes,
    void       *dst_addr,
    size_t      dst_capacity,
    size_t     *loaded_bytes_out);

int litexnn_serial_recv_frame(
    litexnn_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *cmd_out,
    uint16_t            *seq_out,
    uint32_t            *chunk_len_out,
    uint32_t            *total_bytes_out,
    uint8_t             *payload_dst,
    size_t               payload_capacity,
    uint32_t            *rx_crc_out);

int litexnn_serial_load_buffer(
    litexnn_uart_getc_fn getc_fn,
    litexnn_uart_putc_fn putc_fn,
    uint32_t             timeout_loops,
    uint32_t             max_retries,
    void                *dst_buf,
    size_t               dst_capacity,
    uint8_t             *cmd_out,
    size_t              *received_bytes_out);

int litexnn_serial_load_litex_uart(
    uint32_t timeout_loops,
    uint32_t max_retries,
    void    *dst_buf,
    size_t   dst_capacity,
    uint8_t *cmd_out,
    size_t  *received_bytes_out);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_RUNTIME_H */
