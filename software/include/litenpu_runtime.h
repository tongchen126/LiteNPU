/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Public VexRiscv bare-metal & host C99/C11 runtime API (Unit U6).
 */

#ifndef LITENPU_RUNTIME_H
#define LITENPU_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include "litenpu_abi.h"
#include "litenpu_hal.h"

#ifndef LITENPU_ERR_INVALID_ARG
#define LITENPU_ERR_INVALID_ARG (-19)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Default max K reduction length per Tile Engine pass (<= 132,104 INT32 overflow bound) */
#ifndef LITENPU_DEFAULT_MAX_K_CHUNK
#define LITENPU_DEFAULT_MAX_K_CHUNK 65536u
#endif

/* Maximum layers recorded in optional per-layer profiling buffer */
#ifndef LITENPU_MAX_LAYER_PROF
#define LITENPU_MAX_LAYER_PROF 64u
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
} litenpu_layer_prof_t;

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
} litenpu_run_stats_t;

/* Zero-malloc LiteNPU execution context */
typedef struct {
    const litenpu_pkg_header_t *hdr;
    const litenpu_layer_desc_t *layers;
    const int8_t               *weights_blob;
    const uint8_t              *epilogue_blob;
    uint8_t                    *arena;
    litenpu_layer_prof_t       *layer_prof;
    uint32_t                    layer_prof_cap;
    uint32_t                    arena_capacity;
    uint32_t                    pkg_total_bytes;
    uint32_t                    max_k_chunk;
    uint32_t                    arena_dirty_cpu_lo;
    uint32_t                    arena_dirty_cpu_hi;
    litenpu_hw_caps_t           hw_caps;
    litenpu_run_stats_t         last_stats;
} litenpu_context_t;

/* Byte-level UART I/O callbacks for framed "LXSL" runtime hot-loading */
typedef int  (*litenpu_uart_getc_fn)(uint8_t *ch, uint32_t timeout_loops);
typedef void (*litenpu_uart_putc_fn)(uint8_t ch);

/* CRC32 & Package Validation */
uint32_t litenpu_crc32(const void *data, size_t len);
size_t   litenpu_pkg_expected_bytes(const litenpu_pkg_header_t *hdr);
/* Canonical package layout rule (trailer offset / io count / total bytes); returns LITENPU_OK or LITENPU_ERR_* */
int      litenpu_pkg_layout(const litenpu_pkg_header_t *hdr, uint32_t *trailer_off_out,
                            uint32_t *io_cnt_out, uint32_t *total_bytes_out);

/* Core Runtime Lifecycle & Execution */
int  litenpu_init(
    litenpu_context_t *ctx,
    const void        *pkg_addr,
    size_t             pkg_max_bytes,
    void              *arena_addr,
    size_t             arena_capacity);

void litenpu_set_max_k_chunk(litenpu_context_t *ctx, uint32_t max_k_chunk);

void litenpu_set_layer_prof_buffer(
    litenpu_context_t    *ctx,
    litenpu_layer_prof_t *prof_buf,
    uint32_t              prof_capacity);

/*
 * Single-I/O execution. For package ABI v5 prepack bindings, `input_data` holds logical native-layout
 * input bytes (`PackageIOBinding.byte_size`) and is prepacked into padded arena rows (trailing channels
 * filled with the input zero-point byte). Passing `input_data == NULL` executes on pre-populated arena
 * bytes (internal padded layout when prepack is required). Legacy v4 packages keep graph CPU PAD fallback.
 */
int  litenpu_run(
    litenpu_context_t *ctx,
    const void        *input_data,
    void              *output_data);

/* Multi-I/O Package Inspection & Execution */
uint32_t litenpu_get_num_inputs(const litenpu_context_t *ctx);
uint32_t litenpu_get_num_outputs(const litenpu_context_t *ctx);
int      litenpu_get_input_binding(
    const litenpu_context_t  *ctx,
    uint32_t                  idx,
    litenpu_pkg_io_binding_t *out);
int      litenpu_get_output_binding(
    const litenpu_context_t  *ctx,
    uint32_t                  idx,
    litenpu_pkg_io_binding_t *out);
int      litenpu_run_multi(
    litenpu_context_t *ctx,
    uint32_t           num_inputs,
    const void *const *input_ptrs,
    uint32_t           num_outputs,
    void *const       *output_ptrs);

void litenpu_get_last_stats(const litenpu_context_t *ctx, litenpu_run_stats_t *stats_out);

/* Hardware Tile Descriptor Ring (`CommandRing`) Runtime Controls */
void litenpu_set_cmd_ring_enabled(int enabled);
int  litenpu_get_cmd_ring_enabled(void);
int  litenpu_set_cmd_ring_buffer(litenpu_hw_tile_desc_t *buf_64b_aligned, uint32_t capacity);
void litenpu_invalidate_baked_cache(void);

/* CPU Lowering & Fallback Operators (litenpu_ops_cpu.c) */
int      litenpu_im2col_nhwc(const litenpu_layer_desc_t *layer, const int8_t *src, int8_t *dst);
int      litenpu_im2col_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    uint32_t                    src_c_stride,
    uint32_t                    group_idx,
    uint32_t                    num_groups,
    int8_t                     *dst);
int      litenpu_pad_2d(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      m_padded,
    uint32_t      k_padded,
    const int8_t *src,
    int8_t       *dst);
int      litenpu_pad_2d_ex(
    uint32_t      m_rows,
    uint32_t      k_cols,
    uint32_t      src_row_stride,
    uint32_t      m_padded,
    uint32_t      k_padded,
    uint8_t       pad_byte,
    const int8_t *src,
    int8_t       *dst);
void     litenpu_compact_rows_inplace(
    int8_t  *buf,
    uint32_t m_rows,
    uint32_t src_stride,
    uint32_t dst_stride);
int      litenpu_maxpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_maxpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_avgpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_avgpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_global_avgpool2d_nhwc(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_global_avgpool2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_gemm_ex(
    const litenpu_layer_desc_t *layer,
    const litenpu_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_conv2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    const litenpu_hw_caps_t    *caps,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_depthwise_conv2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_conv_transpose2d_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const int8_t               *weights,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_deconv_interleave_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_elemwise_add_i8(
    const litenpu_layer_desc_t *layer,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records);
int      litenpu_elemwise_add_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_elemwise_mul_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_record,
    const uint8_t              *lut256);
int      litenpu_lut_act_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256);
int      litenpu_concat_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const uint8_t              *lut256);
int      litenpu_slice_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_pad_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_resize_nearest_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_resize_bilinear_nhwc_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_depth_to_space_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_groupnorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const void                 *gn_params,
    int8_t                     *dst);
int      litenpu_reduce_op_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_where_select_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    cond_stride,
    const int8_t               *cond,
    const int8_t               *x_ptr,
    const int8_t               *y_ptr,
    const uint8_t              *x_lut,
    const uint8_t              *y_lut,
    uint32_t                    dst_c_stride,
    int8_t                     *dst);
int      litenpu_prelu_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    const void                 *slopes_q16,
    int8_t                     *dst,
    const void                 *epi_record);
int      litenpu_gather_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    tbl_row_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *tbl_base,
    const void                 *idx_base,
    int8_t                     *dst);
int      litenpu_softmax_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
int      litenpu_bmm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src1_c_stride,
    uint32_t                    src2_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src1,
    const int8_t               *src2,
    int8_t                     *dst,
    const void                 *epi_records,
    const uint8_t              *lut256);
int      litenpu_transpose_2d_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
int      litenpu_layernorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
int      litenpu_rmsnorm_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    uint32_t                    dst_c_stride,
    const int8_t               *src,
    int8_t                     *dst,
    const void                 *epi_records);
uint32_t litenpu_softmax_exp_q16(int64_t idx);
int      litenpu_argmax_i8(const litenpu_layer_desc_t *layer, const int8_t *src, int8_t *dst);
int      litenpu_argmax_ex(
    const litenpu_layer_desc_t *layer,
    uint32_t                    src_c_stride,
    const int8_t               *src,
    int8_t                     *dst);
uint32_t litenpu_argmax_1d_i8(const int8_t *vec, uint32_t len);

/* Model Loaders (litenpu_loader.c) */
int litenpu_load_from_memory(
    const void *src_addr,
    size_t      src_max_bytes,
    void       *dst_addr,
    size_t      dst_capacity,
    size_t     *loaded_bytes_out);

int litenpu_serial_recv_frame(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *cmd_out,
    uint16_t            *seq_out,
    uint32_t            *chunk_len_out,
    uint32_t            *total_bytes_out,
    uint8_t             *payload_dst,
    size_t               payload_capacity,
    uint32_t            *rx_crc_out);

int litenpu_serial_load_buffer(
    litenpu_uart_getc_fn getc_fn,
    litenpu_uart_putc_fn putc_fn,
    uint32_t             timeout_loops,
    uint32_t             max_retries,
    void                *dst_buf,
    size_t               dst_capacity,
    uint8_t             *cmd_out,
    size_t              *received_bytes_out);

int litenpu_serial_load_litex_uart(
    uint32_t timeout_loops,
    uint32_t max_retries,
    void    *dst_buf,
    size_t   dst_capacity,
    uint8_t *cmd_out,
    size_t  *received_bytes_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_RUNTIME_H */
