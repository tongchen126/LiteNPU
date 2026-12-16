/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 weight & epilogue packers, 64-bit position-independent pointer
 * references (`litenpu_ptr_ref_t`), dual-mode Static Command Graph / Dynamic Stream
 * descriptor builder (`litenpu_cmd_builder_t`), and CPU fallback helpers.
 */

#ifndef LITENPU_DRV_CMD_BUILDER_H
#define LITENPU_DRV_CMD_BUILDER_H

#include "litenpu_types.h"

#include "litenpu_backend.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-Point Requantization & Weight / Epilogue Table Packing APIs ---------------------------- */

#ifndef __KERNEL__
int litenpu_quantize_multiplier_f32(
    float    real_multiplier,
    int32_t *mult_out,
    uint8_t *rshift_out);
#endif

uint64_t litenpu_packed_weights_i8_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth);

uint64_t litenpu_packed_weights_u8_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth);

uint64_t litenpu_packed_weights_w4_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint32_t                   group_size);

uint64_t litenpu_packed_dwconv_weights_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   channels,
    uint32_t                   kh,
    uint32_t                   kw);

uint64_t litenpu_packed_epilogue_bytes(
    const litenpu_core_caps_t *caps,
    uint32_t                   n_channels,
    bool                       per_channel);

/*
 * Pack `[n_channels, k_depth]` row-major `INT8` weights into `TileEngine` N-tile / K-tile /
 * `(ks, n_group, lane, simd)` layout. If `col_sum_out != NULL`, writes `sum_k w[n, k]` per channel.
 */
int litenpu_pack_weights_i8(
    const litenpu_core_caps_t *caps,
    const int8_t              *w_nk,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    void                      *dst_packed,
    uint64_t                   dst_cap,
    int32_t                   *col_sum_out);

/*
 * Pack `[n_channels, k_depth]` row-major raw `UINT8` weights into `TileEngine` tile layout without
 * shifting the stored bytes; padded K-tail columns store the raw `w_zp_u8` byte. Hardware, CPU
 * fallback, and emulator apply the `^ 0x80` signed shift when consuming UINT8 weights. If
 * `col_sum_shifted_out != NULL`, writes shifted column sums `sum_k (w_u8 - 128)` per channel.
 */
int litenpu_pack_weights_u8(
    const litenpu_core_caps_t *caps,
    const uint8_t             *w_nk,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint8_t                    w_zp_u8,
    void                      *dst_packed,
    uint64_t                   dst_cap,
    int32_t                   *col_sum_shifted_out);

/*
 * Pack `W4A8` (`INT4` / `UINT4`) weights into `WeightUnpacker` `1x-K` or `2x-K` (`128 MAC/cycle`)
 * nibble layout, with optional `GROUP_QUANT` (`group_size` in `{0, 16, 32, 64, 128}`) 16-bit LE
 * `(g_mult_u10 | (g_wzp_s6 << 10))` headers.
 * `group_params_ng` semantics:
 *   - `group_size > 0`: `[n_channels, num_groups]` packed 16-bit group headers.
 *   - `group_size == 0 && group_params_ng != NULL`: optional `[n_channels]` `uint16_t` per-channel
 *     raw weight zero-points (low nibble) for K-tail nibble padding, matching compiler
 *     `pack_weights_w4_to_tiles(..., w_zp_raw=...)`; `NULL` pads with neutral nibbles.
 * When `input_is_packed_nibbles == true`, `w_src` holds 2 nibbles/byte along K (low nibble = even K);
 * otherwise `w_src` holds 1 element/byte (`int8_t` in `[-8..7]` for INT4 or `uint8_t` in `[0..15]` for UINT4).
 */
int litenpu_pack_weights_w4(
    const litenpu_core_caps_t *caps,
    const void                *w_src,
    bool                       input_is_packed_nibbles,
    bool                       is_uint4,
    uint32_t                   n_channels,
    uint32_t                   k_depth,
    uint32_t                   group_size,
    const uint16_t            *group_params_ng,
    void                      *dst_packed,
    uint64_t                   dst_cap);

/*
 * Pack `[channels, kh, kw]` `INT8` depthwise weights into `TileEngine` tile layout, padding lanes
 * beyond `channels` with `w_zp_shifted`. Note: the compiler's `pack_depthwise_weights_to_tiles`
 * ignores `w_zp_raw` and zero-fills padded lanes, so exact packed bytes differ from this C packer;
 * functional output is unaffected because padded lanes are beyond `out_c` and padded epilogue
 * records yield `out_zp`.
 */
int litenpu_pack_dwconv_weights_i8(
    const litenpu_core_caps_t *caps,
    const int8_t              *w_ckhkw,
    uint32_t                   channels,
    uint32_t                   kh,
    uint32_t                   kw,
    int8_t                     w_zp_shifted,
    void                      *dst_packed,
    uint64_t                   dst_cap);

/*
 * Pack per-channel (`n_channels` padded up to `tile_n`) or per-tensor (`1` broadcast record padded
 * to DMA width) `litenpu_channel_epilogue_t` (`12B`) table. `effective_bias` and `w_zp` may be NULL (`0`).
 */
int litenpu_pack_epilogue(
    const litenpu_core_caps_t *caps,
    const int32_t             *effective_bias,
    const int32_t             *mult,
    const uint8_t             *rshift,
    const int8_t              *w_zp,
    uint32_t                   n_channels,
    bool                       per_channel,
    void                      *dst_packed,
    uint64_t                   dst_cap);

/* 64-Bit Position-Independent Logical Pointer Reference (`litenpu_ptr_ref_t`) ------------------ */

/*
 * Encodes `(space_id, byte_offset)` with a full 64-bit `byte_offset`.
 * Whenever `byte_offset` exceeds the active 32-bit window of `BASE_REG[space_id]` (`> 4 GiB`),
 * `litenpu_cmd_builder_t` automatically emits an inline 64-bit `OP_SET_BASE` descriptor!
 */
typedef struct {
    uint8_t  space_id;    /* `litenpu_addr_space_id_t` (`0..7`) */
    uint8_t  is_valid;    /* `1` when referencing a valid buffer, `0` for null/unused operand */
    uint8_t  reserved[6];
    uint64_t byte_offset; /* 64-bit byte offset relative to logical `space_id` base */
} litenpu_ptr_ref_t;

static inline litenpu_ptr_ref_t litenpu_ptr_null(void)
{
    litenpu_ptr_ref_t r;
    r.space_id    = 0u;
    r.is_valid    = 0u;
    r.reserved[0] = 0u;
    r.reserved[1] = 0u;
    r.reserved[2] = 0u;
    r.reserved[3] = 0u;
    r.reserved[4] = 0u;
    r.reserved[5] = 0u;
    r.byte_offset = 0ULL;
    return r;
}

static inline litenpu_ptr_ref_t litenpu_ptr_ref(uint8_t space_id, uint64_t byte_offset)
{
    litenpu_ptr_ref_t r = litenpu_ptr_null();
    r.space_id    = (uint8_t)(space_id & LITENPU_W15_SPACE_MASK);
    r.is_valid    = 1u;
    r.byte_offset = byte_offset;
    return r;
}

/*
 * Build a position-independent reference from a `litenpu_bo_t`:
 *   - For `SPACE_WEIGHTS..SPACE_LUT` (`1..6`): uses `(bo->space_id, bo->sub_offset + extra_offset)`
 *     so binding the root BO to `BASE_REG[bo->space_id]` relocates the entire graph in O(1).
 *   - For `SPACE_RAW` (`0`) or `SPACE_ONCHIP` (`7`): uses `(bo->space_id, bo->dev_addr + extra_offset)`.
 */
static inline litenpu_ptr_ref_t litenpu_ptr_bo(const litenpu_bo_t *bo, uint64_t extra_offset)
{
    if (bo == NULL) {
        return litenpu_ptr_null();
    }
    if (bo->space_id == (uint8_t)LITENPU_SPACE_RAW ||
        bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return litenpu_ptr_ref(bo->space_id, bo->dev_addr + extra_offset);
    }
    return litenpu_ptr_ref(bo->space_id, bo->sub_offset + extra_offset);
}

/* Static Command Graph & Relocation Fixup Metadata (`litenpu_cmd_graph_t`) --------------------- */

/*
 * Records inline `OP_SET_BASE` descriptors emitted for `> 4 GiB` 64-bit offsets so the scheduler
 * can patch `binding.base_addrs[space_id] + base_delta` when replaying a position-independent graph.
 */
typedef struct {
    uint32_t desc_index; /* Index in `graph->descs` of the `OP_SET_BASE` pseudo-descriptor */
    uint8_t  space_id;   /* Target `AddrSpaceID` (`0..6`) */
    uint8_t  irq_fence;  /* Preserved `IRQ_FENCE` bit on this descriptor */
    uint16_t reserved;
    uint64_t base_delta; /* 64-bit window delta added to `binding.base_addrs[space_id]` */
} litenpu_graph_reloc_t;

typedef struct {
    litenpu_hw_tile_desc_t *descs;             /* Caller-provided or `desc_bo`-backed 64B descriptor array */
    litenpu_bo_t           *desc_bo;           /* Optional BO backing `descs` */
    uint32_t                num_descs;         /* Number of recorded 64B descriptors */
    uint32_t                max_descs;         /* Capacity of `descs` in descriptors */
    litenpu_graph_reloc_t  *relocs;            /* Optional caller-provided `>4GB` relocation fixup array */
    uint32_t                num_relocs;        /* Number of recorded relocation fixups */
    uint32_t                max_relocs;        /* Capacity of `relocs` */
    uint32_t                required_features; /* Accumulated `LITENPU_FEAT_*` mask */
    uint32_t                used_space_mask;   /* Bitmask of `AddrSpaceID`s referenced (`bits 0..7`) */
    bool                    finalized;         /* True after `litenpu_cmd_graph_finalize` succeeds */
    uint32_t                kernel_graph_handle; /* Non-zero handle when cached by the NPU kernel driver */
} litenpu_cmd_graph_t;

int  litenpu_cmd_graph_init(
    litenpu_cmd_graph_t    *graph,
    litenpu_hw_tile_desc_t *desc_buf,
    uint32_t                max_descs,
    litenpu_graph_reloc_t  *reloc_buf,
    uint32_t                max_relocs);

int  litenpu_cmd_graph_init_bo(
    litenpu_cmd_graph_t   *graph,
    litenpu_bo_t          *desc_bo,
    litenpu_graph_reloc_t *reloc_buf,
    uint32_t               max_relocs);

void litenpu_cmd_graph_reset(litenpu_cmd_graph_t *graph);

int  litenpu_cmd_graph_finalize(litenpu_cmd_graph_t *graph, bool append_irq_fence);

/* Dual-Mode Command Builder (`litenpu_cmd_builder_t`: Static Graph & Dynamic Immediate) -------- */

typedef enum {
    LITENPU_CMD_MODE_GRAPH  = 0, /* Record position-independent descriptors into `litenpu_cmd_graph_t` */
    LITENPU_CMD_MODE_STREAM = 1  /* Emit immediately into staging buffer / optional `flush_fn` sink */
} litenpu_cmd_mode_t;

typedef int (*litenpu_cmd_flush_fn)(
    void                         *user_ctx,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count);

typedef struct {
    litenpu_core_caps_t     caps;
    litenpu_cmd_mode_t      mode;
    uint32_t                max_k_chunk;       /* Max K per pass (`0` -> 65536, INT32 accumulator safe) */
    litenpu_cmd_graph_t    *graph;             /* Active target when `mode == LITENPU_CMD_MODE_GRAPH` */
    litenpu_hw_tile_desc_t *stream_buf;        /* Staging buffer when `mode == LITENPU_CMD_MODE_STREAM` */
    uint32_t                stream_cap;        /* Capacity of `stream_buf` in descriptors */
    uint32_t                stream_count;      /* Unflushed descriptors currently in `stream_buf` */
    uint32_t                total_emitted;     /* Total descriptors emitted since init/reset */
    litenpu_cmd_flush_fn    flush_fn;          /* Optional immediate stream sink when `stream_buf` fills */
    void                   *flush_ctx;         /* Opaque context passed to `flush_fn` */
    uint64_t                space_base_cur[8]; /* Current 64-bit window base per `AddrSpaceID` (`>4GB` tracking) */
    bool                    epi_cache_valid;
    litenpu_ptr_ref_t       epi_cache_ref;
    uint8_t                 epi_cache_mode;    /* Distinguishes per-channel vs BMM scalar vs pointwise epilogue */
    bool                    lut_cache_valid;
    litenpu_ptr_ref_t       lut_cache_ref;
    uint32_t                required_features;
    uint32_t                used_space_mask;
    int                     last_error;
} litenpu_cmd_builder_t;

int  litenpu_cmd_builder_init_graph(
    litenpu_cmd_builder_t     *b,
    const litenpu_core_caps_t *caps,
    litenpu_cmd_graph_t       *graph);

int  litenpu_cmd_builder_init_stream(
    litenpu_cmd_builder_t     *b,
    const litenpu_core_caps_t *caps,
    litenpu_hw_tile_desc_t    *stream_buf,
    uint32_t                   stream_cap,
    litenpu_cmd_flush_fn       flush_fn,
    void                      *flush_ctx);

void     litenpu_cmd_builder_reset(litenpu_cmd_builder_t *b);
void     litenpu_cmd_builder_invalidate_caches(litenpu_cmd_builder_t *b);
void     litenpu_cmd_builder_set_max_k_chunk(litenpu_cmd_builder_t *b, uint32_t max_k_chunk);
int      litenpu_cmd_builder_flush(litenpu_cmd_builder_t *b);
uint32_t litenpu_cmd_builder_count(const litenpu_cmd_builder_t *b);

/* Operator Parameter Descriptors & Emission APIs ----------------------------------------------- */

int litenpu_emit_raw_desc(
    litenpu_cmd_builder_t        *b,
    const litenpu_hw_tile_desc_t *desc);

int litenpu_emit_set_base(
    litenpu_cmd_builder_t *b,
    uint8_t                space_id,
    uint64_t               base_addr64,
    bool                   irq_fence);

int litenpu_emit_nop_fence(
    litenpu_cmd_builder_t *b,
    bool                   irq_fence);

/* 1. GEMM / Linear (`INT8`, `UINT8`, `W4A8` `INT4`/`UINT4` Per-Channel & `GROUP_QUANT`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t weights;        /* Packed via `litenpu_pack_weights_*` */
    litenpu_ptr_ref_t epilogue;       /* Packed via `litenpu_pack_epilogue` */
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;            /* Optional 256B LUT when `fused_lut == true` */
    uint32_t          m;              /* Logical rows `M` */
    uint32_t          n;              /* Logical output channels `N` */
    uint32_t          k;              /* Logical reduction depth `K` */
    uint32_t          in_row_stride;  /* `0` -> `align_up(k, tile_k)` (or `tile_k` if `tile_blocked_in`) */
    uint32_t          out_row_stride; /* `0` -> `align_up(n, tile_n)` */
    litenpu_dtype_t   in_dtype;       /* `INT8` or `UINT8` */
    litenpu_dtype_t   w_dtype;        /* `INT8`, `UINT8`, `INT4`, or `UINT4` */
    litenpu_dtype_t   out_dtype;      /* Pre-LUT epilogue output dtype (`INT8` or `UINT8`) */
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
    uint32_t          group_size;     /* `0` = per-channel/tensor; `{16,32,64,128}` = `W4A8` `GROUP_QUANT` */
    bool              per_channel;
    bool              asym_w_zp;
    bool              fused_lut;
    bool              tile_blocked_in;
} litenpu_gemm_params_t;

int litenpu_emit_gemm(litenpu_cmd_builder_t *b, const litenpu_gemm_params_t *p);

/* 2. 2D Convolution (`NHWC`, on-the-fly `SPATIAL2D` `spatial_im2col` & 1x1 direct GEMM) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t weights;
    litenpu_ptr_ref_t epilogue;
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;
    uint32_t          batch;          /* `0` or `1` -> `1`; `>1` emits per-batch frames */
    uint32_t          in_h;
    uint32_t          in_w;
    uint32_t          in_c;
    uint32_t          out_h;
    uint32_t          out_w;
    uint32_t          out_c;
    uint32_t          in_c_stride;    /* `0` -> `align_up(in_c, tile_k)` */
    uint32_t          out_c_stride;   /* `0` -> `align_up(out_c, tile_n)` */
    uint8_t           kh;
    uint8_t           kw;
    uint8_t           stride_h;
    uint8_t           stride_w;
    uint8_t           dilation_h;
    uint8_t           dilation_w;
    uint8_t           pad_top;
    uint8_t           pad_left;
    litenpu_dtype_t   in_dtype;
    litenpu_dtype_t   w_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           in_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
    uint32_t          group_size;
    bool              per_channel;
    bool              asym_w_zp;
    bool              fused_lut;
} litenpu_conv2d_params_t;

int litenpu_emit_conv2d(litenpu_cmd_builder_t *b, const litenpu_conv2d_params_t *p);

/* 3. Depthwise 2D Convolution (`NHWC`, `HWOpMode.DW_CONV`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t weights;        /* Packed via `litenpu_pack_dwconv_weights_i8` */
    litenpu_ptr_ref_t epilogue;
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;
    uint32_t          batch;
    uint32_t          in_h;
    uint32_t          in_w;
    uint32_t          channels;
    uint32_t          out_h;
    uint32_t          out_w;
    uint32_t          in_c_stride;    /* `0` -> `align_up(channels, tile_n)` */
    uint32_t          out_c_stride;   /* `0` -> `align_up(channels, tile_n)` */
    uint8_t           kh;
    uint8_t           kw;
    uint8_t           stride_h;
    uint8_t           stride_w;
    uint8_t           dilation_h;
    uint8_t           dilation_w;
    uint8_t           pad_top;
    uint8_t           pad_left;
    litenpu_dtype_t   in_dtype;
    litenpu_dtype_t   w_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           in_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
    bool              per_channel;
    bool              asym_w_zp;
    bool              fused_lut;
} litenpu_dwconv2d_params_t;

int litenpu_emit_dwconv2d(litenpu_cmd_builder_t *b, const litenpu_dwconv2d_params_t *p);

/* 4. 2D Spatial Pooling (`MAXPOOL2D`, `AVGPOOL2D`, `GLOBAL_AVGPOOL2D`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t epilogue;       /* Required for `AVGPOOL` or rescaled `MAXPOOL` (`!pool_bypass`) */
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;
    uint32_t          batch;
    uint32_t          in_h;
    uint32_t          in_w;
    uint32_t          channels;
    uint32_t          out_h;
    uint32_t          out_w;
    uint32_t          in_c_stride;    /* `0` -> `align_up(channels, tile_n)` */
    uint32_t          out_c_stride;   /* `0` -> `align_up(channels, tile_n)` */
    uint8_t           kh;
    uint8_t           kw;
    uint8_t           stride_h;
    uint8_t           stride_w;
    uint8_t           pad_top;
    uint8_t           pad_left;
    bool              is_avgpool;     /* `false` = MAXPOOL, `true` = AVGPOOL / GLOBAL_AVGPOOL */
    bool              is_global_pool;
    bool              exclude_pad;
    bool              pool_bypass;    /* `true` on identity-scale MAXPOOL without requant epilogue */
    bool              fused_lut;
    litenpu_dtype_t   in_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           in_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
} litenpu_pool2d_params_t;

int litenpu_emit_pool2d(litenpu_cmd_builder_t *b, const litenpu_pool2d_params_t *p);

/* 5. Dynamic Batched MatMul (`BMM_DYN`: MHA, MQA, and GQA Head-Stride Support) */
typedef struct {
    litenpu_ptr_ref_t a;
    litenpu_ptr_ref_t b;
    litenpu_ptr_ref_t epilogue;
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;
    uint32_t          batch;                  /* Total Q heads / batches (`>= 1`) */
    uint32_t          m;                      /* Logical rows `M` per batch */
    uint32_t          n;                      /* Logical cols `N` per batch */
    uint32_t          k;                      /* Logical reduction depth `K` */
    uint32_t          a_row_stride;           /* `0` -> `align_up(k, dma_bytes)` */
    uint32_t          b_row_stride;           /* `0` -> `align_up(transpose_b ? k : n, dma_bytes)` */
    uint32_t          out_row_stride;         /* `0` -> `align_up(n, tile_n)` */
    uint32_t          kv_head_repeat;         /* GQA ratio `G = Q_heads / KV_heads` (`0/1` = MHA; `b_idx = q_idx / G`) */
    uint64_t          a_batch_stride_bytes;   /* `0` -> `m * a_row_stride` */
    uint64_t          b_batch_stride_bytes;   /* `0` -> `(transpose_b ? n_padded : k_padded) * b_row_stride` */
    uint64_t          out_batch_stride_bytes; /* `0` -> `m * out_row_stride` */
    litenpu_dtype_t   a_dtype;
    litenpu_dtype_t   b_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           a_zp;
    int32_t           b_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
    bool              transpose_b;            /* `true` for `A[M,K] @ B[N,K]^T` */
    bool              broadcast_b;            /* `true` when `B` has batch `1` shared across all batches */
    bool              per_channel;
    bool              fused_lut;
} litenpu_bmm_params_t;

int litenpu_emit_bmm(litenpu_cmd_builder_t *b, const litenpu_bmm_params_t *p);

/* 6. 2D Matrix Transpose (`[B, M, N] -> [B, N, M]` via `TileTransposeUnit`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t output;
    uint32_t          batch;                  /* `0` or `1` -> `1` */
    uint32_t          m;                      /* Input rows `M` (becomes output cols) */
    uint32_t          n;                      /* Input cols `N` (becomes output rows) */
    uint32_t          in_row_stride;          /* `0` -> `align_up(n, dma_bytes)` */
    uint32_t          out_row_stride;         /* `0` -> `align_up(m, tile_m)` */
    uint64_t          in_batch_stride_bytes;  /* `0` -> `m * in_row_stride` */
    uint64_t          out_batch_stride_bytes; /* `0` -> `n * out_row_stride` */
    litenpu_dtype_t   dtype;                  /* `INT8` or `UINT8` */
    int32_t           pad_zp;
} litenpu_transpose2d_params_t;

int litenpu_emit_transpose2d(litenpu_cmd_builder_t *b, const litenpu_transpose2d_params_t *p);

/* 7. Pointwise Elementwise (`ELEMWISE_ADD` / `ELEMWISE_MUL`) */
typedef struct {
    litenpu_ptr_ref_t in1;
    litenpu_ptr_ref_t in2;
    litenpu_ptr_ref_t epilogue;       /* 2 records (`ch0`, `ch1`) for ADD; 1 record (`ch0`) for MUL */
    litenpu_ptr_ref_t output;
    litenpu_ptr_ref_t lut;
    uint32_t          num_rows;       /* `M` rows (`1` for flat contiguous 1D stream) */
    uint32_t          channels;       /* Logical row width in bytes */
    uint32_t          in1_row_stride; /* `0` -> `align_up(channels, dma_bytes)` */
    uint32_t          in2_row_stride; /* `0` -> `align_up(channels, dma_bytes)` */
    uint32_t          out_row_stride; /* `0` -> `align_up(channels, dma_bytes)` */
    bool              is_mul;         /* `false` = `ELEMWISE_ADD`, `true` = `ELEMWISE_MUL` */
    bool              broadcast_in2;  /* `true` when `in2` is `[1, channels]` broadcast across `num_rows` */
    bool              fused_lut;
    litenpu_dtype_t   in1_dtype;
    litenpu_dtype_t   in2_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           in1_zp;
    int32_t           in2_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
} litenpu_elemwise_params_t;

int litenpu_emit_elemwise(litenpu_cmd_builder_t *b, const litenpu_elemwise_params_t *p);

/* 8. Standalone 256-Byte Programmable Activation / Rescale Lookup Table (`LUT_ACT`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t lut;            /* 256-byte table (64B-aligned) */
    litenpu_ptr_ref_t output;
    uint32_t          num_rows;
    uint32_t          channels;
    uint32_t          in_row_stride;  /* `0` -> `align_up(channels, dma_bytes)` */
    uint32_t          out_row_stride; /* `0` -> `align_up(channels, dma_bytes)` */
} litenpu_lut_act_params_t;

int litenpu_emit_lut_act(litenpu_cmd_builder_t *b, const litenpu_lut_act_params_t *p);

/* 9. Row Normalization (`LAYERNORM` / `RMSNORM` via `NormReduceEngine`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t epilogue;       /* Header record `(eps_q16, ...)` + `1` or `c_valid` `(beta_q16, gamma_q16)` records */
    litenpu_ptr_ref_t output;
    uint32_t          num_rows;
    uint32_t          c_valid;        /* Active logical channels per row (`<= 4096`) */
    uint32_t          row_bytes;      /* `0` -> `align_up(c_valid, dma_bytes)` (`<= 4096`) */
    uint32_t          in_row_stride;  /* `0` -> `row_bytes` */
    uint32_t          out_row_stride; /* `0` -> `row_bytes` */
    bool              is_rmsnorm;     /* `false` = `LAYERNORM`, `true` = `RMSNORM` */
    bool              per_channel;    /* `true` = per-channel `(gamma, beta)`, `false` = broadcast record 1 */
    litenpu_dtype_t   in_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           in_zp;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
} litenpu_norm_params_t;

int litenpu_emit_norm(litenpu_cmd_builder_t *b, const litenpu_norm_params_t *p);

/* 10. Row-Wise Deterministic Integer Softmax (`ROW_SOFTMAX`, incl. `causal_row_inc`) */
typedef struct {
    litenpu_ptr_ref_t input;
    litenpu_ptr_ref_t epilogue;          /* 1 record: `effective_bias = inv_out_q16`, `mult = exp_mult`, `rshift = exp_rshift` */
    litenpu_ptr_ref_t output;
    uint32_t          num_rows;          /* Total rows (`num_heads * seq_rows_per_head`) */
    uint32_t          c_valid;           /* Active columns per row (or initial `c_valid_base` when `causal_row_inc`) */
    uint32_t          row_bytes;         /* `0` -> `align_up(max(c_valid, max_c_valid), dma_bytes)` */
    uint32_t          in_row_stride;     /* `0` -> `row_bytes` */
    uint32_t          out_row_stride;    /* `0` -> `row_bytes` */
    bool              causal_row_inc;    /* `true` -> `row_c_valid(r) = min(max_c_valid, c_valid_base + r)` */
    uint32_t          c_valid_base;      /* Causal starting column count for row `0` (`0` -> `1`) */
    uint32_t          max_c_valid;       /* Causal upper column bound (`0` -> `c_valid`) */
    uint32_t          seq_rows_per_head; /* Rows per attention head (`0` -> `num_rows`; resets causal mask per head!) */
    litenpu_dtype_t   in_dtype;
    litenpu_dtype_t   out_dtype;
    int32_t           out_zp;
    int32_t           clamp_min;
    int32_t           clamp_max;
} litenpu_softmax_params_t;

int litenpu_emit_softmax(litenpu_cmd_builder_t *b, const litenpu_softmax_params_t *p);

/* 11. 2D Streaming DMA Engine (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`, `GATHER_ROWS`) */
typedef struct {
    litenpu_dma_submode_t submode;        /* `COPY_2D`, `FILL_CONST`, `RESIZE_NN`, or `GATHER_ROWS` */
    litenpu_ptr_ref_t     src;            /* Source tensor (`COPY_2D`, `RESIZE_NN`) or lookup table (`GATHER_ROWS`) */
    litenpu_ptr_ref_t     indices;        /* `int32_t` row index array when `submode == LITENPU_DMA_OP_GATHER_ROWS` */
    litenpu_ptr_ref_t     dst;            /* Destination tensor */
    uint32_t              num_rows;       /* Rows (`COPY_2D`, `FILL_CONST`, `GATHER_ROWS`) or `in_h` (`RESIZE_NN`) */
    uint32_t              in_w;           /* Input width in pixels when `submode == LITENPU_DMA_OP_RESIZE_NN` */
    uint32_t              row_bytes;      /* DMA-aligned bytes per row (or pixel stride `c_bytes` on `RESIZE_NN`) */
    uint32_t              src_row_stride; /* `0` -> `row_bytes` (or `in_w * row_bytes` on `RESIZE_NN`) */
    uint32_t              dst_row_stride; /* `0` -> `row_bytes` (or `(in_w * scale_w) * row_bytes` on `RESIZE_NN`) */
    uint8_t               fill_byte;      /* Constant fill value when `submode == LITENPU_DMA_OP_FILL_CONST` */
    uint8_t               scale_h;        /* Vertical integer upsample factor (`1..15`) for `RESIZE_NN` */
    uint8_t               scale_w;        /* Horizontal integer upsample factor (`1..15`) for `RESIZE_NN` */
    uint32_t              vocab_rows;     /* Optional table row upper bound (`tile_coord`) for `GATHER_ROWS` (`0` = unchecked) */
} litenpu_dma_2d_params_t;

int litenpu_emit_dma_2d(litenpu_cmd_builder_t *b, const litenpu_dma_2d_params_t *p);

/* Freestanding Bit-Exact CPU Quantization & Operator Fallback Helpers -------------------------- */

#ifndef __KERNEL__
int litenpu_cpu_quantize_f32(
    const float    *src_f32,
    void           *dst_q,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litenpu_dtype_t dst_dtype);

int litenpu_cpu_dequantize_f32(
    const void     *src_q,
    float          *dst_f32,
    size_t          num_elems,
    float           scale,
    int32_t         zero_point,
    litenpu_dtype_t src_dtype);
#endif

typedef struct {
    litenpu_op_t               op_type;
    const litenpu_core_caps_t *caps;           /* Optional caps for tile-packed weight layout decoding */
    const void                *in1;
    const void                *in2;            /* Secondary input or indices (`GATHER`) */
    const void                *weights;        /* Packed or raw weights */
    const void                *epilogue;       /* `litenpu_channel_epilogue_t` records */
    const uint8_t             *lut256;         /* Optional 256-byte LUT */
    void                      *out;
    uint32_t                   batch;
    uint32_t                   in_h;
    uint32_t                   in_w;
    uint32_t                   in_c;
    uint32_t                   out_h;
    uint32_t                   out_w;
    uint32_t                   out_c;
    uint32_t                   in1_row_stride;
    uint32_t                   in2_row_stride;
    uint32_t                   out_row_stride;
    uint8_t                    kh;
    uint8_t                    kw;
    uint8_t                    stride_h;
    uint8_t                    stride_w;
    uint8_t                    dilation_h;
    uint8_t                    dilation_w;
    uint8_t                    pad_top;
    uint8_t                    pad_left;
    uint8_t                    pad_bottom;
    uint8_t                    pad_right;
    litenpu_dtype_t            in1_dtype;
    litenpu_dtype_t            in2_dtype;
    litenpu_dtype_t            w_dtype;
    litenpu_dtype_t            out_dtype;
    int32_t                    in1_zp;
    int32_t                    in2_zp;
    int32_t                    out_zp;
    int32_t                    clamp_min;
    int32_t                    clamp_max;
    uint32_t                   group_size;
    uint32_t                   aux_param;      /* e.g. `kv_head_repeat`, `vocab_rows`, or `c_valid_base` */
    bool                       weights_packed;
    bool                       per_channel;
    bool                       asym_w_zp;
    bool                       transpose_b;
    bool                       broadcast_in2;
    bool                       exclude_pad;
    bool                       causal_mask;

    /* Optional extended fields (`0` / `false` / `NULL` preserve backward-compatible defaults) */
    uint32_t                   groups;                     /* Grouped `CONV2D`/`CONV_TRANSPOSE2D` (`0` -> `1`) */
    uint8_t                    transpose_subop;            /* `0` = `MAT2D`, `1` = `SWAP_MID` */
    uint32_t                   swap_d1;                    /* `SWAP_MID` `[B, D1, D2, C] -> [B, D2, D1, C]` */
    uint32_t                   swap_d2;
    litenpu_dtype_t            pre_lut_dtype;              /* `0` -> `out_dtype`; else overrides pre-LUT requant dtype */
    uint8_t                    pad_mode;                   /* `LITENPU_PAD_MODE_{CONSTANT,EDGE,REFLECT}` */
    uint8_t                    resize_mode;                /* `RESIZE_BILINEAR` (`RESIZE_MODE_* | RESIZE_COORD_*`) */
    bool                       resize_requant;             /* `RESIZE_BILINEAR`: apply `epilogue[0]` requantization */
    uint8_t                    d2s_flags;                  /* `LITENPU_D2S_FLAG_{CRD,S2D}` (`0` = `DCR`) */
    uint16_t                   blocksize;                  /* `DEPTH_TO_SPACE` / `SPACE_TO_DEPTH` factor */
    uint16_t                   num_groups;                 /* `GROUPNORM` groups (`0` -> `1`) */
    const void                *groupnorm_params;           /* `[eps_q16,0,0,0]` + `out_c * (gamma_q16, beta_q16)` (`NULL` -> `weights`) */
    uint8_t                    reduce_mode;                /* `LITENPU_REDUCE_MODE_{MEAN,MAX,MIN,SUM}` */
    uint8_t                    reduce_axis_mask;           /* Bitmask: `1=H, 2=W, 4=C` (`NHWC`) */
    const void                *where_y;                    /* `WHERE_SELECT` Y tensor (`NULL` if scalar) */
    uint32_t                   where_y_row_stride;         /* `WHERE_SELECT` Y row stride */
    uint8_t                    where_sflags;               /* `bit0=x_scalar, bit1=y_scalar, bit2=cond_i32` */
    uint8_t                    where_x_scalar_b;
    uint8_t                    where_y_scalar_b;
    uint16_t                   where_bcast_mask;           /* `[1:0]=cond, [3:2]=x, [5:4]=y` (`0=full,1=[1,1,C],2=[H,W,1],3=[1,1,1]`) */
    const uint8_t             *where_y_lut256;             /* Optional secondary 256B LUT for Y branch (`lut256` = X branch) */
    const int32_t             *prelu_slopes_q16;           /* `out_c` Q16 negative slopes (`NULL` -> `(const int32_t *)weights`) */
    bool                       deconv_interleave;          /* `CONV_TRANSPOSE2D` sub-pixel scatter-interleave sub-op */
    bool                       bmm_zp_bias_already_in_epi; /* `.pkg` `BMM`: `epi.effective_bias` already includes `k_padded*za*zb` */
    uint32_t                   k_padded_override;          /* `.pkg` `k_padded` for `BMM` `zp_bias` & packed `CONV2D` */
    bool                       spatial_im2col_packed;      /* `.pkg` `CONV2D`: per-group channel step padded to `tile_k` */
    bool                       epi_group_padded;           /* `.pkg` grouped `CONV2D`: `epilogue` aligned per group (`n_pad_g`) */
    bool                       strided_out_pad_zp;         /* Fill `[out_c .. out_row_stride)` tail with `(lut256 ? lut[out_zp] : out_zp)` */
    bool                       tile_blocked_in;            /* Input in `[mt, tile_m, k_tile]` blocked layout */
    bool                       tile_blocked_out;           /* Output in `[mt, nt, tile_m, tile_n]` blocked layout */
    bool                       argmax_out_i32;             /* `ARGMAX`: write 32-bit little-endian indices when true */
    uint32_t                   softmax_seq_rows_per_head;  /* `SOFTMAX`: rows per head for causal wrap (`0` -> `out_h * out_w`) */
} litenpu_cpu_op_desc_t;

int litenpu_cpu_exec_op(const litenpu_cpu_op_desc_t *op);

int litenpu_cpu_pad_2d(
    uint32_t    m_rows,
    uint32_t    k_cols,
    uint32_t    src_row_stride,
    uint32_t    m_padded,
    uint32_t    k_padded,
    uint8_t     pad_byte,
    const void *src,
    void       *dst);

void litenpu_cpu_compact_rows_inplace(
    void    *buf,
    uint32_t num_rows,
    uint32_t valid_cols,
    uint32_t src_row_stride);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_CMD_BUILDER_H */
