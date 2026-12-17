/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 runtime graph container / relocation-fixup infrastructure
 * (`litenpu_cmd_graph_t`, `litenpu_graph_reloc_t`), weight & epilogue packers,
 * and CPU fallback helpers. The sole op -> 64-byte `HWTileDesc` emitter is
 * `compiler/plan_emitter.py`; runtime only applies relocations/base bindings.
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

/* Static Command Graph Container & Relocation Fixup Metadata (`litenpu_cmd_graph_t`) ------------- */

/*
 * Runtime graph container and relocation-fixup metadata only: holds caller-provided or
 * `desc_bo`-backed 64-byte descriptors and records inline `OP_SET_BASE` fixups for `> 4 GiB`
 * 64-bit offsets so the scheduler can patch `binding.base_addrs[space_id] + base_delta` when
 * replaying a position-independent graph. Descriptor emission lives solely in
 * `compiler/plan_emitter.py` (low-level scheduler/fence tests may build descriptors directly with
 * the generated descriptor helpers); no op-level emitter or builder APIs live here.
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

/*
 * Handle-aware command graph lifecycle (`kernel_graph_handle` is a persistent
 * kernel-backend graph handle owned by this object):
 *   - Callers MUST zero-initialize a fresh `litenpu_cmd_graph_t` before the first
 *     `litenpu_cmd_graph_init` / `litenpu_cmd_graph_init_bo` call.
 *   - `init` / `init_bo` return `LITENPU_ERR_BUSY` without modifying the object when
 *     `kernel_graph_handle` is non-zero; release the handle explicitly first via
 *     `litenpu_sched_kernel_graph_release(dev, graph)`.
 *   - `reset` clears descriptor/reloc/finalized state while PRESERVING
 *     `kernel_graph_handle`: it never silently orphans or drops a live kernel graph.
 *     Callers must release the handle (and zero it) before repopulating and
 *     submitting new descriptors, otherwise the preserved handle remains BUSY for
 *     re-init and must not be reused for mutated descriptors.
 */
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
