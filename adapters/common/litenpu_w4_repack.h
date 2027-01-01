/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pure C99 GGUF-to-LiteNPU tile weight repacking library (Stage 4 / WP4B).
 *
 * Converts standard GGUF quantized weight tensors (`Q4_0`, `Q4_1`, `Q4_K`,
 * `Q6_K`, `Q8_0`) directly into LiteNPU hardware tile-packed weight buffers
 * (`W4A8` `UINT4` `GROUP_QUANT` or native `INT8` `W8A8`) for arbitrary
 * hardware geometry (`tile_n`, `tile_k`, `simd_k`, `lanes_n`, `dma_bytes`,
 * `group_size`).
 *
 * Coupling & safety invariants:
 *   - Includes ONLY public `litenpu.h` and standard C99 headers (zero
 *     dependency on `ggml.h`, internal driver headers, kernel headers,
 *     `compiler/`, or `core/`).
 *   - Zero global mutable state: every function is pure and reentrant.
 *   - Mathematical INT32 accumulator anti-overflow headroom: every W4A8
 *     channel's 10-bit `g_mult` scale is bounded by exact per-channel L1
 *     weight norms so `sum_g g_mult * (x_s8 . (w_s4 - g_wzp))` can never
 *     wrap 32-bit signed `TileAccumulator` (`[-2^31, 2^31 - 1]`) even for
 *     adversarial `x_s8 = +/-128` at `K = 16384+`.
 */

#ifndef LITENPU_ADAPTERS_COMMON_LITENPU_W4_REPACK_H
#define LITENPU_ADAPTERS_COMMON_LITENPU_W4_REPACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Self-Contained GGUF Block Format Definitions (Zero `ggml.h` Dependency) ---------------------- */

#define LITENPU_GGUF_QK4_0            32u
#define LITENPU_GGUF_QK4_1            32u
#define LITENPU_GGUF_QK8_0            32u
#define LITENPU_GGUF_QK_K             256u
#define LITENPU_GGUF_K_SCALE_SIZE     12u

#define LITENPU_GGUF_BLOCK_Q4_0_BYTES 18u
#define LITENPU_GGUF_BLOCK_Q4_1_BYTES 20u
#define LITENPU_GGUF_BLOCK_Q4_K_BYTES 144u
#define LITENPU_GGUF_BLOCK_Q6_K_BYTES 210u
#define LITENPU_GGUF_BLOCK_Q8_0_BYTES 34u

#define LITENPU_REPACK_W4_GMULT_MAX   1023u
#define LITENPU_REPACK_W4_GWZP_MIN    (-32)
#define LITENPU_REPACK_W4_GWZP_MAX    31

typedef enum {
    LITENPU_GGUF_QTYPE_Q4_0 = 0, /* block=32,  18 B: fp16 d, 16B nibbles */
    LITENPU_GGUF_QTYPE_Q4_1 = 1, /* block=32,  20 B: fp16 d, fp16 m, 16B nibbles */
    LITENPU_GGUF_QTYPE_Q4_K = 2, /* block=256, 144 B: fp16 d, fp16 dmin, 12B scales, 128B qs */
    LITENPU_GGUF_QTYPE_Q6_K = 3, /* block=256, 210 B: 128B ql, 64B qh, 16B scales, fp16 d */
    LITENPU_GGUF_QTYPE_Q8_0 = 4  /* block=32,  34 B: fp16 d, 32B int8 qs */
} litenpu_gguf_qtype_t;

/* Exact little-endian wire representations matching upstream `ggml` block layouts. */
typedef struct {
    uint8_t d[2];
    uint8_t qs[LITENPU_GGUF_QK4_0 / 2u];
} litenpu_gguf_block_q4_0_t;

typedef struct {
    uint8_t d[2];
    uint8_t m[2];
    uint8_t qs[LITENPU_GGUF_QK4_1 / 2u];
} litenpu_gguf_block_q4_1_t;

typedef struct {
    uint8_t d[2];
    uint8_t dmin[2];
    uint8_t scales[LITENPU_GGUF_K_SCALE_SIZE];
    uint8_t qs[LITENPU_GGUF_QK_K / 2u];
} litenpu_gguf_block_q4_k_t;

typedef struct {
    uint8_t ql[LITENPU_GGUF_QK_K / 2u];
    uint8_t qh[LITENPU_GGUF_QK_K / 4u];
    int8_t  scales[LITENPU_GGUF_QK_K / 16u];
    uint8_t d[2];
} litenpu_gguf_block_q6_k_t;

typedef struct {
    uint8_t d[2];
    int8_t  qs[LITENPU_GGUF_QK8_0];
} litenpu_gguf_block_q8_0_t;

#define LITENPU_GGUF_BLOCK_ASSERT_(cond, ident) \
    typedef char litenpu_gguf_block_assert_##ident[(cond) ? 1 : -1]
LITENPU_GGUF_BLOCK_ASSERT_(sizeof(litenpu_gguf_block_q4_0_t) == LITENPU_GGUF_BLOCK_Q4_0_BYTES, q4_0_18);
LITENPU_GGUF_BLOCK_ASSERT_(sizeof(litenpu_gguf_block_q4_1_t) == LITENPU_GGUF_BLOCK_Q4_1_BYTES, q4_1_20);
LITENPU_GGUF_BLOCK_ASSERT_(sizeof(litenpu_gguf_block_q4_k_t) == LITENPU_GGUF_BLOCK_Q4_K_BYTES, q4_k_144);
LITENPU_GGUF_BLOCK_ASSERT_(sizeof(litenpu_gguf_block_q6_k_t) == LITENPU_GGUF_BLOCK_Q6_K_BYTES, q6_k_210);
LITENPU_GGUF_BLOCK_ASSERT_(sizeof(litenpu_gguf_block_q8_0_t) == LITENPU_GGUF_BLOCK_Q8_0_BYTES, q8_0_34);
#undef LITENPU_GGUF_BLOCK_ASSERT_

/* Hardware Geometry & N-Shard Descriptors ------------------------------------------------------ */

/*
 * Explicit hardware tile geometry passed to every repack function.
 * Never hardcode board parameters; populate from `litenpu_get_hw_info()` via
 * `litenpu_repack_geom_from_hw_info()` or from explicit test geometry.
 */
typedef struct {
    uint32_t tile_n;      /* Output channel tile width (e.g. 16, 32) */
    uint32_t tile_k;      /* K-dimension tile width (e.g. 16, 32) */
    uint32_t simd_k;      /* SIMD K lanes per MAC step (e.g. 4, 8) */
    uint32_t lanes_n;     /* Parallel N lanes per MAC step (e.g. 8, 16) */
    uint32_t dma_bytes;   /* DMA bus width in bytes (e.g. 16, 32) */
    uint32_t group_size;  /* W4A8 group size: 0 (auto=32), 32, 64, or 128; ignored for INT8 */
} litenpu_repack_geom_t;

typedef struct {
    uint32_t n_start;      /* Starting logical output row (always a multiple of tile_n) */
    uint32_t n_count;      /* Logical rows owned by this shard */
    uint32_t n_padded;     /* tile_n-aligned padded rows for this shard */
    size_t   packed_bytes; /* Exact packed byte size for this shard */
    uint32_t num_groups;   /* K-groups per row (0 for INT8) */
} litenpu_repack_shard_info_t;

static inline void litenpu_repack_geom_from_hw_info(
    const litenpu_hw_info_t *hw,
    uint32_t                 group_size,
    litenpu_repack_geom_t   *geom_out)
{
    if (hw == NULL || geom_out == NULL) {
        return;
    }
    geom_out->tile_n     = hw->tile_n;
    geom_out->tile_k     = hw->tile_k;
    geom_out->simd_k     = hw->simd_k;
    geom_out->lanes_n    = hw->lanes_n;
    geom_out->dma_bytes  = hw->dma_bytes;
    geom_out->group_size = group_size;
}

/* Query & Sizing Helpers ----------------------------------------------------------------------- */

/* Number of elements per GGUF block (32 for Q4_0/Q4_1/Q8_0; 256 for Q4_K/Q6_K; 0 on invalid). */
uint32_t litenpu_repack_gguf_block_elems(litenpu_gguf_qtype_t qtype);

/* Byte size of one GGUF block (18/20/144/210/34; 0 on invalid). */
size_t litenpu_repack_gguf_block_bytes(litenpu_gguf_qtype_t qtype);

/* Byte size of one GGUF weight row of length `k_cols` (0 if invalid or misaligned). */
size_t litenpu_repack_gguf_row_bytes(litenpu_gguf_qtype_t qtype, uint32_t k_cols);

/* Target LiteNPU weight dtype (`LITENPU_DTYPE_UINT4` for Q4_*, `LITENPU_DTYPE_INT8` for Q6_K/Q8_0). */
uint8_t litenpu_repack_target_w_dtype(litenpu_gguf_qtype_t qtype);

/* True when the format has per-subblock min/offset residual terms (`Q4_1`, `Q4_K`). */
bool litenpu_repack_needs_subblock_bias(litenpu_gguf_qtype_t qtype);

/* Effective W4A8 group size for `(qtype, geom)` (0 for INT8 targets, 0 if invalid). */
uint32_t litenpu_repack_effective_group_size(
    litenpu_gguf_qtype_t         qtype,
    const litenpu_repack_geom_t *geom);

/*
 * Global worst-case 10-bit `g_mult` cap guaranteeing that even if every weight
 * has magnitude `max_abs_w` and every activation is `+/-128`, the 32-bit signed
 * `TileAccumulator` cannot wrap across `k_elems`:
 *   cap = min(1023, floor(INT32_MAX / (k_elems * 128 * max_abs_w))).
 */
uint32_t litenpu_repack_w4_gmult_cap_worstcase(uint32_t k_elems, uint32_t max_abs_w);

/*
 * Compute exact packed byte size, padded dimensions, and group count for a
 * `[n_rows, k_cols]` GGUF weight tensor under hardware geometry `geom`.
 * Returns `LITENPU_OK` or negative `LITENPU_ERR_*`.
 */
int litenpu_repack_packed_bytes(
    litenpu_gguf_qtype_t         qtype,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    size_t                      *packed_bytes_out,
    uint32_t                    *n_padded_out,
    uint32_t                    *k_padded_out,
    uint32_t                    *num_groups_out);

/*
 * Partition `n_rows` into `num_shards` `tile_n`-aligned shards (e.g., 2 shards
 * for dual-core `TENSOR_SHARD`), distributing N-tiles as evenly as possible.
 */
int litenpu_repack_plan_n_shards(
    litenpu_gguf_qtype_t         qtype,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                     num_shards,
    litenpu_repack_shard_info_t *shards_out);

/* Repack & Reference Dequantization APIs ------------------------------------------------------- */

/*
 * Repack contiguous row slice `[n_start, n_start + n_count)` of a GGUF weight
 * matrix `[N, k_cols]` into `dst_packed` (exact LiteNPU tile layout).
 *
 * Parameters:
 *   - `src_gguf`: pointer to the beginning of the full `[N, k_cols]` GGUF tensor.
 *   - `n_start`: starting row index in `src_gguf`.
 *   - `n_count`: number of rows to repack (packed as `align_up(n_count, tile_n)`).
 *   - `super_scale_out`: required `float[n_count]`, per-channel FP32 output scale.
 *   - `subblock_bias_out`: optional `float[n_count * num_groups]` (may be NULL).
 *       For `Q4_1`/`Q4_K`, stores exact per-subblock residual offset
 *       `r[n, g] = off_g + (super_scale[n] * g_mult[n, g]) * (8 + g_wzp[n, g])`
 *       so host dequant computes:
 *         `Y[m, n] = alpha_x[m] * (Y_i32[m, n] * super_scale[n]
 *                                  + sum_g r[n, g] * x_subblock_sum[m, g])`.
 *       For `Q4_0`, filled with `0.0f` when non-NULL; ignored for `Q6_K`/`Q8_0`.
 *   - `subblock_bias_floats`: capacity of `subblock_bias_out` in floats (ignored if NULL).
 */
int litenpu_repack_gguf_rows(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_start,
    uint32_t                     n_count,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    void                        *dst_packed,
    size_t                       dst_packed_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats);

/* Convenience wrapper for repacking all `n_rows` rows starting at row 0. */
int litenpu_repack_gguf(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    void                        *dst_packed,
    size_t                       dst_packed_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats);

/*
 * One-shot N-sharded repack directly into `num_shards` independent `tile_n`-aligned
 * shard buffers with zero intermediate copies.
 * `super_scale_out` receives all `n_rows` floats contiguously; optional
 * `subblock_bias_out` receives `n_rows * num_groups` floats contiguously.
 * Optional `shards_out` (length `num_shards`) receives the shard metadata.
 */
int litenpu_repack_gguf_sharded(
    litenpu_gguf_qtype_t         qtype,
    const void                  *src_gguf,
    uint32_t                     n_rows,
    uint32_t                     k_cols,
    const litenpu_repack_geom_t *geom,
    uint32_t                     num_shards,
    void *const                 *dst_packed_shards,
    const size_t                *dst_packed_shard_bytes,
    float                       *super_scale_out,
    float                       *subblock_bias_out,
    size_t                       subblock_bias_floats,
    litenpu_repack_shard_info_t *shards_out);

/* Reference FP32 row dequantizer for any supported GGUF type (`Q4_0/Q4_1/Q4_K/Q6_K/Q8_0`). */
int litenpu_gguf_dequant_row_f32(
    litenpu_gguf_qtype_t qtype,
    const void          *src_row,
    uint32_t             k_cols,
    float               *dst_f32);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_COMMON_LITENPU_W4_REPACK_H */
