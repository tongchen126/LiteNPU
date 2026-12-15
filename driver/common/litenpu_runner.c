/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 Model/Subgraph Runner unifying `.pkg.bin` (1-IO & Multi-IO)
 * execution over `litenpu_bo_t`, `litenpu_cmd_builder_t`, `litenpu_scheduler`, and
 * `litenpu_cpu_exec_pkg_layer`.
 *
 * Zero OS/POSIX/libc headers, zero direct `malloc`/`free`/`sbrk`, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"

/* Static Bare-Metal Pool Capacities ------------------------------------------------------------ */

#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  1u
#endif
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  4u
#endif

#ifndef LITENPU_RUNNER_STATIC_DESC_CAP
#define LITENPU_RUNNER_STATIC_DESC_CAP   1024u
#endif

#ifndef LITENPU_RUNNER_STATIC_RELOC_CAP
#define LITENPU_RUNNER_STATIC_RELOC_CAP  64u
#endif

#ifndef LITENPU_RUNNER_STATIC_STREAM_CAP
#define LITENPU_RUNNER_STATIC_STREAM_CAP 64u
#endif

#ifndef LITENPU_RUNNER_HEAP_STREAM_DESC_CAP
#define LITENPU_RUNNER_HEAP_STREAM_DESC_CAP 256u
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_LAYERS
#define LITENPU_RUNNER_STATIC_MAX_LAYERS 256u
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_SEGS
#define LITENPU_RUNNER_STATIC_MAX_SEGS   64u
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_IO
#define LITENPU_RUNNER_STATIC_MAX_IO     32u
#endif

#define LITENPU_RUNNER_MAX_PKG_IO        127u
#define LITENPU_RUNNER_DEFAULT_TIMEOUT_MS 5000u

/* Internal Execution Plan Types ---------------------------------------------------------------- */

typedef enum {
    RUNNER_LAYER_NOOP      = 0,
    RUNNER_LAYER_PURE_HW   = 1,
    RUNNER_LAYER_HYBRID_HW = 2,
    RUNNER_LAYER_CPU       = 3
} runner_layer_kind_t;

typedef enum {
    RUNNER_STEP_HW_BAKED_SEG  = 0,
    RUNNER_STEP_HW_STREAM_SEG = 1,
    RUNNER_STEP_HYBRID_LAYER  = 2,
    RUNNER_STEP_CPU_LAYER     = 3
} runner_step_kind_t;

typedef struct {
    uint8_t  kind;
    uint32_t start_layer;
    uint32_t end_layer;
    uint32_t graph_idx;
} runner_step_t;

typedef struct {
    litenpu_device_t              *dev;
    const litenpu_binding_table_t *bindings;
    const litenpu_submit_opts_t   *opts;
    uint32_t                       timeout_ms;
    int                            first_err;
    uint64_t                       hw_cyc;
    uint64_t                       stl_cyc;
} runner_stream_ctx_t;

struct litenpu_runner {
    litenpu_device_t         *dev;
    litenpu_runner_cfg_t      cfg;
    litenpu_pkg_header_t      hdr;
    litenpu_core_caps_t       caps;
    uint32_t                  effective_core;
    uint32_t                  num_cores;

    /* Resident package metadata copies (independent of caller `pkg_blob` lifetime) */
    litenpu_layer_desc_t     *layers;
    uint32_t                  num_layers;
    uint8_t                  *layer_kinds;
    bool                     *layer_use_hw;

    /* Parsed 1-IO / Multi-IO descriptors */
    litenpu_io_info_t        *inputs;
    uint32_t                  num_inputs;
    litenpu_io_info_t        *outputs;
    uint32_t                  num_outputs;

    /* Device Buffer Objects */
    litenpu_bo_t             *weights_bo;
    litenpu_bo_t             *epilogue_bo;
    litenpu_bo_t             *arena_bo;
    litenpu_bo_t             *arena_slots[LITENPU_RUNNER_MAX_ARENA_SLOTS];
    litenpu_bo_t             *onchip_fallback_slots[LITENPU_RUNNER_MAX_ARENA_SLOTS];
    uint32_t                  num_arena_slots;
    litenpu_bo_t             *onchip_bo;
    litenpu_bo_t             *onchip_fallback_bo;
    bool                      use_hw_onchip;
    uint64_t                  req_onchip_bytes;
    litenpu_runner_out_t     *async_slot_outs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
    litenpu_runner_out_t      static_async_slot_outs[LITENPU_RUNNER_MAX_ARENA_SLOTS][LITENPU_RUNNER_STATIC_MAX_IO];

    /* Direct zero-copy I/O eligibility for 1-IO fast path */
    bool                      can_direct_in;
    uint32_t                  direct_in_layer;
    bool                      can_direct_out;
    uint32_t                  direct_out_layer;

    /* Pre-computed execution plan & baked CommandGraphs */
    runner_step_t            *steps;
    uint32_t                  num_steps;
    litenpu_cmd_graph_t      *graphs;
    uint32_t                  num_graphs;
    uint32_t                  max_graphs;

    litenpu_hw_tile_desc_t   *desc_buf;
    uint32_t                  desc_cap;
    litenpu_graph_reloc_t    *reloc_buf;
    uint32_t                  reloc_cap;
    litenpu_hw_tile_desc_t   *stream_desc_buf;
    uint32_t                  stream_desc_cap;

    /* Layer accounting & static telemetry */
    uint32_t                  hw_layers;
    uint32_t                  cpu_fallback_layers;
    uint64_t                  logical_ops;
    uint64_t                  padded_ops;

    /* Allocation ownership tracking */
    int32_t                   static_slot;
    bool                      owns_heap_runner;
    bool                      owns_static_descs;
    void                     *heap_layers;
    void                     *heap_layer_kinds;
    void                     *heap_layer_use_hw;
    void                     *heap_inputs;
    void                     *heap_outputs;
    void                     *heap_steps;
    void                     *heap_graphs;
    void                     *heap_descs;
    void                     *heap_relocs;
    void                     *heap_stream_descs;

    /* Static fallback arrays for zero-malloc bare-metal operation */
    litenpu_layer_desc_t      static_layers[LITENPU_RUNNER_STATIC_MAX_LAYERS];
    uint8_t                   static_layer_kinds[LITENPU_RUNNER_STATIC_MAX_LAYERS];
    bool                      static_layer_use_hw[LITENPU_RUNNER_STATIC_MAX_LAYERS];
    litenpu_io_info_t         static_inputs[LITENPU_RUNNER_STATIC_MAX_IO];
    litenpu_io_info_t         static_outputs[LITENPU_RUNNER_STATIC_MAX_IO];
    runner_step_t             static_steps[LITENPU_RUNNER_STATIC_MAX_LAYERS];
    litenpu_cmd_graph_t       static_graphs[LITENPU_RUNNER_STATIC_MAX_SEGS];
    litenpu_graph_reloc_t     static_relocs[LITENPU_RUNNER_STATIC_RELOC_CAP];
    litenpu_hw_tile_desc_t    static_stream_descs[LITENPU_RUNNER_STATIC_STREAM_CAP];
};

/* Static Bare-Metal Runner & Descriptor Pools -------------------------------------------------- */

static uint32_t               g_runner_pool_spin = 0u;
static struct litenpu_runner  g_static_runners[LITENPU_RUNNER_STATIC_MAX_SLOTS];
static uint8_t                g_static_runner_used[LITENPU_RUNNER_STATIC_MAX_SLOTS];
static litenpu_hw_tile_desc_t g_static_runner_descs[LITENPU_RUNNER_STATIC_DESC_CAP];
static bool                   g_static_descs_in_use = false;

/* Freestanding Math, Alignment & Layer Geometry Helpers (Zero 64-Bit `/` or `%`) -------------- */

static uint64_t runner_udiv64(uint64_t num, uint64_t den)
{
    uint64_t quot = 0ULL;
    uint64_t rem  = 0ULL;
    int bit;

    if (den == 0ULL || num < den) {
        return 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        return (uint64_t)((uint32_t)num / (uint32_t)den);
    }
    for (bit = 63; bit >= 0; --bit) {
        rem = (rem << 1) | ((num >> (uint32_t)bit) & 1ULL);
        if (rem >= den) {
            rem  -= den;
            quot |= (1ULL << (uint32_t)bit);
        }
    }
    return quot;
}

static inline uint32_t runner_align_up_u32(uint32_t val, uint32_t align)
{
    if (align <= 1u) {
        return val;
    }
    if ((align & (align - 1u)) == 0u) {
        return (val + align - 1u) & ~(align - 1u);
    }
    return ((val + align - 1u) / align) * align;
}

static inline uint64_t runner_align_up_u64(uint64_t val, uint64_t align)
{
    uint64_t rem;
    if (align <= 1ULL) {
        return val;
    }
    if ((align & (align - 1ULL)) == 0ULL) {
        if (val > (~(uint64_t)0ULL - (align - 1ULL))) {
            return ~(uint64_t)0ULL;
        }
        return (val + align - 1ULL) & ~(align - 1ULL);
    }
    rem = val - runner_udiv64(val, align) * align;
    if (rem == 0ULL) {
        return val;
    }
    return (val > (~(uint64_t)0ULL - (align - rem)))
        ? ~(uint64_t)0ULL
        : (val + (align - rem));
}

static inline bool runner_is_aligned_u64(uint64_t val, uint64_t align)
{
    if (align <= 1ULL) {
        return true;
    }
    if ((align & (align - 1ULL)) == 0ULL) {
        return (val & (align - 1ULL)) == 0ULL;
    }
    return (val - runner_udiv64(val, align) * align) == 0ULL;
}

static inline uint64_t runner_align_up64(uint64_t val)
{
    return (val + 63ULL) & ~63ULL;
}

static inline uint16_t runner_aux_u16(const litenpu_layer_desc_t *layer)
{
    return (uint16_t)((uint16_t)layer->reserved3 | ((uint16_t)layer->reserved4 << 8));
}

static inline uint8_t runner_out_dtype(const litenpu_layer_desc_t *layer)
{
    uint8_t dt = (uint8_t)(layer->out_dtype & 0xFFu);
    return (dt == 0u) ? (uint8_t)LITENPU_DTYPE_INT8 : dt;
}

static inline uint8_t runner_in2_dtype(const litenpu_layer_desc_t *layer)
{
    if ((layer->reserved5 & LITENPU_SUBFLAG_IN2_UINT8) != 0u ||
        layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        return (uint8_t)LITENPU_DTYPE_UINT8;
    }
    return (uint8_t)LITENPU_DTYPE_INT8;
}

static inline uint8_t runner_pre_lut_dtype(const litenpu_layer_desc_t *layer)
{
    if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
        return ((layer->reserved5 & LITENPU_SUBFLAG_PRE_LUT_UINT8) != 0u)
            ? (uint8_t)LITENPU_DTYPE_UINT8
            : (uint8_t)LITENPU_DTYPE_INT8;
    }
    return runner_out_dtype(layer);
}

static inline uint8_t runner_pack_clamp_byte(int16_t val, uint8_t dt_code)
{
    if (dt_code == (uint8_t)LITENPU_DTYPE_UINT8) {
        if (val < 0) {
            return 0u;
        }
        if (val > 255) {
            return 255u;
        }
        return (uint8_t)val;
    }
    if (val < -128) {
        return (uint8_t)(int8_t)(-128);
    }
    if (val > 127) {
        return 127u;
    }
    return (uint8_t)(int8_t)val;
}

static inline bool runner_layer_in_onchip(const litenpu_layer_desc_t *layer)
{
    return (layer->out_dtype & LITENPU_LAYER_SPACE_IN_ONCHIP) != 0u;
}

static inline bool runner_layer_in2_onchip(const litenpu_layer_desc_t *layer)
{
    return (layer->out_dtype & LITENPU_LAYER_SPACE_IN2_ONCHIP) != 0u;
}

static inline bool runner_layer_out_onchip(const litenpu_layer_desc_t *layer)
{
    return (layer->out_dtype & LITENPU_LAYER_SPACE_OUT_ONCHIP) != 0u;
}

static inline bool runner_is_noop_alias(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return true;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
        (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
        runner_layer_in_onchip(layer) == runner_layer_out_onchip(layer) &&
        layer->in_arena_off == layer->out_arena_off) {
        return true;
    }
    return false;
}

static inline bool runner_layer_uses_in2(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        return (layer->reserved0 & (LITENPU_GATHER_R0_WEIGHT_TABLE | LITENPU_GATHER_R0_CONST_INDICES)) == 0u;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        return (layer->reserved0 & 1u) == 0u;
    }
    return (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
            layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
            layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL);
}

static inline uint32_t runner_anti_conflict_stride(uint32_t row_bytes)
{
    if (row_bytes >= LITENPU_PAD64_MIN_STRIDE && (row_bytes & (LITENPU_PAD64_CONFLICT_MOD - 1u)) == 0u) {
        return runner_align_up_u32(row_bytes, LITENPU_ALIGN_BYTES) + LITENPU_PAD64_EXTRA_BYTES;
    }
    return row_bytes;
}

static inline uint32_t runner_src1_stride(const litenpu_core_caps_t *caps, const litenpu_layer_desc_t *layer)
{
    uint32_t tn   = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
    uint32_t base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_IN) != 0u)
        ? runner_align_up_u32(layer->in_c, tn)
        : (uint32_t)layer->in_c;
    return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_IN) != 0u)
        ? runner_anti_conflict_stride(base)
        : base;
}

static inline uint32_t runner_src2_stride(const litenpu_core_caps_t *caps, const litenpu_layer_desc_t *layer)
{
    uint32_t tn   = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
    uint32_t cols = (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL)
        ? (((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? (uint32_t)layer->in_c : (uint32_t)layer->out_c)
        : (uint32_t)layer->in_c;
    uint32_t base = ((layer->reserved5 & LITENPU_SUBFLAG_STRIDED_IN2) != 0u)
        ? runner_align_up_u32(cols, tn)
        : cols;
    bool has_p64 = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                    layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
                    layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) &&
                   ((layer->reserved0 & LITENPU_R0_PAD64_IN2) != 0u);
    return has_p64 ? runner_anti_conflict_stride(base) : base;
}

static inline uint32_t runner_dst_stride(const litenpu_core_caps_t *caps, const litenpu_layer_desc_t *layer)
{
    uint32_t tn   = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
    uint32_t base = ((layer->flags & LITENPU_LAYER_FLAG_STRIDED_OUT) != 0u)
        ? runner_align_up_u32(layer->out_c, tn)
        : (uint32_t)layer->out_c;
    return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
        ? runner_anti_conflict_stride(base)
        : base;
}

static void runner_unpack_kernel_5b(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *kh_out,
    uint32_t                   *kw_out,
    uint32_t                   *sh_out,
    uint32_t                   *sw_out)
{
    uint32_t kh = (uint32_t)((layer->kernel_packed >> 12) & 0x0Fu);
    uint32_t kw = (uint32_t)((layer->kernel_packed >> 8)  & 0x0Fu);
    uint32_t sh = (uint32_t)((layer->kernel_packed >> 4)  & 0x0Fu);
    uint32_t sw = (uint32_t)(layer->kernel_packed         & 0x0Fu);
    if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) {
        uint32_t hi = (uint32_t)layer->reserved1;
        kh |= ((hi >> 7) & 1u) << 4;
        kw |= ((hi >> 6) & 1u) << 4;
        sh |= ((hi >> 5) & 1u) << 4;
        sw |= ((hi >> 4) & 1u) << 4;
    }
    *kh_out = kh;
    *kw_out = kw;
    *sh_out = (sh == 0u) ? 1u : sh;
    *sw_out = (sw == 0u) ? 1u : sw;
}

static void runner_bmm_dims(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *batch_out,
    uint32_t                   *m_per_out)
{
    uint32_t aux_b = (uint32_t)runner_aux_u16(layer);
    uint32_t batch = (aux_b > 0u) ? aux_b : 1u;
    uint32_t m_per = (batch > 1u && layer->in_h == batch && layer->out_h == batch)
        ? (uint32_t)layer->in_w
        : ((uint32_t)layer->out_h * (uint32_t)layer->out_w);
    *batch_out = batch;
    *m_per_out = m_per;
}

static int runner_transpose_dims(
    const litenpu_layer_desc_t *layer,
    uint32_t                   *batch_out,
    uint32_t                   *in_rows_out,
    uint32_t                   *out_rows_out)
{
    uint8_t subop = layer->reserved0;
    if (subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
        uint64_t m_rows  = (uint64_t)layer->out_c;
        uint64_t n_cols  = (uint64_t)layer->in_c;
        uint64_t aux_b   = (uint64_t)runner_aux_u16(layer);
        uint64_t in_tot  = (uint64_t)layer->in_h * (uint64_t)layer->in_w;
        uint64_t out_tot = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
        uint64_t batch   = 1ULL;
        if (m_rows == 0ULL || n_cols == 0ULL) {
            return LITENPU_ERR_BOUNDS;
        }
        if (aux_b > 1ULL) {
            batch = aux_b;
        } else if (in_tot >= m_rows && out_tot >= n_cols &&
                   in_tot <= 0xFFFFFFFFULL && out_tot <= 0xFFFFFFFFULL &&
                   ((uint32_t)in_tot % (uint32_t)m_rows) == 0u &&
                   ((uint32_t)out_tot % (uint32_t)n_cols) == 0u &&
                   ((uint32_t)in_tot / (uint32_t)m_rows) == ((uint32_t)out_tot / (uint32_t)n_cols)) {
            batch = (uint64_t)((uint32_t)in_tot / (uint32_t)m_rows);
        }
        if ((in_tot != m_rows && in_tot != (batch * m_rows)) ||
            (out_tot != n_cols && out_tot != (batch * n_cols))) {
            return LITENPU_ERR_BOUNDS;
        }
        *batch_out    = (uint32_t)batch;
        *in_rows_out  = (uint32_t)m_rows;
        *out_rows_out = (uint32_t)n_cols;
        return LITENPU_OK;
    }

    if (subop == (uint8_t)LITENPU_TRANSPOSE_SUBOP_SWAP_MID) {
        uint32_t ch    = (uint32_t)layer->in_c;
        uint32_t d1    = (uint32_t)layer->out_w;
        uint32_t d2    = (uint32_t)layer->in_w;
        uint32_t aux_b = (uint32_t)runner_aux_u16(layer);
        uint32_t batch = 1u;
        uint64_t prod  = (uint64_t)d1 * (uint64_t)d2;
        if (ch == 0u || ch != (uint32_t)layer->out_c || d1 == 0u || d2 == 0u || prod > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        if (layer->in_h == d1 && layer->out_h == d2) {
            batch = (aux_b > 0u) ? aux_b : 1u;
        } else if ((layer->in_h % d1) == 0u && (layer->out_h % d2) == 0u &&
                   (layer->in_h / d1) == (layer->out_h / d2) && (layer->in_h / d1) > 0u) {
            batch = (uint32_t)layer->in_h / d1;
        } else {
            return LITENPU_ERR_BOUNDS;
        }
        *batch_out    = batch;
        *in_rows_out  = (uint32_t)prod;
        *out_rows_out = (uint32_t)prod;
        return LITENPU_OK;
    }

    return LITENPU_ERR_UNSUPPORTED_OP;
}

static uint64_t runner_norm_total_rows(const litenpu_layer_desc_t *layer)
{
    uint64_t base_m    = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
    bool     is_causal = (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) &&
                         ((layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u);
    uint64_t aux_b     = (uint64_t)runner_aux_u16(layer);
    uint64_t batch     = (!is_causal && aux_b > 1ULL && (uint64_t)layer->m_padded != base_m) ? aux_b : 1ULL;
    return base_m * batch;
}

static uint64_t runner_total_in_rows(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        runner_bmm_dims(layer, &b, &m);
        return (uint64_t)b * (uint64_t)m;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (runner_transpose_dims(layer, &b, &ir, &orows) == LITENPU_OK) {
            return (uint64_t)b * (uint64_t)ir;
        }
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        return runner_norm_total_rows(layer);
    }
    return (uint64_t)layer->in_h * (uint64_t)layer->in_w;
}

static uint64_t runner_total_out_rows(const litenpu_layer_desc_t *layer)
{
    if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t b = 1u, m = 0u;
        runner_bmm_dims(layer, &b, &m);
        return (uint64_t)b * (uint64_t)m;
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t b = 1u, ir = 0u, orows = 0u;
        if (runner_transpose_dims(layer, &b, &ir, &orows) == LITENPU_OK) {
            return (uint64_t)b * (uint64_t)orows;
        }
    }
    if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        return runner_norm_total_rows(layer);
    }
    return (uint64_t)layer->out_h * (uint64_t)layer->out_w;
}

static uint64_t runner_gemm_ntile_weight_bytes(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer,
    uint32_t                    k_span)
{
    uint64_t tn        = (caps->tile_n > 0u)    ? (uint64_t)caps->tile_n    : 16ULL;
    uint64_t tk        = (caps->tile_k > 0u)    ? (uint64_t)caps->tile_k    : 16ULL;
    uint64_t dma_bytes = (caps->dma_bytes > 0u) ? (uint64_t)caps->dma_bytes : 16ULL;
    bool     w_is_4b;

    if (k_span == 0u) {
        return 0ULL;
    }
    w_is_4b = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
               layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    if (!w_is_4b) {
        return (uint64_t)k_span * tn;
    }
    {
        uint64_t num_kt  = (uint64_t)(k_span / (uint32_t)tk);
        uint64_t ktile_b = (tn * tk) / 2ULL;
        if ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) == 0u) {
            return num_kt * ktile_b;
        }
        {
            uint32_t group_size = 1u << (uint32_t)(layer->reserved1 & 0x0Fu);
            uint64_t num_grps   = ((uint64_t)k_span + (uint64_t)group_size - 1ULL) / (uint64_t)group_size;
            uint64_t hdr_b      = runner_align_up_u64(2ULL * tn, dma_bytes);
            return (num_grps * hdr_b) + (num_kt * ktile_b);
        }
    }
}

static uint32_t runner_hw_out_stride(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer)
{
    uint32_t tm        = (caps->tile_m > 0u)    ? (uint32_t)caps->tile_m    : 16u;
    uint32_t dma_bytes = (caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;
    uint32_t dst_str   = runner_dst_stride(caps, layer);
    uint64_t out_rows  = runner_total_out_rows(layer);
    bool     str_out   = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                           LITENPU_LAYER_FLAG_PAD64_OUT   |
                                           LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) != 0u);

    switch (layer->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D:
    case LITENPU_OP_BATCHED_MATMUL:
        return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u) ? dst_str : (uint32_t)layer->n_padded;

    case LITENPU_OP_DEPTHWISE_CONV2D:
    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        return ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u) ? dst_str : (uint32_t)layer->n_padded;

    case LITENPU_OP_TRANSPOSE_2D:
        if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint32_t min_s = runner_align_up_u32(layer->out_c, tm);
            return (str_out && dst_str >= min_s && (dst_str % dma_bytes) == 0u) ? dst_str : min_s;
        }
        return dst_str;

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX:
    case LITENPU_OP_GATHER: {
        uint32_t ch_ref = (layer->op_type == (uint8_t)LITENPU_OP_GATHER)
            ? (uint32_t)layer->out_c
            : (uint32_t)layer->in_c;
        uint32_t row_b = runner_align_up_u32(ch_ref, dma_bytes);
        if ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
            layer->n_padded >= row_b && (layer->n_padded % dma_bytes) == 0u) {
            return (uint32_t)layer->n_padded;
        }
        return (out_rows > 1ULL) ? dst_str : row_b;
    }

    default:
        return dst_str;
    }
}

static bool runner_layer_needs_compact(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer)
{
    uint64_t out_rows = runner_total_out_rows(layer);
    bool     str_out  = ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                                          LITENPU_LAYER_FLAG_PAD64_OUT   |
                                          LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) != 0u);

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        uint32_t groups  = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && runner_aux_u16(layer) > 1u)
            ? (uint32_t)runner_aux_u16(layer) : 1u;
        uint32_t c_out_g = (uint32_t)layer->out_c / groups;
        uint32_t n_pad_g = (uint32_t)layer->n_padded / groups;
        if (groups > 1u && n_pad_g > c_out_g) {
            return true;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL ||
        (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D &&
         layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) ||
        layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX ||
        layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        uint32_t hw_str = runner_hw_out_stride(caps, layer);
        if (!str_out && hw_str > (uint32_t)layer->out_c && out_rows > 1u) {
            return true;
        }
    }
    return false;
}

static void runner_accum_layer_ops(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer,
    uint64_t                   *logical_ops,
    uint64_t                   *padded_ops)
{
    uint32_t tm    = (caps->tile_m > 0u) ? (uint32_t)caps->tile_m : 16u;
    uint64_t m_log = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
    uint64_t n_log = (uint64_t)layer->out_c;

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        uint32_t k_log;
        if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
            uint32_t groups = (runner_aux_u16(layer) > 1u) ? (uint32_t)runner_aux_u16(layer) : 1u;
            runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
            if (kh == 0u) kh = 1u;
            if (kw == 0u) kw = 1u;
            k_log = kh * kw * ((uint32_t)layer->in_c / groups);
        } else {
            k_log = (uint32_t)layer->in_c;
        }
        *logical_ops += 2ULL * m_log * n_log * (uint64_t)k_log;
        *padded_ops  += 2ULL * (uint64_t)layer->m_padded * (uint64_t)layer->n_padded * (uint64_t)layer->k_padded;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per = 0u;
        uint32_t m_pad_tot;
        runner_bmm_dims(layer, &batch, &m_per);
        m_pad_tot = batch * runner_align_up_u32(m_per, tm);
        *logical_ops += 2ULL * (uint64_t)batch * (uint64_t)m_per * n_log * (uint64_t)layer->in_c;
        *padded_ops  += 2ULL * (uint64_t)m_pad_tot * (uint64_t)layer->n_padded * (uint64_t)layer->k_padded;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        if (kh == 0u) kh = 1u;
        if (kw == 0u) kw = 1u;
        *logical_ops += 2ULL * m_log * n_log * (uint64_t)(kh * kw);
        *padded_ops  += 2ULL * (uint64_t)layer->m_padded * (uint64_t)layer->n_padded * (uint64_t)(kh * kw);
    } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        uint64_t mult_ops = (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM) ? 4ULL : 3ULL;
        uint64_t rows     = (uint64_t)runner_norm_total_rows(layer);
        uint64_t ops      = mult_ops * rows * n_log;
        *logical_ops += ops;
        *padded_ops  += ops;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint64_t rows = (uint64_t)runner_total_in_rows(layer);
        uint64_t ops  = rows * (uint64_t)layer->in_c;
        *logical_ops += ops;
        *padded_ops  += ops;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
               layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
               layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
               layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D ||
               layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
               layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL ||
               layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT) {
        uint64_t ops = m_log * n_log;
        *logical_ops += ops;
        *padded_ops  += ops;
    }
}

/* Public Default Config, Size & IEEE 802.3 CRC32 ----------------------------------------------- */

void litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
}

size_t litenpu_runner_struct_size(void)
{
    return sizeof(litenpu_runner_t);
}

static const uint32_t g_runner_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t b = data[i];
        crc = (crc >> 4) ^ g_runner_crc32_nibble_tbl[(crc ^ b) & 0x0Fu];
        crc = (crc >> 4) ^ g_runner_crc32_nibble_tbl[(crc ^ (uint32_t)(b >> 4)) & 0x0Fu];
    }
    return ~crc;
}

/* Hardware Capability & Layer Feasibility Predicates ------------------------------------------- */

static bool runner_dtype_supported(const litenpu_core_caps_t *caps, uint8_t dt)
{
    if (dt >= 32u) {
        return false;
    }
    return (caps->dtype_mask & (1u << dt)) != 0u;
}

static bool runner_dma2d_hw_ok(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer,
    uint64_t                   *in_req_out,
    uint64_t                   *out_req_out)
{
    uint64_t dma_bytes = (caps->dma_bytes > 0u) ? (uint64_t)caps->dma_bytes : 16ULL;
    uint64_t s1_str    = (uint64_t)runner_src1_stride(caps, layer);
    uint64_t dst_str   = (uint64_t)runner_dst_stride(caps, layer);
    uint64_t in_req    = 0ULL;
    uint64_t out_req   = 0ULL;

    if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT) {
        uint8_t  axis_f = (uint8_t)(layer->reserved5 & (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W));
        uint64_t off    = (uint64_t)runner_aux_u16(layer);
        if (axis_f == (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) {
            return false;
        }
        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            uint64_t in_rows  = (uint64_t)layer->in_h * (uint64_t)layer->in_w;
            uint64_t byte_off = off * (uint64_t)layer->out_w * dst_str;
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u || layer->out_h == 0u ||
                layer->in_w != layer->out_w ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                (off + (uint64_t)layer->in_h) > (uint64_t)layer->out_h ||
                !runner_is_aligned_u64(byte_off, dma_bytes)) {
                return false;
            }
            if (s1_str == dst_str && s1_str == (uint64_t)layer->in_c &&
                runner_is_aligned_u64(in_rows * s1_str, dma_bytes)) {
                uint64_t tot_b = in_rows * s1_str;
                if (tot_b > 0xFFFFFFFFULL) {
                    return false;
                }
                in_req  = tot_b;
                out_req = byte_off + tot_b;
            } else {
                uint64_t row_b = runner_align_up_u64((uint64_t)layer->in_c, dma_bytes);
                if (in_rows > 0xFFFFFFFFULL || row_b > 0xFFFFFFFFULL ||
                    s1_str < row_b || dst_str < row_b ||
                    !runner_is_aligned_u64(s1_str, dma_bytes) ||
                    !runner_is_aligned_u64(dst_str, dma_bytes)) {
                    return false;
                }
                in_req  = (in_rows - 1ULL) * s1_str + row_b;
                out_req = byte_off + (in_rows - 1ULL) * dst_str + row_b;
            }
        } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            uint64_t row_b    = (uint64_t)layer->in_w * s1_str;
            uint64_t byte_off = off * dst_str;
            uint64_t dst_s    = (uint64_t)layer->out_w * dst_str;
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u || layer->out_w == 0u ||
                layer->in_h != layer->out_h ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                (off + (uint64_t)layer->in_w) > (uint64_t)layer->out_w ||
                s1_str != dst_str || row_b > 0xFFFFFFFFULL || dst_s > 0xFFFFFFFFULL ||
                !runner_is_aligned_u64(byte_off, dma_bytes) ||
                !runner_is_aligned_u64(row_b, dma_bytes) ||
                !runner_is_aligned_u64(dst_s, dma_bytes)) {
                return false;
            }
            in_req  = (uint64_t)layer->in_h * row_b;
            out_req = byte_off + ((uint64_t)layer->in_h - 1ULL) * dst_s + row_b;
        } else {
            uint64_t m_rows = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
            uint64_t row_b  = runner_align_up_u64((uint64_t)layer->in_c, dma_bytes);
            if (layer->in_c == 0u || layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
                (layer->in_h != 0u && layer->in_h != layer->out_h) ||
                (layer->in_w != 0u && layer->in_w != layer->out_w) ||
                (off + (uint64_t)layer->in_c) > (uint64_t)layer->out_c ||
                m_rows > 0xFFFFFFFFULL || row_b > 0xFFFFFFFFULL ||
                !runner_is_aligned_u64(off, dma_bytes) ||
                s1_str < row_b || dst_str < row_b || (off + row_b) > dst_str ||
                !runner_is_aligned_u64(s1_str, dma_bytes) ||
                !runner_is_aligned_u64(dst_str, dma_bytes)) {
                return false;
            }
            in_req  = (m_rows - 1ULL) * s1_str + row_b;
            out_req = off + (m_rows - 1ULL) * dst_str + row_b;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_SLICE) {
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) | (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) | ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)runner_aux_u16(layer);
        uint32_t hs      = ((layer->kernel_packed >> 12) & 0x0Fu) ? ((layer->kernel_packed >> 12) & 0x0Fu) : 1u;
        uint32_t ws      = ((layer->kernel_packed >> 8)  & 0x0Fu) ? ((layer->kernel_packed >> 8)  & 0x0Fu) : 1u;
        uint32_t cs      = ((layer->kernel_packed >> 4)  & 0x0Fu) ? ((layer->kernel_packed >> 4)  & 0x0Fu) : 1u;
        if (hs > 1u || ws > 1u || cs > 1u ||
            layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            ((uint64_t)start_h + (uint64_t)layer->out_h) > (uint64_t)layer->in_h ||
            ((uint64_t)start_w + (uint64_t)layer->out_w) > (uint64_t)layer->in_w ||
            ((uint64_t)start_c + (uint64_t)layer->out_c) > (uint64_t)layer->in_c) {
            return false;
        }
        if (start_c == 0u && layer->out_c == layer->in_c && s1_str == dst_str) {
            uint64_t row_b   = (uint64_t)layer->out_w * dst_str;
            uint64_t src_s   = (uint64_t)layer->in_w  * s1_str;
            uint64_t src_off = (((uint64_t)start_h * (uint64_t)layer->in_w) + (uint64_t)start_w) * s1_str;
            if (row_b > 0xFFFFFFFFULL || src_s > 0xFFFFFFFFULL ||
                !runner_is_aligned_u64(src_off, dma_bytes) ||
                !runner_is_aligned_u64(row_b, dma_bytes) ||
                !runner_is_aligned_u64(src_s, dma_bytes)) {
                return false;
            }
            in_req  = src_off + ((uint64_t)layer->out_h - 1ULL) * src_s + row_b;
            out_req = (uint64_t)layer->out_h * row_b;
        } else {
            uint64_t m_rows = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
            uint64_t row_b  = runner_align_up_u64((uint64_t)layer->out_c, dma_bytes);
            if (start_h != 0u || start_w != 0u ||
                layer->out_h != layer->in_h || layer->out_w != layer->in_w ||
                m_rows > 0xFFFFFFFFULL || row_b > 0xFFFFFFFFULL ||
                !runner_is_aligned_u64((uint64_t)start_c, dma_bytes) ||
                !runner_is_aligned_u64(row_b, dma_bytes) ||
                !runner_is_aligned_u64(s1_str, dma_bytes) ||
                !runner_is_aligned_u64(dst_str, dma_bytes) ||
                ((uint64_t)start_c + row_b) > s1_str ||
                dst_str < row_b) {
                return false;
            }
            in_req  = (uint64_t)start_c + (m_rows - 1ULL) * s1_str + row_b;
            out_req = (m_rows - 1ULL) * dst_str + row_b;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_PAD) {
        uint32_t pad_t    = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l    = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t pad_c0   = (uint32_t)runner_aux_u16(layer);
        uint64_t in_row_b = (uint64_t)layer->in_w  * s1_str;
        uint64_t out_row_b= (uint64_t)layer->out_w * dst_str;
        uint64_t dst_off  = (((uint64_t)pad_t * (uint64_t)layer->out_w) + (uint64_t)pad_l) * dst_str;
        if (layer->reserved0 != 0u || pad_c0 != 0u ||
            layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->in_c != layer->out_c ||
            s1_str != dst_str ||
            ((uint64_t)pad_t + (uint64_t)layer->in_h) > (uint64_t)layer->out_h ||
            ((uint64_t)pad_l + (uint64_t)layer->in_w) > (uint64_t)layer->out_w ||
            in_row_b > 0xFFFFFFFFULL || out_row_b > 0xFFFFFFFFULL ||
            !runner_is_aligned_u64(in_row_b, dma_bytes) ||
            !runner_is_aligned_u64(out_row_b, dma_bytes) ||
            !runner_is_aligned_u64(dst_off, dma_bytes)) {
            return false;
        }
        in_req  = (uint64_t)layer->in_h  * in_row_b;
        out_req = (uint64_t)layer->out_h * out_row_b;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) {
        uint64_t tm     = (caps->tile_m > 0u) ? (uint64_t)caps->tile_m : 16ULL;
        uint64_t tk     = (caps->tile_k > 0u) ? (uint64_t)caps->tile_k : 16ULL;
        uint64_t max_px = ((tm * tk) > 1024ULL) ? (tm * tk) : 1024ULL;
        uint32_t sh     = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
        uint32_t sw     = (uint32_t)(layer->reserved1 & 0x0Fu);
        uint64_t in_r_b;
        uint64_t out_r_b;
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c != layer->in_c) {
            return false;
        }
        if (sh == 0u) sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
        if (sw == 0u) sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
        in_r_b  = (uint64_t)layer->in_w  * s1_str;
        out_r_b = (uint64_t)layer->out_w * dst_str;
        if (sh == 0u || sh > 15u || sw == 0u || sw > 15u ||
            ((uint64_t)layer->in_h * (uint64_t)sh) != (uint64_t)layer->out_h ||
            ((uint64_t)layer->in_w * (uint64_t)sw) != (uint64_t)layer->out_w ||
            s1_str == 0ULL || s1_str != dst_str || s1_str > max_px ||
            in_r_b > 0xFFFFFFFFULL || out_r_b > 0xFFFFFFFFULL ||
            !runner_is_aligned_u64(s1_str, dma_bytes) ||
            !runner_is_aligned_u64(in_r_b, dma_bytes) ||
            !runner_is_aligned_u64(out_r_b, dma_bytes)) {
            return false;
        }
        in_req  = (uint64_t)layer->in_h  * in_r_b;
        out_req = (uint64_t)layer->out_h * out_r_b;
    }

    if (in_req_out != NULL)  *in_req_out  = in_req;
    if (out_req_out != NULL) *out_req_out = out_req;
    return true;
}

static bool runner_can_accel_layer_with_caps(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t dma_bytes;
    uint8_t  pre_dt;
    bool     fused_lut;
    bool     asym_wzp;

    if (caps == NULL || layer == NULL) {
        return false;
    }
    if ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) == 0u) {
        return false;
    }

    tm        = (caps->tile_m > 0u)    ? (uint32_t)caps->tile_m    : 16u;
    tn        = (caps->tile_n > 0u)    ? (uint32_t)caps->tile_n    : 16u;
    tk        = (caps->tile_k > 0u)    ? (uint32_t)caps->tile_k    : 16u;
    dma_bytes = (caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;
    pre_dt    = runner_pre_lut_dtype(layer);
    fused_lut = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
    asym_wzp  = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        bool w_is_4b = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                        layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
        bool grp_q   = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u);
        uint32_t groups;

        if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
            (layer->m_padded % tm) != 0u || (layer->n_padded % tn) != 0u || (layer->k_padded % tk) != 0u) {
            return false;
        }
        if (w_is_4b || grp_q) {
            if ((caps->feature_mask & LITENPU_FEAT_LOWBIT) == 0u || (tk % 2u) != 0u) {
                return false;
            }
        }
        if (grp_q) {
            uint8_t  gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
            uint32_t gsz;
            if (!w_is_4b || gsz_log2 < 4u || gsz_log2 > 7u) {
                return false;
            }
            gsz = 1u << gsz_log2;
            if (gsz < tk || (gsz % tk) != 0u || (gsz / tk) > 16u) {
                return false;
            }
        }
        if (!runner_dtype_supported(caps, layer->in_dtype) ||
            !runner_dtype_supported(caps, layer->w_dtype) ||
            !runner_dtype_supported(caps, pre_dt)) {
            return false;
        }
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
            if (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                pre_dt          != (uint8_t)LITENPU_DTYPE_INT8 ||
                fused_lut || (!w_is_4b && asym_wzp)) {
                return false;
            }
        }
        groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && runner_aux_u16(layer) > 1u)
            ? (uint32_t)runner_aux_u16(layer) : 1u;
        if (layer->in_c == 0u || layer->out_c == 0u ||
            (layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u ||
            (layer->n_padded % groups) != 0u || ((layer->n_padded / groups) % tn) != 0u) {
            return false;
        }
        if ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
            uint32_t s1_str = runner_src1_stride(caps, layer);
            uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
            if ((caps->feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u ||
                layer->op_type != (uint8_t)LITENPU_OP_CONV2D ||
                (layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                return false;
            }
            runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
            if (kh == 0u || kw == 0u || kh > 31u || kw > 31u || sh > 31u || sw > 31u ||
                (s1_str % dma_bytes) != 0u || s1_str < tk) {
                return false;
            }
        }
        return true;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
        layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
        uint32_t s1_str = runner_src1_stride(caps, layer);
        if ((caps->feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u) {
            return false;
        }
        if (layer->m_padded == 0u || layer->n_padded == 0u ||
            (layer->m_padded % tm) != 0u || (layer->n_padded % tn) != 0u ||
            (s1_str % dma_bytes) != 0u || s1_str < tn) {
            return false;
        }
        if (!runner_dtype_supported(caps, layer->in_dtype) ||
            !runner_dtype_supported(caps, pre_dt)) {
            return false;
        }
        if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D &&
            !runner_dtype_supported(caps, layer->w_dtype)) {
            return false;
        }
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
            if (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                pre_dt          != (uint8_t)LITENPU_DTYPE_INT8 ||
                fused_lut || asym_wzp) {
                return false;
            }
        }
        return true;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        uint8_t in2_dt = runner_in2_dtype(layer);
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
            return false;
        }
        return runner_dtype_supported(caps, layer->in_dtype) &&
               runner_dtype_supported(caps, in2_dt) &&
               runner_dtype_supported(caps, pre_dt);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT ||
        layer->op_type == (uint8_t)LITENPU_OP_CONCAT ||
        layer->op_type == (uint8_t)LITENPU_OP_SLICE ||
        layer->op_type == (uint8_t)LITENPU_OP_PAD ||
        layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST ||
        layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
            return false;
        }
        if ((layer->op_type == (uint8_t)LITENPU_OP_CONCAT ||
             layer->op_type == (uint8_t)LITENPU_OP_SLICE ||
             layer->op_type == (uint8_t)LITENPU_OP_PAD ||
             layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) &&
            !runner_dma2d_hw_ok(caps, layer, NULL, NULL)) {
            return false;
        }
        return true;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint8_t b_dt = runner_in2_dtype(layer);
        if ((caps->feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u) {
            return false;
        }
        if (fused_lut && (caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
            return false;
        }
        if (!runner_dtype_supported(caps, layer->in_dtype) ||
            !runner_dtype_supported(caps, b_dt) ||
            !runner_dtype_supported(caps, pre_dt)) {
            return false;
        }
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
            (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
             b_dt            != (uint8_t)LITENPU_DTYPE_INT8 ||
             pre_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
            return false;
        }
        if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
            (layer->m_padded % tm) != 0u || (layer->n_padded % tn) != 0u || (layer->k_padded % tk) != 0u) {
            return false;
        }
        return true;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t batch = 1u, in_r = 0u, out_r = 0u;
        if (fused_lut || runner_transpose_dims(layer, &batch, &in_r, &out_r) != LITENPU_OK) {
            return false;
        }
        if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            uint8_t out_dt = runner_out_dtype(layer);
            if ((caps->feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u) {
                return false;
            }
            if (!runner_dtype_supported(caps, layer->in_dtype) ||
                !runner_dtype_supported(caps, out_dt)) {
                return false;
            }
            if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
                (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
                 out_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
                return false;
            }
            return ((tm % dma_bytes) == 0u && (tn % dma_bytes) == 0u);
        }
        return (caps->feature_mask & LITENPU_FEAT_POINTWISE) != 0u;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        uint8_t  out_dt    = runner_out_dtype(layer);
        uint32_t row_bytes = runner_align_up_u32(layer->in_c, dma_bytes);
        if ((caps->feature_mask & LITENPU_FEAT_TRANSFORMER) == 0u || fused_lut) {
            return false;
        }
        if (!runner_dtype_supported(caps, layer->in_dtype) ||
            !runner_dtype_supported(caps, out_dt)) {
            return false;
        }
        if ((caps->feature_mask & LITENPU_FEAT_POINTWISE) == 0u &&
            (layer->in_dtype != (uint8_t)LITENPU_DTYPE_INT8 ||
             out_dt          != (uint8_t)LITENPU_DTYPE_INT8)) {
            return false;
        }
        if (layer->in_c == 0u || layer->in_c != layer->out_c ||
            row_bytes > LITENPU_DEFAULT_NORM_MAX_ROW_BYTES) {
            return false;
        }
        return true;
    }

    return false;
}

bool litenpu_runner_can_accel_layer(
    litenpu_device_t           *dev,
    const litenpu_layer_desc_t *layer,
    uint32_t                    core_id)
{
    litenpu_core_caps_t caps;
    uint32_t            eff_core;
    uint32_t            num_cores;

    if (dev == NULL || layer == NULL) {
        return false;
    }
    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return false;
    }
    eff_core = (core_id == LITENPU_CORE_ANY) ? 0u : core_id;
    if (eff_core >= num_cores) {
        return false;
    }
    if (litenpu_get_core_caps(dev, eff_core, &caps) != LITENPU_OK) {
        return false;
    }
    return runner_can_accel_layer_with_caps(&caps, layer);
}

bool litenpu_can_accel_op(
    litenpu_device_t *dev,
    litenpu_op_type_t op_type,
    uint8_t           in_dtype,
    uint8_t           w_dtype,
    uint8_t           out_dtype,
    bool              asym_w_zp,
    bool              fused_lut,
    uint32_t          in_c,
    uint32_t          kh,
    uint32_t          kw,
    uint32_t          sh,
    uint32_t          sw)
{
    litenpu_core_caps_t caps;
    bool                needs_pw;
    bool                w_is_4b;

    if (dev == NULL) {
        return false;
    }
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) {
        return false;
    }

    if (!runner_dtype_supported(&caps, in_dtype) ||
        !runner_dtype_supported(&caps, out_dtype)) {
        return false;
    }

    w_is_4b  = (w_dtype == (uint8_t)LITENPU_DTYPE_INT4 || w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    needs_pw = fused_lut ||
               (in_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (out_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (w_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (!w_is_4b && asym_w_zp);
    if (needs_pw && (caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
        return false;
    }

    switch (op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D:
        if (in_c == 0u || !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        if (w_is_4b && ((caps.feature_mask & LITENPU_FEAT_LOWBIT) == 0u || (caps.tile_k % 2u) != 0u)) {
            return false;
        }
        if (op_type == LITENPU_OP_CONV2D) {
            if (kh == 0u || kw == 0u || kh > 31u || kw > 31u || sh > 31u || sw > 31u) {
                return false;
            }
        }
        return true;

    case LITENPU_OP_DEPTHWISE_CONV2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u ||
            !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);

    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u) {
            return false;
        }
        if (op_type == LITENPU_OP_MAXPOOL2D || op_type == LITENPU_OP_AVGPOOL2D) {
            return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);
        }
        return true;

    case LITENPU_OP_ELEMWISE_ADD:
    case LITENPU_OP_ELEMWISE_MUL:
    case LITENPU_OP_LUT_ACT:
    case LITENPU_OP_CONCAT:
    case LITENPU_OP_SLICE:
    case LITENPU_OP_PAD:
    case LITENPU_OP_RESIZE_NEAREST:
    case LITENPU_OP_GATHER:
        return (in_c > 0u) && ((caps.feature_mask & LITENPU_FEAT_POINTWISE) != 0u);

    case LITENPU_OP_BATCHED_MATMUL:
        return (in_c > 0u) &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               runner_dtype_supported(&caps, w_dtype);

    case LITENPU_OP_TRANSPOSE_2D:
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u);

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX: {
        uint32_t dma_b = (caps.dma_bytes > 0u) ? (uint32_t)caps.dma_bytes : 16u;
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               (runner_align_up_u32(in_c, dma_b) <= LITENPU_DEFAULT_NORM_MAX_ROW_BYTES);
    }

    default:
        return false;
    }
}

/* Device Pointer Translation & Descriptor Emission Helpers ------------------------------------- */

static litenpu_ptr_ref_t runner_arena_ptr_ref_slot(
    const litenpu_runner_t *runner,
    litenpu_bo_t           *slot_onchip_bo,
    uint32_t                offset,
    bool                    is_onchip)
{
    if (is_onchip) {
        if (runner->use_hw_onchip && runner->onchip_bo != NULL) {
            return litenpu_ptr_bo(runner->onchip_bo, (uint64_t)offset);
        }
        return litenpu_ptr_bo(
            (slot_onchip_bo != NULL) ? slot_onchip_bo : runner->onchip_fallback_bo,
            (uint64_t)offset);
    }
    return litenpu_ptr_bo(runner->arena_bo, (uint64_t)offset);
}

static litenpu_ptr_ref_t runner_arena_ptr_ref(
    const litenpu_runner_t *runner,
    uint32_t                offset,
    bool                    is_onchip)
{
    return runner_arena_ptr_ref_slot(runner, runner->onchip_fallback_bo, offset, is_onchip);
}

static uint8_t *runner_arena_host_ptr(
    const litenpu_runner_t *runner,
    uint32_t                offset,
    bool                    is_onchip)
{
    const litenpu_bo_t *bo = is_onchip ? runner->onchip_fallback_bo : runner->arena_bo;
    uint8_t *base;

    if (bo == NULL) {
        return NULL;
    }
    base = (uint8_t *)litenpu_bo_host_ptr(bo);
    return (base != NULL) ? (base + offset) : NULL;
}

static litenpu_ptr_ref_t runner_resolve_layer_in_ref(
    const litenpu_runner_t     *runner,
    uint32_t                    layer_idx,
    const litenpu_layer_desc_t *layer)
{
    if (runner->can_direct_in && layer_idx == runner->direct_in_layer) {
        return litenpu_ptr_ref((uint8_t)LITENPU_SPACE_INPUT, 0ULL);
    }
    return runner_arena_ptr_ref(runner, layer->in_arena_off, runner_layer_in_onchip(layer));
}

static litenpu_ptr_ref_t runner_resolve_layer_out_ref(
    const litenpu_runner_t     *runner,
    uint32_t                    layer_idx,
    const litenpu_layer_desc_t *layer)
{
    if (runner->can_direct_out && layer_idx == runner->direct_out_layer) {
        return litenpu_ptr_ref((uint8_t)LITENPU_SPACE_OUTPUT, 0ULL);
    }
    return runner_arena_ptr_ref(runner, layer->out_arena_off, runner_layer_out_onchip(layer));
}

static inline void runner_cmdb_record_features(litenpu_cmd_builder_t *b, uint32_t feats)
{
    b->required_features |= feats;
    if (b->mode == LITENPU_CMD_MODE_GRAPH && b->graph != NULL) {
        b->graph->required_features |= feats;
    }
}

static uint32_t runner_log2_pow2_u32(uint32_t v)
{
    uint32_t sh = 0u;
    while ((v >> 1) != 0u) {
        v >>= 1;
        sh += 1u;
    }
    return sh;
}

static int runner_emit_gemm_group_raw(
    litenpu_cmd_builder_t      *b,
    const litenpu_runner_t     *runner,
    const litenpu_layer_desc_t *layer,
    litenpu_ptr_ref_t           act_ref,
    uint32_t                    act_row_stride,
    litenpu_ptr_ref_t           w_ref,
    litenpu_ptr_ref_t           epi_ref,
    litenpu_ptr_ref_t           lut_ref,
    litenpu_ptr_ref_t           out_ref,
    uint32_t                    out_row_stride,
    uint32_t                    n_pad_group)
{
    const litenpu_core_caps_t *caps = &runner->caps;
    uint32_t tm        = (caps->tile_m > 0u) ? (uint32_t)caps->tile_m : 16u;
    uint32_t tn        = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
    uint32_t tk        = (caps->tile_k > 0u) ? (uint32_t)caps->tile_k : 16u;
    uint32_t k_padded  = (uint32_t)layer->k_padded;
    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
    uint32_t m_tiles;
    uint32_t n_tiles;
    bool     per_ch    = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u);
    bool     fused_l   = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
    bool     asym_wzp  = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
    bool     grp_quant = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u);
    bool     sp_im2col = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u);
    bool     in_tb     = !sp_im2col &&
                         ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) == 0u) &&
                         ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u);
    bool     out_tb    = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u);
    uint8_t  pre_dt    = runner_pre_lut_dtype(layer);
    uint32_t eff_in_str;
    uint32_t eff_out_str;
    uint32_t act_mt_step;
    uint32_t out_mt_step;
    uint32_t out_nt_step;
    uint32_t k_in_mult;
    uint32_t epi_nt_step;
    uint32_t nt_w_bytes;
    uint32_t k_unit;
    uint32_t grp_win_b;
    uint32_t max_k;
    uint32_t k_step_max;
    uint32_t k_w_step;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t feats;
    bool     w_is_4b;
    bool     lut_loaded = false;

    if (m_logical == 0u || m_logical > layer->m_padded) {
        m_logical = (uint32_t)layer->m_padded;
    }
    m_tiles     = (m_logical + tm - 1u) / tm;
    n_tiles     = n_pad_group / tn;
    eff_in_str  = in_tb  ? tk : act_row_stride;
    eff_out_str = out_tb ? tn : out_row_stride;
    act_mt_step = in_tb  ? (tm * k_padded)     : (tm * act_row_stride);
    out_mt_step = out_tb ? (n_tiles * tm * tn) : (tm * out_row_stride);
    out_nt_step = out_tb ? (tm * tn)           : tn;
    k_in_mult   = in_tb  ? tm                  : 1u;
    epi_nt_step = per_ch ? (tn * LITENPU_CHANNEL_EPILOGUE_BYTES) : 0u;
    nt_w_bytes  = (uint32_t)runner_gemm_ntile_weight_bytes(caps, layer, k_padded);

    k_unit    = tk;
    grp_win_b = 0u;
    if (grp_quant) {
        uint32_t grp_sz    = 1u << (uint32_t)(layer->reserved1 & 0x0Fu);
        uint32_t grp_kt_sh = runner_log2_pow2_u32(grp_sz / tk);
        grp_win_b = (grp_kt_sh & LITENPU_WIN_GRP_KT_SHIFT_MASK) << LITENPU_WIN_GRP_KT_SHIFT_OFF;
        if (grp_sz > k_unit) {
            k_unit = grp_sz;
        }
    }
    max_k      = (b->max_k_chunk == 0u) ? 65536u : b->max_k_chunk;
    k_step_max = (max_k / k_unit) * k_unit;
    if (k_step_max < k_unit) {
        k_step_max = k_unit;
    }
    k_w_step = (uint32_t)runner_gemm_ntile_weight_bytes(caps, layer, k_step_max);

    w_is_4b = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
               layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    feats = sp_im2col ? LITENPU_FEAT_SPATIAL2D : LITENPU_FEAT_CORE_BASE;
    if (w_is_4b || grp_quant) {
        feats |= LITENPU_FEAT_LOWBIT;
    }
    if (fused_l || asym_wzp ||
        layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8 ||
        layer->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8 ||
        pre_dt          == (uint8_t)LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    runner_cmdb_record_features(b, feats);

    litenpu_cmd_builder_invalidate_caches(b);

    base_flags = litenpu_pack_flags_word(
        false, false, per_ch,
        (uint8_t)LITENPU_HW_OP_GEMM,
        layer->in_dtype, layer->w_dtype, 0u, pre_dt,
        fused_l, asym_wzp, grp_quant, sp_im2col
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)layer->out_zp,
        runner_pack_clamp_byte(layer->clamp_min, pre_dt),
        runner_pack_clamp_byte(layer->clamp_max, pre_dt),
        false, false, in_tb, false
    );

    if (sp_im2col) {
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
        uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
        uint32_t taps;
        uint32_t c_blks;
        uint32_t out_w;
        uint32_t sp_cfg;
        uint32_t win_cfg;
        uint32_t pad_cfg;
        bool     sp_m_out;
        uint32_t sp_outer;
        uint32_t sp_inner;
        bool     first_sp = true;
        uint32_t outer;

        runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        if (dh == 0u) dh = 1u;
        if (dw == 0u) dw = 1u;
        taps     = kh * kw;
        c_blks   = (taps > 0u && tk > 0u) ? ((k_padded / taps) / tk) : 0u;
        out_w    = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        sp_cfg   = (((uint32_t)layer->in_h) << 16) | ((uint32_t)layer->in_w);
        win_cfg  = litenpu_pack_window_cfg_word((uint8_t)kh, (uint8_t)kw, (uint8_t)sh, (uint8_t)sw,
                                                (uint8_t)dh, (uint8_t)dw, (uint8_t)grp_win_b);
        pad_cfg  = litenpu_pack_pad_zp_cfg_word((uint8_t)((layer->pads_packed >> 24) & 0xFFu),
                                                (uint8_t)((layer->pads_packed >> 16) & 0xFFu),
                                                0u, (uint8_t)layer->in_zp);
        quant_w |= ((((kh >> 4) & 1u) << 31) | (((kw >> 4) & 1u) << 30) |
                    (((sh >> 4) & 1u) << 29) | (((sw >> 4) & 1u) << 28));

        sp_m_out = (((uint32_t)layer->in_w * act_row_stride) <= 2048u) && (n_tiles > 1u);
        sp_outer = sp_m_out ? m_tiles : n_tiles;
        sp_inner = sp_m_out ? n_tiles : m_tiles;

        for (outer = 0u; outer < sp_outer; ++outer) {
            uint32_t inner;
            for (inner = 0u; inner < sp_inner; ++inner) {
                uint32_t mt      = sp_m_out ? outer : inner;
                uint32_t nt      = sp_m_out ? inner : outer;
                uint32_t rem_m   = m_logical - (mt * tm);
                uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                uint32_t m0      = mt * tm;
                uint32_t oh0     = m0 / out_w;
                uint32_t ow0     = m0 - (oh0 * out_w);
                uint32_t q_flags = quant_w |
                    (first_sp ? LITENPU_QUANT_SP_CACHE_RESET : 0u) |
                    (((!sp_m_out && inner > 0u) || (!per_ch && !first_sp)) ? LITENPU_QUANT_REUSE_EPI : 0u);
                litenpu_hw_tile_desc_t d;
                int rc;

                first_sp = false;
                if (fused_l) {
                    if (lut_loaded) {
                        q_flags |= LITENPU_QUANT_REUSE_LUT;
                    } else {
                        lut_loaded = true;
                    }
                }

                d.flags          = base_flags | LITENPU_FLAG_ACCUM_INIT | LITENPU_FLAG_ACCUM_OUT |
                                   ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = (uint32_t)act_ref.byte_offset;
                d.weight_base    = (uint32_t)(w_ref.byte_offset   + ((uint64_t)nt * nt_w_bytes));
                d.epi_base       = (uint32_t)(epi_ref.byte_offset + ((uint64_t)nt * epi_nt_step));
                d.out_base       = (uint32_t)(out_ref.byte_offset + ((uint64_t)mt * out_mt_step) + ((uint64_t)nt * out_nt_step));
                d.in_row_stride  = act_row_stride;
                d.out_row_stride = eff_out_str;
                d.k_len          = k_padded;
                d.quant_cfg      = q_flags;
                d.in2_base       = ((ow0 & 0xFFFFu) << 16) | (c_blks & 0xFFFFu);
                d.in2_stride     = fused_l ? (uint32_t)lut_ref.byte_offset : 0u;
                d.spatial_cfg    = sp_cfg;
                d.window_cfg     = win_cfg;
                d.pad_zp_cfg     = pad_cfg;
                d.tile_coord     = (out_w << 16) | (oh0 & 0xFFFFu);
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    act_ref.space_id, w_ref.space_id, epi_ref.space_id, out_ref.space_id,
                    0u, fused_l ? lut_ref.space_id : 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = litenpu_emit_raw_desc(b, &d);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
        return LITENPU_OK;
    }

    {
        bool     first_mk = true;
        uint32_t nt;
        for (nt = 0u; nt < n_tiles; ++nt) {
            uint32_t w_nt  = (uint32_t)(w_ref.byte_offset   + ((uint64_t)nt * nt_w_bytes));
            uint32_t ep_nt = (uint32_t)(epi_ref.byte_offset + ((uint64_t)nt * epi_nt_step));
            uint32_t mt;

            for (mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m  = m_logical - (mt * tm);
                uint32_t m_val  = (rem_m < tm) ? rem_m : tm;
                uint32_t in_m   = (uint32_t)(act_ref.byte_offset + ((uint64_t)mt * act_mt_step));
                uint32_t out_mn = (uint32_t)(out_ref.byte_offset + ((uint64_t)mt * out_mt_step) + ((uint64_t)nt * out_nt_step));
                uint32_t kw_off = 0u;
                uint32_t k_off;

                for (k_off = 0u; k_off < k_padded; k_off += k_step_max, kw_off += k_w_step) {
                    uint32_t k_rem   = k_padded - k_off;
                    uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                    bool     is_out  = ((k_off + k_chunk) >= k_padded);
                    uint32_t q_flags = quant_w;
                    litenpu_hw_tile_desc_t d;
                    int rc;

                    if (is_out) {
                        if ((mt > 0u) || (!per_ch && !first_mk)) {
                            q_flags |= LITENPU_QUANT_REUSE_EPI;
                        }
                        first_mk = false;
                        if (fused_l) {
                            if (lut_loaded) {
                                q_flags |= LITENPU_QUANT_REUSE_LUT;
                            } else {
                                lut_loaded = true;
                            }
                        }
                    }

                    d.flags          = base_flags |
                                       ((k_off == 0u) ? LITENPU_FLAG_ACCUM_INIT : 0u) |
                                       (is_out ? LITENPU_FLAG_ACCUM_OUT : 0u) |
                                       ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                    d.in_base        = in_m + (k_off * k_in_mult);
                    d.weight_base    = w_nt + kw_off;
                    d.epi_base       = is_out ? ep_nt : 0u;
                    d.out_base       = is_out ? out_mn : 0u;
                    d.in_row_stride  = eff_in_str;
                    d.out_row_stride = eff_out_str;
                    d.k_len          = k_chunk;
                    d.quant_cfg      = q_flags;
                    d.in2_base       = 0u;
                    d.in2_stride     = (is_out && fused_l) ? (uint32_t)lut_ref.byte_offset : 0u;
                    d.spatial_cfg    = 0u;
                    d.window_cfg     = grp_win_b;
                    d.pad_zp_cfg     = 0u;
                    d.tile_coord     = 0u;
                    d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                        act_ref.space_id, w_ref.space_id,
                        is_out ? epi_ref.space_id : 0u,
                        is_out ? out_ref.space_id : 0u,
                        0u,
                        (is_out && fused_l) ? lut_ref.space_id : 0u,
                        0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                    );

                    rc = litenpu_emit_raw_desc(b, &d);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

static int runner_emit_hw_layer(
    litenpu_cmd_builder_t      *b,
    const litenpu_runner_t     *runner,
    uint32_t                    layer_idx,
    const litenpu_layer_desc_t *layer)
{
    const litenpu_core_caps_t *caps      = &runner->caps;
    uint32_t                   tn        = (caps->tile_n > 0u)    ? (uint32_t)caps->tile_n    : 16u;
    uint32_t                   tk        = (caps->tile_k > 0u)    ? (uint32_t)caps->tile_k    : 16u;
    uint32_t                   dma_bytes = (caps->dma_bytes > 0u) ? (uint32_t)caps->dma_bytes : 16u;
    uint32_t                   s1_str    = runner_src1_stride(caps, layer);
    uint32_t                   s2_str    = runner_src2_stride(caps, layer);
    uint32_t                   dst_str   = runner_dst_stride(caps, layer);
    uint16_t                   aux_u16   = runner_aux_u16(layer);
    bool                       per_ch    = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u);
    bool                       fused_lut = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
    uint8_t                    pre_dt    = runner_pre_lut_dtype(layer);
    uint8_t                    out_dt    = runner_out_dtype(layer);
    litenpu_ptr_ref_t          in_ref    = runner_resolve_layer_in_ref(runner, layer_idx, layer);
    litenpu_ptr_ref_t          out_ref   = runner_resolve_layer_out_ref(runner, layer_idx, layer);

    if (runner_is_noop_alias(layer)) {
        return LITENPU_OK;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
        layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        uint32_t          m_logical  = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        uint32_t          groups     = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && aux_u16 > 1u)
                                       ? (uint32_t)aux_u16 : 1u;
        uint32_t          c_in_g     = (uint32_t)layer->in_c / groups;
        uint32_t          n_pad_g    = (uint32_t)layer->n_padded / groups;
        uint32_t          hw_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                                       ? dst_str : (uint32_t)layer->n_padded;
        bool              im2col_nd  = ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u);
        bool              sp_im2col  = ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u);
        bool              out_tb     = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u);
        bool              in_tb      = !sp_im2col && !im2col_nd &&
                                       ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u);
        litenpu_ptr_ref_t w_base     = litenpu_ptr_bo(runner->weights_bo,  (uint64_t)layer->weight_pkg_off);
        litenpu_ptr_ref_t epi_base   = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        litenpu_ptr_ref_t lut_ref    = litenpu_ptr_null();

        if (m_logical == 0u || m_logical > layer->m_padded) {
            m_logical = (uint32_t)layer->m_padded;
        }
        if (fused_lut) {
            uint64_t epi_rec_b = per_ch
                ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            lut_ref = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off + runner_align_up64(epi_rec_b));
        }

        if (groups == 1u && !out_tb) {
            if (sp_im2col) {
                uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
                uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
                uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
                litenpu_conv2d_params_t cp;

                runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
                litenpu_drv_memzero(&cp, sizeof(cp));
                cp.input        = in_ref;
                cp.weights      = w_base;
                cp.epilogue     = epi_base;
                cp.output       = out_ref;
                cp.lut          = lut_ref;
                cp.batch        = 1u;
                cp.in_h         = layer->in_h;
                cp.in_w         = layer->in_w;
                cp.in_c         = layer->in_c;
                cp.out_h        = layer->out_h;
                cp.out_w        = layer->out_w;
                cp.out_c        = layer->out_c;
                cp.in_c_stride  = s1_str;
                cp.out_c_stride = hw_out_str;
                cp.kh           = (uint8_t)kh;
                cp.kw           = (uint8_t)kw;
                cp.stride_h     = (uint8_t)sh;
                cp.stride_w     = (uint8_t)sw;
                cp.dilation_h   = (uint8_t)((dh == 0u) ? 1u : dh);
                cp.dilation_w   = (uint8_t)((dw == 0u) ? 1u : dw);
                cp.pad_top      = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
                cp.pad_left     = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
                cp.in_dtype     = (litenpu_dtype_t)layer->in_dtype;
                cp.w_dtype      = (litenpu_dtype_t)layer->w_dtype;
                cp.out_dtype    = (litenpu_dtype_t)pre_dt;
                cp.in_zp        = (int32_t)layer->in_zp;
                cp.out_zp       = (int32_t)layer->out_zp;
                cp.clamp_min    = (int32_t)layer->clamp_min;
                cp.clamp_max    = (int32_t)layer->clamp_max;
                cp.group_size   = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u)
                                  ? (1u << (uint32_t)(layer->reserved1 & 0x0Fu)) : 0u;
                cp.per_channel  = per_ch;
                cp.asym_w_zp    = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
                cp.fused_lut    = fused_lut;
                return litenpu_emit_conv2d(b, &cp);
            }
            {
                litenpu_gemm_params_t gp;
                litenpu_drv_memzero(&gp, sizeof(gp));
                gp.input           = im2col_nd ? runner_arena_ptr_ref(runner, layer->in2_arena_off, false) : in_ref;
                gp.weights         = w_base;
                gp.epilogue        = epi_base;
                gp.output          = out_ref;
                gp.lut             = lut_ref;
                gp.m               = m_logical;
                gp.n               = layer->out_c;
                gp.k               = layer->k_padded;
                gp.in_row_stride   = im2col_nd ? (uint32_t)layer->k_padded : (in_tb ? 0u : s1_str);
                gp.out_row_stride  = hw_out_str;
                gp.in_dtype        = (litenpu_dtype_t)layer->in_dtype;
                gp.w_dtype         = (litenpu_dtype_t)layer->w_dtype;
                gp.out_dtype       = (litenpu_dtype_t)pre_dt;
                gp.out_zp          = (int32_t)layer->out_zp;
                gp.clamp_min       = (int32_t)layer->clamp_min;
                gp.clamp_max       = (int32_t)layer->clamp_max;
                gp.group_size      = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u)
                                     ? (1u << (uint32_t)(layer->reserved1 & 0x0Fu)) : 0u;
                gp.per_channel     = per_ch;
                gp.asym_w_zp       = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
                gp.fused_lut       = fused_lut;
                gp.tile_blocked_in = in_tb;
                return litenpu_emit_gemm(b, &gp);
            }
        }

        /* Grouped Conv2D (non-im2col) or TILE_BLOCKED_OUT GEMM */
        {
            uint64_t w_grp_bytes = (uint64_t)(n_pad_g / tn) * runner_gemm_ntile_weight_bytes(caps, layer, layer->k_padded);
            uint32_t g_in_step   = sp_im2col ? runner_align_up_u32(c_in_g, tk) : c_in_g;
            uint32_t g;

            for (g = 0u; g < groups; ++g) {
                litenpu_ptr_ref_t act_g = in_ref;
                uint32_t          act_s = s1_str;
                litenpu_ptr_ref_t w_g   = w_base;
                litenpu_ptr_ref_t epi_g = epi_base;
                litenpu_ptr_ref_t out_g = out_ref;
                int rc;

                act_g.byte_offset += (uint64_t)g * (uint64_t)g_in_step;
                w_g.byte_offset   += (uint64_t)g * (uint64_t)w_grp_bytes;
                if (per_ch) {
                    epi_g.byte_offset += (uint64_t)g * (uint64_t)n_pad_g * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                }
                out_g.byte_offset += (uint64_t)g * (uint64_t)n_pad_g;

                rc = runner_emit_gemm_group_raw(
                    b, runner, layer, act_g, act_s, w_g, epi_g, lut_ref, out_g, hw_out_str, n_pad_g
                );
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            return LITENPU_OK;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        uint32_t dh = (uint32_t)((layer->reserved0 >> 4) & 0x0Fu);
        uint32_t dw = (uint32_t)(layer->reserved0 & 0x0Fu);
        uint32_t hw_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                              ? dst_str : (uint32_t)layer->n_padded;
        litenpu_dwconv2d_params_t dp;

        runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.input        = in_ref;
        dp.weights      = litenpu_ptr_bo(runner->weights_bo,  (uint64_t)layer->weight_pkg_off);
        dp.epilogue     = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        dp.output       = out_ref;
        if (fused_lut) {
            uint64_t epi_rec_b = per_ch
                ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            dp.lut = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off + runner_align_up64(epi_rec_b));
        }
        dp.batch        = 1u;
        dp.in_h         = layer->in_h;
        dp.in_w         = layer->in_w;
        dp.channels     = layer->out_c;
        dp.out_h        = layer->out_h;
        dp.out_w        = layer->out_w;
        dp.in_c_stride  = s1_str;
        dp.out_c_stride = hw_out_str;
        dp.kh           = (uint8_t)kh;
        dp.kw           = (uint8_t)kw;
        dp.stride_h     = (uint8_t)sh;
        dp.stride_w     = (uint8_t)sw;
        dp.dilation_h   = (uint8_t)((dh == 0u) ? 1u : dh);
        dp.dilation_w   = (uint8_t)((dw == 0u) ? 1u : dw);
        dp.pad_top      = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        dp.pad_left     = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        dp.in_dtype     = (litenpu_dtype_t)layer->in_dtype;
        dp.w_dtype      = (litenpu_dtype_t)layer->w_dtype;
        dp.out_dtype    = (litenpu_dtype_t)pre_dt;
        dp.in_zp        = (int32_t)layer->in_zp;
        dp.out_zp       = (int32_t)layer->out_zp;
        dp.clamp_min    = (int32_t)layer->clamp_min;
        dp.clamp_max    = (int32_t)layer->clamp_max;
        dp.per_channel  = per_ch;
        dp.asym_w_zp    = ((layer->flags & LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP) != 0u);
        dp.fused_lut    = fused_lut;
        return litenpu_emit_dwconv2d(b, &dp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
        layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
        uint8_t  r1_lo   = (uint8_t)(layer->reserved1 & 0x0Fu);
        bool     has_epi = (r1_lo != 0u) || (layer->reserved0 == 1u && r1_lo == 0u);
        bool     is_avg  = (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                            layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D);
        bool     bypass  = !is_avg && !has_epi;
        uint32_t hw_out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                              ? dst_str : (uint32_t)layer->n_padded;
        litenpu_pool2d_params_t pp;

        runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
        litenpu_drv_memzero(&pp, sizeof(pp));
        pp.input          = in_ref;
        pp.epilogue       = bypass ? litenpu_ptr_null()
                                   : litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        pp.output         = out_ref;
        if (fused_lut) {
            uint64_t epi_rec_b = bypass ? 0ULL : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            pp.lut = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off + runner_align_up64(epi_rec_b));
        }
        pp.batch          = 1u;
        pp.in_h           = layer->in_h;
        pp.in_w           = layer->in_w;
        pp.channels       = layer->out_c;
        pp.out_h          = layer->out_h;
        pp.out_w          = layer->out_w;
        pp.in_c_stride    = s1_str;
        pp.out_c_stride   = hw_out_str;
        pp.kh             = (uint8_t)kh;
        pp.kw             = (uint8_t)kw;
        pp.stride_h       = (uint8_t)sh;
        pp.stride_w       = (uint8_t)sw;
        pp.pad_top        = (uint8_t)((layer->pads_packed >> 24) & 0xFFu);
        pp.pad_left       = (uint8_t)((layer->pads_packed >> 16) & 0xFFu);
        pp.is_avgpool     = is_avg;
        pp.is_global_pool = (layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                             layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D);
        pp.exclude_pad    = (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D) &&
                            ((layer->reserved5 & LITENPU_SUBFLAG_POOL_EXCLUDE_PAD) != 0u);
        pp.pool_bypass    = bypass;
        pp.fused_lut      = fused_lut;
        pp.in_dtype       = (litenpu_dtype_t)layer->in_dtype;
        pp.out_dtype      = (litenpu_dtype_t)pre_dt;
        pp.in_zp          = (int32_t)layer->in_zp;
        pp.out_zp         = (int32_t)layer->out_zp;
        pp.clamp_min      = (int32_t)layer->clamp_min;
        pp.clamp_max      = (int32_t)layer->clamp_max;
        return litenpu_emit_pool2d(b, &pp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        bool     bcast  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
        bool     flat   = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                          (!bcast &&
                           (layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                            LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                           (layer->reserved5 & LITENPU_SUBFLAG_STRIDED_IN2) == 0u &&
                           (layer->reserved0 & LITENPU_R0_PAD64_IN2) == 0u &&
                           (layer->out_c % dma_bytes) != 0u);
        litenpu_elemwise_params_t ep;

        litenpu_drv_memzero(&ep, sizeof(ep));
        ep.in1           = in_ref;
        ep.in2           = runner_arena_ptr_ref(runner, layer->in2_arena_off, runner_layer_in2_onchip(layer));
        ep.epilogue      = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        ep.output        = out_ref;
        ep.is_mul        = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL);
        ep.broadcast_in2 = bcast;
        ep.fused_lut     = fused_lut;
        ep.in1_dtype     = (litenpu_dtype_t)layer->in_dtype;
        ep.in2_dtype     = (litenpu_dtype_t)runner_in2_dtype(layer);
        ep.out_dtype     = (litenpu_dtype_t)pre_dt;
        ep.in1_zp        = (int32_t)layer->in_zp;
        ep.in2_zp        = (int32_t)(int8_t)layer->reserved2;
        ep.out_zp        = (int32_t)layer->out_zp;
        ep.clamp_min     = (int32_t)layer->clamp_min;
        ep.clamp_max     = (int32_t)layer->clamp_max;
        if (flat) {
            uint32_t tot = runner_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            ep.num_rows       = 1u;
            ep.channels       = tot;
            ep.in1_row_stride = tot;
            ep.in2_row_stride = tot;
            ep.out_row_stride = tot;
        } else {
            ep.num_rows       = m_rows;
            ep.channels       = layer->out_c;
            ep.in1_row_stride = s1_str;
            ep.in2_row_stride = s2_str;
            ep.out_row_stride = dst_str;
        }
        return litenpu_emit_elemwise(b, &ep);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT) {
        uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        bool     flat   = ((layer->reserved5 & LITENPU_SUBFLAG_FLAT_STREAM) != 0u) ||
                          ((layer->flags & (LITENPU_LAYER_FLAG_STRIDED_IN | LITENPU_LAYER_FLAG_STRIDED_OUT |
                                            LITENPU_LAYER_FLAG_PAD64_IN   | LITENPU_LAYER_FLAG_PAD64_OUT)) == 0u &&
                           (layer->out_c % dma_bytes) != 0u);
        litenpu_lut_act_params_t lp;

        litenpu_drv_memzero(&lp, sizeof(lp));
        lp.input  = in_ref;
        lp.lut    = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        lp.output = out_ref;
        if (flat) {
            uint32_t tot = runner_align_up_u32(m_rows * (uint32_t)layer->out_c, dma_bytes);
            lp.num_rows       = 1u;
            lp.channels       = tot;
            lp.in_row_stride  = tot;
            lp.out_row_stride = tot;
        } else {
            lp.num_rows       = m_rows;
            lp.channels       = layer->out_c;
            lp.in_row_stride  = s1_str;
            lp.out_row_stride = dst_str;
        }
        return litenpu_emit_lut_act(b, &lp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT) {
        uint32_t offset = (uint32_t)aux_u16;
        uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        litenpu_ptr_ref_t src_r = in_ref;
        litenpu_ptr_ref_t dst_r = out_ref;
        uint32_t n_rows;
        uint32_t row_b;
        uint32_t src_s;
        uint32_t dst_s;

        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            uint32_t in_rows = (uint32_t)layer->in_h * (uint32_t)layer->in_w;
            uint32_t row_off = offset * (uint32_t)layer->out_w;
            dst_r.byte_offset += (uint64_t)row_off * (uint64_t)dst_str;
            if (s1_str == dst_str && s1_str == (uint32_t)layer->in_c &&
                ((in_rows * s1_str) % dma_bytes) == 0u) {
                n_rows = 1u;
                row_b  = in_rows * s1_str;
                src_s  = row_b;
                dst_s  = row_b;
            } else {
                n_rows = in_rows;
                row_b  = runner_align_up_u32(layer->in_c, dma_bytes);
                src_s  = s1_str;
                dst_s  = dst_str;
            }
        } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            row_b = (uint32_t)layer->in_w * s1_str;
            dst_r.byte_offset += (uint64_t)offset * (uint64_t)dst_str;
            n_rows = (uint32_t)layer->in_h;
            src_s  = row_b;
            dst_s  = (uint32_t)layer->out_w * dst_str;
        } else {
            dst_r.byte_offset += (uint64_t)offset;
            n_rows = m_rows;
            row_b  = runner_align_up_u32(layer->in_c, dma_bytes);
            src_s  = s1_str;
            dst_s  = dst_str;
        }

        if (fused_lut) {
            litenpu_lut_act_params_t lp;
            litenpu_drv_memzero(&lp, sizeof(lp));
            lp.input          = src_r;
            lp.lut            = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
            lp.output         = dst_r;
            lp.num_rows       = n_rows;
            lp.channels       = row_b;
            lp.in_row_stride  = src_s;
            lp.out_row_stride = dst_s;
            return litenpu_emit_lut_act(b, &lp);
        }
        {
            litenpu_dma_2d_params_t dp;
            litenpu_drv_memzero(&dp, sizeof(dp));
            dp.submode        = LITENPU_DMA_OP_COPY_2D;
            dp.src            = src_r;
            dp.dst            = dst_r;
            dp.num_rows       = n_rows;
            dp.row_bytes      = row_b;
            dp.src_row_stride = src_s;
            dp.dst_row_stride = dst_s;
            return litenpu_emit_dma_2d(b, &dp);
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_SLICE) {
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) | (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) | ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)aux_u16;
        uint32_t m_rows  = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
        litenpu_dma_2d_params_t dp;

        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.submode = LITENPU_DMA_OP_COPY_2D;
        dp.dst     = out_ref;
        if (start_c == 0u && layer->out_c == layer->in_c && s1_str == dst_str) {
            uint32_t row_b = (uint32_t)layer->out_w * dst_str;
            dp.src            = in_ref;
            dp.src.byte_offset += (((uint64_t)start_h * (uint64_t)layer->in_w) + (uint64_t)start_w) * (uint64_t)s1_str;
            dp.num_rows       = layer->out_h;
            dp.row_bytes      = row_b;
            dp.src_row_stride = (uint32_t)layer->in_w * s1_str;
            dp.dst_row_stride = row_b;
        } else {
            dp.src            = in_ref;
            dp.src.byte_offset += (uint64_t)start_c;
            dp.num_rows       = m_rows;
            dp.row_bytes      = runner_align_up_u32(layer->out_c, dma_bytes);
            dp.src_row_stride = s1_str;
            dp.dst_row_stride = dst_str;
        }
        return litenpu_emit_dma_2d(b, &dp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_PAD) {
        uint32_t pad_t     = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l     = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t out_row_b = (uint32_t)layer->out_w * dst_str;
        uint32_t in_row_b  = (uint32_t)layer->in_w  * s1_str;
        litenpu_dma_2d_params_t dp;
        int rc;

        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.submode        = LITENPU_DMA_OP_FILL_CONST;
        dp.dst            = out_ref;
        dp.num_rows       = layer->out_h;
        dp.row_bytes      = out_row_b;
        dp.dst_row_stride = out_row_b;
        dp.fill_byte      = layer->reserved2;
        rc = litenpu_emit_dma_2d(b, &dp);
        if (rc != LITENPU_OK) {
            return rc;
        }

        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.submode        = LITENPU_DMA_OP_COPY_2D;
        dp.src            = in_ref;
        dp.dst            = out_ref;
        dp.dst.byte_offset += (((uint64_t)pad_t * (uint64_t)layer->out_w) + (uint64_t)pad_l) * (uint64_t)dst_str;
        dp.num_rows       = layer->in_h;
        dp.row_bytes      = in_row_b;
        dp.src_row_stride = in_row_b;
        dp.dst_row_stride = out_row_b;
        return litenpu_emit_dma_2d(b, &dp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) {
        uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
        uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
        litenpu_dma_2d_params_t dp;

        if (sh == 0u && layer->in_h > 0u) sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
        if (sw == 0u && layer->in_w > 0u) sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;

        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.submode        = LITENPU_DMA_OP_RESIZE_NN;
        dp.src            = in_ref;
        dp.dst            = out_ref;
        dp.num_rows       = layer->in_h;
        dp.in_w           = layer->in_w;
        dp.row_bytes      = s1_str;
        dp.src_row_stride = (uint32_t)layer->in_w  * s1_str;
        dp.dst_row_stride = (uint32_t)layer->out_w * dst_str;
        dp.scale_h        = (uint8_t)sh;
        dp.scale_w        = (uint8_t)sw;
        return litenpu_emit_dma_2d(b, &dp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        uint32_t out_rows   = (uint32_t)runner_total_out_rows(layer);
        uint32_t row_bytes  = runner_align_up_u32(layer->out_c, dma_bytes);
        uint32_t hw_out_str = runner_hw_out_stride(caps, layer);
        litenpu_dma_2d_params_t dp;

        litenpu_drv_memzero(&dp, sizeof(dp));
        dp.submode        = LITENPU_DMA_OP_GATHER_ROWS;
        dp.dst            = out_ref;
        dp.num_rows       = out_rows;
        dp.row_bytes      = row_bytes;
        dp.dst_row_stride = hw_out_str;
        dp.vocab_rows     = layer->pads_packed;
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            dp.src            = litenpu_ptr_bo(runner->weights_bo, (uint64_t)layer->weight_pkg_off);
            dp.src_row_stride = (layer->k_padded > 0u) ? (uint32_t)layer->k_padded : row_bytes;
            dp.indices        = in_ref;
        } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
            dp.src            = in_ref;
            dp.src_row_stride = s1_str;
            dp.indices        = litenpu_ptr_bo(runner->weights_bo, (uint64_t)layer->weight_pkg_off);
        } else {
            dp.src            = in_ref;
            dp.src_row_stride = s1_str;
            dp.indices        = runner_arena_ptr_ref(runner, layer->in2_arena_off, runner_layer_in2_onchip(layer));
        }
        return litenpu_emit_dma_2d(b, &dp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per_b = 0u;
        bool     trans_b = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
        uint32_t b_rows  = trans_b ? (uint32_t)layer->out_c : (uint32_t)layer->in_c;
        uint32_t out_str = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                           ? dst_str : (uint32_t)layer->n_padded;
        litenpu_bmm_params_t bp;

        runner_bmm_dims(layer, &batch, &m_per_b);
        litenpu_drv_memzero(&bp, sizeof(bp));
        bp.a                    = in_ref;
        bp.b                    = runner_arena_ptr_ref(runner, layer->in2_arena_off, runner_layer_in2_onchip(layer));
        bp.epilogue             = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        bp.output               = out_ref;
        if (fused_lut) {
            uint64_t epi_rec_b = per_ch
                ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            bp.lut = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off + runner_align_up64(epi_rec_b));
        }
        bp.batch                = batch;
        bp.m                    = m_per_b;
        bp.n                    = layer->out_c;
        bp.k                    = layer->in_c;
        bp.a_row_stride         = s1_str;
        bp.b_row_stride         = s2_str;
        bp.out_row_stride       = out_str;
        bp.kv_head_repeat       = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
        bp.b_batch_stride_bytes = (uint64_t)b_rows * (uint64_t)s2_str;
        bp.a_dtype              = (litenpu_dtype_t)layer->in_dtype;
        bp.b_dtype              = (litenpu_dtype_t)runner_in2_dtype(layer);
        bp.out_dtype            = (litenpu_dtype_t)pre_dt;
        bp.a_zp                 = (int32_t)layer->in_zp;
        bp.b_zp                 = (int32_t)(int8_t)layer->reserved2;
        bp.out_zp               = (int32_t)layer->out_zp;
        bp.clamp_min            = (int32_t)layer->clamp_min;
        bp.clamp_max            = (int32_t)layer->clamp_max;
        bp.transpose_b          = trans_b;
        bp.broadcast_b          = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u);
        bp.per_channel          = per_ch;
        bp.fused_lut            = fused_lut;
        return litenpu_emit_bmm(b, &bp);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t batch = 1u, in_r = 0u, out_r = 0u;
        int rc = runner_transpose_dims(layer, &batch, &in_r, &out_r);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
            litenpu_transpose2d_params_t tp;
            litenpu_drv_memzero(&tp, sizeof(tp));
            tp.input          = in_ref;
            tp.output         = out_ref;
            tp.batch          = batch;
            tp.m              = layer->out_c;
            tp.n              = layer->in_c;
            tp.in_row_stride  = s1_str;
            tp.out_row_stride = runner_hw_out_stride(caps, layer);
            tp.dtype          = (litenpu_dtype_t)layer->in_dtype;
            tp.pad_zp         = (int32_t)layer->in_zp;
            return litenpu_emit_transpose2d(b, &tp);
        }
        {
            uint32_t d1        = (uint32_t)layer->out_w;
            uint32_t d2        = (uint32_t)layer->in_w;
            uint32_t row_bytes = runner_align_up_u32(layer->in_c, dma_bytes);
            uint32_t bi;

            for (bi = 0u; bi < batch; ++bi) {
                litenpu_ptr_ref_t b_src = in_ref;
                litenpu_ptr_ref_t b_dst = out_ref;
                b_src.byte_offset += (uint64_t)bi * (uint64_t)d1 * (uint64_t)d2 * (uint64_t)s1_str;
                b_dst.byte_offset += (uint64_t)bi * (uint64_t)d2 * (uint64_t)d1 * (uint64_t)dst_str;

                if (d1 <= d2) {
                    uint32_t i1;
                    for (i1 = 0u; i1 < d1; ++i1) {
                        litenpu_dma_2d_params_t dp;
                        litenpu_drv_memzero(&dp, sizeof(dp));
                        dp.submode        = LITENPU_DMA_OP_COPY_2D;
                        dp.src            = b_src;
                        dp.src.byte_offset += (uint64_t)i1 * (uint64_t)d2 * (uint64_t)s1_str;
                        dp.dst            = b_dst;
                        dp.dst.byte_offset += (uint64_t)i1 * (uint64_t)dst_str;
                        dp.num_rows       = d2;
                        dp.row_bytes      = row_bytes;
                        dp.src_row_stride = s1_str;
                        dp.dst_row_stride = d1 * dst_str;
                        rc = litenpu_emit_dma_2d(b, &dp);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                } else {
                    uint32_t i2;
                    for (i2 = 0u; i2 < d2; ++i2) {
                        litenpu_dma_2d_params_t dp;
                        litenpu_drv_memzero(&dp, sizeof(dp));
                        dp.submode        = LITENPU_DMA_OP_COPY_2D;
                        dp.src            = b_src;
                        dp.src.byte_offset += (uint64_t)i2 * (uint64_t)s1_str;
                        dp.dst            = b_dst;
                        dp.dst.byte_offset += (uint64_t)i2 * (uint64_t)d1 * (uint64_t)dst_str;
                        dp.num_rows       = d1;
                        dp.row_bytes      = row_bytes;
                        dp.src_row_stride = d2 * s1_str;
                        dp.dst_row_stride = dst_str;
                        rc = litenpu_emit_dma_2d(b, &dp);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    }
                }
            }
            return LITENPU_OK;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
        layer->op_type == (uint8_t)LITENPU_OP_RMSNORM) {
        uint32_t m_rows    = (uint32_t)runner_norm_total_rows(layer);
        uint32_t row_bytes = runner_align_up_u32(layer->in_c, dma_bytes);
        uint32_t hw_str    = runner_hw_out_stride(caps, layer);
        litenpu_norm_params_t np;

        litenpu_drv_memzero(&np, sizeof(np));
        np.input          = in_ref;
        np.epilogue       = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        np.output         = out_ref;
        np.num_rows       = m_rows;
        np.c_valid        = layer->in_c;
        np.row_bytes      = row_bytes;
        np.in_row_stride  = s1_str;
        np.out_row_stride = hw_str;
        np.is_rmsnorm     = (layer->op_type == (uint8_t)LITENPU_OP_RMSNORM);
        np.per_channel    = per_ch;
        np.in_dtype       = (litenpu_dtype_t)layer->in_dtype;
        np.out_dtype      = (litenpu_dtype_t)out_dt;
        np.in_zp          = (int32_t)layer->in_zp;
        np.out_zp         = (int32_t)layer->out_zp;
        np.clamp_min      = (int32_t)layer->clamp_min;
        np.clamp_max      = (int32_t)layer->clamp_max;
        return litenpu_emit_norm(b, &np);
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        bool     is_causal = ((layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u);
        uint32_t m_rows    = (uint32_t)runner_norm_total_rows(layer);
        uint32_t row_bytes = runner_align_up_u32(layer->in_c, dma_bytes);
        uint32_t hw_str    = runner_hw_out_stride(caps, layer);
        litenpu_softmax_params_t sp;

        litenpu_drv_memzero(&sp, sizeof(sp));
        sp.input             = in_ref;
        sp.epilogue          = litenpu_ptr_bo(runner->epilogue_bo, (uint64_t)layer->epilogue_pkg_off);
        sp.output            = out_ref;
        sp.num_rows          = m_rows;
        sp.c_valid           = layer->in_c;
        sp.row_bytes         = row_bytes;
        sp.in_row_stride     = s1_str;
        sp.out_row_stride    = hw_str;
        sp.causal_row_inc    = is_causal;
        sp.c_valid_base      = is_causal ? ((aux_u16 > 0u) ? (uint32_t)aux_u16 : 1u) : (uint32_t)layer->in_c;
        sp.max_c_valid       = layer->in_c;
        sp.seq_rows_per_head = (layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u;
        sp.in_dtype          = (litenpu_dtype_t)layer->in_dtype;
        sp.out_dtype         = (litenpu_dtype_t)out_dt;
        sp.out_zp            = (int32_t)layer->out_zp;
        sp.clamp_min         = (int32_t)layer->clamp_min;
        sp.clamp_max         = (int32_t)layer->clamp_max;
        return litenpu_emit_softmax(b, &sp);
    }

    return LITENPU_ERR_UNSUPPORTED_OP;
}

/* Streaming Flush Callback & Boundary Sync Helpers --------------------------------------------- */

static int runner_stream_flush_cb(
    void                         *user_ctx,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count)
{
    runner_stream_ctx_t *sc = (runner_stream_ctx_t *)user_ctx;
    litenpu_fence_t      fence;
    int                  rc;

    if (count == 0u) {
        return LITENPU_OK;
    }
    rc = litenpu_submit_descs(sc->dev, descs, count, sc->bindings, sc->opts, &fence);
    if (rc != LITENPU_OK) {
        sc->first_err = rc;
        return rc;
    }
    uint64_t             chunk_hw  = 0ULL;
    uint64_t             chunk_stl = 0ULL;
    rc = litenpu_wait_with_stats(sc->dev, fence, sc->timeout_ms, &chunk_hw, &chunk_stl);
    if (rc != LITENPU_OK) {
        sc->first_err = rc;
        return rc;
    }
    sc->hw_cyc  += chunk_hw;
    sc->stl_cyc += chunk_stl;
    return LITENPU_OK;
}

static int runner_sync_bo_if_host(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    if (bo == NULL || litenpu_bo_host_ptr(bo) == NULL) {
        return LITENPU_OK;
    }
    return litenpu_bo_sync(dev, bo, dir);
}

static int runner_flush_arena_cpu_dirty(
    litenpu_runner_t *runner,
    litenpu_bo_t     *arena_bo,
    bool             *cpu_dirty)
{
    int rc;
    if (!(*cpu_dirty)) {
        return LITENPU_OK;
    }
    rc = runner_sync_bo_if_host(runner->dev, arena_bo, LITENPU_SYNC_TO_DEV);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner->onchip_fallback_bo != NULL) {
        rc = runner_sync_bo_if_host(runner->dev, runner->onchip_fallback_bo, LITENPU_SYNC_TO_DEV);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    *cpu_dirty = false;
    return LITENPU_OK;
}

static int runner_flush_arena_hw_dirty(
    litenpu_runner_t *runner,
    litenpu_bo_t     *arena_bo,
    bool             *hw_dirty)
{
    int rc;
    if (!(*hw_dirty)) {
        return LITENPU_OK;
    }
    rc = runner_sync_bo_if_host(runner->dev, arena_bo, LITENPU_SYNC_FROM_DEV);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (runner->onchip_fallback_bo != NULL) {
        rc = runner_sync_bo_if_host(runner->dev, runner->onchip_fallback_bo, LITENPU_SYNC_FROM_DEV);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    *hw_dirty = false;
    return LITENPU_OK;
}

static int runner_flush_cpu_dirty(litenpu_runner_t *runner, bool *cpu_dirty)
{
    return runner_flush_arena_cpu_dirty(runner, runner->arena_bo, cpu_dirty);
}

static int runner_flush_hw_dirty(litenpu_runner_t *runner, bool *hw_dirty)
{
    return runner_flush_arena_hw_dirty(runner, runner->arena_bo, hw_dirty);
}

/* Package Descriptor Counting, Allocation & Cleanup Helpers ------------------------------------ */

static uint32_t runner_estimate_layer_descs(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *layer)
{
    uint32_t tm    = (caps->tile_m > 0u) ? (uint32_t)caps->tile_m : 16u;
    uint32_t tn    = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
    uint32_t m_log = (uint32_t)layer->out_h * (uint32_t)layer->out_w;

    if (m_log == 0u || m_log > layer->m_padded) {
        m_log = (uint32_t)layer->m_padded;
    }

    switch (layer->op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D: {
        uint32_t mt = (m_log + tm - 1u) / tm;
        uint32_t nt = ((uint32_t)layer->n_padded + tn - 1u) / tn;
        return (mt > 0u && nt > 0u) ? (mt * nt) : 1u;
    }
    case LITENPU_OP_DEPTHWISE_CONV2D:
    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D: {
        uint32_t mt = (m_log + tm - 1u) / tm;
        uint32_t nt = ((uint32_t)layer->n_padded + tn - 1u) / tn;
        return (mt > 0u && nt > 0u) ? (mt * nt) : 1u;
    }
    case LITENPU_OP_BATCHED_MATMUL: {
        uint32_t batch = 1u, m_per = 0u;
        uint32_t mt, nt;
        runner_bmm_dims(layer, &batch, &m_per);
        mt = (m_per + tm - 1u) / tm;
        nt = ((uint32_t)layer->n_padded + tn - 1u) / tn;
        return (batch * mt * nt > 0u) ? (batch * mt * nt) : 1u;
    }
    case LITENPU_OP_TRANSPOSE_2D: {
        uint32_t batch = 1u, ir = 0u, orows = 0u;
        if (runner_transpose_dims(layer, &batch, &ir, &orows) == LITENPU_OK) {
            if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
                uint32_t mt = ((uint32_t)layer->out_c + tm - 1u) / tm;
                uint32_t nt = ((uint32_t)layer->in_c  + tn - 1u) / tn;
                return batch * mt * nt;
            }
            {
                uint32_t d1 = (uint32_t)layer->out_w;
                uint32_t d2 = (uint32_t)layer->in_w;
                return batch * ((d1 <= d2) ? d1 : d2);
            }
        }
        return 1u;
    }
    case LITENPU_OP_PAD:
        return 2u;
    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX:
        return 4u;
    default:
        return 2u;
    }
}

static void *runner_host_alloc(litenpu_device_t *dev, size_t size, size_t align)
{
    if (dev == NULL || dev->hooks.host_alloc == NULL || size == 0u) {
        return NULL;
    }
    return dev->hooks.host_alloc(dev->hooks.user_ctx, size, align);
}

static void runner_host_free(litenpu_device_t *dev, void *ptr)
{
    if (dev != NULL && dev->hooks.host_free != NULL && ptr != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ptr);
    }
}

void litenpu_runner_destroy(litenpu_runner_t *runner)
{
    litenpu_device_t *dev;
    uint32_t s;

    if (runner == NULL) {
        return;
    }
    dev = runner->dev;

    if (dev != NULL && runner->graphs != NULL) {
        const litenpu_kernel_backend_ops_t *kops = litenpu_get_kernel_backend_ops(dev->ops);
        if (kops != NULL && kops->graph_destroy != NULL) {
            for (s = 0u; s < runner->num_graphs; ++s) {
                if (runner->graphs[s].kernel_graph_handle != 0u) {
                    kops->graph_destroy(dev->bctx, runner->graphs[s].kernel_graph_handle);
                    runner->graphs[s].kernel_graph_handle = 0u;
                }
            }
        }
    }

    if (runner->weights_bo != NULL) {
        (void)litenpu_bo_free(dev, runner->weights_bo);
    }
    if (runner->epilogue_bo != NULL) {
        (void)litenpu_bo_free(dev, runner->epilogue_bo);
    }
    for (s = 1u; s < runner->num_arena_slots; ++s) {
        if (runner->arena_slots[s] != NULL) {
            (void)litenpu_bo_free(dev, runner->arena_slots[s]);
            runner->arena_slots[s] = NULL;
        }
    }
    if (runner->arena_bo != NULL) {
        (void)litenpu_bo_free(dev, runner->arena_bo);
        runner->arena_bo       = NULL;
        runner->arena_slots[0] = NULL;
    }
    runner->num_arena_slots = 0u;
    if (runner->onchip_bo != NULL) {
        (void)litenpu_bo_free(dev, runner->onchip_bo);
    }
    for (s = 1u; s < LITENPU_RUNNER_MAX_ARENA_SLOTS; ++s) {
        if (runner->onchip_fallback_slots[s] != NULL) {
            (void)litenpu_bo_free(dev, runner->onchip_fallback_slots[s]);
            runner->onchip_fallback_slots[s] = NULL;
        }
    }
    if (runner->onchip_fallback_bo != NULL) {
        (void)litenpu_bo_free(dev, runner->onchip_fallback_bo);
        runner->onchip_fallback_bo       = NULL;
        runner->onchip_fallback_slots[0] = NULL;
    }

    for (s = 0u; s < LITENPU_RUNNER_MAX_ARENA_SLOTS; ++s) {
        if (runner->async_slot_outs[s] != NULL &&
            runner->async_slot_outs[s] != runner->static_async_slot_outs[s]) {
            runner_host_free(dev, runner->async_slot_outs[s]);
        }
        runner->async_slot_outs[s] = NULL;
    }

    if (runner->owns_static_descs) {
        litenpu_drv_spin_lock(&g_runner_pool_spin);
        g_static_descs_in_use = false;
        litenpu_drv_spin_unlock(&g_runner_pool_spin);
    }

    runner_host_free(dev, runner->heap_layers);
    runner_host_free(dev, runner->heap_layer_kinds);
    runner_host_free(dev, runner->heap_layer_use_hw);
    runner_host_free(dev, runner->heap_inputs);
    runner_host_free(dev, runner->heap_outputs);
    runner_host_free(dev, runner->heap_steps);
    runner_host_free(dev, runner->heap_graphs);
    runner_host_free(dev, runner->heap_descs);
    runner_host_free(dev, runner->heap_relocs);
    runner_host_free(dev, runner->heap_stream_descs);

    if (runner->owns_heap_runner) {
        runner_host_free(dev, runner);
    } else if (runner->static_slot >= 0 && (uint32_t)runner->static_slot < LITENPU_RUNNER_STATIC_MAX_SLOTS) {
        int32_t slot = runner->static_slot;
        litenpu_drv_spin_lock(&g_runner_pool_spin);
        litenpu_drv_memzero(&g_static_runners[slot], sizeof(g_static_runners[slot]));
        g_static_runner_used[slot] = 0u;
        litenpu_drv_spin_unlock(&g_runner_pool_spin);
    }
}

static bool runner_is_baremetal_dev(const litenpu_device_t *dev)
{
    const char *name;
    size_t len = 0u;
    if (dev == NULL || dev->ops == NULL || dev->ops->name == NULL) {
        return false;
    }
    name = dev->ops->name;
    while (name[len] != '\0') {
        ++len;
    }
    return litenpu_drv_scheme_eq(name, len, "baremetal");
}

void litenpu_drv_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value)
{
    uintptr_t s_base = (uintptr_t)src;
    uintptr_t d_base = (uintptr_t)dst;
    uint32_t  ri;
    if (rows == 0u || logical_ch == 0u) {
        return;
    }
    /* Same two-phase overlap-safe algorithm as the raw runtime helper: forward-copy rows whose
     * destination starts at/below the source, backward-copy the remainder, then fill padding. */
    for (ri = 0u; ri < rows; ++ri) {
        size_t    s_off = (size_t)ri * (size_t)logical_ch;
        size_t    d_off = (size_t)ri * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row > s_row) {
            break;
        }
        if (d_row != s_row) {
            for (k = 0u; k < logical_ch; ++k) {
                dst[d_off + k] = src[s_off + k];
            }
        }
    }
    for (ri = rows; ri > 0u; --ri) {
        uint32_t  r     = ri - 1u;
        size_t    s_off = (size_t)r * (size_t)logical_ch;
        size_t    d_off = (size_t)r * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row <= s_row) {
            break;
        }
        for (k = logical_ch; k > 0u; --k) {
            dst[d_off + k - 1u] = src[s_off + k - 1u];
        }
    }
    if (row_stride > logical_ch) {
        for (ri = 0u; ri < rows; ++ri) {
            size_t   d_off = (size_t)ri * (size_t)row_stride;
            uint32_t k;
            for (k = logical_ch; k < row_stride; ++k) {
                dst[d_off + k] = pad_value;
            }
        }
    }
}

static void runner_fill_io_info_from_binding(
    const litenpu_pkg_io_binding_t *b,
    litenpu_io_info_t              *out)
{
    size_t i;
    litenpu_drv_memzero(out, sizeof(*out));
    out->direction        = b->direction;
    out->dtype            = b->dtype;
    out->zp               = b->zp;
    out->ndim             = b->ndim;
    out->arena_offset     = b->arena_offset;
    out->byte_size        = b->byte_size;
    out->row_stride_bytes = b->row_stride_bytes;
    out->scale            = b->scale;
    for (i = 0u; i < 4u; ++i) {
        out->shape[i] = b->shape[i];
    }
    for (i = 0u; i < 24u; ++i) {
        out->name[i] = b->name[i];
    }
    out->name[24]        = '\0';
    out->layout          = b->reserved[LITENPU_IO_RESERVED_LAYOUT];
    out->prepack_kind    = b->reserved[LITENPU_IO_RESERVED_PREPACK_KIND];
    out->prepack_pad_value = b->reserved[LITENPU_IO_RESERVED_PREPACK_PAD];
}

/* Package Runner Creation & Plan Baking -------------------------------------------------------- */

static uint32_t runner_select_initial_core(
    litenpu_device_t           *dev,
    const litenpu_pkg_header_t *hdr,
    uint32_t                    num_cores,
    uint32_t                    preferred_core,
    litenpu_core_caps_t        *caps_out)
{
    uint32_t req_feats  = LITENPU_PKG_REQUIRED_FEATURES(hdr->flags);
    uint64_t req_oc_b   = (uint64_t)LITENPU_PKG_REQUIRED_ONCHIP_KB(hdr->flags) * 1024ULL;
    uint32_t best_core  = 0u;
    int      best_score = -1;
    uint32_t c;

    if (preferred_core != LITENPU_CORE_ANY) {
        (void)litenpu_get_core_caps(dev, preferred_core, caps_out);
        return preferred_core;
    }

    for (c = 0u; c < num_cores; ++c) {
        litenpu_core_caps_t cc;
        int score = 0;
        if (litenpu_get_core_caps(dev, c, &cc) != LITENPU_OK) {
            continue;
        }
        if ((int32_t)cc.tile_m == hdr->tile_m &&
            (int32_t)cc.tile_n == hdr->tile_n &&
            (int32_t)cc.tile_k == hdr->tile_k) {
            score += 4;
        }
        if ((req_feats & ~cc.feature_mask) == 0u) {
            score += 2;
        }
        if (cc.onchip_bytes >= req_oc_b) {
            score += 1;
        }
        if (score > best_score) {
            best_score = score;
            best_core  = c;
            *caps_out  = cc;
        }
    }
    if (best_score < 0) {
        (void)litenpu_get_core_caps(dev, 0u, caps_out);
        return 0u;
    }
    return best_core;
}

static bool runner_compute_direct_in_eligible(const litenpu_runner_t *r, uint32_t first_idx)
{
    const litenpu_layer_desc_t *l0;
    uint32_t li;

    if (r->num_inputs != 1u || r->inputs[0].direction != (uint8_t)LITENPU_IO_DIR_INPUT ||
        r->inputs[0].byte_size == 0u || first_idx >= r->num_layers) {
        return false;
    }
    if (r->layer_kinds[first_idx] != (uint8_t)RUNNER_LAYER_PURE_HW) {
        return false;
    }
    l0 = &r->layers[first_idx];
    if (runner_layer_in_onchip(l0) || l0->in_arena_off != r->inputs[0].arena_offset) {
        return false;
    }
    if (!runner_layer_out_onchip(l0) && l0->out_arena_off == r->inputs[0].arena_offset) {
        return false;
    }
    if (runner_layer_uses_in2(l0) && !runner_layer_in2_onchip(l0) &&
        l0->in2_arena_off == r->inputs[0].arena_offset) {
        return false;
    }
    if (l0->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT ||
        l0->op_type == (uint8_t)LITENPU_OP_CONCAT ||
        l0->op_type == (uint8_t)LITENPU_OP_GATHER) {
        return false;
    }
    if ((l0->flags & (LITENPU_LAYER_FLAG_STRIDED_IN |
                      LITENPU_LAYER_FLAG_PAD64_IN   |
                      LITENPU_LAYER_FLAG_TILE_BLOCKED_IN)) != 0u) {
        return false;
    }
    for (li = first_idx + 1u; li < r->num_layers; ++li) {
        const litenpu_layer_desc_t *lk = &r->layers[li];
        if (r->layer_kinds[li] == (uint8_t)RUNNER_LAYER_NOOP) {
            continue;
        }
        if ((!runner_layer_in_onchip(lk) && lk->in_arena_off == r->inputs[0].arena_offset) ||
            (runner_layer_uses_in2(lk) && !runner_layer_in2_onchip(lk) && lk->in2_arena_off == r->inputs[0].arena_offset) ||
            (lk->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT && (lk->reserved0 & 2u) == 0u &&
             lk->pads_packed == r->inputs[0].arena_offset)) {
            return false;
        }
    }

    if (l0->op_type == (uint8_t)LITENPU_OP_GEMM ||
        l0->op_type == (uint8_t)LITENPU_OP_CONV2D) {
        uint32_t m_log = (uint32_t)l0->out_h * (uint32_t)l0->out_w;
        uint32_t in_storage_b = r->inputs[0].byte_size;
        if (litenpu_io_storage_bytes(&r->inputs[0], &in_storage_b) != 0) {
            return false;
        }
        if ((l0->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
            uint64_t frame_b = (uint64_t)l0->in_h * (uint64_t)l0->in_w * (uint64_t)l0->in_c;
            return ((uint32_t)l0->in_c == (uint32_t)r->caps.tile_k ||
                    (l0->in_c % ((r->caps.dma_bytes > 0u) ? r->caps.dma_bytes : 16u)) == 0u) &&
                   (frame_b <= (uint64_t)in_storage_b);
        }
        if (m_log == 0u || m_log > l0->m_padded) {
            m_log = (uint32_t)l0->m_padded;
        }
        return (l0->k_padded == l0->in_c) &&
               (((uint64_t)m_log * (uint64_t)l0->k_padded) <= (uint64_t)in_storage_b);
    }
    return false;
}

static bool runner_compute_direct_out_eligible(const litenpu_runner_t *r, uint32_t last_idx)
{
    const litenpu_layer_desc_t *ll;
    uint32_t li;

    if (r->num_outputs != 1u || r->outputs[0].direction != (uint8_t)LITENPU_IO_DIR_OUTPUT ||
        r->outputs[0].byte_size == 0u || last_idx >= r->num_layers) {
        return false;
    }
    if (r->layer_kinds[last_idx] != (uint8_t)RUNNER_LAYER_PURE_HW) {
        return false;
    }
    ll = &r->layers[last_idx];
    if (runner_layer_out_onchip(ll) || ll->out_arena_off != r->outputs[0].arena_offset) {
        return false;
    }
    if (!runner_layer_in_onchip(ll) && ll->in_arena_off == r->outputs[0].arena_offset) {
        return false;
    }
    if (runner_layer_uses_in2(ll) && !runner_layer_in2_onchip(ll) &&
        ll->in2_arena_off == r->outputs[0].arena_offset) {
        return false;
    }
    if (ll->op_type == (uint8_t)LITENPU_OP_CONCAT) {
        return false;
    }
    if ((ll->flags & (LITENPU_LAYER_FLAG_STRIDED_OUT |
                      LITENPU_LAYER_FLAG_PAD64_OUT   |
                      LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT)) != 0u) {
        return false;
    }
    for (li = 0u; li < last_idx; ++li) {
        const litenpu_layer_desc_t *lk = &r->layers[li];
        if (r->layer_kinds[li] != (uint8_t)RUNNER_LAYER_NOOP &&
            !runner_layer_out_onchip(lk) &&
            lk->out_arena_off == r->outputs[0].arena_offset) {
            return false;
        }
    }

    if ((ll->op_type == (uint8_t)LITENPU_OP_GEMM || ll->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
        runner_aux_u16(ll) <= 1u) {
        uint32_t m_log = (uint32_t)ll->out_h * (uint32_t)ll->out_w;
        if (m_log == 0u || m_log > ll->m_padded) {
            m_log = (uint32_t)ll->m_padded;
        }
        return (ll->n_padded == ll->out_c) &&
               (((uint64_t)m_log * (uint64_t)ll->n_padded) == (uint64_t)r->outputs[0].byte_size);
    }
    return false;
}

static inline bool runner_check_pkg_span(uint32_t off, uint64_t span, uint32_t total_bytes)
{
    if ((uint64_t)off > (uint64_t)total_bytes) {
        return false;
    }
    return span <= ((uint64_t)total_bytes - (uint64_t)off);
}

static inline bool runner_check_epi_with_optional_lut(
    const litenpu_pkg_header_t *hdr,
    const litenpu_layer_desc_t *layer,
    uint64_t                    epi_rec_bytes)
{
    uint64_t req = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
        ? (runner_align_up64(epi_rec_bytes) + (uint64_t)LITENPU_LUT_BYTES)
        : epi_rec_bytes;
    return runner_check_pkg_span(layer->epilogue_pkg_off, req, hdr->epilogue_bytes);
}

static inline int runner_check_arena_region_bounds(
    uint64_t arena_bytes,
    uint64_t onchip_limit_bytes,
    uint32_t arena_off,
    uint64_t req_bytes,
    bool     is_onchip,
    bool     allow_onchip)
{
    uint64_t off = (uint64_t)arena_off;

    if (is_onchip) {
        if (!allow_onchip ||
            onchip_limit_bytes == 0ULL ||
            off > onchip_limit_bytes ||
            req_bytes > (onchip_limit_bytes - off)) {
            return LITENPU_ERR_BOUNDS;
        }
        return LITENPU_OK;
    }
    if (off > arena_bytes || req_bytes > (arena_bytes - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    return LITENPU_OK;
}

static int runner_validate_layer_bounds(
    const litenpu_pkg_header_t *hdr,
    const litenpu_core_caps_t  *caps,
    uint64_t                    req_oc_b,
    bool                        can_hw,
    const litenpu_layer_desc_t *layer)
{
    litenpu_core_caps_t eff_caps;
    uint64_t            arena_bytes;
    uint64_t            oc_limit;
    uint32_t            tm;
    uint32_t            tn;
    uint32_t            tk;
    uint32_t            dma_bytes;
    bool                in_oc;
    bool                in2_oc;
    bool                out_oc;
    bool                is_hw;
    bool                is_alias;
    bool                in_allow_onchip;
    bool                out_allow_onchip;
    uint64_t            in_rows;
    uint64_t            out_rows;
    uint64_t            s1_str;
    uint64_t            dst_str;
    uint64_t            in_span;
    uint64_t            out_span;

    if (layer->op_type == (uint8_t)LITENPU_OP_NOP) {
        return LITENPU_OK;
    }

    eff_caps = *caps;
    if (!can_hw) {
        eff_caps.tile_m = (uint8_t)hdr->tile_m;
        eff_caps.tile_n = (uint8_t)hdr->tile_n;
        eff_caps.tile_k = (uint8_t)hdr->tile_k;
    }
    tm        = (eff_caps.tile_m > 0u)    ? (uint32_t)eff_caps.tile_m    : 16u;
    tn        = (eff_caps.tile_n > 0u)    ? (uint32_t)eff_caps.tile_n    : 16u;
    tk        = (eff_caps.tile_k > 0u)    ? (uint32_t)eff_caps.tile_k    : 16u;
    dma_bytes = (eff_caps.dma_bytes > 0u) ? (uint32_t)eff_caps.dma_bytes : 16u;

    arena_bytes = (uint64_t)hdr->arena_bytes;
    oc_limit    = (req_oc_b > 0ULL) ? req_oc_b : caps->onchip_bytes;

    in_oc            = runner_layer_in_onchip(layer);
    in2_oc           = runner_layer_in2_onchip(layer);
    out_oc           = runner_layer_out_onchip(layer);
    is_hw            = ((layer->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u);
    is_alias         = (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                        (layer->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                        in_oc == out_oc &&
                        layer->in_arena_off == layer->out_arena_off);
    in_allow_onchip  = is_alias || (is_hw &&
                                    !((layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
                                       layer->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                                      (layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u));
    out_allow_onchip = is_alias || is_hw;

    in_rows  = (uint64_t)layer->in_h * (uint64_t)layer->in_w;
    out_rows = (uint64_t)layer->out_h * (uint64_t)layer->out_w;
    if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
        uint32_t tb = 0u, tir = 0u, tor = 0u;
        int trc = runner_transpose_dims(layer, &tb, &tir, &tor);
        if (trc != LITENPU_OK) {
            return trc;
        }
        in_rows  = (uint64_t)tb * (uint64_t)tir;
        out_rows = (uint64_t)tb * (uint64_t)tor;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t tb = 1u, tm_b = 0u;
        runner_bmm_dims(layer, &tb, &tm_b);
        in_rows  = (uint64_t)tb * (uint64_t)tm_b;
        out_rows = in_rows;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
               layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
        in_rows  = (uint64_t)runner_norm_total_rows(layer);
        out_rows = in_rows;
    }

    s1_str  = (uint64_t)runner_src1_stride(&eff_caps, layer);
    dst_str = (uint64_t)runner_dst_stride(&eff_caps, layer);

    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
        uint64_t r_pad = runner_align_up_u64(in_rows, (uint64_t)tm);
        uint64_t c_pad = runner_align_up_u64((uint64_t)layer->in_c, (uint64_t)tk);
        if (c_pad > 0ULL && r_pad > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        in_span = r_pad * c_pad;
    } else {
        in_span = (in_rows > 0ULL) ? ((in_rows - 1ULL) * s1_str + (uint64_t)layer->in_c) : 0ULL;
    }

    if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) {
        uint64_t r_pad = runner_align_up_u64(out_rows, (uint64_t)tm);
        uint64_t c_pad = runner_align_up_u64((uint64_t)layer->out_c, (uint64_t)tn);
        if (c_pad > 0ULL && r_pad > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
        out_span = r_pad * c_pad;
    } else {
        out_span = (out_rows > 0ULL) ? ((out_rows - 1ULL) * dst_str + (uint64_t)layer->out_c) : 0ULL;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
        if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
            in_span = out_rows * 4ULL;
        } else {
            uint64_t v_rows = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
            in_span = (v_rows > 0ULL) ? ((v_rows - 1ULL) * s1_str + (uint64_t)layer->out_c) : 0ULL;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
               layer->in_dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        in_span  = in_rows  * (uint64_t)layer->in_c  * 4ULL;
        out_span = out_rows * (uint64_t)layer->out_c * 4ULL;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
               runner_out_dtype(layer) == (uint8_t)LITENPU_DTYPE_INT32) {
        out_span = out_rows * 4ULL;
    } else if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask      = runner_aux_u16(layer);
        uint32_t cond_bcast = (uint32_t)(bmask & 0x3u);
        uint32_t c_h        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : ((layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u);
        uint32_t c_w        = (cond_bcast == 1u || cond_bcast == 3u) ? 1u : ((layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u);
        uint32_t c_c        = (cond_bcast == 2u || cond_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
        uint64_t c_rows     = (uint64_t)c_h * (uint64_t)c_w;
        uint64_t c_eb       = ((layer->reserved0 & 4u) != 0u) ? 4ULL : 1ULL;
        uint64_t c_prod     = (uint64_t)c_c * c_eb;
        uint64_t c_str      = (s1_str > c_prod) ? s1_str : c_prod;
        in_span = (c_rows > 0ULL) ? ((c_rows - 1ULL) * c_str + c_prod) : 0ULL;
    }

    if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  in_span,  in_oc,  in_allow_onchip)  != LITENPU_OK ||
        runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_span, out_oc, out_allow_onchip) != LITENPU_OK) {
        return LITENPU_ERR_BOUNDS;
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
        uint16_t bmask   = runner_aux_u16(layer);
        uint32_t x_bcast = (uint32_t)((bmask >> 2) & 0x3u);
        uint32_t y_bcast = (uint32_t)((bmask >> 4) & 0x3u);
        if ((layer->reserved0 & 1u) == 0u) {
            uint32_t x_h    = (x_bcast == 1u || x_bcast == 3u) ? 1u : ((layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u);
            uint32_t x_w    = (x_bcast == 1u || x_bcast == 3u) ? 1u : ((layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u);
            uint32_t x_c    = (x_bcast == 2u || x_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
            uint64_t x_rows = (uint64_t)x_h * (uint64_t)x_w;
            uint64_t x_str  = (layer->kernel_packed > 0u) ? (uint64_t)layer->kernel_packed : (uint64_t)x_c;
            uint64_t x_span = (x_rows > 0ULL) ? ((x_rows - 1ULL) * x_str + (uint64_t)x_c) : 0ULL;
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, x_span, in2_oc, is_hw) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
        }
        if ((layer->reserved0 & 2u) == 0u) {
            uint32_t y_h    = (y_bcast == 1u || y_bcast == 3u) ? 1u : ((layer->out_h > 0u) ? (uint32_t)layer->out_h : 1u);
            uint32_t y_w    = (y_bcast == 1u || y_bcast == 3u) ? 1u : ((layer->out_w > 0u) ? (uint32_t)layer->out_w : 1u);
            uint32_t y_c    = (y_bcast == 2u || y_bcast == 3u) ? 1u : (uint32_t)layer->out_c;
            uint64_t y_rows = (uint64_t)y_h * (uint64_t)y_w;
            uint64_t y_str  = (layer->weight_pkg_off > 0u) ? (uint64_t)layer->weight_pkg_off : (uint64_t)y_c;
            uint64_t y_span = (y_rows > 0ULL) ? ((y_rows - 1ULL) * y_str + (uint64_t)y_c) : 0ULL;
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->pads_packed, y_span, false, is_hw) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_GATHER &&
        (layer->reserved0 & (LITENPU_GATHER_R0_WEIGHT_TABLE | LITENPU_GATHER_R0_CONST_INDICES)) == 0u) {
        if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, out_rows * 4ULL, in2_oc, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
        layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
        uint64_t s2_str   = (uint64_t)runner_src2_stride(&eff_caps, layer);
        uint64_t in2_rows = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1ULL : in_rows;
        uint64_t in2_span = (in2_rows > 0ULL) ? ((in2_rows - 1ULL) * s2_str + (uint64_t)layer->in_c) : 0ULL;
        if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, in2_span, in2_oc, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
        uint32_t batch = 1u, m_per_b = 0u;
        uint32_t kv_rep;
        uint64_t s2_str;
        uint64_t b_cols;
        uint64_t b_rows_pb;
        uint64_t b_batches;
        uint64_t in2_rows;
        uint64_t in2_span;

        runner_bmm_dims(layer, &batch, &m_per_b);
        if (layer->in_c == 0u || layer->out_c == 0u || m_per_b == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        kv_rep = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
        if ((batch % kv_rep) != 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        s2_str    = (uint64_t)runner_src2_stride(&eff_caps, layer);
        b_cols    = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? (uint64_t)layer->in_c : (uint64_t)layer->out_c;
        b_rows_pb = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u) ? (uint64_t)layer->out_c : (uint64_t)layer->in_c;
        b_batches = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1ULL : (uint64_t)(batch / kv_rep);
        in2_rows  = b_batches * b_rows_pb;
        in2_span  = (in2_rows > 0ULL) ? ((in2_rows - 1ULL) * s2_str + b_cols) : 0ULL;
        if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, in2_span, in2_oc, is_hw) != LITENPU_OK) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT) {
        uint8_t  axis_f = (uint8_t)(layer->reserved5 & (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W));
        uint64_t off    = (uint64_t)runner_aux_u16(layer);
        if (axis_f == (LITENPU_SUBFLAG_AXIS_H | LITENPU_SUBFLAG_AXIS_W)) {
            return LITENPU_ERR_BOUNDS;
        }
        if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_H) != 0u) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u || layer->out_h == 0u ||
                layer->in_w != layer->out_w ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                (off + (uint64_t)layer->in_h) > (uint64_t)layer->out_h) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if ((layer->reserved5 & LITENPU_SUBFLAG_AXIS_W) != 0u) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u || layer->out_w == 0u ||
                layer->in_h != layer->out_h ||
                (layer->out_c != 0u && layer->out_c != layer->in_c) ||
                (off + (uint64_t)layer->in_w) > (uint64_t)layer->out_w) {
                return LITENPU_ERR_BOUNDS;
            }
        } else {
            if (layer->in_c == 0u || layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
                (layer->in_h != 0u && layer->in_h != layer->out_h) ||
                (layer->in_w != 0u && layer->in_w != layer->out_w) ||
                (off + (uint64_t)layer->in_c) > (uint64_t)layer->out_c) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_SLICE) {
        uint32_t start_h = ((layer->pads_packed >> 24) & 0xFFu) | (((layer->pads_packed >> 8) & 0xFFu) << 8);
        uint32_t start_w = ((layer->pads_packed >> 16) & 0xFFu) | ((layer->pads_packed & 0xFFu) << 8);
        uint32_t start_c = (uint32_t)runner_aux_u16(layer);
        uint32_t hs      = ((layer->kernel_packed >> 12) & 0x0Fu) ? ((layer->kernel_packed >> 12) & 0x0Fu) : 1u;
        uint32_t ws      = ((layer->kernel_packed >> 8)  & 0x0Fu) ? ((layer->kernel_packed >> 8)  & 0x0Fu) : 1u;
        uint32_t cs      = ((layer->kernel_packed >> 4)  & 0x0Fu) ? ((layer->kernel_packed >> 4)  & 0x0Fu) : 1u;
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            s1_str < (uint64_t)layer->in_c || dst_str < (uint64_t)layer->out_c ||
            ((uint64_t)start_h + ((uint64_t)(layer->out_h - 1u) * (uint64_t)hs)) >= (uint64_t)layer->in_h ||
            ((uint64_t)start_w + ((uint64_t)(layer->out_w - 1u) * (uint64_t)ws)) >= (uint64_t)layer->in_w ||
            ((uint64_t)start_c + ((uint64_t)(layer->out_c - 1u) * (uint64_t)cs)) >= (uint64_t)layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_PAD) {
        uint32_t pad_t    = (layer->pads_packed >> 24) & 0xFFu;
        uint32_t pad_l    = (layer->pads_packed >> 16) & 0xFFu;
        uint32_t pad_c0   = (uint32_t)runner_aux_u16(layer);
        uint8_t  pad_mode = layer->reserved0;
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u || layer->out_c == 0u ||
            pad_mode > (uint8_t)LITENPU_PAD_MODE_REFLECT ||
            ((uint64_t)pad_c0 + (uint64_t)layer->in_c) > (uint64_t)layer->out_c ||
            ((uint64_t)pad_t  + (uint64_t)layer->in_h) > (uint64_t)layer->out_h ||
            ((uint64_t)pad_l  + (uint64_t)layer->in_w) > (uint64_t)layer->out_w) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST) {
        uint32_t sh;
        uint32_t sw;
        if (layer->in_h == 0u || layer->in_w == 0u || layer->in_c == 0u ||
            layer->out_h == 0u || layer->out_w == 0u ||
            layer->out_c == 0u || layer->out_c != layer->in_c) {
            return LITENPU_ERR_BOUNDS;
        }
        sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
        sw = (uint32_t)(layer->reserved1 & 0x0Fu);
        if (sh == 0u) sh = (uint32_t)layer->out_h / (uint32_t)layer->in_h;
        if (sw == 0u) sw = (uint32_t)layer->out_w / (uint32_t)layer->in_w;
        if (sh == 0u || sw == 0u ||
            ((uint64_t)layer->in_h * (uint64_t)sh) != (uint64_t)layer->out_h ||
            ((uint64_t)layer->in_w * (uint64_t)sw) != (uint64_t)layer->out_w) {
            return LITENPU_ERR_BOUNDS;
        }
    }

    if (can_hw) {
        if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
            layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint64_t hw_out_str;
            uint64_t hw_out_bytes;
            uint64_t w_req;
            uint64_t epi_records_bytes;

            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            hw_out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u) ? dst_str : (uint64_t)layer->n_padded;
            hw_out_bytes = ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u)
                ? ((uint64_t)layer->m_padded * (uint64_t)layer->n_padded)
                : (((uint64_t)layer->m_padded - 1ULL) * hw_out_str + (uint64_t)layer->n_padded);
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, hw_out_bytes, out_oc, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }

            if ((layer->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) {
                if (!runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) || s1_str < (uint64_t)tk) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                uint64_t scratch_req = (uint64_t)layer->m_padded * (uint64_t)layer->k_padded;
                if (in2_oc || runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, scratch_req, false, false) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
                uint64_t tb_in_req = (uint64_t)layer->m_padded * (uint64_t)layer->k_padded;
                if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off, tb_in_req, in_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint64_t m_eff         = (out_rows > 0ULL && out_rows <= (uint64_t)layer->m_padded) ? out_rows : (uint64_t)layer->m_padded;
                uint64_t direct_in_req = (m_eff > 0ULL) ? ((m_eff - 1ULL) * s1_str + (uint64_t)layer->k_padded) : 0ULL;
                if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off, direct_in_req, in_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }

            w_req = (uint64_t)((uint32_t)layer->n_padded / tn) *
                    runner_gemm_ntile_weight_bytes(&eff_caps, layer, layer->k_padded);
            if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }

            epi_records_bytes = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            if (!runner_check_epi_with_optional_lut(hdr, layer, epi_records_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) {
            uint64_t sp_out_str;
            uint64_t hw_out_bytes;
            uint8_t  r1_lo;
            bool     bypass_epi;
            uint64_t epi_records_bytes;

            if (layer->m_padded == 0u || layer->n_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                !runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) ||
                s1_str < (uint64_t)tn) {
                return LITENPU_ERR_BOUNDS;
            }
            sp_out_str   = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u) ? dst_str : (uint64_t)layer->n_padded;
            hw_out_bytes = ((uint64_t)layer->m_padded - 1ULL) * sp_out_str + (uint64_t)layer->n_padded;
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, hw_out_bytes, out_oc, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
                uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
                uint64_t w_req;
                runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
                w_req = (uint64_t)layer->n_padded * (uint64_t)kh * (uint64_t)kw;
                if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            r1_lo      = (uint8_t)(layer->reserved1 & 0x0Fu);
            bypass_epi = ((layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                           layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D) &&
                          r1_lo == 0u &&
                          !(layer->reserved0 == 1u && r1_lo == 0u));
            epi_records_bytes = bypass_epi
                ? 0ULL
                : (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                   ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                   : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES);
            if ((epi_records_bytes > 0ULL || (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) &&
                !runner_check_epi_with_optional_lut(hdr, layer, epi_records_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                   layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
            uint64_t epi_req = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD)
                ? (2ULL * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            epi_req = (uint64_t)runner_align_up_u32((uint32_t)epi_req, dma_bytes);
            if ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u) {
                epi_req = 64ULL + (uint64_t)LITENPU_LUT_BYTES;
            }
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, epi_req, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT) {
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_LUT_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT ||
                   layer->op_type == (uint8_t)LITENPU_OP_SLICE ||
                   layer->op_type == (uint8_t)LITENPU_OP_PAD ||
                   layer->op_type == (uint8_t)LITENPU_OP_RESIZE_NEAREST ||
                   layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
            if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
                uint64_t row_b      = runner_align_up_u64((uint64_t)layer->out_c, (uint64_t)dma_bytes);
                uint64_t idx_hw_b   = runner_align_up_u64(out_rows * 4ULL, (uint64_t)dma_bytes);
                uint64_t hw_out_str = (uint64_t)runner_hw_out_stride(&eff_caps, layer);
                uint64_t out_hw_req;

                if (out_rows > 0x3FFFFFFFULL || layer->out_c == 0u || out_rows == 0ULL ||
                    (out_rows > 1ULL && (!runner_is_aligned_u64(hw_out_str, (uint64_t)dma_bytes) || hw_out_str < row_b))) {
                    return LITENPU_ERR_BOUNDS;
                }
                out_hw_req = (out_rows - 1ULL) * hw_out_str + row_b;
                if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_hw_req, out_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
                if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
                    uint64_t t_str  = (layer->k_padded > 0u) ? (uint64_t)layer->k_padded : row_b;
                    uint64_t v_rows = (uint64_t)layer->pads_packed;
                    uint64_t w_req;
                    if (v_rows == 0ULL || (t_str > 0xFFFFFFFFULL) ||
                        !runner_is_aligned_u64(t_str, (uint64_t)dma_bytes) || t_str < row_b) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    w_req = (v_rows - 1ULL) * t_str + row_b;
                    if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off, idx_hw_b, in_oc, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
                    uint64_t v_rows = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
                    uint64_t tbl_hw_req;
                    if (v_rows == 0ULL || !runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) || s1_str < row_b) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    tbl_hw_req = (v_rows - 1ULL) * s1_str + row_b;
                    if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off, tbl_hw_req, in_oc, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    if (!runner_check_pkg_span(layer->weight_pkg_off, idx_hw_b, hdr->weights_bytes)) {
                        return LITENPU_ERR_BOUNDS;
                    }
                } else {
                    uint64_t v_rows = (layer->pads_packed > 0u) ? (uint64_t)layer->pads_packed : in_rows;
                    uint64_t tbl_hw_req;
                    if (v_rows == 0ULL || !runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) || s1_str < row_b) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    tbl_hw_req = (v_rows - 1ULL) * s1_str + row_b;
                    if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  tbl_hw_req, in_oc,  true) != LITENPU_OK ||
                        runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, idx_hw_b,   in2_oc, true) != LITENPU_OK) {
                        return LITENPU_ERR_BOUNDS;
                    }
                }
            } else {
                uint64_t dma_in_req  = 0ULL;
                uint64_t dma_out_req = 0ULL;
                if (!runner_dma2d_hw_ok(&eff_caps, layer, &dma_in_req, &dma_out_req) ||
                    runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  dma_in_req,  in_oc,  true) != LITENPU_OK ||
                    runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, dma_out_req, out_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (layer->op_type == (uint8_t)LITENPU_OP_CONCAT &&
                    (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u &&
                    !runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_LUT_BYTES, hdr->epilogue_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            uint32_t batch = 1u, m_per_b = 0u;
            uint32_t kv_rep;
            uint64_t tot_m;
            uint64_t s2_str;
            bool     trans_b;
            uint64_t b_min_s;
            uint64_t in1_hw_req;
            uint64_t b_batches;
            uint64_t b_rows_pb;
            uint64_t b_tot_rows;
            uint64_t b_row_tail;
            uint64_t in2_hw_req;
            uint64_t bmm_out_s;
            uint64_t out_hw_req;
            uint64_t epi_rec;

            if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
                (layer->m_padded % tm) != 0u ||
                (layer->n_padded % tn) != 0u ||
                (layer->k_padded % tk) != 0u ||
                layer->n_padded < layer->out_c ||
                layer->k_padded < layer->in_c) {
                return LITENPU_ERR_BOUNDS;
            }
            runner_bmm_dims(layer, &batch, &m_per_b);
            tot_m   = (uint64_t)batch * (uint64_t)m_per_b;
            s2_str  = (uint64_t)runner_src2_stride(&eff_caps, layer);
            trans_b = ((layer->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
            b_min_s = trans_b ? (uint64_t)tk : (uint64_t)tn;

            if (tot_m > 1ULL && (!runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) || s1_str < (uint64_t)layer->k_padded)) {
                return LITENPU_ERR_BOUNDS;
            }
            if (!runner_is_aligned_u64(s2_str, (uint64_t)dma_bytes) || s2_str < b_min_s) {
                return LITENPU_ERR_BOUNDS;
            }

            kv_rep     = (layer->kernel_packed > 1u) ? (uint32_t)layer->kernel_packed : 1u;
            in1_hw_req = (tot_m > 0ULL) ? ((tot_m - 1ULL) * s1_str + (uint64_t)layer->k_padded) : 0ULL;
            b_batches  = ((layer->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1ULL : (uint64_t)(batch / kv_rep);
            b_rows_pb  = trans_b ? (uint64_t)layer->out_c : (uint64_t)layer->in_c;
            b_tot_rows = b_batches * b_rows_pb;
            b_row_tail = trans_b ? (uint64_t)layer->k_padded : (uint64_t)layer->n_padded;
            in2_hw_req = (b_tot_rows > 0ULL) ? ((b_tot_rows - 1ULL) * s2_str + b_row_tail) : 0ULL;
            bmm_out_s  = ((layer->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u) ? dst_str : (uint64_t)layer->n_padded;
            out_hw_req = (tot_m > 0ULL) ? ((tot_m - 1ULL) * bmm_out_s + (uint64_t)layer->n_padded) : 0ULL;
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  in1_hw_req, in_oc,  true) != LITENPU_OK ||
                runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in2_arena_off, in2_hw_req, in2_oc, true) != LITENPU_OK ||
                runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_hw_req, out_oc, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_TRANSPOSE_2D) {
            uint32_t batch = 1u, in_r = 0u, out_r = 0u;
            (void)runner_transpose_dims(layer, &batch, &in_r, &out_r);
            if (layer->reserved0 == (uint8_t)LITENPU_TRANSPOSE_SUBOP_MAT2D) {
                uint64_t hw_out_str = (uint64_t)runner_hw_out_stride(&eff_caps, layer);
                uint64_t tot_in_r   = (uint64_t)batch * (uint64_t)in_r;
                uint64_t in_hw_req  = (tot_in_r > 0ULL)
                    ? ((tot_in_r - 1ULL) * s1_str + (uint64_t)runner_align_up_u32(layer->in_c, tn))
                    : 0ULL;
                uint64_t out_hw_req = (uint64_t)batch * (uint64_t)out_r * hw_out_str;

                if ((tm % dma_bytes) != 0u || (tn % dma_bytes) != 0u ||
                    !runner_is_aligned_u64(s1_str, (uint64_t)dma_bytes) ||
                    s1_str < (uint64_t)runner_align_up_u32(layer->in_c, tn)) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  in_hw_req,  in_oc,  true) != LITENPU_OK ||
                    runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_hw_req, out_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint64_t row_b      = (uint64_t)runner_align_up_u32(layer->in_c, dma_bytes);
                uint64_t tot_in_r   = (uint64_t)batch * (uint64_t)in_r;
                uint64_t tot_out_r  = (uint64_t)batch * (uint64_t)out_r;
                uint64_t in_hw_req  = (tot_in_r  > 0ULL) ? ((tot_in_r  - 1ULL) * s1_str  + row_b) : 0ULL;
                uint64_t out_hw_req = (tot_out_r > 0ULL) ? ((tot_out_r - 1ULL) * dst_str + row_b) : 0ULL;

                if (!runner_is_aligned_u64(s1_str,  (uint64_t)dma_bytes) || s1_str  < row_b ||
                    !runner_is_aligned_u64(dst_str, (uint64_t)dma_bytes) || dst_str < row_b) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  in_hw_req,  in_oc,  true) != LITENPU_OK ||
                    runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_hw_req, out_oc, true) != LITENPU_OK) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_RMSNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
            uint32_t row_bytes = runner_align_up_u32(layer->in_c, dma_bytes);
            uint64_t hw_out_str;
            uint64_t in_hw_req;
            uint64_t out_hw_req;
            uint64_t n_recs;

            if (layer->in_c == 0u || layer->in_c != layer->out_c ||
                out_rows == 0ULL || out_rows > 0xFFFFFFFFULL ||
                row_bytes > LITENPU_DEFAULT_NORM_MAX_ROW_BYTES) {
                return LITENPU_ERR_BOUNDS;
            }
            hw_out_str = (uint64_t)runner_hw_out_stride(&eff_caps, layer);
            if (out_rows > 1ULL &&
                (!runner_is_aligned_u64(s1_str,     (uint64_t)dma_bytes) || s1_str     < (uint64_t)row_bytes ||
                 !runner_is_aligned_u64(hw_out_str, (uint64_t)dma_bytes) || hw_out_str < (uint64_t)row_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            in_hw_req  = (out_rows - 1ULL) * s1_str     + (uint64_t)row_bytes;
            out_hw_req = (out_rows - 1ULL) * hw_out_str + (uint64_t)row_bytes;
            if (runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->in_arena_off,  in_hw_req,  in_oc,  true) != LITENPU_OK ||
                runner_check_arena_region_bounds(arena_bytes, oc_limit, layer->out_arena_off, out_hw_req, out_oc, true) != LITENPU_OK) {
                return LITENPU_ERR_BOUNDS;
            }
            if (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX &&
                (layer->reserved0 & LITENPU_SOFTMAX_R0_CAUSAL_MASK) != 0u) {
                uint32_t c_base = (runner_aux_u16(layer) > 0u) ? (uint32_t)runner_aux_u16(layer) : 1u;
                if (c_base > (uint32_t)layer->in_c) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            n_recs = (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX)
                ? 1ULL
                : (1ULL + (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? (uint64_t)layer->in_c : 1ULL));
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, n_recs * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    } else {
        if (layer->op_type == (uint8_t)LITENPU_OP_GATHER) {
            if ((layer->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u) {
                uint64_t t_str  = (layer->k_padded > 0u) ? (uint64_t)layer->k_padded : (uint64_t)layer->out_c;
                uint64_t v_rows = (uint64_t)layer->pads_packed;
                uint64_t w_req;
                if (v_rows == 0ULL || t_str < (uint64_t)layer->out_c) {
                    return LITENPU_ERR_BOUNDS;
                }
                w_req = (v_rows - 1ULL) * t_str + (uint64_t)layer->out_c;
                if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else if ((layer->reserved0 & LITENPU_GATHER_R0_CONST_INDICES) != 0u) {
                uint64_t w_req = out_rows * 4ULL;
                if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD ||
                   layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_MUL) {
            uint64_t base_epi = (layer->op_type == (uint8_t)LITENPU_OP_ELEMWISE_ADD)
                ? (2ULL * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            uint64_t epi_req = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)
                ? (64ULL + (uint64_t)LITENPU_LUT_BYTES)
                : base_epi;
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, epi_req, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LUT_ACT ||
                   (layer->op_type == (uint8_t)LITENPU_OP_CONCAT &&
                    (layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u)) {
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_LUT_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_SOFTMAX) {
            if (!runner_check_epi_with_optional_lut(hdr, layer, (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_LAYERNORM ||
                   layer->op_type == (uint8_t)LITENPU_OP_RMSNORM) {
            uint64_t n_recs = 1ULL + (((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? (uint64_t)layer->in_c : 1ULL);
            if (!runner_check_epi_with_optional_lut(hdr, layer, n_recs * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_GEMM ||
                   layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
            uint32_t groups = (layer->op_type == (uint8_t)LITENPU_OP_CONV2D && runner_aux_u16(layer) > 1u)
                ? (uint32_t)runner_aux_u16(layer)
                : 1u;
            bool w_is_4b = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                            layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
            uint64_t w_req;
            uint64_t epi_rec;
            uint32_t n_rec_cnt;

            if (layer->in_c == 0u || layer->out_c == 0u ||
                (layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            if ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u) {
                uint8_t  gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
                uint32_t gsz;
                if (!w_is_4b || gsz_log2 < 4u || gsz_log2 > 7u) {
                    return LITENPU_ERR_BOUNDS;
                }
                gsz = 1u << gsz_log2;
                if (gsz < tk || (gsz % tk) != 0u) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
            if (is_hw) {
                uint32_t n_pad = (layer->n_padded >= layer->out_c)
                    ? (uint32_t)layer->n_padded
                    : (groups * runner_align_up_u32((uint32_t)layer->out_c / groups, tn));
                uint32_t k_pad = (uint32_t)layer->k_padded;
                if (k_pad == 0u) {
                    if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                        uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
                        runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
                        k_pad = runner_align_up_u32(kh * kw * ((uint32_t)layer->in_c / groups), tk);
                    } else {
                        k_pad = runner_align_up_u32(layer->in_c, tk);
                    }
                }
                w_req = (uint64_t)(n_pad / tn) *
                        runner_gemm_ntile_weight_bytes(&eff_caps, layer, k_pad);
            } else {
                uint32_t k_raw;
                if (layer->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                    uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
                    runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
                    k_raw = kh * kw * ((uint32_t)layer->in_c / groups);
                } else {
                    k_raw = (uint32_t)layer->in_c;
                }
                w_req = (uint64_t)layer->out_c * (uint64_t)(w_is_4b ? ((k_raw + 1u) / 2u) : k_raw);
            }
            if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            n_rec_cnt = (is_hw && layer->n_padded >= layer->out_c)
                ? (uint32_t)layer->n_padded
                : (uint32_t)layer->out_c;
            epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)n_rec_cnt * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
            uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
            uint32_t n_cnt;
            uint64_t w_req;
            uint64_t epi_rec;
            runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
            if (kh == 0u) kh = 1u;
            if (kw == 0u) kw = 1u;
            n_cnt = is_hw ? runner_align_up_u32(layer->out_c, tn) : (uint32_t)layer->out_c;
            w_req = (uint64_t)n_cnt * (uint64_t)kh * (uint64_t)kw;
            if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
            epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->out_c * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            uint64_t epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                ? ((uint64_t)layer->out_c * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_CONV_TRANSPOSE2D) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->out_h == 0u || layer->out_w == 0u ||
                layer->in_c == 0u || layer->out_c == 0u) {
                return LITENPU_ERR_BOUNDS;
            }
            if ((layer->reserved5 & LITENPU_SUBFLAG_DECONV_INTERLEAVE) != 0u) {
                uint32_t sh = (uint32_t)((layer->reserved1 >> 4) & 0x0Fu);
                uint32_t sw = (uint32_t)(layer->reserved1 & 0x0Fu);
                if (sh == 0u || sw == 0u ||
                    (uint64_t)layer->in_c != ((uint64_t)sh * (uint64_t)sw * (uint64_t)layer->out_c)) {
                    return LITENPU_ERR_BOUNDS;
                }
            } else {
                uint32_t kh = 0u, kw = 0u, sh = 1u, sw = 1u;
                uint32_t groups   = (runner_aux_u16(layer) > 0u) ? (uint32_t)runner_aux_u16(layer) : 1u;
                uint64_t k_per_oc;
                bool     w_is_4b;
                bool     grp_q;
                uint64_t nib_bytes;
                uint64_t hdr_b;
                uint64_t oc_stride;
                uint64_t w_req;
                uint64_t epi_rec;

                if ((layer->in_c % groups) != 0u || (layer->out_c % groups) != 0u) {
                    return LITENPU_ERR_BOUNDS;
                }
                runner_unpack_kernel_5b(layer, &kh, &kw, &sh, &sw);
                if (kh == 0u) kh = 1u;
                if (kw == 0u) kw = 1u;
                k_per_oc  = (uint64_t)kh * (uint64_t)kw * (uint64_t)((uint32_t)layer->in_c / groups);
                if (k_per_oc == 0ULL || k_per_oc > 0xFFFFFFFFULL) {
                    return LITENPU_ERR_BOUNDS;
                }
                w_is_4b   = (layer->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                             layer->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
                grp_q     = ((layer->flags & LITENPU_LAYER_FLAG_GROUP_QUANT) != 0u);
                if (grp_q && !w_is_4b) {
                    return LITENPU_ERR_BOUNDS;
                }
                nib_bytes = (k_per_oc + 1ULL) >> 1;
                if (grp_q) {
                    uint8_t  gsz_log2 = (uint8_t)(layer->reserved1 & 0x0Fu);
                    uint64_t gsz;
                    if (gsz_log2 > 7u) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    gsz   = 1ULL << gsz_log2;
                    hdr_b = ((k_per_oc + gsz - 1ULL) >> gsz_log2) * 2ULL;
                } else {
                    hdr_b = 0ULL;
                }
                oc_stride = w_is_4b ? (hdr_b + nib_bytes) : k_per_oc;
                w_req     = (uint64_t)layer->out_c * oc_stride;
                if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                    return LITENPU_ERR_BOUNDS;
                }
                epi_rec = ((layer->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
                    ? ((uint64_t)layer->out_c * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                    : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                   layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D) {
            uint8_t r1_lo    = (uint8_t)(layer->reserved1 & 0x0Fu);
            bool    req_flag = (r1_lo != 0u || (layer->reserved0 == 1u && r1_lo == 0u));
            uint8_t pre_dt   = runner_pre_lut_dtype(layer);
            int32_t in_zpv   = (layer->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->in_zp : (int32_t)layer->in_zp;
            int32_t pre_zpv  = (pre_dt == (uint8_t)LITENPU_DTYPE_UINT8) ? (int32_t)(uint8_t)layer->out_zp : (int32_t)layer->out_zp;
            bool    has_epi  = req_flag || (in_zpv != pre_zpv) || (layer->in_dtype != pre_dt);
            bool    is_avg   = (layer->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                                layer->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D);
            bool    fused_l  = ((layer->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
            if (has_epi || fused_l) {
                uint64_t epi_rec = (is_avg || req_flag) ? (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES : 0ULL;
                if (!runner_check_epi_with_optional_lut(hdr, layer, epi_rec)) {
                    return LITENPU_ERR_BOUNDS;
                }
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_RESIZE_BILINEAR) {
            if (layer->in_h == 0u || layer->in_w == 0u || layer->out_h == 0u || layer->out_w == 0u ||
                layer->in_c == 0u || layer->out_c == 0u || layer->out_c != layer->in_c) {
                return LITENPU_ERR_BOUNDS;
            }
            if ((layer->reserved1 & 0x0Fu) != 0u &&
                !runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_GROUPNORM) {
            uint32_t g_cnt = (runner_aux_u16(layer) > 0u) ? (uint32_t)runner_aux_u16(layer) : 1u;
            uint64_t w_req = 16ULL + ((uint64_t)layer->out_c * 8ULL);
            if (layer->in_c == 0u || (layer->in_c % g_cnt) != 0u ||
                !runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_REDUCE_OP) {
            if (!runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_WHERE_SELECT) {
            uint8_t  w_sub   = layer->reserved5;
            uint64_t lut_req = (((w_sub & 1u) != 0u) ? (uint64_t)LITENPU_LUT_BYTES : 0ULL) +
                               (((w_sub & 2u) != 0u) ? (uint64_t)LITENPU_LUT_BYTES : 0ULL);
            if (lut_req > 0ULL &&
                !runner_check_pkg_span(layer->epilogue_pkg_off, lut_req, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (layer->op_type == (uint8_t)LITENPU_OP_PRELU) {
            uint64_t w_req = (uint64_t)layer->out_c * 4ULL;
            if (!runner_check_pkg_span(layer->weight_pkg_off, w_req, hdr->weights_bytes) ||
                !runner_check_pkg_span(layer->epilogue_pkg_off, (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES, hdr->epilogue_bytes)) {
                return LITENPU_ERR_BOUNDS;
            }
        }
    }

    return LITENPU_OK;
}

static void runner_accum_onchip_bounds(
    const litenpu_core_caps_t  *caps,
    const litenpu_layer_desc_t *ly,
    bool                        is_hw,
    bool                       *any_onchip_io,
    uint64_t                   *max_oc_end_io)
{
    bool     in_oc  = runner_layer_in_onchip(ly);
    bool     in2_oc = runner_layer_in2_onchip(ly);
    bool     out_oc = runner_layer_out_onchip(ly);
    uint64_t tm     = (caps->tile_m > 0u)    ? (uint64_t)caps->tile_m    : 16ULL;
    uint64_t tn     = (caps->tile_n > 0u)    ? (uint64_t)caps->tile_n    : 16ULL;
    uint64_t tk     = (caps->tile_k > 0u)    ? (uint64_t)caps->tile_k    : 16ULL;
    uint64_t dma_b  = (caps->dma_bytes > 0u) ? (uint64_t)caps->dma_bytes : 16ULL;
    uint64_t m_r    = runner_total_in_rows(ly);
    uint64_t o_r    = runner_total_out_rows(ly);
    uint64_t s1_s   = (uint64_t)runner_src1_stride(caps, ly);
    uint64_t s2_s   = (uint64_t)runner_src2_stride(caps, ly);
    uint64_t o_s    = (uint64_t)runner_hw_out_stride(caps, ly);

    if (!in_oc && !in2_oc && !out_oc) {
        return;
    }
    *any_onchip_io = true;

    if (in_oc) {
        uint64_t span = (m_r > 0ULL) ? (m_r * s1_s) : 64ULL;
        uint64_t e;
        if ((ly->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_IN) != 0u) {
            uint64_t tb_span = runner_align_up_u64(m_r, tm) * runner_align_up_u64((uint64_t)ly->in_c, tk);
            if (tb_span > span) span = tb_span;
            if (is_hw && ly->m_padded > 0u && ly->k_padded > 0u) {
                uint64_t hw_span = (uint64_t)ly->m_padded * (uint64_t)ly->k_padded;
                if (hw_span > span) span = hw_span;
            }
        } else if (is_hw &&
                   (ly->op_type == (uint8_t)LITENPU_OP_GEMM || ly->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                   ((ly->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) == 0u ||
                    (ly->flags & LITENPU_LAYER_FLAG_SPATIAL_IM2COL) != 0u) &&
                   ly->m_padded > 0u && ly->k_padded > 0u) {
            uint64_t m_eff   = (o_r > 0ULL && o_r <= (uint64_t)ly->m_padded) ? o_r : (uint64_t)ly->m_padded;
            uint64_t k_tail  = (s1_s > (uint64_t)ly->k_padded) ? s1_s : (uint64_t)ly->k_padded;
            uint64_t hw_span = (m_eff > 0ULL) ? ((m_eff - 1ULL) * s1_s + k_tail) : 64ULL;
            if (hw_span > span) span = hw_span;
        }
        if (ly->op_type == (uint8_t)LITENPU_OP_GATHER) {
            uint64_t g_span = ((ly->reserved0 & LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u)
                ? runner_align_up_u64(o_r * 4ULL, dma_b)
                : (((ly->pads_packed > 0u) ? (uint64_t)ly->pads_packed : m_r) * s1_s);
            if (g_span > span) span = g_span;
        }
        e = runner_align_up64((uint64_t)ly->in_arena_off + span);
        if (e > *max_oc_end_io) *max_oc_end_io = e;
    }

    if (in2_oc) {
        uint64_t span = (m_r > 0ULL) ? (m_r * s2_s) : 64ULL;
        uint64_t e;
        if (ly->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL) {
            uint32_t batch = 1u, m_per_b = 0u;
            uint32_t kv_rep;
            uint64_t b_batches, b_rows_pb, in2_r, b_tail, row_b;
            bool     trans_b = ((ly->flags & LITENPU_LAYER_FLAG_TRANSPOSE_B) != 0u);
            runner_bmm_dims(ly, &batch, &m_per_b);
            kv_rep    = (ly->kernel_packed > 1u) ? (uint32_t)ly->kernel_packed : 1u;
            b_batches = ((ly->flags & LITENPU_LAYER_FLAG_BROADCAST_IN2) != 0u) ? 1ULL : (uint64_t)(batch / kv_rep);
            b_rows_pb = trans_b ? (uint64_t)ly->out_c : (uint64_t)ly->in_c;
            in2_r     = b_batches * b_rows_pb;
            b_tail    = trans_b ? (uint64_t)ly->k_padded : (uint64_t)ly->n_padded;
            row_b     = (s2_s > b_tail) ? s2_s : b_tail;
            span      = (in2_r > 0ULL) ? (in2_r * row_b) : 64ULL;
        } else if (ly->op_type == (uint8_t)LITENPU_OP_GATHER) {
            uint64_t g_span = runner_align_up_u64(o_r * 4ULL, dma_b);
            if (g_span > span) span = g_span;
        }
        e = runner_align_up64((uint64_t)ly->in2_arena_off + span);
        if (e > *max_oc_end_io) *max_oc_end_io = e;
    }

    if (out_oc) {
        uint64_t span = (o_r > 0ULL) ? (o_r * o_s) : 64ULL;
        uint64_t e;
        if ((ly->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) != 0u) {
            uint64_t tb_span = runner_align_up_u64(o_r, tm) * runner_align_up_u64((uint64_t)ly->out_c, tn);
            if (tb_span > span) span = tb_span;
            if (is_hw && ly->m_padded > 0u && ly->n_padded > 0u) {
                uint64_t hw_span = (uint64_t)ly->m_padded * (uint64_t)ly->n_padded;
                if (hw_span > span) span = hw_span;
            }
        } else if (is_hw && ly->m_padded > 0u &&
                   (ly->op_type == (uint8_t)LITENPU_OP_GEMM ||
                    ly->op_type == (uint8_t)LITENPU_OP_CONV2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_MAXPOOL2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_AVGPOOL2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_GLOBAL_MAXPOOL2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_GLOBAL_AVGPOOL2D ||
                    ly->op_type == (uint8_t)LITENPU_OP_BATCHED_MATMUL)) {
            uint64_t hw_s    = (o_s > (uint64_t)ly->n_padded) ? o_s : (uint64_t)ly->n_padded;
            uint64_t hw_span = (uint64_t)ly->m_padded * hw_s;
            if (hw_span > span) span = hw_span;
        } else if (ly->op_type == (uint8_t)LITENPU_OP_ARGMAX &&
                   runner_out_dtype(ly) == (uint8_t)LITENPU_DTYPE_INT32) {
            uint64_t i32_span = o_r * 4ULL;
            if (i32_span > span) span = i32_span;
        }
        e = runner_align_up64((uint64_t)ly->out_arena_off + span);
        if (e > *max_oc_end_io) *max_oc_end_io = e;
    }
}

int litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_runner_cfg_t eff_cfg;
    litenpu_pkg_header_t hdr;
    const uint8_t       *pkg_u8;
    uint64_t             layers_end;
    uint64_t             io_off = 0u;
    uint64_t             expected_total = 0u;
    bool                 is_multi_io;
    uint32_t             num_io_bindings = 0u;
    uint32_t             n_in = 0u;
    uint32_t             n_out = 0u;
    uint32_t             calc_crc;
    uint32_t             num_cores;
    litenpu_core_caps_t  caps;
    uint32_t             eff_core;
    bool                 use_heap;
    litenpu_runner_t    *r = NULL;
    int32_t              static_slot = -1;
    uint32_t             i;
    int                  rc;

    if (dev == NULL || pkg_blob == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;

    if (pkg_bytes < sizeof(litenpu_pkg_header_t)) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    litenpu_drv_memcpy(&hdr, pkg_blob, sizeof(hdr));
    if (hdr.magic != LITENPU_PKG_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (!litenpu_pkg_abi_supported(hdr.abi_version)) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (hdr.tile_m <= 0 || hdr.tile_n <= 0 || hdr.tile_k <= 0) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (hdr.num_layers > 65536u) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    layers_end = (uint64_t)sizeof(litenpu_pkg_header_t) +
                 ((uint64_t)hdr.num_layers * (uint64_t)sizeof(litenpu_layer_desc_t));
    if (layers_end > (uint64_t)pkg_bytes) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    /* Canonical trailer rule (`litenpu_pkg_layout64`): never silently degrade a bad trailer to 1-in/1-out. */
    {
        int lrc = litenpu_pkg_layout64(&hdr, &io_off, &num_io_bindings, &expected_total);
        if (lrc == LITENPU_PKG_LAYOUT_BOUNDS) {
            return LITENPU_ERR_BOUNDS;
        }
        if (lrc != LITENPU_PKG_LAYOUT_OK) {
            return LITENPU_ERR_PKG_TRUNCATED;
        }
        if (expected_total > (uint64_t)pkg_bytes) {
            return LITENPU_ERR_PKG_TRUNCATED;
        }
    }
    pkg_u8   = (const uint8_t *)pkg_blob;
    calc_crc = litenpu_runner_crc32(pkg_u8 + sizeof(litenpu_pkg_header_t),
                                    (size_t)expected_total - sizeof(litenpu_pkg_header_t));
    if (calc_crc != hdr.payload_crc32) {
        return LITENPU_ERR_CRC_MISMATCH;
    }

    if (cfg != NULL) {
        eff_cfg = *cfg;
    } else {
        litenpu_runner_cfg_init_default(&eff_cfg);
    }
    if (eff_cfg.timeout_ms == 0u) {
        eff_cfg.timeout_ms = (dev->default_timeout_ms != 0u)
            ? dev->default_timeout_ms
            : LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    }

    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (eff_cfg.preferred_core != LITENPU_CORE_ANY && eff_cfg.preferred_core >= num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(&caps, sizeof(caps));
    eff_core = runner_select_initial_core(dev, &hdr, num_cores, eff_cfg.preferred_core, &caps);
    if (caps.abi_version != (uint8_t)LITENPU_HW_ABI_VERSION) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    /* Geometry gate + package simd_k check (weights are packed per (simd_k, lanes_n) group). */
    if (caps.simd_k == 0u || caps.lanes_n == 0u ||
        caps.tile_k == 0u || caps.tile_n == 0u ||
        (caps.tile_k % caps.simd_k) != 0u || (caps.tile_n % caps.lanes_n) != 0u) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }
    if (LITENPU_PKG_SIMD_K(hdr.flags) != 0u &&
        LITENPU_PKG_SIMD_K(hdr.flags) != (uint32_t)caps.simd_k) {
        return LITENPU_ERR_HW_CAPS_MISMATCH;
    }

    /* Multi-IO trailer (`reserved_u8` records at `io_off`, already bounds-checked by the canonical layout). */
    {
        is_multi_io = (num_io_bindings > 0u);
        if (is_multi_io) {
            if (num_io_bindings > LITENPU_RUNNER_MAX_PKG_IO) {
                return LITENPU_ERR_PKG_TRUNCATED;
            }
            for (i = 0u; i < num_io_bindings; ++i) {
                litenpu_pkg_io_binding_t b;
                uint32_t storage_bytes = 0u;
                litenpu_drv_memcpy(&b, pkg_u8 + io_off + (i * sizeof(b)), sizeof(b));
                if (litenpu_io_binding_storage_bytes(&b, &storage_bytes) != 0) {
                    return LITENPU_ERR_BAD_ABI;
                }
                if (litenpu_io_binding_prepack_kind(&b) != (uint8_t)LITENPU_IO_PREPACK_NONE &&
                    !(b.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                      b.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)) {
                    return LITENPU_ERR_BAD_ABI;
                }
                if ((uint64_t)b.arena_offset + (uint64_t)storage_bytes > (uint64_t)hdr.arena_bytes) {
                    return LITENPU_ERR_BOUNDS;
                }
                if (b.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
                    n_in += 1u;
                } else if (b.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
                    n_out += 1u;
                } else if (b.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                    n_in  += 1u;
                    n_out += 1u;
                } else {
                    return LITENPU_ERR_BAD_ABI;
                }
            }
        } else {
            if ((uint64_t)hdr.input_offset + (uint64_t)hdr.input_bytes > (uint64_t)hdr.arena_bytes ||
                (uint64_t)hdr.output_offset + (uint64_t)hdr.output_bytes > (uint64_t)hdr.arena_bytes) {
                return LITENPU_ERR_BOUNDS;
            }
            n_in  = 1u;
            n_out = 1u;
        }
    }

    use_heap = (dev->hooks.host_alloc != NULL);
    if (!use_heap) {
        if (hdr.num_layers > LITENPU_RUNNER_STATIC_MAX_LAYERS ||
            n_in > LITENPU_RUNNER_STATIC_MAX_IO ||
            n_out > LITENPU_RUNNER_STATIC_MAX_IO) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        litenpu_drv_spin_lock(&g_runner_pool_spin);
        for (i = 0u; i < LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
            if (g_static_runner_used[i] == 0u) {
                g_static_runner_used[i] = 1u;
                static_slot = (int32_t)i;
                break;
            }
        }
        litenpu_drv_spin_unlock(&g_runner_pool_spin);
        if (static_slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        r = &g_static_runners[static_slot];
        litenpu_drv_memzero(r, sizeof(*r));
        r->static_slot = static_slot;
    } else {
        r = (litenpu_runner_t *)runner_host_alloc(dev, sizeof(litenpu_runner_t), 64u);
        if (r == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r, sizeof(*r));
        r->static_slot      = -1;
        r->owns_heap_runner = true;
    }

    r->dev            = dev;
    r->cfg            = eff_cfg;
    r->hdr            = hdr;
    r->caps           = caps;
    r->effective_core = eff_core;
    r->num_cores      = num_cores;
    r->num_layers     = hdr.num_layers;
    r->num_inputs     = n_in;
    r->num_outputs    = n_out;

    if (!use_heap) {
        r->layers        = r->static_layers;
        r->layer_kinds   = r->static_layer_kinds;
        r->layer_use_hw  = r->static_layer_use_hw;
        r->inputs        = r->static_inputs;
        r->outputs       = r->static_outputs;
        r->steps         = r->static_steps;
        r->graphs        = r->static_graphs;
        r->max_graphs    = LITENPU_RUNNER_STATIC_MAX_SEGS;
        r->reloc_buf     = r->static_relocs;
        r->reloc_cap     = LITENPU_RUNNER_STATIC_RELOC_CAP;
    } else {
        size_t nl = (hdr.num_layers > 0u) ? (size_t)hdr.num_layers : 1u;
        r->heap_layers       = runner_host_alloc(dev, nl * sizeof(litenpu_layer_desc_t), 64u);
        r->heap_layer_kinds  = runner_host_alloc(dev, nl * sizeof(uint8_t), 16u);
        r->heap_layer_use_hw = runner_host_alloc(dev, nl * sizeof(bool), 16u);
        r->heap_inputs       = runner_host_alloc(dev, ((n_in  > 0u) ? n_in  : 1u) * sizeof(litenpu_io_info_t), 16u);
        r->heap_outputs      = runner_host_alloc(dev, ((n_out > 0u) ? n_out : 1u) * sizeof(litenpu_io_info_t), 16u);
        r->heap_steps        = runner_host_alloc(dev, nl * sizeof(runner_step_t), 16u);
        r->heap_graphs       = runner_host_alloc(dev, nl * sizeof(litenpu_cmd_graph_t), 16u);
        if (r->heap_layers == NULL || r->heap_layer_kinds == NULL || r->heap_layer_use_hw == NULL ||
            r->heap_inputs == NULL || r->heap_outputs == NULL || r->heap_steps == NULL ||
            r->heap_graphs == NULL) {
            litenpu_runner_destroy(r);
            return LITENPU_ERR_NO_MEM;
        }
        r->layers       = (litenpu_layer_desc_t *)r->heap_layers;
        r->layer_kinds  = (uint8_t *)r->heap_layer_kinds;
        r->layer_use_hw = (bool *)r->heap_layer_use_hw;
        r->inputs       = (litenpu_io_info_t *)r->heap_inputs;
        r->outputs      = (litenpu_io_info_t *)r->heap_outputs;
        r->steps        = (runner_step_t *)r->heap_steps;
        r->graphs       = (litenpu_cmd_graph_t *)r->heap_graphs;
        r->max_graphs   = (uint32_t)nl;
        litenpu_drv_memzero(r->layers,       nl * sizeof(litenpu_layer_desc_t));
        litenpu_drv_memzero(r->layer_kinds,  nl * sizeof(uint8_t));
        litenpu_drv_memzero(r->layer_use_hw, nl * sizeof(bool));
        litenpu_drv_memzero(r->inputs,       ((n_in  > 0u) ? n_in  : 1u) * sizeof(litenpu_io_info_t));
        litenpu_drv_memzero(r->outputs,      ((n_out > 0u) ? n_out : 1u) * sizeof(litenpu_io_info_t));
        litenpu_drv_memzero(r->steps,        nl * sizeof(runner_step_t));
        litenpu_drv_memzero(r->graphs,       nl * sizeof(litenpu_cmd_graph_t));
    }

    /* Populate inputs[] and outputs[] */
    if (is_multi_io) {
        uint32_t in_k   = 0u;
        uint32_t out_k  = 0u;
        for (i = 0u; i < num_io_bindings; ++i) {
            litenpu_pkg_io_binding_t b;
            litenpu_io_info_t        info;
            litenpu_drv_memcpy(&b, pkg_u8 + io_off + (i * sizeof(b)), sizeof(b));
            runner_fill_io_info_from_binding(&b, &info);
            if (b.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
                r->inputs[in_k++] = info;
            } else if (b.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
                r->outputs[out_k++] = info;
            } else {
                r->inputs[in_k++]   = info;
                r->outputs[out_k++] = info;
            }
        }
    } else {
        litenpu_io_info_t *in0  = &r->inputs[0];
        litenpu_io_info_t *out0 = &r->outputs[0];
        litenpu_drv_memzero(in0,  sizeof(*in0));
        litenpu_drv_memzero(out0, sizeof(*out0));
        in0->direction        = (uint8_t)LITENPU_IO_DIR_INPUT;
        in0->dtype            = hdr.input_dtype;
        in0->zp               = hdr.input_zp;
        in0->ndim             = 1u;
        in0->arena_offset     = hdr.input_offset;
        in0->byte_size        = hdr.input_bytes;
        in0->row_stride_bytes = hdr.input_bytes;
        in0->scale            = 1.0f;
        in0->shape[0]         = hdr.input_bytes;
        litenpu_drv_memcpy(in0->name, "input", 6u);
        in0->layout           = (uint8_t)LITENPU_IO_LAYOUT_RAW;

        out0->direction        = (uint8_t)LITENPU_IO_DIR_OUTPUT;
        out0->dtype            = hdr.output_dtype;
        out0->zp               = hdr.output_zp;
        out0->ndim             = 1u;
        out0->arena_offset     = hdr.output_offset;
        out0->byte_size        = hdr.output_bytes;
        out0->row_stride_bytes = hdr.output_bytes;
        out0->scale            = 1.0f;
        out0->shape[0]         = hdr.output_bytes;
        litenpu_drv_memcpy(out0->name, "output", 7u);
        out0->layout           = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    }

    /* Copy layer descriptors and evaluate per-layer HW feasibility */
    {
        bool     tile_match = ((int32_t)caps.tile_m == hdr.tile_m) &&
                              ((int32_t)caps.tile_n == hdr.tile_n) &&
                              ((int32_t)caps.tile_k == hdr.tile_k);
        uint64_t req_oc_b   = (uint64_t)LITENPU_PKG_REQUIRED_ONCHIP_KB(hdr.flags) * 1024ULL;
        bool     any_onchip = (req_oc_b > 0ULL);
        bool     cpu_touches_onchip = false;
        uint64_t max_oc_end = req_oc_b;
        uint32_t est_descs  = 0u;

        if (hdr.num_layers > 0u) {
            litenpu_drv_memcpy(r->layers, pkg_u8 + sizeof(litenpu_pkg_header_t),
                               (size_t)hdr.num_layers * sizeof(litenpu_layer_desc_t));
        }

        if (eff_cfg.fallback_policy == LITENPU_FALLBACK_DISABLED && !tile_match) {
            litenpu_runner_destroy(r);
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }
        if (eff_cfg.fallback_policy == LITENPU_FALLBACK_DISABLED &&
            req_oc_b > caps.onchip_bytes) {
            litenpu_runner_destroy(r);
            return LITENPU_ERR_HW_CAPS_MISMATCH;
        }

        for (i = 0u; i < hdr.num_layers; ++i) {
            const litenpu_layer_desc_t *ly = &r->layers[i];
            bool in_oc  = runner_layer_in_onchip(ly);
            bool in2_oc = runner_layer_in2_onchip(ly);
            bool out_oc = runner_layer_out_onchip(ly);
            bool is_noop;
            bool can_hw;

            is_noop = runner_is_noop_alias(ly);
            if (is_noop) {
                rc = runner_validate_layer_bounds(&hdr, &caps, req_oc_b, false, ly);
                if (rc != LITENPU_OK) {
                    litenpu_runner_destroy(r);
                    return rc;
                }
                runner_accum_onchip_bounds(&caps, ly, false, &any_onchip, &max_oc_end);
                r->layer_use_hw[i] = false;
                r->layer_kinds[i]  = (uint8_t)RUNNER_LAYER_NOOP;
                continue;
            }

            if (eff_cfg.fallback_policy == LITENPU_FALLBACK_FORCE_CPU) {
                can_hw = false;
            } else {
                can_hw = tile_match && runner_can_accel_layer_with_caps(&caps, ly);
                if (!can_hw && eff_cfg.fallback_policy == LITENPU_FALLBACK_DISABLED) {
                    litenpu_runner_destroy(r);
                    return LITENPU_ERR_HW_CAPS_MISMATCH;
                }
            }

            rc = runner_validate_layer_bounds(&hdr, &caps, req_oc_b, can_hw, ly);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }

            runner_accum_onchip_bounds(&caps, ly, can_hw, &any_onchip, &max_oc_end);

            runner_accum_layer_ops(&caps, ly, &r->logical_ops, &r->padded_ops);

            r->layer_use_hw[i] = can_hw;
            if (can_hw) {
                bool pre_cpu  = ((ly->op_type == (uint8_t)LITENPU_OP_GEMM ||
                                  ly->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                                 (ly->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u);
                bool post_cpu = runner_layer_needs_compact(&caps, ly);
                if ((pre_cpu && in_oc) || (post_cpu && out_oc)) {
                    cpu_touches_onchip = true;
                }
                r->layer_kinds[i] = (pre_cpu || post_cpu)
                    ? (uint8_t)RUNNER_LAYER_HYBRID_HW
                    : (uint8_t)RUNNER_LAYER_PURE_HW;
                r->hw_layers += 1u;
                est_descs    += runner_estimate_layer_descs(&caps, ly);
            } else {
                if (in_oc || out_oc || (runner_layer_uses_in2(ly) && in2_oc)) {
                    cpu_touches_onchip = true;
                }
                r->layer_kinds[i]       = (uint8_t)RUNNER_LAYER_CPU;
                r->cpu_fallback_layers += 1u;
            }
        }

        r->req_onchip_bytes = max_oc_end;
        if (any_onchip && max_oc_end > 0ULL) {
            bool hw_oc_possible = (eff_cfg.fallback_policy != LITENPU_FALLBACK_FORCE_CPU) &&
                                  !cpu_touches_onchip &&
                                  (caps.onchip_bytes >= max_oc_end);
            if (hw_oc_possible) {
                rc = litenpu_onchip_alloc(dev, eff_core, max_oc_end, &r->onchip_bo);
                if (rc == LITENPU_OK) {
                    r->use_hw_onchip = true;
                    /* Pin submission core when using per-core on-chip BRAM */
                    if (r->num_cores > 1u && r->cfg.preferred_core == LITENPU_CORE_ANY) {
                        r->cfg.preferred_core = eff_core;
                    }
                } else if (eff_cfg.fallback_policy == LITENPU_FALLBACK_DISABLED) {
                    litenpu_runner_destroy(r);
                    return rc;
                }
            }
            if (!r->use_hw_onchip) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, max_oc_end, &r->onchip_fallback_bo);
                if (rc != LITENPU_OK) {
                    litenpu_runner_destroy(r);
                    return rc;
                }
                r->onchip_fallback_slots[0] = r->onchip_fallback_bo;
            }
        }

        /* Allocate device-resident weights, epilogue & arena BOs */
        if (hdr.weights_bytes > 0u) {
            uint64_t w_alloc = runner_align_up64((uint64_t)hdr.weights_bytes);
            rc = litenpu_bo_alloc(dev, LITENPU_BO_WEIGHTS, w_alloc, &r->weights_bo);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }
            litenpu_drv_memcpy(litenpu_bo_host_ptr(r->weights_bo),
                               pkg_u8 + hdr.weights_offset,
                               (size_t)hdr.weights_bytes);
            rc = runner_sync_bo_if_host(dev, r->weights_bo, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }
        }
        if (hdr.epilogue_bytes > 0u) {
            uint64_t epi_tail = (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES *
                                ((caps.tile_n > 0u) ? (uint64_t)caps.tile_n : 16ULL);
            uint64_t e_alloc  = runner_align_up64((uint64_t)hdr.epilogue_bytes + epi_tail);
            rc = litenpu_bo_alloc(dev, LITENPU_BO_LUT, e_alloc, &r->epilogue_bo);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }
            litenpu_drv_memzero(litenpu_bo_host_ptr(r->epilogue_bo), (size_t)e_alloc);
            litenpu_drv_memcpy(litenpu_bo_host_ptr(r->epilogue_bo),
                               pkg_u8 + hdr.epilogue_offset,
                               (size_t)hdr.epilogue_bytes);
            rc = runner_sync_bo_if_host(dev, r->epilogue_bo, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }
        }

        {
            uint64_t a_alloc = (hdr.arena_bytes > 0u) ? runner_align_up64((uint64_t)hdr.arena_bytes) : 64ULL;
            bool imported = false;
            if (eff_cfg.static_arena_buf != NULL &&
                (uint64_t)eff_cfg.static_arena_bytes >= a_alloc &&
                runner_is_baremetal_dev(dev) &&
                (((uintptr_t)eff_cfg.static_arena_buf & ((uintptr_t)LITENPU_ALIGN_BYTES - 1u)) == 0u) &&
                (uint64_t)(uintptr_t)eff_cfg.static_arena_buf >= caps.dma_phys_offset) {
                litenpu_dev_addr_t dev_addr = (litenpu_dev_addr_t)(uintptr_t)eff_cfg.static_arena_buf - caps.dma_phys_offset;
                rc = litenpu_bo_import_external(dev, LITENPU_BO_ARENA, dev_addr,
                                                eff_cfg.static_arena_buf, a_alloc, &r->arena_bo);
                if (rc == LITENPU_OK) {
                    imported = true;
                }
            }
            if (!imported) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, a_alloc, &r->arena_bo);
                if (rc != LITENPU_OK) {
                    litenpu_runner_destroy(r);
                    return rc;
                }
            }
            r->arena_slots[0]  = r->arena_bo;
            r->num_arena_slots = 1u;
            if (!imported) {
                uint32_t want_slots = (num_cores > 2u) ? ((num_cores <= 4u) ? num_cores : 4u) : 2u;
                uint32_t slot_k;
                if (want_slots > LITENPU_RUNNER_MAX_ARENA_SLOTS) {
                    want_slots = LITENPU_RUNNER_MAX_ARENA_SLOTS;
                }
                for (slot_k = 1u; slot_k < want_slots; ++slot_k) {
                    litenpu_bo_t *extra_bo = NULL;
                    litenpu_bo_t *extra_oc = NULL;
                    if (litenpu_bo_alloc(dev, LITENPU_BO_ARENA, a_alloc, &extra_bo) != LITENPU_OK ||
                        extra_bo == NULL) {
                        break;
                    }
                    if (!r->use_hw_onchip && r->onchip_fallback_bo != NULL) {
                        if (litenpu_bo_alloc(dev, LITENPU_BO_AUX_KV, max_oc_end, &extra_oc) != LITENPU_OK ||
                            extra_oc == NULL) {
                            (void)litenpu_bo_free(dev, extra_bo);
                            break;
                        }
                        r->onchip_fallback_slots[r->num_arena_slots] = extra_oc;
                    }
                    r->arena_slots[r->num_arena_slots++] = extra_bo;
                }
            }
            if (n_out > 1u) {
                uint32_t slot_k;
                for (slot_k = 0u; slot_k < LITENPU_RUNNER_MAX_ARENA_SLOTS; ++slot_k) {
                    if (n_out <= LITENPU_RUNNER_STATIC_MAX_IO) {
                        r->async_slot_outs[slot_k] = r->static_async_slot_outs[slot_k];
                    } else if (use_heap) {
                        r->async_slot_outs[slot_k] = (litenpu_runner_out_t *)runner_host_alloc(
                            dev, (size_t)n_out * sizeof(litenpu_runner_out_t), 16u);
                        if (r->async_slot_outs[slot_k] == NULL) {
                            litenpu_runner_destroy(r);
                            return LITENPU_ERR_NO_MEM;
                        }
                    }
                }
            }
        }

        /* Configure descriptor & reloc buffers: baked graphs and streaming scratch are disjoint. */
        if (use_heap) {
            uint32_t want_reloc = (hdr.num_layers > 0u) ? (hdr.num_layers * 2u + 16u) : 16u;
            uint32_t stream_cap = LITENPU_RUNNER_HEAP_STREAM_DESC_CAP;
            uint32_t want_descs = (est_descs + 64u > 256u) ? (est_descs + 64u) : 256u;
            r->heap_relocs       = runner_host_alloc(dev, (size_t)want_reloc * sizeof(litenpu_graph_reloc_t), 16u);
            r->heap_stream_descs = runner_host_alloc(dev, (size_t)stream_cap * sizeof(litenpu_hw_tile_desc_t), 64u);
            if (r->heap_relocs == NULL || r->heap_stream_descs == NULL) {
                litenpu_runner_destroy(r);
                return LITENPU_ERR_NO_MEM;
            }
            r->reloc_buf        = (litenpu_graph_reloc_t *)r->heap_relocs;
            r->reloc_cap        = want_reloc;
            r->stream_desc_buf  = (litenpu_hw_tile_desc_t *)r->heap_stream_descs;
            r->stream_desc_cap  = stream_cap;
            if (eff_cfg.static_desc_buf != NULL && eff_cfg.static_desc_cap > 0u) {
                r->desc_buf = eff_cfg.static_desc_buf;
                r->desc_cap = eff_cfg.static_desc_cap;
            } else if (eff_cfg.enable_hw_baking) {
                r->heap_descs = runner_host_alloc(dev, (size_t)want_descs * sizeof(litenpu_hw_tile_desc_t), 64u);
                if (r->heap_descs == NULL) {
                    litenpu_runner_destroy(r);
                    return LITENPU_ERR_NO_MEM;
                }
                r->desc_buf = (litenpu_hw_tile_desc_t *)r->heap_descs;
                r->desc_cap = want_descs;
            } else {
                r->desc_buf = NULL;
                r->desc_cap = 0u;
            }
        } else {
            if (eff_cfg.static_desc_buf != NULL && eff_cfg.static_desc_cap > 0u) {
                r->desc_buf = eff_cfg.static_desc_buf;
                r->desc_cap = eff_cfg.static_desc_cap;
            } else if (eff_cfg.enable_hw_baking) {
                bool claimed = false;
                litenpu_drv_spin_lock(&g_runner_pool_spin);
                if (!g_static_descs_in_use) {
                    g_static_descs_in_use = true;
                    claimed = true;
                }
                litenpu_drv_spin_unlock(&g_runner_pool_spin);
                if (claimed) {
                    r->owns_static_descs = true;
                    r->desc_buf = g_static_runner_descs;
                    r->desc_cap = LITENPU_RUNNER_STATIC_DESC_CAP;
                } else {
                    r->desc_buf = NULL;
                    r->desc_cap = 0u;
                }
            } else {
                r->desc_buf = NULL;
                r->desc_cap = 0u;
            }
            r->stream_desc_buf = r->static_stream_descs;
            r->stream_desc_cap = LITENPU_RUNNER_STATIC_STREAM_CAP;
        }
    }

    /* Identify 1-IO direct zero-copy BO eligibility */
    {
        uint32_t first_idx = hdr.num_layers;
        uint32_t last_idx  = hdr.num_layers;
        for (i = 0u; i < hdr.num_layers; ++i) {
            if (r->layer_kinds[i] != (uint8_t)RUNNER_LAYER_NOOP) {
                if (first_idx == hdr.num_layers) {
                    first_idx = i;
                }
                last_idx = i;
            }
        }
        if (first_idx < hdr.num_layers) {
            r->can_direct_in   = runner_compute_direct_in_eligible(r, first_idx);
            r->direct_in_layer = first_idx;
        }
        if (last_idx < hdr.num_layers && (!r->can_direct_in || first_idx != last_idx ||
            r->inputs[0].arena_offset != r->outputs[0].arena_offset)) {
            r->can_direct_out   = runner_compute_direct_out_eligible(r, last_idx);
            r->direct_out_layer = last_idx;
        }
    }

    /* Partition execution plan into coalesced HW segments, hybrid layers & CPU layers */
    {
        uint32_t desc_used  = 0u;
        uint32_t reloc_used = 0u;
        uint32_t scan       = 0u;

        while (scan < hdr.num_layers) {
            uint8_t kind = r->layer_kinds[scan];
            if (kind == (uint8_t)RUNNER_LAYER_NOOP) {
                scan += 1u;
                continue;
            }
            if (kind == (uint8_t)RUNNER_LAYER_PURE_HW) {
                uint32_t seg_start = scan;
                uint32_t seg_end   = scan;
                bool     baked_ok  = false;

                while (scan < hdr.num_layers &&
                       (r->layer_kinds[scan] == (uint8_t)RUNNER_LAYER_PURE_HW ||
                        r->layer_kinds[scan] == (uint8_t)RUNNER_LAYER_NOOP)) {
                    if (r->layer_kinds[scan] == (uint8_t)RUNNER_LAYER_PURE_HW) {
                        seg_end = scan;
                    }
                    scan += 1u;
                }

                if (r->cfg.enable_hw_baking &&
                    r->num_graphs < r->max_graphs &&
                    desc_used < r->desc_cap) {
                    litenpu_cmd_graph_t  *g = &r->graphs[r->num_graphs];
                    litenpu_cmd_builder_t b;
                    uint32_t              rem_d = r->desc_cap - desc_used;
                    uint32_t              rem_r = (r->reloc_cap > reloc_used) ? (r->reloc_cap - reloc_used) : 0u;
                    litenpu_graph_reloc_t *rbuf = (rem_r > 0u) ? &r->reloc_buf[reloc_used] : NULL;
                    uint32_t              k;
                    int                   brc;

                    brc = litenpu_cmd_graph_init(g, &r->desc_buf[desc_used], rem_d, rbuf, rem_r);
                    if (brc == LITENPU_OK) {
                        brc = litenpu_cmd_builder_init_graph(&b, &r->caps, g);
                    }
                    for (k = seg_start; k <= seg_end && brc == LITENPU_OK; ++k) {
                        if (r->layer_kinds[k] == (uint8_t)RUNNER_LAYER_PURE_HW) {
                            brc = runner_emit_hw_layer(&b, r, k, &r->layers[k]);
                        }
                    }
                    if (brc == LITENPU_OK) {
                        brc = litenpu_cmd_graph_finalize(g, true);
                    }
                    if (brc == LITENPU_OK) {
                        runner_step_t *st = &r->steps[r->num_steps++];
                        st->kind        = (uint8_t)RUNNER_STEP_HW_BAKED_SEG;
                        st->start_layer = seg_start;
                        st->end_layer   = seg_end;
                        st->graph_idx   = r->num_graphs;
                        desc_used      += g->num_descs;
                        reloc_used     += g->num_relocs;
                        r->num_graphs  += 1u;
                        baked_ok        = true;
                    } else if (brc != LITENPU_ERR_NO_MEM) {
                        litenpu_runner_destroy(r);
                        return brc;
                    } else {
                        litenpu_cmd_graph_reset(g);
                    }
                }

                if (!baked_ok) {
                    runner_step_t *st = &r->steps[r->num_steps++];
                    st->kind        = (uint8_t)RUNNER_STEP_HW_STREAM_SEG;
                    st->start_layer = seg_start;
                    st->end_layer   = seg_end;
                    st->graph_idx   = 0u;
                }
            } else if (kind == (uint8_t)RUNNER_LAYER_HYBRID_HW) {
                runner_step_t *st = &r->steps[r->num_steps++];
                st->kind        = (uint8_t)RUNNER_STEP_HYBRID_LAYER;
                st->start_layer = scan;
                st->end_layer   = scan;
                st->graph_idx   = 0u;
                scan += 1u;
            } else {
                runner_step_t *st = &r->steps[r->num_steps++];
                st->kind        = (uint8_t)RUNNER_STEP_CPU_LAYER;
                st->start_layer = scan;
                st->end_layer   = scan;
                st->graph_idx   = 0u;
                scan += 1u;
            }
        }
    }

    *runner_out = r;
    return LITENPU_OK;
}

/* Introspection APIs --------------------------------------------------------------------------- */

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_inputs : 0u;
}

uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_outputs : 0u;
}

int litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_inputs) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = runner->inputs[idx];
    return LITENPU_OK;
}

int litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_outputs) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = runner->outputs[idx];
    return LITENPU_OK;
}

int litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out)
{
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_layers_out != NULL) {
        *num_layers_out = runner->hdr.num_layers;
    }
    if (hw_layers_out != NULL) {
        *hw_layers_out = runner->hw_layers;
    }
    if (cpu_layers_out != NULL) {
        *cpu_layers_out = runner->cpu_fallback_layers;
    }
    if (arena_bytes_out != NULL) {
        *arena_bytes_out = runner->hdr.arena_bytes;
    }
    return LITENPU_OK;
}

/* Layer Execution Helpers (CPU, Hybrid, Streaming HW) ------------------------------------------ */

static int runner_exec_cpu_layer(
    litenpu_runner_t *runner,
    uint32_t          layer_idx)
{
    const litenpu_layer_desc_t *ly       = &runner->layers[layer_idx];
    const void                 *in1_ptr  = runner_arena_host_ptr(runner, ly->in_arena_off, runner_layer_in_onchip(ly));
    const void                 *in2_ptr  = runner_layer_uses_in2(ly)
        ? runner_arena_host_ptr(runner, ly->in2_arena_off, runner_layer_in2_onchip(ly))
        : NULL;
    void                       *out_ptr  = runner_arena_host_ptr(runner, ly->out_arena_off, runner_layer_out_onchip(ly));
    const void                 *w_blob   = (runner->weights_bo  != NULL) ? litenpu_bo_host_ptr(runner->weights_bo)  : NULL;
    const void                 *e_blob   = (runner->epilogue_bo != NULL) ? litenpu_bo_host_ptr(runner->epilogue_bo) : NULL;
    const void                 *arena_b  = litenpu_bo_host_ptr(runner->arena_bo);
    uint32_t                    dma_b    = (runner->caps.dma_bytes > 0u) ? (uint32_t)runner->caps.dma_bytes : 16u;

    return litenpu_cpu_exec_pkg_layer(
        ly, in1_ptr, in2_ptr, out_ptr, w_blob, e_blob, arena_b,
        (uint32_t)(uint8_t)runner->hdr.tile_m,
        (uint32_t)(uint8_t)runner->hdr.tile_n,
        (uint32_t)(uint8_t)runner->hdr.tile_k,
        (uint32_t)runner->caps.simd_k,
        (uint32_t)runner->caps.lanes_n,
        dma_b,
        NULL
    );
}

static int runner_submit_and_wait_stream(
    litenpu_runner_t              *runner,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    uint32_t                       start_layer,
    uint32_t                       end_layer,
    uint64_t                      *hw_cyc_acc,
    uint64_t                      *stl_cyc_acc)
{
    runner_stream_ctx_t   sc;
    litenpu_cmd_builder_t b;
    uint32_t              k;
    int                   rc;

    sc.dev        = runner->dev;
    sc.bindings   = bindings;
    sc.opts       = opts;
    sc.timeout_ms = runner->cfg.timeout_ms;
    sc.first_err  = LITENPU_OK;
    sc.hw_cyc     = 0ULL;
    sc.stl_cyc    = 0ULL;

    rc = litenpu_cmd_builder_init_stream(&b, &runner->caps,
                                         runner->stream_desc_buf, runner->stream_desc_cap,
                                         runner_stream_flush_cb, &sc);
    if (rc != LITENPU_OK) {
        return rc;
    }

    for (k = start_layer; k <= end_layer; ++k) {
        if (runner->layer_kinds[k] == (uint8_t)RUNNER_LAYER_PURE_HW) {
            rc = runner_emit_hw_layer(&b, runner, k, &runner->layers[k]);
            if (rc != LITENPU_OK) {
                return (sc.first_err != LITENPU_OK) ? sc.first_err : rc;
            }
        }
    }
    rc = litenpu_cmd_builder_flush(&b);
    if (rc != LITENPU_OK) {
        return (sc.first_err != LITENPU_OK) ? sc.first_err : rc;
    }
    if (hw_cyc_acc != NULL) {
        *hw_cyc_acc += sc.hw_cyc;
    }
    if (stl_cyc_acc != NULL) {
        *stl_cyc_acc += sc.stl_cyc;
    }
    return LITENPU_OK;
}

static void runner_memmove(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;

    if (d == s || n == 0u) {
        return;
    }
    if (d < s) {
        for (i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        for (i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
    }
}

static int runner_exec_hybrid_layer(
    litenpu_runner_t              *runner,
    uint32_t                       layer_idx,
    const litenpu_binding_table_t *bindings,
    const litenpu_submit_opts_t   *opts,
    bool                          *cpu_dirty,
    bool                          *hw_dirty,
    uint64_t                      *hw_cyc_acc,
    uint64_t                      *stl_cyc_acc)
{
    const litenpu_layer_desc_t *ly        = &runner->layers[layer_idx];
    const litenpu_core_caps_t  *caps      = &runner->caps;
    bool                        im2col_nd = ((ly->op_type == (uint8_t)LITENPU_OP_GEMM ||
                                              ly->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
                                             (ly->flags & LITENPU_LAYER_FLAG_IM2COL_NEEDED) != 0u);
    bool                        needs_cmp = runner_layer_needs_compact(caps, ly);
    uint16_t                    aux_u16   = runner_aux_u16(ly);
    uint32_t                    groups    = (ly->op_type == (uint8_t)LITENPU_OP_CONV2D && aux_u16 > 1u)
                                            ? (uint32_t)aux_u16 : 1u;
    uint32_t                    c_out_g   = (uint32_t)ly->out_c / groups;
    uint32_t                    n_pad_g   = (uint32_t)ly->n_padded / groups;
    int                         rc;

    if (im2col_nd) {
        uint32_t m_log      = (uint32_t)ly->out_h * (uint32_t)ly->out_w;
        uint32_t s1_str     = runner_src1_stride(caps, ly);
        uint32_t hw_out_str = ((ly->flags & LITENPU_LAYER_FLAG_PAD64_OUT) != 0u)
                              ? runner_dst_stride(caps, ly) : (uint32_t)ly->n_padded;
        uint8_t  k_pad_b    = (((ly->flags & (LITENPU_LAYER_FLAG_ASYM_WEIGHT_ZP |
                                              LITENPU_LAYER_FLAG_GROUP_QUANT)) != 0u) ||
                               (ly->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8))
                              ? (uint8_t)ly->in_zp : 0u;
        const void *raw_src;
        void       *im_dst;
        uint32_t    g;

        if (m_log == 0u || m_log > ly->m_padded) {
            m_log = (uint32_t)ly->m_padded;
        }
        rc = runner_flush_hw_dirty(runner, hw_dirty);
        if (rc != LITENPU_OK) {
            return rc;
        }
        raw_src = runner_arena_host_ptr(runner, ly->in_arena_off, runner_layer_in_onchip(ly));
        im_dst  = runner_arena_host_ptr(runner, ly->in2_arena_off, false);

        for (g = 0u; g < groups; ++g) {
            runner_stream_ctx_t   sc;
            litenpu_cmd_builder_t b;

            rc = (ly->op_type == (uint8_t)LITENPU_OP_CONV2D)
                ? litenpu_cpu_im2col_nhwc(ly, raw_src, s1_str, g, groups, im_dst)
                : litenpu_cpu_pad_2d(m_log, ly->in_c, s1_str,
                                     ly->m_padded, ly->k_padded, k_pad_b, raw_src, im_dst);
            if (rc != LITENPU_OK) {
                return rc;
            }
            *cpu_dirty = true;
            rc = runner_flush_cpu_dirty(runner, cpu_dirty);
            if (rc != LITENPU_OK) {
                return rc;
            }

            sc.dev        = runner->dev;
            sc.bindings   = bindings;
            sc.opts       = opts;
            sc.timeout_ms = runner->cfg.timeout_ms;
            sc.first_err  = LITENPU_OK;
            sc.hw_cyc     = 0ULL;
            sc.stl_cyc    = 0ULL;
            rc = litenpu_cmd_builder_init_stream(&b, caps,
                                                 runner->stream_desc_buf, runner->stream_desc_cap,
                                                 runner_stream_flush_cb, &sc);
            if (rc != LITENPU_OK) {
                return rc;
            }

            if (groups == 1u && (ly->flags & LITENPU_LAYER_FLAG_TILE_BLOCKED_OUT) == 0u) {
                rc = runner_emit_hw_layer(&b, runner, layer_idx, ly);
            } else {
                uint32_t          tn          = (caps->tile_n > 0u) ? (uint32_t)caps->tile_n : 16u;
                uint64_t          w_grp_bytes = (uint64_t)(n_pad_g / tn) * runner_gemm_ntile_weight_bytes(caps, ly, ly->k_padded);
                bool              per_ch      = ((ly->flags & LITENPU_LAYER_FLAG_PER_CHANNEL_REQ) != 0u);
                bool              fused_l     = ((ly->flags & LITENPU_LAYER_FLAG_FUSED_LUT) != 0u);
                litenpu_ptr_ref_t act_r       = runner_arena_ptr_ref(runner, ly->in2_arena_off, false);
                litenpu_ptr_ref_t w_r         = litenpu_ptr_bo(runner->weights_bo,
                                                               (uint64_t)ly->weight_pkg_off + ((uint64_t)g * w_grp_bytes));
                litenpu_ptr_ref_t epi_r       = litenpu_ptr_bo(runner->epilogue_bo,
                                                               (uint64_t)ly->epilogue_pkg_off +
                                                               (per_ch ? ((uint64_t)g * n_pad_g * LITENPU_CHANNEL_EPILOGUE_BYTES) : 0ULL));
                litenpu_ptr_ref_t out_r       = runner_resolve_layer_out_ref(runner, layer_idx, ly);
                litenpu_ptr_ref_t lut_r       = litenpu_ptr_null();

                out_r.byte_offset += (uint64_t)g * (uint64_t)n_pad_g;
                if (fused_l) {
                    uint64_t epi_rec_b = per_ch
                        ? ((uint64_t)ly->n_padded * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES)
                        : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                    lut_r = litenpu_ptr_bo(runner->epilogue_bo,
                                           (uint64_t)ly->epilogue_pkg_off + runner_align_up64(epi_rec_b));
                }
                rc = runner_emit_gemm_group_raw(&b, runner, ly, act_r, ly->k_padded,
                                                w_r, epi_r, lut_r, out_r, hw_out_str, n_pad_g);
            }
            if (rc == LITENPU_OK) {
                rc = litenpu_cmd_builder_flush(&b);
            }
            if (rc != LITENPU_OK) {
                return (sc.first_err != LITENPU_OK) ? sc.first_err : rc;
            }
            if (hw_cyc_acc != NULL) {
                *hw_cyc_acc += sc.hw_cyc;
            }
            if (stl_cyc_acc != NULL) {
                *stl_cyc_acc += sc.stl_cyc;
            }
            *hw_dirty = true;
        }
    } else {
        runner_stream_ctx_t   sc;
        litenpu_cmd_builder_t b;

        rc = runner_flush_cpu_dirty(runner, cpu_dirty);
        if (rc != LITENPU_OK) {
            return rc;
        }
        sc.dev        = runner->dev;
        sc.bindings   = bindings;
        sc.opts       = opts;
        sc.timeout_ms = runner->cfg.timeout_ms;
        sc.first_err  = LITENPU_OK;
        sc.hw_cyc     = 0ULL;
        sc.stl_cyc    = 0ULL;
        rc = litenpu_cmd_builder_init_stream(&b, caps,
                                             runner->stream_desc_buf, runner->stream_desc_cap,
                                             runner_stream_flush_cb, &sc);
        if (rc == LITENPU_OK) {
            rc = runner_emit_hw_layer(&b, runner, layer_idx, ly);
        }
        if (rc == LITENPU_OK) {
            rc = litenpu_cmd_builder_flush(&b);
        }
        if (rc != LITENPU_OK) {
            return (sc.first_err != LITENPU_OK) ? sc.first_err : rc;
        }
        if (hw_cyc_acc != NULL) {
            *hw_cyc_acc += sc.hw_cyc;
        }
        if (stl_cyc_acc != NULL) {
            *stl_cyc_acc += sc.stl_cyc;
        }
        *hw_dirty = true;
    }

    if (needs_cmp) {
        uint32_t out_rows = (uint32_t)runner_total_out_rows(ly);
        uint32_t dst_str  = runner_dst_stride(caps, ly);
        uint8_t *obuf;

        rc = runner_flush_hw_dirty(runner, hw_dirty);
        if (rc != LITENPU_OK) {
            return rc;
        }
        obuf = runner_arena_host_ptr(runner, ly->out_arena_off, runner_layer_out_onchip(ly));
        if ((ly->op_type == (uint8_t)LITENPU_OP_GEMM || ly->op_type == (uint8_t)LITENPU_OP_CONV2D) &&
            groups > 1u && n_pad_g > c_out_g) {
            uint32_t m;
            for (m = 0u; m < out_rows; ++m) {
                uint32_t g;
                for (g = 0u; g < groups; ++g) {
                    uint8_t       *d_p = obuf + ((size_t)m * dst_str) + ((size_t)g * c_out_g);
                    const uint8_t *s_p = obuf + ((size_t)m * ly->n_padded) + ((size_t)g * n_pad_g);
                    if (d_p != s_p) {
                        runner_memmove(d_p, s_p, (size_t)c_out_g);
                    }
                }
            }
        } else {
            litenpu_cpu_compact_rows_inplace(obuf, out_rows, ly->out_c, runner_hw_out_stride(caps, ly));
        }
        *cpu_dirty = true;
    }

    return LITENPU_OK;
}

/* Multi-IO & Single-IO Graph Execution Entrypoints --------------------------------------------- */

static int runner_validate_io(
    const litenpu_runner_t    *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    const litenpu_runner_out_t *outputs,
    uint32_t                   num_outputs)
{
    uint32_t i;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_inputs != runner->num_inputs || num_outputs != runner->num_outputs) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((num_inputs > 0u && inputs == NULL) || (num_outputs > 0u && outputs == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    for (i = 0u; i < num_inputs; ++i) {
        uint32_t logical_b = runner->inputs[i].byte_size;
        uint32_t storage_b = logical_b;
        bool     prepack   = litenpu_io_requires_prepack(&runner->inputs[i]);
        if (litenpu_io_storage_bytes(&runner->inputs[i], &storage_b) != 0) {
            return LITENPU_ERR_BAD_ABI;
        }
        if (inputs[i].byte_size != logical_b &&
            !(prepack && inputs[i].byte_size == storage_b)) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (inputs[i].bo_opt != NULL) {
            if ((inputs[i].bo_opt->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            if (inputs[i].bo_opt->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (inputs[i].bo_opt->size_bytes < (uint64_t)inputs[i].byte_size) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (inputs[i].data == NULL && logical_b > 0u &&
                   runner->inputs[i].direction != (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return LITENPU_ERR_NULL_PTR;
        }
    }

    for (i = 0u; i < num_outputs; ++i) {
        if (outputs[i].byte_size < runner->outputs[i].byte_size) {
            return LITENPU_ERR_BOUNDS;
        }
        if (outputs[i].bo_opt != NULL) {
            if ((outputs[i].bo_opt->dev_addr & ((uint64_t)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) {
                return LITENPU_ERR_ALIGNMENT;
            }
            if (outputs[i].bo_opt->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
                return LITENPU_ERR_INVALID_ARG;
            }
            if (outputs[i].bo_opt->size_bytes < (uint64_t)runner->outputs[i].byte_size) {
                return LITENPU_ERR_BOUNDS;
            }
        } else if (outputs[i].data == NULL && runner->outputs[i].byte_size > 0u &&
                   runner->outputs[i].direction != (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            return LITENPU_ERR_NULL_PTR;
        }
    }

    return LITENPU_OK;
}

static int runner_prepare_bindings_and_inputs(
    litenpu_runner_t          *runner,
    litenpu_bo_t              *slot_arena_bo,
    litenpu_bo_t              *slot_onchip_bo,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    const litenpu_runner_out_t *outputs,
    uint32_t                   flags,
    litenpu_binding_table_t   *bindings,
    bool                      *cpu_dirty_out,
    bool                      *direct_out_used_bo_out)
{
    litenpu_device_t *dev = runner->dev;
    litenpu_bo_t *eff_oc  = (slot_onchip_bo != NULL) ? slot_onchip_bo : runner->onchip_fallback_bo;
    bool skip_io_sync     = ((flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u);
    bool cpu_dirty        = false;
    bool direct_out_bo    = false;
    uint32_t i;
    int rc;

    litenpu_binding_init(bindings);
    if (runner->weights_bo != NULL) {
        (void)litenpu_binding_set_bo(bindings, (uint8_t)LITENPU_SPACE_WEIGHTS, runner->weights_bo);
    }
    if (runner->epilogue_bo != NULL) {
        (void)litenpu_binding_set_bo(bindings, (uint8_t)LITENPU_SPACE_LUT, runner->epilogue_bo);
    }
    if (slot_arena_bo != NULL) {
        (void)litenpu_binding_set_bo(bindings, (uint8_t)LITENPU_SPACE_ARENA, slot_arena_bo);
    }
    if (eff_oc != NULL) {
        (void)litenpu_binding_set_bo(bindings, (uint8_t)LITENPU_SPACE_AUX_KV, eff_oc);
    }

    {
        uint32_t first_storage_b = runner->inputs[0].byte_size;
        bool     first_prepacked = false;
        if (runner->can_direct_in && runner->num_inputs > 0u) {
            if (litenpu_io_storage_bytes(&runner->inputs[0], &first_storage_b) == 0 &&
                litenpu_io_requires_prepack(&runner->inputs[0]) &&
                inputs[0].byte_size == first_storage_b) {
                first_prepacked = true;
            }
        }
        if (runner->can_direct_in && inputs[0].bo_opt != NULL &&
            (!litenpu_io_requires_prepack(&runner->inputs[0]) || first_prepacked)) {
            if (!skip_io_sync) {
                rc = runner_sync_bo_if_host(dev, inputs[0].bo_opt, LITENPU_SYNC_TO_DEV);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
            (void)litenpu_binding_set_addr(bindings, (uint8_t)LITENPU_SPACE_INPUT, inputs[0].bo_opt->dev_addr);
        } else {
            if (runner->can_direct_in) {
                (void)litenpu_binding_set_addr(bindings, (uint8_t)LITENPU_SPACE_INPUT,
                                               slot_arena_bo->dev_addr + (uint64_t)runner->inputs[0].arena_offset);
            }
            for (i = 0u; i < num_inputs; ++i) {
                uint8_t *arena_dst;
                uint32_t storage_b = runner->inputs[i].byte_size;
                bool     prepack   = litenpu_io_requires_prepack(&runner->inputs[i]);
                bool     prepacked_input = false;
                if (litenpu_io_storage_bytes(&runner->inputs[i], &storage_b) != 0) {
                    return LITENPU_ERR_BAD_ABI;
                }
                if (prepack && inputs[i].byte_size == storage_b) {
                    prepacked_input = true;
                }
                if (runner->inputs[i].byte_size == 0u) {
                    continue;
                }
                arena_dst = (uint8_t *)litenpu_bo_host_ptr(slot_arena_bo) + runner->inputs[i].arena_offset;
                if (inputs[i].bo_opt != NULL) {
                    litenpu_bo_t *ibo = inputs[i].bo_opt;
                    if ((ibo == slot_arena_bo && runner->inputs[i].arena_offset == 0u) ||
                        (ibo->parent == slot_arena_bo && ibo->sub_offset == (uint64_t)runner->inputs[i].arena_offset)) {
                        rc = runner_sync_bo_if_host(dev, ibo, LITENPU_SYNC_TO_DEV);
                        if (rc != LITENPU_OK) {
                            return rc;
                        }
                    } else {
                        const void *src_ptr = litenpu_bo_host_ptr(ibo);
                        if (src_ptr == NULL) {
                            src_ptr = inputs[i].data;
                        }
                        if (src_ptr == NULL) {
                            return LITENPU_ERR_NULL_PTR;
                        }
                        if (prepack && !prepacked_input) {
                            uint32_t rows = 0u;
                            uint32_t ch;
                            if (litenpu_io_logical_rows(&runner->inputs[i], &rows) != 0) {
                                return LITENPU_ERR_BAD_ABI;
                            }
                            ch = litenpu_io_logical_channels(&runner->inputs[i]);
                            litenpu_drv_prepack_rows_u8(
                                (const uint8_t *)src_ptr, arena_dst, rows, ch,
                                runner->inputs[i].row_stride_bytes,
                                runner->inputs[i].prepack_pad_value);
                            cpu_dirty = true;
                        } else if (prepack && prepacked_input) {
                            if (arena_dst != (const uint8_t *)src_ptr) {
                                litenpu_drv_memcpy(arena_dst, src_ptr, (size_t)storage_b);
                                cpu_dirty = true;
                            }
                        } else if (arena_dst != (const uint8_t *)src_ptr) {
                            litenpu_drv_memcpy(arena_dst, src_ptr, (size_t)runner->inputs[i].byte_size);
                            cpu_dirty = true;
                        }
                    }
                } else if (inputs[i].data != NULL) {
                    if (prepack && !prepacked_input) {
                        uint32_t rows = 0u;
                        uint32_t ch;
                        if (litenpu_io_logical_rows(&runner->inputs[i], &rows) != 0) {
                            return LITENPU_ERR_BAD_ABI;
                        }
                        ch = litenpu_io_logical_channels(&runner->inputs[i]);
                        litenpu_drv_prepack_rows_u8(
                            (const uint8_t *)inputs[i].data, arena_dst, rows, ch,
                            runner->inputs[i].row_stride_bytes,
                            runner->inputs[i].prepack_pad_value);
                    } else if (prepack && prepacked_input) {
                        if (arena_dst != (const uint8_t *)inputs[i].data) {
                            litenpu_drv_memcpy(arena_dst, inputs[i].data, (size_t)storage_b);
                        }
                    } else if (arena_dst != (const uint8_t *)inputs[i].data) {
                        litenpu_drv_memcpy(arena_dst, inputs[i].data, (size_t)runner->inputs[i].byte_size);
                    }
                    cpu_dirty = true;
                }
            }
        }
    }

    if (runner->can_direct_out) {
        if (outputs[0].bo_opt != NULL) {
            (void)litenpu_binding_set_addr(bindings, (uint8_t)LITENPU_SPACE_OUTPUT, outputs[0].bo_opt->dev_addr);
            direct_out_bo = true;
        } else {
            (void)litenpu_binding_set_addr(bindings, (uint8_t)LITENPU_SPACE_OUTPUT,
                                           slot_arena_bo->dev_addr + (uint64_t)runner->outputs[0].arena_offset);
        }
    }

    *cpu_dirty_out         = cpu_dirty;
    *direct_out_used_bo_out = direct_out_bo;
    return LITENPU_OK;
}

static int runner_copy_out_item(
    litenpu_device_t           *dev,
    litenpu_bo_t               *slot_arena_bo,
    const litenpu_io_info_t    *out_info,
    const litenpu_runner_out_t *out_desc,
    bool                        sync_bo)
{
    const uint8_t *arena_src;
    if (out_info->byte_size == 0u) {
        return LITENPU_OK;
    }
    arena_src = (const uint8_t *)litenpu_bo_host_ptr(slot_arena_bo) + out_info->arena_offset;
    if (out_desc->bo_opt != NULL) {
        litenpu_bo_t *obo = out_desc->bo_opt;
        if ((obo == slot_arena_bo && out_info->arena_offset == 0u) ||
            (obo->parent == slot_arena_bo && obo->sub_offset == (uint64_t)out_info->arena_offset)) {
            /* Output already resides in slot_arena_bo */
        } else if (litenpu_bo_host_ptr(obo) != NULL) {
            litenpu_drv_memcpy(litenpu_bo_host_ptr(obo), arena_src, (size_t)out_info->byte_size);
            if (sync_bo) {
                int rc = runner_sync_bo_if_host(dev, obo, LITENPU_SYNC_TO_DEV);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    if (out_desc->data != NULL && out_desc->data != arena_src) {
        litenpu_drv_memcpy(out_desc->data, arena_src, (size_t)out_info->byte_size);
    }
    return LITENPU_OK;
}

static void runner_fill_stats(
    litenpu_device_t       *dev,
    const litenpu_runner_t *runner,
    uint64_t                t0,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    uint32_t                batch_mult,
    litenpu_run_stats_t    *stats_out)
{
    uint64_t t1;
    uint64_t l_ops;
    uint64_t p_ops;
    uint64_t g100;

    if (stats_out == NULL) {
        return;
    }
    t1    = (dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : t0;
    l_ops = runner->logical_ops * (uint64_t)batch_mult;
    p_ops = runner->padded_ops  * (uint64_t)batch_mult;

    stats_out->elapsed_us          = (t1 >= t0) ? (t1 - t0) : 0ULL;
    stats_out->hw_cycles           = hw_cyc;
    stats_out->stall_cycles        = stl_cyc;
    stats_out->logical_ops         = l_ops;
    stats_out->padded_ops          = p_ops;
    stats_out->total_layers        = runner->num_layers;
    stats_out->hw_layers           = runner->hw_layers;
    stats_out->cpu_fallback_layers = runner->cpu_fallback_layers;
    g100 = (stats_out->elapsed_us > 0ULL && l_ops > 0ULL)
        ? runner_udiv64(l_ops, stats_out->elapsed_us * 10ULL)
        : 0ULL;
    stats_out->gops_x100 = (g100 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)g100;
}

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_arena_slots : 0u;
}

bool litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner)
{
    if (runner == NULL) {
        return false;
    }
    return (runner->cpu_fallback_layers == 0u) &&
           (runner->num_steps == 1u) &&
           (runner->steps[0].kind == (uint8_t)RUNNER_STEP_HW_BAKED_SEG);
}

int litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out)
{
    litenpu_device_t       *dev;
    litenpu_binding_table_t bindings;
    litenpu_submit_opts_t   opts;
    uint64_t                hw_cyc             = 0ULL;
    uint64_t                stl_cyc            = 0ULL;
    uint64_t                t0;
    bool                    cpu_dirty          = false;
    bool                    hw_dirty           = false;
    bool                    direct_out_used_bo = false;
    uint32_t                i;
    uint32_t                s;
    int                     rc;

    rc = runner_validate_io(runner, inputs, num_inputs, outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    dev = runner->dev;
    t0  = (dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : 0ULL;

    rc = runner_prepare_bindings_and_inputs(
        runner, runner->arena_bo, runner->onchip_fallback_bo, inputs, num_inputs, outputs, 0u,
        &bindings, &cpu_dirty, &direct_out_used_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->cfg.preferred_core;
    opts.flags          = LITENPU_SUBMIT_FLAG_KEEP_BASES;

    for (s = 0u; s < runner->num_steps; ++s) {
        const runner_step_t *st = &runner->steps[s];

        if (st->kind == (uint8_t)RUNNER_STEP_HW_BAKED_SEG) {
            litenpu_fence_t fence;
            uint64_t step_hw = 0ULL;
            uint64_t step_stl = 0ULL;
            rc = runner_flush_cpu_dirty(runner, &cpu_dirty);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = litenpu_submit_graph(dev, &runner->graphs[st->graph_idx], &bindings, &opts, &fence);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = litenpu_wait_with_stats(dev, fence, runner->cfg.timeout_ms, &step_hw, &step_stl);
            if (rc != LITENPU_OK) {
                return rc;
            }
            hw_cyc  += step_hw;
            stl_cyc += step_stl;
            hw_dirty = true;
        } else if (st->kind == (uint8_t)RUNNER_STEP_HW_STREAM_SEG) {
            rc = runner_flush_cpu_dirty(runner, &cpu_dirty);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = runner_submit_and_wait_stream(runner, &bindings, &opts, st->start_layer, st->end_layer,
                                               &hw_cyc, &stl_cyc);
            if (rc != LITENPU_OK) {
                return rc;
            }
            hw_dirty = true;
        } else if (st->kind == (uint8_t)RUNNER_STEP_HYBRID_LAYER) {
            rc = runner_exec_hybrid_layer(runner, st->start_layer, &bindings, &opts, &cpu_dirty, &hw_dirty,
                                          &hw_cyc, &stl_cyc);
            if (rc != LITENPU_OK) {
                return rc;
            }
        } else {
            rc = runner_flush_hw_dirty(runner, &hw_dirty);
            if (rc != LITENPU_OK) {
                return rc;
            }
            rc = runner_exec_cpu_layer(runner, st->start_layer);
            if (rc != LITENPU_OK) {
                return rc;
            }
            cpu_dirty = true;
        }
    }

    if (direct_out_used_bo) {
        litenpu_bo_t *obo = outputs[0].bo_opt;
        rc = runner_sync_bo_if_host(dev, obo, LITENPU_SYNC_FROM_DEV);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (outputs[0].data != NULL && litenpu_bo_host_ptr(obo) != NULL &&
            outputs[0].data != litenpu_bo_host_ptr(obo)) {
            litenpu_drv_memcpy(outputs[0].data, litenpu_bo_host_ptr(obo), (size_t)runner->outputs[0].byte_size);
        }
    } else {
        rc = runner_flush_hw_dirty(runner, &hw_dirty);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (i = 0u; i < num_outputs; ++i) {
            rc = runner_copy_out_item(dev, runner->arena_bo, &runner->outputs[i], &outputs[i], true);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    runner_fill_stats(dev, runner, t0, hw_cyc, stl_cyc, 1u, stats_out);
    return LITENPU_OK;
}

int litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out)
{
    litenpu_runner_in_t  in_desc;
    litenpu_runner_out_t out_desc;

    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (runner->num_inputs != 1u || runner->num_outputs != 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_bytes > 0xFFFFFFFFu || out_bytes > 0xFFFFFFFFu) {
        return LITENPU_ERR_INVALID_ARG;
    }

    in_desc.data      = in_data;
    in_desc.byte_size = (uint32_t)in_bytes;
    in_desc.bo_opt    = NULL;

    out_desc.data      = out_data;
    out_desc.byte_size = (uint32_t)out_bytes;
    out_desc.bo_opt    = NULL;

    return litenpu_runner_run_multi(runner, &in_desc, 1u, &out_desc, 1u, stats_out);
}

int litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    litenpu_device_t       *dev;
    litenpu_bo_t           *slot_arena_bo;
    uint32_t                nslots;
    uint32_t                eff_slot;
    uint64_t                t0;
    bool                    cpu_dirty          = false;
    bool                    direct_out_used_bo = false;
    int                     rc;

    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));

    if (!litenpu_runner_is_pure_hw_single_seg(runner)) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    rc = runner_validate_io(runner, inputs, num_inputs, outputs, num_outputs);
    if (rc != LITENPU_OK) {
        return rc;
    }

    dev           = runner->dev;
    nslots        = (runner->num_arena_slots > 0u) ? runner->num_arena_slots : 1u;
    eff_slot      = slot_idx % nslots;
    slot_arena_bo = runner->arena_slots[eff_slot];
    t0            = (dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : 0ULL;

    rc = runner_prepare_bindings_and_inputs(
        runner, slot_arena_bo, runner->onchip_fallback_slots[eff_slot],
        inputs, num_inputs, outputs, flags,
        &req_out->prepared_bindings, &cpu_dirty, &direct_out_used_bo);
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = runner_flush_arena_cpu_dirty(runner, slot_arena_bo, &cpu_dirty);
    if (rc != LITENPU_OK) {
        return rc;
    }

    req_out->prepared_graph  = &runner->graphs[runner->steps[0].graph_idx];
    req_out->slot_idx        = eff_slot;
    req_out->core_id         = 0u;
    req_out->t0_us           = t0;
    req_out->active          = true;
    req_out->sync_direct_out = ((flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u);

    if (direct_out_used_bo) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
        req_out->out_copy_mask    = (outputs[0].data != NULL &&
                                     litenpu_bo_host_ptr(outputs[0].bo_opt) != NULL &&
                                     outputs[0].data != litenpu_bo_host_ptr(outputs[0].bo_opt))
                                    ? 1u : 0u;
    } else if (num_outputs == 1u) {
        req_out->direct_out_bo    = outputs[0].bo_opt;
        req_out->direct_out_data  = outputs[0].data;
        req_out->direct_out_bytes = runner->outputs[0].byte_size;
        req_out->out_copy_mask    = 1u;
    } else if (num_outputs > 1u && runner->async_slot_outs[eff_slot] != NULL) {
        uint32_t k;
        for (k = 0u; k < num_outputs; ++k) {
            runner->async_slot_outs[eff_slot][k] = outputs[k];
        }
        req_out->out_copy_mask = 0xFFFFFFFFu;
    }

    return LITENPU_OK;
}

int litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    litenpu_submit_opts_t opts;
    int rc;

    rc = litenpu_runner_prepare_async(
        runner, slot_idx, inputs, num_inputs, outputs, num_outputs, flags, req_out);
    if (rc != LITENPU_OK) {
        return rc;
    }

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = runner->cfg.preferred_core;
    opts.flags          = LITENPU_SUBMIT_FLAG_KEEP_BASES;

    rc = litenpu_submit_graph(
        runner->dev, req_out->prepared_graph, &req_out->prepared_bindings, &opts, &req_out->fence);
    if (rc != LITENPU_OK) {
        req_out->active = false;
        return rc;
    }
    req_out->core_id = req_out->fence.core_id;
    return LITENPU_OK;
}

int litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!req->active) {
        return LITENPU_POLL_DONE;
    }
    return litenpu_poll(runner->dev, req->fence);
}

int litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    litenpu_device_t *dev;
    litenpu_bo_t     *slot_arena_bo;
    bool              direct_out_used_bo;
    int               rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!req->active) {
        return LITENPU_ERR_INVALID_ARG;
    }

    dev = runner->dev;
    direct_out_used_bo = (runner->can_direct_out && runner->num_outputs == 1u &&
                          req->direct_out_bo != NULL);

    if (direct_out_used_bo) {
        litenpu_bo_t *obo = req->direct_out_bo;
        if (req->sync_direct_out) {
            rc = runner_sync_bo_if_host(dev, obo, LITENPU_SYNC_FROM_DEV);
            if (rc != LITENPU_OK) {
                req->active = false;
                return rc;
            }
        }
        if ((req->out_copy_mask & 1u) != 0u &&
            req->direct_out_data != NULL &&
            litenpu_bo_host_ptr(obo) != NULL &&
            req->direct_out_data != litenpu_bo_host_ptr(obo)) {
            litenpu_drv_memcpy(req->direct_out_data, litenpu_bo_host_ptr(obo),
                               (size_t)req->direct_out_bytes);
        }
    } else {
        bool hw_dirty = true;
        slot_arena_bo = runner->arena_slots[req->slot_idx];
        rc = runner_flush_arena_hw_dirty(runner, slot_arena_bo, &hw_dirty);
        if (rc != LITENPU_OK) {
            req->active = false;
            return rc;
        }
        if (runner->num_outputs == 1u) {
            litenpu_runner_out_t out_d;
            out_d.data      = req->direct_out_data;
            out_d.byte_size = req->direct_out_bytes;
            out_d.bo_opt    = req->direct_out_bo;
            rc = runner_copy_out_item(dev, slot_arena_bo, &runner->outputs[0], &out_d,
                                      req->sync_direct_out);
            if (rc != LITENPU_OK) {
                req->active = false;
                return rc;
            }
        } else if (runner->num_outputs > 1u && runner->async_slot_outs[req->slot_idx] != NULL) {
            uint32_t k;
            for (k = 0u; k < runner->num_outputs; ++k) {
                rc = runner_copy_out_item(dev, slot_arena_bo, &runner->outputs[k],
                                          &runner->async_slot_outs[req->slot_idx][k],
                                          req->sync_direct_out);
                if (rc != LITENPU_OK) {
                    req->active = false;
                    return rc;
                }
            }
        }
    }

    runner_fill_stats(dev, runner, req->t0_us, hw_cyc, stl_cyc, 1u, stats_out);
    req->active = false;
    return LITENPU_OK;
}

int litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    litenpu_device_t *dev;
    uint64_t          hw_cyc  = 0ULL;
    uint64_t          stl_cyc = 0ULL;
    int               rc;

    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (!req->active) {
        return LITENPU_ERR_INVALID_ARG;
    }

    dev = runner->dev;
    rc  = litenpu_wait_with_stats(dev, req->fence, runner->cfg.timeout_ms, &hw_cyc, &stl_cyc);
    if (rc != LITENPU_OK) {
        req->active = false;
        return rc;
    }

    return litenpu_runner_finish_async(runner, req, hw_cyc, stl_cyc, stats_out);
}

int litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out)
{
    litenpu_device_t *dev;
    uint64_t          t0;
    uint64_t          hw_cyc  = 0ULL;
    uint64_t          stl_cyc = 0ULL;
    uint64_t          in_need;
    uint64_t          out_need;
    bool              pure_hw_1seg;
    bool              zero_copy;
    uint32_t          in_bytes;
    uint32_t          out_bytes;
    int               rc = LITENPU_OK;

    if (runner == NULL || in_bo == NULL || out_bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (batch_size == 0u || runner->num_inputs != 1u || runner->num_outputs != 1u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_bo->in_use == 0u || out_bo->in_use == 0u ||
        in_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP ||
        out_bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
        return LITENPU_ERR_INVALID_ARG;
    }

    in_bytes  = runner->inputs[0].byte_size;
    out_bytes = runner->outputs[0].byte_size;
    in_need   = ((uint64_t)(batch_size - 1u) * (uint64_t)in_frame_stride) + (uint64_t)in_bytes;
    out_need  = ((uint64_t)(batch_size - 1u) * (uint64_t)out_frame_stride) + (uint64_t)out_bytes;
    if (in_need > in_bo->size_bytes || out_need > out_bo->size_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    if (batch_size > 1u && out_frame_stride < out_bytes) {
        return LITENPU_ERR_INVALID_ARG;
    }

    dev = runner->dev;
    t0  = (dev->ops->now_us != NULL) ? dev->ops->now_us(dev->bctx) : 0ULL;

    pure_hw_1seg = litenpu_runner_is_pure_hw_single_seg(runner);
    zero_copy    = pure_hw_1seg &&
                   !litenpu_io_requires_prepack(&runner->inputs[0]) &&
                   runner->can_direct_in &&
                   runner->can_direct_out &&
                   ((in_frame_stride & 63u) == 0u) &&
                   ((out_frame_stride & 63u) == 0u) &&
                   ((in_bo->dev_addr & 63ULL) == 0ULL) &&
                   ((out_bo->dev_addr & 63ULL) == 0ULL);

    if (pure_hw_1seg && zero_copy) {
        litenpu_runner_async_t reqs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        litenpu_bo_t          *in_subs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        litenpu_bo_t          *out_subs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        uint32_t               nslots = (runner->num_arena_slots > 0u) ? runner->num_arena_slots : 1u;
        uint32_t               W;
        uint32_t               f;
        uint32_t               in_flight = 0u;
        uint32_t               head      = 0u;
        uint32_t               tail      = 0u;

        if (runner->num_layers == 1u && !runner->use_hw_onchip && runner->onchip_fallback_bo == NULL) {
            W = LITENPU_RUNNER_MAX_ARENA_SLOTS;
        } else {
            W = nslots;
        }
        if (W > batch_size) {
            W = batch_size;
        }
        if (W == 0u) {
            W = 1u;
        }

        litenpu_drv_memzero(reqs, sizeof(reqs));
        litenpu_drv_memzero(in_subs, sizeof(in_subs));
        litenpu_drv_memzero(out_subs, sizeof(out_subs));

        if ((flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u &&
            litenpu_bo_host_ptr(in_bo) != NULL) {
            rc = litenpu_bo_sync_range(dev, in_bo, 0ULL, in_need, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }

        for (f = 0u; f < batch_size; ++f) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            uint64_t             in_off  = (uint64_t)f * (uint64_t)in_frame_stride;
            uint64_t             out_off = (uint64_t)f * (uint64_t)out_frame_stride;
            litenpu_bo_t        *cur_in  = NULL;
            litenpu_bo_t        *cur_out = NULL;

            if (in_flight == W) {
                litenpu_run_stats_t fs;
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
                if (in_subs[head] != NULL && in_subs[head] != in_bo) {
                    (void)litenpu_bo_free(dev, in_subs[head]);
                }
                if (out_subs[head] != NULL && out_subs[head] != out_bo) {
                    (void)litenpu_bo_free(dev, out_subs[head]);
                }
                in_subs[head]  = NULL;
                out_subs[head] = NULL;
                head           = (head + 1u) % W;
                in_flight     -= 1u;
                if (rc != LITENPU_OK) {
                    goto zc_cleanup;
                }
                hw_cyc  += fs.hw_cycles;
                stl_cyc += fs.stall_cycles;
            }

            if (in_off == 0ULL && (uint64_t)in_bytes == in_bo->size_bytes) {
                cur_in = in_bo;
            } else {
                rc = litenpu_bo_subview(dev, in_bo, in_off, (uint64_t)in_bytes, &cur_in);
                if (rc != LITENPU_OK) {
                    goto zc_cleanup;
                }
            }
            if (out_off == 0ULL && (uint64_t)out_bytes == out_bo->size_bytes) {
                cur_out = out_bo;
            } else {
                rc = litenpu_bo_subview(dev, out_bo, out_off, (uint64_t)out_bytes, &cur_out);
                if (rc != LITENPU_OK) {
                    if (cur_in != NULL && cur_in != in_bo) {
                        (void)litenpu_bo_free(dev, cur_in);
                    }
                    goto zc_cleanup;
                }
            }

            in_d.data      = NULL;
            in_d.byte_size = in_bytes;
            in_d.bo_opt    = cur_in;

            out_d.data      = NULL;
            out_d.byte_size = out_bytes;
            out_d.bo_opt    = cur_out;

            rc = litenpu_runner_submit_async(
                runner, f % nslots, &in_d, 1u, &out_d, 1u,
                flags | LITENPU_RUNNER_FLAG_DMA_COHERENT_IO, &reqs[tail]);
            if (rc != LITENPU_OK) {
                if (cur_in != NULL && cur_in != in_bo) {
                    (void)litenpu_bo_free(dev, cur_in);
                }
                if (cur_out != NULL && cur_out != out_bo) {
                    (void)litenpu_bo_free(dev, cur_out);
                }
                goto zc_cleanup;
            }
            in_subs[tail]  = cur_in;
            out_subs[tail] = cur_out;
            tail           = (tail + 1u) % W;
            in_flight     += 1u;
        }

    zc_cleanup:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
            if (in_subs[head] != NULL && in_subs[head] != in_bo) {
                (void)litenpu_bo_free(dev, in_subs[head]);
            }
            if (out_subs[head] != NULL && out_subs[head] != out_bo) {
                (void)litenpu_bo_free(dev, out_subs[head]);
            }
            in_subs[head]  = NULL;
            out_subs[head] = NULL;
            head           = (head + 1u) % W;
            in_flight     -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                hw_cyc  += fs.hw_cycles;
                stl_cyc += fs.stall_cycles;
            }
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
        if ((flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u &&
            litenpu_bo_host_ptr(out_bo) != NULL) {
            rc = litenpu_bo_sync_range(dev, out_bo, 0ULL, out_need, LITENPU_SYNC_FROM_DEV);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    } else if (pure_hw_1seg) {
        const uint8_t         *in_host  = (const uint8_t *)litenpu_bo_host_ptr(in_bo);
        uint8_t               *out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
        litenpu_runner_async_t reqs[LITENPU_RUNNER_MAX_ARENA_SLOTS];
        uint32_t               nslots = (runner->num_arena_slots > 0u) ? runner->num_arena_slots : 1u;
        uint32_t               W;
        uint32_t               f;
        uint32_t               in_flight = 0u;
        uint32_t               head      = 0u;
        uint32_t               tail      = 0u;

        if (in_host == NULL || out_host == NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        W = nslots;
        if (W > batch_size) {
            W = batch_size;
        }
        if (W == 0u) {
            W = 1u;
        }

        litenpu_drv_memzero(reqs, sizeof(reqs));
        for (f = 0u; f < batch_size; ++f) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;

            if (in_flight == W) {
                litenpu_run_stats_t fs;
                litenpu_drv_memzero(&fs, sizeof(fs));
                rc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
                head       = (head + 1u) % W;
                in_flight -= 1u;
                if (rc != LITENPU_OK) {
                    goto staged_cleanup;
                }
                hw_cyc  += fs.hw_cycles;
                stl_cyc += fs.stall_cycles;
            }

            in_d.data      = in_host + ((size_t)f * (size_t)in_frame_stride);
            in_d.byte_size = in_bytes;
            in_d.bo_opt    = NULL;

            out_d.data      = out_host + ((size_t)f * (size_t)out_frame_stride);
            out_d.byte_size = out_bytes;
            out_d.bo_opt    = NULL;

            rc = litenpu_runner_submit_async(
                runner, f % W, &in_d, 1u, &out_d, 1u, flags, &reqs[tail]);
            if (rc != LITENPU_OK) {
                goto staged_cleanup;
            }
            tail       = (tail + 1u) % W;
            in_flight += 1u;
        }

    staged_cleanup:
        while (in_flight > 0u) {
            litenpu_run_stats_t fs;
            int wrc;
            litenpu_drv_memzero(&fs, sizeof(fs));
            wrc = litenpu_runner_wait_async(runner, &reqs[head], &fs);
            head       = (head + 1u) % W;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                hw_cyc  += fs.hw_cycles;
                stl_cyc += fs.stall_cycles;
            }
        }
        if (rc != LITENPU_OK) {
            return rc;
        }
        if ((flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u) {
            rc = litenpu_bo_sync_range(dev, out_bo, 0ULL, out_need, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    } else {
        const uint8_t *in_host  = (const uint8_t *)litenpu_bo_host_ptr(in_bo);
        uint8_t       *out_host = (uint8_t *)litenpu_bo_host_ptr(out_bo);
        uint32_t       f;

        if (in_host == NULL || out_host == NULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (f = 0u; f < batch_size; ++f) {
            litenpu_runner_in_t  in_d;
            litenpu_runner_out_t out_d;
            litenpu_run_stats_t  fs;

            in_d.data      = in_host + ((size_t)f * (size_t)in_frame_stride);
            in_d.byte_size = in_bytes;
            in_d.bo_opt    = NULL;

            out_d.data      = out_host + ((size_t)f * (size_t)out_frame_stride);
            out_d.byte_size = out_bytes;
            out_d.bo_opt    = NULL;

            litenpu_drv_memzero(&fs, sizeof(fs));
            rc = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, &fs);
            if (rc != LITENPU_OK) {
                return rc;
            }
            hw_cyc  += fs.hw_cycles;
            stl_cyc += fs.stall_cycles;
        }
        if (runner->caps.mem_is_device_local != 0u &&
            (flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) == 0u) {
            rc = litenpu_bo_sync_range(dev, out_bo, 0ULL, out_need, LITENPU_SYNC_TO_DEV);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    runner_fill_stats(dev, runner, t0, hw_cyc, stl_cyc, batch_size, stats_out);
    return LITENPU_OK;
}

