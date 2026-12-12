/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 dual-mode (Static Command Graph & Dynamic Immediate Stream)
 * 64-byte `CommandRing v2` descriptor builder with automatic `>4 GiB` inline
 * `OP_SET_BASE` window sliding and relocation fixup recording.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"

#define LITENPU_CMD_MAX_STREAM_ROWS 32768u
#define LITENPU_CMD_MAX_NORM_BYTES  LITENPU_DEFAULT_NORM_MAX_ROW_BYTES
#define LITENPU_CMD_NUM_RELOC_SPACE 7u /* AddrSpaceID 0..6 (7 = ONCHIP, non-relocatable) */
#define LITENPU_CMD_WINDOW_SPAN     0x100000000ULL

#define LITENPU_EPI_MODE_NONE       0u
#define LITENPU_EPI_MODE_STD        1u
#define LITENPU_EPI_MODE_BMM_SCALAR 2u
#define LITENPU_EPI_MODE_POINTWISE  3u

/* Internal Freestanding Utility Helpers -------------------------------------------------------- */

static inline void cmdb_zero_bytes(void *dst, size_t nbytes)
{
    uint8_t *p = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        p[i] = 0u;
    }
}

static inline void cmdb_copy_bytes(void *dst, const void *src, size_t nbytes)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        d[i] = s[i];
    }
}

static inline void cmdb_copy_desc(litenpu_hw_tile_desc_t *dst, const litenpu_hw_tile_desc_t *src)
{
    uint32_t       *dw = &dst->flags;
    const uint32_t *sw = &src->flags;
    size_t i;
    for (i = 0u; i < LITENPU_HW_DESC_WORDS; ++i) {
        dw[i] = sw[i];
    }
}

static inline uint32_t cmdb_pack_win_hi_bits(uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw)
{
    return (((kh >> 4) & 1u) != 0u ? LITENPU_QUANT_WIN_KH_HI : 0u) |
           (((kw >> 4) & 1u) != 0u ? LITENPU_QUANT_WIN_KW_HI : 0u) |
           (((sh >> 4) & 1u) != 0u ? LITENPU_QUANT_WIN_SH_HI : 0u) |
           (((sw >> 4) & 1u) != 0u ? LITENPU_QUANT_WIN_SW_HI : 0u);
}

static inline uint32_t cmdb_cap_tm(const litenpu_cmd_builder_t *b)
{
    return (b->caps.tile_m > 0u) ? (uint32_t)b->caps.tile_m : 16u;
}

static inline uint32_t cmdb_cap_tn(const litenpu_cmd_builder_t *b)
{
    return (b->caps.tile_n > 0u) ? (uint32_t)b->caps.tile_n : 16u;
}

static inline uint32_t cmdb_cap_tk(const litenpu_cmd_builder_t *b)
{
    return (b->caps.tile_k > 0u) ? (uint32_t)b->caps.tile_k : 16u;
}

static inline uint32_t cmdb_cap_dma_bytes(const litenpu_cmd_builder_t *b)
{
    return (b->caps.dma_bytes > 0u) ? (uint32_t)b->caps.dma_bytes : 16u;
}

static inline uint32_t cmdb_align_up_u32(uint32_t val, uint32_t align)
{
    if (align <= 1u) {
        return val;
    }
    return ((val + align - 1u) / align) * align;
}

static inline bool cmdb_is_pow2_u32(uint32_t v)
{
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static inline uint32_t cmdb_log2_pow2_u32(uint32_t v)
{
    uint32_t sh = 0u;
    while (v > 1u) {
        v >>= 1u;
        sh += 1u;
    }
    return sh;
}

static inline uint8_t cmdb_pack_clamp_byte(int32_t val, litenpu_dtype_t dt)
{
    if (dt == LITENPU_DTYPE_UINT8) {
        if (val < 0) {
            return 0u;
        }
        if (val > 255) {
            return 255u;
        }
        return (uint8_t)val;
    }
    if (val < -128) {
        return (uint8_t)(int8_t)-128;
    }
    if (val > 127) {
        return (uint8_t)(int8_t)127;
    }
    return (uint8_t)(int8_t)val;
}

static inline bool cmdb_is_8bit_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8);
}

static inline bool cmdb_is_4bit_dtype(litenpu_dtype_t dt)
{
    return (dt == LITENPU_DTYPE_INT4 || dt == LITENPU_DTYPE_UINT4);
}

static inline litenpu_ptr_ref_t cmdb_ptr_add(litenpu_ptr_ref_t base, uint64_t off)
{
    litenpu_ptr_ref_t r = base;
    r.byte_offset = base.byte_offset + off;
    return r;
}

static inline bool cmdb_ptr_eq(litenpu_ptr_ref_t a, litenpu_ptr_ref_t b)
{
    return (a.is_valid != 0u) &&
           (b.is_valid != 0u) &&
           ((a.space_id & LITENPU_W15_SPACE_MASK) == (b.space_id & LITENPU_W15_SPACE_MASK)) &&
           (a.byte_offset == b.byte_offset);
}

static inline int cmdb_fail(litenpu_cmd_builder_t *b, int rc)
{
    if (b != NULL) {
        b->last_error = rc;
    }
    return rc;
}

static inline void cmdb_record_features(litenpu_cmd_builder_t *b, uint32_t feats)
{
    b->required_features |= feats;
    if (b->mode == LITENPU_CMD_MODE_GRAPH && b->graph != NULL) {
        b->graph->required_features |= feats;
    }
}

static inline void cmdb_record_space(litenpu_cmd_builder_t *b, uint8_t space_id)
{
    uint32_t bit = 1u << (uint32_t)(space_id & LITENPU_W15_SPACE_MASK);
    b->used_space_mask |= bit;
    if (b->mode == LITENPU_CMD_MODE_GRAPH && b->graph != NULL) {
        b->graph->used_space_mask |= bit;
    }
}

static uint64_t cmdb_gemm_ntile_weight_bytes(
    uint32_t        tn,
    uint32_t        tk,
    uint32_t        dma_bytes,
    litenpu_dtype_t w_dtype,
    uint32_t        group_size,
    uint32_t        k_span)
{
    uint64_t num_kt;
    uint64_t ktile_b;
    uint64_t num_grps;
    uint64_t hdr_b;
    uint32_t grp_sh;

    if (k_span == 0u) {
        return 0ULL;
    }
    if (!cmdb_is_4bit_dtype(w_dtype)) {
        return (uint64_t)k_span * (uint64_t)tn;
    }
    num_kt  = (uint64_t)(k_span / tk);
    ktile_b = (uint64_t)((tn * tk) / 2u);
    if (group_size == 0u) {
        return num_kt * ktile_b;
    }
    grp_sh   = cmdb_log2_pow2_u32(group_size);
    num_grps = ((uint64_t)k_span + (uint64_t)(group_size - 1u)) >> grp_sh;
    hdr_b    = (uint64_t)cmdb_align_up_u32(2u * tn, dma_bytes);
    return (num_grps * hdr_b) + (num_kt * ktile_b);
}

/* Low-Level Descriptor Sink, `>4GB` Window Sliding & Relocation Recording ---------------------- */

static int cmdb_append_desc(
    litenpu_cmd_builder_t        *b,
    const litenpu_hw_tile_desc_t *desc,
    uint32_t                     *desc_index_out)
{
    if (b == NULL || desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    if (b->mode == LITENPU_CMD_MODE_GRAPH) {
        litenpu_cmd_graph_t *g = b->graph;
        if (g == NULL || g->descs == NULL) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (g->num_descs >= g->max_descs) {
            return cmdb_fail(b, LITENPU_ERR_NO_MEM);
        }
        if (desc_index_out != NULL) {
            *desc_index_out = g->num_descs;
        }
        cmdb_copy_desc(&g->descs[g->num_descs], desc);
        g->num_descs += 1u;
        g->finalized = false;
        b->total_emitted += 1u;
        return LITENPU_OK;
    }

    if (b->stream_buf == NULL || b->stream_cap == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (b->stream_count >= b->stream_cap) {
        int frc;
        if (b->flush_fn == NULL) {
            return cmdb_fail(b, LITENPU_ERR_NO_MEM);
        }
        frc = litenpu_cmd_builder_flush(b);
        if (frc != LITENPU_OK) {
            return frc;
        }
        if (b->stream_count >= b->stream_cap) {
            return cmdb_fail(b, LITENPU_ERR_NO_MEM);
        }
    }
    if (desc_index_out != NULL) {
        *desc_index_out = b->stream_count;
    }
    cmdb_copy_desc(&b->stream_buf[b->stream_count], desc);
    b->stream_count += 1u;
    b->total_emitted += 1u;
    return LITENPU_OK;
}

typedef struct {
    litenpu_ptr_ref_t ref;
    uint64_t          span;
} cmdb_operand_t;

static int cmdb_prepare_window_and_relocate(
    litenpu_cmd_builder_t *b,
    const cmdb_operand_t  *ops,
    size_t                 num_ops,
    uint32_t              *rel_offsets_out)
{
    uint32_t s;
    size_t i;

    for (i = 0u; i < num_ops; ++i) {
        rel_offsets_out[i] = 0u;
    }

    /* Validate all active operands and slide any crossed 4 GiB windows per AddrSpaceID `0..6`. */
    for (s = 0u; s < LITENPU_CMD_NUM_RELOC_SPACE; ++s) {
        bool     any     = false;
        uint64_t min_off = 0ULL;
        uint64_t max_end = 0ULL;

        for (i = 0u; i < num_ops; ++i) {
            uint8_t sp;
            uint64_t eff_span;
            uint64_t end_off;

            if (ops[i].ref.is_valid == 0u) {
                continue;
            }
            sp = (uint8_t)(ops[i].ref.space_id & LITENPU_W15_SPACE_MASK);
            if (sp != (uint8_t)s) {
                continue;
            }

            eff_span = (ops[i].span > 0ULL) ? ops[i].span : 1ULL;
            if (eff_span > LITENPU_CMD_WINDOW_SPAN) {
                return cmdb_fail(b, LITENPU_ERR_BOUNDS);
            }
            if (ops[i].ref.byte_offset > (~(uint64_t)0ULL - eff_span)) {
                return cmdb_fail(b, LITENPU_ERR_BOUNDS);
            }
            end_off = ops[i].ref.byte_offset + eff_span;
            if (!any) {
                min_off = ops[i].ref.byte_offset;
                max_end = end_off;
                any     = true;
            } else {
                if (ops[i].ref.byte_offset < min_off) {
                    min_off = ops[i].ref.byte_offset;
                }
                if (end_off > max_end) {
                    max_end = end_off;
                }
            }
        }

        if (!any) {
            continue;
        }

        if ((max_end - min_off) > LITENPU_CMD_WINDOW_SPAN) {
            return cmdb_fail(b, LITENPU_ERR_BOUNDS);
        }

        {
            uint64_t cur = b->space_base_cur[s];
            bool fits_cur = (min_off >= cur) && ((max_end - cur) <= LITENPU_CMD_WINDOW_SPAN);
            if (!fits_cur) {
                uint64_t new_delta = min_off & ~63ULL;
                int rc;
                if ((max_end - new_delta) > LITENPU_CMD_WINDOW_SPAN) {
                    return cmdb_fail(b, LITENPU_ERR_BOUNDS);
                }
                rc = litenpu_emit_set_base(b, (uint8_t)s, new_delta, false);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }

    /* Check non-relocatable ONCHIP space (`7`) fits in 32-bit offset and resolve all offsets. */
    for (i = 0u; i < num_ops; ++i) {
        uint8_t  sp;
        uint64_t eff_span;
        uint64_t rel64;

        if (ops[i].ref.is_valid == 0u) {
            continue;
        }
        sp       = (uint8_t)(ops[i].ref.space_id & LITENPU_W15_SPACE_MASK);
        eff_span = (ops[i].span > 0ULL) ? ops[i].span : 1ULL;

        if (sp == (uint8_t)LITENPU_SPACE_ONCHIP) {
            if (ops[i].ref.byte_offset > (~(uint64_t)0ULL - eff_span) ||
                (ops[i].ref.byte_offset + eff_span) > LITENPU_CMD_WINDOW_SPAN) {
                return cmdb_fail(b, LITENPU_ERR_BOUNDS);
            }
            rel64 = ops[i].ref.byte_offset;
        } else {
            rel64 = ops[i].ref.byte_offset - b->space_base_cur[sp];
        }
        cmdb_record_space(b, sp);
        rel_offsets_out[i] = (uint32_t)rel64;
    }

    return LITENPU_OK;
}

static inline bool cmdb_check_reuse_epi(
    const litenpu_cmd_builder_t *b,
    litenpu_ptr_ref_t            epi_ref,
    uint8_t                      epi_mode)
{
    return b->epi_cache_valid &&
           (b->epi_cache_mode == epi_mode) &&
           cmdb_ptr_eq(b->epi_cache_ref, epi_ref);
}

static inline void cmdb_update_epi_cache(
    litenpu_cmd_builder_t *b,
    litenpu_ptr_ref_t      epi_ref,
    uint8_t                epi_mode)
{
    b->epi_cache_valid = true;
    cmdb_copy_bytes(&b->epi_cache_ref, &epi_ref, sizeof(epi_ref));
    b->epi_cache_mode  = epi_mode;
}

static inline bool cmdb_check_reuse_lut(
    const litenpu_cmd_builder_t *b,
    litenpu_ptr_ref_t            lut_ref)
{
    return b->lut_cache_valid && cmdb_ptr_eq(b->lut_cache_ref, lut_ref);
}

static inline void cmdb_update_lut_cache(
    litenpu_cmd_builder_t *b,
    litenpu_ptr_ref_t      lut_ref)
{
    b->lut_cache_valid = true;
    cmdb_copy_bytes(&b->lut_cache_ref, &lut_ref, sizeof(lut_ref));
}

/* Static Command Graph Lifecycle APIs ---------------------------------------------------------- */

int litenpu_cmd_graph_init(
    litenpu_cmd_graph_t    *graph,
    litenpu_hw_tile_desc_t *desc_buf,
    uint32_t                max_descs,
    litenpu_graph_reloc_t  *reloc_buf,
    uint32_t                max_relocs)
{
    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (max_descs > 0u && desc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (max_relocs > 0u && reloc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    graph->descs               = desc_buf;
    graph->desc_bo             = NULL;
    graph->num_descs           = 0u;
    graph->max_descs           = max_descs;
    graph->relocs              = reloc_buf;
    graph->num_relocs          = 0u;
    graph->max_relocs          = max_relocs;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    graph->kernel_graph_handle = 0u;
    return LITENPU_OK;
}

int litenpu_cmd_graph_init_bo(
    litenpu_cmd_graph_t   *graph,
    litenpu_bo_t          *desc_bo,
    litenpu_graph_reloc_t *reloc_buf,
    uint32_t               max_relocs)
{
    uint64_t cap64;
    uint32_t max_descs;

    if (graph == NULL || desc_bo == NULL || desc_bo->host_ptr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (max_relocs > 0u && reloc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    cap64     = desc_bo->size_bytes >> 6u; /* sizeof(litenpu_hw_tile_desc_t) == 64 */
    max_descs = (cap64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)cap64;
    if (max_descs == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    graph->descs               = (litenpu_hw_tile_desc_t *)desc_bo->host_ptr;
    graph->desc_bo             = desc_bo;
    graph->num_descs           = 0u;
    graph->max_descs           = max_descs;
    graph->relocs              = reloc_buf;
    graph->num_relocs          = 0u;
    graph->max_relocs          = max_relocs;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    graph->kernel_graph_handle = 0u;
    return LITENPU_OK;
}

void litenpu_cmd_graph_reset(litenpu_cmd_graph_t *graph)
{
    if (graph == NULL) {
        return;
    }
    graph->num_descs           = 0u;
    graph->num_relocs          = 0u;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    graph->kernel_graph_handle = 0u;
}

int litenpu_cmd_graph_finalize(litenpu_cmd_graph_t *graph, bool append_irq_fence)
{
    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (graph->descs == NULL && (graph->num_descs > 0u || append_irq_fence)) {
        return LITENPU_ERR_NULL_PTR;
    }

    if (append_irq_fence) {
        if (graph->num_descs == 0u) {
            if (graph->max_descs == 0u) {
                return LITENPU_ERR_NO_MEM;
            }
            litenpu_hw_desc_make_nop_fence(&graph->descs[0], true);
            graph->num_descs = 1u;
        } else {
            litenpu_hw_tile_desc_t *last = &graph->descs[graph->num_descs - 1u];
            uint8_t opcode = (uint8_t)((last->addr_space_cfg >> LITENPU_W15_DESC_OPCODE_SHIFT) &
                                       LITENPU_W15_DESC_OPCODE_MASK);
            if (opcode == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
                if (graph->num_descs >= graph->max_descs) {
                    return LITENPU_ERR_NO_MEM;
                }
                litenpu_hw_desc_make_nop_fence(&graph->descs[graph->num_descs], true);
                graph->num_descs += 1u;
            } else {
                last->addr_space_cfg |= LITENPU_W15_IRQ_FENCE;
            }
        }
    }

    graph->finalized = true;
    return LITENPU_OK;
}

/* Dual-Mode Command Builder Lifecycle APIs ----------------------------------------------------- */

int litenpu_cmd_builder_init_graph(
    litenpu_cmd_builder_t     *b,
    const litenpu_core_caps_t *caps,
    litenpu_cmd_graph_t       *graph)
{
    if (b == NULL || caps == NULL || graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    cmdb_zero_bytes(b, sizeof(*b));
    cmdb_copy_bytes(&b->caps, caps, sizeof(*caps));
    b->mode        = LITENPU_CMD_MODE_GRAPH;
    b->max_k_chunk = 65536u;
    b->graph       = graph;
    b->last_error  = LITENPU_OK;
    return LITENPU_OK;
}

int litenpu_cmd_builder_init_stream(
    litenpu_cmd_builder_t     *b,
    const litenpu_core_caps_t *caps,
    litenpu_hw_tile_desc_t    *stream_buf,
    uint32_t                   stream_cap,
    litenpu_cmd_flush_fn       flush_fn,
    void                      *flush_ctx)
{
    if (b == NULL || caps == NULL || stream_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (stream_cap == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }

    cmdb_zero_bytes(b, sizeof(*b));
    cmdb_copy_bytes(&b->caps, caps, sizeof(*caps));
    b->mode        = LITENPU_CMD_MODE_STREAM;
    b->max_k_chunk = 65536u;
    b->stream_buf  = stream_buf;
    b->stream_cap  = stream_cap;
    b->flush_fn    = flush_fn;
    b->flush_ctx   = flush_ctx;
    b->last_error  = LITENPU_OK;
    return LITENPU_OK;
}

void litenpu_cmd_builder_reset(litenpu_cmd_builder_t *b)
{
    size_t i;
    if (b == NULL) {
        return;
    }
    b->stream_count      = 0u;
    b->total_emitted     = 0u;
    b->required_features = 0u;
    b->used_space_mask   = 0u;
    b->last_error        = LITENPU_OK;
    for (i = 0u; i < 8u; ++i) {
        b->space_base_cur[i] = 0ULL;
    }
    litenpu_cmd_builder_invalidate_caches(b);
}

void litenpu_cmd_builder_invalidate_caches(litenpu_cmd_builder_t *b)
{
    if (b == NULL) {
        return;
    }
    b->epi_cache_valid = false;
    b->epi_cache_ref   = litenpu_ptr_null();
    b->epi_cache_mode  = LITENPU_EPI_MODE_NONE;
    b->lut_cache_valid = false;
    b->lut_cache_ref   = litenpu_ptr_null();
}

void litenpu_cmd_builder_set_max_k_chunk(litenpu_cmd_builder_t *b, uint32_t max_k_chunk)
{
    if (b == NULL) {
        return;
    }
    b->max_k_chunk = (max_k_chunk == 0u) ? 65536u : max_k_chunk;
}

int litenpu_cmd_builder_flush(litenpu_cmd_builder_t *b)
{
    int rc;
    if (b == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (b->mode == LITENPU_CMD_MODE_GRAPH || b->stream_count == 0u) {
        return LITENPU_OK;
    }
    if (b->flush_fn == NULL) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    rc = b->flush_fn(b->flush_ctx, b->stream_buf, b->stream_count);
    if (rc != LITENPU_OK) {
        return cmdb_fail(b, rc);
    }
    b->stream_count = 0u;
    return LITENPU_OK;
}

uint32_t litenpu_cmd_builder_count(const litenpu_cmd_builder_t *b)
{
    if (b == NULL) {
        return 0u;
    }
    return b->total_emitted;
}

/* Raw, Base-Relocation & Barrier Descriptor Emitters ------------------------------------------- */

int litenpu_emit_raw_desc(
    litenpu_cmd_builder_t        *b,
    const litenpu_hw_tile_desc_t *desc)
{
    uint8_t opcode;
    uint32_t w15;

    if (b == NULL || desc == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }

    w15    = desc->addr_space_cfg;
    opcode = (uint8_t)((w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK);
    if (opcode == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
        uint8_t sp = (uint8_t)((w15 >> LITENPU_W15_OP_SPACE_ID_SHIFT) & LITENPU_W15_SPACE_MASK);
        uint64_t base64 = ((uint64_t)desc->weight_base << 32) | (uint64_t)desc->in_base;
        b->space_base_cur[sp] = base64;
        litenpu_cmd_builder_invalidate_caches(b);
        cmdb_record_space(b, sp);
    } else if (opcode == (uint8_t)LITENPU_DESC_OP_TILE) {
        uint8_t shifts[6];
        size_t i;
        shifts[0] = (uint8_t)LITENPU_W15_IN_SPACE_SHIFT;
        shifts[1] = (uint8_t)LITENPU_W15_WEIGHT_SPACE_SHIFT;
        shifts[2] = (uint8_t)LITENPU_W15_EPI_SPACE_SHIFT;
        shifts[3] = (uint8_t)LITENPU_W15_OUT_SPACE_SHIFT;
        shifts[4] = (uint8_t)LITENPU_W15_IN2_SPACE_SHIFT;
        shifts[5] = (uint8_t)LITENPU_W15_LUT_SPACE_SHIFT;
        for (i = 0u; i < 6u; ++i) {
            uint8_t sp = (uint8_t)((w15 >> shifts[i]) & LITENPU_W15_SPACE_MASK);
            if (sp != 0u) {
                cmdb_record_space(b, sp);
            }
        }
    }

    return cmdb_append_desc(b, desc, NULL);
}

int litenpu_emit_set_base(
    litenpu_cmd_builder_t *b,
    uint8_t                space_id,
    uint64_t               base_addr64,
    bool                   irq_fence)
{
    litenpu_hw_tile_desc_t desc;
    uint32_t desc_idx = 0u;
    int rc;

    if (b == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (space_id >= (uint8_t)LITENPU_CMD_NUM_RELOC_SPACE) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    if (b->mode == LITENPU_CMD_MODE_GRAPH) {
        litenpu_cmd_graph_t *g = b->graph;
        if (g == NULL) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (g->relocs == NULL || g->num_relocs >= g->max_relocs) {
            return cmdb_fail(b, LITENPU_ERR_NO_MEM);
        }
    }

    litenpu_hw_desc_make_set_base(&desc, space_id, base_addr64, irq_fence);
    rc = cmdb_append_desc(b, &desc, &desc_idx);
    if (rc != LITENPU_OK) {
        return rc;
    }

    if (b->mode == LITENPU_CMD_MODE_GRAPH) {
        litenpu_cmd_graph_t *g = b->graph;
        litenpu_graph_reloc_t *rel = &g->relocs[g->num_relocs++];
        rel->desc_index = desc_idx;
        rel->space_id   = space_id;
        rel->irq_fence  = irq_fence ? 1u : 0u;
        rel->reserved   = 0u;
        rel->base_delta = base_addr64;
    }

    b->space_base_cur[space_id] = base_addr64;
    litenpu_cmd_builder_invalidate_caches(b);
    cmdb_record_space(b, space_id);
    return LITENPU_OK;
}

int litenpu_emit_nop_fence(
    litenpu_cmd_builder_t *b,
    bool                   irq_fence)
{
    litenpu_hw_tile_desc_t desc;
    if (b == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_hw_desc_make_nop_fence(&desc, irq_fence);
    return cmdb_append_desc(b, &desc, NULL);
}

/* 1. GEMM / Linear Emitter -------------------------------------------------------------------- */

int litenpu_emit_gemm(litenpu_cmd_builder_t *b, const litenpu_gemm_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t dma_b;
    uint32_t k_padded;
    uint32_t n_padded;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t eff_in_str;
    uint32_t eff_out_str;
    uint64_t act_mt_step;
    uint64_t out_mt_step;
    uint64_t out_nt_step;
    uint64_t k_in_mult;
    uint64_t epi_nt_step;
    uint32_t k_unit;
    uint32_t grp_win_b;
    uint32_t max_k;
    uint32_t k_step_max;
    uint64_t nt_w_bytes;
    uint64_t k_w_step;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t feats;
    bool     is_w4;
    bool     grp_quant;
    uint32_t nt;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->weights.is_valid == 0u ||
        p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->fused_lut && p->lut.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->m == 0u || p->n == 0u || p->k == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype) ||
        (!cmdb_is_8bit_dtype(p->w_dtype) && !cmdb_is_4bit_dtype(p->w_dtype))) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm        = cmdb_cap_tm(b);
    tn        = cmdb_cap_tn(b);
    tk        = cmdb_cap_tk(b);
    dma_b     = cmdb_cap_dma_bytes(b);
    is_w4     = cmdb_is_4bit_dtype(p->w_dtype);
    grp_quant = (p->group_size != 0u);

    if (grp_quant) {
        if (!is_w4 || !cmdb_is_pow2_u32(p->group_size) ||
            p->group_size < 16u || p->group_size > 128u ||
            p->group_size < tk || (p->group_size % tk) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
    }

    k_padded    = cmdb_align_up_u32(p->k, tk);
    n_padded    = cmdb_align_up_u32(p->n, tn);
    m_tiles     = (p->m + tm - 1u) / tm;
    n_tiles     = n_padded / tn;
    eff_in_str  = (p->in_row_stride != 0u)
        ? p->in_row_stride
        : (p->tile_blocked_in ? tk : k_padded);
    eff_out_str = (p->out_row_stride != 0u) ? p->out_row_stride : n_padded;
    act_mt_step = p->tile_blocked_in
        ? ((uint64_t)tm * (uint64_t)k_padded)
        : ((uint64_t)tm * (uint64_t)eff_in_str);
    out_mt_step = (uint64_t)tm * (uint64_t)eff_out_str;
    out_nt_step = (uint64_t)tn;
    k_in_mult   = p->tile_blocked_in ? (uint64_t)tm : 1ULL;
    epi_nt_step = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : 0ULL;

    k_unit    = tk;
    grp_win_b = 0u;
    if (grp_quant) {
        uint32_t grp_kt_sh = cmdb_log2_pow2_u32(p->group_size / tk);
        grp_win_b = (grp_kt_sh & LITENPU_WIN_GRP_KT_SHIFT_MASK) << LITENPU_WIN_GRP_KT_SHIFT_OFF;
        if (p->group_size > k_unit) {
            k_unit = p->group_size;
        }
    }
    max_k      = (b->max_k_chunk == 0u) ? 65536u : b->max_k_chunk;
    k_step_max = (max_k / k_unit) * k_unit;
    if (k_step_max < k_unit) {
        k_step_max = k_unit;
    }

    nt_w_bytes = cmdb_gemm_ntile_weight_bytes(tn, tk, dma_b, p->w_dtype, p->group_size, k_padded);
    k_w_step   = cmdb_gemm_ntile_weight_bytes(tn, tk, dma_b, p->w_dtype, p->group_size, k_step_max);

    feats = LITENPU_FEAT_CORE_BASE;
    if (is_w4 || grp_quant) {
        feats |= LITENPU_FEAT_LOWBIT;
    }
    if (p->fused_lut || p->asym_w_zp ||
        p->in_dtype == LITENPU_DTYPE_UINT8 ||
        p->w_dtype == LITENPU_DTYPE_UINT8 ||
        p->out_dtype == LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    cmdb_record_features(b, feats);

    base_flags = litenpu_pack_flags_word(
        false, false, p->per_channel,
        (uint8_t)LITENPU_HW_OP_GEMM,
        (uint8_t)p->in_dtype, (uint8_t)p->w_dtype, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, p->asym_w_zp, grp_quant, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, p->tile_blocked_in, false
    );

    for (nt = 0u; nt < n_tiles; ++nt) {
        litenpu_ptr_ref_t w_nt   = cmdb_ptr_add(p->weights,  (uint64_t)nt * nt_w_bytes);
        litenpu_ptr_ref_t epi_nt = cmdb_ptr_add(p->epilogue, (uint64_t)nt * epi_nt_step);
        uint32_t mt;

        for (mt = 0u; mt < m_tiles; ++mt) {
            uint32_t rem_m = p->m - (mt * tm);
            uint32_t m_val = (rem_m < tm) ? rem_m : tm;
            litenpu_ptr_ref_t in_m   = cmdb_ptr_add(p->input,  (uint64_t)mt * act_mt_step);
            litenpu_ptr_ref_t out_mn = cmdb_ptr_add(p->output, ((uint64_t)mt * out_mt_step) + ((uint64_t)nt * out_nt_step));
            uint64_t kw_off = 0ULL;
            uint32_t k_off;

            for (k_off = 0u; k_off < k_padded; k_off += k_step_max, kw_off += k_w_step) {
                uint32_t k_rem   = k_padded - k_off;
                uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                bool     is_init = (k_off == 0u);
                bool     is_out  = ((k_off + k_chunk) >= k_padded);
                uint64_t w_span  = cmdb_gemm_ntile_weight_bytes(tn, tk, dma_b, p->w_dtype, p->group_size, k_chunk);
                uint64_t in_span = p->tile_blocked_in
                    ? ((uint64_t)tm * (uint64_t)k_chunk)
                    : (((uint64_t)(m_val - 1u) * (uint64_t)eff_in_str) + (uint64_t)k_chunk);
                cmdb_operand_t ops[5];
                uint32_t offs[5];
                uint32_t q_flags;
                uint8_t  epi_sp;
                uint8_t  out_sp;
                uint8_t  lut_sp;
                litenpu_hw_tile_desc_t d;
                int rc;

                ops[0].ref  = cmdb_ptr_add(in_m, (uint64_t)k_off * k_in_mult);
                ops[0].span = in_span;
                ops[1].ref  = cmdb_ptr_add(w_nt, kw_off);
                ops[1].span = w_span;
                if (is_out) {
                    ops[2].ref  = epi_nt;
                    ops[2].span = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                    ops[3].ref  = out_mn;
                    ops[3].span = ((uint64_t)(m_val - 1u) * (uint64_t)eff_out_str) + (uint64_t)tn;
                } else {
                    ops[2].ref  = litenpu_ptr_null();
                    ops[2].span = 0ULL;
                    ops[3].ref  = litenpu_ptr_null();
                    ops[3].span = 0ULL;
                }
                if (is_out && p->fused_lut) {
                    ops[4].ref  = p->lut;
                    ops[4].span = (uint64_t)LITENPU_LUT_BYTES;
                } else {
                    ops[4].ref  = litenpu_ptr_null();
                    ops[4].span = 0ULL;
                }

                rc = cmdb_prepare_window_and_relocate(b, ops, 5u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                q_flags = quant_w;
                if (is_out) {
                    if (cmdb_check_reuse_epi(b, epi_nt, LITENPU_EPI_MODE_STD)) {
                        q_flags |= LITENPU_QUANT_REUSE_EPI;
                    }
                    cmdb_update_epi_cache(b, epi_nt, LITENPU_EPI_MODE_STD);

                    if (p->fused_lut) {
                        if (cmdb_check_reuse_lut(b, p->lut)) {
                            q_flags |= LITENPU_QUANT_REUSE_LUT;
                        }
                        cmdb_update_lut_cache(b, p->lut);
                    }
                }

                epi_sp = is_out ? (uint8_t)(epi_nt.space_id & LITENPU_W15_SPACE_MASK) : 0u;
                out_sp = is_out ? (uint8_t)(out_mn.space_id & LITENPU_W15_SPACE_MASK) : 0u;
                lut_sp = (is_out && p->fused_lut) ? (uint8_t)(p->lut.space_id & LITENPU_W15_SPACE_MASK) : 0u;

                d.flags          = base_flags |
                                   (is_init ? LITENPU_FLAG_ACCUM_INIT : 0u) |
                                   (is_out  ? LITENPU_FLAG_ACCUM_OUT  : 0u) |
                                   ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = offs[0];
                d.weight_base    = offs[1];
                d.epi_base       = offs[2];
                d.out_base       = offs[3];
                d.in_row_stride  = eff_in_str;
                d.out_row_stride = eff_out_str;
                d.k_len          = k_chunk;
                d.quant_cfg      = q_flags;
                d.in2_base       = 0u;
                d.in2_stride     = (is_out && p->fused_lut) ? offs[4] : 0u;
                d.spatial_cfg    = 0u;
                d.window_cfg     = grp_win_b;
                d.pad_zp_cfg     = 0u;
                d.tile_coord     = 0u;
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id,
                    ops[1].ref.space_id,
                    epi_sp,
                    out_sp,
                    0u,
                    lut_sp,
                    0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 2. 2D Convolution (`SPATIAL2D` `spatial_im2col` & 1x1 Direct GEMM) ---------------------------- */

int litenpu_emit_conv2d(litenpu_cmd_builder_t *b, const litenpu_conv2d_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t dma_b;
    uint32_t batches;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    uint32_t in_c_str;
    uint32_t out_c_str;
    bool     is_1x1_direct;
    uint32_t c_blks;
    uint32_t k_padded;
    uint32_t n_padded;
    uint32_t m_logical;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint64_t nt_w_bytes;
    uint64_t epi_nt_step;
    uint32_t grp_win_b;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t sp_cfg;
    uint32_t win_cfg;
    uint32_t pad_cfg;
    bool     sp_m_out;
    uint32_t sp_outer;
    uint32_t sp_inner;
    uint32_t feats;
    bool     is_w4;
    bool     grp_quant;
    uint32_t bi;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->weights.is_valid == 0u ||
        p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->fused_lut && p->lut.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->in_h == 0u || p->in_w == 0u || p->in_c == 0u ||
        p->out_h == 0u || p->out_w == 0u || p->out_c == 0u ||
        p->kh == 0u || p->kw == 0u || p->kh > 31u || p->kw > 31u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (p->stride_h > 31u || p->stride_w > 31u || p->dilation_h > 15u || p->dilation_w > 15u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype) ||
        (!cmdb_is_8bit_dtype(p->w_dtype) && !cmdb_is_4bit_dtype(p->w_dtype))) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm        = cmdb_cap_tm(b);
    tn        = cmdb_cap_tn(b);
    tk        = cmdb_cap_tk(b);
    dma_b     = cmdb_cap_dma_bytes(b);
    batches   = (p->batch == 0u) ? 1u : p->batch;
    kh        = (uint32_t)p->kh;
    kw        = (uint32_t)p->kw;
    sh        = (p->stride_h == 0u) ? 1u : (uint32_t)p->stride_h;
    sw        = (p->stride_w == 0u) ? 1u : (uint32_t)p->stride_w;
    dh        = (p->dilation_h == 0u) ? 1u : (uint32_t)p->dilation_h;
    dw        = (p->dilation_w == 0u) ? 1u : (uint32_t)p->dilation_w;
    in_c_str  = (p->in_c_stride != 0u)  ? p->in_c_stride  : cmdb_align_up_u32(p->in_c, tk);
    out_c_str = (p->out_c_stride != 0u) ? p->out_c_stride : cmdb_align_up_u32(p->out_c, tn);

    is_w4     = cmdb_is_4bit_dtype(p->w_dtype);
    grp_quant = (p->group_size != 0u);
    if (grp_quant) {
        if (!is_w4 || !cmdb_is_pow2_u32(p->group_size) ||
            p->group_size < 16u || p->group_size > 128u ||
            p->group_size < tk || (p->group_size % tk) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
    }

    is_1x1_direct = (kh == 1u && kw == 1u && sh == 1u && sw == 1u &&
                     p->pad_top == 0u && p->pad_left == 0u &&
                     p->in_h == p->out_h && p->in_w == p->out_w);
    if (is_1x1_direct) {
        uint64_t in_frame_bytes  = (uint64_t)p->in_h * (uint64_t)p->in_w * (uint64_t)in_c_str;
        uint64_t out_frame_bytes = (uint64_t)p->out_h * (uint64_t)p->out_w * (uint64_t)out_c_str;
        litenpu_gemm_params_t gp;
        cmdb_zero_bytes(&gp, sizeof(gp));
        gp.weights         = p->weights;
        gp.epilogue        = p->epilogue;
        gp.lut             = p->lut;
        gp.m               = p->out_h * p->out_w;
        gp.n               = p->out_c;
        gp.k               = p->in_c;
        gp.in_row_stride   = in_c_str;
        gp.out_row_stride  = out_c_str;
        gp.in_dtype        = p->in_dtype;
        gp.w_dtype         = p->w_dtype;
        gp.out_dtype       = p->out_dtype;
        gp.out_zp          = p->out_zp;
        gp.clamp_min       = p->clamp_min;
        gp.clamp_max       = p->clamp_max;
        gp.group_size      = p->group_size;
        gp.per_channel     = p->per_channel;
        gp.asym_w_zp       = p->asym_w_zp;
        gp.fused_lut       = p->fused_lut;
        gp.tile_blocked_in = false;

        for (bi = 0u; bi < batches; ++bi) {
            int rc;
            gp.input  = cmdb_ptr_add(p->input,  (uint64_t)bi * in_frame_bytes);
            gp.output = cmdb_ptr_add(p->output, (uint64_t)bi * out_frame_bytes);
            rc = litenpu_emit_gemm(b, &gp);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    if (p->in_h > 0xFFFFu || p->in_w > 0xFFFFu || p->out_w > 0xFFFFu || p->out_h > 0xFFFFu) {
        return cmdb_fail(b, LITENPU_ERR_BOUNDS);
    }

    c_blks    = cmdb_align_up_u32(p->in_c, tk) / tk;
    k_padded  = c_blks * tk * kh * kw;
    n_padded  = cmdb_align_up_u32(p->out_c, tn);
    m_logical = p->out_h * p->out_w;
    m_tiles   = (m_logical + tm - 1u) / tm;
    n_tiles   = n_padded / tn;

    nt_w_bytes  = cmdb_gemm_ntile_weight_bytes(tn, tk, dma_b, p->w_dtype, p->group_size, k_padded);
    epi_nt_step = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : 0ULL;

    grp_win_b = 0u;
    if (grp_quant) {
        uint32_t grp_kt_sh = cmdb_log2_pow2_u32(p->group_size / tk);
        grp_win_b = (grp_kt_sh & LITENPU_WIN_GRP_KT_SHIFT_MASK) << LITENPU_WIN_GRP_KT_SHIFT_OFF;
    }

    feats = LITENPU_FEAT_SPATIAL2D;
    if (is_w4 || grp_quant) {
        feats |= LITENPU_FEAT_LOWBIT;
    }
    if (p->fused_lut || p->asym_w_zp ||
        p->in_dtype == LITENPU_DTYPE_UINT8 ||
        p->w_dtype == LITENPU_DTYPE_UINT8 ||
        p->out_dtype == LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    cmdb_record_features(b, feats);

    base_flags = litenpu_pack_flags_word(
        true, true, p->per_channel,
        (uint8_t)LITENPU_HW_OP_GEMM,
        (uint8_t)p->in_dtype, (uint8_t)p->w_dtype, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, p->asym_w_zp, grp_quant, true
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    ) | cmdb_pack_win_hi_bits(kh, kw, sh, sw);
    sp_cfg  = ((p->in_h & 0xFFFFu) << 16) | (p->in_w & 0xFFFFu);
    win_cfg = litenpu_pack_window_cfg_word(
        (uint8_t)kh, (uint8_t)kw, (uint8_t)sh, (uint8_t)sw,
        (uint8_t)dh, (uint8_t)dw, (uint8_t)grp_win_b
    );
    pad_cfg = litenpu_pack_pad_zp_cfg_word(p->pad_top, p->pad_left, 0u, (uint8_t)p->in_zp);

    sp_m_out = ((p->in_w * in_c_str) <= 2048u) && (n_tiles > 1u);
    sp_outer = sp_m_out ? m_tiles : n_tiles;
    sp_inner = sp_m_out ? n_tiles : m_tiles;

    for (bi = 0u; bi < batches; ++bi) {
        uint64_t in_frame_bytes  = (uint64_t)p->in_h * (uint64_t)p->in_w * (uint64_t)in_c_str;
        uint64_t out_frame_bytes = (uint64_t)p->out_h * (uint64_t)p->out_w * (uint64_t)out_c_str;
        litenpu_ptr_ref_t in_batch  = cmdb_ptr_add(p->input,  (uint64_t)bi * in_frame_bytes);
        litenpu_ptr_ref_t out_batch = cmdb_ptr_add(p->output, (uint64_t)bi * out_frame_bytes);
        bool first_sp = true;
        uint32_t outer;

        for (outer = 0u; outer < sp_outer; ++outer) {
            uint32_t inner;
            for (inner = 0u; inner < sp_inner; ++inner) {
                uint32_t mt    = sp_m_out ? outer : inner;
                uint32_t nt    = sp_m_out ? inner : outer;
                uint32_t m0    = mt * tm;
                uint32_t rem_m = m_logical - m0;
                uint32_t m_val = (rem_m < tm) ? rem_m : tm;
                uint32_t oh0   = m0 / p->out_w;
                uint32_t ow0   = m0 - (oh0 * p->out_w);
                litenpu_ptr_ref_t w_nt   = cmdb_ptr_add(p->weights,  (uint64_t)nt * nt_w_bytes);
                litenpu_ptr_ref_t epi_nt = cmdb_ptr_add(p->epilogue, (uint64_t)nt * epi_nt_step);
                litenpu_ptr_ref_t out_mn = cmdb_ptr_add(out_batch,   ((uint64_t)m0 * (uint64_t)out_c_str) + ((uint64_t)nt * (uint64_t)tn));
                cmdb_operand_t ops[5];
                uint32_t offs[5];
                uint32_t q_flags;
                litenpu_hw_tile_desc_t d;
                int rc;

                ops[0].ref  = in_batch;
                ops[0].span = in_frame_bytes;
                ops[1].ref  = w_nt;
                ops[1].span = nt_w_bytes;
                ops[2].ref  = epi_nt;
                ops[2].span = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                ops[3].ref  = out_mn;
                ops[3].span = ((uint64_t)(m_val - 1u) * (uint64_t)out_c_str) + (uint64_t)tn;
                ops[4].ref  = p->fused_lut ? p->lut : litenpu_ptr_null();
                ops[4].span = p->fused_lut ? (uint64_t)LITENPU_LUT_BYTES : 0ULL;

                rc = cmdb_prepare_window_and_relocate(b, ops, 5u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                q_flags = quant_w | (first_sp ? LITENPU_QUANT_SP_CACHE_RESET : 0u);
                first_sp = false;
                if (cmdb_check_reuse_epi(b, epi_nt, LITENPU_EPI_MODE_STD)) {
                    q_flags |= LITENPU_QUANT_REUSE_EPI;
                }
                cmdb_update_epi_cache(b, epi_nt, LITENPU_EPI_MODE_STD);

                if (p->fused_lut) {
                    if (cmdb_check_reuse_lut(b, p->lut)) {
                        q_flags |= LITENPU_QUANT_REUSE_LUT;
                    }
                    cmdb_update_lut_cache(b, p->lut);
                }

                d.flags          = base_flags | ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = offs[0];
                d.weight_base    = offs[1];
                d.epi_base       = offs[2];
                d.out_base       = offs[3];
                d.in_row_stride  = in_c_str;
                d.out_row_stride = out_c_str;
                d.k_len          = k_padded;
                d.quant_cfg      = q_flags;
                d.in2_base       = ((ow0 & 0xFFFFu) << 16) | (c_blks & 0xFFFFu);
                d.in2_stride     = p->fused_lut ? offs[4] : 0u;
                d.spatial_cfg    = sp_cfg;
                d.window_cfg     = win_cfg;
                d.pad_zp_cfg     = pad_cfg;
                d.tile_coord     = ((p->out_w & 0xFFFFu) << 16) | (oh0 & 0xFFFFu);
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id,
                    ops[1].ref.space_id,
                    ops[2].ref.space_id,
                    ops[3].ref.space_id,
                    0u, /* Strict scalar gating: in2_base holds (ow0 << 16) | c_blks */
                    p->fused_lut ? ops[4].ref.space_id : 0u,
                    0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 3. Depthwise 2D Convolution (`HWOpMode.DW_CONV`) --------------------------------------------- */

int litenpu_emit_dwconv2d(litenpu_cmd_builder_t *b, const litenpu_dwconv2d_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t batches;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    uint32_t in_c_str;
    uint32_t out_c_str;
    uint32_t n_padded;
    uint32_t m_logical;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint64_t w_nt_step;
    uint64_t epi_nt_step;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t sp_cfg;
    uint32_t win_cfg;
    uint32_t pad_cfg;
    uint32_t feats;
    uint32_t bi;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->weights.is_valid == 0u ||
        p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->fused_lut && p->lut.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->in_h == 0u || p->in_w == 0u || p->channels == 0u ||
        p->out_h == 0u || p->out_w == 0u ||
        p->kh == 0u || p->kw == 0u || p->kh > 31u || p->kw > 31u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (p->stride_h > 31u || p->stride_w > 31u || p->dilation_h > 15u || p->dilation_w > 15u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (p->in_h > 0xFFFFu || p->in_w > 0xFFFFu || p->out_w > 0xFFFFu || p->out_h > 0xFFFFu) {
        return cmdb_fail(b, LITENPU_ERR_BOUNDS);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->w_dtype) ||
        !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm          = cmdb_cap_tm(b);
    tn          = cmdb_cap_tn(b);
    batches     = (p->batch == 0u) ? 1u : p->batch;
    kh          = (uint32_t)p->kh;
    kw          = (uint32_t)p->kw;
    sh          = (p->stride_h == 0u) ? 1u : (uint32_t)p->stride_h;
    sw          = (p->stride_w == 0u) ? 1u : (uint32_t)p->stride_w;
    dh          = (p->dilation_h == 0u) ? 1u : (uint32_t)p->dilation_h;
    dw          = (p->dilation_w == 0u) ? 1u : (uint32_t)p->dilation_w;
    n_padded    = cmdb_align_up_u32(p->channels, tn);
    in_c_str    = (p->in_c_stride != 0u)  ? p->in_c_stride  : n_padded;
    out_c_str   = (p->out_c_stride != 0u) ? p->out_c_stride : n_padded;
    m_logical   = p->out_h * p->out_w;
    m_tiles     = (m_logical + tm - 1u) / tm;
    n_tiles     = n_padded / tn;
    w_nt_step   = (uint64_t)kh * (uint64_t)kw * (uint64_t)tn;
    epi_nt_step = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : 0ULL;

    feats = LITENPU_FEAT_SPATIAL2D;
    if (p->fused_lut || p->asym_w_zp ||
        p->in_dtype == LITENPU_DTYPE_UINT8 ||
        p->w_dtype == LITENPU_DTYPE_UINT8 ||
        p->out_dtype == LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    cmdb_record_features(b, feats);

    base_flags = litenpu_pack_flags_word(
        true, true, p->per_channel,
        (uint8_t)LITENPU_HW_OP_DW_CONV,
        (uint8_t)p->in_dtype, (uint8_t)p->w_dtype, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, p->asym_w_zp, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    ) | cmdb_pack_win_hi_bits(kh, kw, sh, sw);
    sp_cfg  = ((p->in_h & 0xFFFFu) << 16) | (p->in_w & 0xFFFFu);
    win_cfg = litenpu_pack_window_cfg_word(
        (uint8_t)kh, (uint8_t)kw, (uint8_t)sh, (uint8_t)sw,
        (uint8_t)dh, (uint8_t)dw, 0u
    );
    pad_cfg = litenpu_pack_pad_zp_cfg_word(p->pad_top, p->pad_left, 0u, (uint8_t)p->in_zp);

    for (bi = 0u; bi < batches; ++bi) {
        uint64_t in_frame_bytes  = (uint64_t)p->in_h * (uint64_t)p->in_w * (uint64_t)in_c_str;
        uint64_t out_frame_bytes = (uint64_t)p->out_h * (uint64_t)p->out_w * (uint64_t)out_c_str;
        litenpu_ptr_ref_t in_batch  = cmdb_ptr_add(p->input,  (uint64_t)bi * in_frame_bytes);
        litenpu_ptr_ref_t out_batch = cmdb_ptr_add(p->output, (uint64_t)bi * out_frame_bytes);
        uint32_t nt;

        for (nt = 0u; nt < n_tiles; ++nt) {
            litenpu_ptr_ref_t in_nt  = cmdb_ptr_add(in_batch,    (uint64_t)nt * (uint64_t)tn);
            litenpu_ptr_ref_t w_nt   = cmdb_ptr_add(p->weights,  (uint64_t)nt * w_nt_step);
            litenpu_ptr_ref_t epi_nt = cmdb_ptr_add(p->epilogue, (uint64_t)nt * epi_nt_step);
            uint32_t mt;

            for (mt = 0u; mt < m_tiles; ++mt) {
                uint32_t m0    = mt * tm;
                uint32_t rem_m = m_logical - m0;
                uint32_t m_val = (rem_m < tm) ? rem_m : tm;
                uint32_t oh0   = m0 / p->out_w;
                uint32_t ow0   = m0 - (oh0 * p->out_w);
                litenpu_ptr_ref_t out_mn = cmdb_ptr_add(out_batch, ((uint64_t)m0 * (uint64_t)out_c_str) + ((uint64_t)nt * (uint64_t)tn));
                cmdb_operand_t ops[5];
                uint32_t offs[5];
                uint32_t q_flags;
                litenpu_hw_tile_desc_t d;
                int rc;

                ops[0].ref  = in_nt;
                ops[0].span = in_frame_bytes - ((uint64_t)nt * (uint64_t)tn);
                ops[1].ref  = w_nt;
                ops[1].span = w_nt_step;
                ops[2].ref  = epi_nt;
                ops[2].span = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                ops[3].ref  = out_mn;
                ops[3].span = ((uint64_t)(m_val - 1u) * (uint64_t)out_c_str) + (uint64_t)tn;
                ops[4].ref  = p->fused_lut ? p->lut : litenpu_ptr_null();
                ops[4].span = p->fused_lut ? (uint64_t)LITENPU_LUT_BYTES : 0ULL;

                rc = cmdb_prepare_window_and_relocate(b, ops, 5u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                q_flags = quant_w |
                          ((nt == 0u && mt == 0u) ? LITENPU_QUANT_SP_CACHE_RESET : 0u);
                if (cmdb_check_reuse_epi(b, epi_nt, LITENPU_EPI_MODE_STD)) {
                    q_flags |= LITENPU_QUANT_REUSE_EPI;
                }
                cmdb_update_epi_cache(b, epi_nt, LITENPU_EPI_MODE_STD);

                if (p->fused_lut) {
                    if (cmdb_check_reuse_lut(b, p->lut)) {
                        q_flags |= LITENPU_QUANT_REUSE_LUT;
                    }
                    cmdb_update_lut_cache(b, p->lut);
                }

                d.flags          = base_flags | ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = offs[0];
                d.weight_base    = offs[1];
                d.epi_base       = offs[2];
                d.out_base       = offs[3];
                d.in_row_stride  = in_c_str;
                d.out_row_stride = out_c_str;
                d.k_len          = tn;
                d.quant_cfg      = q_flags;
                d.in2_base       = (ow0 & 0xFFFFu) << 16;
                d.in2_stride     = p->fused_lut ? offs[4] : 0u;
                d.spatial_cfg    = sp_cfg;
                d.window_cfg     = win_cfg;
                d.pad_zp_cfg     = pad_cfg;
                d.tile_coord     = ((p->out_w & 0xFFFFu) << 16) | (oh0 & 0xFFFFu);
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id,
                    ops[1].ref.space_id,
                    ops[2].ref.space_id,
                    ops[3].ref.space_id,
                    0u, /* Strict scalar gating: in2_base holds (ow0 << 16) */
                    p->fused_lut ? ops[4].ref.space_id : 0u,
                    0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 4. 2D Spatial Pooling (`MAXPOOL2D`, `AVGPOOL2D`, `GLOBAL_AVGPOOL2D`) ------------------------- */

int litenpu_emit_pool2d(litenpu_cmd_builder_t *b, const litenpu_pool2d_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t batches;
    uint8_t  hw_op;
    uint8_t  aux_b;
    bool     bypass_epi;
    uint32_t sh;
    uint32_t sw;
    uint32_t in_c_str;
    uint32_t out_c_str;
    uint32_t n_padded;
    uint32_t m_logical;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t sp_cfg;
    uint32_t win_cfg;
    uint32_t pad_cfg;
    uint32_t feats;
    uint32_t bi;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    bypass_epi = (!p->is_avgpool && p->pool_bypass);
    if (p->input.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (!bypass_epi && p->epilogue.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->fused_lut && p->lut.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->in_h == 0u || p->in_w == 0u || p->channels == 0u ||
        p->out_h == 0u || p->out_w == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!p->is_global_pool && (p->kh == 0u || p->kw == 0u || p->kh > 31u || p->kw > 31u)) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (p->stride_h > 31u || p->stride_w > 31u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (p->in_h > 0xFFFFu || p->in_w > 0xFFFFu || p->out_w > 0xFFFFu || p->out_h > 0xFFFFu) {
        return cmdb_fail(b, LITENPU_ERR_BOUNDS);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm        = cmdb_cap_tm(b);
    tn        = cmdb_cap_tn(b);
    batches   = (p->batch == 0u) ? 1u : p->batch;
    hw_op     = p->is_avgpool ? (uint8_t)LITENPU_HW_OP_AVGPOOL : (uint8_t)LITENPU_HW_OP_MAXPOOL;
    aux_b     = 0u;
    if (p->is_global_pool) {
        aux_b |= (uint8_t)LITENPU_SPATIAL_AUX_GLOBAL_POOL;
    }
    if (p->is_avgpool) {
        if (!p->is_global_pool && p->exclude_pad) {
            aux_b |= (uint8_t)LITENPU_SPATIAL_AUX_EXCLUDE_PAD;
        }
    } else if (p->pool_bypass) {
        aux_b |= (uint8_t)LITENPU_SPATIAL_AUX_POOL_BYPASS;
    }

    sh        = (p->stride_h == 0u) ? 1u : (uint32_t)p->stride_h;
    sw        = (p->stride_w == 0u) ? 1u : (uint32_t)p->stride_w;
    n_padded  = cmdb_align_up_u32(p->channels, tn);
    in_c_str  = (p->in_c_stride != 0u)  ? p->in_c_stride  : n_padded;
    out_c_str = (p->out_c_stride != 0u) ? p->out_c_stride : n_padded;
    m_logical = p->out_h * p->out_w;
    m_tiles   = (m_logical + tm - 1u) / tm;
    n_tiles   = n_padded / tn;

    feats = LITENPU_FEAT_SPATIAL2D;
    if (p->fused_lut || p->in_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    cmdb_record_features(b, feats);

    base_flags = litenpu_pack_flags_word(
        true, true, false,
        hw_op,
        (uint8_t)p->in_dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, false, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    ) | cmdb_pack_win_hi_bits(
        p->is_global_pool ? 0u : (uint32_t)p->kh,
        p->is_global_pool ? 0u : (uint32_t)p->kw,
        sh,
        sw
    );
    sp_cfg  = ((p->in_h & 0xFFFFu) << 16) | (p->in_w & 0xFFFFu);
    win_cfg = litenpu_pack_window_cfg_word(
        p->kh, p->kw, (uint8_t)sh, (uint8_t)sw, 1u, 1u, aux_b
    );
    pad_cfg = litenpu_pack_pad_zp_cfg_word(p->pad_top, p->pad_left, 0u, (uint8_t)p->in_zp);

    for (bi = 0u; bi < batches; ++bi) {
        uint64_t in_frame_bytes  = (uint64_t)p->in_h * (uint64_t)p->in_w * (uint64_t)in_c_str;
        uint64_t out_frame_bytes = (uint64_t)p->out_h * (uint64_t)p->out_w * (uint64_t)out_c_str;
        litenpu_ptr_ref_t in_batch  = cmdb_ptr_add(p->input,  (uint64_t)bi * in_frame_bytes);
        litenpu_ptr_ref_t out_batch = cmdb_ptr_add(p->output, (uint64_t)bi * out_frame_bytes);
        uint32_t nt;

        for (nt = 0u; nt < n_tiles; ++nt) {
            litenpu_ptr_ref_t in_nt = cmdb_ptr_add(in_batch, (uint64_t)nt * (uint64_t)tn);
            uint32_t mt;

            for (mt = 0u; mt < m_tiles; ++mt) {
                uint32_t m0    = mt * tm;
                uint32_t rem_m = m_logical - m0;
                uint32_t m_val = (rem_m < tm) ? rem_m : tm;
                uint32_t oh0   = m0 / p->out_w;
                uint32_t ow0   = m0 - (oh0 * p->out_w);
                litenpu_ptr_ref_t out_mn = cmdb_ptr_add(out_batch, ((uint64_t)m0 * (uint64_t)out_c_str) + ((uint64_t)nt * (uint64_t)tn));
                cmdb_operand_t ops[4];
                uint32_t offs[4];
                uint32_t q_flags;
                litenpu_hw_tile_desc_t d;
                int rc;

                ops[0].ref  = in_nt;
                ops[0].span = in_frame_bytes - ((uint64_t)nt * (uint64_t)tn);
                ops[1].ref  = bypass_epi ? litenpu_ptr_null() : p->epilogue;
                ops[1].span = bypass_epi ? 0ULL : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                ops[2].ref  = out_mn;
                ops[2].span = ((uint64_t)(m_val - 1u) * (uint64_t)out_c_str) + (uint64_t)tn;
                ops[3].ref  = p->fused_lut ? p->lut : litenpu_ptr_null();
                ops[3].span = p->fused_lut ? (uint64_t)LITENPU_LUT_BYTES : 0ULL;

                rc = cmdb_prepare_window_and_relocate(b, ops, 4u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                q_flags = quant_w |
                          ((nt == 0u && mt == 0u) ? LITENPU_QUANT_SP_CACHE_RESET : 0u);
                if (!bypass_epi) {
                    if (cmdb_check_reuse_epi(b, p->epilogue, LITENPU_EPI_MODE_STD)) {
                        q_flags |= LITENPU_QUANT_REUSE_EPI;
                    }
                    cmdb_update_epi_cache(b, p->epilogue, LITENPU_EPI_MODE_STD);
                }
                if (p->fused_lut) {
                    if (cmdb_check_reuse_lut(b, p->lut)) {
                        q_flags |= LITENPU_QUANT_REUSE_LUT;
                    }
                    cmdb_update_lut_cache(b, p->lut);
                }

                d.flags          = base_flags | ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = offs[0];
                d.weight_base    = 0u;
                d.epi_base       = bypass_epi ? 0u : offs[1];
                d.out_base       = offs[2];
                d.in_row_stride  = in_c_str;
                d.out_row_stride = out_c_str;
                d.k_len          = tn;
                d.quant_cfg      = q_flags;
                d.in2_base       = (ow0 & 0xFFFFu) << 16;
                d.in2_stride     = p->fused_lut ? offs[3] : 0u;
                d.spatial_cfg    = sp_cfg;
                d.window_cfg     = win_cfg;
                d.pad_zp_cfg     = pad_cfg;
                d.tile_coord     = ((p->out_w & 0xFFFFu) << 16) | (oh0 & 0xFFFFu);
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id,
                    0u,
                    bypass_epi ? 0u : ops[1].ref.space_id,
                    ops[2].ref.space_id,
                    0u, /* Strict scalar gating: in2_base holds (ow0 << 16) */
                    p->fused_lut ? ops[3].ref.space_id : 0u,
                    0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 5. Dynamic Batched MatMul (`BMM_DYN`: MHA, MQA, and GQA) ------------------------------------- */

int litenpu_emit_bmm(litenpu_cmd_builder_t *b, const litenpu_bmm_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;
    uint32_t dma_b;
    uint32_t batches;
    uint32_t k_padded;
    uint32_t n_padded;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t a_row_str;
    uint32_t b_row_str;
    uint32_t out_row_str;
    uint32_t s1_m1_str;
    uint64_t a_b_str;
    uint64_t b_b_str;
    uint64_t out_b_str;
    uint32_t b_rows;
    uint32_t max_k;
    uint32_t k_step_max;
    uint64_t epi_nt_step;
    uint32_t pad_zp_word;
    uint32_t base_flags;
    uint32_t quant_w;
    uint8_t  epi_mode;
    uint32_t feats;
    uint32_t bi;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->a.is_valid == 0u || p->b.is_valid == 0u ||
        p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->fused_lut && p->lut.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->m == 0u || p->n == 0u || p->k == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!cmdb_is_8bit_dtype(p->a_dtype) || !cmdb_is_8bit_dtype(p->b_dtype) ||
        !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm          = cmdb_cap_tm(b);
    tn          = cmdb_cap_tn(b);
    tk          = cmdb_cap_tk(b);
    dma_b       = cmdb_cap_dma_bytes(b);
    batches     = (p->batch == 0u) ? 1u : p->batch;
    k_padded    = cmdb_align_up_u32(p->k, tk);
    n_padded    = cmdb_align_up_u32(p->n, tn);
    m_tiles     = (p->m + tm - 1u) / tm;
    n_tiles     = n_padded / tn;
    a_row_str   = (p->a_row_stride != 0u)   ? p->a_row_stride   : cmdb_align_up_u32(p->k, dma_b);
    b_row_str   = (p->b_row_stride != 0u)   ? p->b_row_stride   : cmdb_align_up_u32(p->transpose_b ? p->k : p->n, dma_b);
    out_row_str = (p->out_row_stride != 0u) ? p->out_row_stride : n_padded;
    s1_m1_str   = cmdb_align_up_u32(a_row_str, dma_b);
    b_rows      = p->transpose_b ? n_padded : k_padded;
    a_b_str     = (p->a_batch_stride_bytes != 0ULL)   ? p->a_batch_stride_bytes   : ((uint64_t)p->m * (uint64_t)a_row_str);
    b_b_str     = (p->b_batch_stride_bytes != 0ULL)   ? p->b_batch_stride_bytes   : ((uint64_t)b_rows * (uint64_t)b_row_str);
    out_b_str   = (p->out_batch_stride_bytes != 0ULL) ? p->out_batch_stride_bytes : ((uint64_t)p->m * (uint64_t)out_row_str);

    max_k      = (b->max_k_chunk == 0u) ? 65536u : b->max_k_chunk;
    k_step_max = (max_k / tk) * tk;
    if (k_step_max < tk) {
        k_step_max = tk;
    }

    epi_nt_step = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : 0ULL;
    pad_zp_word = ((uint32_t)(uint8_t)p->a_zp) | (((uint32_t)(uint8_t)p->b_zp) << 8);
    epi_mode    = p->per_channel ? LITENPU_EPI_MODE_STD : LITENPU_EPI_MODE_BMM_SCALAR;

    feats = LITENPU_FEAT_TRANSFORMER;
    if (p->fused_lut || p->a_dtype == LITENPU_DTYPE_UINT8 ||
        p->b_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) {
        feats |= LITENPU_FEAT_POINTWISE;
    }
    cmdb_record_features(b, feats);

    base_flags = litenpu_pack_flags_word(
        false, false, p->per_channel,
        (uint8_t)LITENPU_HW_OP_BMM_DYN,
        (uint8_t)p->a_dtype, (uint8_t)p->b_dtype, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, false, p->transpose_b, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );

    for (bi = 0u; bi < batches; ++bi) {
        uint32_t b_head = p->broadcast_b
            ? 0u
            : ((p->kv_head_repeat > 1u) ? (bi / p->kv_head_repeat) : bi);
        litenpu_ptr_ref_t a_mat = cmdb_ptr_add(p->a,      (uint64_t)bi     * a_b_str);
        litenpu_ptr_ref_t b_mat = cmdb_ptr_add(p->b,      (uint64_t)b_head * b_b_str);
        litenpu_ptr_ref_t c_mat = cmdb_ptr_add(p->output, (uint64_t)bi     * out_b_str);
        uint32_t nt;

        for (nt = 0u; nt < n_tiles; ++nt) {
            uint32_t rem_n  = (p->n > (nt * tn)) ? (p->n - (nt * tn)) : 0u;
            uint32_t n_val  = (rem_n < tn) ? rem_n : 0u;
            uint32_t eff_n  = (n_val == 0u) ? tn : n_val;
            litenpu_ptr_ref_t epi_nt = cmdb_ptr_add(p->epilogue, (uint64_t)nt * epi_nt_step);
            uint32_t mt;

            for (mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m   = p->m - (mt * tm);
                uint32_t m_val   = (rem_m < tm) ? rem_m : tm;
                uint32_t m_field = (m_val == tm) ? 0u : ((m_val & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                uint32_t in_str  = (m_val > 1u) ? a_row_str : s1_m1_str;
                litenpu_ptr_ref_t c_tile = cmdb_ptr_add(c_mat, ((uint64_t)mt * (uint64_t)tm * (uint64_t)out_row_str) + ((uint64_t)nt * (uint64_t)tn));
                uint32_t k_off;

                for (k_off = 0u; k_off < k_padded; k_off += k_step_max) {
                    uint32_t k_rem   = k_padded - k_off;
                    uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;
                    bool     is_init = (k_off == 0u);
                    bool     is_out  = ((k_off + k_chunk) >= k_padded);
                    uint32_t k_val   = (p->k < (k_off + k_chunk))
                        ? ((p->k > k_off) ? (p->k - k_off) : 0u)
                        : 0u;
                    litenpu_ptr_ref_t a_tile = cmdb_ptr_add(a_mat, ((uint64_t)mt * (uint64_t)tm * (uint64_t)a_row_str) + (uint64_t)k_off);
                    litenpu_ptr_ref_t b_tile = p->transpose_b
                        ? cmdb_ptr_add(b_mat, ((uint64_t)nt * (uint64_t)tn * (uint64_t)b_row_str) + (uint64_t)k_off)
                        : cmdb_ptr_add(b_mat, ((uint64_t)k_off * (uint64_t)b_row_str) + ((uint64_t)nt * (uint64_t)tn));
                    uint64_t b_span  = p->transpose_b
                        ? ((uint64_t)eff_n * (uint64_t)b_row_str)
                        : ((uint64_t)k_chunk * (uint64_t)b_row_str);
                    cmdb_operand_t ops[5];
                    uint32_t offs[5];
                    uint32_t q_flags;
                    uint8_t  w_sp;
                    uint8_t  epi_sp;
                    uint8_t  out_sp;
                    litenpu_hw_tile_desc_t d;
                    int rc;

                    ops[0].ref  = a_tile;
                    ops[0].span = (uint64_t)m_val * (uint64_t)in_str;
                    ops[1].ref  = b_tile;
                    ops[1].span = b_span;
                    if (is_out && p->fused_lut) {
                        ops[2].ref  = p->lut;
                        ops[2].span = (uint64_t)LITENPU_LUT_BYTES;
                    } else {
                        ops[2].ref  = litenpu_ptr_null();
                        ops[2].span = 0ULL;
                    }
                    if (is_out) {
                        ops[3].ref  = epi_nt;
                        ops[3].span = p->per_channel ? ((uint64_t)tn * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES) : (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                        ops[4].ref  = c_tile;
                        ops[4].span = (uint64_t)m_val * (uint64_t)out_row_str;
                    } else {
                        ops[3].ref  = litenpu_ptr_null();
                        ops[3].span = 0ULL;
                        ops[4].ref  = litenpu_ptr_null();
                        ops[4].span = 0ULL;
                    }

                    rc = cmdb_prepare_window_and_relocate(b, ops, 5u, offs);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }

                    q_flags = quant_w;
                    if (is_out) {
                        if (cmdb_check_reuse_epi(b, epi_nt, epi_mode)) {
                            q_flags |= LITENPU_QUANT_REUSE_EPI;
                        }
                        cmdb_update_epi_cache(b, epi_nt, epi_mode);

                        if (p->fused_lut) {
                            if (cmdb_check_reuse_lut(b, p->lut)) {
                                q_flags |= LITENPU_QUANT_REUSE_LUT;
                            }
                            cmdb_update_lut_cache(b, p->lut);
                        }
                    }

                    w_sp   = (is_out && p->fused_lut) ? (uint8_t)(p->lut.space_id & LITENPU_W15_SPACE_MASK) : 0u;
                    epi_sp = is_out ? (uint8_t)(epi_nt.space_id & LITENPU_W15_SPACE_MASK) : 0u;
                    out_sp = is_out ? (uint8_t)(c_tile.space_id & LITENPU_W15_SPACE_MASK) : 0u;

                    d.flags          = base_flags | m_field |
                                       (is_init ? LITENPU_FLAG_ACCUM_INIT : 0u) |
                                       (is_out  ? LITENPU_FLAG_ACCUM_OUT  : 0u);
                    d.in_base        = offs[0];
                    d.weight_base    = (is_out && p->fused_lut) ? offs[2] : 0u;
                    d.epi_base       = offs[3];
                    d.out_base       = offs[4];
                    d.in_row_stride  = in_str;
                    d.out_row_stride = out_row_str;
                    d.k_len          = k_chunk;
                    d.quant_cfg      = q_flags;
                    d.in2_base       = offs[1];
                    d.in2_stride     = b_row_str;
                    d.spatial_cfg    = k_val;
                    d.window_cfg     = 0u;
                    d.pad_zp_cfg     = pad_zp_word;
                    d.tile_coord     = n_val;
                    d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                        ops[0].ref.space_id,
                        w_sp,
                        epi_sp,
                        out_sp,
                        ops[1].ref.space_id,
                        0u, /* BMM_DYN routes LUT via weight_base / w_sp; in2_stride is b_row_str */
                        0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                    );

                    rc = cmdb_append_desc(b, &d, NULL);
                    if (rc != LITENPU_OK) {
                        return rc;
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 6. 2D Matrix Transpose (`[B, M, N] -> [B, N, M]`) -------------------------------------------- */

int litenpu_emit_transpose2d(litenpu_cmd_builder_t *b, const litenpu_transpose2d_params_t *p)
{
    uint32_t tm;
    uint32_t tn;
    uint32_t dma_b;
    uint32_t batches;
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t in_str;
    uint32_t out_str;
    uint64_t in_b_str;
    uint64_t out_b_str;
    uint32_t base_flags;
    uint32_t pad_w;
    uint32_t bi;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->m == 0u || p->n == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!cmdb_is_8bit_dtype(p->dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    tm        = cmdb_cap_tm(b);
    tn        = cmdb_cap_tn(b);
    dma_b     = cmdb_cap_dma_bytes(b);
    batches   = (p->batch == 0u) ? 1u : p->batch;
    m_tiles   = (p->m + tm - 1u) / tm;
    n_tiles   = (p->n + tn - 1u) / tn;
    in_str    = (p->in_row_stride != 0u)  ? p->in_row_stride  : cmdb_align_up_u32(p->n, dma_b);
    out_str   = (p->out_row_stride != 0u) ? p->out_row_stride : cmdb_align_up_u32(p->m, tm);
    in_b_str  = (p->in_batch_stride_bytes != 0ULL)  ? p->in_batch_stride_bytes  : ((uint64_t)p->m * (uint64_t)in_str);
    out_b_str = (p->out_batch_stride_bytes != 0ULL) ? p->out_batch_stride_bytes : ((uint64_t)p->n * (uint64_t)out_str);

    cmdb_record_features(b, LITENPU_FEAT_TRANSFORMER |
        ((p->dtype == LITENPU_DTYPE_UINT8) ? LITENPU_FEAT_POINTWISE : 0u));

    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D,
        (uint8_t)p->dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->dtype,
        false, false, false, false
    );
    pad_w = (uint32_t)(uint8_t)p->pad_zp;

    for (bi = 0u; bi < batches; ++bi) {
        litenpu_ptr_ref_t b_src = cmdb_ptr_add(p->input,  (uint64_t)bi * in_b_str);
        litenpu_ptr_ref_t b_dst = cmdb_ptr_add(p->output, (uint64_t)bi * out_b_str);
        uint32_t nt;

        for (nt = 0u; nt < n_tiles; ++nt) {
            uint32_t rem_n  = p->n - (nt * tn);
            uint32_t eff_n  = (rem_n < tn) ? rem_n : 0u;
            uint32_t span_n = (eff_n == 0u) ? tn : eff_n;
            litenpu_ptr_ref_t dst_nt = cmdb_ptr_add(b_dst, (uint64_t)nt * (uint64_t)tn * (uint64_t)out_str);
            uint32_t mt;

            for (mt = 0u; mt < m_tiles; ++mt) {
                uint32_t rem_m  = p->m - (mt * tm);
                uint32_t eff_m  = (rem_m < tm) ? rem_m : 0u;
                uint32_t span_m = (eff_m == 0u) ? tm : eff_m;
                cmdb_operand_t ops[2];
                uint32_t offs[2];
                litenpu_hw_tile_desc_t d;
                int rc;

                ops[0].ref  = cmdb_ptr_add(b_src, ((uint64_t)mt * (uint64_t)tm * (uint64_t)in_str) + ((uint64_t)nt * (uint64_t)tn));
                ops[0].span = (uint64_t)span_m * (uint64_t)in_str;
                ops[1].ref  = cmdb_ptr_add(dst_nt, (uint64_t)mt * (uint64_t)tm);
                ops[1].span = (uint64_t)span_n * (uint64_t)out_str;

                rc = cmdb_prepare_window_and_relocate(b, ops, 2u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                d.flags          = base_flags | ((eff_m & LITENPU_FLAG_M_VALID_MASK) << LITENPU_FLAG_M_VALID_SHIFT);
                d.in_base        = offs[0];
                d.weight_base    = 0u;
                d.epi_base       = 0u;
                d.out_base       = offs[1];
                d.in_row_stride  = in_str;
                d.out_row_stride = out_str;
                d.k_len          = 0u;
                d.quant_cfg      = 0u;
                d.in2_base       = 0u;
                d.in2_stride     = 0u;
                d.spatial_cfg    = 0u;
                d.window_cfg     = 0u;
                d.pad_zp_cfg     = pad_w;
                d.tile_coord     = eff_n;
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id, 0u, 0u, ops[1].ref.space_id,
                    0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    }
    return LITENPU_OK;
}

/* 7. Pointwise Elementwise (`ELEMWISE_ADD` / `ELEMWISE_MUL`) ---------------------------------- */

int litenpu_emit_elemwise(litenpu_cmd_builder_t *b, const litenpu_elemwise_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t s2_str;
    uint32_t dst_str;
    uint8_t  hw_op;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t pad_zp;
    uint64_t epi_span;
    litenpu_ptr_ref_t hw_lut_ref;
    uint32_t r0;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->in1.is_valid == 0u || p->in2.is_valid == 0u ||
        p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->channels == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }
    if (!cmdb_is_8bit_dtype(p->in1_dtype) || !cmdb_is_8bit_dtype(p->in2_dtype) ||
        !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    dma_b     = cmdb_cap_dma_bytes(b);
    num_rows  = (p->num_rows == 0u) ? 1u : p->num_rows;
    row_bytes = cmdb_align_up_u32(p->channels, dma_b);
    s1_str    = (p->in1_row_stride != 0u) ? p->in1_row_stride : row_bytes;
    s2_str    = (p->in2_row_stride != 0u) ? p->in2_row_stride : row_bytes;
    dst_str   = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;
    hw_op     = p->is_mul ? (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL : (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD;

    cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

    base_flags = litenpu_pack_flags_word(
        false, false, false,
        hw_op,
        (uint8_t)p->in1_dtype, (uint8_t)p->in2_dtype, 0u, (uint8_t)p->out_dtype,
        p->fused_lut, false, p->broadcast_in2, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );
    pad_zp = ((uint32_t)(uint8_t)p->in1_zp) | (((uint32_t)(uint8_t)p->in2_zp) << 8);

    /* Hardware `ELEMWISE` loads fused 256B LUT from `epi_base + 64`; `in2_stride` holds `s2_str`. */
    epi_span   = p->fused_lut
        ? (64ULL + (uint64_t)LITENPU_LUT_BYTES)
        : (p->is_mul ? (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES : (2ULL * (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES));
    hw_lut_ref = cmdb_ptr_add(p->epilogue, 64ULL);

    for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
        uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
            ? LITENPU_CMD_MAX_STREAM_ROWS
            : (num_rows - r0);
        cmdb_operand_t ops[4];
        uint32_t offs[4];
        uint32_t q_flags;
        litenpu_hw_tile_desc_t d;
        int rc;

        ops[0].ref  = cmdb_ptr_add(p->in1, (uint64_t)r0 * (uint64_t)s1_str);
        ops[0].span = (uint64_t)r_chunk * (uint64_t)s1_str;
        ops[1].ref  = cmdb_ptr_add(p->in2, p->broadcast_in2 ? 0ULL : ((uint64_t)r0 * (uint64_t)s2_str));
        ops[1].span = (p->broadcast_in2 ? 1ULL : (uint64_t)r_chunk) * (uint64_t)s2_str;
        ops[2].ref  = p->epilogue;
        ops[2].span = epi_span;
        ops[3].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
        ops[3].span = (uint64_t)r_chunk * (uint64_t)dst_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 4u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        q_flags = quant_w;
        if (cmdb_check_reuse_epi(b, p->epilogue, LITENPU_EPI_MODE_POINTWISE)) {
            q_flags |= LITENPU_QUANT_REUSE_EPI;
        }
        cmdb_update_epi_cache(b, p->epilogue, LITENPU_EPI_MODE_POINTWISE);

        if (p->fused_lut) {
            if (cmdb_check_reuse_lut(b, hw_lut_ref)) {
                q_flags |= LITENPU_QUANT_REUSE_LUT;
            }
            cmdb_update_lut_cache(b, hw_lut_ref);
        }

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = offs[2];
        d.out_base       = offs[3];
        d.in_row_stride  = s1_str;
        d.out_row_stride = dst_str;
        d.k_len          = row_bytes;
        d.quant_cfg      = q_flags;
        d.in2_base       = offs[1];
        d.in2_stride     = s2_str;
        d.spatial_cfg    = r_chunk;
        d.window_cfg     = 0u;
        d.pad_zp_cfg     = pad_zp;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id,
            0u,
            ops[2].ref.space_id,
            ops[3].ref.space_id,
            ops[1].ref.space_id,
            0u, /* Strict scalar gating: in2_stride holds s2_str */
            0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        rc = cmdb_append_desc(b, &d, NULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* 8. Standalone 256-Byte Programmable Activation Lookup Table (`LUT_ACT`) ---------------------- */

int litenpu_emit_lut_act(litenpu_cmd_builder_t *b, const litenpu_lut_act_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t dst_str;
    uint32_t base_flags;
    uint32_t r0;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->lut.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->channels == 0u) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    dma_b     = cmdb_cap_dma_bytes(b);
    num_rows  = (p->num_rows == 0u) ? 1u : p->num_rows;
    row_bytes = cmdb_align_up_u32(p->channels, dma_b);
    s1_str    = (p->in_row_stride != 0u)  ? p->in_row_stride  : row_bytes;
    dst_str   = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;

    cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_LUT_ACT,
        0u, 0u, 0u, 0u,
        false, false, false, false
    );

    for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
        uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
            ? LITENPU_CMD_MAX_STREAM_ROWS
            : (num_rows - r0);
        cmdb_operand_t ops[3];
        uint32_t offs[3];
        uint32_t q_flags = 0u;
        litenpu_hw_tile_desc_t d;
        int rc;

        ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)r0 * (uint64_t)s1_str);
        ops[0].span = (uint64_t)r_chunk * (uint64_t)s1_str;
        ops[1].ref  = p->lut;
        ops[1].span = (uint64_t)LITENPU_LUT_BYTES;
        ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
        ops[2].span = (uint64_t)r_chunk * (uint64_t)dst_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        if (cmdb_check_reuse_lut(b, p->lut)) {
            q_flags |= LITENPU_QUANT_REUSE_LUT;
        }
        cmdb_update_lut_cache(b, p->lut);

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = 0u;
        d.out_base       = offs[2];
        d.in_row_stride  = s1_str;
        d.out_row_stride = dst_str;
        d.k_len          = row_bytes;
        d.quant_cfg      = q_flags;
        d.in2_base       = 0u;
        d.in2_stride     = offs[1];
        d.spatial_cfg    = r_chunk;
        d.window_cfg     = 0u;
        d.pad_zp_cfg     = 0u;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id,
            0u,
            0u,
            ops[2].ref.space_id,
            0u,
            ops[1].ref.space_id,
            0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        rc = cmdb_append_desc(b, &d, NULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* 9. Row Normalization (`LAYERNORM` / `RMSNORM`) ----------------------------------------------- */

int litenpu_emit_norm(litenpu_cmd_builder_t *b, const litenpu_norm_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t dst_str;
    uint8_t  hw_op;
    uint32_t base_flags;
    uint32_t quant_w;
    uint32_t pad_zp;
    uint64_t epi_span;
    uint32_t r0;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->c_valid == 0u || p->c_valid > LITENPU_CMD_MAX_NORM_BYTES) {
        return cmdb_fail(b, LITENPU_ERR_BOUNDS);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    dma_b     = cmdb_cap_dma_bytes(b);
    num_rows  = (p->num_rows == 0u) ? 1u : p->num_rows;
    row_bytes = (p->row_bytes != 0u) ? p->row_bytes : cmdb_align_up_u32(p->c_valid, dma_b);
    if (row_bytes == 0u || row_bytes > LITENPU_CMD_MAX_NORM_BYTES ||
        (row_bytes % dma_b) != 0u || p->c_valid > row_bytes) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    s1_str   = (p->in_row_stride != 0u)  ? p->in_row_stride  : row_bytes;
    dst_str  = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;
    hw_op    = p->is_rmsnorm ? (uint8_t)LITENPU_HW_OP_RMSNORM : (uint8_t)LITENPU_HW_OP_LAYERNORM;
    epi_span = (1ULL + (p->per_channel ? (uint64_t)p->c_valid : 1ULL)) *
               (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;

    cmdb_record_features(b, LITENPU_FEAT_TRANSFORMER |
        ((p->in_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) ? LITENPU_FEAT_POINTWISE : 0u));

    base_flags = litenpu_pack_flags_word(
        false, false, p->per_channel,
        hw_op,
        (uint8_t)p->in_dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->out_dtype,
        false, false, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );
    pad_zp = (uint32_t)(uint8_t)p->in_zp;

    for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
        uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
            ? LITENPU_CMD_MAX_STREAM_ROWS
            : (num_rows - r0);
        uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
        uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
        cmdb_operand_t ops[3];
        uint32_t offs[3];
        litenpu_hw_tile_desc_t d;
        int rc;

        ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)r0 * (uint64_t)s1_str);
        ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
        ops[1].ref  = p->epilogue;
        ops[1].span = epi_span;
        ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
        ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = offs[1];
        d.out_base       = offs[2];
        d.in_row_stride  = hw_in_str;
        d.out_row_stride = hw_out_str;
        d.k_len          = row_bytes;
        d.quant_cfg      = quant_w;
        d.in2_base       = 0u;
        d.in2_stride     = 0u;
        d.spatial_cfg    = ((p->c_valid & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
        d.window_cfg     = 0u;
        d.pad_zp_cfg     = pad_zp;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
            0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        rc = cmdb_append_desc(b, &d, NULL);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* 10. Row-Wise Deterministic Integer Softmax (`ROW_SOFTMAX`, incl. `causal_row_inc`) ----------- */

int litenpu_emit_softmax(litenpu_cmd_builder_t *b, const litenpu_softmax_params_t *p)
{
    uint32_t dma_b;
    uint32_t num_rows;
    uint32_t cv_base;
    uint32_t max_cv;
    uint32_t row_bytes;
    uint32_t s1_str;
    uint32_t dst_str;
    uint32_t base_flags;
    uint32_t quant_w;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->input.is_valid == 0u || p->epilogue.is_valid == 0u || p->output.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (!cmdb_is_8bit_dtype(p->in_dtype) || !cmdb_is_8bit_dtype(p->out_dtype)) {
        return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_DTYPE);
    }

    dma_b    = cmdb_cap_dma_bytes(b);
    num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;

    if (p->causal_row_inc) {
        max_cv  = (p->max_c_valid != 0u) ? p->max_c_valid : p->c_valid;
        cv_base = (p->c_valid_base != 0u) ? p->c_valid_base : 1u;
        if (max_cv == 0u || cv_base > max_cv || max_cv > LITENPU_CMD_MAX_NORM_BYTES) {
            return cmdb_fail(b, LITENPU_ERR_BOUNDS);
        }
    } else {
        cv_base = p->c_valid;
        max_cv  = p->c_valid;
        if (max_cv == 0u || max_cv > LITENPU_CMD_MAX_NORM_BYTES) {
            return cmdb_fail(b, LITENPU_ERR_BOUNDS);
        }
    }

    row_bytes = (p->row_bytes != 0u) ? p->row_bytes : cmdb_align_up_u32(max_cv, dma_b);
    if (row_bytes == 0u || row_bytes > LITENPU_CMD_MAX_NORM_BYTES ||
        (row_bytes % dma_b) != 0u || max_cv > row_bytes) {
        return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
    }

    s1_str  = (p->in_row_stride != 0u)  ? p->in_row_stride  : row_bytes;
    dst_str = (p->out_row_stride != 0u) ? p->out_row_stride : row_bytes;

    cmdb_record_features(b, LITENPU_FEAT_TRANSFORMER |
        ((p->in_dtype == LITENPU_DTYPE_UINT8 || p->out_dtype == LITENPU_DTYPE_UINT8) ? LITENPU_FEAT_POINTWISE : 0u));

    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX,
        (uint8_t)p->in_dtype, (uint8_t)LITENPU_DTYPE_INT8, 0u, (uint8_t)p->out_dtype,
        false, false, false, false
    );
    quant_w = litenpu_pack_quant_cfg_word(
        (uint8_t)p->out_zp,
        cmdb_pack_clamp_byte(p->clamp_min, p->out_dtype),
        cmdb_pack_clamp_byte(p->clamp_max, p->out_dtype),
        false, false, false, false
    );

    if (p->causal_row_inc) {
        uint32_t s_q = (p->seq_rows_per_head != 0u) ? p->seq_rows_per_head : num_rows;
        uint32_t head_r0;

        for (head_r0 = 0u; head_r0 < num_rows; head_r0 += s_q) {
            uint32_t head_rows = ((num_rows - head_r0) > s_q) ? s_q : (num_rows - head_r0);
            uint32_t r0;

            for (r0 = 0u; r0 < head_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
                uint32_t r_chunk = ((head_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                    ? LITENPU_CMD_MAX_STREAM_ROWS
                    : (head_rows - r0);
                uint32_t c_start    = cv_base + r0;
                uint32_t g_row      = head_r0 + r0;
                uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
                uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
                cmdb_operand_t ops[3];
                uint32_t offs[3];
                litenpu_hw_tile_desc_t d;
                int rc;

                if (c_start > max_cv) {
                    c_start = max_cv;
                }

                ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)g_row * (uint64_t)s1_str);
                ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
                ops[1].ref  = p->epilogue;
                ops[1].span = (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
                ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)g_row * (uint64_t)dst_str);
                ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

                rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
                if (rc != LITENPU_OK) {
                    return rc;
                }

                d.flags          = base_flags;
                d.in_base        = offs[0];
                d.weight_base    = 0u;
                d.epi_base       = offs[1];
                d.out_base       = offs[2];
                d.in_row_stride  = hw_in_str;
                d.out_row_stride = hw_out_str;
                d.k_len          = row_bytes;
                d.quant_cfg      = quant_w;
                d.in2_base       = 0u;
                d.in2_stride     = 0u;
                d.spatial_cfg    = ((c_start & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
                d.window_cfg     = LITENPU_NORM_AUX_CAUSAL_ROW_INC;
                d.pad_zp_cfg     = 0u;
                d.tile_coord     = max_cv & 0xFFFFu;
                d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                    ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
                    0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
                );

                rc = cmdb_append_desc(b, &d, NULL);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
    } else {
        uint32_t r0;
        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk    = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            uint32_t hw_in_str  = (r_chunk > 1u) ? s1_str  : row_bytes;
            uint32_t hw_out_str = (r_chunk > 1u) ? dst_str : row_bytes;
            cmdb_operand_t ops[3];
            uint32_t offs[3];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->input, (uint64_t)r0 * (uint64_t)s1_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)hw_in_str;
            ops[1].ref  = p->epilogue;
            ops[1].span = (uint64_t)LITENPU_CHANNEL_EPILOGUE_BYTES;
            ops[2].ref  = cmdb_ptr_add(p->output, (uint64_t)r0 * (uint64_t)dst_str);
            ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = offs[1];
            d.out_base       = offs[2];
            d.in_row_stride  = hw_in_str;
            d.out_row_stride = hw_out_str;
            d.k_len          = row_bytes;
            d.quant_cfg      = quant_w;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = ((cv_base & 0xFFFFu) << 16) | (r_chunk & 0xFFFFu);
            d.window_cfg     = 0u;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, ops[1].ref.space_id, ops[2].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }

    return LITENPU_OK;
}

/* 11. 2D Streaming DMA Engine (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`, `GATHER_ROWS`) ------------- */

int litenpu_emit_dma_2d(litenpu_cmd_builder_t *b, const litenpu_dma_2d_params_t *p)
{
    uint32_t dma_b;
    uint32_t base_flags;

    if (b == NULL || p == NULL) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }
    if (p->dst.is_valid == 0u) {
        return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
    }

    dma_b      = cmdb_cap_dma_bytes(b);
    base_flags = litenpu_pack_flags_word(
        false, false, false,
        (uint8_t)LITENPU_HW_OP_DMA_2D_OP,
        0u, 0u, 0u, 0u,
        false, false, false, false
    );

    if (p->submode == LITENPU_DMA_OP_COPY_2D) {
        uint32_t num_rows;
        uint32_t s_str;
        uint32_t d_str;
        uint32_t r0;

        if (p->src.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
        num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;
        s_str    = (p->src_row_stride != 0u) ? p->src_row_stride : p->row_bytes;
        d_str    = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            cmdb_operand_t ops[2];
            uint32_t offs[2];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->src, (uint64_t)r0 * (uint64_t)s_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)s_str;
            ops[1].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[1].span = (uint64_t)r_chunk * (uint64_t)d_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 2u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[1];
            d.in_row_stride  = s_str;
            d.out_row_stride = d_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_COPY_2D;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, 0u, ops[1].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    if (p->submode == LITENPU_DMA_OP_FILL_CONST) {
        uint32_t num_rows;
        uint32_t d_str;
        uint32_t r0;

        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }
        num_rows = (p->num_rows == 0u) ? 1u : p->num_rows;
        d_str    = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += LITENPU_CMD_MAX_STREAM_ROWS) {
            uint32_t r_chunk = ((num_rows - r0) > LITENPU_CMD_MAX_STREAM_ROWS)
                ? LITENPU_CMD_MAX_STREAM_ROWS
                : (num_rows - r0);
            cmdb_operand_t ops[1];
            uint32_t offs[1];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[0].span = (uint64_t)r_chunk * (uint64_t)d_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 1u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = 0u;
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[0];
            d.in_row_stride  = 0u;
            d.out_row_stride = d_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = 0u;
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_FILL_CONST;
            d.pad_zp_cfg     = (uint32_t)p->fill_byte;
            d.tile_coord     = 0u;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                0u, 0u, 0u, ops[0].ref.space_id,
                0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    if (p->submode == LITENPU_DMA_OP_RESIZE_NN) {
        uint32_t tm = cmdb_cap_tm(b);
        uint32_t tk = cmdb_cap_tk(b);
        uint32_t max_px = ((tm * tk) > LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES)
            ? (tm * tk)
            : LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES;
        uint32_t s_str;
        uint32_t d_str;
        cmdb_operand_t ops[2];
        uint32_t offs[2];
        litenpu_hw_tile_desc_t d;
        int rc;

        if (p->src.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->num_rows == 0u || p->num_rows > 0xFFFFu ||
            p->in_w == 0u || p->in_w > 0xFFFFu ||
            p->scale_h == 0u || p->scale_h > 15u ||
            p->scale_w == 0u || p->scale_w > 15u ||
            p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u ||
            p->row_bytes > max_px) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }

        s_str = (p->src_row_stride != 0u) ? p->src_row_stride : (p->in_w * p->row_bytes);
        d_str = (p->dst_row_stride != 0u) ? p->dst_row_stride : (p->in_w * (uint32_t)p->scale_w * p->row_bytes);

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        ops[0].ref  = p->src;
        ops[0].span = (uint64_t)p->num_rows * (uint64_t)s_str;
        ops[1].ref  = p->dst;
        ops[1].span = (uint64_t)p->num_rows * (uint64_t)p->scale_h * (uint64_t)d_str;

        rc = cmdb_prepare_window_and_relocate(b, ops, 2u, offs);
        if (rc != LITENPU_OK) {
            return rc;
        }

        d.flags          = base_flags;
        d.in_base        = offs[0];
        d.weight_base    = 0u;
        d.epi_base       = 0u;
        d.out_base       = offs[1];
        d.in_row_stride  = s_str;
        d.out_row_stride = d_str;
        d.k_len          = p->row_bytes;
        d.quant_cfg      = 0u;
        d.in2_base       = 0u;
        d.in2_stride     = 0u;
        d.spatial_cfg    = ((p->num_rows & 0xFFFFu) << 16) | (p->in_w & 0xFFFFu);
        d.window_cfg     = (((uint32_t)p->scale_h & 0x0Fu) << 20) |
                           (((uint32_t)p->scale_w & 0x0Fu) << 16) |
                           (uint32_t)LITENPU_DMA_OP_RESIZE_NN;
        d.pad_zp_cfg     = 0u;
        d.tile_coord     = 0u;
        d.addr_space_cfg = litenpu_pack_addr_space_cfg(
            ops[0].ref.space_id, 0u, 0u, ops[1].ref.space_id,
            0u, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
        );

        return cmdb_append_desc(b, &d, NULL);
    }

    if (p->submode == LITENPU_DMA_OP_GATHER_ROWS) {
        uint32_t num_rows;
        uint32_t tbl_str;
        uint32_t d_str;
        uint32_t chunk_align;
        uint32_t max_gath_chk;
        uint64_t tbl_span;
        uint32_t r0;

        if (p->src.is_valid == 0u || p->indices.is_valid == 0u) {
            return cmdb_fail(b, LITENPU_ERR_NULL_PTR);
        }
        if (p->row_bytes == 0u || (p->row_bytes % dma_b) != 0u) {
            return cmdb_fail(b, LITENPU_ERR_INVALID_ARG);
        }

        num_rows     = (p->num_rows == 0u) ? 1u : p->num_rows;
        tbl_str      = (p->src_row_stride != 0u) ? p->src_row_stride : p->row_bytes;
        d_str        = (p->dst_row_stride != 0u) ? p->dst_row_stride : p->row_bytes;
        chunk_align  = (dma_b >= 4u) ? (dma_b / 4u) : 1u;
        max_gath_chk = (LITENPU_CMD_MAX_STREAM_ROWS / chunk_align) * chunk_align;
        if (max_gath_chk == 0u) {
            max_gath_chk = chunk_align;
        }
        tbl_span = (p->vocab_rows > 0u)
            ? ((uint64_t)p->vocab_rows * (uint64_t)tbl_str)
            : (uint64_t)tbl_str;

        cmdb_record_features(b, LITENPU_FEAT_POINTWISE);

        for (r0 = 0u; r0 < num_rows; r0 += max_gath_chk) {
            uint32_t r_chunk    = ((num_rows - r0) > max_gath_chk) ? max_gath_chk : (num_rows - r0);
            uint32_t hw_out_str = (r_chunk > 1u) ? d_str : p->row_bytes;
            cmdb_operand_t ops[3];
            uint32_t offs[3];
            litenpu_hw_tile_desc_t d;
            int rc;

            ops[0].ref  = p->src;
            ops[0].span = tbl_span;
            ops[1].ref  = cmdb_ptr_add(p->indices, (uint64_t)r0 * 4ULL);
            ops[1].span = (uint64_t)r_chunk * 4ULL;
            ops[2].ref  = cmdb_ptr_add(p->dst, (uint64_t)r0 * (uint64_t)d_str);
            ops[2].span = (uint64_t)r_chunk * (uint64_t)hw_out_str;

            rc = cmdb_prepare_window_and_relocate(b, ops, 3u, offs);
            if (rc != LITENPU_OK) {
                return rc;
            }

            d.flags          = base_flags;
            d.in_base        = offs[0];
            d.weight_base    = 0u;
            d.epi_base       = 0u;
            d.out_base       = offs[2];
            d.in_row_stride  = tbl_str;
            d.out_row_stride = hw_out_str;
            d.k_len          = p->row_bytes;
            d.quant_cfg      = 0u;
            d.in2_base       = offs[1];
            d.in2_stride     = 0u;
            d.spatial_cfg    = r_chunk & 0xFFFFu;
            d.window_cfg     = (uint32_t)LITENPU_DMA_OP_GATHER_ROWS;
            d.pad_zp_cfg     = 0u;
            d.tile_coord     = p->vocab_rows;
            d.addr_space_cfg = litenpu_pack_addr_space_cfg(
                ops[0].ref.space_id, 0u, 0u, ops[2].ref.space_id,
                ops[1].ref.space_id, 0u, 0u, 0u, (uint8_t)LITENPU_DESC_OP_TILE
            );

            rc = cmdb_append_desc(b, &d, NULL);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    return cmdb_fail(b, LITENPU_ERR_UNSUPPORTED_OP);
}
