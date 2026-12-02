/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * LiteXNN IEEE CRC32, HW_CAPS verification, topological graph executor,
 * multi-tile scheduler, and boundary-only cache coherency state machine (Unit U6).
 */

#include <stdbool.h>
#include <stddef.h>

#include "litexnn_runtime.h"

/* Compact 16-entry nibble IEEE 802.3 CRC32 lookup table (64 bytes .rodata) */
static const uint32_t k_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litexnn_crc32(const void *data, size_t len)
{
    if (data == NULL || len == 0u) {
        return 0u;
    }
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ p[i]) & 0x0Fu];
        crc = (crc >> 4) ^ k_crc32_nibble_tbl[(crc ^ (p[i] >> 4)) & 0x0Fu];
    }
    return ~crc;
}

static inline size_t align_up_size(size_t val, size_t align)
{
    return ((val + align - 1u) / align) * align;
}

size_t litexnn_pkg_expected_bytes(const litexnn_pkg_header_t *hdr)
{
    if (hdr == NULL || hdr->num_layers > 65536u) {
        return 0u;
    }
    size_t layers_end = sizeof(litexnn_pkg_header_t) +
        ((size_t)hdr->num_layers * sizeof(litexnn_layer_desc_t));

    uint32_t max_u32_aligned = 0xFFFFFFFFu - LITEXNN_ALIGN_BYTES;
    if (hdr->weights_offset > max_u32_aligned ||
        hdr->weights_bytes > (max_u32_aligned - hdr->weights_offset)) {
        return 0u;
    }
    if (hdr->epilogue_offset > max_u32_aligned ||
        hdr->epilogue_bytes > (max_u32_aligned - hdr->epilogue_offset)) {
        return 0u;
    }

    size_t w_end   = (size_t)hdr->weights_offset  + (size_t)hdr->weights_bytes;
    size_t epi_end = (size_t)hdr->epilogue_offset + (size_t)hdr->epilogue_bytes;

    size_t max_end = layers_end;
    if (w_end > max_end) {
        max_end = w_end;
    }
    if (epi_end > max_end) {
        max_end = epi_end;
    }
    return align_up_size(max_end, LITEXNN_ALIGN_BYTES);
}

static inline int8_t clamp_i16_to_i8(int16_t val)
{
    if (val < -128) {
        return -128;
    }
    if (val > 127) {
        return 127;
    }
    return (int8_t)val;
}

static int validate_layer_bounds(const litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    uint32_t arena_sz = ctx->hdr->arena_bytes;
    size_t in_bytes   = (size_t)layer->in_h  * (size_t)layer->in_w  * (size_t)layer->in_c;
    size_t out_bytes  = (size_t)layer->out_h * (size_t)layer->out_w * (size_t)layer->out_c;

    if (layer->op_type == (uint8_t)LITEXNN_OP_NOP) {
        return LITEXNN_OK;
    }

    if ((size_t)layer->in_arena_off + in_bytes > (size_t)arena_sz) {
        return LITEXNN_ERR_BOUNDS;
    }

    if ((layer->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) != 0u) {
        uint8_t tm = ctx->hw_caps.tile_m;
        uint8_t tn = ctx->hw_caps.tile_n;
        uint8_t tk = ctx->hw_caps.tile_k;
        if (layer->m_padded == 0u || layer->n_padded == 0u || layer->k_padded == 0u ||
            (layer->m_padded % tm) != 0u ||
            (layer->n_padded % tn) != 0u ||
            (layer->k_padded % tk) != 0u) {
            return LITEXNN_ERR_BOUNDS;
        }

        if ((ctx->hw_caps.dtype_mask & (1u << layer->in_dtype)) == 0u ||
            (ctx->hw_caps.dtype_mask & (1u << layer->w_dtype))  == 0u) {
            return LITEXNN_ERR_HW_CAPS_MISMATCH;
        }

        size_t hw_out_bytes = (size_t)layer->m_padded * (size_t)layer->n_padded;
        if ((size_t)layer->out_arena_off + hw_out_bytes > (size_t)arena_sz) {
            return LITEXNN_ERR_BOUNDS;
        }

        if ((layer->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
            size_t scratch_req = (size_t)layer->m_padded * (size_t)layer->k_padded;
            if ((size_t)layer->in2_arena_off + scratch_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }
        } else {
            size_t direct_in_req = (size_t)layer->m_padded * (size_t)layer->k_padded;
            if ((size_t)layer->in_arena_off + direct_in_req > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }
        }

        size_t w_req = (size_t)layer->n_padded * (size_t)layer->k_padded;
        if ((size_t)layer->weight_pkg_off + w_req > (size_t)ctx->hdr->weights_bytes) {
            return LITEXNN_ERR_BOUNDS;
        }

        size_t epi_req = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u)
            ? ((size_t)layer->n_padded * sizeof(litexnn_channel_epilogue_t))
            : sizeof(litexnn_channel_epilogue_t);
        if ((size_t)layer->epilogue_pkg_off + epi_req > (size_t)ctx->hdr->epilogue_bytes) {
            return LITEXNN_ERR_BOUNDS;
        }
    } else {
        if ((size_t)layer->out_arena_off + out_bytes > (size_t)arena_sz) {
            return LITEXNN_ERR_BOUNDS;
        }
        if (layer->op_type == (uint8_t)LITEXNN_OP_ELEMWISE_ADD) {
            if ((size_t)layer->in2_arena_off + in_bytes > (size_t)arena_sz) {
                return LITEXNN_ERR_BOUNDS;
            }
            if ((size_t)layer->epilogue_pkg_off + (2u * sizeof(litexnn_channel_epilogue_t)) >
                (size_t)ctx->hdr->epilogue_bytes) {
                return LITEXNN_ERR_BOUNDS;
            }
        }
    }
    return LITEXNN_OK;
}

int litexnn_init(
    litexnn_context_t *ctx,
    const void        *pkg_addr,
    size_t             pkg_max_bytes,
    void              *arena_addr,
    size_t             arena_capacity)
{
    if (ctx == NULL || pkg_addr == NULL || arena_addr == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    if ((((uintptr_t)pkg_addr   & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) ||
        (((uintptr_t)arena_addr & (LITEXNN_ALIGN_BYTES - 1u)) != 0u)) {
        return LITEXNN_ERR_ALIGNMENT;
    }

    if (pkg_max_bytes != 0u && pkg_max_bytes < sizeof(litexnn_pkg_header_t)) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }

    litexnn_memset(ctx, 0, sizeof(*ctx));
    const litexnn_pkg_header_t *hdr = (const litexnn_pkg_header_t *)pkg_addr;

    if (hdr->magic != LITEXNN_PKG_MAGIC) {
        return LITEXNN_ERR_BAD_MAGIC;
    }
    if (hdr->abi_version != LITEXNN_ABI_VERSION) {
        return LITEXNN_ERR_BAD_ABI;
    }

    size_t total_pkg_bytes = litexnn_pkg_expected_bytes(hdr);
    if (total_pkg_bytes < sizeof(litexnn_pkg_header_t)) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }
    if (pkg_max_bytes != 0u && total_pkg_bytes > pkg_max_bytes) {
        return LITEXNN_ERR_PKG_TRUNCATED;
    }

    const uint8_t *pkg_u8 = (const uint8_t *)pkg_addr;
    uint32_t calc_crc = litexnn_crc32(
        pkg_u8 + sizeof(litexnn_pkg_header_t),
        total_pkg_bytes - sizeof(litexnn_pkg_header_t)
    );
    if (calc_crc != hdr->payload_crc32) {
        return LITEXNN_ERR_CRC_MISMATCH;
    }

    if (arena_capacity < (size_t)hdr->arena_bytes) {
        return LITEXNN_ERR_ARENA_TOO_SMALL;
    }
    if ((size_t)hdr->input_offset + (size_t)hdr->input_bytes > (size_t)hdr->arena_bytes ||
        (size_t)hdr->output_offset + (size_t)hdr->output_bytes > (size_t)hdr->arena_bytes) {
        return LITEXNN_ERR_BOUNDS;
    }

    int rc = litexnn_hal_read_caps(&ctx->hw_caps);
    if (rc != LITEXNN_OK) {
        return rc;
    }

    if (ctx->hw_caps.abi_version != (uint8_t)LITEXNN_ABI_VERSION ||
        hdr->tile_m <= 0 || (uint8_t)hdr->tile_m != ctx->hw_caps.tile_m ||
        hdr->tile_n <= 0 || (uint8_t)hdr->tile_n != ctx->hw_caps.tile_n ||
        hdr->tile_k <= 0 || (uint8_t)hdr->tile_k != ctx->hw_caps.tile_k) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    /* `reserved_u8` carries compiled `simd_k` when non-zero (`packer.py`) */
    if (hdr->reserved_u8 > 0 && (uint8_t)hdr->reserved_u8 != ctx->hw_caps.simd_k) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    if ((ctx->hw_caps.dtype_mask & (1u << hdr->input_dtype)) == 0u) {
        return LITEXNN_ERR_HW_CAPS_MISMATCH;
    }

    ctx->hdr             = hdr;
    ctx->layers          = (const litexnn_layer_desc_t *)(pkg_u8 + sizeof(litexnn_pkg_header_t));
    ctx->weights_blob    = (const int8_t *)(pkg_u8 + hdr->weights_offset);
    ctx->epilogue_blob   = pkg_u8 + hdr->epilogue_offset;
    ctx->arena           = (uint8_t *)arena_addr;
    ctx->arena_capacity  = (uint32_t)arena_capacity;
    ctx->pkg_total_bytes = (uint32_t)total_pkg_bytes;
    ctx->max_k_chunk     = LITEXNN_DEFAULT_MAX_K_CHUNK;

    for (uint32_t i = 0; i < hdr->num_layers; ++i) {
        rc = validate_layer_bounds(ctx, &ctx->layers[i]);
        if (rc != LITEXNN_OK) {
            return rc;
        }
    }

    /* Flush model package once so weights & epilogue tables are resident in physical DDR */
    litexnn_hal_sync_for_device(pkg_addr, (uint32_t)total_pkg_bytes);
    return LITEXNN_OK;
}

void litexnn_set_max_k_chunk(litexnn_context_t *ctx, uint32_t max_k_chunk)
{
    if (ctx == NULL) {
        return;
    }
    ctx->max_k_chunk = (max_k_chunk == 0u) ? LITEXNN_DEFAULT_MAX_K_CHUNK : max_k_chunk;
}

static int dispatch_single_output_tile(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    uint32_t                    act_off,
    uint32_t                    mt,
    uint32_t                    nt,
    uint32_t                    k_step_max)
{
    uint32_t tm       = ctx->hw_caps.tile_m;
    uint32_t tn       = ctx->hw_caps.tile_n;
    uint32_t k_padded = layer->k_padded;
    uint8_t  per_ch   = ((layer->flags & LITEXNN_LAYER_FLAG_PER_CHANNEL_REQ) != 0u) ? 1u : 0u;
    uint8_t  num_eng  = (ctx->hw_caps.num_engines == 0u) ? 1u : ctx->hw_caps.num_engines;
    uint32_t m_tiles  = layer->m_padded / tm;
    uint32_t n_tiles  = layer->n_padded / tn;

    /*
     * Bind all K-chunks of `(mt, nt)` to the same `engine_id` (on-chip accumulator affinity,
     * doc/ONNX-LiteX-FPGA-v2.md section 3.6.1 & 3.6.3).
     */
    uint8_t engine_id = (uint8_t)(((m_tiles >= n_tiles) ? mt : nt) % num_eng);

    const uint8_t *epi_ptr = ctx->epilogue_blob + layer->epilogue_pkg_off +
        ((per_ch != 0u) ? ((size_t)nt * tn * sizeof(litexnn_channel_epilogue_t)) : 0u);
    int8_t *out_ptr = (int8_t *)(ctx->arena + layer->out_arena_off) +
        ((size_t)(mt * tm) * layer->n_padded) + (size_t)(nt * tn);

    for (uint32_t k_off = 0u; k_off < k_padded; k_off += k_step_max) {
        uint32_t k_rem   = k_padded - k_off;
        uint32_t k_chunk = (k_rem > k_step_max) ? k_step_max : k_rem;

        litexnn_tile_desc_t tdesc;
        tdesc.in_base = (const int8_t *)(ctx->arena + act_off) +
            ((size_t)(mt * tm) * k_padded) + (size_t)k_off;
        tdesc.weight_base = ctx->weights_blob + layer->weight_pkg_off +
            ((size_t)nt * k_padded * tn) + ((size_t)k_off * tn);
        tdesc.epi_base       = epi_ptr;
        tdesc.out_base       = out_ptr;
        tdesc.in_row_stride  = k_padded;
        tdesc.out_row_stride = layer->n_padded;
        tdesc.k_len          = k_chunk;
        tdesc.accum_init     = (k_off == 0u) ? 1u : 0u;
        tdesc.accum_out      = ((k_off + k_chunk) >= k_padded) ? 1u : 0u;
        tdesc.per_channel    = per_ch;
        tdesc.in_dtype       = layer->in_dtype;
        tdesc.w_dtype        = layer->w_dtype;
        tdesc.out_zp         = layer->out_zp;
        tdesc.clamp_min      = clamp_i16_to_i8(layer->clamp_min);
        tdesc.clamp_max      = clamp_i16_to_i8(layer->clamp_max);

        uint32_t cyc    = 0u;
        uint32_t stalls = 0u;
        int rc = litexnn_hal_run_tile(engine_id, &tdesc, &cyc, &stalls);
        if (rc != LITEXNN_OK) {
            return rc;
        }
        ctx->last_stats.hw_cycles       += cyc;
        ctx->last_stats.hw_stall_cycles += stalls;
        ctx->last_stats.tile_dispatches += 1u;
    }
    return LITEXNN_OK;
}

static int run_hw_layer(
    litexnn_context_t          *ctx,
    const litexnn_layer_desc_t *layer,
    uint32_t                    act_off)
{
    uint32_t tm      = ctx->hw_caps.tile_m;
    uint32_t tn      = ctx->hw_caps.tile_n;
    uint32_t tk      = ctx->hw_caps.tile_k;
    uint32_t m_tiles = layer->m_padded / tm;
    uint32_t n_tiles = layer->n_padded / tn;

    uint32_t k_step_max = (ctx->max_k_chunk / tk) * tk;
    if (k_step_max < tk) {
        k_step_max = tk;
    }

    if (m_tiles >= n_tiles) {
        /* Weight-Stationary traversal: reuse N-tile packed weights across all M-tiles */
        for (uint32_t nt = 0; nt < n_tiles; ++nt) {
            for (uint32_t mt = 0; mt < m_tiles; ++mt) {
                int rc = dispatch_single_output_tile(ctx, layer, act_off, mt, nt, k_step_max);
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        }
    } else {
        /* Activation-Stationary traversal: reuse M-tile rows across all N-tiles */
        for (uint32_t mt = 0; mt < m_tiles; ++mt) {
            for (uint32_t nt = 0; nt < n_tiles; ++nt) {
                int rc = dispatch_single_output_tile(ctx, layer, act_off, mt, nt, k_step_max);
                if (rc != LITEXNN_OK) {
                    return rc;
                }
            }
        }
    }
    return LITEXNN_OK;
}

static int run_cpu_layer(litexnn_context_t *ctx, const litexnn_layer_desc_t *layer)
{
    const int8_t *src  = (const int8_t *)(ctx->arena + layer->in_arena_off);
    int8_t       *dst  = (int8_t *)(ctx->arena + layer->out_arena_off);
    const void   *epi  = (ctx->hdr->epilogue_bytes >=
                          (layer->epilogue_pkg_off + sizeof(litexnn_channel_epilogue_t)))
        ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
        : NULL;

    switch (layer->op_type) {
    case LITEXNN_OP_MAXPOOL2D:
        return litexnn_maxpool2d_nhwc(layer, src, dst, epi);

    case LITEXNN_OP_AVGPOOL2D:
        return litexnn_avgpool2d_nhwc(layer, src, dst, epi);

    case LITEXNN_OP_GLOBAL_AVGPOOL2D:
        return litexnn_global_avgpool2d_nhwc(layer, src, dst, epi);

    case LITEXNN_OP_FLATTEN_RESHAPE: {
        size_t nbytes = (size_t)layer->out_h * (size_t)layer->out_w * (size_t)layer->out_c;
        if (dst != src && nbytes > 0u) {
            litexnn_memmove(dst, src, nbytes);
        }
        return LITEXNN_OK;
    }

    case LITEXNN_OP_ELEMWISE_ADD: {
        const int8_t *src2 = (const int8_t *)(ctx->arena + layer->in2_arena_off);
        const void   *epi2 = (ctx->hdr->epilogue_bytes >=
                              (layer->epilogue_pkg_off + (2u * sizeof(litexnn_channel_epilogue_t))))
            ? (const void *)(ctx->epilogue_blob + layer->epilogue_pkg_off)
            : NULL;
        return litexnn_elemwise_add_i8(layer, src, src2, dst, epi2);
    }

    case LITEXNN_OP_ARGMAX:
        return litexnn_argmax_i8(layer, src, dst);

    default:
        return LITEXNN_ERR_UNSUPPORTED_OP;
    }
}

int litexnn_run(
    litexnn_context_t *ctx,
    const void        *input_data,
    void              *output_data)
{
    if (ctx == NULL || ctx->hdr == NULL || ctx->arena == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    litexnn_memset(&ctx->last_stats, 0, sizeof(ctx->last_stats));

    const litexnn_pkg_header_t *hdr = ctx->hdr;
    bool arena_cpu_dirty = true;
    bool arena_hw_dirty  = false;

    if (input_data != NULL && hdr->input_bytes > 0u) {
        litexnn_memcpy(ctx->arena + hdr->input_offset, input_data, (size_t)hdr->input_bytes);
    }

    for (uint32_t l = 0; l < hdr->num_layers; ++l) {
        const litexnn_layer_desc_t *layer = &ctx->layers[l];
        if (layer->op_type == (uint8_t)LITEXNN_OP_NOP) {
            continue;
        }

        if ((layer->flags & LITEXNN_LAYER_FLAG_HW_ACCEL) != 0u) {
            if (layer->op_type != (uint8_t)LITEXNN_OP_GEMM &&
                layer->op_type != (uint8_t)LITEXNN_OP_CONV2D) {
                return LITEXNN_ERR_UNSUPPORTED_OP;
            }

            uint32_t act_off = layer->in_arena_off;
            if ((layer->flags & LITEXNN_LAYER_FLAG_IM2COL_NEEDED) != 0u) {
                if (arena_hw_dirty) {
                    litexnn_hal_sync_for_cpu(ctx->arena, hdr->arena_bytes);
                    ctx->last_stats.cache_sync_count += 1u;
                    arena_hw_dirty = false;
                }

                const int8_t *src = (const int8_t *)(ctx->arena + layer->in_arena_off);
                int8_t       *dst = (int8_t *)(ctx->arena + layer->in2_arena_off);
                int rc;
                if (layer->op_type == (uint8_t)LITEXNN_OP_CONV2D) {
                    rc = litexnn_im2col_nhwc(layer, src, dst);
                } else {
                    uint32_t m_logical = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                    rc = litexnn_pad_2d(
                        m_logical,
                        layer->in_c,
                        layer->m_padded,
                        layer->k_padded,
                        src,
                        dst
                    );
                }
                if (rc != LITEXNN_OK) {
                    return rc;
                }
                arena_cpu_dirty = true;
                act_off = layer->in2_arena_off;
            }

            if (arena_cpu_dirty) {
                litexnn_hal_sync_for_device(ctx->arena, hdr->arena_bytes);
                ctx->last_stats.cache_sync_count += 1u;
                arena_cpu_dirty = false;
            }

            int rc = run_hw_layer(ctx, layer, act_off);
            if (rc != LITEXNN_OK) {
                return rc;
            }
            arena_hw_dirty = true;
            ctx->last_stats.hw_layers += 1u;

            if (layer->n_padded > layer->out_c) {
                litexnn_hal_sync_for_cpu(ctx->arena, hdr->arena_bytes);
                ctx->last_stats.cache_sync_count += 1u;
                arena_hw_dirty = false;

                uint32_t m_rows = (uint32_t)layer->out_h * (uint32_t)layer->out_w;
                litexnn_compact_rows_inplace(
                    (int8_t *)(ctx->arena + layer->out_arena_off),
                    m_rows,
                    layer->n_padded,
                    layer->out_c
                );
                arena_cpu_dirty = true;
            }
        } else {
            /* Zero-copy in-place Flatten/Reshape does not touch memory or cache */
            if (layer->op_type == (uint8_t)LITEXNN_OP_FLATTEN_RESHAPE &&
                (layer->flags & LITEXNN_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                layer->in_arena_off == layer->out_arena_off) {
                ctx->last_stats.cpu_layers += 1u;
                continue;
            }

            if (arena_hw_dirty) {
                litexnn_hal_sync_for_cpu(ctx->arena, hdr->arena_bytes);
                ctx->last_stats.cache_sync_count += 1u;
                arena_hw_dirty = false;
            }

            int rc = run_cpu_layer(ctx, layer);
            if (rc != LITEXNN_OK) {
                return rc;
            }
            arena_cpu_dirty = true;
            ctx->last_stats.cpu_layers += 1u;
        }
    }

    if (output_data != NULL && hdr->output_bytes > 0u) {
        if (arena_hw_dirty) {
            litexnn_hal_sync_for_cpu(ctx->arena, hdr->arena_bytes);
            ctx->last_stats.cache_sync_count += 1u;
            arena_hw_dirty = false;
        }
        litexnn_memcpy(output_data, ctx->arena + hdr->output_offset, (size_t)hdr->output_bytes);
    }
    return LITEXNN_OK;
}

void litexnn_get_last_stats(const litexnn_context_t *ctx, litexnn_run_stats_t *stats_out)
{
    if (ctx != NULL && stats_out != NULL) {
        *stats_out = ctx->last_stats;
    }
}
