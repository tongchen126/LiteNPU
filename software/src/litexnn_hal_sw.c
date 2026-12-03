/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host GCC bit-exact software Tile Engine HAL backend (Unit U6).
 */

#include <stddef.h>

#include "litexnn_hal.h"

/* Default Tier-1 Hardware Capabilities (matches litexnn.common.HardwareConfig defaults) */
static litexnn_hw_caps_t g_sw_caps = {
    .abi_version = (uint8_t)LITEXNN_ABI_VERSION,
    .simd_k      = 8u,
    .lanes_n     = 8u,
    .dma_bytes   = 16u,
    .tile_m      = 16u,
    .tile_n      = 16u,
    .tile_k      = 16u,
    .num_engines = 1u,
    .dtype_mask  = (1u << LITEXNN_DTYPE_INT8)
};

/* Static on-chip [TM, TN] INT32 accumulators per simulated engine (zero malloc) */
static int32_t g_sw_acc[LITEXNN_MAX_ENGINES][LITEXNN_MAX_TILE_DIM][LITEXNN_MAX_TILE_DIM];

/* Cumulative HAL telemetry counters & simulated scheduler CSR state */
static litexnn_hal_perf_t g_sw_perf;
static int32_t            g_sw_sched_pending;
static uintptr_t          g_sw_sched_table_base;
static uint32_t           g_sw_sched_status;
static uint32_t           g_sw_cycles32;

void litexnn_hal_sw_reset_default_caps(void)
{
    g_sw_caps.abi_version = (uint8_t)LITEXNN_ABI_VERSION;
    g_sw_caps.simd_k      = 8u;
    g_sw_caps.lanes_n     = 8u;
    g_sw_caps.dma_bytes   = 16u;
    g_sw_caps.tile_m      = 16u;
    g_sw_caps.tile_n      = 16u;
    g_sw_caps.tile_k      = 16u;
    g_sw_caps.num_engines = 1u;
    g_sw_caps.dtype_mask  = (1u << LITEXNN_DTYPE_INT8);
}

void litexnn_hal_sw_set_caps(const litexnn_hw_caps_t *caps)
{
    if (caps == NULL) {
        return;
    }
    g_sw_caps = *caps;
    if (g_sw_caps.num_engines == 0u) {
        g_sw_caps.num_engines = 1u;
    }
}

int litexnn_hal_read_caps(litexnn_hw_caps_t *caps)
{
    if (caps == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }
    *caps = g_sw_caps;
    if (caps->num_engines == 0u) {
        caps->num_engines = 1u;
    }
    return LITEXNN_OK;
}

static inline litexnn_channel_epilogue_t read_epi_record(const void *epi_base, uint32_t index)
{
    litexnn_channel_epilogue_t rec;
    const uint8_t *p = (const uint8_t *)epi_base + ((size_t)index * sizeof(litexnn_channel_epilogue_t));
    litexnn_memcpy(&rec, p, sizeof(rec));
    return rec;
}

int litexnn_hal_run_tile(
    uint8_t engine_id,
    const litexnn_tile_desc_t *desc,
    uint32_t *cycles_out,
    uint32_t *stall_cycles_out)
{
    if (desc == NULL || desc->in_base == NULL || desc->weight_base == NULL) {
        return LITEXNN_ERR_NULL_PTR;
    }

    uint8_t num_eng = (g_sw_caps.num_engines == 0u) ? 1u : g_sw_caps.num_engines;
    if (engine_id >= num_eng || engine_id >= LITEXNN_MAX_ENGINES) {
        return LITEXNN_ERR_HAL_CFG;
    }

    uint32_t tm     = g_sw_caps.tile_m;
    uint32_t tn     = g_sw_caps.tile_n;
    uint32_t simd_k = g_sw_caps.simd_k;
    uint32_t lanes  = (g_sw_caps.lanes_n == 0u) ? 1u : g_sw_caps.lanes_n;

    if (tm == 0u || tn == 0u || simd_k == 0u ||
        tm > LITEXNN_MAX_TILE_DIM || tn > LITEXNN_MAX_TILE_DIM) {
        return LITEXNN_ERR_HAL_CFG;
    }

    uint32_t eff_m = (desc->m_valid == 0u) ? tm : (uint32_t)desc->m_valid;
    if (eff_m > tm) {
        return LITEXNN_ERR_HAL_CFG;
    }

    if (desc->k_len == 0u || (desc->k_len % simd_k) != 0u) {
        return LITEXNN_ERR_HAL_CFG;
    }

    if (desc->in_dtype != (uint8_t)LITEXNN_DTYPE_INT8 ||
        desc->w_dtype  != (uint8_t)LITEXNN_DTYPE_INT8) {
        return LITEXNN_ERR_UNSUPPORTED_DTYPE;
    }

    if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
        return LITEXNN_ERR_NULL_PTR;
    }

    if (desc->accum_init != 0u) {
        for (uint32_t m = 0; m < eff_m; ++m) {
            for (uint32_t nl = 0; nl < tn; ++nl) {
                g_sw_acc[engine_id][m][nl] = 0;
            }
        }
    }

    /*
     * Exact K-step SIMD_K reduction matching RTL PEArray -> Accumulator order:
     * Weight layout per N-tile: [K_LEN / SIMD_K, TN, SIMD_K].
     */
    uint32_t k_steps = desc->k_len / simd_k;
    for (uint32_t ks = 0; ks < k_steps; ++ks) {
        for (uint32_t m = 0; m < eff_m; ++m) {
            const int8_t *act_ptr = desc->in_base +
                ((size_t)m * desc->in_row_stride) + ((size_t)ks * simd_k);

            for (uint32_t nl = 0; nl < tn; ++nl) {
                const int8_t *w_ptr = desc->weight_base +
                    ((((size_t)ks * tn) + (size_t)nl) * simd_k);
                int32_t dot = 0;
                for (uint32_t s = 0; s < simd_k; ++s) {
                    dot += (int32_t)act_ptr[s] * (int32_t)w_ptr[s];
                }
                g_sw_acc[engine_id][m][nl] = (int32_t)(
                    (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)dot
                );
            }
        }
    }

    if (desc->accum_out != 0u) {
        litexnn_channel_epilogue_t broadcast_epi;
        if (desc->per_channel == 0u) {
            broadcast_epi = read_epi_record(desc->epi_base, 0u);
        }

        for (uint32_t nl = 0; nl < tn; ++nl) {
            litexnn_channel_epilogue_t epi = (desc->per_channel != 0u)
                ? read_epi_record(desc->epi_base, nl)
                : broadcast_epi;

            for (uint32_t m = 0; m < eff_m; ++m) {
                int8_t *out_row = desc->out_base + ((size_t)m * desc->out_row_stride);
                out_row[nl] = litexnn_requantize_scalar(
                    g_sw_acc[engine_id][m][nl],
                    epi.effective_bias,
                    epi.mult,
                    epi.rshift,
                    desc->out_zp,
                    (int16_t)desc->clamp_min,
                    (int16_t)desc->clamp_max
                );
            }
        }
    }

    uint32_t n_groups = (tn + lanes - 1u) / lanes;
    uint32_t sim_cycles = k_steps * eff_m * n_groups;
    if (sim_cycles == 0u) {
        sim_cycles = 1u;
    }

    g_sw_perf.hw_cycles += sim_cycles;
    g_sw_perf.tile_dispatches += 1u;
    g_sw_cycles32 += sim_cycles;

    if (cycles_out != NULL) {
        *cycles_out = sim_cycles;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 0u;
    }
    return LITEXNN_OK;
}

void litexnn_hal_sync_for_device(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
    g_sw_perf.cache_flushes += 1u;
}

void litexnn_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
    g_sw_perf.cache_flushes += 1u;
}

void litexnn_hal_get_perf(litexnn_hal_perf_t *perf_out)
{
    if (perf_out != NULL) {
        *perf_out = g_sw_perf;
    }
}

void litexnn_hal_reset_perf(void)
{
    litexnn_memset(&g_sw_perf, 0, sizeof(g_sw_perf));
    g_sw_sched_pending    = 0;
    g_sw_sched_table_base = 0u;
    g_sw_sched_status     = 0u;
    g_sw_cycles32         = 0u;
}

int32_t litexnn_hal_sched_get_pending(void)
{
    return g_sw_sched_pending;
}

void litexnn_hal_sched_set_pending(int32_t count)
{
    g_sw_sched_pending = (count < 0) ? 0 : count;
}

int32_t litexnn_hal_sched_add_pending(int32_t delta)
{
    int64_t next = (int64_t)g_sw_sched_pending + (int64_t)delta;
    if (next < 0) {
        next = 0;
    }
    if (next > 0x7FFFFFFF) {
        next = 0x7FFFFFFF;
    }
    g_sw_sched_pending = (int32_t)next;
    return g_sw_sched_pending;
}

uintptr_t litexnn_hal_sched_get_table_base(void)
{
    return g_sw_sched_table_base;
}

void litexnn_hal_sched_set_table_base(uintptr_t addr)
{
    g_sw_sched_table_base = addr;
}

uint32_t litexnn_hal_sched_get_status(void)
{
    return g_sw_sched_status;
}

void litexnn_hal_sched_set_status(uint32_t status_word)
{
    g_sw_sched_status = status_word;
}

uint32_t litexnn_hal_read_cycles32(void)
{
    g_sw_cycles32 += 1u;
    return g_sw_cycles32;
}
