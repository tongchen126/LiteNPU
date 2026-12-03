/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pluggable Hardware Abstraction Layer (HAL) shared between Host SW Emulation
 * (`litexnn_hal_sw.c`) and Bare-Metal LiteX CSR + Cache (`litexnn_hal_litex.c`).
 */

#ifndef LITEXNN_HAL_H
#define LITEXNN_HAL_H

#include <stddef.h>
#include <stdint.h>
#include "litexnn_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Freestanding-safe fast word-aligned memory helpers (no host/newlib <string.h> dependency) */
#if defined(__GNUC__) || defined(__clang__)
typedef uint32_t litexnn_u32_alias_t __attribute__((__may_alias__));
#else
typedef uint32_t litexnn_u32_alias_t;
#endif

static inline void *litexnn_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;

    if (n >= 16u && ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0u)) {
        while (((uintptr_t)d & 3u) != 0u) {
            *d++ = *s++;
            --n;
        }
        litexnn_u32_alias_t       *dw = (litexnn_u32_alias_t *)d;
        const litexnn_u32_alias_t *sw = (const litexnn_u32_alias_t *)s;
        while (n >= 16u) {
            uint32_t w0 = sw[0];
            uint32_t w1 = sw[1];
            uint32_t w2 = sw[2];
            uint32_t w3 = sw[3];
            dw[0] = w0;
            dw[1] = w1;
            dw[2] = w2;
            dw[3] = w3;
            dw += 4;
            sw += 4;
            n  -= 16u;
        }
        while (n >= 4u) {
            *dw++ = *sw++;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
    } else if (n >= 4u && ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u)) {
        litexnn_u32_alias_t       *dw = (litexnn_u32_alias_t *)d;
        const litexnn_u32_alias_t *sw = (const litexnn_u32_alias_t *)s;
        while (n >= 4u) {
            *dw++ = *sw++;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
    }

    while (n > 0u) {
        *d++ = *s++;
        --n;
    }
    return dst;
}

static inline void *litexnn_memmove(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d == s || n == 0u) {
        return dst;
    }
    if ((uintptr_t)d < (uintptr_t)s) {
        if (((uintptr_t)s - (uintptr_t)d) >= n || ((uintptr_t)s - (uintptr_t)d) >= 16u) {
            return litexnn_memcpy(dst, src, n);
        }
        if (n >= 8u && ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0u) &&
            (((uintptr_t)s - (uintptr_t)d) >= 4u)) {
            while (((uintptr_t)d & 3u) != 0u) {
                *d++ = *s++;
                --n;
            }
            litexnn_u32_alias_t       *dw = (litexnn_u32_alias_t *)d;
            const litexnn_u32_alias_t *sw = (const litexnn_u32_alias_t *)s;
            while (n >= 4u) {
                *dw++ = *sw++;
                n    -= 4u;
            }
            d = (uint8_t *)dw;
            s = (const uint8_t *)sw;
        }
        while (n > 0u) {
            *d++ = *s++;
            --n;
        }
    } else {
        if (((uintptr_t)d - (uintptr_t)s) >= n) {
            return litexnn_memcpy(dst, src, n);
        }
        for (size_t i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
    }
    return dst;
}

static inline void *litexnn_memset(void *dst, int val, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    uint8_t  b = (uint8_t)val;

    if (n >= 8u) {
        while (((uintptr_t)d & 3u) != 0u) {
            *d++ = b;
            --n;
        }
        uint32_t w4 = (uint32_t)b * 0x01010101u;
        litexnn_u32_alias_t *dw = (litexnn_u32_alias_t *)d;
        while (n >= 16u) {
            dw[0] = w4;
            dw[1] = w4;
            dw[2] = w4;
            dw[3] = w4;
            dw += 4;
            n  -= 16u;
        }
        while (n >= 4u) {
            *dw++ = w4;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
    }

    while (n > 0u) {
        *d++ = b;
        --n;
    }
    return dst;
}

/* Limits for static software emulation & multi-engine cluster tracking */
#define LITEXNN_MAX_ENGINES  8u
#define LITEXNN_MAX_TILE_DIM 64u

/* Status / error codes shared across HAL, loader, and runtime */
#define LITEXNN_OK                     0
#define LITEXNN_ERR_NULL_PTR          (-1)
#define LITEXNN_ERR_ALIGNMENT         (-2)
#define LITEXNN_ERR_BAD_MAGIC         (-3)
#define LITEXNN_ERR_BAD_ABI           (-4)
#define LITEXNN_ERR_PKG_TRUNCATED     (-5)
#define LITEXNN_ERR_CRC_MISMATCH      (-6)
#define LITEXNN_ERR_ARENA_TOO_SMALL   (-7)
#define LITEXNN_ERR_HW_CAPS_MISMATCH  (-8)
#define LITEXNN_ERR_UNSUPPORTED_OP    (-9)
#define LITEXNN_ERR_UNSUPPORTED_DTYPE (-10)
#define LITEXNN_ERR_HAL_DMA           (-11)
#define LITEXNN_ERR_HAL_CFG           (-12)
#define LITEXNN_ERR_HAL_TIMEOUT       (-13)
#define LITEXNN_ERR_BOUNDS            (-14)
#define LITEXNN_ERR_IO                (-15)
#define LITEXNN_ERR_JOB_TABLE_FULL    (-16)
#define LITEXNN_ERR_JOB_NOT_FOUND     (-17)
#define LITEXNN_ERR_JOB_BUSY          (-18)

/* Tile Engine CSR bit definitions (matches doc/ONNX-LiteX-FPGA-v2.md section 3.5) */
#define LITEXNN_CTRL_START           (1u << 0)
#define LITEXNN_CTRL_SOFT_RESET      (1u << 1)
#define LITEXNN_CTRL_IRQ_ENABLE      (1u << 2)

#define LITEXNN_STATUS_BUSY          (1u << 0)
#define LITEXNN_STATUS_DONE          (1u << 1)
#define LITEXNN_STATUS_DMA_ERR       (1u << 2)
#define LITEXNN_STATUS_CFG_ERR       (1u << 3)

#define LITEXNN_FLAG_ACCUM_INIT      (1u << 0)
#define LITEXNN_FLAG_ACCUM_OUT       (1u << 1)
#define LITEXNN_FLAG_PER_CHANNEL     (1u << 2)

/* Synthesized Hardware Capability Descriptor read from CAPS0 / CAPS1 / DTYPE_MASK */
typedef struct {
    uint8_t  abi_version;
    uint8_t  simd_k;
    uint8_t  lanes_n;
    uint8_t  dma_bytes;
    uint8_t  tile_m;
    uint8_t  tile_n;
    uint8_t  tile_k;
    uint8_t  num_engines;
    uint32_t dtype_mask;
} litexnn_hw_caps_t;

/* Single [TM, TN] x K_LEN Output-Stationary Tile Job Descriptor */
typedef struct {
    const int8_t *in_base;        /* Pointer to first row of [TM, K_LEN] in memory */
    const int8_t *weight_base;    /* Pointer to packed weights [K_LEN/SIMD_K, TN, SIMD_K] */
    const void   *epi_base;       /* Pointer to TN x 12B litexnn_channel_epilogue_t records */
    int8_t       *out_base;       /* Pointer to first row of [TM, TN] output in memory */
    uint32_t      in_row_stride;  /* Input row stride in bytes (K_padded) */
    uint32_t      out_row_stride; /* Output row stride in bytes (N_padded) */
    uint32_t      k_len;          /* Reduction length K_padded (or K chunk length) */
    uint8_t       accum_init;     /* 1 = clear accumulator before K loop */
    uint8_t       accum_out;      /* 1 = run epilogue & write [TM, TN] output */
    uint8_t       per_channel;    /* 1 = per-channel epilogue, 0 = broadcast record 0 */
    uint8_t       in_dtype;
    uint8_t       w_dtype;
    int8_t        out_zp;
    int8_t        clamp_min;
    int8_t        clamp_max;
    uint8_t       m_valid;        /* 0 = full TILE_M rows; 1..TILE_M = valid rows for this tile */
} litexnn_tile_desc_t;

/* Cumulative HAL-level hardware & cache telemetry */
typedef struct {
    uint64_t hw_cycles;
    uint64_t hw_stall_cycles;
    uint32_t tile_dispatches;
    uint32_t cache_flushes;
} litexnn_hal_perf_t;

/* Core HAL interface implemented by both litexnn_hal_sw.c and litexnn_hal_litex.c */
int  litexnn_hal_read_caps(litexnn_hw_caps_t *caps);
int  litexnn_hal_run_tile(uint8_t engine_id, const litexnn_tile_desc_t *desc,
                          uint32_t *cycles_out, uint32_t *stall_cycles_out);
void litexnn_hal_sync_for_device(const void *addr, uint32_t bytes);
void litexnn_hal_sync_for_cpu(const void *addr, uint32_t bytes);

void litexnn_hal_get_perf(litexnn_hal_perf_t *perf_out);
void litexnn_hal_reset_perf(void);

/* Scheduler Queue & Status Register HAL (implemented by litexnn_hal_sw.c and litexnn_hal_litex.c) */
int32_t   litexnn_hal_sched_get_pending(void);
void      litexnn_hal_sched_set_pending(int32_t count);
int32_t   litexnn_hal_sched_add_pending(int32_t delta);
uintptr_t litexnn_hal_sched_get_table_base(void);
void      litexnn_hal_sched_set_table_base(uintptr_t addr);
uint32_t  litexnn_hal_sched_get_status(void);
void      litexnn_hal_sched_set_status(uint32_t status_word);
uint32_t  litexnn_hal_read_cycles32(void);

/* Host Software Emulation configuration hooks (implemented in litexnn_hal_sw.c) */
void litexnn_hal_sw_set_caps(const litexnn_hw_caps_t *caps);
void litexnn_hal_sw_reset_default_caps(void);

/* Shared bit-exact 64-bit integer requantization helper */
static inline int8_t litexnn_requantize_scalar(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int8_t  out_zp,
    int16_t clamp_min,
    int16_t clamp_max)
{
    int64_t acc    = (int64_t)acc_i32 + (int64_t)effective_bias;
    int64_t prod   = (rshift > 62u) ? 0 : (acc * (int64_t)mult);
    uint8_t sh     = (rshift > 62u) ? 0u : rshift;
    int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
    int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp;
    if (scaled < (int64_t)clamp_min) {
        scaled = (int64_t)clamp_min;
    }
    if (scaled > (int64_t)clamp_max) {
        scaled = (int64_t)clamp_max;
    }
    return (int8_t)scaled;
}

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_HAL_H */
