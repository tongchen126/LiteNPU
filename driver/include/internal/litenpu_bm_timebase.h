/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding fixed-point cycles -> microseconds conversion helpers shared by
 * the bare-metal backend (generated-CSR `timer0` when present, else RV32/RV64
 * `rdcycle`) and host unit probes. All helpers are `static inline`, allocate no
 * memory, keep no mutable global state, and avoid 64-bit libgcc division/modulo
 * on RV32IM.
 */

#ifndef LITENPU_DRV_BM_TIMEBASE_H
#define LITENPU_DRV_BM_TIMEBASE_H

#include "litenpu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t timer_last32;  /* Last sampled 32-bit cycle/timer count */
    uint64_t timer_acc_us;  /* Accumulated whole microseconds */
    uint64_t timer_frac;    /* Retained fractional fixed-point accumulator */
    uint32_t us_mult;       /* Rounded 1e6 * 2^us_shift / hz reciprocal */
    uint8_t  us_shift;      /* Fixed-point fractional bit count (0..32) */
    uint8_t  timer0_ready;  /* Timer0 configured flag (generated-CSR path) */
} litenpu_bm_timebase_t;

static inline uint64_t litenpu_bm_udivmod64_32(
    uint64_t  num,
    uint32_t  den,
    uint32_t *rem_out)
{
    if ((num >> 32) == 0ULL) {
        uint32_t n32 = (uint32_t)num;
        if (rem_out != NULL) {
            *rem_out = n32 % den;
        }
        return (uint64_t)(n32 / den);
    } else {
        uint64_t quot = 0ULL;
        uint64_t rem  = 0ULL;
        int bit;
        for (bit = 63; bit >= 0; --bit) {
            rem = (rem << 1) | ((num >> (uint32_t)bit) & 1ULL);
            if (rem >= (uint64_t)den) {
                rem  -= (uint64_t)den;
                quot |= (1ULL << (uint32_t)bit);
            }
        }
        if (rem_out != NULL) {
            *rem_out = (uint32_t)rem;
        }
        return quot;
    }
}

static inline void litenpu_bm_timebase_reset(litenpu_bm_timebase_t *tb)
{
    if (tb == NULL) {
        return;
    }
    tb->timer_last32 = 0u;
    tb->timer_acc_us = 0ULL;
    tb->timer_frac   = 0ULL;
    tb->us_mult      = 0u;
    tb->us_shift     = 0u;
    tb->timer0_ready = 0u;
}

/*
 * Precompute nearest-rounded fixed-point reciprocal `us_mult / 2^us_shift`
 * once per open. The largest shift whose rounded multiplier fits in 32 bits
 * is selected; all subsequent conversions use only 32x32->64 multiply/shift.
 */
static inline void litenpu_bm_timebase_init(litenpu_bm_timebase_t *tb, uint32_t hz)
{
    int shift;

    if (tb == NULL) {
        return;
    }
    if (hz == 0u) {
        hz = 100000000u;
    }
    litenpu_bm_timebase_reset(tb);
    for (shift = 32; shift >= 0; --shift) {
        uint64_t scaled = (uint64_t)1000000ULL << (uint32_t)shift;
        uint32_t rem    = 0u;
        uint64_t mult   = litenpu_bm_udivmod64_32(scaled, hz, &rem);
        if ((uint64_t)rem * 2ULL >= (uint64_t)hz) {
            mult += 1ULL;
        }
        if (mult <= 0xFFFFFFFFULL) {
            tb->us_mult  = (uint32_t)mult;
            tb->us_shift = (uint8_t)shift;
            return;
        }
    }
    tb->us_mult  = 1u;
    tb->us_shift = 0u;
}

/*
 * Direct non-accumulating conversion for a 32-bit count offset from zero
 * (used only when no context/state exists). Returns floor(cycles * 1e6 / hz).
 */
static inline uint64_t litenpu_bm_timebase_direct_us(uint32_t cur32, uint32_t hz)
{
    uint32_t rem = 0u;
    uint64_t cyc = (uint64_t)cur32;
    uint64_t sec;

    if (hz == 0u) {
        hz = 100000000u;
    }
    sec = litenpu_bm_udivmod64_32(cyc, hz, &rem);
    return sec * 1000000ULL +
           litenpu_bm_udivmod64_32((uint64_t)rem * 1000000ULL, hz, NULL);
}

/*
 * Advance the fractional accumulator with a new 32-bit wrapping cycle/timer
 * count. `delta32` handles natural 32-bit counter wrap; multiplication by the
 * precomputed reciprocal uses only 64-bit integer multiply/add/shift (no
 * division).
 */
static inline uint64_t litenpu_bm_timebase_step(
    litenpu_bm_timebase_t *tb,
    uint32_t               cur32)
{
    uint32_t delta32;
    uint64_t frac;
    uint64_t mask;

    if (tb == NULL) {
        return litenpu_bm_timebase_direct_us(cur32, 100000000u);
    }
    delta32           = (uint32_t)(cur32 - tb->timer_last32);
    tb->timer_last32  = cur32;
    frac = (uint64_t)delta32 * (uint64_t)tb->us_mult + tb->timer_frac;
    if (tb->us_shift == 0u) {
        tb->timer_acc_us += frac;
        tb->timer_frac    = 0ULL;
    } else {
        tb->timer_acc_us += (frac >> tb->us_shift);
        mask               = (1ULL << tb->us_shift) - 1ULL;
        tb->timer_frac     = frac & mask;
    }
    return tb->timer_acc_us;
}

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_BM_TIMEBASE_H */
