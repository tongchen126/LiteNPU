/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Self-contained freestanding C99 bare-metal production demo entrypoint for
 * LiteNPU v4 (`demo_baremetal`). Zero `malloc`/`free`/`printf`:
 *   - Phase 1: BIOS-style Hardware POST (`litenpu_demo_run_all` 0-ULP + GOPS),
 *              compile-time gated by `DEMO_ENABLE_POST` (default 1)
 *   - Phase 2: Load active model (`--onnx` payload in DDR or built-in default)
 *              and verify 1 golden inference (0-ULP)
 *   - Phase 3: Continuous external FPGA Wishbone component service loop via
 *              `soc.npu_bridge` (`CSR_NPU_BRIDGE_*`) with cache coherency,
 *              64B-aligned batch frame strides & bit-exact RTL batch checksum
 *              verification
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <irq.h>
#include <libbase/uart.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "generated_default_pkg.h"
#include "litenpu_baremetal.h"
#include "litenpu_demo_suite.h"
#include "litenpu_driver.h"
#include "litenpu_runner.h"

/* Linker-Exported End of Static `.bss` in `main_ram` ------------------------------------------- */

extern char _ebss[];

/* DDR Memory Map & Compile-Time Configuration -------------------------------------------------- */

#define DEMO_BM_FW_RESERVE_BYTES  ((uintptr_t)0x00200000u)
#define DEMO_BM_HIGH_ARENA_OFFSET ((uintptr_t)0x01000000u) /* +16 MiB, leaves [8..16 MiB) for ONNX payload */
#define DEMO_BM_LARGE_RAM_THRESH  ((uintptr_t)0x02000000u) /* 32 MiB */
#define DEMO_BM_MAX_ARENA_BYTES   ((uintptr_t)0x04000000u) /* Cap at 64 MiB */

#define DEMO_ONNX_PAYLOAD_MAGIC   0x4C4E4F58u /* "LNOX" */
#define DEMO_BM_MAX_MODEL_IO      16u

#ifndef DEMO_MAX_BATCHES
#define DEMO_MAX_BATCHES 0u /* 0 = continuous service loop forever */
#endif

#ifndef DEMO_ENABLE_POST
#define DEMO_ENABLE_POST 1u /* 1 = run Phase 1 POST self-test; 0 = skip in production */
#endif

#define DEMO_BM_FRAME_ALIGN       64u
#define DEMO_BM_BRIDGE_SAMPLE_MAX 0xFFFFFFu /* Bridge CSRs use 24-bit frame strides */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t pkg_offset;
    uint32_t pkg_bytes;
    uint32_t golden_in_offset;
    uint32_t golden_in_bytes;
    uint32_t golden_out_offset;
    uint32_t golden_out_bytes;
    char     model_name[32];
} demo_onnx_payload_hdr_t;

static litenpu_io_info_t    g_bm_in_infos[DEMO_BM_MAX_MODEL_IO];
static litenpu_io_info_t    g_bm_out_infos[DEMO_BM_MAX_MODEL_IO];
static litenpu_bo_t        *g_bm_out_bos[DEMO_BM_MAX_MODEL_IO];
static litenpu_runner_in_t  g_bm_run_ins[DEMO_BM_MAX_MODEL_IO];
static litenpu_runner_out_t g_bm_run_outs[DEMO_BM_MAX_MODEL_IO];
static uint32_t             g_bm_in_offsets[DEMO_BM_MAX_MODEL_IO];
static uint32_t             g_bm_out_offsets[DEMO_BM_MAX_MODEL_IO];
static uint32_t             g_bm_in_sizes[DEMO_BM_MAX_MODEL_IO];
static uint32_t             g_bm_out_sizes[DEMO_BM_MAX_MODEL_IO];

int main(void);

#ifdef CONFIG_CPU_HAS_INTERRUPT
#if defined(NPU_BRIDGE_INTERRUPT) && defined(CSR_NPU_BRIDGE_EV_PENDING_ADDR)
static volatile uint32_t g_bridge_doorbell_irq_seen = 0u;
static void demo_bridge_isr(void)
{
    uint32_t pend = npu_bridge_ev_pending_read();
    g_bridge_doorbell_irq_seen = 1u;
    if (pend != 0u) {
        npu_bridge_ev_pending_write(pend);
    }
}
#endif

#if defined(CSR_TIMER0_BASE) && defined(TIMER0_INTERRUPT) && defined(CSR_TIMER0_EV_PENDING_ADDR)
static void demo_timer0_isr(void)
{
    uint32_t tp = timer0_ev_pending_read();
    if (tp != 0u) {
        timer0_ev_pending_write(tp);
    }
}
#endif

#if defined(LITENPU_INTERRUPT)  || defined(LITENPU1_INTERRUPT) || \
    defined(LITENPU2_INTERRUPT) || defined(LITENPU3_INTERRUPT) || \
    defined(LITENPU4_INTERRUPT) || defined(LITENPU5_INTERRUPT) || \
    defined(LITENPU6_INTERRUPT) || defined(LITENPU7_INTERRUPT)
static void demo_litenpu_handle_core_irq(uint32_t core_id, uint32_t base)
{
    uint32_t st = csr_read_simple((unsigned long)(base + LITENPU_REG_IRQ_STATUS));
    if ((st & LITENPU_IRQ_ALL_MASK) != 0u) {
        csr_write_simple(st & LITENPU_IRQ_ALL_MASK,
                         (unsigned long)(base + LITENPU_REG_IRQ_STATUS));
    }
    litenpu_bm_notify_irq(1u << core_id);
}
#endif

#if defined(LITENPU_INTERRUPT) && defined(CSR_LITENPU_BASE)
static void demo_litenpu0_isr(void) { demo_litenpu_handle_core_irq(0u, (uint32_t)CSR_LITENPU_BASE); }
#endif
#if defined(LITENPU1_INTERRUPT) && defined(CSR_LITENPU1_BASE)
static void demo_litenpu1_isr(void) { demo_litenpu_handle_core_irq(1u, (uint32_t)CSR_LITENPU1_BASE); }
#endif
#if defined(LITENPU2_INTERRUPT) && defined(CSR_LITENPU2_BASE)
static void demo_litenpu2_isr(void) { demo_litenpu_handle_core_irq(2u, (uint32_t)CSR_LITENPU2_BASE); }
#endif
#if defined(LITENPU3_INTERRUPT) && defined(CSR_LITENPU3_BASE)
static void demo_litenpu3_isr(void) { demo_litenpu_handle_core_irq(3u, (uint32_t)CSR_LITENPU3_BASE); }
#endif
#if defined(LITENPU4_INTERRUPT) && defined(CSR_LITENPU4_BASE)
static void demo_litenpu4_isr(void) { demo_litenpu_handle_core_irq(4u, (uint32_t)CSR_LITENPU4_BASE); }
#endif
#if defined(LITENPU5_INTERRUPT) && defined(CSR_LITENPU5_BASE)
static void demo_litenpu5_isr(void) { demo_litenpu_handle_core_irq(5u, (uint32_t)CSR_LITENPU5_BASE); }
#endif
#if defined(LITENPU6_INTERRUPT) && defined(CSR_LITENPU6_BASE)
static void demo_litenpu6_isr(void) { demo_litenpu_handle_core_irq(6u, (uint32_t)CSR_LITENPU6_BASE); }
#endif
#if defined(LITENPU7_INTERRUPT) && defined(CSR_LITENPU7_BASE)
static void demo_litenpu7_isr(void) { demo_litenpu_handle_core_irq(7u, (uint32_t)CSR_LITENPU7_BASE); }
#endif
#endif /* CONFIG_CPU_HAS_INTERRUPT */

/* Zero-Heap UART String & Integer Formatting Helpers ------------------------------------------- */

static void demo_uart_putc(char c)
{
#ifdef CSR_UART_BASE
    if (c == '\n') {
        uart_write('\r');
    }
    uart_write(c);
#else
    (void)c;
#endif
}

static void demo_uart_puts(const char *s)
{
    if (s == NULL) {
        return;
    }
    while (*s != '\0') {
        demo_uart_putc(*s++);
    }
}

static void demo_uart_sync(void)
{
#ifdef CSR_UART_BASE
    uart_sync();
#endif
}

#ifdef CSR_NPU_BRIDGE_BASE
static uint64_t demo_udiv64(uint64_t num, uint64_t den)
{
    uint64_t q   = 0ULL;
    uint64_t rem = 0ULL;
    int      bit;

    if (den == 0ULL) {
        return 0ULL;
    }
    if ((num >> 32) == 0ULL && (den >> 32) == 0ULL) {
        return (uint64_t)((uint32_t)num / (uint32_t)den);
    }
    for (bit = 63; bit >= 0; --bit) {
        rem = (rem << 1) | ((num >> (unsigned)bit) & 1ULL);
        if (rem >= den) {
            rem -= den;
            q |= (1ULL << (unsigned)bit);
        }
    }
    return q;
}
#endif

static void demo_uart_put_u32(uint32_t val)
{
    char     buf[12];
    uint32_t n = 0u;

    if (val == 0u) {
        demo_uart_putc('0');
        return;
    }
    while (val > 0u) {
        buf[n++] = (char)('0' + (val % 10u));
        val /= 10u;
    }
    while (n > 0u) {
        demo_uart_putc(buf[--n]);
    }
}

static void demo_uart_put_u64(uint64_t val)
{
    /* Avoid 64-bit software division `__udivdi3` on RV32IM when value fits in 32 bits. */
    if ((val >> 32) == 0ULL) {
        demo_uart_put_u32((uint32_t)val);
        return;
    }
    {
        char     buf[22];
        uint32_t n = 0u;
        uint64_t cur = val;

        while (cur != 0ULL) {
            uint64_t q   = 0ULL;
            uint32_t rem = 0u;
            int      bit;

            for (bit = 63; bit >= 0; --bit) {
                rem = (rem << 1) | (uint32_t)((cur >> (unsigned)bit) & 1ULL);
                if (rem >= 10u) {
                    rem -= 10u;
                    q |= (1ULL << (unsigned)bit);
                }
            }
            buf[n++] = (char)('0' + rem);
            cur      = q;
        }
        while (n > 0u) {
            demo_uart_putc(buf[--n]);
        }
    }
}

static void demo_uart_put_hex32(uint32_t val)
{
    static const char k_hex[16] = "0123456789abcdef";
    int               shift;

    demo_uart_puts("0x");
    for (shift = 28; shift >= 0; shift -= 4) {
        demo_uart_putc(k_hex[(val >> (unsigned)shift) & 0xfu]);
    }
}

static void demo_uart_put_i32(int32_t val)
{
    uint32_t mag;

    if (val < 0) {
        demo_uart_putc('-');
        mag = (uint32_t)(-(val + 1)) + 1u;
    } else {
        mag = (uint32_t)val;
    }
    demo_uart_put_u32(mag);
}

static void demo_uart_put_fixed_x100(uint32_t val_x100)
{
    uint32_t whole = val_x100 / 100u;
    uint32_t frac  = val_x100 % 100u;
    demo_uart_put_u32(whole);
    demo_uart_putc('.');
    demo_uart_putc((char)('0' + (frac / 10u)));
    demo_uart_putc((char)('0' + (frac % 10u)));
}

static void demo_uart_put_fixed_x10(uint32_t val_x10)
{
    uint32_t whole = val_x10 / 10u;
    uint32_t frac  = val_x10 % 10u;
    demo_uart_put_u32(whole);
    demo_uart_putc('.');
    demo_uart_putc((char)('0' + frac));
}

#if DEMO_ENABLE_POST
static void demo_uart_log(void *ctx, const char *msg)
{
    (void)ctx;
    demo_uart_puts(msg);
    demo_uart_putc('\n');
    demo_uart_sync();
}
#endif

/* DDR BO Arena Placement Helper (Strictly Above `_ebss` & Optional ONNX Payload) --------------- */

static uintptr_t demo_align_up_ptr(uintptr_t val, uintptr_t align)
{
    if (align == 0u || (UINTPTR_MAX - val) < (align - (uintptr_t)1u)) {
        return val & ~(align - (uintptr_t)1u);
    }
    return (val + (align - (uintptr_t)1u)) & ~(align - (uintptr_t)1u);
}

#ifdef CSR_NPU_BRIDGE_BASE
static bool demo_align_up_u32(uint32_t val, uint32_t align, uint32_t *out)
{
    uint32_t rem;

    if (out == NULL || align == 0u || (align & (align - 1u)) != 0u) {
        return false;
    }
    rem = val & (align - 1u);
    if (rem == 0u) {
        *out = val;
        return true;
    }
    if (val > (UINT32_MAX - (align - rem))) {
        return false;
    }
    *out = val + (align - rem);
    return true;
}

/* Batch Frame Layout / BO Sizing (64B-Aligned Strides, Overflow-Checked) ----------------------- */

typedef struct {
    uint32_t in_frame_stride;
    uint32_t out_frame_stride;
    uint32_t in_total_bytes;
    uint32_t out_total_bytes;
    uint32_t in_bo_bytes;
    uint32_t out_bo_bytes;
    uint32_t total_out_words;
} demo_bridge_batch_plan_t;

static bool demo_bridge_batch_plan_compute(
    uint32_t                  batch_size,
    uint32_t                  sample_in_bytes,
    uint32_t                  sample_out_bytes,
    demo_bridge_batch_plan_t *out)
{
    uint32_t in_stride;
    uint32_t out_stride;
    uint32_t in_total;
    uint32_t out_total;

    if (out == NULL) {
        return false;
    }
    out->in_frame_stride  = 0u;
    out->out_frame_stride = 0u;
    out->in_total_bytes   = 0u;
    out->out_total_bytes  = 0u;
    out->in_bo_bytes      = 0u;
    out->out_bo_bytes     = 0u;
    out->total_out_words  = 0u;
    if (batch_size == 0u || batch_size > 0xFFFFu ||
        sample_in_bytes == 0u || sample_out_bytes == 0u) {
        return false;
    }
    if (!demo_align_up_u32(sample_in_bytes, DEMO_BM_FRAME_ALIGN, &in_stride) ||
        !demo_align_up_u32(sample_out_bytes, DEMO_BM_FRAME_ALIGN, &out_stride)) {
        return false;
    }
    if (in_stride > DEMO_BM_BRIDGE_SAMPLE_MAX ||
        out_stride > DEMO_BM_BRIDGE_SAMPLE_MAX) {
        return false;
    }
    if (batch_size > ((UINT32_MAX - 63u) / in_stride) ||
        batch_size > ((UINT32_MAX - 63u) / out_stride)) {
        return false;
    }
    in_total  = batch_size * in_stride;
    out_total = batch_size * out_stride;
    out->in_frame_stride  = in_stride;
    out->out_frame_stride = out_stride;
    out->in_total_bytes   = in_total;
    out->out_total_bytes  = out_total;
    out->in_bo_bytes      = (in_total < 64u) ? 64u : in_total;
    out->out_bo_bytes     = (out_total < 64u) ? 64u : out_total;
    out->total_out_words  = (out_total + 3u) >> 2;
    return true;
}
#endif /* CSR_NPU_BRIDGE_BASE */

/* Multi-IO Metadata Range Bounds & Non-Overlap Validation --------------------------------------- */

static bool demo_io_ranges_valid(
    uint32_t        count,
    const uint32_t *offsets,
    const uint32_t *sizes,
    uint32_t        total_bytes)
{
    uint32_t i;
    uint32_t j;

    if (count > DEMO_BM_MAX_MODEL_IO) {
        return false;
    }
    if (count > 0u && (offsets == NULL || sizes == NULL)) {
        return false;
    }
    for (i = 0u; i < count; ++i) {
        uint32_t off = offsets[i];
        uint32_t sz  = sizes[i];

        if (off > total_bytes || sz > (total_bytes - off)) {
            return false;
        }
        if (sz == 0u) {
            continue;
        }
        for (j = 0u; j < i; ++j) {
            uint32_t off_j = offsets[j];
            uint32_t sz_j  = sizes[j];

            if (sz_j == 0u) {
                continue;
            }
            if (off < (off_j + sz_j) && off_j < (off + sz)) {
                return false;
            }
        }
    }
    return true;
}

#if defined(DEMO_ONNX_PAYLOAD_ADDR) && defined(MAIN_RAM_BASE) && defined(MAIN_RAM_SIZE)
static bool demo_payload_span_ok(uintptr_t avail, uint32_t off, uint32_t bytes, uintptr_t *span_max)
{
    uintptr_t u_off = (uintptr_t)off;
    uintptr_t u_len = (uintptr_t)bytes;
    uintptr_t end;

    if (u_off > avail || u_len > (avail - u_off)) {
        return false;
    }
    end = u_off + u_len;
    if (end > *span_max) {
        *span_max = end;
    }
    return true;
}
#endif

static void demo_configure_ddr_arena(litenpu_baremetal_cfg_t *bm_cfg)
{
    uint32_t i;
    uint8_t *raw = (uint8_t *)bm_cfg;

    for (i = 0u; i < (uint32_t)sizeof(*bm_cfg); ++i) {
        raw[i] = 0u;
    }

#if defined(MAIN_RAM_BASE) && defined(MAIN_RAM_SIZE)
    {
        const uintptr_t ram_base     = (uintptr_t)MAIN_RAM_BASE;
        const uintptr_t ram_size     = (uintptr_t)MAIN_RAM_SIZE;
        const uintptr_t ram_end      = (UINTPTR_MAX - ram_base >= ram_size)
            ? (ram_base + ram_size)
            : UINTPTR_MAX;
        const uintptr_t ebss_aligned = demo_align_up_ptr((uintptr_t)_ebss, (uintptr_t)64u);
        uintptr_t       fw_floor     = (ram_size > DEMO_BM_FW_RESERVE_BYTES)
            ? (ram_base + DEMO_BM_FW_RESERVE_BYTES)
            : ebss_aligned;
        uintptr_t       arena_start;
        uintptr_t       arena_end    = ram_end;

        if (ebss_aligned > fw_floor) {
            fw_floor = ebss_aligned;
        }
        arena_start = fw_floor;
        if (ram_size >= DEMO_BM_LARGE_RAM_THRESH &&
            (ram_end - ram_base) > DEMO_BM_HIGH_ARENA_OFFSET) {
            uintptr_t high_start = ram_base + DEMO_BM_HIGH_ARENA_OFFSET;
            if (high_start > arena_start) {
                arena_start = high_start;
            }
        }

#ifdef DEMO_ONNX_PAYLOAD_ADDR
        {
            const uintptr_t p_addr = (uintptr_t)DEMO_ONNX_PAYLOAD_ADDR;
            if (p_addr >= ram_base && p_addr < ram_end &&
                (ram_end - p_addr) >= (uintptr_t)sizeof(demo_onnx_payload_hdr_t)) {
                const uintptr_t                p_avail = ram_end - p_addr;
                const demo_onnx_payload_hdr_t *hdr     = (const demo_onnx_payload_hdr_t *)p_addr;
                uintptr_t                      span    = (uintptr_t)sizeof(demo_onnx_payload_hdr_t);

                if (hdr->magic == DEMO_ONNX_PAYLOAD_MAGIC && hdr->version == 1u &&
                    hdr->pkg_bytes >= 64u &&
                    demo_payload_span_ok(p_avail, hdr->pkg_offset, hdr->pkg_bytes, &span) &&
                    demo_payload_span_ok(p_avail, hdr->golden_in_offset, hdr->golden_in_bytes, &span) &&
                    demo_payload_span_ok(p_avail, hdr->golden_out_offset, hdr->golden_out_bytes, &span)) {
                    uintptr_t p_floor = p_addr & ~(uintptr_t)63u;
                    uintptr_t p_end   = demo_align_up_ptr(p_addr + span, (uintptr_t)64u);
                    if (p_end < p_addr || p_end > ram_end) {
                        p_end = ram_end;
                    }

                    /* Keep DDR arena strictly disjoint from the staged ONNX payload. */
                    if (p_floor < arena_end && p_end > arena_start) {
                        uintptr_t before_len  = (p_floor > fw_floor)
                            ? ((p_floor - fw_floor) & ~(uintptr_t)63u)
                            : 0u;
                        uintptr_t after_start = (p_end > fw_floor) ? p_end : fw_floor;
                        uintptr_t after_len   = (ram_end > after_start)
                            ? ((ram_end - after_start) & ~(uintptr_t)63u)
                            : 0u;

                        if (after_len >= before_len && after_len >= (uintptr_t)4096u) {
                            arena_start = after_start;
                            arena_end   = ram_end;
                        } else if (before_len >= (uintptr_t)4096u) {
                            arena_start = fw_floor;
                            arena_end   = p_floor;
                        } else {
                            arena_start = ram_end;
                            arena_end   = ram_end;
                        }
                    }
                }
            }
        }
#endif

        if (arena_start < arena_end) {
            uintptr_t arena_len = (arena_end - arena_start) & ~(uintptr_t)63u;
            if (arena_len > DEMO_BM_MAX_ARENA_BYTES) {
                arena_len = DEMO_BM_MAX_ARENA_BYTES;
            }
            if (arena_len >= (uintptr_t)4096u) {
                bm_cfg->arena_base  = (void *)arena_start;
                bm_cfg->arena_bytes = (size_t)arena_len;
            }
        }
    }
#endif
}

/* RTL Wishbone Checksum Helper (Exact Match with `FPGAImageBatchFeeder`) ----------------------- */

#ifdef CSR_NPU_BRIDGE_BASE
static uint32_t demo_compute_wb_checksum(const uint8_t *buf, uint32_t total_words)
{
    uint32_t h = 0x811C9DC5u;
    uint32_t w;

    for (w = 0u; w < total_words; ++w) {
        uint32_t off  = w * 4u;
        uint32_t b0   = (uint32_t)buf[off + 0u];
        uint32_t b1   = (uint32_t)buf[off + 1u];
        uint32_t b2   = (uint32_t)buf[off + 2u];
        uint32_t b3   = (uint32_t)buf[off + 3u];
        uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t rot  = (h << 5) | (h >> 27);
        h = (rot ^ word) + 0x9E3779B9u;
    }
    return h;
}
#endif

static uint32_t demo_max_ulp_diff(
    const uint8_t *got,
    const uint8_t *ref,
    uint32_t       nbytes,
    uint8_t        dtype)
{
    uint32_t max_d = 0u;
    uint32_t i;

    if (dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        uint32_t n = nbytes / 4u;
        for (i = 0u; i < n; ++i) {
            uint32_t off = i * 4u;
            uint32_t ua  = ((uint32_t)got[off + 0u]) |
                           ((uint32_t)got[off + 1u] << 8) |
                           ((uint32_t)got[off + 2u] << 16) |
                           ((uint32_t)got[off + 3u] << 24);
            uint32_t ub  = ((uint32_t)ref[off + 0u]) |
                           ((uint32_t)ref[off + 1u] << 8) |
                           ((uint32_t)ref[off + 2u] << 16) |
                           ((uint32_t)ref[off + 3u] << 24);
            int64_t  diff = (int64_t)(int32_t)ua - (int64_t)(int32_t)ub;
            uint64_t u    = (diff < 0) ? (uint64_t)(-diff) : (uint64_t)diff;
            uint32_t uc   = (u > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)u;
            if (uc > max_d) {
                max_d = uc;
            }
        }
        return max_d;
    }

    if (dtype == (uint8_t)LITENPU_DTYPE_INT16) {
        uint32_t n = nbytes / 2u;
        for (i = 0u; i < n; ++i) {
            uint32_t off = i * 2u;
            int16_t  a   = (int16_t)(uint16_t)(((uint16_t)got[off + 0u]) | ((uint16_t)got[off + 1u] << 8));
            int16_t  b   = (int16_t)(uint16_t)(((uint16_t)ref[off + 0u]) | ((uint16_t)ref[off + 1u] << 8));
            int32_t  diff = (int32_t)a - (int32_t)b;
            uint32_t u    = (diff < 0) ? (uint32_t)(-diff) : (uint32_t)diff;
            if (u > max_d) {
                max_d = u;
            }
        }
        return max_d;
    }

    for (i = 0u; i < nbytes; ++i) {
        int32_t a;
        int32_t b;
        int32_t diff;
        if (dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
            a = (int32_t)got[i];
            b = (int32_t)ref[i];
        } else {
            a = (int32_t)(int8_t)got[i];
            b = (int32_t)(int8_t)ref[i];
        }
        diff = (a >= b) ? (a - b) : (b - a);
        if ((uint32_t)diff > max_d) {
            max_d = (uint32_t)diff;
        }
    }
    return max_d;
}

/* Bare-Metal Entrypoint ------------------------------------------------------------------------ */

int main(void)
{
    litenpu_baremetal_cfg_t bm_cfg;
    litenpu_device_cfg_t    dev_cfg;
    litenpu_device_t       *dev    = NULL;
    litenpu_runner_t       *runner = NULL;
    litenpu_runner_cfg_t    rcfg;
    litenpu_io_info_t       in_info          = {0};
    litenpu_io_info_t       out_info         = {0};
    const void             *pkg_ptr          = NULL;
    uint32_t                pkg_bytes        = 0u;
    const uint8_t          *golden_in_ptr    = NULL;
    uint32_t                golden_in_bytes  = 0u;
    const uint8_t          *golden_out_ptr   = NULL;
    uint32_t                golden_out_bytes = 0u;
    bool                    used_onnx_payload = false;
#ifdef CSR_NPU_BRIDGE_BASE
    bool                    model_io_meta_ok = false;
#endif
    char                    model_name[32];
    uint32_t                num_layers  = 0u;
    uint32_t                hw_layers   = 0u;
    uint32_t                cpu_layers  = 0u;
    uint32_t                arena_bytes = 0u;
    uint32_t                n_in        = 0u;
    uint32_t                n_out       = 0u;
    uint64_t                npu_clk_hz  = 0ULL;
    const char             *npu_clk_src = "unknown";
    int                     rc;
    uint32_t                i;

#ifdef CSR_UART_BASE
    uart_init();
#endif
#ifdef CONFIG_CPU_HAS_INTERRUPT
    {
        unsigned int irq_mask = 0u;
        if (irq_attach) {
#if defined(CSR_TIMER0_BASE) && defined(TIMER0_INTERRUPT) && defined(CSR_TIMER0_EV_PENDING_ADDR)
            (void)irq_attach(TIMER0_INTERRUPT, demo_timer0_isr);
#endif
#if defined(LITENPU_INTERRUPT) && defined(CSR_LITENPU_BASE)
            (void)irq_attach(LITENPU_INTERRUPT, demo_litenpu0_isr);
#endif
#if defined(LITENPU1_INTERRUPT) && defined(CSR_LITENPU1_BASE)
            (void)irq_attach(LITENPU1_INTERRUPT, demo_litenpu1_isr);
#endif
#if defined(LITENPU2_INTERRUPT) && defined(CSR_LITENPU2_BASE)
            (void)irq_attach(LITENPU2_INTERRUPT, demo_litenpu2_isr);
#endif
#if defined(LITENPU3_INTERRUPT) && defined(CSR_LITENPU3_BASE)
            (void)irq_attach(LITENPU3_INTERRUPT, demo_litenpu3_isr);
#endif
#if defined(LITENPU4_INTERRUPT) && defined(CSR_LITENPU4_BASE)
            (void)irq_attach(LITENPU4_INTERRUPT, demo_litenpu4_isr);
#endif
#if defined(LITENPU5_INTERRUPT) && defined(CSR_LITENPU5_BASE)
            (void)irq_attach(LITENPU5_INTERRUPT, demo_litenpu5_isr);
#endif
#if defined(LITENPU6_INTERRUPT) && defined(CSR_LITENPU6_BASE)
            (void)irq_attach(LITENPU6_INTERRUPT, demo_litenpu6_isr);
#endif
#if defined(LITENPU7_INTERRUPT) && defined(CSR_LITENPU7_BASE)
            (void)irq_attach(LITENPU7_INTERRUPT, demo_litenpu7_isr);
#endif
#if defined(NPU_BRIDGE_INTERRUPT) && defined(CSR_NPU_BRIDGE_EV_PENDING_ADDR)
            (void)irq_attach(NPU_BRIDGE_INTERRUPT, demo_bridge_isr);
#endif
        }
#ifdef UART_INTERRUPT
        irq_mask |= (1u << UART_INTERRUPT);
#endif
#ifdef TIMER0_INTERRUPT
        irq_mask |= (1u << TIMER0_INTERRUPT);
#endif
#ifdef LITENPU_INTERRUPT
        irq_mask |= (1u << LITENPU_INTERRUPT);
#endif
#ifdef LITENPU1_INTERRUPT
        irq_mask |= (1u << LITENPU1_INTERRUPT);
#endif
#ifdef LITENPU2_INTERRUPT
        irq_mask |= (1u << LITENPU2_INTERRUPT);
#endif
#ifdef LITENPU3_INTERRUPT
        irq_mask |= (1u << LITENPU3_INTERRUPT);
#endif
#ifdef LITENPU4_INTERRUPT
        irq_mask |= (1u << LITENPU4_INTERRUPT);
#endif
#ifdef LITENPU5_INTERRUPT
        irq_mask |= (1u << LITENPU5_INTERRUPT);
#endif
#ifdef LITENPU6_INTERRUPT
        irq_mask |= (1u << LITENPU6_INTERRUPT);
#endif
#ifdef LITENPU7_INTERRUPT
        irq_mask |= (1u << LITENPU7_INTERRUPT);
#endif
#ifdef NPU_BRIDGE_INTERRUPT
        irq_mask |= (1u << NPU_BRIDGE_INTERRUPT);
#endif
        irq_setmask(irq_mask);
        irq_setie(1u);
    }
#endif

    demo_uart_puts("\n[BAREMETAL-DEMO] LiteNPU v4 Freestanding Bare-Metal Production Demo\n");
    demo_configure_ddr_arena(&bm_cfg);

    demo_uart_puts("[BAREMETAL-DEMO] firmware _ebss=");
    demo_uart_put_hex32((uint32_t)(uintptr_t)_ebss);
    demo_uart_puts(" arena_base=");
    demo_uart_put_hex32((uint32_t)(uintptr_t)bm_cfg.arena_base);
    demo_uart_puts(" arena_bytes=");
    demo_uart_put_hex32((uint32_t)bm_cfg.arena_bytes);
    demo_uart_putc('\n');
    demo_uart_sync();

    litenpu_device_cfg_init_default(&dev_cfg);
    dev_cfg.backend_cfg = &bm_cfg;
#if defined(CONFIG_CPU_HAS_INTERRUPT) && defined(LITENPU_INTERRUPT)
    dev_cfg.enable_irqs = true;
#endif

    rc = litenpu_open_uri("baremetal://0", &dev_cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        demo_uart_puts("[BAREMETAL-DEMO] litenpu_open_uri(\"baremetal://0\") failed rc=");
        demo_uart_put_i32((int32_t)rc);
        demo_uart_putc('\n');
        demo_uart_puts("[BAREMETAL-DEMO] RESULT: FAIL\n");
        demo_uart_sync();
        for (;;) {
        }
    }

    /* Resolve NPU clock: public hw_info API first, build macro/sync clock fallback only. */
    {
        litenpu_hw_info_t hw_info;
        uint32_t          k;
        bool              resolved = false;

        for (k = 0u; k < (uint32_t)sizeof(hw_info); ++k) {
            ((uint8_t *)&hw_info)[k] = 0u;
        }
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL) {
            npu_clk_hz  = hw_info.npu_clk_hz;
            npu_clk_src = "hw-info";
            resolved    = true;
        }
#ifdef LITENPU_NPU_CLK_FREQ
        if (!resolved) {
            npu_clk_hz  = (uint64_t)LITENPU_NPU_CLK_FREQ;
            npu_clk_src = "build-macro";
            resolved    = true;
        }
#endif
        if (!resolved) {
#ifdef CONFIG_CLOCK_FREQUENCY
            npu_clk_hz = (uint64_t)CONFIG_CLOCK_FREQUENCY;
#endif
            if (npu_clk_hz == 0ULL) {
                npu_clk_hz = 100000000ULL;
            }
            npu_clk_src = "sync-clock-fallback";
            demo_uart_puts("[BAREMETAL-DEMO] WARN: NPU clock unavailable from litenpu_get_hw_info(); using sync clock fallback hz=");
            demo_uart_put_u64(npu_clk_hz);
            demo_uart_putc('\n');
            demo_uart_sync();
        }
        demo_uart_puts("[BAREMETAL-DEMO] NPU clock hz=");
        demo_uart_put_u64(npu_clk_hz);
        demo_uart_puts(" source=");
        demo_uart_puts(npu_clk_src);
        demo_uart_putc('\n');
        demo_uart_sync();
    }

    /* Phase 1: BIOS-Style Hardware POST (Compile-Time Gated by `DEMO_ENABLE_POST`) ------------- */
#if DEMO_ENABLE_POST
    {
        litenpu_demo_summary_t summary;
        uint32_t               c;

        rc = litenpu_demo_run_all(dev, demo_uart_log, NULL, &summary);

        demo_uart_puts("[BAREMETAL-DEMO] SUMMARY num_cores=");
        demo_uart_put_u32(summary.num_cores);
        demo_uart_puts(" feature_mask=");
        demo_uart_put_hex32(summary.feature_mask);
        demo_uart_puts(" workloads_hw_passed=");
        demo_uart_put_u32(summary.workloads_hw_passed);
        demo_uart_puts(" workloads_skipped=");
        demo_uart_put_u32(summary.workloads_skipped);
        demo_uart_puts(" checked_bytes=");
        demo_uart_put_u64(summary.checked_bytes);
        demo_uart_puts(" max_ulp_diff=");
        demo_uart_put_u32(summary.max_ulp_diff);
        demo_uart_putc('\n');

        demo_uart_puts("[BAREMETAL-DEMO] PER_CORE_JOBS");
        for (c = 0u; c < summary.num_cores && c < 8u; ++c) {
            demo_uart_puts(" core");
            demo_uart_put_u32(c);
            demo_uart_putc('=');
            demo_uart_put_u64(summary.per_core_completed[c]);
        }
        demo_uart_putc('\n');

        demo_uart_puts("[BAREMETAL-DEMO] GOPS logical_ops=");
        demo_uart_put_u64(summary.total_logical_ops);
        demo_uart_puts(" padded_ops=");
        demo_uart_put_u64(summary.total_padded_ops);
        demo_uart_puts(" hw_cycles=");
        demo_uart_put_u64(summary.total_hw_cycles);
        demo_uart_puts(" stall_cycles=");
        demo_uart_put_u64(summary.total_stall_cycles);
        demo_uart_puts(" elapsed_us=");
        demo_uart_put_u64(summary.elapsed_us);
        demo_uart_puts(" measured=");
        demo_uart_put_fixed_x100(summary.measured_gops_x100);
        demo_uart_puts(" padded=");
        demo_uart_put_fixed_x100(summary.padded_gops_x100);
        demo_uart_puts(" stall_pct=");
        demo_uart_put_fixed_x10(summary.stall_pct_x10);
        demo_uart_puts("%\n");

        if (rc == LITENPU_OK &&
            summary.workloads_failed == 0u &&
            summary.workloads_hw_passed > 0u &&
            summary.max_ulp_diff == 0u) {
            demo_uart_puts("[BAREMETAL-DEMO] RESULT: PASS (0-ULP)\n");
        } else {
            demo_uart_puts("[BAREMETAL-DEMO] RESULT: FAIL (rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_puts(" failed=");
            demo_uart_put_u32(summary.workloads_failed);
            demo_uart_puts(" max_ulp=");
            demo_uart_put_u32(summary.max_ulp_diff);
            demo_uart_puts(")\n");
            demo_uart_sync();
            litenpu_close(dev);
            for (;;) {
            }
        }
        demo_uart_sync();
    }
#else
    demo_uart_puts("[BAREMETAL-DEMO] Phase 1 POST skipped (DEMO_ENABLE_POST=0)\n");
    demo_uart_sync();
#endif

    /* Phase 2: Load Active Model (User `--onnx` in DDR or Built-in Default) -------------------- */
    for (i = 0u; i < 32u; ++i) {
        model_name[i] = '\0';
    }

#ifdef DEMO_ONNX_PAYLOAD_ADDR
    {
        const uintptr_t p_addr = (uintptr_t)DEMO_ONNX_PAYLOAD_ADDR;
#if defined(MAIN_RAM_BASE) && defined(MAIN_RAM_SIZE)
        const uintptr_t ram_base = (uintptr_t)MAIN_RAM_BASE;
        const uintptr_t ram_size = (uintptr_t)MAIN_RAM_SIZE;
        const uintptr_t ram_end  = (UINTPTR_MAX - ram_base >= ram_size)
            ? (ram_base + ram_size)
            : UINTPTR_MAX;
        if (p_addr >= ram_base && p_addr < ram_end &&
            (ram_end - p_addr) >= (uintptr_t)sizeof(demo_onnx_payload_hdr_t)) {
            const uintptr_t                p_avail = ram_end - p_addr;
            const uint8_t                 *pbase   = (const uint8_t *)p_addr;
            const demo_onnx_payload_hdr_t *phdr    = (const demo_onnx_payload_hdr_t *)pbase;
            uintptr_t                      span    = (uintptr_t)sizeof(demo_onnx_payload_hdr_t);
            if (phdr->magic == DEMO_ONNX_PAYLOAD_MAGIC && phdr->version == 1u &&
                phdr->pkg_bytes >= 64u &&
                demo_payload_span_ok(p_avail, phdr->pkg_offset, phdr->pkg_bytes, &span) &&
                demo_payload_span_ok(p_avail, phdr->golden_in_offset, phdr->golden_in_bytes, &span) &&
                demo_payload_span_ok(p_avail, phdr->golden_out_offset, phdr->golden_out_bytes, &span)) {
                pkg_ptr           = (const void *)(pbase + phdr->pkg_offset);
                pkg_bytes         = phdr->pkg_bytes;
                golden_in_ptr     = (phdr->golden_in_bytes > 0u) ? (pbase + phdr->golden_in_offset) : NULL;
                golden_in_bytes   = phdr->golden_in_bytes;
                golden_out_ptr    = (phdr->golden_out_bytes > 0u) ? (pbase + phdr->golden_out_offset) : NULL;
                golden_out_bytes  = phdr->golden_out_bytes;
                used_onnx_payload = true;
                for (i = 0u; i < 31u; ++i) {
                    model_name[i] = phdr->model_name[i];
                    if (phdr->model_name[i] == '\0') {
                        break;
                    }
                }
                model_name[31] = '\0';
            }
        }
#else
        const uint8_t                 *pbase = (const uint8_t *)p_addr;
        const demo_onnx_payload_hdr_t *phdr  = (const demo_onnx_payload_hdr_t *)pbase;
        if (phdr->magic == DEMO_ONNX_PAYLOAD_MAGIC && phdr->version == 1u && phdr->pkg_bytes >= 64u) {
            pkg_ptr           = (const void *)(pbase + phdr->pkg_offset);
            pkg_bytes         = phdr->pkg_bytes;
            golden_in_ptr     = (phdr->golden_in_bytes > 0u) ? (pbase + phdr->golden_in_offset) : NULL;
            golden_in_bytes   = phdr->golden_in_bytes;
            golden_out_ptr    = (phdr->golden_out_bytes > 0u) ? (pbase + phdr->golden_out_offset) : NULL;
            golden_out_bytes  = phdr->golden_out_bytes;
            used_onnx_payload = true;
            for (i = 0u; i < 31u; ++i) {
                model_name[i] = phdr->model_name[i];
                if (phdr->model_name[i] == '\0') {
                    break;
                }
            }
            model_name[31] = '\0';
        }
#endif
    }
#endif

    if (pkg_ptr == NULL) {
        const char *def_name = DEMO_DEFAULT_MODEL_NAME;
        pkg_ptr              = (const void *)g_default_model_pkg;
        pkg_bytes            = DEMO_DEFAULT_PKG_BYTES;
        golden_in_ptr        = g_default_golden_in;
        golden_in_bytes      = DEMO_DEFAULT_GOLDEN_IN_BYTES;
        golden_out_ptr       = g_default_golden_out;
        golden_out_bytes     = DEMO_DEFAULT_GOLDEN_OUT_BYTES;
        for (i = 0u; i < 31u && def_name[i] != '\0'; ++i) {
            model_name[i] = def_name[i];
        }
        model_name[31] = '\0';
    }

    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core  = LITENPU_CORE_ANY;

    rc = litenpu_runner_create(dev, pkg_ptr, (size_t)pkg_bytes, &rcfg, &runner);
    if (rc != LITENPU_OK || runner == NULL) {
        demo_uart_puts("[MODEL-LOAD] FAIL rc=");
        demo_uart_put_i32((int32_t)rc);
        demo_uart_putc('\n');
        demo_uart_sync();
        litenpu_close(dev);
        for (;;) {
        }
    }

    rc = litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers, &cpu_layers, &arena_bytes);
    if (rc != LITENPU_OK) {
        demo_uart_puts("[MODEL-LOAD] FAIL get_pkg_summary rc=");
        demo_uart_put_i32((int32_t)rc);
        demo_uart_putc('\n');
        demo_uart_sync();
        litenpu_runner_destroy(runner);
        litenpu_close(dev);
        for (;;) {
        }
    }

    n_in  = litenpu_runner_num_inputs(runner);
    n_out = litenpu_runner_num_outputs(runner);
    {
        uint32_t total_in_bytes  = 0u;
        uint32_t total_out_bytes = 0u;
        bool     io_meta_ok      = (n_in > 0u && n_out > 0u &&
                                    n_in <= DEMO_BM_MAX_MODEL_IO && n_out <= DEMO_BM_MAX_MODEL_IO);

        for (i = 0u; i < DEMO_BM_MAX_MODEL_IO; ++i) {
            g_bm_out_bos[i]     = NULL;
            g_bm_in_offsets[i]  = 0u;
            g_bm_out_offsets[i] = 0u;
            g_bm_in_sizes[i]    = 0u;
            g_bm_out_sizes[i]   = 0u;
        }
        if (io_meta_ok) {
            for (i = 0u; i < n_in; ++i) {
                if (litenpu_runner_get_input_info(runner, i, &g_bm_in_infos[i]) != LITENPU_OK) {
                    io_meta_ok = false;
                    break;
                }
                g_bm_in_sizes[i]   = g_bm_in_infos[i].byte_size;
                g_bm_in_offsets[i] = total_in_bytes;
                if (UINT32_MAX - total_in_bytes < g_bm_in_infos[i].byte_size) {
                    io_meta_ok = false;
                    break;
                }
                total_in_bytes += g_bm_in_infos[i].byte_size;
            }
        }
        if (io_meta_ok &&
            !demo_io_ranges_valid(n_in, g_bm_in_offsets, g_bm_in_sizes, total_in_bytes)) {
            io_meta_ok = false;
        }
        if (io_meta_ok) {
            for (i = 0u; i < n_out; ++i) {
                if (litenpu_runner_get_output_info(runner, i, &g_bm_out_infos[i]) != LITENPU_OK) {
                    io_meta_ok = false;
                    break;
                }
                g_bm_out_sizes[i]   = g_bm_out_infos[i].byte_size;
                g_bm_out_offsets[i] = total_out_bytes;
                if (UINT32_MAX - total_out_bytes < g_bm_out_infos[i].byte_size) {
                    io_meta_ok = false;
                    break;
                }
                total_out_bytes += g_bm_out_infos[i].byte_size;
            }
        }
        if (io_meta_ok &&
            !demo_io_ranges_valid(n_out, g_bm_out_offsets, g_bm_out_sizes, total_out_bytes)) {
            io_meta_ok = false;
        }
        if (n_in > 0u) {
            in_info = g_bm_in_infos[0];
        }
        if (n_out > 0u) {
            out_info = g_bm_out_infos[0];
        }

#ifdef DEMO_DEFAULT_NUM_INPUTS
        if (!used_onnx_payload && io_meta_ok) {
            if (n_in != g_demo_model_num_inputs || n_out != g_demo_model_num_outputs) {
                io_meta_ok = false;
            } else {
                for (i = 0u; i < n_in; ++i) {
                    if (g_bm_in_infos[i].byte_size != g_demo_model_in_sizes[i]) {
                        io_meta_ok = false;
                        break;
                    }
                    g_bm_in_sizes[i]    = g_demo_model_in_sizes[i];
                    g_bm_in_offsets[i]  = g_demo_model_in_offsets[i];
                }
                for (i = 0u; i < n_out && io_meta_ok; ++i) {
                    if (g_bm_out_infos[i].byte_size != g_demo_model_out_sizes[i]) {
                        io_meta_ok = false;
                        break;
                    }
                    g_bm_out_sizes[i]   = g_demo_model_out_sizes[i];
                    g_bm_out_offsets[i] = g_demo_model_out_offsets[i];
                }
                if (io_meta_ok &&
                    (!demo_io_ranges_valid(n_in, g_bm_in_offsets, g_bm_in_sizes, total_in_bytes) ||
                     !demo_io_ranges_valid(n_out, g_bm_out_offsets, g_bm_out_sizes, total_out_bytes))) {
                    io_meta_ok = false;
                }
            }
        }
#else
        (void)used_onnx_payload;
#endif
#ifdef CSR_NPU_BRIDGE_BASE
        model_io_meta_ok = io_meta_ok;
#endif

        demo_uart_puts("[MODEL-LOAD] name=");
        demo_uart_puts(model_name);
        demo_uart_puts(" layers=");
        demo_uart_put_u32(num_layers);
        demo_uart_puts(" (hw=");
        demo_uart_put_u32(hw_layers);
        demo_uart_puts(" cpu_fallback=");
        demo_uart_put_u32(cpu_layers);
        demo_uart_puts(") inputs=");
        demo_uart_put_u32(n_in);
        demo_uart_puts(" outputs=");
        demo_uart_put_u32(n_out);
        demo_uart_puts(" in_bytes=");
        demo_uart_put_u32(in_info.byte_size);
        demo_uart_puts(" out_bytes=");
        demo_uart_put_u32(out_info.byte_size);
        demo_uart_putc('\n');
        demo_uart_sync();

        if (io_meta_ok &&
            golden_in_ptr != NULL &&
            golden_out_ptr != NULL &&
            golden_in_bytes == total_in_bytes &&
            golden_out_bytes == total_out_bytes) {
            litenpu_run_stats_t rstats;
            bool                selftest_ok = false;
            uint32_t            max_ulp     = 0u;

            for (i = 0u; i < (uint32_t)sizeof(rstats); ++i) {
                ((uint8_t *)&rstats)[i] = 0u;
            }

            if (n_in == 1u && n_out == 1u) {
                litenpu_bo_t *test_out_bo = NULL;
                uint64_t      out_alloc   = (golden_out_bytes > 0u) ? (uint64_t)golden_out_bytes : 64ULL;

                rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, out_alloc, &test_out_bo);
                if (rc != LITENPU_OK || test_out_bo == NULL || litenpu_bo_host_ptr(test_out_bo) == NULL) {
                    demo_uart_puts("[MODEL-SELFTEST] FAIL BO alloc rc=");
                    demo_uart_put_i32((int32_t)((rc != LITENPU_OK) ? rc : LITENPU_ERR_NULL_PTR));
                    demo_uart_puts(" bytes=");
                    demo_uart_put_u32(golden_out_bytes);
                    demo_uart_putc('\n');
                } else {
                    rc = litenpu_runner_run(
                        runner,
                        golden_in_ptr,
                        (size_t)golden_in_bytes,
                        litenpu_bo_host_ptr(test_out_bo),
                        (size_t)golden_out_bytes,
                        &rstats);
                    if (rc != LITENPU_OK) {
                        demo_uart_puts("[MODEL-SELFTEST] FAIL run rc=");
                        demo_uart_put_i32((int32_t)rc);
                        demo_uart_putc('\n');
                    } else {
                        max_ulp = demo_max_ulp_diff(
                            (const uint8_t *)litenpu_bo_host_ptr(test_out_bo),
                            golden_out_ptr,
                            golden_out_bytes,
                            out_info.dtype);
                        if (max_ulp == 0u) {
                            selftest_ok = true;
                        } else {
                            demo_uart_puts("[MODEL-SELFTEST] FAIL max_ulp=");
                            demo_uart_put_u32(max_ulp);
                            demo_uart_putc('\n');
                        }
                    }
                }
                if (test_out_bo != NULL) {
                    (void)litenpu_bo_free(dev, test_out_bo);
                }
            } else {
                bool alloc_ok = true;
                for (i = 0u; i < n_in; ++i) {
                    g_bm_run_ins[i].data      = golden_in_ptr + g_bm_in_offsets[i];
                    g_bm_run_ins[i].byte_size = g_bm_in_infos[i].byte_size;
                    g_bm_run_ins[i].bo_opt    = NULL;
                }
                for (i = 0u; i < n_out; ++i) {
                    uint64_t sz = (uint64_t)((g_bm_out_infos[i].byte_size + 63u) & ~63u);
                    if (sz < 64ULL) {
                        sz = 64ULL;
                    }
                    rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, sz, &g_bm_out_bos[i]);
                    if (rc != LITENPU_OK || g_bm_out_bos[i] == NULL ||
                        litenpu_bo_host_ptr(g_bm_out_bos[i]) == NULL) {
                        demo_uart_puts("[MODEL-SELFTEST] FAIL BO alloc head=");
                        demo_uart_put_u32(i);
                        demo_uart_puts(" rc=");
                        demo_uart_put_i32((int32_t)((rc != LITENPU_OK) ? rc : LITENPU_ERR_NULL_PTR));
                        demo_uart_putc('\n');
                        alloc_ok = false;
                        break;
                    }
                    g_bm_run_outs[i].data      = litenpu_bo_host_ptr(g_bm_out_bos[i]);
                    g_bm_run_outs[i].byte_size = g_bm_out_infos[i].byte_size;
                    g_bm_run_outs[i].bo_opt    = g_bm_out_bos[i];
                }
                if (alloc_ok) {
                    rc = litenpu_runner_run_multi(
                        runner, g_bm_run_ins, n_in, g_bm_run_outs, n_out, &rstats);
                    if (rc != LITENPU_OK) {
                        demo_uart_puts("[MODEL-SELFTEST] FAIL run_multi rc=");
                        demo_uart_put_i32((int32_t)rc);
                        demo_uart_putc('\n');
                    } else {
                        for (i = 0u; i < n_out; ++i) {
                            uint32_t u = demo_max_ulp_diff(
                                (const uint8_t *)litenpu_bo_host_ptr(g_bm_out_bos[i]),
                                golden_out_ptr + g_bm_out_offsets[i],
                                g_bm_out_infos[i].byte_size,
                                g_bm_out_infos[i].dtype);
                            if (u > max_ulp) {
                                max_ulp = u;
                            }
                        }
                        if (max_ulp == 0u) {
                            selftest_ok = true;
                        } else {
                            demo_uart_puts("[MODEL-SELFTEST] FAIL max_ulp=");
                            demo_uart_put_u32(max_ulp);
                            demo_uart_putc('\n');
                        }
                    }
                }
                for (i = 0u; i < n_out; ++i) {
                    if (g_bm_out_bos[i] != NULL) {
                        (void)litenpu_bo_free(dev, g_bm_out_bos[i]);
                        g_bm_out_bos[i] = NULL;
                    }
                }
            }

            if (selftest_ok) {
                demo_uart_puts("[MODEL-SELFTEST] PASS (0-ULP)");
                if (n_out > 1u) {
                    demo_uart_puts(" heads=");
                    demo_uart_put_u32(n_out);
                }
                demo_uart_puts(" lat_us=");
                demo_uart_put_u64(rstats.elapsed_us);
                demo_uart_puts(" gops=");
                demo_uart_put_fixed_x100(rstats.gops_x100);
                demo_uart_putc('\n');
            } else {
                litenpu_runner_destroy(runner);
                litenpu_close(dev);
                demo_uart_sync();
                for (;;) {
                }
            }
        } else {
            demo_uart_puts("[MODEL-SELFTEST] SKIP (no compatible golden vector)\n");
        }
    }
    demo_uart_sync();

    /* Phase 3: Continuous External FPGA Wishbone Component Service Loop ------------------------ */
#ifdef CSR_NPU_BRIDGE_BASE
#ifdef CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR
#  define DEMO_BM_BRIDGE_SLOTS 2u
#else
#  define DEMO_BM_BRIDGE_SLOTS 1u
#endif
    if (model_io_meta_ok &&
        n_in == 1u && n_out == 1u &&
        in_info.byte_size > 0u &&
        out_info.byte_size > 0u) {
        uint32_t                  batch_size         = npu_bridge_batch_size_read();
        uint32_t                  sample_in_bytes    = in_info.byte_size;
        uint32_t                  sample_out_bytes   = out_info.byte_size;
        uint32_t                  in_frame_stride;
        uint32_t                  out_frame_stride;
        uint32_t                  in_total_bytes;
        uint32_t                  out_total_bytes;
        uint32_t                  total_out_words;
        uint32_t                  in_alloc_bytes;
        uint32_t                  out_alloc_bytes;
        demo_bridge_batch_plan_t  bplan;
        litenpu_bo_t             *in_bo[DEMO_BM_BRIDGE_SLOTS];
        litenpu_bo_t             *out_bo[DEMO_BM_BRIDGE_SLOTS];
        bool                      zero_copy_coherent;
        uint32_t                  period_cyc;
        uint32_t                  clock_hz;
        uint32_t                  interval_s;
        uint32_t                  last_seq           = 0u;
        uint32_t                  batch_num          = 0u;
        uint32_t                  s;

        for (s = 0u; s < DEMO_BM_BRIDGE_SLOTS; ++s) {
            in_bo[s]  = NULL;
            out_bo[s] = NULL;
        }

        if (batch_size == 0u) {
            batch_size = 4u;
        }
        if (!demo_bridge_batch_plan_compute(batch_size, sample_in_bytes,
                                            sample_out_bytes, &bplan)) {
            demo_uart_puts("[WB-BRIDGE] FAIL invalid batch/sample limits batch=");
            demo_uart_put_u32(batch_size);
            demo_uart_puts(" in_bytes=");
            demo_uart_put_u32(sample_in_bytes);
            demo_uart_puts(" out_bytes=");
            demo_uart_put_u32(sample_out_bytes);
            demo_uart_putc('\n');
            demo_uart_sync();
            litenpu_runner_destroy(runner);
            litenpu_close(dev);
            for (;;) {
            }
        }
        in_frame_stride  = bplan.in_frame_stride;
        out_frame_stride = bplan.out_frame_stride;
        in_total_bytes   = bplan.in_total_bytes;
        out_total_bytes  = bplan.out_total_bytes;
        total_out_words  = bplan.total_out_words;
        in_alloc_bytes   = bplan.in_bo_bytes;
        out_alloc_bytes  = bplan.out_bo_bytes;

        rc = LITENPU_OK;
        for (s = 0u; s < DEMO_BM_BRIDGE_SLOTS && rc == LITENPU_OK; ++s) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_alloc_bytes, &in_bo[s]);
            if (rc == LITENPU_OK) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_alloc_bytes, &out_bo[s]);
            }
        }
        if (rc != LITENPU_OK) {
            demo_uart_puts("[WB-BRIDGE] FAIL BO alloc rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_putc('\n');
            demo_uart_sync();
            for (s = 0u; s < DEMO_BM_BRIDGE_SLOTS; ++s) {
                if (in_bo[s] != NULL) {
                    (void)litenpu_bo_free(dev, in_bo[s]);
                }
                if (out_bo[s] != NULL) {
                    (void)litenpu_bo_free(dev, out_bo[s]);
                }
            }
            litenpu_runner_destroy(runner);
            litenpu_close(dev);
            for (;;) {
            }
        }

        for (s = 0u; s < DEMO_BM_BRIDGE_SLOTS; ++s) {
            uint8_t *ob = (uint8_t *)litenpu_bo_host_ptr(out_bo[s]);
            for (i = 0u; i < out_alloc_bytes; ++i) {
                ob[i] = 0u;
            }
            (void)litenpu_bo_sync_range(dev, out_bo[s], 0ULL,
                                        (uint64_t)out_alloc_bytes,
                                        LITENPU_SYNC_TO_DEV);
        }

        /*
         * Zero-copy coherent policy (MF-25):
         * - Frame strides are padded to 64 B (`in_frame_stride`/`out_frame_stride`),
         *   so multi-sample batches use aligned frame boundaries regardless of logical
         *   sample byte sizes.
         * - L2-enabled SoCs (`CONFIG_L2_SIZE > 0`) are no longer blanket-forced staged.
         *   Coherence uses targeted `litenpu_bo_sync_range()` calls on the active
         *   batch input/output ranges around each batch boundary (backed by the
         *   range-aware bare-metal cache maintenance path), never whole-arena flushes.
         * - If the runner cannot bind IO BOs directly it transparently falls back to
         *   its staged workspace path; the boundary range syncs remain correct for both.
         */
        zero_copy_coherent = litenpu_runner_is_pure_hw_single_seg(runner) &&
                             !litenpu_io_requires_prepack(&in_info) &&
                             ((in_frame_stride & 63u) == 0u) &&
                             ((out_frame_stride & 63u) == 0u);

        /*
         * Reset feeder state cleanly in case firmware was reloaded over an active FPGA bitstream:
         * hold soft_reset=1, ready=0 until an in-flight Wishbone transaction finishes and the FSM
         * returns to IDLE (state 0) before deasserting reset or modifying CSRs/addresses.
         */
        npu_bridge_svc_ctrl_write(4u);
#ifdef CSR_NPU_BRIDGE_FEEDER_STATE_ADDR
        {
            uint32_t wait_idle = 0u;
            while (wait_idle < 1000000u && npu_bridge_feeder_state_read() != 0u) {
                __asm__ __volatile__("nop");
                ++wait_idle;
            }
        }
#endif
        npu_bridge_svc_ctrl_write(0u);
        npu_bridge_done_seq_write(0u);
        npu_bridge_doorbell_seq_write(0u);
        npu_bridge_in_buf_addr_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(in_bo[0]));
        npu_bridge_out_buf_addr_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(out_bo[0]));
#ifdef CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR
        npu_bridge_in_buf_addr1_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(in_bo[1]));
#endif
#ifdef CSR_NPU_BRIDGE_OUT_BUF_ADDR1_ADDR
        npu_bridge_out_buf_addr1_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(out_bo[1]));
#endif
        npu_bridge_doorbell_wb_addr_write((uint32_t)CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR);
        /*
         * The bridge has one frame-byte size field per direction (no separate stride CSR):
         * program the 64B-aligned frame stride so feeder write/read lengths and the RTL
         * rolling checksum cover every padded frame consistently (padding is zero-initialized).
         */
        npu_bridge_sample_in_bytes_write(in_frame_stride);
        npu_bridge_sample_out_bytes_write(out_frame_stride);
        npu_bridge_batch_size_write(batch_size);
#ifdef CSR_NPU_BRIDGE_EV_PENDING_ADDR
        {
            uint32_t pend = npu_bridge_ev_pending_read();
            if (pend != 0u) {
                npu_bridge_ev_pending_write(pend);
            }
        }
#endif
#ifdef CSR_NPU_BRIDGE_EV_ENABLE_ADDR
        npu_bridge_ev_enable_write(1u);
#endif

        period_cyc = npu_bridge_period_cycles_read();
#ifdef CONFIG_CLOCK_FREQUENCY
        clock_hz = (uint32_t)CONFIG_CLOCK_FREQUENCY;
#else
        clock_hz = 100000000u;
#endif
        interval_s = (clock_hz > 0u)
            ? (uint32_t)demo_udiv64((uint64_t)period_cyc + ((uint64_t)clock_hz / 2ULL),
                                    (uint64_t)clock_hz)
            : 5u;

        demo_uart_puts("[WB-BRIDGE] ready batch_size=");
        demo_uart_put_u32(batch_size);
        demo_uart_puts(" in_bytes=");
        demo_uart_put_u32(sample_in_bytes);
        demo_uart_puts(" out_bytes=");
        demo_uart_put_u32(sample_out_bytes);
        demo_uart_puts(" in_stride=");
        demo_uart_put_u32(in_frame_stride);
        demo_uart_puts(" out_stride=");
        demo_uart_put_u32(out_frame_stride);
        demo_uart_puts(" in_addr=");
        demo_uart_put_hex32((uint32_t)(uintptr_t)litenpu_bo_host_ptr(in_bo[0]));
        demo_uart_puts(" out_addr=");
        demo_uart_put_hex32((uint32_t)(uintptr_t)litenpu_bo_host_ptr(out_bo[0]));
        demo_uart_puts(" doorbell_wb=");
        demo_uart_put_hex32((uint32_t)CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR);
        demo_uart_puts(" period_cycles=");
        demo_uart_put_u32(period_cyc);
        demo_uart_puts(" pingpong=");
        demo_uart_put_u32((DEMO_BM_BRIDGE_SLOTS > 1u) ? 1u : 0u);
        demo_uart_puts(" zero_copy=");
        demo_uart_put_u32(zero_copy_coherent ? 1u : 0u);
        demo_uart_putc('\n');
        demo_uart_sync();

        /* Assert `ready` (bit 0) and `pingpong_en` (bit 3) when Slot 1 CSRs are present. */
#ifdef CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR
        npu_bridge_svc_ctrl_write(0x9u);
#else
        npu_bridge_svc_ctrl_write(1u);
#endif

        {
            const uint32_t max_batches = (uint32_t)DEMO_MAX_BATCHES;
            while (max_batches == 0u || batch_num < max_batches) {
                uint32_t               cur_seq;
                uint32_t               slot_idx;
                litenpu_bo_t          *active_in_bo;
                litenpu_bo_t          *active_out_bo;
                uint8_t               *out_base;
                litenpu_run_stats_t    batch_stats;
                litenpu_device_stats_t dstats;
                uint32_t               sw_crc;
                uint32_t               rtl_crc;
                uint32_t               rtl_lat;
                uint64_t               npu_mhz10;
                uint64_t               g_busy;
                uint64_t               duty_x10;

                /* 1) Wait for Wishbone Master doorbell from `FPGAImageBatchFeeder`. */
#if defined(CONFIG_CPU_HAS_INTERRUPT) && defined(NPU_BRIDGE_INTERRUPT) && defined(CSR_NPU_BRIDGE_EV_PENDING_ADDR)
                for (;;) {
                    irq_setie(0u);
                    cur_seq = npu_bridge_doorbell_seq_read();
                    if (cur_seq != last_seq) {
                        g_bridge_doorbell_irq_seen = 0u;
                        irq_setie(1u);
                        break;
                    }
                    if (g_bridge_doorbell_irq_seen != 0u) {
                        g_bridge_doorbell_irq_seen = 0u;
                        irq_setie(1u);
                        continue;
                    }
                    __asm__ __volatile__("wfi");
                    irq_setie(1u);
                }
#else
                do {
                    cur_seq = npu_bridge_doorbell_seq_read();
                } while (cur_seq == last_seq);
#endif

                slot_idx      = (DEMO_BM_BRIDGE_SLOTS > 1u) ? (((cur_seq & 1u) != 0u) ? 0u : 1u) : 0u;
                active_in_bo  = in_bo[slot_idx];
                active_out_bo = out_bo[slot_idx];
                out_base      = (uint8_t *)litenpu_bo_host_ptr(active_out_bo);

                for (i = 0u; i < (uint32_t)sizeof(batch_stats); ++i) {
                    ((uint8_t *)&batch_stats)[i] = 0u;
                }
                for (i = 0u; i < (uint32_t)sizeof(dstats); ++i) {
                    ((uint8_t *)&dstats)[i] = 0u;
                }
                litenpu_reset_sched_stats(dev);

                /* 2 & 3) Execute batch burst inference (zero-copy coherent IO vs staged arena). */
                if (zero_copy_coherent) {
                    /* Targeted frame-range cache maintenance before direct batch execution:
                     * invalidate stale CPU/L2 lines for feeder-written input and clean output
                     * lines (including zero-initialized padding) before hardware writes. */
                    rc = litenpu_bo_sync_range(dev, active_in_bo, 0ULL,
                                               (uint64_t)in_total_bytes,
                                               LITENPU_SYNC_FROM_DEV);
                    if (rc == LITENPU_OK) {
                        rc = litenpu_bo_sync_range(dev, active_out_bo, 0ULL,
                                                   (uint64_t)out_total_bytes,
                                                   LITENPU_SYNC_TO_DEV);
                    }
                    if (rc == LITENPU_OK) {
                        rc = litenpu_runner_run_batch_bo(
                            runner,
                            active_in_bo,
                            in_frame_stride,
                            active_out_bo,
                            out_frame_stride,
                            batch_size,
                            LITENPU_RUNNER_FLAG_DMA_COHERENT_IO,
                            &batch_stats);
                    }
                    if (rc != LITENPU_OK) {
                        demo_uart_puts("[WB-BATCH #");
                        demo_uart_put_u32(cur_seq);
                        demo_uart_puts("] FAIL run rc=");
                        demo_uart_put_i32((int32_t)rc);
                        demo_uart_putc('\n');
                        demo_uart_sync();
                        break;
                    }
                    /* Invalidate CPU D-cache/L2 for the exact output batch range AFTER timing
                     * ends so SW can compute RTL CRC check over padded frame strides. */
                    (void)litenpu_bo_sync_range(dev, active_out_bo, 0ULL,
                                                (uint64_t)out_total_bytes,
                                                LITENPU_SYNC_FROM_DEV);
                    if (out_total_bytes < total_out_words * 4u) {
                        for (i = out_total_bytes; i < total_out_words * 4u; ++i) {
                            out_base[i] = 0u;
                        }
                    }
                    sw_crc = demo_compute_wb_checksum(out_base, total_out_words);
                    /* Ensure fresh output words (direct HW writes or staged CPU fallback)
                     * are visible to the RTL Wishbone readback/checksum engine. */
                    (void)litenpu_bo_sync_range(dev, active_out_bo, 0ULL,
                                                (uint64_t)(total_out_words * 4u),
                                                LITENPU_SYNC_TO_DEV);
                } else {
                    /* Invalidate CPU D-cache/L2 for exact input batch range so CPU/runner
                     * sees fresh Wishbone-written DDR batch. */
                    (void)litenpu_bo_sync_range(dev, active_in_bo, 0ULL,
                                                (uint64_t)in_total_bytes,
                                                LITENPU_SYNC_FROM_DEV);

                    rc = litenpu_runner_run_batch_bo(
                        runner,
                        active_in_bo,
                        in_frame_stride,
                        active_out_bo,
                        out_frame_stride,
                        batch_size,
                        0u,
                        &batch_stats);
                    if (rc != LITENPU_OK) {
                        demo_uart_puts("[WB-BATCH #");
                        demo_uart_put_u32(cur_seq);
                        demo_uart_puts("] FAIL run rc=");
                        demo_uart_put_i32((int32_t)rc);
                        demo_uart_putc('\n');
                        demo_uart_sync();
                        break;
                    }

                    /* Zero-pad trailing `<4B` bytes and compute software's exact RTL rolling hash. */
                    for (i = out_total_bytes; i < total_out_words * 4u; ++i) {
                        out_base[i] = 0u;
                    }
                    sw_crc = demo_compute_wb_checksum(out_base, total_out_words);

                    /* 4) Flush exact output batch range so DDR2 has fresh output words for
                     * `FPGAImageBatchFeeder`. */
                    (void)litenpu_bo_sync_range(dev, active_out_bo, 0ULL,
                                                (uint64_t)(total_out_words * 4u),
                                                LITENPU_SYNC_TO_DEV);
                }

                /* 5) Acknowledge completion and wait for RTL Wishbone readback + checksum latch. */
                npu_bridge_done_seq_write(cur_seq);
                {
                    uint32_t wait_spins = 0u;
                    const uint32_t max_wait_spins = 50000000u;
                    while (npu_bridge_batches_completed_read() < cur_seq) {
                        if (++wait_spins >= max_wait_spins) {
                            break;
                        }
                    }
                    if (npu_bridge_batches_completed_read() < cur_seq) {
                        demo_uart_puts("[WB-BATCH #");
                        demo_uart_put_u32(cur_seq);
                        demo_uart_puts("] FAIL timeout waiting for batches_completed (got=");
                        demo_uart_put_u32(npu_bridge_batches_completed_read());
                        demo_uart_puts(")\n");
                        demo_uart_sync();
                        break;
                    }
                }

                rtl_crc = npu_bridge_last_result_checksum_read();
                rtl_lat = npu_bridge_last_batch_lat_cycles_read();

                (void)litenpu_get_device_stats(dev, &dstats);
                npu_mhz10 = (npu_clk_hz > 0ULL) ? demo_udiv64(npu_clk_hz, 100000ULL) : 0ULL;
                g_busy    = (batch_stats.hw_cycles > 0ULL && batch_stats.logical_ops > 0ULL && npu_mhz10 > 0ULL)
                    ? demo_udiv64(batch_stats.logical_ops * npu_mhz10, batch_stats.hw_cycles * 100ULL)
                    : 0ULL;
                duty_x10  = 0ULL;
                if (batch_stats.hw_cycles > 0ULL && batch_stats.elapsed_us > 0ULL && npu_clk_hz > 0ULL) {
                    uint64_t busy_us_x10 = demo_udiv64(batch_stats.hw_cycles * 10000000ULL, npu_clk_hz);
                    duty_x10 = demo_udiv64(busy_us_x10 * 100ULL, batch_stats.elapsed_us);
                }

                demo_uart_puts("[WB-BATCH #");
                demo_uart_put_u32(cur_seq);
                demo_uart_puts("] batch=");
                demo_uart_put_u32(batch_size);
                demo_uart_puts(" lat_us=");
                demo_uart_put_u64(batch_stats.elapsed_us);
                demo_uart_puts(" wb_lat_cyc=");
                demo_uart_put_u32(rtl_lat);
                demo_uart_puts(" gops=");
                demo_uart_put_fixed_x100(batch_stats.gops_x100);
                demo_uart_puts(" hw=");
                demo_uart_put_u32(batch_stats.hw_layers);
                demo_uart_puts(" cpu_fb=");
                demo_uart_put_u32(batch_stats.cpu_fallback_layers);
                demo_uart_puts(" sw_crc=");
                demo_uart_put_hex32(sw_crc);
                demo_uart_puts(" rtl_crc=");
                demo_uart_put_hex32(rtl_crc);
                demo_uart_puts(" wb_crc_match=");
                demo_uart_puts((rtl_crc == sw_crc) ? "PASS" : "FAIL");
                demo_uart_puts(" (next FPGA batch in ");
                demo_uart_put_u32(interval_s);
                demo_uart_puts("s)\n");

                demo_uart_puts("[NPU-PERF] batch=");
                demo_uart_put_u32(cur_seq);
                demo_uart_puts(" GOPS_wall=");
                demo_uart_put_fixed_x100(batch_stats.gops_x100);
                demo_uart_puts(" GOPS_busy=");
                demo_uart_put_fixed_x100((g_busy > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)g_busy);
                demo_uart_puts(" duty=");
                demo_uart_put_fixed_x10((duty_x10 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)duty_x10);
                demo_uart_puts("% qdepth=");
                demo_uart_put_u32(dstats.peak_qdepth);
                demo_uart_putc('\n');
                demo_uart_sync();

                last_seq   = cur_seq;
                batch_num += 1u;
            }
        }

        for (s = 0u; s < DEMO_BM_BRIDGE_SLOTS; ++s) {
            (void)litenpu_bo_free(dev, out_bo[s]);
            (void)litenpu_bo_free(dev, in_bo[s]);
        }
    } else {
        demo_uart_puts("[WB-BRIDGE] SKIP (requires valid 1-IO model; multi-IO uses self-test path) inputs=");
        demo_uart_put_u32(n_in);
        demo_uart_puts(" outputs=");
        demo_uart_put_u32(n_out);
        demo_uart_puts(" meta_ok=");
        demo_uart_put_u32(model_io_meta_ok ? 1u : 0u);
        demo_uart_putc('\n');
    }
#else
    demo_uart_puts("[WB-BRIDGE] No npu_bridge CSR detected; POST + model self-test complete.\n");
#endif

    demo_uart_sync();
    litenpu_runner_destroy(runner);
    litenpu_close(dev);

    for (;;) {
    }
    return 0;
}
