/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Self-contained freestanding C99 bare-metal production demo entrypoint for
 * LiteNPU v4 (`demo_baremetal`). Zero `malloc`/`free`/`printf`: uses direct
 * LiteX `uart_write()` + `uart_sync()`, reserves the NPU DDR BO arena safely
 * above `_ebss`, opens `"baremetal://0"`, runs all capability-gated workloads
 * via `litenpu_demo_run_all()`, and emits 0-ULP verification telemetry.
 */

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

#include "litenpu_baremetal.h"
#include "litenpu_demo_suite.h"
#include "litenpu_driver.h"

/* Linker-Exported End of Static `.bss` in `main_ram` ------------------------------------------- */

extern char _ebss[];

/* Minimum 2 MiB Firmware Reservation & Arena Cap ----------------------------------------------- */

#define DEMO_BM_FW_RESERVE_BYTES  ((uintptr_t)0x00200000u)
#define DEMO_BM_MAX_ARENA_BYTES   ((uintptr_t)0x04000000u) /* Cap at 64 MiB for fast setup */

int main(void);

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
    if ((val >> 32) == 0u) {
        demo_uart_put_u32((uint32_t)val);
        return;
    }
    /* Fallback decimal formatter using binary long division (zero libgcc `__udivdi3`). */
    {
        char     buf[22];
        uint32_t n = 0u;
        uint64_t cur = val;

        while (cur != 0u) {
            uint64_t q   = 0u;
            uint32_t rem = 0u;
            int      bit;

            for (bit = 63; bit >= 0; --bit) {
                rem = (rem << 1) | (uint32_t)((cur >> (unsigned)bit) & 1u);
                if (rem >= 10u) {
                    rem -= 10u;
                    q |= ((uint64_t)1u << (unsigned)bit);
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

static void demo_uart_log(void *ctx, const char *msg)
{
    (void)ctx;
    demo_uart_puts(msg);
    demo_uart_putc('\n');
    demo_uart_sync();
}

/* DDR BO Arena Placement Helper (Strictly Above `_ebss`) --------------------------------------- */

static void demo_configure_ddr_arena(litenpu_baremetal_cfg_t *bm_cfg)
{
    uint32_t i;
    uint8_t *raw = (uint8_t *)bm_cfg;

    for (i = 0u; i < (uint32_t)sizeof(*bm_cfg); ++i) {
        raw[i] = 0u;
    }

#if defined(MAIN_RAM_BASE) && defined(MAIN_RAM_SIZE)
    {
        const uintptr_t ram_base = (uintptr_t)MAIN_RAM_BASE;
        const uintptr_t ram_size = (uintptr_t)MAIN_RAM_SIZE;
        const uintptr_t ram_end  = ram_base + ram_size;
        const uintptr_t ebss_aligned =
            (((uintptr_t)_ebss) + (uintptr_t)63u) & ~(uintptr_t)63u;
        uintptr_t arena_start = ram_base + DEMO_BM_FW_RESERVE_BYTES;

        if (ebss_aligned > arena_start) {
            arena_start = ebss_aligned;
        }
        if (arena_start < ram_end) {
            uintptr_t arena_len = (ram_end - arena_start) & ~(uintptr_t)63u;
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

/* Bare-Metal Entrypoint ------------------------------------------------------------------------ */

int main(void)
{
    litenpu_baremetal_cfg_t bm_cfg;
    litenpu_device_cfg_t    dev_cfg;
    litenpu_device_t       *dev = NULL;
    litenpu_demo_summary_t  summary;
    int                     rc;
    uint32_t                c;

#ifdef CONFIG_CPU_HAS_INTERRUPT
    irq_setmask(0u);
    irq_setie(1u);
#endif
#ifdef CSR_UART_BASE
    uart_init();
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

    litenpu_close(dev);
    dev = NULL;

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
    }
    demo_uart_sync();

    for (;;) {
    }
    return 0;
}
