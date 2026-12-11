/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Self-contained freestanding C99 bare-metal production demo entrypoint for
 * LiteNPU v4 (`demo_baremetal`). Zero `malloc`/`free`/`printf`:
 *   - Phase 1: BIOS-style Hardware POST (`litenpu_demo_run_all` 0-ULP + GOPS)
 *   - Phase 2: Load active model (`--onnx` payload in DDR or built-in default)
 *              and verify 1 golden inference (0-ULP)
 *   - Phase 3: Continuous external FPGA Wishbone component service loop via
 *              `soc.npu_bridge` (`CSR_NPU_BRIDGE_*`) with cache coherency &
 *              bit-exact RTL batch checksum verification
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

#ifndef DEMO_MAX_BATCHES
#define DEMO_MAX_BATCHES 0u /* 0 = continuous service loop forever */
#endif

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

static void demo_uart_log(void *ctx, const char *msg)
{
    (void)ctx;
    demo_uart_puts(msg);
    demo_uart_putc('\n');
    demo_uart_sync();
}

/* DDR BO Arena Placement Helper (Strictly Above `_ebss` & Optional ONNX Payload) --------------- */

static uintptr_t demo_align_up_ptr(uintptr_t val, uintptr_t align)
{
    return (val + (align - (uintptr_t)1u)) & ~(align - (uintptr_t)1u);
}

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
        const uintptr_t ram_end      = ram_base + ram_size;
        const uintptr_t ebss_aligned = demo_align_up_ptr((uintptr_t)_ebss, (uintptr_t)64u);
        uintptr_t       arena_start  = ram_base + DEMO_BM_FW_RESERVE_BYTES;

        if (ram_size >= DEMO_BM_LARGE_RAM_THRESH) {
            arena_start = ram_base + DEMO_BM_HIGH_ARENA_OFFSET;
        }
        if (ebss_aligned > arena_start) {
            arena_start = ebss_aligned;
        }

#ifdef DEMO_ONNX_PAYLOAD_ADDR
        {
            const uintptr_t p_addr = (uintptr_t)DEMO_ONNX_PAYLOAD_ADDR;
            if (p_addr >= ram_base && p_addr < ram_end) {
                const demo_onnx_payload_hdr_t *hdr =
                    (const demo_onnx_payload_hdr_t *)p_addr;
                if (hdr->magic == DEMO_ONNX_PAYLOAD_MAGIC && hdr->version == 1u) {
                    uintptr_t p_end = (uintptr_t)hdr->pkg_offset + (uintptr_t)hdr->pkg_bytes;
                    uintptr_t gi_end = (uintptr_t)hdr->golden_in_offset + (uintptr_t)hdr->golden_in_bytes;
                    uintptr_t go_end = (uintptr_t)hdr->golden_out_offset + (uintptr_t)hdr->golden_out_bytes;
                    uintptr_t span = p_end;
                    if (gi_end > span) {
                        span = gi_end;
                    }
                    if (go_end > span) {
                        span = go_end;
                    }
                    p_end = demo_align_up_ptr(p_addr + span, (uintptr_t)64u);
                    if (p_addr <= arena_start && p_end > arena_start) {
                        arena_start = p_end;
                    }
                }
            }
        }
#endif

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
    litenpu_demo_summary_t  summary;
    litenpu_runner_cfg_t    rcfg;
    litenpu_io_info_t       in_info          = {0};
    litenpu_io_info_t       out_info         = {0};
    const void             *pkg_ptr          = NULL;
    uint32_t                pkg_bytes        = 0u;
    const uint8_t          *golden_in_ptr    = NULL;
    uint32_t                golden_in_bytes  = 0u;
    const uint8_t          *golden_out_ptr   = NULL;
    uint32_t                golden_out_bytes = 0u;
    char                    model_name[32];
    uint32_t                num_layers = 0u;
    uint32_t                hw_layers  = 0u;
    uint32_t                cpu_layers = 0u;
    uint32_t                arena_bytes = 0u;
    int                     rc;
    uint32_t                c;
    uint32_t                i;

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

    /* Phase 1: BIOS-Style Hardware POST -------------------------------------------------------- */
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

    /* Phase 2: Load Active Model (User `--onnx` in DDR or Built-in Default) -------------------- */
    for (i = 0u; i < 32u; ++i) {
        model_name[i] = '\0';
    }

#ifdef DEMO_ONNX_PAYLOAD_ADDR
    {
        const uint8_t                 *pbase = (const uint8_t *)(uintptr_t)DEMO_ONNX_PAYLOAD_ADDR;
        const demo_onnx_payload_hdr_t *phdr  = (const demo_onnx_payload_hdr_t *)pbase;
        if (phdr->magic == DEMO_ONNX_PAYLOAD_MAGIC && phdr->version == 1u && phdr->pkg_bytes >= 64u) {
            pkg_ptr          = (const void *)(pbase + phdr->pkg_offset);
            pkg_bytes        = phdr->pkg_bytes;
            golden_in_ptr    = (phdr->golden_in_bytes > 0u) ? (pbase + phdr->golden_in_offset) : NULL;
            golden_in_bytes  = phdr->golden_in_bytes;
            golden_out_ptr   = (phdr->golden_out_bytes > 0u) ? (pbase + phdr->golden_out_offset) : NULL;
            golden_out_bytes = phdr->golden_out_bytes;
            for (i = 0u; i < 31u; ++i) {
                model_name[i] = phdr->model_name[i];
                if (phdr->model_name[i] == '\0') {
                    break;
                }
            }
            model_name[31] = '\0';
        }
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
    if (litenpu_runner_num_inputs(runner) > 0u) {
        rc = litenpu_runner_get_input_info(runner, 0u, &in_info);
        if (rc != LITENPU_OK) {
            demo_uart_puts("[MODEL-LOAD] WARN get_input_info rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_putc('\n');
        }
    }
    if (litenpu_runner_num_outputs(runner) > 0u) {
        rc = litenpu_runner_get_output_info(runner, 0u, &out_info);
        if (rc != LITENPU_OK) {
            demo_uart_puts("[MODEL-LOAD] WARN get_output_info rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_putc('\n');
        }
    }

    demo_uart_puts("[MODEL-LOAD] name=");
    demo_uart_puts(model_name);
    demo_uart_puts(" layers=");
    demo_uart_put_u32(num_layers);
    demo_uart_puts(" (hw=");
    demo_uart_put_u32(hw_layers);
    demo_uart_puts(" cpu_fallback=");
    demo_uart_put_u32(cpu_layers);
    demo_uart_puts(") in_bytes=");
    demo_uart_put_u32(in_info.byte_size);
    demo_uart_puts(" out_bytes=");
    demo_uart_put_u32(out_info.byte_size);
    demo_uart_putc('\n');
    demo_uart_sync();

    if (litenpu_runner_num_inputs(runner) == 1u &&
        litenpu_runner_num_outputs(runner) == 1u &&
        golden_in_ptr != NULL &&
        golden_out_ptr != NULL &&
        golden_in_bytes == in_info.byte_size &&
        golden_out_bytes == out_info.byte_size) {
        litenpu_bo_t       *test_out_bo = NULL;
        litenpu_run_stats_t rstats;

        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)golden_out_bytes, &test_out_bo);
        if (rc == LITENPU_OK && test_out_bo != NULL) {
            rc = litenpu_runner_run(
                runner,
                golden_in_ptr,
                (size_t)golden_in_bytes,
                litenpu_bo_host_ptr(test_out_bo),
                (size_t)golden_out_bytes,
                &rstats);
            if (rc == LITENPU_OK) {
                uint32_t ulp = demo_max_ulp_diff(
                    (const uint8_t *)litenpu_bo_host_ptr(test_out_bo),
                    golden_out_ptr,
                    golden_out_bytes,
                    out_info.dtype);
                if (ulp == 0u) {
                    demo_uart_puts("[MODEL-SELFTEST] PASS (0-ULP) lat_us=");
                    demo_uart_put_u64(rstats.elapsed_us);
                    demo_uart_puts(" gops=");
                    demo_uart_put_fixed_x100(rstats.gops_x100);
                    demo_uart_putc('\n');
                } else {
                    demo_uart_puts("[MODEL-SELFTEST] FAIL max_ulp=");
                    demo_uart_put_u32(ulp);
                    demo_uart_putc('\n');
                    (void)litenpu_bo_free(dev, test_out_bo);
                    litenpu_runner_destroy(runner);
                    litenpu_close(dev);
                    demo_uart_sync();
                    for (;;) {
                    }
                }
            } else {
                demo_uart_puts("[MODEL-SELFTEST] FAIL run rc=");
                demo_uart_put_i32((int32_t)rc);
                demo_uart_putc('\n');
            }
            (void)litenpu_bo_free(dev, test_out_bo);
        } else {
            demo_uart_puts("[MODEL-SELFTEST] FAIL BO alloc rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_puts(" bytes=");
            demo_uart_put_u32(golden_out_bytes);
            demo_uart_putc('\n');
        }
    } else {
        demo_uart_puts("[MODEL-SELFTEST] SKIP (no single-IO golden vector)\n");
    }
    demo_uart_sync();

    /* Phase 3: Continuous External FPGA Wishbone Component Service Loop ------------------------ */
#ifdef CSR_NPU_BRIDGE_BASE
    if (litenpu_runner_num_inputs(runner) == 1u &&
        litenpu_runner_num_outputs(runner) == 1u &&
        in_info.byte_size > 0u &&
        out_info.byte_size > 0u) {
        uint32_t      batch_size       = npu_bridge_batch_size_read();
        uint32_t      sample_in_bytes  = in_info.byte_size;
        uint32_t      sample_out_bytes = out_info.byte_size;
        uint32_t      in_total_bytes;
        uint32_t      out_total_bytes;
        uint32_t      total_out_words;
        uint32_t      in_alloc_bytes;
        uint32_t      out_alloc_bytes;
        litenpu_bo_t *in_bo            = NULL;
        litenpu_bo_t *out_bo           = NULL;
        uint32_t      period_cyc;
        uint32_t      clock_hz;
        uint32_t      interval_s;
        uint32_t      last_seq         = 0u;
        uint32_t      batch_num        = 0u;

        if (batch_size == 0u) {
            batch_size = 4u;
        }
        if (batch_size > 0xFFFFu ||
            sample_in_bytes > 0xFFFFFFu ||
            sample_out_bytes > 0xFFFFFFu ||
            batch_size > ((UINT32_MAX - 63u) / sample_in_bytes) ||
            batch_size > ((UINT32_MAX - 63u) / sample_out_bytes)) {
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
        in_total_bytes  = batch_size * sample_in_bytes;
        out_total_bytes = batch_size * sample_out_bytes;
        total_out_words = (out_total_bytes + 3u) >> 2;
        in_alloc_bytes  = (in_total_bytes + 63u) & ~63u;
        out_alloc_bytes = (out_total_bytes + 63u) & ~63u;
        if (in_alloc_bytes < 64u) {
            in_alloc_bytes = 64u;
        }
        if (out_alloc_bytes < 64u) {
            out_alloc_bytes = 64u;
        }

        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_alloc_bytes, &in_bo);
        if (rc == LITENPU_OK) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_alloc_bytes, &out_bo);
        }
        if (rc != LITENPU_OK || in_bo == NULL || out_bo == NULL) {
            demo_uart_puts("[WB-BRIDGE] FAIL BO alloc rc=");
            demo_uart_put_i32((int32_t)rc);
            demo_uart_putc('\n');
            demo_uart_sync();
            if (in_bo != NULL) {
                (void)litenpu_bo_free(dev, in_bo);
            }
            if (out_bo != NULL) {
                (void)litenpu_bo_free(dev, out_bo);
            }
            litenpu_runner_destroy(runner);
            litenpu_close(dev);
            for (;;) {
            }
        }

        {
            uint8_t *ob = (uint8_t *)litenpu_bo_host_ptr(out_bo);
            for (i = 0u; i < out_alloc_bytes; ++i) {
                ob[i] = 0u;
            }
            (void)litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_TO_DEV);
        }

        /* Reset feeder state cleanly in case firmware was reloaded over an active FPGA bitstream. */
        npu_bridge_svc_ctrl_write(4u);
        npu_bridge_svc_ctrl_write(0u);
        npu_bridge_done_seq_write(0u);
        npu_bridge_doorbell_seq_write(0u);
        npu_bridge_in_buf_addr_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(in_bo));
        npu_bridge_out_buf_addr_write((uint32_t)(uintptr_t)litenpu_bo_host_ptr(out_bo));
        npu_bridge_doorbell_wb_addr_write((uint32_t)CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR);
        npu_bridge_sample_in_bytes_write(sample_in_bytes);
        npu_bridge_sample_out_bytes_write(sample_out_bytes);
        npu_bridge_batch_size_write(batch_size);

        period_cyc = npu_bridge_period_cycles_read();
#ifdef CONFIG_CLOCK_FREQUENCY
        clock_hz = (uint32_t)CONFIG_CLOCK_FREQUENCY;
#else
        clock_hz = 100000000u;
#endif
        interval_s = (clock_hz > 0u) ? ((period_cyc + (clock_hz / 2u)) / clock_hz) : 5u;

        demo_uart_puts("[WB-BRIDGE] ready batch_size=");
        demo_uart_put_u32(batch_size);
        demo_uart_puts(" in_addr=");
        demo_uart_put_hex32((uint32_t)(uintptr_t)litenpu_bo_host_ptr(in_bo));
        demo_uart_puts(" out_addr=");
        demo_uart_put_hex32((uint32_t)(uintptr_t)litenpu_bo_host_ptr(out_bo));
        demo_uart_puts(" doorbell_wb=");
        demo_uart_put_hex32((uint32_t)CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR);
        demo_uart_puts(" period_cycles=");
        demo_uart_put_u32(period_cyc);
        demo_uart_putc('\n');
        demo_uart_sync();

        /* Assert `ready` (bit 0) so `FPGAImageBatchFeeder` begins sending batches over Wishbone. */
        npu_bridge_svc_ctrl_write(1u);

        {
            const uint32_t max_batches = (uint32_t)DEMO_MAX_BATCHES;
            while (max_batches == 0u || batch_num < max_batches) {
            uint32_t       cur_seq;
            const uint8_t *in_base  = (const uint8_t *)litenpu_bo_host_ptr(in_bo);
            uint8_t       *out_base = (uint8_t *)litenpu_bo_host_ptr(out_bo);
            uint64_t       sum_us   = 0ULL;
            uint64_t       sum_ops  = 0ULL;
            uint32_t       hw_ly    = 0u;
            uint32_t       fb_ly    = 0u;
            uint32_t       sw_crc;
            uint32_t       rtl_crc;
            uint32_t       rtl_lat;
            uint64_t       g100;
            uint32_t       f;

            /* 1) Wait for Wishbone Master doorbell from `FPGAImageBatchFeeder`. */
            do {
                cur_seq = npu_bridge_doorbell_seq_read();
            } while (cur_seq == last_seq);

            /* 2) Invalidate CPU D-Cache so CPU/runner sees the fresh Wishbone-written DDR batch. */
            (void)litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_FROM_DEV);

            /* 3) Execute all `batch_size` frames via `litenpu_runner_run`. */
            for (f = 0u; f < batch_size; ++f) {
                litenpu_run_stats_t fstats;
                rc = litenpu_runner_run(
                    runner,
                    in_base + ((size_t)f * (size_t)sample_in_bytes),
                    (size_t)sample_in_bytes,
                    out_base + ((size_t)f * (size_t)sample_out_bytes),
                    (size_t)sample_out_bytes,
                    &fstats);
                if (rc != LITENPU_OK) {
                    demo_uart_puts("[WB-BATCH #");
                    demo_uart_put_u32(cur_seq);
                    demo_uart_puts("] FAIL run rc=");
                    demo_uart_put_i32((int32_t)rc);
                    demo_uart_putc('\n');
                    demo_uart_sync();
                    break;
                }
                sum_us  += fstats.elapsed_us;
                sum_ops += fstats.logical_ops;
                hw_ly    = fstats.hw_layers;
                fb_ly    = fstats.cpu_fallback_layers;
            }

            /* Zero-pad trailing `<4B` bytes and compute software's exact RTL rolling hash. */
            for (i = out_total_bytes; i < total_out_words * 4u; ++i) {
                out_base[i] = 0u;
            }
            sw_crc = demo_compute_wb_checksum(out_base, total_out_words);

            /* 4) Flush CPU D-Cache so DDR2 has fresh output words for `FPGAImageBatchFeeder`. */
            (void)litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_TO_DEV);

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
            g100    = (sum_us > 0ULL && sum_ops > 0ULL)
                ? demo_udiv64(sum_ops, sum_us * 10ULL)
                : 0ULL;

            demo_uart_puts("[WB-BATCH #");
            demo_uart_put_u32(cur_seq);
            demo_uart_puts("] batch=");
            demo_uart_put_u32(batch_size);
            demo_uart_puts(" lat_us=");
            demo_uart_put_u64(sum_us);
            demo_uart_puts(" wb_lat_cyc=");
            demo_uart_put_u32(rtl_lat);
            demo_uart_puts(" gops=");
            demo_uart_put_fixed_x100((uint32_t)g100);
            demo_uart_puts(" hw=");
            demo_uart_put_u32(hw_ly);
            demo_uart_puts(" cpu_fb=");
            demo_uart_put_u32(fb_ly);
            demo_uart_puts(" sw_crc=");
            demo_uart_put_hex32(sw_crc);
            demo_uart_puts(" rtl_crc=");
            demo_uart_put_hex32(rtl_crc);
            demo_uart_puts(" wb_crc_match=");
            demo_uart_puts((rtl_crc == sw_crc) ? "PASS" : "FAIL");
            demo_uart_puts(" (next FPGA batch in ");
            demo_uart_put_u32(interval_s);
            demo_uart_puts("s)\n");
            demo_uart_sync();

            last_seq   = cur_seq;
            batch_num += 1u;
            }
        }

        (void)litenpu_bo_free(dev, out_bo);
        (void)litenpu_bo_free(dev, in_bo);
    } else {
        demo_uart_puts("[WB-BRIDGE] SKIP (requires 1-IO model)\n");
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
