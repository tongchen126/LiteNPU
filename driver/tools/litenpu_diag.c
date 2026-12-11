/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Portable Linux C11 hardware diagnostics, capability inspector, XADC sysfs
 * telemetry reader, and 64-bit DMA Buffer Object round-trip memory tester.
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"
#include "litenpu_scheduler.h"

/* CLI & Formatting Helpers --------------------------------------------------------------------- */

static void diag_print_usage(const char *prog)
{
    printf(
        "Usage: %s [--uri <URI>] [--memtest-kb <KB>] [--no-irq] [-h|--help]\n"
        "\n"
        "Inspect LiteNPU cluster/core capabilities, CSR snapshots, scheduler stats,\n"
        "optional XADC telemetry, and run a 64-bit Buffer Object sync round-trip test.\n"
        "\n"
        "Options:\n"
        "  --uri <URI>          Device URI (e.g. uio://, pcie://, devmem://0x..., mock://)\n"
        "                       If omitted, auto-probes: uio:// -> pcie:// -> mock://\n"
        "  --memtest-kb <KB>    BO sync round-trip test size in KiB (default: 64, 0=skip)\n"
        "  --no-irq             Disable interrupt-driven wait_irq on open\n"
        "  -h, --help           Show this help message and exit\n",
        (prog != NULL) ? prog : "litenpu_diag");
}

static bool diag_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long val;
    if (s == NULL || *s == '\0') {
        return false;
    }
    errno = 0;
    val = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    *out = (uint64_t)val;
    return true;
}

static void diag_print_features(uint32_t mask)
{
    static const struct {
        uint32_t    bit;
        const char *name;
    } k_feats[] = {
        { LITENPU_FEAT_POINTWISE,   "POINTWISE" },
        { LITENPU_FEAT_SPATIAL2D,   "SPATIAL2D" },
        { LITENPU_FEAT_TRANSFORMER, "TRANSFORMER" },
        { LITENPU_FEAT_LOWBIT,      "LOWBIT" }
    };
    size_t i;

    printf("0x%08X [CORE_BASE", mask);
    for (i = 0u; i < sizeof(k_feats) / sizeof(k_feats[0]); ++i) {
        if ((mask & k_feats[i].bit) != 0u) {
            printf(" %s", k_feats[i].name);
        }
    }
    printf("]");
}

static void diag_print_dtypes(uint32_t dtype_mask)
{
    static const struct {
        uint8_t     dt;
        const char *name;
    } k_dtypes[] = {
        { (uint8_t)LITENPU_DTYPE_INT8,  "INT8" },
        { (uint8_t)LITENPU_DTYPE_UINT8, "UINT8" },
        { (uint8_t)LITENPU_DTYPE_INT16, "INT16" },
        { (uint8_t)LITENPU_DTYPE_INT32, "INT32" },
        { (uint8_t)LITENPU_DTYPE_INT4,  "INT4" },
        { (uint8_t)LITENPU_DTYPE_UINT4, "UINT4" },
        { (uint8_t)LITENPU_DTYPE_FP16,  "FP16" },
        { (uint8_t)LITENPU_DTYPE_BF16,  "BF16" },
        { (uint8_t)LITENPU_DTYPE_FP32,  "FP32" }
    };
    size_t i;
    bool any = false;

    printf("0x%08X [", dtype_mask);
    for (i = 0u; i < sizeof(k_dtypes) / sizeof(k_dtypes[0]); ++i) {
        if ((dtype_mask & (1u << k_dtypes[i].dt)) != 0u) {
            printf("%s%s", any ? " " : "", k_dtypes[i].name);
            any = true;
        }
    }
    if (!any) {
        printf("NONE");
    }
    printf("]");
}

/* Optional Linux IIO XADC Telemetry ------------------------------------------------------------ */

static bool diag_read_sysfs_line(const char *path, char *buf, size_t cap)
{
    int fd;
    ssize_t n;

    if (cap == 0u) {
        return false;
    }
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    n = read(fd, buf, cap - 1u);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[(size_t)n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return true;
}

static bool diag_read_sysfs_f64(const char *path, double *out)
{
    char buf[64];
    char *end = NULL;
    double v;

    if (!diag_read_sysfs_line(path, buf, sizeof(buf))) {
        return false;
    }
    errno = 0;
    v = strtod(buf, &end);
    if (errno != 0 || end == buf || *end != '\0') {
        return false;
    }
    *out = v;
    return true;
}

static void diag_probe_xadc(void)
{
    static const char *const k_iio_root = "/sys/bus/iio/devices";
    DIR *d = opendir(k_iio_root);
    struct dirent *ent;
    bool found = false;

    if (d == NULL) {
        printf("[XADC] sysfs IIO directory unavailable (%s)\n", k_iio_root);
        return;
    }

    while ((ent = readdir(d)) != NULL) {
        char path[512];
        char name_buf[64];
        double raw = 0.0;
        double offset = 0.0;
        double scale = 0.0;
        double temp_c;
        bool has_offset;
        bool has_scale;

        if (strncmp(ent->d_name, "iio:device", 10) != 0) {
            continue;
        }
        if (snprintf(path, sizeof(path), "%s/%s/in_temp0_raw", k_iio_root, ent->d_name) >= (int)sizeof(path)) {
            continue;
        }
        if (!diag_read_sysfs_f64(path, &raw)) {
            continue;
        }

        found = true;
        name_buf[0] = '\0';
        if (snprintf(path, sizeof(path), "%s/%s/name", k_iio_root, ent->d_name) < (int)sizeof(path)) {
            (void)diag_read_sysfs_line(path, name_buf, sizeof(name_buf));
        }

        has_offset = (snprintf(path, sizeof(path), "%s/%s/in_temp0_offset", k_iio_root, ent->d_name) < (int)sizeof(path)) &&
                     diag_read_sysfs_f64(path, &offset);
        has_scale  = (snprintf(path, sizeof(path), "%s/%s/in_temp0_scale", k_iio_root, ent->d_name) < (int)sizeof(path)) &&
                     diag_read_sysfs_f64(path, &scale);

        if (has_offset && has_scale) {
            temp_c = ((raw + offset) * scale) / 1000.0;
        } else if (has_scale) {
            temp_c = (raw * scale) / 1000.0;
        } else {
            temp_c = (raw * 503.975 / 4096.0) - 273.15;
        }

        printf("[XADC] dev=%s(%s) die_temp=%.2f C (raw=%.0f)\n",
               ent->d_name,
               (name_buf[0] != '\0') ? name_buf : "iio",
               temp_c,
               raw);

        /* Print any available voltage rails (`in_voltage*_raw`). */
        {
            char dev_dir[320];
            DIR *vd;
            struct dirent *vent;
            if (snprintf(dev_dir, sizeof(dev_dir), "%s/%s", k_iio_root, ent->d_name) < (int)sizeof(dev_dir) &&
                (vd = opendir(dev_dir)) != NULL) {
                while ((vent = readdir(vd)) != NULL) {
                    size_t nlen = strlen(vent->d_name);
                    if (strncmp(vent->d_name, "in_voltage", 10) == 0 &&
                        nlen > 4u &&
                        strcmp(vent->d_name + (nlen - 4u), "_raw") == 0) {
                        char base_name[128];
                        char vpath[512];
                        char spath[512];
                        double vraw = 0.0;
                        double vscale = 0.0;
                        size_t blen = nlen - 4u;
                        if (blen >= sizeof(base_name)) {
                            continue;
                        }
                        memcpy(base_name, vent->d_name, blen);
                        base_name[blen] = '\0';
                        if (snprintf(vpath, sizeof(vpath), "%s/%s", dev_dir, vent->d_name) < (int)sizeof(vpath) &&
                            diag_read_sysfs_f64(vpath, &vraw)) {
                            if (snprintf(spath, sizeof(spath), "%s/%s_scale", dev_dir, base_name) < (int)sizeof(spath) &&
                                diag_read_sysfs_f64(spath, &vscale)) {
                                printf("[XADC]   %s = %.4f V (raw=%.0f scale=%.4f)\n",
                                       base_name, (vraw * vscale) / 1000.0, vraw, vscale);
                            } else {
                                printf("[XADC]   %s raw=%.0f\n", base_name, vraw);
                            }
                        }
                    }
                }
                closedir(vd);
            }
        }
    }

    closedir(d);
    if (!found) {
        printf("[XADC] not detected (no %s/iio:device*/in_temp0_raw)\n", k_iio_root);
    }
}

/* 64-Bit Buffer Object Allocation & Sync Round-Trip Test --------------------------------------- */

static int diag_run_memtest(
    litenpu_device_t          *dev,
    const litenpu_core_caps_t *caps,
    uint64_t                   memtest_kb)
{
    uint64_t size_bytes;
    litenpu_bo_t *bo = NULL;
    uint8_t *host = NULL;
    litenpu_dev_addr_t dev_addr;
    uint64_t i;
    int rc;

    if (memtest_kb == 0ULL) {
        printf("[MEMTEST] skipped (--memtest-kb 0)\n");
        return LITENPU_OK;
    }

    size_bytes = memtest_kb * 1024ULL;
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, size_bytes, &bo);
    if (rc != LITENPU_OK || bo == NULL) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_alloc(%" PRIu64 " B) rc=%d (%s)\n",
                size_bytes, rc, litenpu_strerror(rc));
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NO_MEM;
    }

    host     = (uint8_t *)litenpu_bo_host_ptr(bo);
    dev_addr = litenpu_bo_dev_addr(bo);
    if (host == NULL || dev_addr == LITENPU_DEV_ADDR_INVALID) {
        fprintf(stderr, "[MEMTEST] FAIL: invalid BO pointers (host=%p dev_addr=0x%" PRIx64 ")\n",
                (void *)host, dev_addr);
        (void)litenpu_bo_free(dev, bo);
        return LITENPU_ERR_IO;
    }

    for (i = 0ULL; i < size_bytes; ++i) {
        host[i] = (uint8_t)(((i * 131ULL) ^ (i >> 8) ^ 0xA5ULL) & 0xFFULL);
    }

    rc = litenpu_bo_sync(dev, bo, LITENPU_SYNC_TO_DEV);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_sync(TO_DEV) rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        (void)litenpu_bo_free(dev, bo);
        return rc;
    }

    /* On discrete VRAM, poison host staging buffer before C2H DMA to prove real round-trip. */
    if (caps->mem_is_device_local != 0u) {
        memset(host, 0x5A, (size_t)size_bytes);
    }

    rc = litenpu_bo_sync(dev, bo, LITENPU_SYNC_FROM_DEV);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_sync(FROM_DEV) rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        (void)litenpu_bo_free(dev, bo);
        return rc;
    }

    for (i = 0ULL; i < size_bytes; ++i) {
        uint8_t exp = (uint8_t)(((i * 131ULL) ^ (i >> 8) ^ 0xA5ULL) & 0xFFULL);
        if (host[i] != exp) {
            fprintf(stderr,
                    "[MEMTEST] FAIL: mismatch at offset=0x%" PRIx64 " got=0x%02X exp=0x%02X\n",
                    i, (unsigned)host[i], (unsigned)exp);
            (void)litenpu_bo_free(dev, bo);
            return LITENPU_ERR_IO;
        }
    }

    rc = litenpu_bo_free(dev, bo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_free rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        return rc;
    }

    printf("[MEMTEST] PASS: %" PRIu64 " KiB (%" PRIu64 " B) @ dev_addr=0x%016" PRIX64 " host=%p\n",
           memtest_kb, size_bytes, dev_addr, (void *)host);
    return LITENPU_OK;
}

/* Main Entrypoint ------------------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    static const char *const k_probe_uris[] = { "uio://", "pcie://", "mock://" };
    const char *uri = NULL;
    const char *opened_uri = NULL;
    uint64_t memtest_kb = 64ULL;
    bool enable_irqs = true;
    int i;
    int rc;
    litenpu_device_cfg_t cfg;
    litenpu_device_t *dev = NULL;
    uint32_t num_cores = 0u;
    litenpu_core_caps_t c0_caps;
    litenpu_sched_stats_t stats;
    uint32_t c;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            diag_print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--no-irq") == 0) {
            enable_irqs = false;
            continue;
        }
        if (strcmp(argv[i], "--uri") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --uri requires an argument.\n");
                return 1;
            }
            uri = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "--uri=", 6) == 0) {
            uri = argv[i] + 6;
            continue;
        }
        if (strcmp(argv[i], "--memtest-kb") == 0) {
            if (i + 1 >= argc || !diag_parse_u64(argv[i + 1], &memtest_kb)) {
                fprintf(stderr, "Error: --memtest-kb requires a valid integer argument.\n");
                return 1;
            }
            ++i;
            continue;
        }
        if (strncmp(argv[i], "--memtest-kb=", 13) == 0) {
            if (!diag_parse_u64(argv[i] + 13, &memtest_kb)) {
                fprintf(stderr, "Error: invalid --memtest-kb value.\n");
                return 1;
            }
            continue;
        }
        fprintf(stderr, "Error: unknown option '%s'. Use --help for usage.\n", argv[i]);
        return 1;
    }

    rc = litenpu_linux_init();
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[DIAG] FAIL: litenpu_linux_init() rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        return 1;
    }

    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = enable_irqs;
    (void)litenpu_linux_get_platform_hooks(&cfg.platform_hooks);

    if (uri != NULL) {
        rc = litenpu_open_uri(uri, &cfg, &dev);
        if (rc != LITENPU_OK || dev == NULL) {
            fprintf(stderr, "[DIAG] FAIL: litenpu_open_uri(\"%s\") rc=%d (%s)\n",
                    uri, rc, litenpu_strerror(rc));
            return 1;
        }
        opened_uri = uri;
    } else {
        size_t p;
        for (p = 0u; p < sizeof(k_probe_uris) / sizeof(k_probe_uris[0]); ++p) {
            rc = litenpu_open_uri(k_probe_uris[p], &cfg, &dev);
            if (rc == LITENPU_OK && dev != NULL) {
                opened_uri = k_probe_uris[p];
                break;
            }
        }
        if (dev == NULL) {
            fprintf(stderr, "[DIAG] FAIL: auto-probe failed for uio://, pcie://, mock://\n");
            return 1;
        }
    }

    num_cores = litenpu_get_num_cores(dev);
    memset(&c0_caps, 0, sizeof(c0_caps));
    rc = litenpu_get_core_caps(dev, 0u, &c0_caps);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[DIAG] FAIL: litenpu_get_core_caps(0) rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        litenpu_close(dev);
        return 1;
    }

    {
        uint64_t int8_macs = (uint64_t)c0_caps.simd_k * (uint64_t)c0_caps.lanes_n;
        uint64_t int8_ops  = (uint64_t)2u * int8_macs;
        uint64_t w4a8_macs = ((c0_caps.feature_mask & LITENPU_FEAT_LOWBIT) != 0u) ? ((uint64_t)2u * int8_macs) : (uint64_t)0u;

        printf("[DIAG] DEVICE: uri=%s irq=%s cores=%u abi=v%u\n",
               opened_uri,
               enable_irqs ? "enabled" : "disabled",
               num_cores,
               (unsigned)c0_caps.abi_version);
        printf("[DIAG] MEMORY: type=%s phys_addr_bits=%u dma_offset=0x%016" PRIX64
               " vram=%" PRIu64 " MiB (0x%016" PRIX64 " B)\n",
               (c0_caps.mem_is_device_local != 0u) ? "device-local-vram" : "shared-dram(zero-copy)",
               (unsigned)c0_caps.phys_addr_bits,
               c0_caps.dma_phys_offset,
               (uint64_t)(c0_caps.vram_bytes >> 20),
               c0_caps.vram_bytes);
        printf("[DIAG] DATAPATH: tile=%ux%ux%u pe=%ux%u int8_macs/cyc=%" PRIu64
               " int8_ops/cyc=%" PRIu64 " w4a8_macs/cyc=%" PRIu64
               " dma_bus=%ub (%uB/beat) onchip=%u KiB (%" PRIu64 " B)\n",
               (unsigned)c0_caps.tile_m,
               (unsigned)c0_caps.tile_n,
               (unsigned)c0_caps.tile_k,
               (unsigned)c0_caps.simd_k,
               (unsigned)c0_caps.lanes_n,
               int8_macs,
               int8_ops,
               w4a8_macs,
               (unsigned)c0_caps.dma_bytes * 8u,
               (unsigned)c0_caps.dma_bytes,
               c0_caps.onchip_kb,
               c0_caps.onchip_bytes);
        printf("[DIAG] FEATURES: ");
        diag_print_features(c0_caps.feature_mask);
        printf(" | DTYPES: ");
        diag_print_dtypes(c0_caps.dtype_mask);
        printf("\n");
    }

    for (c = 0u; c < num_cores; ++c) {
        litenpu_core_caps_t cc;
        litenpu_core_snapshot_t snap;
        char snap_str[512];
        uint32_t s;

        memset(&cc, 0, sizeof(cc));
        memset(&snap, 0, sizeof(snap));
        if (litenpu_get_core_caps(dev, c, &cc) != LITENPU_OK ||
            litenpu_diag_core_snapshot(dev, c, &snap) != LITENPU_OK) {
            fprintf(stderr, "[DIAG] FAIL: failed reading core %u state\n", c);
            litenpu_close(dev);
            return 1;
        }
        (void)litenpu_diag_format_snapshot(&snap, snap_str, sizeof(snap_str));
        printf("[DIAG] CORE[%u] CAPS: engines=%u fifo_depth=%u max_ring_order=%u onchip=%u KiB\n",
               c,
               (unsigned)cc.num_engines,
               (unsigned)cc.cmdq_fifo_depth,
               (unsigned)cc.max_ring_order,
               cc.onchip_kb);
        printf("[DIAG] CORE[%u] SNAP: %s\n", c, snap_str);
        printf("[DIAG] CORE[%u] BASE_REG[0..7]:", c);
        for (s = 0u; s < 8u; ++s) {
            printf(" [%u]=0x%016" PRIX64, s, snap.base_regs[s]);
        }
        printf("\n");
    }

    memset(&stats, 0, sizeof(stats));
    if (litenpu_get_sched_stats(dev, &stats) == LITENPU_OK) {
        printf("[DIAG] SCHED: cores=%u submitted=%" PRIu64 " completed=%" PRIu64
               " failed=%" PRIu64 " watchdog_resets=%u\n",
               stats.num_cores,
               stats.total_submitted_jobs,
               stats.total_completed_jobs,
               stats.total_failed_jobs,
               stats.total_watchdog_resets);
        for (c = 0u; c < stats.num_cores && c < LITENPU_MAX_CORES; ++c) {
            const litenpu_core_sched_stats_t *cs = &stats.cores[c];
            printf("[DIAG] SCHED-CORE[%u]: submitted=%" PRIu64 " completed=%" PRIu64
                   " failed=%" PRIu64 " descs=%" PRIu64 " irq_wakeups=%" PRIu64
                   " poll_checks=%" PRIu64 " in_flight=%u resets=%u"
                   " errs=(dma:%u,cfg:%u,tmo:%u)\n",
                   c,
                   cs->submitted_jobs,
                   cs->completed_jobs,
                   cs->failed_jobs,
                   cs->submitted_descs,
                   cs->irq_wakeups,
                   cs->poll_checks,
                   cs->in_flight_descs,
                   cs->watchdog_resets,
                   cs->dma_err_count,
                   cs->cfg_err_count,
                   cs->dma_timeout_count);
        }
    }

    diag_probe_xadc();

    rc = diag_run_memtest(dev, &c0_caps, memtest_kb);
    litenpu_close(dev);
    return (rc == LITENPU_OK) ? 0 : 1;
}
