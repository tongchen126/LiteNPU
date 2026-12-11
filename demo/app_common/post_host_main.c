/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Portable C11 Linux CLI entrypoint for the BIOS-style Hardware Power-On
 * Self-Test (0-ULP verification + measured GOPS telemetry) via
 * `litenpu_demo_run_all()` against any device URI (`uio://0`, `pcie://0`,
 * `mock://`, etc.).
 */

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_demo_suite.h"
#include "litenpu_driver.h"
#include "litenpu_internal.h"
#include "litenpu_linux.h"

static void post_print_usage(const char *prog)
{
    printf(
        "Usage: %s [--uri <URI>] [--quiet] [-h|--help]\n"
        "\n"
        "Run the LiteNPU BIOS-style Hardware Power-On Self-Test (0-ULP + GOPS).\n"
        "\n"
        "Options:\n"
        "  --uri <URI>   Device URI (examples: uio://0, pcie://0, devmem://0x..., mock://)\n"
        "                (default: mock://)\n"
        "  --quiet       Suppress per-workload log lines (still prints final BIOS POST summary)\n"
        "  -h, --help    Show this help message and exit\n",
        (prog != NULL) ? prog : "demo_post");
}

static void post_log_cb(void *ctx, const char *msg)
{
    const bool *quiet = (const bool *)ctx;
    if (msg == NULL) {
        return;
    }
    if (quiet != NULL && *quiet && strncmp(msg, "[LITENPU-POST]", 14) != 0) {
        return;
    }
    printf("%s\n", msg);
    fflush(stdout);
}

static void post_register_all_linux_backends(void)
{
    (void)litenpu_register_backend("uio", litenpu_backend_linux_uio_ops());
    (void)litenpu_register_backend("linux_uio", litenpu_backend_linux_uio_ops());
    (void)litenpu_register_backend("devmem", litenpu_backend_linux_uio_ops());
    (void)litenpu_register_backend("pcie", litenpu_backend_pcie_ops());
    (void)litenpu_register_backend("pcie_linux", litenpu_backend_pcie_ops());
    (void)litenpu_register_backend("mock", litenpu_backend_mock_ops());
}

int main(int argc, char **argv)
{
    const char *uri = "mock://";
    bool quiet = false;
    int i;
    litenpu_device_cfg_t dev_cfg;
    litenpu_device_t *dev = NULL;
    litenpu_demo_summary_t summary;
    int rc;
    bool pass;
    uint32_t c;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            post_print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
            continue;
        }
        if (strcmp(argv[i], "--uri") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --uri requires a device URI argument.\n");
                return 1;
            }
            uri = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "--uri=", 6) == 0) {
            uri = argv[i] + 6;
            continue;
        }
        if (argv[i][0] != '-') {
            uri = argv[i];
            continue;
        }
        fprintf(stderr, "Error: unknown option '%s'. Use --help for usage.\n", argv[i]);
        return 1;
    }

    post_register_all_linux_backends();

    litenpu_device_cfg_init_default(&dev_cfg);
    (void)litenpu_linux_get_platform_hooks(&dev_cfg.platform_hooks);

    if (!quiet) {
        printf("[LITENPU-POST] opening device uri=%s\n", uri);
        fflush(stdout);
    }

    rc = litenpu_open_uri(uri, &dev_cfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr,
                "[LITENPU-POST] FAIL: litenpu_open_uri(\"%s\") returned rc=%d (%s)\n",
                uri, rc, litenpu_strerror(rc));
        return 1;
    }

    memset(&summary, 0, sizeof(summary));
    rc = litenpu_demo_run_all(dev, post_log_cb, &quiet, &summary);

    printf("[LITENPU-POST] PER_CORE_JOBS");
    for (c = 0u; c < summary.num_cores && c < 8u; ++c) {
        printf(" core%u=%" PRIu64, c, summary.per_core_completed[c]);
    }
    printf("\n");

    printf("[LITENPU-POST] TELEMETRY hw_passed=%u skipped=%u failed=%u checked_bytes=%" PRIu64
           " max_ulp=%u logical_ops=%" PRIu64 " padded_ops=%" PRIu64
           " hw_cyc=%" PRIu64 " stall_cyc=%" PRIu64 " stall=%u.%u%% elapsed_us=%" PRIu64
           " logical=%u.%02u_GOPS padded=%u.%02u_GOPS\n",
           summary.workloads_hw_passed,
           summary.workloads_skipped,
           summary.workloads_failed,
           summary.checked_bytes,
           summary.max_ulp_diff,
           summary.total_logical_ops,
           summary.total_padded_ops,
           summary.total_hw_cycles,
           summary.total_stall_cycles,
           summary.stall_pct_x10 / 10u,
           summary.stall_pct_x10 % 10u,
           summary.elapsed_us,
           summary.measured_gops_x100 / 100u,
           summary.measured_gops_x100 % 100u,
           summary.padded_gops_x100 / 100u,
           summary.padded_gops_x100 % 100u);

    litenpu_close(dev);
    dev = NULL;

    pass = (rc == LITENPU_OK &&
            summary.workloads_failed == 0u &&
            summary.max_ulp_diff == 0u &&
            summary.workloads_hw_passed > 0u);

    if (pass) {
        printf("[LITENPU-POST] RESULT: PASS (0-ULP)\n");
        return 0;
    }

    fprintf(stderr,
            "[LITENPU-POST] RESULT: FAIL (rc=%d failed=%u max_ulp=%u)\n",
            rc, summary.workloads_failed, summary.max_ulp_diff);
    return 1;
}
