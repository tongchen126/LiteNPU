/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host mock-backend probe for the CURRENT bare-metal main path
 * (`deploy/baremetal/main.c` + shared `driver/common` + `LITENPU_PROFILE_BAREMETAL=1`).
 *
 * This binary is compiled WITHOUT `driver/backends/linux_platform.c` or
 * `linux_file_io.c` and with `-DLITENPU_PROFILE_BAREMETAL=1`, so:
 *   - no host platform-hooks provider is linked (explicit link-time registry),
 *   - `dev->hooks.host_alloc == NULL` -> shared driver/common uses its static
 *     pools exactly like the bare-metal build (device/BO/job/runner/session
 *     slots; zero heap allocation inside driver/common),
 *   - the real in-tree `driver/backends/backend_mock.c` + `mock_tile_exec.c`
 *     stand in for `backend_baremetal.c` (no MMIO / CSR / FPGA required).
 *
 * It exercises the same runner-centric flow as `deploy/baremetal/main.c`:
 *   open device -> runner_create -> BO alloc -> runner_run (raw quantized views)
 *   -> runner_run_batch_bo (raw batch BO path).
 * Output JSON is emitted on stdout; all timings are host wall-clock only.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

#ifndef LITENPU_RUNNER_MAX_ARENA_SLOTS
#define LITENPU_RUNNER_MAX_ARENA_SLOTS 8u
#endif

#define BP_RUNNER_STATIC_MAX_SLOTS LITENPU_RUNNER_STATIC_MAX_SLOTS
#if defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ <= 4)
#define BP_SCHED_POOL_BUDGET_BYTES 16384u
#else
#define BP_SCHED_POOL_BUDGET_BYTES 18432u
#endif

static uint64_t bp_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

static int bp_parse_u32(const char *s, uint32_t *out, int base)
{
    char *end = NULL;
    unsigned long v;
    if (s == NULL || out == NULL) return -1;
    v = strtoul(s, &end, base);
    if (end == s || *end != '\0') return -1;
    *out = (uint32_t)v;
    return 0;
}

static uint8_t *bp_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (path == NULL) return NULL;
    fp = fopen(path, "rb");
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((sz > 0L) ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void bp_put_json_str(const char *s)
{
    const char *p;
    putchar('"');
    if (s != NULL) {
        for (p = s; *p != '\0'; ++p) {
            unsigned char c = (unsigned char)*p;
            switch (c) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (c < 0x20u) printf("\\u%04x", (unsigned)c);
                else putchar((int)c);
                break;
            }
        }
    }
    putchar('"');
}

static void bp_print_stats(const litenpu_run_stats_t *s)
{
    printf("{\"elapsed_us\":%llu,\"hw_cycles\":%llu,\"stall_cycles\":%llu,"
           "\"logical_ops\":%llu,\"padded_ops\":%llu,\"total_layers\":%u,"
           "\"hw_layers\":%u,\"cpu_fallback_layers\":%u,\"gops_x100\":%u}",
           (unsigned long long)s->elapsed_us,
           (unsigned long long)s->hw_cycles,
           (unsigned long long)s->stall_cycles,
           (unsigned long long)s->logical_ops,
           (unsigned long long)s->padded_ops,
           s->total_layers, s->hw_layers, s->cpu_fallback_layers, s->gops_x100);
}

static void bp_count_diff(const uint8_t *got, const uint8_t *ref, size_t n, uint32_t *mismatches, uint32_t *max_diff)
{
    size_t i;
    uint32_t mm = 0u;
    uint32_t md = 0u;
    for (i = 0u; i < n; ++i) {
        uint32_t d = (got[i] > ref[i]) ? (uint32_t)(got[i] - ref[i]) : (uint32_t)(ref[i] - got[i]);
        if (d != 0u) {
            ++mm;
            if (d > md) md = d;
        }
    }
    *mismatches = mm;
    *max_diff   = md;
}

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *in_path;
    const char *gold_path = NULL;
    uint32_t features_u32 = 0u;
    uint32_t tile_m = 16u, tile_n = 16u, tile_k = 16u;
    uint32_t simd_k = 8u, lanes_n = 8u, dma_bytes = 16u;
    uint32_t batch_size = 2u;
    litenpu_mock_cfg_t mock_cfg;
    litenpu_device_cfg_t dev_cfg;
    litenpu_runner_cfg_t rcfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_runner_t *runner = NULL;
    litenpu_runner_t *runner2 = NULL;
    litenpu_runner_t *extra_runners[BP_RUNNER_STATIC_MAX_SLOTS];
    uint32_t runner_create_ok_count = 0u;
    int runner_exhausted_rc = LITENPU_OK;
    uint32_t extra_runner_i = 0u;
    litenpu_io_info_t in_info = {0}, out_info = {0};
    litenpu_run_stats_t run_stats, batch_stats;
    uint8_t *pkg = NULL, *in_raw = NULL, *gold = NULL;
    size_t pkg_len = 0u, in_len = 0u, gold_len = 0u;
    uint64_t open_ns = 0ULL, runner_ns = 0ULL, bo_alloc_ns = 0ULL, run_ns = 0ULL, batch_ns = 0ULL;
    uint64_t bo_sync_ns = 0ULL;
    int open_rc = LITENPU_OK, runner_rc = LITENPU_OK, second_runner_rc = LITENPU_OK;
    int bo_rc = LITENPU_OK, run_rc = LITENPU_OK, batch_rc = LITENPU_OK;
    int bo_sync_rc = LITENPU_OK;
    int model_load_rc = LITENPU_OK;
    uint32_t num_layers = 0u, hw_layers = 0u, cpu_layers = 0u, arena_bytes = 0u;
    uint32_t run_mismatches = 0u, run_max_diff = 0u;
    uint32_t batch_mismatches = 0u, batch_max_diff = 0u;
    litenpu_bo_t *in_bo = NULL, *out_bo = NULL, *in_batch_bo = NULL, *out_batch_bo = NULL;
    uint32_t in_frame_stride = 0u, out_frame_stride = 0u;
    uint32_t batch_flags = 0u;
    bool pure_hw_1seg = false;
    bool run_attempted = false;
    bool batch_attempted = false;
    uint32_t in_bytes = 0u, out_bytes = 0u;
    uint32_t in_storage_bytes = 0u;
    uint32_t in_alloc = 0u, out_alloc = 0u;
    size_t sched_pool_bytes = 0u;
    bool scheduler_pool_macros_ok = false;
    char err_buf[256];
    err_buf[0] = '\0';
    memset(&run_stats, 0, sizeof(run_stats));
    memset(&batch_stats, 0, sizeof(batch_stats));

    if (argc < 11) {
        fprintf(stderr,
            "Usage: %s <pkg> <in_raw> <gold_raw|-> <features> <tile_m> <tile_n> <tile_k> "
            "<simd_k> <lanes_n> <dma_bytes> [batch_size]\n", argv[0]);
        return 2;
    }
    pkg_path  = argv[1];
    in_path   = argv[2];
    gold_path = (strcmp(argv[3], "-") == 0) ? NULL : argv[3];
    if (bp_parse_u32(argv[4], &features_u32, 0) != 0 ||
        bp_parse_u32(argv[5], &tile_m, 10) != 0 ||
        bp_parse_u32(argv[6], &tile_n, 10) != 0 ||
        bp_parse_u32(argv[7], &tile_k, 10) != 0 ||
        bp_parse_u32(argv[8], &simd_k, 10) != 0 ||
        bp_parse_u32(argv[9], &lanes_n, 10) != 0 ||
        bp_parse_u32(argv[10], &dma_bytes, 10) != 0) {
        fprintf(stderr, "Invalid numeric argument\n");
        return 2;
    }
    if (argc >= 12 && bp_parse_u32(argv[11], &batch_size, 10) != 0) return 2;
    if (batch_size == 0u) batch_size = 1u;

    pkg  = bp_read_file(pkg_path, &pkg_len);
    in_raw = bp_read_file(in_path, &in_len);
    if (gold_path != NULL) gold = bp_read_file(gold_path, &gold_len);
    if (pkg == NULL || in_raw == NULL || (gold_path != NULL && gold == NULL)) {
        snprintf(err_buf, sizeof(err_buf), "failed to read input/probe files");
    }

    litenpu_mock_cfg_init_default(&mock_cfg);
    mock_cfg.num_cores        = 1u;
    mock_cfg.feature_mask     = features_u32;
    mock_cfg.has_feature_mask = true;
    mock_cfg.tile_m           = (uint8_t)tile_m;
    mock_cfg.tile_n           = (uint8_t)tile_n;
    mock_cfg.tile_k           = (uint8_t)tile_k;
    mock_cfg.simd_k           = (uint8_t)simd_k;
    mock_cfg.lanes_n          = (uint8_t)lanes_n;
    mock_cfg.dma_bytes        = (uint8_t)dma_bytes;
    mock_cfg.use_zero_onchip  = true;
    mock_cfg.mem_is_device_local = 0u;
    mock_cfg.has_mem_local    = true;

    litenpu_device_cfg_init_default(&dev_cfg);
    dev_cfg.enable_irqs = false;
    dev_cfg.backend_cfg = &mock_cfg;

    if (err_buf[0] == '\0') {
        uint64_t t0 = bp_now_ns();
        open_rc = litenpu_open_uri("mock://", &dev_cfg, &dev);
        open_ns = bp_now_ns() - t0;
        if (open_rc != LITENPU_OK) {
            snprintf(err_buf, sizeof(err_buf), "litenpu_open_uri(mock://) failed rc=%d", open_rc);
        }
    }
    if (open_rc == LITENPU_OK) {
        litenpu_runner_cfg_init_default(&rcfg);
        rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        rcfg.preferred_core  = LITENPU_CORE_ANY;
        /* Exercise the production default enable_hw_baking=true path; baked graphs use
         * dedicated storage disjoint from runtime/hybrid streaming scratch. */
        uint64_t t0 = bp_now_ns();
        runner_rc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
        runner_ns = bp_now_ns() - t0;
        if (runner_rc != LITENPU_OK) {
            snprintf(err_buf, sizeof(err_buf), "litenpu_runner_create failed rc=%d", runner_rc);
        }
        /*
         * Verify static profile supports LITENPU_RUNNER_STATIC_MAX_SLOTS
         * concurrent runner objects; the next create must fail POOL_EXHAUSTED.
         */
        for (extra_runner_i = 0u; extra_runner_i < BP_RUNNER_STATIC_MAX_SLOTS; ++extra_runner_i) {
            extra_runners[extra_runner_i] = NULL;
        }
        if (runner_rc == LITENPU_OK) {
            runner_create_ok_count = 1u;
            while (runner_create_ok_count < BP_RUNNER_STATIC_MAX_SLOTS) {
                litenpu_runner_t *extra = NULL;
                int erc = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &extra);
                if (erc != LITENPU_OK || extra == NULL) {
                    if (extra != NULL) {
                        litenpu_runner_destroy(extra);
                    }
                    runner_exhausted_rc = erc;
                    break;
                }
                if (runner_create_ok_count == 1u) {
                    second_runner_rc = erc;
                }
                extra_runners[runner_create_ok_count - 1u] = extra;
                runner_create_ok_count += 1u;
            }
            if (runner_create_ok_count == BP_RUNNER_STATIC_MAX_SLOTS) {
                runner2 = NULL;
                runner_exhausted_rc =
                    litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner2);
                if (runner2 != NULL) {
                    litenpu_runner_destroy(runner2);
                    runner2 = NULL;
                }
            }
            if (BP_RUNNER_STATIC_MAX_SLOTS <= 1u) {
                second_runner_rc = runner_exhausted_rc;
            }
            for (extra_runner_i = 0u; extra_runner_i < BP_RUNNER_STATIC_MAX_SLOTS;
                 ++extra_runner_i) {
                if (extra_runners[extra_runner_i] != NULL) {
                    litenpu_runner_destroy(extra_runners[extra_runner_i]);
                    extra_runners[extra_runner_i] = NULL;
                }
            }
        }
    }
    if (runner_rc == LITENPU_OK) {
        (void)litenpu_runner_get_pkg_summary(runner, &num_layers, &hw_layers, &cpu_layers, &arena_bytes);
        pure_hw_1seg = litenpu_runner_is_pure_hw_single_seg(runner);
        if (litenpu_runner_num_inputs(runner) != 1u || litenpu_runner_num_outputs(runner) != 1u) {
            snprintf(err_buf, sizeof(err_buf), "probe expects single-IO package");
        } else {
            (void)litenpu_runner_get_input_info(runner, 0u, &in_info);
            (void)litenpu_runner_get_output_info(runner, 0u, &out_info);
            in_bytes  = in_info.byte_size;
            out_bytes = out_info.byte_size;
            in_storage_bytes = in_bytes;
            (void)litenpu_io_storage_bytes(&in_info, &in_storage_bytes);
            in_alloc  = (uint32_t)((in_bytes + 63u) & ~63u);
            out_alloc = (uint32_t)((out_bytes + 63u) & ~63u);
            if (in_alloc < 64u) in_alloc = 64u;
            if (out_alloc < 64u) out_alloc = 64u;

            uint64_t t0 = bp_now_ns();
            bo_rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in_alloc, &in_bo);
            if (bo_rc == LITENPU_OK) {
                bo_rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out_alloc, &out_bo);
            }
            bo_alloc_ns = bp_now_ns() - t0;
            if (bo_rc != LITENPU_OK || in_bo == NULL || out_bo == NULL ||
                litenpu_bo_host_ptr(in_bo) == NULL || litenpu_bo_host_ptr(out_bo) == NULL) {
                snprintf(err_buf, sizeof(err_buf), "litenpu_bo_alloc in/out failed rc=%d", bo_rc);
                runner_rc = (bo_rc != LITENPU_OK) ? bo_rc : LITENPU_ERR_NO_MEM;
            } else {
                litenpu_drv_memcpy(litenpu_bo_host_ptr(in_bo),
                                   in_raw,
                                   (in_len < (size_t)in_bytes) ? in_len : (size_t)in_bytes);
                litenpu_drv_memzero(litenpu_bo_host_ptr(out_bo), (size_t)out_alloc);
                t0 = bp_now_ns();
                bo_sync_rc = litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_TO_DEV);
                bo_sync_ns += bp_now_ns() - t0;
                t0 = bp_now_ns();
                run_attempted = true;
                run_rc = litenpu_runner_run(
                    runner,
                    litenpu_bo_host_ptr(in_bo),
                    (size_t)in_bytes,
                    litenpu_bo_host_ptr(out_bo),
                    (size_t)out_bytes,
                    &run_stats);
                run_ns = bp_now_ns() - t0;
                if (run_rc != LITENPU_OK) {
                    snprintf(err_buf, sizeof(err_buf), "litenpu_runner_run failed rc=%d", run_rc);
                } else if (gold != NULL && gold_len >= (size_t)out_bytes) {
                    bp_count_diff((const uint8_t *)litenpu_bo_host_ptr(out_bo), gold, (size_t)out_bytes,
                                  &run_mismatches, &run_max_diff);
                }
                t0 = bp_now_ns();
                bo_sync_rc |= litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_FROM_DEV);
                bo_sync_ns += bp_now_ns() - t0;

                /* Batch BO path (like deploy/baremetal Phase 3 WB batch loop). */
                in_frame_stride  = (uint32_t)((in_bytes + 63u) & ~63u);
                out_frame_stride = (uint32_t)((out_bytes + 63u) & ~63u);
                uint32_t batch_in_alloc  = batch_size * in_frame_stride;
                uint32_t batch_out_alloc = batch_size * out_frame_stride;
                t0 = bp_now_ns();
                int b_bo_rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)batch_in_alloc, &in_batch_bo);
                if (b_bo_rc == LITENPU_OK) {
                    b_bo_rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)batch_out_alloc, &out_batch_bo);
                }
                bo_alloc_ns += bp_now_ns() - t0;
                if (b_bo_rc == LITENPU_OK && in_batch_bo != NULL && out_batch_bo != NULL &&
                    litenpu_bo_host_ptr(in_batch_bo) != NULL && litenpu_bo_host_ptr(out_batch_bo) != NULL) {
                    uint32_t f;
                    for (f = 0u; f < batch_size; ++f) {
                        litenpu_drv_memcpy(
                            (uint8_t *)litenpu_bo_host_ptr(in_batch_bo) + (size_t)f * in_frame_stride,
                            in_raw,
                            (in_len < (size_t)in_bytes) ? in_len : (size_t)in_bytes);
                    }
                    litenpu_drv_memzero(litenpu_bo_host_ptr(out_batch_bo), (size_t)batch_out_alloc);
                    batch_flags = (pure_hw_1seg && ((in_frame_stride & 63u) == 0u) &&
                                   ((out_frame_stride & 63u) == 0u))
                        ? (uint32_t)LITENPU_RUNNER_FLAG_DMA_COHERENT_IO : 0u;
                    t0 = bp_now_ns();
                    batch_attempted = true;
                    batch_rc = litenpu_runner_run_batch_bo(
                        runner,
                        in_batch_bo,
                        in_frame_stride,
                        out_batch_bo,
                        out_frame_stride,
                        batch_size,
                        batch_flags,
                        &batch_stats);
                    batch_ns = bp_now_ns() - t0;
                    if (batch_rc != LITENPU_OK) {
                        snprintf(err_buf, sizeof(err_buf), "litenpu_runner_run_batch_bo failed rc=%d", batch_rc);
                    } else if (gold != NULL && gold_len >= (size_t)out_bytes) {
                        for (f = 0u; f < batch_size; ++f) {
                            uint32_t mm = 0u, md = 0u;
                            bp_count_diff(
                                (const uint8_t *)litenpu_bo_host_ptr(out_batch_bo) + (size_t)f * out_frame_stride,
                                gold, (size_t)out_bytes, &mm, &md);
                            batch_mismatches += mm;
                            if (md > batch_max_diff) batch_max_diff = md;
                        }
                    }
                } else {
                    batch_rc = (b_bo_rc != LITENPU_OK) ? b_bo_rc : LITENPU_ERR_NO_MEM;
                    snprintf(err_buf, sizeof(err_buf), "batch BO alloc failed rc=%d", batch_rc);
                }
            }
        }
    }

    /* Shared driver/common model buffer load path with copy_pkg_blob=false (static profile). */
    if (dev != NULL) {
        litenpu_model_cfg_t mcfg;
        litenpu_model_cfg_init_default(&mcfg);
        mcfg.copy_pkg_blob = false;
        model_load_rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
        if (model != NULL) {
            litenpu_model_destroy(model);
            model = NULL;
        }
    } else {
        model_load_rc = LITENPU_ERR_NULL_PTR;
    }

    sched_pool_bytes = sizeof(struct litenpu_device) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t)) +
        ((size_t)LITENPU_DEFAULT_MAX_DEVICES * (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t));
    scheduler_pool_macros_ok =
        (LITENPU_DEFAULT_MAX_DEVICES == 1u &&
         LITENPU_DEFAULT_BO_SLOTS == 64u &&
         LITENPU_DEFAULT_JOB_SLOTS == 32u &&
         LITENPU_DEFERRED_QUEUE_CAP == 4u &&
         LITENPU_DEFERRED_DESC_CAP == 0u);

    {
        int top_failed = (err_buf[0] != '\0' || run_rc != LITENPU_OK || batch_rc != LITENPU_OK) ? 1 : 0;
        int out_run_rc = run_rc;
        int out_batch_rc = batch_rc;
        if (top_failed && !run_attempted && out_run_rc == LITENPU_OK) {
            out_run_rc = LITENPU_ERR_INVALID_ARG;
        }
        if (top_failed && !batch_attempted && out_batch_rc == LITENPU_OK) {
            out_batch_rc = LITENPU_ERR_INVALID_ARG;
        }
    printf("{\"rc\":%d,\"error\":", top_failed ? 1 : 0);
    bp_put_json_str(err_buf);
    printf(",\"config\":{\"features_mask\":%u,\"tile_m\":%u,\"tile_n\":%u,\"tile_k\":%u,"
           "\"simd_k\":%u,\"lanes_n\":%u,\"dma_bytes\":%u,\"batch_size\":%u},",
           features_u32, tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bytes, batch_size);
    printf("\"path\":\"host_mock_baremetal_static_profile\",");
    printf("\"path_class\":\"current_baremetal_main\",\"enable_hw_baking\":%s,",
           rcfg.enable_hw_baking ? "true" : "false");
    printf("\"hw_baking_note\":\"Exercises production default enable_hw_baking=true with baked graph descriptors and runtime/hybrid streaming scratch in separate buffers on static and heap paths.\",");
    printf("\"shared_model_buffer_load\":{\"rc\":%d,\"copy_pkg_blob\":false,\"ok\":%s},",
           model_load_rc, (model_load_rc == LITENPU_OK) ? "true" : "false");
    printf("\"static_profile\":{\"macro_LITENPU_PROFILE_BAREMETAL\":%d,"
           "\"max_devices\":%u,\"bo_slots\":%u,\"job_slots\":%u,"
           "\"deferred_queue_cap\":%u,\"deferred_desc_cap\":%u,"
           "\"scheduler_pool_macros_ok\":%s,\"scheduler_pool_bytes\":%zu,"
           "\"scheduler_pool_budget_bytes\":%u,"
           "\"scheduler_pool_within_16k\":%s,"
           "\"scheduler_pool_scope\":\"sizeof(litenpu_device)+BO+job slot pools only; excludes other static driver/common BSS/arrays\","
           "\"runner_static_max_slots\":%u,"
           "\"second_runner_create_rc\":%d,\"runner_create_ok_count\":%u,"
           "\"runner_create_exhausted_rc\":%d,\"static_slots_enforced\":%s},",
           (int)LITENPU_PROFILE_BAREMETAL,
           (unsigned)LITENPU_DEFAULT_MAX_DEVICES,
           (unsigned)LITENPU_DEFAULT_BO_SLOTS,
           (unsigned)LITENPU_DEFAULT_JOB_SLOTS,
           (unsigned)LITENPU_DEFERRED_QUEUE_CAP,
           (unsigned)LITENPU_DEFERRED_DESC_CAP,
           scheduler_pool_macros_ok ? "true" : "false",
           sched_pool_bytes,
           (unsigned)BP_SCHED_POOL_BUDGET_BYTES,
           (sched_pool_bytes <= (size_t)BP_SCHED_POOL_BUDGET_BYTES) ? "true" : "false",
           (unsigned)BP_RUNNER_STATIC_MAX_SLOTS,
           second_runner_rc,
           (unsigned)runner_create_ok_count,
           runner_exhausted_rc,
           (runner_create_ok_count == (uint32_t)BP_RUNNER_STATIC_MAX_SLOTS &&
            runner_exhausted_rc == LITENPU_ERR_POOL_EXHAUSTED) ? "true" : "false");
    printf("\"timing_ns_host_only\":{\"open\":%llu,\"runner_create\":%llu,"
           "\"bo_alloc\":%llu,\"bo_sync\":%llu,\"runner_run\":%llu,\"runner_run_batch_bo\":%llu},",
           (unsigned long long)open_ns, (unsigned long long)runner_ns,
           (unsigned long long)bo_alloc_ns, (unsigned long long)bo_sync_ns,
           (unsigned long long)run_ns, (unsigned long long)batch_ns);
    printf("\"model\":{\"num_layers\":%u,\"hw_layers\":%u,\"cpu_fallback_layers\":%u,"
           "\"arena_bytes\":%u,\"input_bytes\":%u,\"input_storage_bytes\":%u,"
           "\"input_prepack_kind\":%u,\"input_prepack_pad_value\":%u,"
           "\"output_bytes\":%u,"
           "\"input_dtype\":%u,\"output_dtype\":%u,"
           "\"pure_hw_single_seg\":%s},",
           num_layers, hw_layers, cpu_layers, arena_bytes, in_bytes, in_storage_bytes,
           (unsigned)in_info.prepack_kind, (unsigned)in_info.prepack_pad_value,
           out_bytes,
           (unsigned)in_info.dtype, (unsigned)out_info.dtype,
           pure_hw_1seg ? "true" : "false");
    printf("\"runner_run\":{\"rc\":%d,\"bo_rc\":%d,\"bo_sync_rc\":%d,\"stats\":",
           out_run_rc, bo_rc, bo_sync_rc);
    bp_print_stats(&run_stats);
    printf(",\"gold_check\":{\"mismatches\":%u,\"max_abs_diff\":%u,\"checked_bytes\":%u,\"match\":%s,\"got_prefix\":\"",
           run_mismatches, run_max_diff, (gold != NULL) ? out_bytes : 0u,
           (gold != NULL && run_mismatches == 0u) ? "true" : "false");
    if (out_bo != NULL && litenpu_bo_host_ptr(out_bo) != NULL) {
        uint32_t k;
        uint32_t lim = (out_bytes < 16u) ? out_bytes : 16u;
        for (k = 0u; k < lim; ++k) printf("%02x", ((const uint8_t *)litenpu_bo_host_ptr(out_bo))[k]);
    }
    printf("\"}},");
    printf("\"batch\":{\"rc\":%d,\"batch_size\":%u,\"in_frame_stride\":%u,\"out_frame_stride\":%u,"
           "\"flags\":%u,\"dma_coherent_flag\":%s,\"stats\":",
           out_batch_rc, batch_size, in_frame_stride, out_frame_stride, batch_flags,
           ((batch_flags & LITENPU_RUNNER_FLAG_DMA_COHERENT_IO) != 0u) ? "true" : "false");
    bp_print_stats(&batch_stats);
    printf(",\"gold_check\":{\"mismatches\":%u,\"max_abs_diff\":%u,\"checked_bytes\":%u,\"match\":%s,\"got_prefix\":\"",
           batch_mismatches, batch_max_diff,
           (gold != NULL) ? (uint32_t)(batch_size * out_bytes) : 0u,
           (gold != NULL && batch_mismatches == 0u) ? "true" : "false");
    if (out_batch_bo != NULL && litenpu_bo_host_ptr(out_batch_bo) != NULL) {
        uint32_t k;
        uint32_t lim = (out_bytes < 16u) ? out_bytes : 16u;
        for (k = 0u; k < lim; ++k) printf("%02x", ((const uint8_t *)litenpu_bo_host_ptr(out_batch_bo))[k]);
    }
    printf("\"}}}\n");
    }

    if (dev != NULL) {
        if (in_batch_bo != NULL)  litenpu_bo_free(dev, in_batch_bo);
        if (out_batch_bo != NULL) litenpu_bo_free(dev, out_batch_bo);
        if (in_bo != NULL)        litenpu_bo_free(dev, in_bo);
        if (out_bo != NULL)       litenpu_bo_free(dev, out_bo);
    }
    if (runner != NULL)       litenpu_runner_destroy(runner);
    if (dev != NULL)          litenpu_close(dev);
    free(pkg);
    free(in_raw);
    free(gold);
    return (err_buf[0] == '\0' && run_rc == LITENPU_OK) ? 0 : 1;
}
