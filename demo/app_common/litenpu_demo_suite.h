/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Cross-platform pure freestanding C99 demo workload & 0-ULP verification suite
 * shared identically across `baremetal`, `riscv_linux`, `pcie_linux`, `zynq_linux`,
 * and `mock://` simulation backends.
 */

#ifndef LITENPU_DEMO_SUITE_H
#define LITENPU_DEMO_SUITE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu_driver.h"
#include "litenpu_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Caller-Provided Freestanding Log Line Callback (`msg` is NUL-terminated without trailing `\n`) */

typedef void (*litenpu_demo_log_fn)(void *ctx, const char *msg);

/* Cross-Platform Demo Suite Execution & Multi-Core Telemetry Summary --------------------------- */

typedef struct {
    uint32_t num_cores;             /* Discovered hardware/mock core count (`1..8`) */
    uint32_t feature_mask;          /* Core 0 `LITENPU_FEAT_*` hardware capability bitmask */
    uint32_t workloads_hw_passed;   /* Workloads executed on hardware & verified 0-ULP (`0..4`) */
    uint32_t workloads_skipped;     /* Feature-gated workloads skipped on hardware (CPU-fallback verified) */
    uint32_t workloads_failed;      /* Workloads that failed execution, 0-ULP check, or core balance */
    uint64_t checked_bytes;         /* Total output bytes verified byte-for-byte against CPU golden */
    uint32_t max_ulp_diff;          /* Maximum observed element absolute ULP difference (`0` = 0-ULP) */
    uint64_t total_jobs_submitted;  /* Total hardware `CommandRing v2` jobs submitted */
    uint64_t per_core_completed[8]; /* Per-core retired job counts from `litenpu_get_sched_stats` */
    /* BIOS-style Hardware POST Performance & Utilization Telemetry ----------------------------- */
    uint64_t total_logical_ops;     /* Total logical MAC/element ops executed on hardware */
    uint64_t total_padded_ops;      /* Total tile-padded ops executed by hardware TileEngine */
    uint64_t total_hw_cycles;       /* Cumulative hardware active cycles across all cores */
    uint64_t total_stall_cycles;    /* Cumulative hardware DMA/memory stall cycles across all cores */
    uint64_t elapsed_us;            /* Cumulative inference-only wall-clock us (submit+wait/run;
                                       excludes load, context lifecycle, view binding, verify, stats) */
    uint32_t measured_gops_x100;    /* Fixed-point `logical GOPS * 100` (`logical_ops / (elapsed_us * 10)`) */
    uint32_t padded_gops_x100;      /* Fixed-point `padded GOPS * 100` (`padded_ops / (elapsed_us * 10)`) */
    uint32_t stall_pct_x10;         /* Fixed-point `stall % * 10` (`stall_cycles * 1000 / hw_cycles`) */
    uint32_t busy_gops_x100;        /* Fixed-point `logical GOPS * 100` over active hardware cycles */
    uint32_t duty_pct_x10;          /* Fixed-point `NPU duty % * 10` (`busy_us * 1000 / elapsed_us`) */
    uint32_t peak_qdepth;           /* Peak observed hardware `CommandRing` queue depth */
} litenpu_demo_summary_t;

/*
 * Run all 4 capability-gated LiteNPU v4 demo workloads on `dev`:
 *   1) `mlp_gemm_chain`              (`CORE_BASE`, incl. `SpaceID=7` On-Chip BRAM when >= 4 KiB)
 *   2) `multicore_parallel_dispatch` (`CORE_BASE`, concurrent multi-core `LITENPU_CORE_ANY` + `OP_SET_BASE`)
 *   3) `cnn_resnet_mobilenet_block`  (`SPATIAL2D | POINTWISE`)
 *   4) `vit_attention_block`         (`TRANSFORMER | POINTWISE`, GQA `kv_head_repeat=2` + causal Softmax)
 *
 * Returns `LITENPU_OK` (`0`) when every hardware-supported workload passes with `max_ulp_diff == 0`
 * (and multi-core load distribution succeeds when `num_cores >= 2`), or a `< 0` `LITENPU_ERR_*` code.
 */
int litenpu_demo_run_all(
    litenpu_device_t       *dev,
    litenpu_demo_log_fn     log_fn,
    void                   *log_ctx,
    litenpu_demo_summary_t *summary_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DEMO_SUITE_H */
