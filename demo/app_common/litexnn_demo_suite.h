/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Cross-platform pure freestanding C99 demo workload & 0-ULP verification suite
 * shared identically across `baremetal`, `riscv_linux`, `pcie_linux`, `zynq_linux`,
 * and `mock://` simulation backends.
 */

#ifndef LITEXNN_DEMO_SUITE_H
#define LITEXNN_DEMO_SUITE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litexnn_cmd_builder.h"
#include "litexnn_driver.h"
#include "litexnn_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Caller-Provided Freestanding Log Line Callback (`msg` is NUL-terminated without trailing `\n`) */

typedef void (*litexnn_demo_log_fn)(void *ctx, const char *msg);

/* Cross-Platform Demo Suite Execution & Multi-Core Telemetry Summary --------------------------- */

typedef struct {
    uint32_t num_cores;             /* Discovered hardware/mock core count (`1..8`) */
    uint32_t feature_mask;          /* Core 0 `LITEXNN_FEAT_*` hardware capability bitmask */
    uint32_t workloads_hw_passed;   /* Workloads executed on hardware & verified 0-ULP (`0..4`) */
    uint32_t workloads_skipped;     /* Feature-gated workloads skipped on hardware (CPU-fallback verified) */
    uint32_t workloads_failed;      /* Workloads that failed execution, 0-ULP check, or core balance */
    uint64_t checked_bytes;         /* Total output bytes verified byte-for-byte against CPU golden */
    uint32_t max_ulp_diff;          /* Maximum observed element absolute ULP difference (`0` = 0-ULP) */
    uint64_t total_jobs_submitted;  /* Total hardware `CommandRing v2` jobs submitted */
    uint64_t per_core_completed[8]; /* Per-core retired job counts from `litexnn_get_sched_stats` */
} litexnn_demo_summary_t;

/*
 * Run all 4 capability-gated LiteXNN v4 demo workloads on `dev`:
 *   1) `mlp_gemm_chain`              (`CORE_BASE`, incl. `SpaceID=7` On-Chip BRAM when >= 4 KiB)
 *   2) `multicore_parallel_dispatch` (`CORE_BASE`, concurrent multi-core `LITEXNN_CORE_ANY` + `OP_SET_BASE`)
 *   3) `cnn_resnet_mobilenet_block`  (`SPATIAL2D | POINTWISE`)
 *   4) `vit_attention_block`         (`TRANSFORMER | POINTWISE`, GQA `kv_head_repeat=2` + causal Softmax)
 *
 * Returns `LITEXNN_OK` (`0`) when every hardware-supported workload passes with `max_ulp_diff == 0`
 * (and multi-core load distribution succeeds when `num_cores >= 2`), or a `< 0` `LITEXNN_ERR_*` code.
 */
int litexnn_demo_run_all(
    litexnn_device_t       *dev,
    litexnn_demo_log_fn     log_fn,
    void                   *log_ctx,
    litexnn_demo_summary_t *summary_out);

#ifdef __cplusplus
}
#endif

#endif /* LITEXNN_DEMO_SUITE_H */
