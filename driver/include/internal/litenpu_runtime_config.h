/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Centralized internal build/profile translation for the OS-free runtime.
 * External platform/profile build switches are interpreted only here; shared
 * `driver/common` sources consume the `LITENPU_CFG_*` configuration macros
 * and explicit link-time registry hooks instead of platform conditionals.
 */

#ifndef LITENPU_DRV_RUNTIME_CONFIG_H
#define LITENPU_DRV_RUNTIME_CONFIG_H

/* Static bare-metal profile translation (legacy external build macro -> internal config). */
#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#define LITENPU_CFG_PROFILE_BAREMETAL 1
#else
#define LITENPU_CFG_PROFILE_BAREMETAL 0
#endif

/* Kernel shared-subset build: no user-space URI registry or section tables. */
#if defined(__KERNEL__)
#define LITENPU_CFG_KERNEL_BUILD 1
#else
#define LITENPU_CFG_KERNEL_BUILD 0
#endif

/* Explicit Linux library init hook pulls the platform/backend registration objects. */
#if defined(LITENPU_BUILD_LINUX_LIBRARY) && (LITENPU_BUILD_LINUX_LIBRARY != 0)
#define LITENPU_CFG_LINUX_LIBRARY_INIT 1
#else
#define LITENPU_CFG_LINUX_LIBRARY_INIT 0
#endif

/* Hosted default package-blob ownership policy (copied when hosted Linux). */
#if defined(__linux__)
#define LITENPU_CFG_DEFAULT_COPY_PKG_BLOB 1
#else
#define LITENPU_CFG_DEFAULT_COPY_PKG_BLOB 0
#endif

/* Explicit linker-section registry is available on all non-kernel targets. */
#define LITENPU_CFG_USE_LINK_TIME_REGISTRY \
    ((LITENPU_CFG_KERNEL_BUILD == 0) ? 1 : 0)

/* Static-profile pool capacity defaults (overridable by command-line defines). */
#if LITENPU_CFG_PROFILE_BAREMETAL
#ifndef LITENPU_DEFAULT_MAX_DEVICES
#define LITENPU_DEFAULT_MAX_DEVICES   1u
#endif
#ifndef LITENPU_DEFAULT_BO_SLOTS
#define LITENPU_DEFAULT_BO_SLOTS      64u
#endif
#ifndef LITENPU_DEFAULT_JOB_SLOTS
#define LITENPU_DEFAULT_JOB_SLOTS     32u
#endif
#ifndef LITENPU_DEFERRED_QUEUE_CAP
#define LITENPU_DEFERRED_QUEUE_CAP    4u
#endif
#ifndef LITENPU_DEFERRED_DESC_CAP
#define LITENPU_DEFERRED_DESC_CAP     0u
#endif
#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  4u
#endif
#ifndef LITENPU_CONTEXT_STATIC_CONTEXTS
#define LITENPU_CONTEXT_STATIC_CONTEXTS  4u
#endif
#ifndef LITENPU_SESSION_STATIC_MODELS
#define LITENPU_SESSION_STATIC_MODELS 2u
#endif
#ifndef LITENPU_SESSION_STATIC_SESSIONS
#define LITENPU_SESSION_STATIC_SESSIONS 4u
#endif
#ifndef LITENPU_SESSION_STATIC_DELEGATES
#define LITENPU_SESSION_STATIC_DELEGATES 1u
#endif
#ifndef LITENPU_SESSION_STATIC_ASYNC_SLOTS
#define LITENPU_SESSION_STATIC_ASYNC_SLOTS 2u
#endif
#ifndef LITENPU_POOL_STATIC_BUDGET_BYTES
#define LITENPU_POOL_STATIC_BUDGET_BYTES 655360u
#endif
#ifndef LITENPU_POOL_SESSION_SLOT_BYTES
#define LITENPU_POOL_SESSION_SLOT_BYTES 18432u
#endif
#else
#ifndef LITENPU_DEFAULT_MAX_DEVICES
#define LITENPU_DEFAULT_MAX_DEVICES   4u
#endif
#ifndef LITENPU_DEFAULT_BO_SLOTS
#define LITENPU_DEFAULT_BO_SLOTS      128u
#endif
#ifndef LITENPU_DEFAULT_JOB_SLOTS
#define LITENPU_DEFAULT_JOB_SLOTS     128u
#endif
#ifndef LITENPU_DEFERRED_QUEUE_CAP
#define LITENPU_DEFERRED_QUEUE_CAP    16u
#endif
#ifndef LITENPU_DEFERRED_DESC_CAP
#define LITENPU_DEFERRED_DESC_CAP     1024u
#endif
#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  4u
#endif
#ifndef LITENPU_CONTEXT_STATIC_CONTEXTS
#define LITENPU_CONTEXT_STATIC_CONTEXTS  4u
#endif
#ifndef LITENPU_SESSION_STATIC_MODELS
#define LITENPU_SESSION_STATIC_MODELS 4u
#endif
#ifndef LITENPU_SESSION_STATIC_SESSIONS
#define LITENPU_SESSION_STATIC_SESSIONS 4u
#endif
#ifndef LITENPU_SESSION_STATIC_DELEGATES
#define LITENPU_SESSION_STATIC_DELEGATES 4u
#endif
#ifndef LITENPU_SESSION_STATIC_ASYNC_SLOTS
#define LITENPU_SESSION_STATIC_ASYNC_SLOTS 4u
#endif
#ifndef LITENPU_POOL_SESSION_SLOT_BYTES
#define LITENPU_POOL_SESSION_SLOT_BYTES 32832u
#endif
#endif

#ifndef LITENPU_RUNNER_STATIC_DESC_CAP
#define LITENPU_RUNNER_STATIC_DESC_CAP   512u
#endif
#ifndef LITENPU_RUNNER_STATIC_STREAM_CAP
#define LITENPU_RUNNER_STATIC_STREAM_CAP 512u
#endif
/*
 * Static runner scratch is metadata/cache + multi-slot async state only;
 * relocated templates live in model-owned shared or per-runner descriptor
 * storage. 22 KiB (22,528 B) covers the worst-case static-profile cache plus
 * 4 async slots x 16 model slots (104 B LP64 / 88 B RV32 `litenpu_bo_t`) x
 * 32 max static IO with absolute-64B-aligned regions for arbitrary (including
 * unaligned) scratch bases (21,496 B LP64 / 16,088 B RV32 required_bytes <=
 * 22,528 B, computed by `litenpu_runner_scratch_layout_calc()` and compile-time
 * bounded in `litenpu_runner_async.c`; unaligned-base `total_bytes` remains
 * below `required_bytes`). Hosted builds allocate exact scratch via host hooks.
 */
#ifndef LITENPU_RUNNER_STATIC_SCRATCH_BYTES
#define LITENPU_RUNNER_STATIC_SCRATCH_BYTES 22528u
#endif
#ifndef LITENPU_RUNNER_SCRATCH_MIN_BYTES
#define LITENPU_RUNNER_SCRATCH_MIN_BYTES 64u
#endif
#ifndef LITENPU_MODEL_TEMPLATE_SLOT_BYTES
#define LITENPU_MODEL_TEMPLATE_SLOT_BYTES (LITENPU_RUNNER_STATIC_DESC_CAP * 64u)
#endif
#ifndef LITENPU_POOL_RUNNER_SCRATCH_SLOT_BYTES
#define LITENPU_POOL_RUNNER_SCRATCH_SLOT_BYTES LITENPU_RUNNER_STATIC_SCRATCH_BYTES
#endif

#endif /* LITENPU_DRV_RUNTIME_CONFIG_H */
