/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private execution-core layout for `driver/common/litenpu_exec_core.c` only.
 *
 * `struct litenpu_exec_core` holds core-owned mode/lifecycle state plus opaque
 * pointers to the four owner-managed submodule states; no submodule internal
 * fields are defined here.
 */

#ifndef LITENPU_DRV_EXEC_CORE_PRIVATE_H
#define LITENPU_DRV_EXEC_CORE_PRIVATE_H

#include "litenpu_types.h"

#include "litenpu_session.h"
#include "litenpu_context.h"
#include "litenpu_runner.h"
#include "litenpu_exec_core.h"

struct litenpu_exec_io_state;
struct litenpu_exec_shape_cache_state;
struct litenpu_exec_async_state;
struct litenpu_exec_error_state;

struct litenpu_exec_core {
    /* Core-owned lifecycle / mode-strategy / model-binding state. */
    const litenpu_model_t *model;
    litenpu_device_t *dev;
    litenpu_session_cfg_t cfg;
    litenpu_runner_t *runner;
    litenpu_core_caps_t core_caps;
    void *os_mtx;
    uint32_t spin;
    bool has_os_mtx;
    bool model_attached;

    /* Context single-flight mode state. */
    litenpu_context_cfg_t ctx_cfg;
    uint32_t submit_busy;
    uint64_t busy_handle;
    uint32_t num_inputs;
    uint32_t num_outputs;

    /* Core allocation bookkeeping (context core block). */
    bool core_owns_heap;
    int32_t core_pool_slot;

    /* Opaque owner-state pointers (storage owned by core allocation block). */
    struct litenpu_exec_io_state *io;
    struct litenpu_exec_shape_cache_state *shape_cache;
    struct litenpu_exec_async_state *async;
    struct litenpu_exec_error_state *error;
};

/* Session block header (public handle first; core + owner arena follow). */
typedef struct {
    struct litenpu_session handle;
    litenpu_device_t *owner_dev;
} litenpu_exec_session_block_t;

/* Context block header (public handle first; bound-IO storage follows). */
typedef struct {
    struct litenpu_context handle;
    litenpu_device_t *owner_dev;
} litenpu_exec_context_block_t;

#endif /* LITENPU_DRV_EXEC_CORE_PRIVATE_H */
