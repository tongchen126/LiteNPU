/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private immutable model/delegate object layout for `driver/common/litenpu_model.c`.
 * Included only by the model owner translation unit; all other production files
 * use the public/internal model accessors declared in `litenpu_session.h` and
 * `litenpu_runtime.h`.
 */

#ifndef LITENPU_DRV_MODEL_INTERNAL_H
#define LITENPU_DRV_MODEL_INTERNAL_H

#include "litenpu_types.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"

struct litenpu_model {
    litenpu_device_t              *dev;
    litenpu_model_cfg_t            cfg;
    const uint8_t                 *pkg_blob;
    size_t                         pkg_bytes;
    litenpu_rt_model_t             rt;
    uint32_t                       num_inputs;
    uint32_t                       num_outputs;
    uint32_t                       child_spin;
    uint32_t                       active_children;
    bool                           destroy_pending;
    bool                           owns_heap_struct;
    int32_t                        static_slot;
    litenpu_model_t               *shared_donor;
};

struct litenpu_delegate {
    litenpu_device_t  *dev;
    litenpu_model_t   *model;
    litenpu_session_t *sess;
    bool               owns_heap_struct;
    int32_t            static_slot;
};

#endif /* LITENPU_DRV_MODEL_INTERNAL_H */
