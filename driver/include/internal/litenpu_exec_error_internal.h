/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Owner-private error state layout for `driver/common/litenpu_exec_error.c`.
 * Included only by the error owner translation unit.
 */

#ifndef LITENPU_DRV_EXEC_ERROR_INTERNAL_H
#define LITENPU_DRV_EXEC_ERROR_INTERNAL_H

#include "litenpu_types.h"

#define LITENPU_CTX_ERR_CAP 256u

struct litenpu_exec_error_state {
    char last_error[LITENPU_SESSION_ERR_CAP];
    char ctx_last_error[LITENPU_CTX_ERR_CAP];
    uint32_t err_spin;
};

#endif /* LITENPU_DRV_EXEC_ERROR_INTERNAL_H */
