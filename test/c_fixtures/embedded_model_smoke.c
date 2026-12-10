/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Smoke test for ModelSource.EMBEDDED_C_ARRAY compilation + execution.
 */

#ifndef MODEL_HDR_FILE
#error "MODEL_HDR_FILE must be defined via -DMODEL_HDR_FILE=\"...\""
#endif

#include MODEL_HDR_FILE
#include "litenpu_runtime.h"

static uint8_t g_arena[LITENPU_MODEL_ARENA_BYTES] __attribute__((aligned(64)));
static int8_t  g_in[LITENPU_MODEL_INPUT_BYTES];
static int8_t  g_out[LITENPU_MODEL_OUTPUT_BYTES];

int main(void)
{
    litenpu_context_t ctx;
    int rc = litenpu_init(
        &ctx,
        litenpu_model_pkg,
        LITENPU_MODEL_PKG_LEN,
        g_arena,
        sizeof(g_arena)
    );
    if (rc != 0) {
        return 1;
    }
    rc = litenpu_run(&ctx, g_in, g_out);
    return (rc == 0) ? 0 : 2;
}
