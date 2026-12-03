/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Smoke test for ModelSource.EMBEDDED_C_ARRAY compilation + execution.
 */

#ifndef MODEL_HDR_FILE
#error "MODEL_HDR_FILE must be defined via -DMODEL_HDR_FILE=\"...\""
#endif

#include MODEL_HDR_FILE
#include "litexnn_runtime.h"

static uint8_t g_arena[LITEXNN_MODEL_ARENA_BYTES] __attribute__((aligned(64)));
static int8_t  g_in[LITEXNN_MODEL_INPUT_BYTES];
static int8_t  g_out[LITEXNN_MODEL_OUTPUT_BYTES];

int main(void)
{
    litexnn_context_t ctx;
    int rc = litexnn_init(
        &ctx,
        litexnn_model_pkg,
        LITEXNN_MODEL_PKG_LEN,
        g_arena,
        sizeof(g_arena)
    );
    if (rc != 0) {
        return 1;
    }
    rc = litexnn_run(&ctx, g_in, g_out);
    return (rc == 0) ? 0 : 2;
}
