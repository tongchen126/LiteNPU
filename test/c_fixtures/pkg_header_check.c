/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Validates compiler-emitted C99 model package header (MODEL_HDR_FILE).
 */

#ifndef MODEL_HDR_FILE
#error "MODEL_HDR_FILE must be defined via -DMODEL_HDR_FILE=\"...\""
#endif

#ifndef EXPECTED_LAYERS
#error "EXPECTED_LAYERS must be defined via -DEXPECTED_LAYERS=...u"
#endif

#ifndef EXPECTED_CRC
#error "EXPECTED_CRC must be defined via -DEXPECTED_CRC=0x...u"
#endif

#include <stdint.h>

#include "litexnn_abi.h"
#include MODEL_HDR_FILE

int main(void)
{
    const litexnn_pkg_header_t *h = (const litexnn_pkg_header_t *)litexnn_model_pkg;
    if (sizeof(litexnn_model_pkg) != LITEXNN_MODEL_PKG_LEN) {
        return 1;
    }
    if ((((uintptr_t)litexnn_model_pkg) & (LITEXNN_ALIGN_BYTES - 1u)) != 0u) {
        return 2;
    }
    if (h->magic != LITEXNN_PKG_MAGIC) {
        return 3;
    }
    if (h->num_layers != EXPECTED_LAYERS) {
        return 4;
    }
    if (h->payload_crc32 != EXPECTED_CRC) {
        return 5;
    }
    return 0;
}
