/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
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

#include "litenpu_abi.h"
#include MODEL_HDR_FILE

int main(void)
{
    const litenpu_pkg_header_t *h = (const litenpu_pkg_header_t *)litenpu_model_pkg;
    if (sizeof(litenpu_model_pkg) != LITENPU_MODEL_PKG_LEN) {
        return 1;
    }
    if ((((uintptr_t)litenpu_model_pkg) & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return 2;
    }
    if (h->magic != LITENPU_PKG_MAGIC) {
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
