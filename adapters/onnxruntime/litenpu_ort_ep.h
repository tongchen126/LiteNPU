/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin Execution Provider (`LiteNPUExecutionProvider`) public
 * DSO entrypoint declarations (Stage 3B — A6.2a / L4.3c-1).
 *
 * Boundary contract:
 *   - Includes ONLY standard C99 headers, `<onnxruntime_c_api.h>` (which pulls
 *     in `onnxruntime_ep_c_api.h` after defining SAL macros), and public
 *     `litenpu.h` (for `LITENPU_API`).
 *   - ZERO `driver/include/internal/` headers and ZERO `-lonnxruntime` linkage;
 *     `OrtApi` and `OrtEpApi` are acquired dynamically via `ort_api_base`.
 *   - Exports ONLY the two canonical ORT Plugin EP entrypoints:
 *       `CreateEpFactories` and `ReleaseEpFactory`.
 */

#ifndef LITENPU_ADAPTERS_ORT_EP_H
#define LITENPU_ADAPTERS_ORT_EP_H

#include <stddef.h>
#include <stdint.h>

#include <onnxruntime_c_api.h>

#include "litenpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Canonical ONNX Runtime Plugin EP factory creation entrypoint.
 * Creates one `LiteNPUExecutionProvider` `OrtEpFactory` instance and stores it
 * in `factories[0]` with `*num_factories = 1`.
 */
LITENPU_API OrtStatus *CreateEpFactories(
    const char         *registered_name,
    const OrtApiBase   *ort_api_base,
    const OrtLogger    *default_logger,
    OrtEpFactory      **factories,
    size_t              max_factories,
    size_t             *num_factories);

/*
 * Canonical ONNX Runtime Plugin EP factory destruction entrypoint.
 * Releases the `OrtEpFactory` created by `CreateEpFactories()` along with its
 * factory-owned `OrtHardwareDevice` and canonical `OrtMemoryInfo`.
 */
LITENPU_API OrtStatus *ReleaseEpFactory(OrtEpFactory *factory);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_EP_H */
