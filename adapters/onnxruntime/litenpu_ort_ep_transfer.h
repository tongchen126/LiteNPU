/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin EP data transfer implementation (`OrtDataTransferImpl`)
 * for copying tensors between CPU host memory and LiteNPU device Buffer Objects
 * (`litenpu_ort_bo_token_t`) via the public `litenpu.h` BO read/write APIs
 * (Stage 3B — A6.2c / L4.3c-3).
 *
 * Boundary contract:
 *   - Includes ONLY `<onnxruntime_c_api.h>`, adapter-local `litenpu_ort_shared_core.h`
 *     (which pulls public `litenpu.h`), and standard C99 headers.
 *   - ZERO internal driver headers, ZERO kernel/UAPI headers, ZERO dependency on
 *     `litenpu_ort_ep_alloc.h`.
 *   - Uses ONLY public `litenpu_bo_write` (H2D), `litenpu_bo_read` (D2H), and
 *     bounded-chunk staging via `litenpu_bo_read` + `litenpu_bo_write` for
 *     same-device D2D (explicitly non-zero-copy).
 *   - All helpers carry hidden DSO visibility (`LITENPU_ORT_CORE_INTERNAL`).
 */

#ifndef LITENPU_ADAPTERS_ORT_EP_TRANSFER_H
#define LITENPU_ADAPTERS_ORT_EP_TRANSFER_H

#include <stddef.h>
#include <stdint.h>

#include <onnxruntime_c_api.h>

#include "litenpu_ort_shared_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITENPU_ORT_EP_VENDOR_ID
#define LITENPU_ORT_EP_VENDOR_ID 0x4C4E5055u /* "LNPU" */
#endif

#ifndef LITENPU_ORT_EP_D2D_CHUNK_BYTES
#define LITENPU_ORT_EP_D2D_CHUNK_BYTES 65536u /* 64 KiB bounded D2D staging chunk */
#endif

/* Transfer Telemetry Snapshot ------------------------------------------------------------------ */

typedef struct litenpu_ort_ep_transfer_stats {
    uint64_t h2d_calls;
    uint64_t h2d_bytes;
    uint64_t d2h_calls;
    uint64_t d2h_bytes;
    uint64_t d2d_calls;
    uint64_t d2d_bytes;
} litenpu_ort_ep_transfer_stats_t;

/* Hidden Plugin EP Data Transfer Factory & Telemetry Helpers ----------------------------------- */

/*
 * Allocate and initialize an `OrtDataTransferImpl` instance for the LiteNPU
 * Plugin EP. Pass `vendor_id == LITENPU_ORT_EP_VENDOR_ID` (or `0` to use
 * `LITENPU_ORT_EP_VENDOR_ID`). The returned object is owned by the caller / ORT
 * and destroyed via `(*out_transfer)->Release(*out_transfer)`.
 */
LITENPU_ORT_CORE_INTERNAL OrtStatus *litenpu_ort_ep_data_transfer_create(
    const OrtApi         *ort_api,
    const OrtEpApi       *ep_api,
    uint32_t              vendor_id,
    OrtDataTransferImpl **out_transfer);

/*
 * Copy a thread-safe telemetry snapshot of transfer counts and byte totals into
 * `*out_stats`. Zero-fills `*out_stats` if `transfer` is NULL or unrecognized.
 */
LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_data_transfer_get_stats(
    const OrtDataTransferImpl       *transfer,
    litenpu_ort_ep_transfer_stats_t *out_stats);

/*
 * Reset all transfer telemetry counters on `transfer` to zero under mutex.
 */
LITENPU_ORT_CORE_INTERNAL void litenpu_ort_ep_data_transfer_reset_stats(
    OrtDataTransferImpl *transfer);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_EP_TRANSFER_H */
