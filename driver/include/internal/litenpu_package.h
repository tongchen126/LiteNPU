/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 shared package compatibility schema (v6-only):
 *   - shared element dtype codes (`litenpu_dtype_t`),
 *   - 12-byte epilogue requantization record (`litenpu_channel_epilogue_t`),
 *   - v6-only package ABI version predicate (`litenpu_pkg_abi_supported`),
 *   - shared IO dtype/layout/prepack constants.
 *
 * Package ABI v6 wire types (128-byte package header, section directory,
 * ExecutionPlan/tensors/steps/buffers/relocs, LCP2 CONSTANTS and V6IoRecord) live
 * in `litenpu_plan.h`, `litenpu_reloc.h`, and `litenpu_plan_loader.h`. Legacy v4/v5
 * package headers, layer descriptors, IO trailer bindings, prepack helpers and
 * `litenpu_pkg_layout64()` have been removed from the production runtime; v4/v5/
 * unknown package blobs are rejected with `LITENPU_ERR_BAD_ABI`.
 *
 * This header is self-contained and does not depend on hardware CSR or
 * `HWTileDesc` definitions. Include-order compatibility with
 * `software/include/litenpu_abi.h` is preserved through shared `LITENPU_*_DEFINED`
 * guards so either include order compiles cleanly.
 */

#ifndef LITENPU_DRV_PACKAGE_H
#define LITENPU_DRV_PACKAGE_H

#include "litenpu_types.h"
#include "litenpu_capability_gen.h"
#include "litenpu_plan_contract_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#ifndef LITENPU_STATIC_ASSERT
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif
#endif

/* Package IO View Layout Hints (also mirrored in public `litenpu.h`) --------------------------- */

#ifndef LITENPU_IO_LAYOUT_RAW
#define LITENPU_IO_LAYOUT_RAW     LP_IO_LAYOUT_RAW
#endif
#ifndef LITENPU_IO_LAYOUT_NCHW
#define LITENPU_IO_LAYOUT_NCHW    LP_IO_LAYOUT_NCHW
#endif
#ifndef LITENPU_IO_LAYOUT_NCL
#define LITENPU_IO_LAYOUT_NCL     LP_IO_LAYOUT_NCL
#endif
#ifndef LITENPU_IO_LAYOUT_NHWC
#define LITENPU_IO_LAYOUT_NHWC    LP_IO_LAYOUT_NHWC
#endif
#ifndef LITENPU_IO_LAYOUT_LOGICAL
#define LITENPU_IO_LAYOUT_LOGICAL LP_IO_LAYOUT_LOGICAL
#endif

/* v6 V6IoRecord prepack-kind values (`litenpu_io_info_t.prepack_kind`) ------------------------- */

#ifndef LITENPU_IO_PREPACK_NONE
#define LITENPU_IO_PREPACK_NONE        LP_IO_PREPACK_NONE
#define LITENPU_IO_PREPACK_CH_PAD_NHWC LP_IO_PREPACK_CH_PAD_NHWC
#endif

/* `LITENPU_CHANNEL_EPILOGUE_BYTES` is generated in `litenpu_capability_gen.h`. */

/*
 * Include-order compatibility with `software/include/litenpu_abi.h`: shared schema is guarded
 * per entity below so either include order compiles cleanly and keeps one definition.
 */

/* Element data types (matches `litenpu.common.DType`) */
#ifndef LITENPU_DTYPE_DEFINED
#define LITENPU_DTYPE_DEFINED
typedef enum {
    LITENPU_DTYPE_INT8  = 0x01,
    LITENPU_DTYPE_UINT8 = 0x02,
    LITENPU_DTYPE_INT16 = 0x03,
    LITENPU_DTYPE_INT32 = 0x04,
    LITENPU_DTYPE_INT4  = 0x05,
    LITENPU_DTYPE_UINT4 = 0x06,
    LITENPU_DTYPE_FP16  = 0x07,
    LITENPU_DTYPE_BF16  = 0x08,
    LITENPU_DTYPE_FP32  = 0x09
} litenpu_dtype_t;
#endif

/* 12-byte per-output-channel requantization record in `EpilogueParamBuffer` (`12 * TN` bytes/tile) */
#ifndef LITENPU_CHANNEL_EPILOGUE_T_DEFINED
#define LITENPU_CHANNEL_EPILOGUE_T_DEFINED
typedef struct {
    int32_t effective_bias;
    int32_t mult;
    uint8_t rshift;
    int8_t  w_zp;
    uint8_t reserved[2];
} litenpu_channel_epilogue_t;
#endif

LITENPU_STATIC_ASSERT(sizeof(litenpu_channel_epilogue_t) == LITENPU_CHANNEL_EPILOGUE_BYTES, channel_epilogue_must_be_12_bytes);

/* Package ABI version check: v6-only single supported version */
#ifndef LITENPU_PKG_ABI_SUPPORTED_DEFINED
#define LITENPU_PKG_ABI_SUPPORTED_DEFINED
static inline int litenpu_pkg_abi_supported(uint32_t abi_version)
{
    return (abi_version == LITENPU_PKG_ABI_VERSION) ? 1 : 0;
}
#endif

/* Shared IO dtype element-size helper (v6 V6IoRecord / public `litenpu_io_info_t`). */
#ifndef LITENPU_PKG_IO_HELPERS_DEFINED
#define LITENPU_PKG_IO_HELPERS_DEFINED
static inline uint32_t litenpu_io_dtype_bytes(uint8_t dtype)
{
    switch (dtype) {
    case 1u: case 2u: case 5u: case 6u:
        return 1u;
    case 3u: case 7u: case 8u:
        return 2u;
    case 4u: case 9u:
        return 4u;
    default:
        return 0u;
    }
}
#endif /* !LITENPU_PKG_IO_HELPERS_DEFINED */

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PACKAGE_H */
