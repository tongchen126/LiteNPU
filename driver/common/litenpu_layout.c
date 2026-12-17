/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pure canonical tensor layout primitives (ADR-0011 §7).
 *
 * Freestanding, deterministic, side-effect-free C99 implementation:
 *   - no allocation, no libc I/O, no OS/backend or POSIX headers;
 *   - no mutable global/static state and no dynamic hooks/callbacks;
 *   - all decisions are driven mechanically by frozen `lp_tensor_desc_t` /
 *     `lp_quant_desc_t` records and an explicit closed layout-kind enum.
 *
 * Canonical descriptor interpretation (documented for parity/probes):
 *   - `dtype` uses the closed `litenpu_dtype_t` set (INT8/UINT8/INT16/INT32/
 *     INT4/UINT4/FP16/BF16/FP32). INT4/UINT4 are packed two nibbles per byte in
 *     little-endian order (low nibble = even logical element index). INT16/INT32
 *     and FP16/BF16/FP32 are stored little-endian in memory.
 *   - `dims[0..ndim-1]` are logical C row-major dimensions (outermost first).
 *     When `ndim == 0`, leading nonzero `dims[]` entries are used if present;
 *     otherwise the matrix extents are derived from `valid_m`/`valid_n`/`valid_k`
 *     (`valid_k > 0` => 3-D `{M,N,K}`, `valid_n > 0` => 2-D `{M,N}`, else 1-D
 *     `{M}`). A completely zero shape has zero logical elements and operations
 *     are deterministic no-ops.
 *   - `valid_m`, `valid_n`, `valid_k` denote valid extents/tails in the first,
 *     second and third logical dimensions respectively (for 2-D descriptors a
 *     nonzero `valid_n`, or `valid_k` when `valid_n` is zero, maps to dimension 1).
 *     A zero valid field means "no tail" (the corresponding dims extent is valid).
 *     `valid_*` must not exceed the matching dimension.
 *   - `byte_strides[0..ndim-1]` (when any entry is nonzero) or
 *     `elem_strides[] * element_bytes` define byte addressing. Zero entries in a
 *     partially populated stride array fall back to dense C-contiguous strides.
 *     Otherwise memory is dense row-major, with `row_stride_bytes` (when nonzero
 *     and `ndim >= 2`) overriding the outermost row stride. `row_stride_bytes`
 *     must be at least the dense trailing-row byte span.
 *   - `offset_bytes` is added to the buffer base pointer supplied to the
 *     primitive; `addr`, `spans[]` and metadata flags are not dereferenced here.
 *   - `layout_kind`:
 *       RAW / PADDED_ROW / ONCHIP are handled as canonical row-major or strided
 *       views (`PADDED_ROW` uses `row_stride_bytes` for row padding; RAW/ONCHIP
 *       support dense or explicit strided descriptors);
 *       TILED_BLOCKED has no tile geometry fields in the frozen descriptor and
 *       is rejected with LITENPU_ERR_UNSUPPORTED_OP by layout transforms.
 *   - Packed 4-bit addressing is supported for dense/row-padded descriptors;
 *     custom byte/element strides on packed 4-bit descriptors reject with
 *     LITENPU_ERR_UNSUPPORTED_OP when addressed.
 *
 * Primitive semantics:
 *   - validate_desc: checks closed enums, ndim/span limits, quant enum/group/
 *     reserved fields and CONSTANTS reference bounds, shape product overflow,
 *     valid-tail bounds and row-stride lower bounds.
 *   - copy_strided: copies logical elements between equally shaped descriptors
 *     (RAW/PADDED_ROW/ONCHIP); matching dtypes copy raw element bits, differing
 *     integer dtypes use saturating integer conversion.
 *   - pad_tail: fills coordinates outside `valid_*` extents (and row padding bytes)
 *     with `pad_value` saturated to the destination integer dtype.
 *   - transpose: reverses the logical dimension order (2-D matrix transpose for
 *     rank 2); destination shape must equal reversed source shape.
 *   - compact_rows: copies logical elements into the destination descriptor; if
 *     the destination shape matches the source valid extent shape, only the valid
 *     region is compacted.
 *   - quantize / dequantize: deterministic integer zero-point transform with
 *     unit scale (scale bytes live in CONSTANTS and are not passed to these pure
 *     primitives; callers apply any non-unit scale before quantization). Affine
 *     modes add/subtract `quant->zero_point`; `LP_QUANT_NONE` uses zero point 0.
 *     Saturating clamp to the closed destination integer dtype; 4-bit outputs
 *     pack low/high nibbles deterministically.
 *   - quantize_f32_strided: fused FP32 strided/permuted input quantization into
 *     contiguous INT8/UINT8 staging bytes. Consumes little-endian FP32 elements
 *     (dense when all source strides are zero, literal byte strides otherwise),
 *     applies finite positive per-tensor scale with ties-to-even rounding plus
 *     zero_point and saturation, and writes in source logical row-major order
 *     (`NONE`) or closed NCHW->NHWC / NCL->NLC order after deterministic bounds
 *     and destination-capacity validation.
 *   - dequantize_f32_strided: fused INT8/UINT8 contiguous staged output
 *     dequantization into a dense or strided little-endian FP32 logical view
 *     (`NONE` row-major, inverse rank-4 `NCHW_NHWC` stream-to-logical mapping, or
 *     inverse rank-3 `NCL_NLC` mapping). Consumes finite positive per-tensor scale
 *     and zero_point with the shared `lp_layout_dequantize_f32_scalar` semantics
 *     (also used by `litenpu_cpu_dequantize_f32`), writes only addressed elements
 *     with literal strides (dense when all strides are zero), and validates all
 *     pointers/spans/capacities before any write.
 *   - im2col: NHWC (`[N,H,W,C]` or `[H,W,C]`) sliding window into a frozen output
 *     descriptor (`[M_rows,K_cols]`, `[OH,OW,K_cols]` or `[N,OH,OW,K_cols]` with
 *     `K_cols >= kh*kw*C`). For the 2-D output form, `M_rows` selects symmetric
 *     (`pad_t`/`pad_l` applied on both sides) vs leading-edge-only output geometry
 *     when they differ, and larger `M_rows` is treated as padded-M tiles. Out-of-window,
 *     padded-M and K-tail destinations are zero-filled.
 *   - pad: spatial/channel padding over `[H,W]`, `[H,W,C]` or `[N,H,W,C]`;
 *     destination is fully filled with `pad_value` then source elements are copied
 *     at the frozen top/left offsets.
 */

#include "litenpu_types.h"

#include "litenpu_package.h"
#include "litenpu_layout.h"
#include "litenpu_layout_view.h"

/* Public Coordinate-Free Descriptor Validation ------------------------------------------------ */

int lp_layout_validate_desc(
    const lp_tensor_desc_t *desc,
    uint32_t                constants_bytes)
{
    lp_lview_t view;
    int        rc;

    if (desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_desc_check_fields(desc, constants_bytes, 1);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(desc, &view);
    if (rc != LITENPU_OK) {
        return rc;
    }
    return LITENPU_OK;
}

/* Public Layout Copy / Pad / Transpose / Compact ---------------------------------------------- */

int lp_layout_copy_strided(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint64_t   i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (lp_view_coords_equal(&sv, &dv) == 0) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (src == dst && src_desc == dst_desc) {
        return LITENPU_OK;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_pad_tail(
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    int32_t                 pad_value)
{
    lp_lview_t dv;
    uint64_t   i;
    int        rc;

    if (dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        uint32_t d;
        int      tail = 0;
        rc = lp_view_coords_from_linear(&dv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < dv.ndim; ++d) {
            if (c[d] >= dv.valid[d]) {
                tail = 1;
                break;
            }
        }
        if (tail != 0) {
            rc = lp_view_write_int(&dv, dst, c, (int64_t)pad_value);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
    }
    return lp_fill_row_padding(&dv, dst, pad_value);
}

int lp_layout_transpose(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint64_t   i;
    uint32_t   d;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (d = 0u; d < sv.ndim; ++d) {
        if (dv.dims[d] != sv.dims[sv.ndim - 1u - d]) {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (src == dst && src_desc == dst_desc) {
        /* In-place square rank-2 transpose by symmetric coordinate swap. */
        if (sv.ndim != 2u || sv.dims[0] != sv.dims[1]) {
            return LITENPU_ERR_INVALID_ARG;
        }
        for (i = 0ULL; i < sv.count; ++i) {
            uint32_t sc[LP_MAX_DIMS];
            uint32_t dc[LP_MAX_DIMS];
            uint32_t row;
            uint32_t col;
            rc = lp_view_coords_from_linear(&sv, i, sc);
            if (rc != LITENPU_OK) {
                return rc;
            }
            row = sc[0];
            col = sc[1];
            if (row >= col) {
                continue;
            }
            dc[0] = col;
            dc[1] = row;
            {
                uint8_t tmp[4];
                uint64_t o1;
                uint64_t o2;
                uint32_t n1;
                uint32_t n2;
                uint32_t bi;
                rc = lp_view_offset_coords(&sv, sc, &o1, &n1);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                rc = lp_view_offset_coords(&dv, dc, &o2, &n2);
                if (rc != LITENPU_OK) {
                    return rc;
                }
                if (sv.packed4 != 0u) {
                    uint8_t b1 = dst[(size_t)o1];
                    uint8_t b2 = dst[(size_t)o2];
                    uint8_t v1 = (n1 != 0u) ? (uint8_t)((b1 >> 4) & 0x0Fu) : (uint8_t)(b1 & 0x0Fu);
                    uint8_t v2 = (n2 != 0u) ? (uint8_t)((b2 >> 4) & 0x0Fu) : (uint8_t)(b2 & 0x0Fu);
                    if (n1 != 0u) {
                        dst[(size_t)o1] = (uint8_t)((dst[(size_t)o1] & 0x0Fu) | (uint8_t)(v2 << 4));
                    } else {
                        dst[(size_t)o1] = (uint8_t)((dst[(size_t)o1] & 0xF0u) | v2);
                    }
                    if (n2 != 0u) {
                        dst[(size_t)o2] = (uint8_t)((dst[(size_t)o2] & 0x0Fu) | (uint8_t)(v1 << 4));
                    } else {
                        dst[(size_t)o2] = (uint8_t)((dst[(size_t)o2] & 0xF0u) | v1);
                    }
                } else {
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        tmp[bi] = dst[(size_t)o1 + (size_t)bi];
                    }
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        dst[(size_t)o1 + (size_t)bi] = dst[(size_t)o2 + (size_t)bi];
                    }
                    for (bi = 0u; bi < (uint32_t)sv.elem_bytes; ++bi) {
                        dst[(size_t)o2 + (size_t)bi] = tmp[bi];
                    }
                }
            }
        }
        return LITENPU_OK;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < sv.ndim; ++d) {
            dc[d] = sc[sv.ndim - 1u - d];
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_compact_rows(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   shape[LP_MAX_DIMS];
    uint32_t   i;
    uint64_t   n;
    uint64_t   total;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    for (i = 0u; i < sv.ndim; ++i) {
        shape[i] = sv.dims[i];
    }
    if (lp_view_coords_equal(&sv, &dv) == 0) {
        int valid_matches = 1;
        int valid_differs = 0;
        for (i = 0u; i < sv.ndim; ++i) {
            if (dv.dims[i] != sv.valid[i]) {
                valid_matches = 0;
                break;
            }
            if (sv.valid[i] != sv.dims[i]) {
                valid_differs = 1;
            }
        }
        if (valid_matches != 0 && valid_differs != 0) {
            for (i = 0u; i < sv.ndim; ++i) {
                shape[i] = sv.valid[i];
            }
        } else {
            return LITENPU_ERR_INVALID_ARG;
        }
    }
    rc = lp_prod_dims(shape, 0u, sv.ndim, &total);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (total == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (n = 0ULL; n < total; ++n) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t rem_lin[LP_MAX_DIMS];
        uint64_t rem = n;
        for (i = sv.ndim; i > 0u; --i) {
            uint32_t d = shape[i - 1u];
            if (d == 0u) {
                return LITENPU_ERR_INVALID_ARG;
            }
            rem_lin[i - 1u] = (uint32_t)(rem % (uint64_t)d);
            rem /= (uint64_t)d;
            sc[i - 1u] = rem_lin[i - 1u];
        }
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* Public Row Strided Copy / Compact / Pad Helpers --------------------------------------------- */

static void lp_bulk_fill_u8(uint8_t *dst, uint8_t value, size_t count)
{
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);
    uintptr_t a;
    uintptr_t word;

    if (dst == NULL || count == 0u) {
        return;
    }
    a = (uintptr_t)dst;
    word = (uintptr_t)value * ((~(uintptr_t)0u) / (uintptr_t)0xFFu);
    while (i < count && ((a + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
        dst[i] = value;
        ++i;
    }
    while ((count - i) >= w) {
        *(uintptr_t *)(void *)(dst + i) = word;
        i += w;
    }
    while (i < count) {
        dst[i] = value;
        ++i;
    }
}

static void lp_bulk_copy_fwd_u8(uint8_t *dst, const uint8_t *src, size_t count)
{
    uintptr_t da = (uintptr_t)dst;
    uintptr_t sa = (uintptr_t)src;
    size_t    i = 0u;
    size_t    w = sizeof(uintptr_t);

    if (((da ^ sa) & (uintptr_t)(w - 1u)) == 0u) {
        while (i < count && ((da + (uintptr_t)i) & (uintptr_t)(w - 1u)) != 0u) {
            dst[i] = src[i];
            ++i;
        }
        while ((count - i) >= w) {
            uintptr_t v = *(const uintptr_t *)(const void *)(src + i);
            *(uintptr_t *)(void *)(dst + i) = v;
            i += w;
        }
    }
    while (i < count) {
        dst[i] = src[i];
        ++i;
    }
}

static void lp_bulk_move_u8(uint8_t *dst, const uint8_t *src, size_t count)
{
    uintptr_t da;
    uintptr_t sa;
    size_t    i;

    if (dst == src || count == 0u) {
        return;
    }
    da = (uintptr_t)dst;
    sa = (uintptr_t)src;
    if (da > sa && ((da - sa) < (uintptr_t)count)) {
        for (i = count; i > 0u; --i) {
            dst[i - 1u] = src[i - 1u];
        }
        return;
    }
    if (da < sa && ((sa - da) < (uintptr_t)count)) {
        for (i = 0u; i < count; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    lp_bulk_copy_fwd_u8(dst, src, count);
}

static void lp_copy_row_bytes(const uint8_t *src_row, uint8_t *dst_row, uint32_t row_bytes)
{
    lp_bulk_move_u8(dst_row, src_row, (size_t)row_bytes);
}

static void lp_fill_row_pad(uint8_t *dst_row,
                            uint32_t row_bytes,
                            uint32_t dst_row_stride_bytes,
                            uint8_t  pad_byte)
{
    if (dst_row_stride_bytes > row_bytes) {
        lp_bulk_fill_u8(dst_row + row_bytes, pad_byte,
                        (size_t)(dst_row_stride_bytes - row_bytes));
    }
}

static int lp_copy_rows_stride_checked(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       rows,
    uint32_t       row_bytes,
    uint8_t        pad_byte,
    bool           fill_padding)
{
    uint64_t n;
    uint64_t r;
    uint64_t ss;
    uint64_t ds;
    uint64_t src_span;
    uint64_t dst_span;
    uint64_t src_start;
    uint64_t dst_start;
    uint64_t src_end;
    uint64_t dst_end;
    uint64_t max_addr;
    uint64_t max_span;
    bool     overlap;
    bool     forward_ok = true;
    bool     backward_ok = true;
    uint32_t i;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (rows == 0u || row_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (src_row_stride_bytes < row_bytes || dst_row_stride_bytes < row_bytes) {
        return LITENPU_ERR_INVALID_ARG;
    }

    n  = (uint64_t)rows;
    r  = (uint64_t)row_bytes;
    ss = (uint64_t)src_row_stride_bytes;
    ds = (uint64_t)dst_row_stride_bytes;
    if ((n - 1u) > ((UINT64_MAX - r) / ss)) {
        return LITENPU_ERR_BOUNDS;
    }
    src_span = (n - 1u) * ss + r;
    if (fill_padding) {
        if (n > (UINT64_MAX / ds)) {
            return LITENPU_ERR_BOUNDS;
        }
        dst_span = n * ds;
    } else {
        if ((n - 1u) > ((UINT64_MAX - r) / ds)) {
            return LITENPU_ERR_BOUNDS;
        }
        dst_span = (n - 1u) * ds + r;
    }

    max_addr  = (uint64_t)(~(uintptr_t)0u);
    max_span  = (uint64_t)((~(size_t)0u) >> 1);
    if (src_span > max_span || dst_span > max_span) {
        return LITENPU_ERR_BOUNDS;
    }
    src_start = (uint64_t)(uintptr_t)src;
    dst_start = (uint64_t)(uintptr_t)dst;
    if (src_span > max_addr || src_start > (max_addr - src_span) ||
        dst_span > max_addr || dst_start > (max_addr - dst_span)) {
        return LITENPU_ERR_BOUNDS;
    }
    src_end = src_start + src_span;
    dst_end = dst_start + dst_span;
    overlap = (src_start < dst_end) && (dst_start < src_end);

    if (overlap) {
        uint64_t k;
        for (k = 1u; k < n; ++k) {
            if (dst_start + k * ds > src_start + k * ss) {
                forward_ok = false;
                break;
            }
        }
        for (k = 1u; k < n; ++k) {
            if (dst_start + k * ds < src_start + k * ss) {
                backward_ok = false;
                break;
            }
        }
        if (!forward_ok && !backward_ok) {
            return LITENPU_ERR_INVALID_ARG;
        }
    } else {
        backward_ok = false;
    }

    if (forward_ok) {
        for (i = 0u; i < rows; ++i) {
            const uint8_t *srow = src + (size_t)i * (size_t)src_row_stride_bytes;
            uint8_t       *drow = dst + (size_t)i * (size_t)dst_row_stride_bytes;
            lp_copy_row_bytes(srow, drow, row_bytes);
            if (fill_padding && dst_row_stride_bytes > row_bytes) {
                lp_fill_row_pad(drow, row_bytes, dst_row_stride_bytes, pad_byte);
            }
        }
    } else {
        for (i = rows; i > 0u; --i) {
            uint32_t       ri   = i - 1u;
            const uint8_t *srow = src + (size_t)ri * (size_t)src_row_stride_bytes;
            uint8_t       *drow = dst + (size_t)ri * (size_t)dst_row_stride_bytes;
            lp_copy_row_bytes(srow, drow, row_bytes);
            if (fill_padding && dst_row_stride_bytes > row_bytes) {
                lp_fill_row_pad(drow, row_bytes, dst_row_stride_bytes, pad_byte);
            }
        }
    }
    return LITENPU_OK;
}

int lp_layout_copy_rows_compact(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       row_bytes)
{
    return lp_copy_rows_stride_checked(
        src,
        src_row_stride_bytes,
        dst,
        row_bytes,
        rows,
        row_bytes,
        0u,
        false
    );
}

int lp_layout_copy_rows_pad(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       rows,
    uint32_t       row_bytes,
    uint8_t        pad_byte)
{
    return lp_copy_rows_stride_checked(
        src,
        src_row_stride_bytes,
        dst,
        dst_row_stride_bytes,
        rows,
        row_bytes,
        pad_byte,
        true
    );
}

/* Public Quantization / Dequantization --------------------------------------------------------- */

int lp_layout_quantize(
    const int32_t          *src,
    const lp_tensor_desc_t *dst_desc,
    uint8_t                *dst,
    const lp_quant_desc_t  *quant)
{
    lp_lview_t dv;
    int64_t    zp;
    uint64_t   i;
    int        rc;

    if (src == NULL || dst_desc == NULL || dst == NULL || quant == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_quant_check_desc(quant);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (dv.count == 0ULL) {
        return LITENPU_OK;
    }
    zp = (quant->mode == (uint8_t)LP_QUANT_NONE) ? 0LL : (int64_t)quant->zero_point;
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        int64_t  val = (int64_t)src[(size_t)i] + zp;
        rc = lp_view_coords_from_linear(&dv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_int(&dv, dst, c, val);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_dequantize(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    int32_t                *dst,
    const lp_quant_desc_t  *quant)
{
    lp_lview_t sv;
    int64_t    zp;
    uint64_t   i;
    int        rc;

    if (src == NULL || src_desc == NULL || dst == NULL || quant == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_quant_check_desc(quant);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (sv.count == 0ULL) {
        return LITENPU_OK;
    }
    zp = (quant->mode == (uint8_t)LP_QUANT_NONE) ? 0LL : (int64_t)quant->zero_point;
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t c[LP_MAX_DIMS];
        int64_t  val = 0;
        rc = lp_view_coords_from_linear(&sv, i, c);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_read_int(&sv, src, c, &val);
        if (rc != LITENPU_OK) {
            return rc;
        }
        val -= zp;
        if (val < -2147483648LL) {
            val = -2147483648LL;
        } else if (val > 2147483647LL) {
            val = 2147483647LL;
        }
        dst[(size_t)i] = (int32_t)val;
    }
    return LITENPU_OK;
}

/* Public Im2col & Spatial Padding -------------------------------------------------------------- */

static int lp_im2col_fill_zero_all(
    const lp_lview_t *dv,
    uint8_t          *dst)
{
    uint64_t i;
    int      rc;

    if (dv->packed4 != 0u) {
        rc = lp_view_clear_packed(dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return LITENPU_OK;
    }
    for (i = 0ULL; i < dv->count; ++i) {
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(dv, i, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_zero(dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

int lp_layout_im2col(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                kh,
    uint32_t                kw,
    uint32_t                stride_h,
    uint32_t                stride_w,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                dil_h,
    uint32_t                dil_w)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   n_batch = 1u;
    uint32_t   in_h;
    uint32_t   in_w;
    uint32_t   in_c;
    uint64_t   span_h;
    uint64_t   span_w;
    uint32_t   out_h = 0u;
    uint32_t   out_w = 0u;
    uint32_t   k_cols;
    uint32_t   k_expected;
    uint32_t   dst_mode = 0u; /* 2: [M,K], 3: [OH,OW,K], 4: [N,OH,OW,K] */
    uint32_t   n_out;
    uint64_t   oh_i;
    uint64_t   ow_i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (kh == 0u || kw == 0u || stride_h == 0u || stride_w == 0u ||
        dil_h == 0u || dil_w == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.ndim == 3u) {
        n_batch = 1u;
        in_h    = sv.dims[0];
        in_w    = sv.dims[1];
        in_c    = sv.dims[2];
    } else if (sv.ndim == 4u) {
        n_batch = sv.dims[0];
        in_h    = sv.dims[1];
        in_w    = sv.dims[2];
        in_c    = sv.dims[3];
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (in_h == 0u || in_w == 0u || in_c == 0u || n_batch == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    span_h = (uint64_t)(kh - 1u) * (uint64_t)dil_h + 1ULL;
    span_w = (uint64_t)(kw - 1u) * (uint64_t)dil_w + 1ULL;
    if ((uint64_t)kh * (uint64_t)kw > 0xFFFFFFFFULL / (uint64_t)in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    k_expected = kh * kw * in_c;

    dst_mode = dv.ndim;
    if (dst_mode == 2u) {
        uint64_t rows = (uint64_t)dv.dims[0];
        uint64_t sym_num_h = (uint64_t)in_h + 2ULL * (uint64_t)pad_t;
        uint64_t sym_num_w = (uint64_t)in_w + 2ULL * (uint64_t)pad_l;
        uint64_t asym_num_h = (uint64_t)in_h + (uint64_t)pad_t;
        uint64_t asym_num_w = (uint64_t)in_w + (uint64_t)pad_l;
        uint64_t sym_oh;
        uint64_t sym_ow;
        uint64_t asym_oh;
        uint64_t asym_ow;
        uint64_t sym_rows;
        uint64_t asym_rows;

        sym_oh = (sym_num_h >= span_h) ? ((sym_num_h - span_h) / (uint64_t)stride_h + 1ULL) : 0ULL;
        sym_ow = (sym_num_w >= span_w) ? ((sym_num_w - span_w) / (uint64_t)stride_w + 1ULL) : 0ULL;
        asym_oh = (asym_num_h >= span_h) ? ((asym_num_h - span_h) / (uint64_t)stride_h + 1ULL) : 0ULL;
        asym_ow = (asym_num_w >= span_w) ? ((asym_num_w - span_w) / (uint64_t)stride_w + 1ULL) : 0ULL;
        if ((uint64_t)n_batch != 0ULL &&
            sym_oh > (UINT64_MAX / (uint64_t)n_batch)) {
            return LITENPU_ERR_BOUNDS;
        }
        sym_rows = (uint64_t)n_batch * sym_oh * sym_ow;
        asym_rows = (uint64_t)n_batch * asym_oh * asym_ow;
        if (rows == sym_rows) {
            out_h = (uint32_t)sym_oh;
            out_w = (uint32_t)sym_ow;
        } else if (rows == asym_rows) {
            out_h = (uint32_t)asym_oh;
            out_w = (uint32_t)asym_ow;
        } else if (rows >= sym_rows) {
            out_h = (uint32_t)sym_oh;
            out_w = (uint32_t)sym_ow;
        } else if (rows >= asym_rows) {
            out_h = (uint32_t)asym_oh;
            out_w = (uint32_t)asym_ow;
        } else {
            return LITENPU_ERR_BOUNDS;
        }
        k_cols = dv.dims[1];
        n_out  = 1u;
    } else if (dst_mode == 3u) {
        if (n_batch != 1u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        out_h  = dv.dims[0];
        out_w  = dv.dims[1];
        k_cols = dv.dims[2];
        n_out  = 1u;
    } else if (dst_mode == 4u) {
        out_h  = dv.dims[1];
        out_w  = dv.dims[2];
        k_cols = dv.dims[3];
        if (dv.dims[0] < n_batch) {
            return LITENPU_ERR_BOUNDS;
        }
        n_out = n_batch;
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    (void)n_out;
    if (k_cols < k_expected) {
        return LITENPU_ERR_BOUNDS;
    }
    if (sv.count == 0ULL || dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_im2col_fill_zero_all(&dv, dst);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (oh_i = 0ULL; oh_i < (uint64_t)out_h; ++oh_i) {
        for (ow_i = 0ULL; ow_i < (uint64_t)out_w; ++ow_i) {
            uint32_t n;
            for (n = 0u; n < n_batch; ++n) {
                uint32_t r;
                for (r = 0u; r < kh; ++r) {
                    int64_t ih = (int64_t)oh_i * (int64_t)stride_h -
                                 (int64_t)pad_t +
                                 (int64_t)r * (int64_t)dil_h;
                    if (ih < 0 || ih >= (int64_t)in_h) {
                        continue;
                    }
                    {
                        uint32_t s;
                        for (s = 0u; s < kw; ++s) {
                            int64_t iw = (int64_t)ow_i * (int64_t)stride_w -
                                         (int64_t)pad_l +
                                         (int64_t)s * (int64_t)dil_w;
                            uint32_t c;
                            if (iw < 0 || iw >= (int64_t)in_w) {
                                continue;
                            }
                            for (c = 0u; c < in_c; ++c) {
                                uint32_t sc[LP_MAX_DIMS];
                                uint32_t dc[LP_MAX_DIMS];
                                uint32_t k_idx = (r * kw + s) * in_c + c;
                                if (sv.ndim == 4u) {
                                    sc[0] = n;
                                    sc[1] = (uint32_t)ih;
                                    sc[2] = (uint32_t)iw;
                                    sc[3] = c;
                                } else {
                                    sc[0] = (uint32_t)ih;
                                    sc[1] = (uint32_t)iw;
                                    sc[2] = c;
                                }
                                if (dst_mode == 2u) {
                                    uint64_t row = (uint64_t)n *
                                                   (uint64_t)out_h *
                                                   (uint64_t)out_w +
                                                   oh_i * (uint64_t)out_w + ow_i;
                                    dc[0] = (uint32_t)row;
                                    dc[1] = k_idx;
                                } else if (dst_mode == 3u) {
                                    dc[0] = (uint32_t)oh_i;
                                    dc[1] = (uint32_t)ow_i;
                                    dc[2] = k_idx;
                                } else {
                                    dc[0] = n;
                                    dc[1] = (uint32_t)oh_i;
                                    dc[2] = (uint32_t)ow_i;
                                    dc[3] = k_idx;
                                }
                                rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
                                if (rc != LITENPU_OK) {
                                    return rc;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return LITENPU_OK;
}

int lp_layout_pad(
    const uint8_t          *src,
    const lp_tensor_desc_t *src_desc,
    uint8_t                *dst,
    const lp_tensor_desc_t *dst_desc,
    uint32_t                pad_t,
    uint32_t                pad_l,
    uint32_t                pad_b,
    uint32_t                pad_r,
    int32_t                 pad_value)
{
    lp_lview_t sv;
    lp_lview_t dv;
    uint32_t   spatial_h_dim;
    uint32_t   spatial_w_dim;
    uint32_t   rank;
    uint32_t   in_h;
    uint32_t   in_w;
    uint64_t   out_h;
    uint64_t   out_w;
    uint64_t   i;
    int        rc;

    if (src_desc == NULL || dst_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    rc = lp_view_build(src_desc, &sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_build(dst_desc, &dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&sv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_view_require_layout(&dv);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (sv.is_int == 0u || dv.is_int == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (sv.ndim != dv.ndim) {
        return LITENPU_ERR_INVALID_ARG;
    }
    rank = sv.ndim;
    if (rank == 2u) {
        spatial_h_dim = 0u;
        spatial_w_dim = 1u;
    } else if (rank == 3u) {
        spatial_h_dim = 0u;
        spatial_w_dim = 1u;
    } else if (rank == 4u) {
        spatial_h_dim = 1u;
        spatial_w_dim = 2u;
    } else {
        return LITENPU_ERR_INVALID_ARG;
    }
    in_h = sv.dims[spatial_h_dim];
    in_w = sv.dims[spatial_w_dim];
    out_h = (uint64_t)in_h + (uint64_t)pad_t + (uint64_t)pad_b;
    out_w = (uint64_t)in_w + (uint64_t)pad_l + (uint64_t)pad_r;
    if (out_h > 0xFFFFFFFFULL || out_w > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((uint64_t)dv.dims[spatial_h_dim] < out_h ||
        (uint64_t)dv.dims[spatial_w_dim] < out_w) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rank == 4u && (dv.dims[0] < sv.dims[0] || dv.dims[3] < sv.dims[3])) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rank == 3u && dv.dims[2] < sv.dims[2]) {
        return LITENPU_ERR_BOUNDS;
    }
    if (sv.count == 0ULL || dv.count == 0ULL) {
        return LITENPU_OK;
    }
    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (dv.packed4 != 0u) {
        rc = lp_view_clear_packed(&dv, dst);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    for (i = 0ULL; i < dv.count; ++i) {
        uint32_t dc[LP_MAX_DIMS];
        rc = lp_view_coords_from_linear(&dv, i, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_view_write_int(&dv, dst, dc, (int64_t)pad_value);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    rc = lp_fill_row_padding(&dv, dst, pad_value);
    if (rc != LITENPU_OK) {
        return rc;
    }
    for (i = 0ULL; i < sv.count; ++i) {
        uint32_t sc[LP_MAX_DIMS];
        uint32_t dc[LP_MAX_DIMS];
        uint32_t d;
        rc = lp_view_coords_from_linear(&sv, i, sc);
        if (rc != LITENPU_OK) {
            return rc;
        }
        for (d = 0u; d < rank; ++d) {
            dc[d] = sc[d];
        }
        dc[spatial_h_dim] = (uint32_t)((uint64_t)sc[spatial_h_dim] + (uint64_t)pad_t);
        dc[spatial_w_dim] = (uint32_t)((uint64_t)sc[spatial_w_dim] + (uint64_t)pad_l);
        rc = lp_view_copy_elem(&sv, src, sc, &dv, dst, dc);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    return LITENPU_OK;
}

/* CPU-Step Pure Row Geometry & Mechanics Helpers (ADR-0011 §7) -------------------------------- */

int lp_layout_dtype_elem_bytes(
    uint8_t   dtype_code,
    uint32_t *elem_bytes_out)
{
    lp_dtype_info_t dt;
    int             rc;

    if (elem_bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *elem_bytes_out = 0u;
    rc = lp_dtype_lookup(dtype_code, &dt);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (dt.packed4 != 0u || dt.elem_bytes == 0u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    *elem_bytes_out = (uint32_t)dt.elem_bytes;
    return LITENPU_OK;
}

int lp_layout_row_stride_elems(
    uint32_t row_stride_bytes,
    uint8_t  dtype_code,
    uint32_t cols,
    uint32_t *row_stride_elems_out)
{
    uint32_t elem_bytes = 0u;
    uint32_t elems;
    int      rc;

    if (row_stride_elems_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *row_stride_elems_out = 0u;
    if (row_stride_bytes == 0u || cols == 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_layout_dtype_elem_bytes(dtype_code, &elem_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if ((row_stride_bytes % elem_bytes) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    elems = row_stride_bytes / elem_bytes;
    if (elems < cols) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *row_stride_elems_out = elems;
    return LITENPU_OK;
}

int lp_layout_rows_span_bytes(
    uint32_t  rows,
    uint32_t  cols_bytes,
    uint32_t  row_stride_bytes,
    int       fill_row_tail,
    uint64_t *span_out)
{
    uint32_t stride_eff;
    uint64_t prod;
    uint64_t tail;
    uint64_t row_bytes;

    if (span_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *span_out = 0ULL;
    if (rows == 0u || cols_bytes == 0u) {
        return LITENPU_OK;
    }
    stride_eff = (row_stride_bytes == 0u) ? cols_bytes : row_stride_bytes;
    if (stride_eff < cols_bytes) {
        return LITENPU_ERR_BAD_PLAN;
    }
    prod = (uint64_t)(rows - 1u) * (uint64_t)stride_eff;
    row_bytes = (uint64_t)cols_bytes;
    if (fill_row_tail != 0 && (uint64_t)stride_eff > row_bytes) {
        tail = (uint64_t)stride_eff;
    } else {
        tail = row_bytes;
    }
    if (prod > (UINT64_MAX - tail)) {
        return LITENPU_ERR_BOUNDS;
    }
    *span_out = prod + tail;
    return LITENPU_OK;
}

int lp_layout_slice_copy_bytes(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       in_h,
    uint32_t       in_w,
    uint32_t       in_c,
    uint32_t       out_h,
    uint32_t       out_w,
    uint32_t       out_c,
    uint32_t       start_h,
    uint32_t       start_w,
    uint32_t       start_c,
    uint32_t       step_h,
    uint32_t       step_w,
    uint32_t       step_c)
{
    uint32_t oh_i;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (in_h == 0u || in_w == 0u || in_c == 0u ||
        out_h == 0u || out_w == 0u || out_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (step_h == 0u || step_w == 0u || step_c == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (src_row_stride_bytes < in_c || dst_row_stride_bytes < out_c) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((uint64_t)start_h +
            ((uint64_t)(out_h - 1u) * (uint64_t)step_h) >= (uint64_t)in_h ||
        (uint64_t)start_w +
            ((uint64_t)(out_w - 1u) * (uint64_t)step_w) >= (uint64_t)in_w ||
        (uint64_t)start_c +
            ((uint64_t)(out_c - 1u) * (uint64_t)step_c) >= (uint64_t)in_c) {
        return LITENPU_ERR_BOUNDS;
    }
    for (oh_i = 0u; oh_i < out_h; ++oh_i) {
        uint32_t ih = start_h + oh_i * step_h;
        uint32_t ow_i;
        for (ow_i = 0u; ow_i < out_w; ++ow_i) {
            uint32_t iw = start_w + ow_i * step_w;
            const uint8_t *spix = src +
                (((size_t)ih * (size_t)in_w + (size_t)iw) *
                 (size_t)src_row_stride_bytes);
            uint8_t *dpix = dst +
                (((size_t)oh_i * (size_t)out_w + (size_t)ow_i) *
                 (size_t)dst_row_stride_bytes);
            if (step_c == 1u) {
                if ((uint64_t)start_c + (uint64_t)out_c > (uint64_t)in_c) {
                    return LITENPU_ERR_BOUNDS;
                }
                lp_bulk_move_u8(dpix, spix + (size_t)start_c,
                                (size_t)out_c);
            } else {
                uint32_t oc_i;
                for (oc_i = 0u; oc_i < out_c; ++oc_i) {
                    uint64_t ic = (uint64_t)start_c +
                                  (uint64_t)oc_i * (uint64_t)step_c;
                    if (ic >= (uint64_t)in_c) {
                        return LITENPU_ERR_BOUNDS;
                    }
                    dpix[oc_i] = spix[(size_t)ic];
                }
            }
        }
    }
    return LITENPU_OK;
}

static void lp_copy_elem_bytes(uint8_t *dst, const uint8_t *src, uint32_t elem_bytes)
{
    if (elem_bytes == 1u) {
        dst[0] = src[0];
    } else if (elem_bytes == 2u) {
        dst[0] = src[0];
        dst[1] = src[1];
    } else if (elem_bytes == 4u) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
    } else {
        lp_bulk_move_u8(dst, src, (size_t)elem_bytes);
    }
}

static int lp_reshape_overlap_direction(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    const uint8_t *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       in_cols,
    uint32_t       out_cols,
    uint32_t       elem_bytes,
    uint64_t       total_elems,
    int           *reverse_out)
{
    uint64_t src_base = (uint64_t)(uintptr_t)src;
    uint64_t dst_base = (uint64_t)(uintptr_t)dst;
    uint32_t j_row = 0u;
    uint32_t j_col = 0u;
    uint32_t d_row = 0u;
    uint32_t d_col = 0u;
    uint64_t j_pos = 0ULL;
    uint64_t d_pos = 0ULL;
    uint64_t j = 0ULL;
    uint64_t k;
    int      forward_unsafe = 0;
    int      reverse_unsafe = 0;

    if (reverse_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *reverse_out = 0;
    for (k = 0ULL; k < total_elems; ++k) {
        uint64_t w_start = dst_base + d_pos;
        uint64_t w_end = w_start + (uint64_t)elem_bytes;

        while (j < total_elems) {
            uint64_t s_start = src_base + j_pos;
            uint64_t s_end = s_start + (uint64_t)elem_bytes;
            if (s_end > w_start) {
                break;
            }
            j += 1ULL;
            if (j < total_elems) {
                if (j_col + 1u < in_cols) {
                    j_col += 1u;
                    j_pos += (uint64_t)elem_bytes;
                } else {
                    j_col = 0u;
                    j_row += 1u;
                    j_pos = (uint64_t)j_row * (uint64_t)src_row_stride_bytes;
                }
            }
        }
        if (j < total_elems) {
            uint64_t s_start = src_base + j_pos;
            uint64_t s_end = s_start + (uint64_t)elem_bytes;
            if (s_start < w_end && w_start < s_end) {
                if (j > k) {
                    forward_unsafe = 1;
                } else if (j < k) {
                    reverse_unsafe = 1;
                }
            }
        }
        if (forward_unsafe && reverse_unsafe) {
            return LITENPU_ERR_UNSUPPORTED_OP;
        }
        if (k + 1ULL < total_elems) {
            if (d_col + 1u < out_cols) {
                d_col += 1u;
                d_pos += (uint64_t)elem_bytes;
            } else {
                d_col = 0u;
                d_row += 1u;
                d_pos = (uint64_t)d_row * (uint64_t)dst_row_stride_bytes;
            }
        }
    }
    if (!forward_unsafe) {
        *reverse_out = 0;
        return LITENPU_OK;
    }
    if (!reverse_unsafe) {
        *reverse_out = 1;
        return LITENPU_OK;
    }
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int lp_layout_reshape_copy_2d(
    const uint8_t *src,
    uint32_t       src_row_stride_bytes,
    uint8_t       *dst,
    uint32_t       dst_row_stride_bytes,
    uint32_t       in_rows,
    uint32_t       in_cols,
    uint32_t       out_rows,
    uint32_t       out_cols,
    uint32_t       elem_bytes)
{
    uint64_t tot_in;
    uint64_t tot_out;
    uint64_t src_span;
    uint64_t dst_span;
    uint32_t src_row_bytes;
    uint32_t dst_row_bytes;
    int      reverse = 0;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (elem_bytes != 1u && elem_bytes != 2u && elem_bytes != 4u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if ((uint64_t)in_rows > (UINT64_MAX / (uint64_t)in_cols) ||
        (uint64_t)out_rows > (UINT64_MAX / (uint64_t)out_cols)) {
        return LITENPU_ERR_BOUNDS;
    }
    tot_in  = (uint64_t)in_rows * (uint64_t)in_cols;
    tot_out = (uint64_t)out_rows * (uint64_t)out_cols;
    if (tot_in != tot_out) {
        return LITENPU_ERR_BOUNDS;
    }
    if (tot_in == 0ULL) {
        return LITENPU_OK;
    }
    if (in_cols == 0u || out_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (elem_bytes > 0u && (uint64_t)in_cols > (UINT64_MAX / (uint64_t)elem_bytes)) {
        return LITENPU_ERR_BOUNDS;
    }
    src_row_bytes = (uint32_t)((uint64_t)in_cols * (uint64_t)elem_bytes);
    dst_row_bytes = (uint32_t)((uint64_t)out_cols * (uint64_t)elem_bytes);
    if (src_row_stride_bytes < src_row_bytes ||
        dst_row_stride_bytes < dst_row_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    if (src == dst) {
        if (in_rows == out_rows && in_cols == out_cols &&
            src_row_stride_bytes == dst_row_stride_bytes) {
            return LITENPU_OK;
        }
        if (src_row_stride_bytes == src_row_bytes &&
            dst_row_stride_bytes == dst_row_bytes) {
            /* Same contiguous flat byte sequence; identity reshape copy. */
            return LITENPU_OK;
        }
    }
    if ((uint64_t)(in_rows - 1u) > (UINT64_MAX - (uint64_t)src_row_bytes) /
                                           (uint64_t)src_row_stride_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    src_span = (uint64_t)(in_rows - 1u) * (uint64_t)src_row_stride_bytes +
               (uint64_t)src_row_bytes;
    if ((uint64_t)(out_rows - 1u) > (UINT64_MAX - (uint64_t)dst_row_bytes) /
                                           (uint64_t)dst_row_stride_bytes) {
        return LITENPU_ERR_BOUNDS;
    }
    dst_span = (uint64_t)(out_rows - 1u) * (uint64_t)dst_row_stride_bytes +
               (uint64_t)dst_row_bytes;
    {
        uintptr_t sb = (uintptr_t)src;
        uintptr_t db = (uintptr_t)dst;
        if (sb < (uintptr_t)(db + (uintptr_t)dst_span) &&
            db < (uintptr_t)(sb + (uintptr_t)src_span)) {
            int drc = lp_reshape_overlap_direction(
                src, src_row_stride_bytes, dst, dst_row_stride_bytes,
                in_cols, out_cols, elem_bytes, tot_in, &reverse);
            if (drc != LITENPU_OK) {
                return drc;
            }
        }
    }
    if (!reverse) {
        uint32_t r;
        uint32_t orow = 0u;
        uint32_t ocol = 0u;
        for (r = 0u; r < in_rows; ++r) {
            const uint8_t *srow = src + (size_t)r * (size_t)src_row_stride_bytes;
            uint32_t       c;
            for (c = 0u; c < in_cols; ++c) {
                uint8_t *delem = dst + (size_t)orow * (size_t)dst_row_stride_bytes +
                                 (size_t)ocol * (size_t)elem_bytes;
                lp_copy_elem_bytes(delem,
                                   srow + (size_t)c * (size_t)elem_bytes,
                                   elem_bytes);
                ocol += 1u;
                if (ocol == out_cols) {
                    ocol = 0u;
                    orow += 1u;
                }
            }
        }
    } else {
        uint32_t r = in_rows;
        uint32_t orow = out_rows - 1u;
        uint32_t ocol = out_cols;
        while (r > 0u) {
            const uint8_t *srow;
            uint32_t       c = in_cols;
            r -= 1u;
            srow = src + (size_t)r * (size_t)src_row_stride_bytes;
            while (c > 0u) {
                uint8_t *delem;
                c -= 1u;
                if (ocol == 0u) {
                    ocol = out_cols;
                    orow -= 1u;
                }
                ocol -= 1u;
                delem = dst + (size_t)orow * (size_t)dst_row_stride_bytes +
                        (size_t)ocol * (size_t)elem_bytes;
                lp_copy_elem_bytes(delem,
                                   srow + (size_t)c * (size_t)elem_bytes,
                                   elem_bytes);
            }
        }
    }
    return LITENPU_OK;
}

static int32_t lp_convert_read_i32(const uint8_t *p, uint8_t dtype)
{
    if (dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        uint32_t u = lp_ld32(p);
        return (u <= 0x7FFFFFFFu) ? (int32_t)u : -(int32_t)(~u) - 1;
    }
    if (dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        return (int32_t)p[0];
    }
    return (int32_t)(int8_t)p[0];
}

static void lp_convert_write_i32(uint8_t *p, uint8_t dtype, int32_t v)
{
    if (dtype == (uint8_t)LITENPU_DTYPE_INT32) {
        lp_st32(p, (uint32_t)v);
    } else if (dtype == (uint8_t)LITENPU_DTYPE_UINT8) {
        p[0] = (uint8_t)v;
    } else {
        p[0] = (uint8_t)(int8_t)v;
    }
}

int lp_layout_convert_rows_2d(
    const uint8_t *src,
    uint8_t        src_dtype,
    uint32_t       src_row_stride_elems,
    uint8_t       *dst,
    uint8_t        dst_dtype,
    uint32_t       dst_row_stride_elems,
    uint32_t       rows,
    uint32_t       in_cols,
    uint32_t       out_cols,
    int32_t        clamp_min,
    int32_t        clamp_max)
{
    uint32_t src_elem = 0u;
    uint32_t dst_elem = 0u;
    uint32_t r;
    int      identity;
    int      reverse = 0;
    int      rc;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (src_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        src_dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
        src_dtype != (uint8_t)LITENPU_DTYPE_INT32) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (dst_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
        dst_dtype != (uint8_t)LITENPU_DTYPE_UINT8 &&
        dst_dtype != (uint8_t)LITENPU_DTYPE_INT32) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    rc = lp_layout_dtype_elem_bytes(src_dtype, &src_elem);
    if (rc != LITENPU_OK) {
        return rc;
    }
    rc = lp_layout_dtype_elem_bytes(dst_dtype, &dst_elem);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (out_cols == 0u || in_cols == 0u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (rows == 0u) {
        return LITENPU_OK;
    }
    if (out_cols != in_cols && in_cols != 1u) {
        return LITENPU_ERR_BOUNDS;
    }
    if (src_row_stride_elems < in_cols || dst_row_stride_elems < out_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    if ((uint64_t)src_row_stride_elems > (UINT64_MAX / (uint64_t)src_elem) ||
        (uint64_t)dst_row_stride_elems > (UINT64_MAX / (uint64_t)dst_elem)) {
        return LITENPU_ERR_BOUNDS;
    }
    {
        uint64_t src_row_bytes = (uint64_t)src_row_stride_elems * (uint64_t)src_elem;
        uint64_t dst_row_bytes = (uint64_t)dst_row_stride_elems * (uint64_t)dst_elem;
        uint64_t src_span = (uint64_t)(rows - 1u) * src_row_bytes +
                            (uint64_t)in_cols * (uint64_t)src_elem;
        uint64_t dst_span = (uint64_t)(rows - 1u) * dst_row_bytes +
                            (uint64_t)out_cols * (uint64_t)dst_elem;
        uintptr_t sb = (uintptr_t)src;
        uintptr_t db = (uintptr_t)dst;
        if (sb < (uintptr_t)(db + (uintptr_t)dst_span) &&
            db < (uintptr_t)(sb + (uintptr_t)src_span)) {
            if (db > sb || (db == sb && dst_row_bytes > src_row_bytes)) {
                reverse = 1;
            }
        }
    }
    identity = (src_elem == dst_elem && in_cols == out_cols);
    if (src == dst && in_cols == out_cols &&
        src_row_stride_elems == dst_row_stride_elems &&
        src_elem == dst_elem) {
        return LITENPU_OK;
    }
    if (identity) {
        size_t src_stride = (size_t)src_row_stride_elems * (size_t)src_elem;
        size_t dst_stride = (size_t)dst_row_stride_elems * (size_t)dst_elem;
        if (!reverse) {
            for (r = 0u; r < rows; ++r) {
                const uint8_t *srow = src + (size_t)r * src_stride;
                uint8_t       *drow = dst + (size_t)r * dst_stride;
                uint32_t       c;
                for (c = 0u; c < out_cols; ++c) {
                    lp_copy_elem_bytes(drow + (size_t)c * (size_t)dst_elem,
                                       srow + (size_t)c * (size_t)src_elem,
                                       dst_elem);
                }
            }
        } else {
            r = rows;
            while (r > 0u) {
                const uint8_t *srow;
                uint8_t       *drow;
                uint32_t       c = out_cols;
                r -= 1u;
                srow = src + (size_t)r * src_stride;
                drow = dst + (size_t)r * dst_stride;
                while (c > 0u) {
                    c -= 1u;
                    lp_copy_elem_bytes(drow + (size_t)c * (size_t)dst_elem,
                                       srow + (size_t)c * (size_t)src_elem,
                                       dst_elem);
                }
            }
        }
    } else {
        size_t src_stride = (size_t)src_row_stride_elems * (size_t)src_elem;
        size_t dst_stride = (size_t)dst_row_stride_elems * (size_t)dst_elem;
        if (!reverse) {
            for (r = 0u; r < rows; ++r) {
                const uint8_t *srow = src + (size_t)r * src_stride;
                uint8_t       *drow = dst + (size_t)r * dst_stride;
                uint32_t       c;
                for (c = 0u; c < out_cols; ++c) {
                    uint32_t sc = (in_cols == 1u) ? 0u : c;
                    int32_t  v = lp_convert_read_i32(
                        srow + (size_t)sc * (size_t)src_elem, src_dtype);
                    if (v < clamp_min) {
                        v = clamp_min;
                    }
                    if (v > clamp_max) {
                        v = clamp_max;
                    }
                    lp_convert_write_i32(
                        drow + (size_t)c * (size_t)dst_elem, dst_dtype, v);
                }
            }
        } else {
            r = rows;
            while (r > 0u) {
                const uint8_t *srow;
                uint8_t       *drow;
                uint32_t       c = out_cols;
                r -= 1u;
                srow = src + (size_t)r * src_stride;
                drow = dst + (size_t)r * dst_stride;
                while (c > 0u) {
                    uint32_t sc;
                    int32_t  v;
                    c -= 1u;
                    sc = (in_cols == 1u) ? 0u : c;
                    v = lp_convert_read_i32(
                        srow + (size_t)sc * (size_t)src_elem, src_dtype);
                    if (v < clamp_min) {
                        v = clamp_min;
                    }
                    if (v > clamp_max) {
                        v = clamp_max;
                    }
                    lp_convert_write_i32(
                        drow + (size_t)c * (size_t)dst_elem, dst_dtype, v);
                }
            }
        }
    }
    return LITENPU_OK;
}

/* Pure Layout Matrix / Packed-Tile Mechanics for CPU Fallback Operators ----------------------- */

static int lp_layout_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (a > (UINT64_MAX - b)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = a + b;
    return LITENPU_OK;
}

static int lp_layout_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (a != 0ULL && b > (UINT64_MAX / a)) {
        return LITENPU_ERR_BOUNDS;
    }
    *out = a * b;
    return LITENPU_OK;
}

uint32_t lp_layout_align_up_u32(uint32_t value, uint32_t align)
{
    if (align <= 1u) {
        return value;
    }
    if (value > (0xFFFFFFFFu - (align - 1u))) {
        return value;
    }
    return ((value + align - 1u) / align) * align;
}

int lp_layout_packed_weight_tile_bytes(
    uint32_t  tile_n,
    uint32_t  tile_k,
    uint32_t  dma_bytes,
    uint32_t  k_padded,
    int       w_is_4b,
    int       grp_quant,
    uint32_t  group_size,
    uint64_t *bytes_out)
{
    uint64_t num_kt;
    uint64_t ktile_b;
    uint64_t num_grps;
    uint64_t hdr_b;
    uint64_t total;
    int      rc;

    if (bytes_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bytes_out = 0ULL;
    if (!w_is_4b) {
        rc = lp_layout_mul_u64((uint64_t)k_padded, (uint64_t)tile_n, &total);
        if (rc == LITENPU_OK) {
            *bytes_out = total;
        }
        return rc;
    }
    if (tile_k == 0u || tile_n == 0u || dma_bytes == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    num_kt = (uint64_t)(k_padded / tile_k);
    rc = lp_layout_mul_u64((uint64_t)tile_n, (uint64_t)tile_k, &ktile_b);
    if (rc != LITENPU_OK) {
        return rc;
    }
    ktile_b >>= 1;
    if (!grp_quant) {
        rc = lp_layout_mul_u64(num_kt, ktile_b, &total);
        if (rc == LITENPU_OK) {
            *bytes_out = total;
        }
        return rc;
    }
    if (group_size == 0u) {
        return LITENPU_OK;
    }
    num_grps = (uint64_t)((k_padded + group_size - 1u) / group_size);
    hdr_b = (uint64_t)lp_layout_align_up_u32(2u * tile_n, dma_bytes);
    rc = lp_layout_mul_u64(num_grps, hdr_b, &total);
    if (rc != LITENPU_OK) {
        return rc;
    }
    {
        uint64_t kt_bytes;
        rc = lp_layout_mul_u64(num_kt, ktile_b, &kt_bytes);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_add_u64(total, kt_bytes, bytes_out);
    }
    return rc;
}

int lp_layout_w4_nibble_index(
    uint32_t  tile_n,
    uint32_t  simd_k,
    uint32_t  lanes_n,
    int       double_k,
    uint32_t  nl,
    uint32_t  kl,
    uint64_t *nibble_index_out)
{
    uint32_t n_groups;
    uint32_t ng;
    uint32_t lane;
    uint32_t ks;
    uint32_t s;
    uint64_t idx;
    uint64_t tmp;

    if (nibble_index_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *nibble_index_out = 0ULL;
    if (tile_n == 0u || simd_k == 0u || lanes_n == 0u ||
        nl >= tile_n) {
        return LITENPU_ERR_INVALID_ARG;
    }
    n_groups = tile_n / lanes_n;
    if (n_groups == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    ng   = nl / lanes_n;
    lane = nl % lanes_n;
    ks   = kl / simd_k;
    s    = kl % simd_k;
    if (!double_k) {
        idx = (((uint64_t)ks * n_groups + ng) * lanes_n + lane) * simd_k + s;
        *nibble_index_out = idx;
        return LITENPU_OK;
    }
    tmp = (uint64_t)((ks >> 1) * n_groups + ng);
    idx = (((((tmp * lanes_n) + lane) * 2ULL) + (uint64_t)(ks & 1u)) *
           (uint64_t)simd_k) + (uint64_t)s;
    *nibble_index_out = idx;
    return LITENPU_OK;
}

int lp_layout_matrix_init(
    lp_layout_matrix_t *m,
    uint8_t             dtype,
    uint32_t            rows,
    uint32_t            cols,
    uint32_t            row_pitch_bytes,
    uint32_t            padded_rows,
    uint32_t            padded_cols,
    uint32_t            tile_rows,
    uint32_t            tile_cols,
    uint32_t            group_count,
    uint32_t            group_valid_cols,
    uint32_t            group_padded_cols,
    uint8_t             layout_kind,
    uint8_t             fill_tail,
    uint64_t            span_bytes)
{
    uint32_t elem_bytes = 0u;
    uint32_t rows_eff;
    uint32_t cols_eff;
    uint32_t groups;
    uint32_t gvalid;
    uint32_t gpadded;
    uint64_t pitch_eff;
    int      rc;

    if (m == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    for (uint32_t i = 0u; i < (uint32_t)sizeof(*m); ++i) {
        ((uint8_t *)m)[i] = 0u;
    }
    if (layout_kind > (uint8_t)LP_LAYOUT_ONCHIP) {
        return LITENPU_ERR_BAD_PLAN;
    }
    rc = lp_layout_dtype_elem_bytes(dtype, &elem_bytes);
    if (rc != LITENPU_OK) {
        return rc;
    }
    if (cols == 0u && !(layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED &&
                        rows == 0u && span_bytes == 0ULL)) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        if (rows == 0u || cols == 0u || tile_rows == 0u || tile_cols == 0u) {
            return LITENPU_ERR_INVALID_ARG;
        }
        if (elem_bytes != 1u) {
            return LITENPU_ERR_UNSUPPORTED_DTYPE;
        }
        rows_eff = rows;
        cols_eff = cols;
        if (padded_rows == 0u) {
            padded_rows = lp_layout_align_up_u32(rows, tile_rows);
        }
        if (padded_rows < rows || (padded_rows % tile_rows) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        groups = (group_count == 0u) ? 1u : group_count;
        gvalid = (group_valid_cols == 0u) ? cols : group_valid_cols;
        gpadded = group_padded_cols;
        if (gpadded == 0u) {
            if (groups == 1u) {
                gpadded = lp_layout_align_up_u32(cols, tile_cols);
            } else if (padded_cols > 0u) {
                if ((padded_cols % groups) != 0u) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                gpadded = padded_cols / groups;
            } else {
                gpadded = lp_layout_align_up_u32(gvalid, tile_cols);
            }
        }
        if (gvalid == 0u || gvalid > gpadded ||
            (gpadded % tile_cols) != 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        if (groups > 0u && gpadded > (0xFFFFFFFFu / groups)) {
            return LITENPU_ERR_BOUNDS;
        }
        if (padded_cols == 0u) {
            padded_cols = groups * gpadded;
        } else {
            if (padded_cols < cols || padded_cols != groups * gpadded ||
                (padded_cols % tile_cols) != 0u) {
                return LITENPU_ERR_BAD_PLAN;
            }
        }
        if ((uint64_t)groups * (uint64_t)gvalid > (uint64_t)cols) {
            return LITENPU_ERR_BAD_PLAN;
        }
        for (uint32_t i = 0u; i < (uint32_t)sizeof(*m); ++i) {
            ((uint8_t *)m)[i] = 0u;
        }
        m->rows              = rows_eff;
        m->cols              = cols_eff;
        m->padded_rows       = padded_rows;
        m->padded_cols       = padded_cols;
        m->elem_bytes        = elem_bytes;
        m->row_pitch_bytes   = 0u;
        m->tile_rows         = tile_rows;
        m->tile_cols         = tile_cols;
        m->group_count       = groups;
        m->group_valid_cols  = gvalid;
        m->group_padded_cols = gpadded;
        m->dtype             = dtype;
        m->layout_kind       = layout_kind;
        m->fill_tail         = (uint8_t)(fill_tail != 0);
        m->reserved          = 0u;
        return LITENPU_OK;
    }
    if (row_pitch_bytes == 0u) {
        pitch_eff = (uint64_t)cols * (uint64_t)elem_bytes;
        if (pitch_eff == 0ULL || pitch_eff > 0xFFFFFFFFULL) {
            return LITENPU_ERR_BOUNDS;
        }
    } else {
        pitch_eff = (uint64_t)row_pitch_bytes;
    }
    if (pitch_eff < (uint64_t)cols * (uint64_t)elem_bytes ||
        pitch_eff > 0xFFFFFFFFULL) {
        return LITENPU_ERR_BAD_PLAN;
    }
    if (rows == 0u) {
        if (span_bytes == 0ULL) {
            return LITENPU_ERR_INVALID_ARG;
        }
        rows_eff = (uint32_t)((span_bytes + pitch_eff - 1ULL) / pitch_eff);
        if (rows_eff == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
    } else {
        rows_eff = rows;
    }
    cols_eff = cols;
    groups = (group_count == 0u) ? 1u : group_count;
    gvalid = (group_valid_cols == 0u) ? cols_eff : group_valid_cols;
    gpadded = (group_padded_cols == 0u) ? gvalid : group_padded_cols;
    if (gvalid == 0u || gvalid > cols_eff ||
        (groups > 0u && (uint64_t)groups * (uint64_t)gvalid > (uint64_t)cols_eff)) {
        return LITENPU_ERR_BAD_PLAN;
    }
    for (uint32_t i = 0u; i < (uint32_t)sizeof(*m); ++i) {
        ((uint8_t *)m)[i] = 0u;
    }
    m->rows              = rows_eff;
    m->cols              = cols_eff;
    m->padded_rows       = rows_eff;
    m->padded_cols       = cols_eff;
    m->elem_bytes        = elem_bytes;
    m->row_pitch_bytes   = (uint32_t)pitch_eff;
    m->tile_rows         = tile_rows;
    m->tile_cols         = tile_cols;
    m->group_count       = groups;
    m->group_valid_cols  = gvalid;
    m->group_padded_cols = gpadded;
    m->dtype             = dtype;
    m->layout_kind       = layout_kind;
    m->fill_tail         = (uint8_t)(fill_tail != 0);
    m->reserved          = 0u;
    return LITENPU_OK;
}

static int lp_layout_matrix_offset(
    const lp_layout_matrix_t *m,
    uint32_t                  row,
    uint32_t                  col,
    uint64_t                 *offset_out)
{
    uint64_t off;
    if (m == NULL || offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        uint32_t tiles_cols;
        uint32_t tr;
        uint32_t rl;
        uint32_t tc;
        uint32_t cl;
        uint64_t tile_block;
        uint64_t block_index;
        uint64_t local;
        uint64_t t;
        int      rc;
        if (row >= m->padded_rows || col >= m->padded_cols ||
            m->tile_rows == 0u || m->tile_cols == 0u) {
            return LITENPU_ERR_BOUNDS;
        }
        tiles_cols = m->padded_cols / m->tile_cols;
        if (tiles_cols == 0u) {
            return LITENPU_ERR_BAD_PLAN;
        }
        tr = row / m->tile_rows;
        rl = row % m->tile_rows;
        tc = col / m->tile_cols;
        cl = col % m->tile_cols;
        rc = lp_layout_mul_u64((uint64_t)m->tile_rows,
                               (uint64_t)m->tile_cols, &tile_block);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_mul_u64((uint64_t)tr, (uint64_t)tiles_cols, &t);
        if (rc != LITENPU_OK) {
            return rc;
        }
        block_index = t + (uint64_t)tc;
        rc = lp_layout_mul_u64(block_index, tile_block, &t);
        if (rc != LITENPU_OK) {
            return rc;
        }
        local = (uint64_t)rl * (uint64_t)m->tile_cols + (uint64_t)cl;
        rc = lp_layout_add_u64(t, local, &t);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if ((uint64_t)m->elem_bytes != 0ULL &&
            t > (UINT64_MAX / (uint64_t)m->elem_bytes)) {
            return LITENPU_ERR_BOUNDS;
        }
        off = t * (uint64_t)m->elem_bytes;
        if (m->group_count > 1u) {
            /* Group tile blocks are contiguous by group column tile index in padded_cols. */
            (void)off;
        }
        *offset_out = off;
        return LITENPU_OK;
    }
    if (row >= m->rows || col >= m->cols) {
        return LITENPU_ERR_BOUNDS;
    }
    {
        uint64_t row_off;
        uint64_t col_off;
        int      rc = lp_layout_mul_u64((uint64_t)row,
                                        (uint64_t)m->row_pitch_bytes,
                                        &row_off);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_mul_u64((uint64_t)col,
                               (uint64_t)m->elem_bytes,
                               &col_off);
        if (rc != LITENPU_OK) {
            return rc;
        }
        rc = lp_layout_add_u64(row_off, col_off, &off);
        if (rc != LITENPU_OK) {
            return rc;
        }
    }
    *offset_out = off;
    return LITENPU_OK;
}

int lp_layout_matrix_row_ptr(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint8_t                 **row_ptr_out)
{
    uint64_t off;
    uint64_t max_addr;
    if (m == NULL || row_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *row_ptr_out = NULL;
    if (base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (row >= m->rows) {
        return LITENPU_ERR_BOUNDS;
    }
    off = (uint64_t)row * (uint64_t)m->row_pitch_bytes;
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if ((uint64_t)(uintptr_t)base > (max_addr - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    *row_ptr_out = base + (size_t)off;
    return LITENPU_OK;
}

int lp_layout_matrix_crow_ptr(
    const lp_layout_matrix_t *m,
    const uint8_t            *base,
    uint32_t                  row,
    const uint8_t           **row_ptr_out)
{
    uint8_t *tmp = NULL;
    int      rc;
    if (row_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *row_ptr_out = NULL;
    rc = lp_layout_matrix_row_ptr(m, (uint8_t *)(uintptr_t)base, row, &tmp);
    if (rc != LITENPU_OK) {
        return rc;
    }
    *row_ptr_out = tmp;
    return LITENPU_OK;
}

int lp_layout_matrix_read_byte(
    const lp_layout_matrix_t *m,
    const uint8_t            *base,
    uint32_t                  row,
    uint32_t                  col,
    uint8_t                  *value_out)
{
    uint64_t off;
    uint64_t max_addr;
    int      rc;
    if (m == NULL || base == NULL || value_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->elem_bytes != 1u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (row >= m->rows || col >= m->cols) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lp_layout_matrix_offset(m, row, col, &off);
    if (rc != LITENPU_OK) {
        return rc;
    }
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if ((uint64_t)(uintptr_t)base > (max_addr - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    *value_out = base[(size_t)off];
    return LITENPU_OK;
}

int lp_layout_matrix_write_byte(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  col,
    uint8_t                   value)
{
    uint64_t off;
    uint64_t max_addr;
    int      rc;
    if (m == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->elem_bytes != 1u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        if (row >= m->rows || col >= m->padded_cols) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (row >= m->rows || col >= m->cols) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lp_layout_matrix_offset(m, row, col, &off);
    if (rc != LITENPU_OK) {
        return rc;
    }
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if ((uint64_t)(uintptr_t)base > (max_addr - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    base[(size_t)off] = value;
    return LITENPU_OK;
}

int lp_layout_matrix_write_group_byte(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  group,
    uint32_t                  col,
    uint8_t                   value)
{
    uint32_t mapped;
    if (m == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->elem_bytes != 1u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (group >= m->group_count || col >= m->group_valid_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        mapped = group * m->group_padded_cols + col;
        if (mapped >= m->padded_cols) {
            return LITENPU_ERR_BOUNDS;
        }
        return lp_layout_matrix_write_byte(m, base, row, mapped, value);
    }
    mapped = group * m->group_valid_cols + col;
    if (mapped >= m->cols) {
        return LITENPU_ERR_BOUNDS;
    }
    return lp_layout_matrix_write_byte(m, base, row, mapped, value);
}

int lp_layout_matrix_write_elem(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint32_t                  col,
    uint32_t                  value)
{
    uint64_t off;
    uint64_t max_addr;
    int      rc;
    if (m == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (m->elem_bytes != 1u && m->elem_bytes != 2u && m->elem_bytes != 4u) {
        return LITENPU_ERR_UNSUPPORTED_DTYPE;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        if (row >= m->rows || col >= m->padded_cols) {
            return LITENPU_ERR_BOUNDS;
        }
    } else if (row >= m->rows || col >= m->cols) {
        return LITENPU_ERR_BOUNDS;
    }
    rc = lp_layout_matrix_offset(m, row, col, &off);
    if (rc != LITENPU_OK) {
        return rc;
    }
    max_addr = (uint64_t)(~(uintptr_t)0u);
    if ((uint64_t)(uintptr_t)base > (max_addr - off) ||
        (uint64_t)m->elem_bytes > (max_addr - (uint64_t)(uintptr_t)base - off)) {
        return LITENPU_ERR_BOUNDS;
    }
    if (m->elem_bytes == 1u) {
        base[(size_t)off] = (uint8_t)value;
    } else if (m->elem_bytes == 2u) {
        lp_st16(base + (size_t)off, (uint16_t)value);
    } else {
        lp_st32(base + (size_t)off, value);
    }
    return LITENPU_OK;
}

int lp_layout_matrix_finish_row(
    const lp_layout_matrix_t *m,
    uint8_t                  *base,
    uint32_t                  row,
    uint8_t                   pad_byte)
{
    if (m == NULL || base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (row >= m->rows) {
        return LITENPU_ERR_BOUNDS;
    }
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        uint32_t g;
        for (g = 0u; g < m->group_count; ++g) {
            uint32_t col_start = g * m->group_padded_cols + m->group_valid_cols;
            uint32_t col_end   = (g + 1u) * m->group_padded_cols;
            uint32_t col;
            for (col = col_start; col < col_end; ++col) {
                int rc = lp_layout_matrix_write_byte(m, base, row, col, pad_byte);
                if (rc != LITENPU_OK) {
                    return rc;
                }
            }
        }
        return LITENPU_OK;
    }
    if (m->fill_tail == 0u) {
        return LITENPU_OK;
    }
    {
        uint64_t logical_bytes = (uint64_t)m->cols * (uint64_t)m->elem_bytes;
        uint8_t *row_ptr = NULL;
        uint32_t b;
        int      rc;
        if (logical_bytes >= (uint64_t)m->row_pitch_bytes) {
            return LITENPU_OK;
        }
        rc = lp_layout_matrix_row_ptr(m, base, row, &row_ptr);
        if (rc != LITENPU_OK) {
            return rc;
        }
        b = (uint32_t)logical_bytes;
        lp_bulk_fill_u8(row_ptr + b, pad_byte,
                        (size_t)(m->row_pitch_bytes - b));
    }
    return LITENPU_OK;
}

int lp_layout_broadcast_offset(
    const lp_layout_matrix_t *m,
    uint8_t                   bcast_code,
    uint32_t                  h,
    uint32_t                  w,
    uint32_t                  out_w,
    uint32_t                  col,
    uint64_t                 *offset_out)
{
    uint64_t flat;
    uint64_t off;
    int      rc;
    if (m == NULL || offset_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *offset_out = 0ULL;
    if (m->layout_kind == (uint8_t)LP_LAYOUT_TILED_BLOCKED) {
        return LITENPU_ERR_UNSUPPORTED_OP;
    }
    if (out_w == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    flat = (uint64_t)h * (uint64_t)out_w + (uint64_t)w;
    switch (bcast_code) {
    case 0u:
        if (col >= m->cols) {
            return LITENPU_ERR_BOUNDS;
        }
        rc = lp_layout_mul_u64(flat, (uint64_t)m->row_pitch_bytes, &off);
        if (rc != LITENPU_OK) {
            return rc;
        }
        return lp_layout_add_u64(off,
                                 (uint64_t)col * (uint64_t)m->elem_bytes,
                                 offset_out);
    case 1u:
        if (col >= m->cols) {
            return LITENPU_ERR_BOUNDS;
        }
        *offset_out = (uint64_t)col * (uint64_t)m->elem_bytes;
        return LITENPU_OK;
    case 2u:
        return lp_layout_mul_u64(flat, (uint64_t)m->row_pitch_bytes, offset_out);
    case 3u:
        *offset_out = 0ULL;
        return LITENPU_OK;
    default:
        return LITENPU_ERR_BAD_PLAN;
    }
}

int lp_layout_tile_count(
    uint32_t  padded_extent,
    uint32_t  tile_extent,
    uint32_t *tile_count_out)
{
    if (tile_count_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *tile_count_out = 0u;
    if (padded_extent == 0u || tile_extent == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if ((padded_extent % tile_extent) != 0u) {
        return LITENPU_ERR_BAD_PLAN;
    }
    *tile_count_out = padded_extent / tile_extent;
    return LITENPU_OK;
}

int lp_layout_tile_split(
    uint32_t  index,
    uint32_t  tile_extent,
    uint32_t *tile_index_out,
    uint32_t *lane_index_out)
{
    if (tile_index_out == NULL || lane_index_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *tile_index_out = 0u;
    *lane_index_out = 0u;
    if (tile_extent == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    *tile_index_out = index / tile_extent;
    *lane_index_out = index % tile_extent;
    return LITENPU_OK;
}

int lp_layout_pad_rows_2d(
    const uint8_t *src,
    uint32_t       src_row_pitch_bytes,
    uint32_t       rows,
    uint32_t       cols,
    uint8_t       *dst,
    uint32_t       dst_row_pitch_bytes,
    uint32_t       padded_rows,
    uint32_t       padded_cols,
    uint8_t        pad_byte)
{
    uint32_t eff_src_pitch;
    uint32_t r;

    if (src == NULL || dst == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (padded_rows < rows || padded_cols < cols) {
        return LITENPU_ERR_BOUNDS;
    }
    eff_src_pitch = (src_row_pitch_bytes == 0u) ? cols : src_row_pitch_bytes;
    if (eff_src_pitch < cols || dst_row_pitch_bytes < padded_cols) {
        return LITENPU_ERR_BOUNDS;
    }
    for (r = 0u; r < padded_rows; ++r) {
        uint8_t *drow = dst + (size_t)r * (size_t)dst_row_pitch_bytes;
        uint32_t c;
        if (r < rows) {
            const uint8_t *srow = src + (size_t)r * (size_t)eff_src_pitch;
            lp_bulk_move_u8(drow, srow, (size_t)cols);
        }
        c = (r < rows) ? cols : 0u;
        if (padded_cols > c) {
            lp_bulk_fill_u8(drow + c, pad_byte, (size_t)(padded_cols - c));
        }
    }
    return LITENPU_OK;
}
