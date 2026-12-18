/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 4 zero-allocation v6 package loader, typed plan views, admission
 * accounting, and relocation/binding application.
 *
 * Freestanding C99 discipline: no allocation, no POSIX/libc I/O, no mutable
 * global state, and no dynamic hooks/callbacks. All pointers returned in
 * `lp_loaded_package_t` point into the caller-owned package blob; no wire byte
 * is accessed via unaligned struct casts. Numeric constants/offsets come from
 * `litenpu_plan_contract_gen.h` via `litenpu_plan.h` / `litenpu_reloc.h`.
 *
 * Validation composition:
 *   - `lp_pkg_load_and_validate_ctx()` is the production runtime path: it calls
 *     the single-pass validator `lp_plan_validate_v6_package_ctx_diag()` with
 *     the explicit device validation context (`lp_plan_validation_context_t`),
 *     receiving the return code and structured diagnostics from one scan. That
 *     validator enforces the schema / directory / CRC / plan / geometry /
 *     feature gate plus all view-hardening checks (reserved flags, buffers
 *     accounting, tensor dimensions/tails/strides, layout kinds, quantization,
 *     steps/templates) and, when requested, every 64-byte template descriptor
 *     through the generated full-config contract evaluator
 *     (`lp_hwd_eval_desc_ex(..., LP_HWD_EVAL_FLAG_CHECK_CONFIG)`).
 *   - On success the loader only builds typed views into the validated package
 *     blob and computes model-resident/workspace accounting bytes; it never
 *     repeats validation checks. Low-level callers can select structural-only
 *     validation with a context whose `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`
 *     bit is clear.
 *   - Binding/relocation application is pure binding-time work: it validates
 *     `bo_slot -> {space_id, base_addr64, window_offset}` against template
 *     operand `AddrSpaceID`/`OP_SET_BASE` space metadata, enforces deterministic
 *     `OP_SET_BASE` precedence, and patches only validated width32/width64
 *     relocation targets. It never derives/rewrites stride, tail, quant,
 *     geometry, or descriptor semantics.
 *   - Admission computes immutable model-resident bytes (WEIGHTS/CONSTANT
 *     buffers + templates/reloc metadata) while excluding context workspace
 *     owner classes (INPUT/OUTPUT/ARENA/SCRATCH/UNSPECIFIED), and compares the
 *     plan on-chip requirement against the per-core on-chip capacity.
 */

#ifndef LITENPU_DRV_PLAN_LOADER_H
#define LITENPU_DRV_PLAN_LOADER_H

#include "litenpu_types.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel index used by diagnostic/status fields when a dimension does not apply. */
#ifndef LP_LOAD_INDEX_NONE
#define LP_LOAD_INDEX_NONE 0xFFFFFFFFu
#endif

/*
 * Structured load/admission/binding diagnostic.
 *   code                    : LITENPU_OK or negative LITENPU_ERR_*
 *   section_id              : offending package section id when applicable, else 0
 *   step_index              : offending step index or LP_LOAD_INDEX_NONE
 *   tile_index              : offending 64B template/tile index or LP_LOAD_INDEX_NONE
 *   field_offset            : package-relative byte offset of offending field when known, else 0
 *   expected / actual       : geometry field, feature mask, count, or numeric diagnostic
 *   required/available_*    : admission capacity diagnostics (bytes / on-chip bytes)
 */
typedef struct {
    int      code;
    uint16_t section_id;
    uint16_t reserved0;
    uint32_t step_index;
    uint32_t tile_index;
    uint32_t field_offset;
    uint64_t expected;
    uint64_t actual;
    uint64_t required_bytes;
    uint64_t available_bytes;
    uint32_t required_onchip_bytes;
    uint32_t available_onchip_bytes;
} lp_load_diag_t;

struct litenpu_plan_cache;

/*
 * Immutable views into a validated v6 package blob. All raw pointers reference
 * bytes in `pkg[0..pkg_bytes)`; counts are decoded from the plan header.
 * `plan_cache` is an optional model-owned immutable decoded plan cache
 * (NULL for standalone loader/validator views); typed read/decode helpers may
 * use it as an immutable fast path while retaining wire fallback semantics.
 */
typedef struct {
    const uint8_t      *pkg;
    uint32_t            pkg_bytes;
    lp_pkg_v6_header_t  header;
    lp_plan_header_t    plan;
    const uint8_t      *tensors_raw;
    uint32_t            tensor_count;
    const uint8_t      *steps_raw;
    uint32_t            step_count;
    const uint8_t      *waits_raw;
    uint32_t            waits_count;
    const uint8_t      *access_raw;
    uint32_t            access_count;
    const uint8_t      *stage_raw;
    uint32_t            stage_count;
    const uint8_t      *buffers_raw;
    uint32_t            buffer_count;
    const uint8_t      *templates_raw;
    uint32_t            templates_bytes;
    const uint8_t      *relocs_raw;
    uint32_t            reloc_count;
    const uint8_t      *names_raw;
    uint32_t            names_bytes;
    const uint8_t      *constants_raw;
    uint32_t            constants_bytes;
    uint64_t            model_resident_bytes;
    uint64_t            workspace_bytes;
    uint64_t            onchip_required_bytes;
    const struct litenpu_plan_cache *plan_cache;
} lp_loaded_package_t;

/*
 * Per-buffer-slot runtime binding record.
 *   valid         : nonzero when the slot has a live binding
 *   space_id      : logical AddrSpaceID 0..7 (7/ONCHIP is rejected for OP_SET_BASE)
 *   base_addr64   : bound 64-bit BASE_REG[space] or OP_SET_BASE base
 *   window_offset : slot offset within the bound space window (width32 patch base)
 */
typedef struct {
    uint8_t  valid;
    uint8_t  space_id;
    uint16_t reserved;
    uint64_t base_addr64;
    uint64_t window_offset;
    /* Signed bias applied ONLY to width-32 TILE field relocations. Direct-IO
     * overrides rebase slot-relative TILE offsets by `-slot_offsets[slot]`
     * instead of subtracting from `base_addr64`, which must remain a valid
     * backend token or DMA base. Width-64 OP_SET_BASE base patches do NOT
     * apply this bias: hardware/mock adds the patched TILE offset to the
     * OP_SET_BASE base, so the slot rebase must occur exactly once on the
     * TILE side. */
    int64_t  reloc_bias;
} lp_slot_binding_t;

/* Safe little-endian wire unpack helpers (no unaligned wire-struct casts). */
int lp_load_unpack_geometry(const uint8_t *raw, lp_hw_geometry_t *out);
int lp_load_unpack_header(const uint8_t *raw, lp_pkg_v6_header_t *out);
int lp_load_unpack_plan_header(const uint8_t *raw, lp_plan_header_t *out);
int lp_load_unpack_tensor(const uint8_t *raw, lp_tensor_desc_t *out);
int lp_load_unpack_buffer(const uint8_t *raw, lp_buffer_slot_t *out);
int lp_load_unpack_step(const uint8_t *raw, lp_step_t *out);
int lp_load_unpack_access(const uint8_t *raw, lp_access_t *out);
int lp_load_unpack_stage(const uint8_t *raw, lp_tile_stage_t *out);
int lp_load_unpack_reloc(const uint8_t *raw, lp_reloc_t *out);
int lp_load_unpack_compute_payload(const uint8_t *raw, lp_compute_payload_t *out);

/* Typed view accessors over a validated `lp_loaded_package_t`. */
int lp_load_read_geometry(const lp_loaded_package_t *loaded, lp_hw_geometry_t *out);
int lp_load_read_tensor(const lp_loaded_package_t *loaded, uint32_t index, lp_tensor_desc_t *out);
int lp_load_read_buffer(const lp_loaded_package_t *loaded, uint32_t index, lp_buffer_slot_t *out);
int lp_load_read_step(const lp_loaded_package_t *loaded, uint32_t index, lp_step_t *out);
int lp_load_read_waits(const lp_loaded_package_t *loaded, uint32_t index, uint32_t *out);
int lp_load_read_access(const lp_loaded_package_t *loaded, uint32_t index, lp_access_t *out);
int lp_load_read_stage(const lp_loaded_package_t *loaded, uint32_t index, lp_tile_stage_t *out);
int lp_load_read_reloc(const lp_loaded_package_t *loaded, uint32_t index, lp_reloc_t *out);
int lp_load_read_compute_payload(
    const lp_loaded_package_t *loaded,
    uint32_t                   step_index,
    lp_compute_payload_t      *out);

/*
 * Validate and load a v6 package with an explicit device validation context
 * (production runtime model-load path). The context must be non-NULL; geometry,
 * available features, dtype mask, on-chip capacity, and the
 * `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` flag drive the single-pass
 * validator `lp_plan_validate_v6_package_ctx_diag()` (including view-hardening
 * and optional full-config descriptor validation). Generated descriptor
 * evaluator errors map deterministically (see
 * `lp_plan_validation_context_t`):
 *   - EACCES / on-chip capacity -> LITENPU_ERR_ARENA_TOO_SMALL;
 *   - missing descriptor-required feature -> LITENPU_ERR_HW_CAPS_MISMATCH;
 *   - other EINVAL descriptor/config/span/dtype failures -> LITENPU_ERR_BAD_PACKAGE.
 * Diagnostics report the offending template descriptor section/tile (and owner
 * step where applicable). On failure `out` is zeroed; `diag` is initialized on
 * every call.
 */
int lp_pkg_load_and_validate_ctx(
    const void                        *pkg,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx,
    lp_loaded_package_t               *out,
    lp_load_diag_t                    *diag);

/*
 * Pure zero-allocation admission check:
 *   - model_resident_bytes > mem_total or > mem_free -> LITENPU_ERR_NO_MEM
 *     (diag.required_bytes / diag.available_bytes populated);
 *   - onchip_required_bytes > onchip_capacity -> LITENPU_ERR_ARENA_TOO_SMALL
 *     (diag.required_onchip_bytes / diag.available_onchip_bytes populated).
 * Context workspace bytes are intentionally not charged at model admission.
 */
int lp_pkg_check_admission(
    const lp_loaded_package_t *pkg,
    uint64_t                   mem_total,
    uint64_t                   mem_free,
    uint64_t                   onchip_capacity,
    lp_load_diag_t            *diag);

/*
 * Validate bindings and apply all package relocations to a writable copy of the
 * full TEMPLATES section (`template_size` must equal `pkg->templates_bytes`).
 *   - width32 TILE field relocs: target field AddrSpaceID from template
 *     `addr_space_cfg` must equal `slot_bindings[bo_slot].space_id`; patch value
 *     is `window_offset + bo_byte_offset + reloc_bias` (ABS_BASE uses
 *     `window_offset + reloc_bias`) and must fit in 32 bits. Field -> space
 *     mapping follows HW descriptor layout: in_base->in, weight_base->weight,
 *     epi_base->epi, out_base->out, in2_base->in2, in2_stride->lut (fused-LUT
 *     base pointer on `w15[17:15]`).
 *   - width64 OP_SET_BASE relocs: template opcode must be OP_SET_BASE, template
 *     space_id must be 0..6 and equal the bound slot space (ONCHIP/7 rejected);
 *     patch value is `base_addr64 + bo_byte_offset` (ABS_BASE uses
 *     `base_addr64`) with 64-bit overflow rejection. `reloc_bias` is
 *     intentionally NOT applied here: `base_addr64` is the preserved space
 *     base (caller BO token/DMA address), `bo_byte_offset` is any plan-declared
 *     BASE_PLUS_OFFSET window delta, and descendant width-32 TILE offsets
 *     already carry the direct-override rebase exactly once.
 *   - Missing/invalid bindings, space mismatch, target out-of-bounds, duplicate/
 *     overlapping/dangling relocs, and unresolved OP_SET_BASE precedence (a
 *     TILE descriptor using a space whose OP_SET_BASE template appears later)
 *     are rejected deterministically with LITENPU_ERR_BAD_PACKAGE.
 *   - Validation is two-phase: on any failure `template_copy` is left unchanged.
 */
int lp_binding_apply_relocs(
    uint8_t                   *template_copy,
    uint32_t                   template_size,
    const lp_loaded_package_t *pkg,
    const lp_slot_binding_t   *slot_bindings,
    uint32_t                   slot_binding_count,
    lp_load_diag_t            *diag);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_LOADER_H */
