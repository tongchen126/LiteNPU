/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Private cross-submodule declarations shared by the five v6 package
 * validator translation units (`driver/common/litenpu_plan_validator.c`,
 * `litenpu_plan_validator_plan.c`, `litenpu_plan_validator_reloc.c`,
 * `litenpu_plan_validator_payload.c`, and
 * `litenpu_plan_validator_hardening.c`). Declaration-only narrow helpers; no
 * function bodies, static inline logic, struct definitions, or mutable globals.
 * Not part of the public driver API.
 */

#ifndef LITENPU_DRV_PLAN_VALIDATOR_INTERNAL_H
#define LITENPU_DRV_PLAN_VALIDATOR_INTERNAL_H

#include "litenpu_types.h"

#include "litenpu_plan.h"
#include "litenpu_plan_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Plan Submodule Raw Validation Helpers (implemented in litenpu_plan_validator_plan.c) ---------- */

int lp_pv_validate_waits_raw(
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    const uint8_t  *waits_raw,
    uint32_t        waits_count,
    uint32_t        steps_off,
    lp_load_diag_t *diag);

int lp_pv_validate_access_conflicts_raw(
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    const uint8_t  *waits_raw,
    uint32_t        waits_count,
    const uint8_t  *access_raw,
    uint32_t        access_count,
    const uint8_t  *buffers_raw,
    uint32_t        buffer_count,
    uint32_t        steps_off,
    lp_load_diag_t *diag);

int lp_pv_validate_tile_loop_raw(
    const lp_step_t *step,
    uint32_t         step_index,
    const uint8_t   *stage_raw,
    uint32_t         total_stages,
    const uint8_t   *access_raw,
    uint32_t         total_access,
    const uint8_t   *buffers_raw,
    uint32_t         buffer_count,
    int              have_buffers,
    uint32_t         steps_off,
    lp_load_diag_t  *diag);

int lp_pv_validate_source_op(uint32_t value, uint32_t source_op_count);

int lp_pv_validate_name_ref(uint32_t value, uint32_t name_count);

/* Relocation Submodule Raw Validation Helpers (implemented in litenpu_plan_validator_reloc.c) -- */

int lp_pv_validate_relocs_raw(
    const uint8_t  *relocs_raw,
    uint32_t        reloc_count,
    const uint8_t  *steps_raw,
    uint32_t        step_count,
    uint32_t        buffer_count,
    const uint8_t  *templates_raw,
    uint32_t        templates_size,
    uint32_t        steps_off,
    uint32_t        relocs_off,
    lp_load_diag_t *diag);

uint32_t lp_pv_owner_step_for_template(
    const uint8_t *steps_raw,
    uint32_t       step_count,
    uint32_t       template_off);

/* Payload Submodule Validation Helper (implemented in litenpu_plan_validator_payload.c) -------- */

int lp_pv_validate_constants_payload(
    const uint8_t       *constants_raw,
    uint32_t             constants_size,
    uint32_t             constants_off,
    const lp_plan_header_t *ph,
    const uint8_t       *steps_raw,
    uint32_t             step_count,
    uint32_t             steps_off,
    const uint8_t       *buffers_raw,
    uint32_t             buffer_count,
    uint32_t             templates_size,
    lp_load_diag_t      *diag);

/* Hardening Submodule Helper (implemented in litenpu_plan_validator_hardening.c) ---------------- */

int lp_pv_validate_load_hardening(
    const uint8_t *buffers_raw,
    uint32_t       buffer_count,
    uint32_t       buffers_off,
    uint32_t       templates_size,
    uint32_t       reloc_count,
    const uint8_t *tensors_raw,
    uint32_t       tensor_count,
    uint32_t       tensors_off,
    lp_load_diag_t *diag);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_VALIDATOR_INTERNAL_H */
