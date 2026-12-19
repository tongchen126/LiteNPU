/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 execution-core error/diagnostic owner: per-core session/context
 * error-state formatting/query/clear helpers, public load-diagnostic init/name
 * helpers, and the single pure conversion helper that fills caller-provided
 * public `litenpu_load_diag_t` output on demand from internal admission
 * diagnostics (`lp_load_diag_t`). No public diagnostic snapshot is stored here.
 *
 * Zero OS/libc headers, zero direct malloc/free, and zero 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_exec_core.h"
#include "litenpu_exec_core_internal.h"
#include "litenpu_exec_error_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_exec_error_state_t) <= LITENPU_POOL_SESSION_SLOT_BYTES,
                      exec_error_state_fits_session_slot);

/* Freestanding String & Formatting Helpers ----------------------------------------------------- */

static size_t err_strlen(const char *s)
{
    size_t n = 0u;
    if (s == NULL) {
        return 0u;
    }
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

static void err_copy_str(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    if (dst == NULL || cap == 0u) {
        return;
    }
    if (src != NULL) {
        while (i + 1u < cap && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
    }
    dst[i] = '\0';
}

static void err_append_str(char *dst, size_t cap, const char *src)
{
    size_t pos;
    size_t i = 0u;
    if (dst == NULL || cap == 0u || src == NULL) {
        return;
    }
    pos = err_strlen(dst);
    while (pos + 1u < cap && src[i] != '\0') {
        dst[pos] = src[i];
        ++pos;
        ++i;
    }
    dst[pos] = '\0';
}

static void err_append_i32(char *dst, size_t cap, int32_t val)
{
    char tmp[16];
    uint32_t u;
    size_t n = 0u;
    size_t pos;

    if (dst == NULL || cap == 0u) {
        return;
    }
    pos = err_strlen(dst);
    if (val < 0) {
        if (pos + 1u < cap) {
            dst[pos++] = '-';
        }
        u = (uint32_t)(-(val + 1)) + 1u;
    } else {
        u = (uint32_t)val;
    }
    do {
        uint32_t q = u / 10u;
        uint32_t rem = u - (q * 10u);
        tmp[n++] = (char)('0' + rem);
        u = q;
    } while (u != 0u && n < sizeof(tmp));

    while (n > 0u && pos + 1u < cap) {
        dst[pos++] = tmp[--n];
    }
    dst[pos] = '\0';
}

/* Error State Owner API ------------------------------------------------------------------------ */

size_t litenpu_exec_error_state_size(void)
{
    return sizeof(struct litenpu_exec_error_state);
}

litenpu_exec_error_state_t *litenpu_exec_error_state_init(void *storage)
{
    litenpu_exec_error_state_t *state = (litenpu_exec_error_state_t *)storage;

    if (state == NULL) {
        return NULL;
    }
    litenpu_drv_memzero(state, sizeof(*state));
    litenpu_drv_spin_init(&state->err_spin);
    return state;
}

/* Caller-zeroed core arena init (avoids re-zeroing storage already cleared by
 * the core block allocation path). */
litenpu_exec_error_state_t *litenpu_exec_error_state_init_zeroed(void *storage)
{
    litenpu_exec_error_state_t *state = (litenpu_exec_error_state_t *)storage;

    if (state == NULL) {
        return NULL;
    }
    litenpu_drv_spin_init(&state->err_spin);
    return state;
}

void litenpu_exec_error_session_set(
    litenpu_exec_core_t *core, const char *msg, int32_t rc)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return;
    }
    state = litenpu_exec_core_state_error(core);
    if (state == NULL) {
        return;
    }
    err_copy_str(state->last_error, sizeof(state->last_error), msg);
    if (rc != LITENPU_OK) {
        err_append_str(state->last_error, sizeof(state->last_error), " (rc=");
        err_append_i32(state->last_error, sizeof(state->last_error), rc);
        err_append_str(state->last_error, sizeof(state->last_error), ")");
    }
}

void litenpu_exec_error_session_clear(litenpu_exec_core_t *core)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return;
    }
    state = litenpu_exec_core_state_error(core);
    if (state != NULL) {
        state->last_error[0] = '\0';
    }
}

const char *litenpu_exec_error_session_get(const litenpu_exec_core_t *core)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return "";
    }
    state = litenpu_exec_core_state_error(core);
    return (state != NULL) ? state->last_error : "";
}

bool litenpu_exec_error_session_is_empty(const litenpu_exec_core_t *core)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return true;
    }
    state = litenpu_exec_core_state_error(core);
    return (state == NULL || state->last_error[0] == '\0') ? true : false;
}

void litenpu_exec_error_context_set(
    litenpu_exec_core_t *core, const char *msg, int32_t rc)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return;
    }
    state = litenpu_exec_core_state_error(core);
    if (state == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&state->err_spin);
    err_copy_str(state->ctx_last_error, sizeof(state->ctx_last_error), msg);
    if (rc != LITENPU_OK) {
        err_append_str(state->ctx_last_error, sizeof(state->ctx_last_error), " (rc=");
        err_append_i32(state->ctx_last_error, sizeof(state->ctx_last_error), rc);
        err_append_str(state->ctx_last_error, sizeof(state->ctx_last_error), ")");
    }
    litenpu_drv_spin_unlock(&state->err_spin);
}

void litenpu_exec_error_context_clear(litenpu_exec_core_t *core)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return;
    }
    state = litenpu_exec_core_state_error(core);
    if (state == NULL) {
        return;
    }
    litenpu_drv_spin_lock(&state->err_spin);
    state->ctx_last_error[0] = '\0';
    litenpu_drv_spin_unlock(&state->err_spin);
}

void litenpu_exec_error_context_from_session(
    litenpu_exec_core_t *core, const char *fallback_msg, int32_t rc)
{
    litenpu_exec_error_state_t *state;
    const char *se;

    if (core == NULL) {
        return;
    }
    state = litenpu_exec_core_state_error(core);
    if (state == NULL) {
        return;
    }
    se = (state->last_error[0] != '\0') ? state->last_error : NULL;
    litenpu_drv_spin_lock(&state->err_spin);
    if (se != NULL && se[0] != '\0') {
        err_copy_str(state->ctx_last_error, sizeof(state->ctx_last_error), se);
    } else {
        err_copy_str(state->ctx_last_error, sizeof(state->ctx_last_error), fallback_msg);
        if (rc != LITENPU_OK) {
            err_append_str(state->ctx_last_error, sizeof(state->ctx_last_error), " (rc=");
            err_append_i32(state->ctx_last_error, sizeof(state->ctx_last_error), rc);
            err_append_str(state->ctx_last_error, sizeof(state->ctx_last_error), ")");
        }
    }
    litenpu_drv_spin_unlock(&state->err_spin);
}

const char *litenpu_exec_error_context_get(const litenpu_exec_core_t *core)
{
    litenpu_exec_error_state_t *state;

    if (core == NULL) {
        return "";
    }
    state = litenpu_exec_core_state_error(core);
    return (state != NULL) ? state->ctx_last_error : "";
}

/* Public Load/Admission Diagnostic Helpers & Single Conversion Owner --------------------------- */

void litenpu_load_diag_init(litenpu_load_diag_t *diag)
{
    if (diag == NULL) {
        return;
    }
    litenpu_drv_memzero(diag, sizeof(*diag));
    diag->code  = LITENPU_OK;
    diag->cause = LITENPU_LOAD_DIAG_CAUSE_NONE;
}

const char *litenpu_load_diag_cause_name(litenpu_load_diag_cause_t cause)
{
    switch (cause) {
    case LITENPU_LOAD_DIAG_CAUSE_NONE:
        return "none";
    case LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT:
        return "invalid_argument";
    case LITENPU_LOAD_DIAG_CAUSE_PACKAGE:
        return "package";
    case LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH:
        return "hw_caps_mismatch";
    case LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM:
        return "device_oom";
    case LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM:
        return "onchip_oom";
    case LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED:
        return "pool_exhausted";
    case LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL:
        return "arena_too_small";
    case LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC:
        return "host_alloc";
    case LITENPU_LOAD_DIAG_CAUSE_BACKEND:
        return "backend";
    case LITENPU_LOAD_DIAG_CAUSE_OTHER:
    default:
        return "other";
    }
}

static litenpu_load_diag_cause_t err_classify_cause(
    const litenpu_load_diag_t *diag,
    int                        rc,
    litenpu_device_t          *dev)
{
    if (rc == LITENPU_OK) {
        return LITENPU_LOAD_DIAG_CAUSE_NONE;
    }
    if ((diag->required_onchip_bytes != 0u) ||
        (diag->available_onchip_bytes != 0u)) {
        return LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM;
    }
    switch (rc) {
    case LITENPU_ERR_HW_CAPS_MISMATCH:
        return LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH;
    case LITENPU_ERR_POOL_EXHAUSTED:
        return LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED;
    case LITENPU_ERR_ARENA_TOO_SMALL:
        return LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL;
    case LITENPU_ERR_NO_MEM: {
        litenpu_device_info_t info;
        if (diag->required_bytes == 0ULL && diag->available_bytes == 0ULL) {
            return LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
        }
        if (diag->available_bytes != 0ULL &&
            diag->available_bytes < diag->required_bytes) {
            return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        }
        if (diag->available_bytes == 0ULL && diag->required_bytes != 0ULL) {
            litenpu_drv_memzero(&info, sizeof(info));
            if (dev != NULL &&
                litenpu_get_device_info(dev, &info) == LITENPU_OK &&
                info.mem_free_bytes >= diag->required_bytes) {
                return LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC;
            }
            return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
        }
        return LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM;
    }
    case LITENPU_ERR_BAD_MAGIC:
    case LITENPU_ERR_BAD_ABI:
    case LITENPU_ERR_PKG_TRUNCATED:
    case LITENPU_ERR_CRC_MISMATCH:
    case LITENPU_ERR_BAD_PACKAGE:
    case LITENPU_ERR_BAD_PLAN:
    case LITENPU_ERR_PLAN_COUNT:
        return LITENPU_LOAD_DIAG_CAUSE_PACKAGE;
    case LITENPU_ERR_NULL_PTR:
    case LITENPU_ERR_INVALID_ARG:
    case LITENPU_ERR_ALIGNMENT:
    case LITENPU_ERR_BOUNDS:
    case LITENPU_ERR_UNSUPPORTED_OP:
    case LITENPU_ERR_UNSUPPORTED_DTYPE:
        return LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT;
    case LITENPU_ERR_HAL_DMA:
    case LITENPU_ERR_HAL_CFG:
    case LITENPU_ERR_HAL_TIMEOUT:
    case LITENPU_ERR_IO:
    case LITENPU_ERR_BACKEND:
        return LITENPU_LOAD_DIAG_CAUSE_BACKEND;
    default:
        return LITENPU_LOAD_DIAG_CAUSE_OTHER;
    }
}

void litenpu_exec_error_load_diag_convert(
    litenpu_load_diag_t       *out,
    const lp_load_diag_t      *in,
    int32_t                    rc,
    litenpu_load_diag_cause_t  cause_override,
    litenpu_device_t          *dev)
{
    if (out == NULL) {
        return;
    }
    litenpu_load_diag_init(out);
    out->code = rc;
    if (in != NULL) {
        out->section_id             = in->section_id;
        out->reserved0              = in->reserved0;
        out->step_index             = in->step_index;
        out->tile_index             = in->tile_index;
        out->field_offset           = in->field_offset;
        out->expected               = in->expected;
        out->actual                 = in->actual;
        out->required_bytes         = in->required_bytes;
        out->available_bytes        = in->available_bytes;
        out->required_onchip_bytes  = in->required_onchip_bytes;
        out->available_onchip_bytes = in->available_onchip_bytes;
    }
    if (rc == LITENPU_OK) {
        out->cause = LITENPU_LOAD_DIAG_CAUSE_NONE;
    } else if (cause_override != LITENPU_LOAD_DIAG_CAUSE_NONE) {
        out->cause = cause_override;
    } else {
        out->cause = err_classify_cause(out, rc, dev);
    }
}
