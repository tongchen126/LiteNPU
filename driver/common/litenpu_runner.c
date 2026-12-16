/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 L3 v6-only Model Runner (Phase 4 metadata/load
 * boundary). Package load/validation uses the RT1 v6 loader
 * (`lp_pkg_load_and_validate` + `lp_pkg_check_admission`) and the immutable
 * v6 views/V6IoRecords. Production v6 plan execution/context/scheduler/BO
 * ownership is Phase 5; all execution entry points return
 * `LITENPU_ERR_UNSUPPORTED_OP` deterministically in Phase 4.
 *
 * Zero OS/POSIX/libc headers, zero direct `malloc`/`free`/`sbrk`, and zero
 * 64-bit `/` or `%`.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"
#include "litenpu_runner.h"

/* Static Bare-Metal Pool Capacities ------------------------------------------------------------ */

#if defined(LITENPU_PROFILE_BAREMETAL) && (LITENPU_PROFILE_BAREMETAL > 0)
#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  1u
#endif
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_SLOTS
#define LITENPU_RUNNER_STATIC_MAX_SLOTS  4u
#endif

#ifndef LITENPU_RUNNER_STATIC_MAX_IO
#define LITENPU_RUNNER_STATIC_MAX_IO     32u
#endif

#define LITENPU_RUNNER_DEFAULT_TIMEOUT_MS 5000u

struct litenpu_runner {
    litenpu_device_t               *dev;
    litenpu_runner_cfg_t            cfg;
    litenpu_core_caps_t             caps;
    uint32_t                        effective_core;
    uint32_t                        num_cores;

    /* Immutable v6 package views + LCP2 metadata (Phase 5 executor input). */
    lp_loaded_package_t             loaded;
    litenpu_v6_constants_header_t   constants_meta;
    lp_load_diag_t                  load_diag;
    const uint8_t                  *pkg_blob;
    uint8_t                        *owned_blob;

    /* v6-derived model metadata. */
    uint32_t                        num_layers;
    uint32_t                        num_steps;
    uint32_t                        source_op_count;
    uint32_t                        hw_layers;
    uint32_t                        cpu_fallback_layers;
    uint32_t                        required_features;
    uint64_t                        total_arena_bytes;
    uint64_t                        total_onchip_bytes;
    uint64_t                        workspace_bytes;
    uint64_t                        model_resident_bytes;
    uint64_t                        onchip_required_bytes;

    /* v6 V6IoRecord-derived descriptors. */
    litenpu_io_info_t              *inputs;
    uint32_t                        num_inputs;
    litenpu_io_info_t              *outputs;
    uint32_t                        num_outputs;
    litenpu_io_info_t               static_inputs[LITENPU_RUNNER_STATIC_MAX_IO];
    litenpu_io_info_t               static_outputs[LITENPU_RUNNER_STATIC_MAX_IO];
    void                           *heap_inputs;
    void                           *heap_outputs;

    int32_t                         static_slot;
    bool                            owns_heap_runner;
};

/* Static Bare-Metal Runner Pool ---------------------------------------------------------------- */

static uint32_t              g_runner_pool_spin = 0u;
static struct litenpu_runner g_static_runners[LITENPU_RUNNER_STATIC_MAX_SLOTS];
static uint8_t               g_static_runner_used[LITENPU_RUNNER_STATIC_MAX_SLOTS];

/* Freestanding Host Allocation & String/CRC Helpers ------------------------------------------- */

static void *runner_host_alloc(litenpu_device_t *dev, size_t size, size_t align)
{
    if (dev == NULL || dev->hooks.host_alloc == NULL || size == 0u) {
        return NULL;
    }
    return dev->hooks.host_alloc(dev->hooks.user_ctx, size, align);
}

static void runner_host_free(litenpu_device_t *dev, void *ptr)
{
    if (dev != NULL && dev->hooks.host_free != NULL && ptr != NULL) {
        dev->hooks.host_free(dev->hooks.user_ctx, ptr);
    }
}

static int32_t runner_claim_static_slot(void)
{
    uint32_t i;
    int32_t  found = -1;

    litenpu_drv_spin_lock(&g_runner_pool_spin);
    for (i = 0u; i < LITENPU_RUNNER_STATIC_MAX_SLOTS; ++i) {
        if (g_static_runner_used[i] == 0u) {
            g_static_runner_used[i] = 1u;
            found = (int32_t)i;
            break;
        }
    }
    litenpu_drv_spin_unlock(&g_runner_pool_spin);
    return found;
}

static void runner_release_static_slot(int32_t slot)
{
    if (slot < 0 || (uint32_t)slot >= LITENPU_RUNNER_STATIC_MAX_SLOTS) {
        return;
    }
    litenpu_drv_spin_lock(&g_runner_pool_spin);
    g_static_runner_used[(uint32_t)slot] = 0u;
    litenpu_drv_spin_unlock(&g_runner_pool_spin);
}

static const uint32_t g_runner_crc32_nibble_tbl[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t litenpu_runner_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t   i;

    if (data == NULL || len == 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t b = data[i];
        crc = (crc >> 4) ^ g_runner_crc32_nibble_tbl[(crc ^ b) & 0x0Fu];
        crc = (crc >> 4) ^ g_runner_crc32_nibble_tbl[(crc ^ (uint32_t)(b >> 4)) & 0x0Fu];
    }
    return ~crc;
}

static void runner_io_info_from_v6(
    const litenpu_v6_io_record_t *rec,
    litenpu_io_info_t            *out)
{
    uint32_t i;
    litenpu_drv_memzero(out, sizeof(*out));
    out->direction        = rec->direction;
    out->dtype            = rec->dtype;
    out->zp               = rec->zp;
    out->ndim             = rec->ndim;
    out->arena_offset     = rec->arena_offset;
    out->byte_size        = rec->byte_size;
    out->row_stride_bytes = rec->row_stride_bytes;
    out->scale            = rec->scale;
    for (i = 0u; i < 4u; ++i) {
        out->shape[i] = rec->shape[i];
    }
    for (i = 0u; i < 24u && rec->name[i] != '\0'; ++i) {
        out->name[i] = rec->name[i];
    }
    out->name[24]          = '\0';
    out->layout            = rec->layout;
    out->prepack_kind      = rec->prepack_kind;
    out->prepack_pad_value = rec->prepack_pad_value;
}

/* Public Default Config, Size & IEEE 802.3 CRC32 ----------------------------------------------- */

void litenpu_runner_cfg_init_default(litenpu_runner_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    litenpu_drv_memzero(cfg, sizeof(*cfg));
    cfg->fallback_policy  = LITENPU_FALLBACK_AUTO_CPU;
    cfg->preferred_core   = LITENPU_CORE_ANY;
    cfg->timeout_ms       = LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    cfg->enable_hw_baking = true;
}

size_t litenpu_runner_struct_size(void)
{
    return sizeof(struct litenpu_runner);
}

/* v6-Only Runner Lifecycle & Introspection ---------------------------------------------------- */

int litenpu_runner_create(
    litenpu_device_t           *dev,
    const void                 *pkg_blob,
    size_t                      pkg_bytes,
    const litenpu_runner_cfg_t *cfg,
    litenpu_runner_t          **runner_out)
{
    litenpu_runner_cfg_t eff_cfg;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    lp_load_diag_t      diag;
    litenpu_core_caps_t caps;
    litenpu_v6_io_record_t rec;
    uint32_t core_id = 0u;
    uint32_t num_cores;
    uint32_t io_cnt;
    uint32_t n_in = 0u;
    uint32_t n_out = 0u;
    uint32_t hw_layers = 0u;
    uint32_t cpu_layers = 0u;
    uint32_t i;
    litenpu_runner_t *r = NULL;
    int32_t static_slot = -1;
    int rc;

    if (dev == NULL || pkg_blob == NULL || runner_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *runner_out = NULL;
#if defined(__SIZEOF_SIZE_T__) && (__SIZEOF_SIZE_T__ > 4)
    if (pkg_bytes > (size_t)0xFFFFFFFFu) {
        return LITENPU_ERR_BOUNDS;
    }
#endif

    if (cfg != NULL) {
        litenpu_drv_memcpy(&eff_cfg, cfg, sizeof(eff_cfg));
    } else {
        litenpu_runner_cfg_init_default(&eff_cfg);
    }
    if (eff_cfg.timeout_ms == 0u) {
        eff_cfg.timeout_ms = (dev->default_timeout_ms != 0u)
            ? dev->default_timeout_ms
            : LITENPU_RUNNER_DEFAULT_TIMEOUT_MS;
    }

    num_cores = litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    if (eff_cfg.preferred_core != LITENPU_CORE_ANY &&
        eff_cfg.preferred_core >= num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }

    litenpu_drv_memzero(&loaded, sizeof(loaded));
    litenpu_drv_memzero(&cmeta, sizeof(cmeta));
    litenpu_drv_memzero(&diag, sizeof(diag));
    litenpu_drv_memzero(&caps, sizeof(caps));
    rc = litenpu_drv_v6_load_for_device(
        dev,
        pkg_blob,
        pkg_bytes,
        eff_cfg.preferred_core,
        &loaded,
        &caps,
        &core_id,
        &diag
    );
    if (rc != LITENPU_OK) {
        return rc;
    }

    rc = litenpu_v6_parse_constants_header(&loaded, &cmeta);
    if (rc != LITENPU_OK) {
        return rc;
    }
    io_cnt = cmeta.io_records_size / LITENPU_V6_IO_RECORD_BYTES;
    for (i = 0u; i < io_cnt; ++i) {
        rc = litenpu_v6_read_io_record(&loaded, &cmeta, i, &rec);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
            ++n_in;
        } else if (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
            ++n_out;
        } else if (rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            ++n_in;
            ++n_out;
        }
    }
    if (io_cnt == 0u) {
        if (loaded.plan.num_inputs != 0u || loaded.plan.num_outputs != 0u) {
            return LITENPU_ERR_BAD_PACKAGE;
        }
    } else if (n_in != loaded.plan.num_inputs || n_out != loaded.plan.num_outputs) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    for (i = 0u; i < loaded.plan.step_count; ++i) {
        lp_step_t step;
        rc = lp_load_read_step(&loaded, i, &step);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (step.kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            ++hw_layers;
        } else {
            ++cpu_layers;
        }
    }

    if (dev->hooks.host_alloc != NULL) {
        r = (litenpu_runner_t *)runner_host_alloc(dev, sizeof(struct litenpu_runner), 64u);
        if (r == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = true;
        r->static_slot      = -1;
    } else {
        static_slot = runner_claim_static_slot();
        if (static_slot < 0) {
            return LITENPU_ERR_POOL_EXHAUSTED;
        }
        r = &g_static_runners[(uint32_t)static_slot];
        litenpu_drv_memzero(r, sizeof(*r));
        r->owns_heap_runner = false;
        r->static_slot      = static_slot;
    }

    r->dev            = dev;
    r->cfg            = eff_cfg;
    r->caps           = caps;
    r->effective_core = core_id;
    r->num_cores      = num_cores;
    r->load_diag      = diag;
    r->constants_meta = cmeta;
    r->num_layers     = loaded.plan.step_count;
    r->num_steps      = loaded.plan.step_count;
    r->source_op_count = loaded.plan.source_op_count;
    r->hw_layers      = hw_layers;
    r->cpu_fallback_layers = cpu_layers;
    r->required_features   = loaded.header.required_features;
    r->total_arena_bytes   = loaded.plan.total_arena_bytes;
    r->total_onchip_bytes  = loaded.plan.total_onchip_bytes;
    r->workspace_bytes     = loaded.workspace_bytes;
    r->model_resident_bytes = loaded.model_resident_bytes;
    r->onchip_required_bytes = loaded.onchip_required_bytes;
    r->num_inputs          = n_in;
    r->num_outputs         = n_out;

    if (dev->hooks.host_alloc != NULL) {
        r->owned_blob = (uint8_t *)runner_host_alloc(
            dev,
            (size_t)loaded.pkg_bytes,
            (size_t)LITENPU_ALIGN_BYTES
        );
        if (r->owned_blob == NULL) {
            litenpu_runner_destroy(r);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memcpy(r->owned_blob, pkg_blob, (size_t)loaded.pkg_bytes);
        litenpu_v6_rebase_views(&loaded, r->owned_blob);
        r->pkg_blob = r->owned_blob;
    } else {
        r->pkg_blob = (const uint8_t *)pkg_blob;
    }
    r->loaded = loaded;

    if (n_in <= LITENPU_RUNNER_STATIC_MAX_IO &&
        n_out <= LITENPU_RUNNER_STATIC_MAX_IO) {
        r->inputs  = r->static_inputs;
        r->outputs = r->static_outputs;
        litenpu_drv_memzero(r->inputs, sizeof(r->static_inputs));
        litenpu_drv_memzero(r->outputs, sizeof(r->static_outputs));
    } else if (dev->hooks.host_alloc != NULL) {
        size_t in_cap  = (n_in  > 0u) ? (size_t)n_in  : 1u;
        size_t out_cap = (n_out > 0u) ? (size_t)n_out : 1u;
        r->heap_inputs = runner_host_alloc(dev, in_cap * sizeof(litenpu_io_info_t), 16u);
        r->heap_outputs = runner_host_alloc(dev, out_cap * sizeof(litenpu_io_info_t), 16u);
        if (r->heap_inputs == NULL || r->heap_outputs == NULL) {
            litenpu_runner_destroy(r);
            return LITENPU_ERR_NO_MEM;
        }
        litenpu_drv_memzero(r->heap_inputs, in_cap * sizeof(litenpu_io_info_t));
        litenpu_drv_memzero(r->heap_outputs, out_cap * sizeof(litenpu_io_info_t));
        r->inputs  = (litenpu_io_info_t *)r->heap_inputs;
        r->outputs = (litenpu_io_info_t *)r->heap_outputs;
    } else {
        litenpu_runner_destroy(r);
        return LITENPU_ERR_POOL_EXHAUSTED;
    }

    if (io_cnt > 0u) {
        uint32_t in_idx = 0u;
        uint32_t out_idx = 0u;
        for (i = 0u; i < io_cnt; ++i) {
            rc = litenpu_v6_read_io_record(&r->loaded, &r->constants_meta, i, &rec);
            if (rc != LITENPU_OK) {
                litenpu_runner_destroy(r);
                return rc;
            }
            if (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT) {
                runner_io_info_from_v6(&rec, &r->inputs[in_idx++]);
            } else if (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT) {
                runner_io_info_from_v6(&rec, &r->outputs[out_idx++]);
            } else if (rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                runner_io_info_from_v6(&rec, &r->inputs[in_idx++]);
                runner_io_info_from_v6(&rec, &r->outputs[out_idx++]);
            }
        }
    }

    *runner_out = r;
    return LITENPU_OK;
}

void litenpu_runner_destroy(litenpu_runner_t *runner)
{
    litenpu_device_t *dev;
    bool              owns_heap;
    int32_t           slot;

    if (runner == NULL) {
        return;
    }
    dev       = runner->dev;
    owns_heap = runner->owns_heap_runner;
    slot      = runner->static_slot;

    if (dev != NULL && dev->hooks.host_free != NULL) {
        if (runner->owned_blob != NULL) {
            runner_host_free(dev, runner->owned_blob);
        }
        if (runner->heap_inputs != NULL) {
            runner_host_free(dev, runner->heap_inputs);
        }
        if (runner->heap_outputs != NULL) {
            runner_host_free(dev, runner->heap_outputs);
        }
    }

    litenpu_drv_memzero(runner, sizeof(*runner));
    if (owns_heap && dev != NULL && dev->hooks.host_free != NULL) {
        runner_host_free(dev, runner);
    } else if (slot >= 0) {
        runner_release_static_slot(slot);
    }
}

uint32_t litenpu_runner_num_inputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_inputs : 0u;
}

uint32_t litenpu_runner_num_outputs(const litenpu_runner_t *runner)
{
    return (runner != NULL) ? runner->num_outputs : 0u;
}

int litenpu_runner_get_input_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_inputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->inputs[idx], sizeof(*out));
    return LITENPU_OK;
}

int litenpu_runner_get_output_info(
    const litenpu_runner_t *runner,
    uint32_t                idx,
    litenpu_io_info_t      *out)
{
    if (runner == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (idx >= runner->num_outputs) {
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memcpy(out, &runner->outputs[idx], sizeof(*out));
    return LITENPU_OK;
}

int litenpu_runner_get_pkg_summary(
    const litenpu_runner_t *runner,
    uint32_t               *num_layers_out,
    uint32_t               *hw_layers_out,
    uint32_t               *cpu_layers_out,
    uint32_t               *arena_bytes_out)
{
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (num_layers_out != NULL) {
        *num_layers_out = runner->num_layers;
    }
    if (hw_layers_out != NULL) {
        *hw_layers_out = runner->hw_layers;
    }
    if (cpu_layers_out != NULL) {
        *cpu_layers_out = runner->cpu_fallback_layers;
    }
    if (arena_bytes_out != NULL) {
        *arena_bytes_out = (runner->total_arena_bytes > 0xFFFFFFFFULL)
            ? 0xFFFFFFFFu
            : (uint32_t)runner->total_arena_bytes;
    }
    return LITENPU_OK;
}

uint32_t litenpu_runner_num_arena_slots(const litenpu_runner_t *runner)
{
    (void)runner;
    /* Phase 5 context workspace/arena BO ownership is not implemented in Phase 4. */
    return 0u;
}

bool litenpu_runner_is_pure_hw_single_seg(const litenpu_runner_t *runner)
{
    (void)runner;
    /* Phase 4 has no production v6 executor; Phase 5 classifies/bakes execution plans. */
    return false;
}

/* Phase 4 Execution Placeholders (Production v6 Executor Owned by Phase 5) --------------------- */

static void runner_zero_stats(litenpu_run_stats_t *stats_out)
{
    if (stats_out != NULL) {
        litenpu_drv_memzero(stats_out, sizeof(*stats_out));
    }
}

int litenpu_runner_run_multi(
    litenpu_runner_t          *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    litenpu_run_stats_t       *stats_out)
{
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((num_inputs > 0u && inputs == NULL) || (num_outputs > 0u && outputs == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }
    runner_zero_stats(stats_out);
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_run(
    litenpu_runner_t    *runner,
    const void          *in_data,
    size_t               in_bytes,
    void                *out_data,
    size_t               out_bytes,
    litenpu_run_stats_t *stats_out)
{
    (void)in_data;
    (void)in_bytes;
    (void)out_data;
    (void)out_bytes;
    if (runner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    runner_zero_stats(stats_out);
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_prepare_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    (void)slot_idx;
    (void)inputs;
    (void)num_inputs;
    (void)outputs;
    (void)num_outputs;
    (void)flags;
    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_finish_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    uint64_t                hw_cyc,
    uint64_t                stl_cyc,
    litenpu_run_stats_t    *stats_out)
{
    (void)hw_cyc;
    (void)stl_cyc;
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    runner_zero_stats(stats_out);
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_submit_async(
    litenpu_runner_t          *runner,
    uint32_t                   slot_idx,
    const litenpu_runner_in_t *inputs,
    uint32_t                   num_inputs,
    litenpu_runner_out_t      *outputs,
    uint32_t                   num_outputs,
    uint32_t                   flags,
    litenpu_runner_async_t    *req_out)
{
    (void)slot_idx;
    (void)inputs;
    (void)num_inputs;
    (void)outputs;
    (void)num_outputs;
    (void)flags;
    if (runner == NULL || req_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(req_out, sizeof(*req_out));
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_poll_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req)
{
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_wait_async(
    litenpu_runner_t       *runner,
    litenpu_runner_async_t *req,
    litenpu_run_stats_t    *stats_out)
{
    if (runner == NULL || req == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    runner_zero_stats(stats_out);
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int litenpu_runner_run_batch_bo(
    litenpu_runner_t    *runner,
    litenpu_bo_t        *in_bo,
    uint32_t             in_frame_stride,
    litenpu_bo_t        *out_bo,
    uint32_t             out_frame_stride,
    uint32_t             batch_size,
    uint32_t             flags,
    litenpu_run_stats_t *stats_out)
{
    (void)in_frame_stride;
    (void)out_frame_stride;
    (void)batch_size;
    (void)flags;
    if (runner == NULL || in_bo == NULL || out_bo == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    runner_zero_stats(stats_out);
    return LITENPU_ERR_UNSUPPORTED_OP;
}

/* v6 V6IoRecord Input-Prepack Row Copy Helper -------------------------------------------------- */

void litenpu_drv_prepack_rows_u8(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t       rows,
    uint32_t       logical_ch,
    uint32_t       row_stride,
    uint8_t        pad_value)
{
    uintptr_t s_base = (uintptr_t)src;
    uintptr_t d_base = (uintptr_t)dst;
    uint32_t  ri;

    if (src == NULL || dst == NULL || rows == 0u || logical_ch == 0u ||
        row_stride < logical_ch) {
        return;
    }
    /* Same two-phase overlap-safe algorithm as the raw runtime helper: forward-copy rows whose
     * destination starts at/below the source, backward-copy the remainder, then fill padding. */
    for (ri = 0u; ri < rows; ++ri) {
        size_t    s_off = (size_t)ri * (size_t)logical_ch;
        size_t    d_off = (size_t)ri * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row > s_row) {
            break;
        }
        if (d_row != s_row) {
            for (k = 0u; k < logical_ch; ++k) {
                dst[d_off + k] = src[s_off + k];
            }
        }
    }
    for (ri = rows; ri > 0u; --ri) {
        uint32_t  r     = ri - 1u;
        size_t    s_off = (size_t)r * (size_t)logical_ch;
        size_t    d_off = (size_t)r * (size_t)row_stride;
        uintptr_t s_row = s_base + (uintptr_t)s_off;
        uintptr_t d_row = d_base + (uintptr_t)d_off;
        uint32_t  k;
        if (d_row <= s_row) {
            break;
        }
        for (k = logical_ch; k > 0u; --k) {
            dst[d_off + k - 1u] = src[s_off + k - 1u];
        }
    }
    if (row_stride > logical_ch) {
        for (ri = 0u; ri < rows; ++ri) {
            size_t   d_off = (size_t)ri * (size_t)row_stride;
            uint32_t k;
            for (k = logical_ch; k < row_stride; ++k) {
                dst[d_off + k] = pad_value;
            }
        }
    }
}

/* Generic Op Capability Predicate (metadata-only helper; not a plan executor) ------------------ */

static bool runner_dtype_supported(const litenpu_core_caps_t *caps, uint8_t dt)
{
    if (dt >= 32u) {
        return false;
    }
    return (caps->dtype_mask & (1u << dt)) != 0u;
}

static uint32_t runner_align_up_u32(uint32_t val, uint32_t align)
{
    if (align <= 1u) {
        return val;
    }
    if ((align & (align - 1u)) == 0u) {
        return (val + align - 1u) & ~(align - 1u);
    }
    return val;
}

bool litenpu_can_accel_op(
    litenpu_device_t *dev,
    litenpu_op_type_t op_type,
    uint8_t           in_dtype,
    uint8_t           w_dtype,
    uint8_t           out_dtype,
    bool              asym_w_zp,
    bool              fused_lut,
    uint32_t          in_c,
    uint32_t          kh,
    uint32_t          kw,
    uint32_t          sh,
    uint32_t          sw)
{
    litenpu_core_caps_t caps;
    bool                needs_pw;
    bool                w_is_4b;

    if (dev == NULL) {
        return false;
    }
    if (litenpu_get_core_caps(dev, 0u, &caps) != LITENPU_OK) {
        return false;
    }

    if (!runner_dtype_supported(&caps, in_dtype) ||
        !runner_dtype_supported(&caps, out_dtype)) {
        return false;
    }

    w_is_4b  = (w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                w_dtype == (uint8_t)LITENPU_DTYPE_UINT4);
    needs_pw = fused_lut ||
               (in_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (out_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (w_dtype   == (uint8_t)LITENPU_DTYPE_UINT8) ||
               (!w_is_4b && asym_w_zp);
    if (needs_pw && (caps.feature_mask & LITENPU_FEAT_POINTWISE) == 0u) {
        return false;
    }

    switch (op_type) {
    case LITENPU_OP_GEMM:
    case LITENPU_OP_CONV2D:
        if (in_c == 0u || !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        if (w_is_4b && ((caps.feature_mask & LITENPU_FEAT_LOWBIT) == 0u ||
                        (caps.tile_k % 2u) != 0u)) {
            return false;
        }
        if (op_type == LITENPU_OP_CONV2D) {
            if (kh == 0u || kw == 0u || kh > 31u || kw > 31u || sh > 31u || sw > 31u) {
                return false;
            }
        }
        return true;

    case LITENPU_OP_DEPTHWISE_CONV2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u ||
            !runner_dtype_supported(&caps, w_dtype)) {
            return false;
        }
        return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);

    case LITENPU_OP_MAXPOOL2D:
    case LITENPU_OP_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_AVGPOOL2D:
    case LITENPU_OP_GLOBAL_MAXPOOL2D:
        if (in_c == 0u || (caps.feature_mask & LITENPU_FEAT_SPATIAL2D) == 0u) {
            return false;
        }
        if (op_type == LITENPU_OP_MAXPOOL2D || op_type == LITENPU_OP_AVGPOOL2D) {
            return (kh > 0u && kw > 0u && kh <= 31u && kw <= 31u && sh <= 31u && sw <= 31u);
        }
        return true;

    case LITENPU_OP_ELEMWISE_ADD:
    case LITENPU_OP_ELEMWISE_MUL:
    case LITENPU_OP_LUT_ACT:
    case LITENPU_OP_CONCAT:
    case LITENPU_OP_SLICE:
    case LITENPU_OP_PAD:
    case LITENPU_OP_RESIZE_NEAREST:
    case LITENPU_OP_GATHER:
        return (in_c > 0u) && ((caps.feature_mask & LITENPU_FEAT_POINTWISE) != 0u);

    case LITENPU_OP_BATCHED_MATMUL:
        return (in_c > 0u) &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               runner_dtype_supported(&caps, w_dtype);

    case LITENPU_OP_TRANSPOSE_2D:
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u);

    case LITENPU_OP_LAYERNORM:
    case LITENPU_OP_RMSNORM:
    case LITENPU_OP_SOFTMAX: {
        uint32_t dma_b = (caps.dma_bytes > 0u) ? (uint32_t)caps.dma_bytes : 16u;
        return (in_c > 0u) && !fused_lut &&
               ((caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) &&
               (runner_align_up_u32(in_c, dma_b) <= LITENPU_DEFAULT_NORM_MAX_ROW_BYTES);
    }

    default:
        return false;
    }
}
