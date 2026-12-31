/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux user-space Hardware Power-On Self-Test (`litenpu_post`) using ONLY the
 * public `liblitenpu.so` ABI (`"litenpu.h"`). Executes capability-filtered
 * model-level functional verification (`[POST-FUNC]`), batched throughput
 * telemetry (`[POST-PERF]` / `[NPU-PERF]`), optional multiprocess concurrency
 * (`--multiprocess`), and SIGKILL cleanup verification (`--test-kill9`).
 */

#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "litenpu.h"

/* `"LNSM"` Sample Bundle Format (`samples.bin`, version 1) ------------------------------------- */

#define LNSM_MAGIC        0x4D534E4Cu
#define LNSM_VERSION      1u
#define POST_MAX_ENTRIES  64u
#define POST_PATH_MAX     512u
#define POST_NAME_MAX     64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_samples;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t reserved[11];
} lnsm_header_t;

typedef struct {
    uint32_t byte_size;
    uint32_t dtype;
    int32_t  zp;
    uint32_t reserved;
} lnsm_io_desc_t;

typedef struct {
    uint8_t              *blob;
    size_t                blob_bytes;
    lnsm_header_t         hdr;
    const lnsm_io_desc_t *in_descs;
    const lnsm_io_desc_t *out_descs;
    const uint8_t        *payload;
    size_t                sample_stride;
} lnsm_bundle_t;

typedef enum {
    POST_ROLE_FUNC = 0,
    POST_ROLE_PERF = 1,
    POST_ROLE_BOTH = 2
} post_role_t;

typedef struct {
    char        name[POST_NAME_MAX];
    post_role_t role;
    uint32_t    req_feat;
    char        pkg_path[POST_PATH_MAX];
    char        samples_path[POST_PATH_MAX];
} post_manifest_entry_t;

typedef struct {
    litenpu_model_t       *model;
    litenpu_session_t     *sess;
    lnsm_bundle_t          bundle;
    bool                   bundle_loaded;
    uint32_t               num_in;
    uint32_t               num_out;
    litenpu_io_info_t     *in_infos;
    litenpu_io_info_t     *out_infos;
} post_loaded_model_t;

typedef struct {
    litenpu_device_t      *dev;
    uint32_t               num_in;
    uint32_t               num_out;
    litenpu_bo_t         **in_bos;
    litenpu_bo_t         **out_bos;
    void                 **in_ptrs;
    void                 **out_ptrs;
    litenpu_tensor_view_t *in_views;
    litenpu_tensor_view_t *out_views;
} post_io_set_t;

/* Utility Helpers ------------------------------------------------------------------------------ */

static void print_usage(const char *prog)
{
    printf(
        "Usage: %s [OPTIONS...]\n"
        "\n"
        "Run LiteNPU Linux Power-On Self-Test (POST) using `liblitenpu.so`.\n"
        "\n"
        "Options:\n"
        "  --uri <URI>          Device URI (default: auto-probe npu://)\n"
        "  --post-dir <DIR>     Directory with manifest.txt & POST packages\n"
        "                       (default: /usr/share/litenpu/post)\n"
        "  --perf off|short|full\n"
        "                       POST-PERF benchmark mode (default: short)\n"
        "  --iters <N>          Iterations for POST-PERF / --multiprocess\n"
        "                       (default: 20 for short, 100 for full, 0 for off)\n"
        "  --batch <N>          Batch size for POST-PERF (default: 4)\n"
        "  --multiprocess <P>   Spawn P worker processes for concurrent 0-ULP stress\n"
        "  --test-kill9         Run concurrent SIGKILL resilience & memory leak check\n"
        "  --quiet              Reduce per-workload log verbosity\n"
        "  --no-irq             Disable interrupt-driven wait (enable_irqs = false)\n"
        "  -h, --help           Show this help message and exit\n",
        (prog != NULL) ? prog : "litenpu_post");
}

static size_t align_up_64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static uint64_t now_monotonic_us(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return ((uint64_t)ts.tv_sec * 1000000ULL) + ((uint64_t)ts.tv_nsec / 1000ULL);
    }
    return 0ULL;
}

static void sleep_ms(uint32_t ms)
{
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)(ms % 1000u) * 1000000L;
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
    }
}

static bool parse_u32_arg(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long v;
    if (s == NULL || *s == '\0') {
        return false;
    }
    errno = 0;
    v = strtoul(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFUL) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static uint32_t dtype_elem_bytes(uint8_t dt)
{
    switch ((litenpu_dtype_t)dt) {
    case LITENPU_DTYPE_INT8:
    case LITENPU_DTYPE_UINT8:
        return 1u;
    case LITENPU_DTYPE_INT16:
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        return 2u;
    case LITENPU_DTYPE_INT32:
    case LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

static void populate_tensor_view_shape(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info)
{
    uint32_t elem_b = dtype_elem_bytes(info->dtype);
    uint64_t prod = 1ULL;
    uint32_t d;
    bool shape_ok = (info->ndim > 0u && info->ndim <= 4u);

    if (shape_ok) {
        for (d = 0u; d < info->ndim; ++d) {
            if (info->shape[d] == 0u) {
                shape_ok = false;
                break;
            }
            prod *= (uint64_t)info->shape[d];
        }
        if (shape_ok) {
            if (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                info->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
                shape_ok = (((prod + 1ULL) >> 1) == (uint64_t)info->byte_size);
            } else if (elem_b > 0u) {
                shape_ok = ((prod * (uint64_t)elem_b) == (uint64_t)info->byte_size);
            } else {
                shape_ok = false;
            }
        }
    }

    view->dtype = info->dtype;
    if (shape_ok) {
        view->ndim = info->ndim;
        for (d = 0u; d < info->ndim; ++d) {
            view->shape[d] = (int64_t)info->shape[d];
        }
    } else {
        view->ndim = 1u;
        if (info->dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
            info->dtype == (uint8_t)LITENPU_DTYPE_UINT4) {
            view->shape[0] = (int64_t)info->byte_size * 2LL;
        } else {
            uint32_t eb = (elem_b > 0u) ? elem_b : 1u;
            view->shape[0] = (int64_t)(info->byte_size / eb);
        }
    }
}

static uint32_t compute_buffer_max_ulp(
    const void *actual_ptr,
    const void *golden_ptr,
    uint32_t    byte_size,
    uint8_t     dtype)
{
    uint32_t max_ulp = 0u;
    uint32_t i;

    switch ((litenpu_dtype_t)dtype) {
    case LITENPU_DTYPE_INT8: {
        const int8_t *a = (const int8_t *)actual_ptr;
        const int8_t *g = (const int8_t *)golden_ptr;
        for (i = 0u; i < byte_size; ++i) {
            int32_t diff = (int32_t)a[i] - (int32_t)g[i];
            uint32_t u = (diff < 0) ? (uint32_t)(-diff) : (uint32_t)diff;
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
        break;
    }
    case LITENPU_DTYPE_UINT8: {
        const uint8_t *a = (const uint8_t *)actual_ptr;
        const uint8_t *g = (const uint8_t *)golden_ptr;
        for (i = 0u; i < byte_size; ++i) {
            int32_t diff = (int32_t)a[i] - (int32_t)g[i];
            uint32_t u = (diff < 0) ? (uint32_t)(-diff) : (uint32_t)diff;
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
        break;
    }
    case LITENPU_DTYPE_INT16: {
        const int16_t *a = (const int16_t *)actual_ptr;
        const int16_t *g = (const int16_t *)golden_ptr;
        uint32_t n = byte_size / 2u;
        for (i = 0u; i < n; ++i) {
            int32_t diff = (int32_t)a[i] - (int32_t)g[i];
            uint32_t u = (diff < 0) ? (uint32_t)(-diff) : (uint32_t)diff;
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
        break;
    }
    case LITENPU_DTYPE_INT32: {
        const int32_t *a = (const int32_t *)actual_ptr;
        const int32_t *g = (const int32_t *)golden_ptr;
        uint32_t n = byte_size / 4u;
        for (i = 0u; i < n; ++i) {
            int64_t diff = (int64_t)a[i] - (int64_t)g[i];
            uint64_t u = (diff < 0) ? (uint64_t)(-diff) : (uint64_t)diff;
            uint32_t uc = (u > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)u;
            if (uc > max_ulp) {
                max_ulp = uc;
            }
        }
        break;
    }
    default: {
        const uint8_t *a = (const uint8_t *)actual_ptr;
        const uint8_t *g = (const uint8_t *)golden_ptr;
        for (i = 0u; i < byte_size; ++i) {
            int32_t diff = (int32_t)a[i] - (int32_t)g[i];
            uint32_t u = (diff < 0) ? (uint32_t)(-diff) : (uint32_t)diff;
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
        break;
    }
    }
    return max_ulp;
}

/* Sample, Manifest, Model & Zero-Copy BO Helpers ----------------------------------------------- */

static int load_samples_bundle(const char *path, lnsm_bundle_t *out)
{
    FILE *fp = NULL;
    long fsz_l;
    size_t fsz;
    uint8_t *blob = NULL;
    size_t desc_bytes;
    size_t sample_stride = 0u;
    size_t need_bytes;
    uint32_t j;

    memset(out, 0, sizeof(*out));
    fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "[POST] ERROR: failed to open samples '%s': %s\n",
                path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (fsz_l = ftell(fp)) <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[POST] ERROR: failed to stat samples '%s'\n", path);
        fclose(fp);
        return -1;
    }
    if ((uint64_t)fsz_l > (uint64_t)SIZE_MAX) {
        fprintf(stderr, "[POST] ERROR: samples file too large: '%s'\n", path);
        fclose(fp);
        return -1;
    }
    fsz = (size_t)fsz_l;
    if (fsz < sizeof(lnsm_header_t)) {
        fprintf(stderr, "[POST] ERROR: samples file too small (%zu bytes): '%s'\n", fsz, path);
        fclose(fp);
        return -1;
    }
    blob = (uint8_t *)malloc(fsz);
    if (blob == NULL) {
        fprintf(stderr, "[POST] ERROR: out of memory reading %zu bytes\n", fsz);
        fclose(fp);
        return -1;
    }
    if (fread(blob, 1u, fsz, fp) != fsz) {
        fprintf(stderr, "[POST] ERROR: short read on '%s'\n", path);
        free(blob);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    memcpy(&out->hdr, blob, sizeof(lnsm_header_t));
    if (out->hdr.magic != LNSM_MAGIC || out->hdr.version != LNSM_VERSION) {
        fprintf(stderr, "[POST] ERROR: invalid samples header in '%s'\n", path);
        free(blob);
        return -1;
    }
    if (out->hdr.num_samples == 0u || out->hdr.num_inputs == 0u || out->hdr.num_outputs == 0u) {
        fprintf(stderr, "[POST] ERROR: empty sample/IO counts in '%s'\n", path);
        free(blob);
        return -1;
    }

    {
        uint64_t total_ios = (uint64_t)out->hdr.num_inputs + (uint64_t)out->hdr.num_outputs;
        uint64_t desc_bytes_u64;
        if (total_ios > ((uint64_t)SIZE_MAX - (uint64_t)sizeof(lnsm_header_t)) / (uint64_t)sizeof(lnsm_io_desc_t)) {
            fprintf(stderr, "[POST] ERROR: IO descriptor table overflow in '%s'\n", path);
            free(blob);
            return -1;
        }
        desc_bytes_u64 = total_ios * (uint64_t)sizeof(lnsm_io_desc_t);
        desc_bytes = (size_t)desc_bytes_u64;
        if ((uint64_t)fsz < (uint64_t)sizeof(lnsm_header_t) + desc_bytes_u64) {
            fprintf(stderr, "[POST] ERROR: truncated IO descriptors in '%s'\n", path);
            free(blob);
            return -1;
        }
    }

    out->in_descs  = (const lnsm_io_desc_t *)(blob + sizeof(lnsm_header_t));
    out->out_descs = out->in_descs + out->hdr.num_inputs;
    out->payload   = blob + sizeof(lnsm_header_t) + desc_bytes;

    for (j = 0u; j < out->hdr.num_inputs; ++j) {
        uint64_t bsz = (uint64_t)out->in_descs[j].byte_size;
        uint64_t padded;
        if (bsz > (uint64_t)SIZE_MAX - 63ULL) {
            fprintf(stderr, "[POST] ERROR: input[%u] byte_size overflow in '%s'\n", j, path);
            free(blob);
            return -1;
        }
        padded = (bsz + 63ULL) & ~63ULL;
        if ((uint64_t)sample_stride > (uint64_t)SIZE_MAX - padded) {
            fprintf(stderr, "[POST] ERROR: sample_stride overflow in '%s'\n", path);
            free(blob);
            return -1;
        }
        sample_stride += (size_t)padded;
    }
    for (j = 0u; j < out->hdr.num_outputs; ++j) {
        uint64_t bsz = (uint64_t)out->out_descs[j].byte_size;
        uint64_t padded;
        if (bsz > (uint64_t)SIZE_MAX - 63ULL) {
            fprintf(stderr, "[POST] ERROR: output[%u] byte_size overflow in '%s'\n", j, path);
            free(blob);
            return -1;
        }
        padded = (bsz + 63ULL) & ~63ULL;
        if ((uint64_t)sample_stride > (uint64_t)SIZE_MAX - padded) {
            fprintf(stderr, "[POST] ERROR: sample_stride overflow in '%s'\n", path);
            free(blob);
            return -1;
        }
        sample_stride += (size_t)padded;
    }
    if (sample_stride > 0u &&
        (uint64_t)out->hdr.num_samples >
        (((uint64_t)SIZE_MAX - (uint64_t)sizeof(lnsm_header_t) - (uint64_t)desc_bytes) / (uint64_t)sample_stride)) {
        fprintf(stderr, "[POST] ERROR: sample payload size overflow in '%s'\n", path);
        free(blob);
        return -1;
    }
    need_bytes = sizeof(lnsm_header_t) + desc_bytes + (size_t)((uint64_t)out->hdr.num_samples * (uint64_t)sample_stride);
    if (fsz < need_bytes) {
        fprintf(stderr, "[POST] ERROR: truncated samples payload in '%s'\n", path);
        free(blob);
        return -1;
    }

    out->blob          = blob;
    out->blob_bytes    = fsz;
    out->sample_stride = sample_stride;
    return 0;
}

static int parse_manifest_file(
    const char            *post_dir,
    post_manifest_entry_t *entries,
    uint32_t               max_entries,
    uint32_t              *count_out)
{
    char manifest_path[POST_PATH_MAX];
    FILE *fp;
    char line[1024];
    uint32_t count = 0u;

    *count_out = 0u;
    if (snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.txt", post_dir) >= (int)sizeof(manifest_path)) {
        fprintf(stderr, "[POST] ERROR: --post-dir path too long\n");
        return -1;
    }
    fp = fopen(manifest_path, "r");
    if (fp == NULL) {
        fprintf(stderr, "[POST] ERROR: failed to open '%s': %s\n", manifest_path, strerror(errno));
        return -1;
    }

    while (fgets(line, sizeof(line), fp) != NULL) {
        char name[POST_NAME_MAX];
        char role_s[32];
        char feat_s[32];
        char pkg_f[256];
        char smp_f[256];
        char *p = line;
        int ntok;
        uint32_t req_feat = 0u;
        post_manifest_entry_t *ent;

        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') {
            continue;
        }
        ntok = sscanf(p, "%63s %31s %31s %255s %255s", name, role_s, feat_s, pkg_f, smp_f);
        if (ntok != 5) {
            fprintf(stderr, "[POST] ERROR: malformed line in manifest.txt: %s", line);
            fclose(fp);
            return -1;
        }
        if (!parse_u32_arg(feat_s, &req_feat)) {
            fprintf(stderr, "[POST] ERROR: invalid feature mask '%s' in manifest.txt\n", feat_s);
            fclose(fp);
            return -1;
        }
        if (count >= max_entries) {
            fprintf(stderr, "[POST] ERROR: manifest exceeds max entries (%u)\n", max_entries);
            fclose(fp);
            return -1;
        }

        ent = &entries[count];
        memset(ent, 0, sizeof(*ent));
        snprintf(ent->name, sizeof(ent->name), "%s", name);
        if (strcmp(role_s, "func") == 0) {
            ent->role = POST_ROLE_FUNC;
        } else if (strcmp(role_s, "perf") == 0) {
            ent->role = POST_ROLE_PERF;
        } else if (strcmp(role_s, "both") == 0) {
            ent->role = POST_ROLE_BOTH;
        } else {
            fprintf(stderr, "[POST] ERROR: invalid role '%s' in manifest.txt\n", role_s);
            fclose(fp);
            return -1;
        }
        ent->req_feat = req_feat;

        if (snprintf(ent->pkg_path, sizeof(ent->pkg_path), "%s/%s", post_dir, pkg_f) >= (int)sizeof(ent->pkg_path) ||
            snprintf(ent->samples_path, sizeof(ent->samples_path), "%s/%s", post_dir, smp_f) >= (int)sizeof(ent->samples_path)) {
            fprintf(stderr, "[POST] ERROR: workload file path exceeds buffer\n");
            fclose(fp);
            return -1;
        }
        count += 1u;
    }
    fclose(fp);

    if (count == 0u) {
        fprintf(stderr, "[POST] ERROR: no workloads found in '%s'\n", manifest_path);
        return -1;
    }
    *count_out = count;
    return 0;
}

static void unload_post_model(post_loaded_model_t *pm)
{
    if (pm == NULL) {
        return;
    }
    if (pm->bundle_loaded) {
        free(pm->bundle.blob);
    }
    free(pm->in_infos);
    free(pm->out_infos);
    if (pm->sess != NULL) {
        litenpu_session_destroy(pm->sess);
    }
    if (pm->model != NULL) {
        litenpu_model_destroy(pm->model);
    }
    memset(pm, 0, sizeof(*pm));
}

static int load_post_model(
    litenpu_device_t            *dev,
    const post_manifest_entry_t *ent,
    post_loaded_model_t         *pm_out)
{
    litenpu_model_cfg_t mcfg;
    litenpu_session_cfg_t scfg;
    uint32_t j;
    int rc;

    memset(pm_out, 0, sizeof(*pm_out));
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;

    rc = litenpu_model_load_file(dev, ent->pkg_path, &mcfg, &pm_out->model);
    if (rc != LITENPU_OK || pm_out->model == NULL) {
        fprintf(stderr, "[POST] ERROR: load '%s' failed: %s\n",
                ent->pkg_path, litenpu_strerror(rc));
        unload_post_model(pm_out);
        return -1;
    }

    pm_out->num_in  = litenpu_model_num_inputs(pm_out->model);
    pm_out->num_out = litenpu_model_num_outputs(pm_out->model);
    if (pm_out->num_in == 0u || pm_out->num_out == 0u) {
        fprintf(stderr, "[POST] ERROR: invalid IO counts for '%s'\n", ent->name);
        unload_post_model(pm_out);
        return -1;
    }

    pm_out->in_infos  = (litenpu_io_info_t *)calloc(pm_out->num_in, sizeof(*pm_out->in_infos));
    pm_out->out_infos = (litenpu_io_info_t *)calloc(pm_out->num_out, sizeof(*pm_out->out_infos));
    if (pm_out->in_infos == NULL || pm_out->out_infos == NULL) {
        unload_post_model(pm_out);
        return -1;
    }

    for (j = 0u; j < pm_out->num_in; ++j) {
        if (litenpu_model_get_input_info(pm_out->model, j, &pm_out->in_infos[j]) != LITENPU_OK) {
            unload_post_model(pm_out);
            return -1;
        }
    }
    for (j = 0u; j < pm_out->num_out; ++j) {
        if (litenpu_model_get_output_info(pm_out->model, j, &pm_out->out_infos[j]) != LITENPU_OK) {
            unload_post_model(pm_out);
            return -1;
        }
    }

    if (load_samples_bundle(ent->samples_path, &pm_out->bundle) != 0) {
        unload_post_model(pm_out);
        return -1;
    }
    pm_out->bundle_loaded = true;

    if (pm_out->bundle.hdr.num_inputs != pm_out->num_in ||
        pm_out->bundle.hdr.num_outputs != pm_out->num_out) {
        fprintf(stderr, "[POST] ERROR: IO count mismatch for '%s'\n", ent->name);
        unload_post_model(pm_out);
        return -1;
    }
    for (j = 0u; j < pm_out->num_in; ++j) {
        if (pm_out->bundle.in_descs[j].byte_size != pm_out->in_infos[j].byte_size) {
            fprintf(stderr, "[POST] ERROR: input[%u] byte_size mismatch for '%s'\n", j, ent->name);
            unload_post_model(pm_out);
            return -1;
        }
    }
    for (j = 0u; j < pm_out->num_out; ++j) {
        if (pm_out->bundle.out_descs[j].byte_size != pm_out->out_infos[j].byte_size) {
            fprintf(stderr, "[POST] ERROR: output[%u] byte_size mismatch for '%s'\n", j, ent->name);
            unload_post_model(pm_out);
            return -1;
        }
    }

    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(pm_out->model, &scfg, &pm_out->sess);
    if (rc != LITENPU_OK || pm_out->sess == NULL) {
        fprintf(stderr, "[POST] ERROR: session_create('%s') failed: %s\n",
                ent->name, litenpu_strerror(rc));
        unload_post_model(pm_out);
        return -1;
    }
    return 0;
}

static void free_io_set(post_io_set_t *io)
{
    uint32_t j;
    if (io == NULL) {
        return;
    }
    if (io->in_bos != NULL && io->dev != NULL) {
        for (j = 0u; j < io->num_in; ++j) {
            if (io->in_bos[j] != NULL) {
                (void)litenpu_bo_free(io->dev, io->in_bos[j]);
            }
        }
    }
    if (io->out_bos != NULL && io->dev != NULL) {
        for (j = 0u; j < io->num_out; ++j) {
            if (io->out_bos[j] != NULL) {
                (void)litenpu_bo_free(io->dev, io->out_bos[j]);
            }
        }
    }
    free(io->in_bos);
    free(io->out_bos);
    free(io->in_ptrs);
    free(io->out_ptrs);
    free(io->in_views);
    free(io->out_views);
    memset(io, 0, sizeof(*io));
}

static int alloc_io_set(
    litenpu_device_t          *dev,
    const post_loaded_model_t *pm,
    post_io_set_t             *io_out)
{
    uint32_t j;
    int rc;

    memset(io_out, 0, sizeof(*io_out));
    io_out->dev     = dev;
    io_out->num_in  = pm->num_in;
    io_out->num_out = pm->num_out;

    io_out->in_bos    = (litenpu_bo_t **)calloc(pm->num_in, sizeof(*io_out->in_bos));
    io_out->out_bos   = (litenpu_bo_t **)calloc(pm->num_out, sizeof(*io_out->out_bos));
    io_out->in_ptrs   = (void **)calloc(pm->num_in, sizeof(*io_out->in_ptrs));
    io_out->out_ptrs  = (void **)calloc(pm->num_out, sizeof(*io_out->out_ptrs));
    io_out->in_views  = (litenpu_tensor_view_t *)calloc(pm->num_in, sizeof(*io_out->in_views));
    io_out->out_views = (litenpu_tensor_view_t *)calloc(pm->num_out, sizeof(*io_out->out_views));
    if (io_out->in_bos == NULL || io_out->out_bos == NULL ||
        io_out->in_ptrs == NULL || io_out->out_ptrs == NULL ||
        io_out->in_views == NULL || io_out->out_views == NULL) {
        free_io_set(io_out);
        return -1;
    }

    for (j = 0u; j < pm->num_in; ++j) {
        size_t sz = align_up_64((size_t)pm->in_infos[j].byte_size);
        if (sz == 0u) sz = 64u;
        rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)sz, &io_out->in_bos[j]);
        if (rc != LITENPU_OK || io_out->in_bos[j] == NULL) {
            fprintf(stderr, "[POST] ERROR: litenpu_bo_alloc(in[%u]) failed: %s\n",
                    j, litenpu_strerror(rc));
            free_io_set(io_out);
            return -1;
        }
        io_out->in_ptrs[j] = litenpu_bo_host_ptr(io_out->in_bos[j]);
        if (io_out->in_ptrs[j] == NULL) {
            fprintf(stderr, "[POST] ERROR: litenpu_bo_host_ptr(in[%u]) returned NULL\n", j);
            free_io_set(io_out);
            return -1;
        }
        litenpu_tensor_view_init(&io_out->in_views[j]);
        io_out->in_views[j].bo        = io_out->in_bos[j];
        io_out->in_views[j].bo_offset = 0ULL;
        io_out->in_views[j].data      = io_out->in_ptrs[j];
        populate_tensor_view_shape(&io_out->in_views[j], &pm->in_infos[j]);
    }

    for (j = 0u; j < pm->num_out; ++j) {
        size_t sz = align_up_64((size_t)pm->out_infos[j].byte_size);
        if (sz == 0u) sz = 64u;
        rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)sz, &io_out->out_bos[j]);
        if (rc != LITENPU_OK || io_out->out_bos[j] == NULL) {
            fprintf(stderr, "[POST] ERROR: litenpu_bo_alloc(out[%u]) failed: %s\n",
                    j, litenpu_strerror(rc));
            free_io_set(io_out);
            return -1;
        }
        io_out->out_ptrs[j] = litenpu_bo_host_ptr(io_out->out_bos[j]);
        if (io_out->out_ptrs[j] == NULL) {
            fprintf(stderr, "[POST] ERROR: litenpu_bo_host_ptr(out[%u]) returned NULL\n", j);
            free_io_set(io_out);
            return -1;
        }
        litenpu_tensor_view_init(&io_out->out_views[j]);
        io_out->out_views[j].bo        = io_out->out_bos[j];
        io_out->out_views[j].bo_offset = 0ULL;
        io_out->out_views[j].data      = io_out->out_ptrs[j];
        populate_tensor_view_shape(&io_out->out_views[j], &pm->out_infos[j]);
    }
    return 0;
}

static void copy_sample_inputs(
    const post_loaded_model_t *pm,
    post_io_set_t             *io,
    uint32_t                   sample_idx)
{
    const uint8_t *cursor = pm->bundle.payload + ((size_t)sample_idx * pm->bundle.sample_stride);
    uint32_t j;

    for (j = 0u; j < pm->num_in; ++j) {
        memcpy(io->in_ptrs[j], cursor, pm->in_infos[j].byte_size);
        cursor += align_up_64((size_t)pm->in_infos[j].byte_size);
    }
    for (j = 0u; j < pm->num_out; ++j) {
        memset(io->out_ptrs[j], 0, pm->out_infos[j].byte_size);
    }
}

static uint32_t verify_sample_outputs(
    const post_loaded_model_t *pm,
    const post_io_set_t       *io,
    uint32_t                   sample_idx,
    uint64_t                  *checked_bytes_acc)
{
    const uint8_t *cursor = pm->bundle.payload + ((size_t)sample_idx * pm->bundle.sample_stride);
    uint32_t max_ulp = 0u;
    uint32_t j;

    for (j = 0u; j < pm->num_in; ++j) {
        cursor += align_up_64((size_t)pm->in_infos[j].byte_size);
    }
    for (j = 0u; j < pm->num_out; ++j) {
        uint32_t u = compute_buffer_max_ulp(
            io->out_ptrs[j],
            cursor,
            pm->out_infos[j].byte_size,
            pm->out_infos[j].dtype
        );
        if (u > max_ulp) {
            max_ulp = u;
        }
        if (checked_bytes_acc != NULL) {
            *checked_bytes_acc += (uint64_t)pm->out_infos[j].byte_size;
        }
        cursor += align_up_64((size_t)pm->out_infos[j].byte_size);
    }
    return max_ulp;
}

/* POST Stages: Functional, Multiprocess, SIGKILL & Batched Performance ------------------------- */

static int run_post_func_workload(
    litenpu_device_t            *dev,
    const post_manifest_entry_t *ent,
    bool                         quiet,
    uint32_t                    *max_ulp_out,
    uint64_t                    *checked_bytes_out)
{
    post_loaded_model_t pm;
    post_io_set_t io;
    litenpu_model_info_t minfo;
    litenpu_run_stats_t rstats;
    uint32_t max_ulp = 0u;
    uint64_t checked_bytes = 0ULL;
    uint32_t hw_layers = 0u;
    uint32_t cpu_fb = 0u;
    uint32_t s;
    int rc;

    *max_ulp_out = 0u;
    *checked_bytes_out = 0ULL;

    if (load_post_model(dev, ent, &pm) != 0) {
        return -1;
    }
    if (alloc_io_set(dev, &pm, &io) != 0) {
        unload_post_model(&pm);
        return -1;
    }
    memset(&minfo, 0, sizeof(minfo));
    (void)litenpu_model_get_info(pm.model, &minfo);

    for (s = 0u; s < pm.bundle.hdr.num_samples; ++s) {
        uint32_t sulp;
        copy_sample_inputs(&pm, &io, s);
        memset(&rstats, 0, sizeof(rstats));
        rc = litenpu_session_run(pm.sess, io.in_views, pm.num_in, io.out_views, pm.num_out, &rstats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[POST-FUNC] %s sample=%u failed: %s (%s)\n",
                    ent->name, s, litenpu_strerror(rc), litenpu_session_last_error(pm.sess));
            free_io_set(&io);
            unload_post_model(&pm);
            return -1;
        }
        sulp = verify_sample_outputs(&pm, &io, s, &checked_bytes);
        if (sulp > max_ulp) {
            max_ulp = sulp;
        }
        hw_layers = rstats.hw_layers;
        cpu_fb    = rstats.cpu_fallback_layers;
    }

    *max_ulp_out = max_ulp;
    *checked_bytes_out = checked_bytes;
    if (!quiet || max_ulp != 0u) {
        printf("[POST-FUNC] %s: %s (samples=%u layers=%u hw_layers=%u cpu_fb=%u max_ulp=%u checked=%" PRIu64 "B)\n",
               ent->name,
               (max_ulp == 0u) ? "PASS" : "FAIL",
               pm.bundle.hdr.num_samples,
               minfo.num_layers,
               hw_layers,
               cpu_fb,
               max_ulp,
               checked_bytes);
        fflush(stdout);
    }

    free_io_set(&io);
    unload_post_model(&pm);
    return (max_ulp == 0u) ? 0 : -1;
}

static int run_post_multiprocess(
    const char                  *uri,
    bool                         enable_irqs,
    const post_manifest_entry_t *ent,
    uint32_t                     num_procs,
    uint32_t                     iters,
    bool                         quiet)
{
    pid_t *pids;
    uint32_t p;
    bool all_ok = true;

    pids = (pid_t *)calloc(num_procs, sizeof(pid_t));
    if (pids == NULL) {
        return -1;
    }

    fflush(stdout);
    fflush(stderr);

    for (p = 0u; p < num_procs; ++p) {
        pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "[POST-MP] fork() failed: %s\n", strerror(errno));
            all_ok = false;
            num_procs = p;
            break;
        }
        if (pid == 0) {
            litenpu_device_cfg_t dcfg;
            litenpu_device_t *wdev = NULL;
            post_loaded_model_t pm;
            post_io_set_t io;
            uint32_t it;
            uint32_t max_ulp = 0u;
            int rc;

            litenpu_device_cfg_init_default(&dcfg);
            dcfg.enable_irqs = enable_irqs;
            rc = litenpu_open_uri(uri, &dcfg, &wdev);
            if (rc != LITENPU_OK || wdev == NULL) {
                _exit(2);
            }
            if (load_post_model(wdev, ent, &pm) != 0) {
                litenpu_close(wdev);
                _exit(3);
            }
            if (alloc_io_set(wdev, &pm, &io) != 0) {
                unload_post_model(&pm);
                litenpu_close(wdev);
                _exit(4);
            }
            for (it = 0u; it < iters; ++it) {
                uint32_t sidx = (it + p) % pm.bundle.hdr.num_samples;
                litenpu_run_stats_t stats;
                uint32_t u;
                copy_sample_inputs(&pm, &io, sidx);
                memset(&stats, 0, sizeof(stats));
                rc = litenpu_session_run(pm.sess, io.in_views, pm.num_in, io.out_views, pm.num_out, &stats);
                if (rc != LITENPU_OK) {
                    free_io_set(&io);
                    unload_post_model(&pm);
                    litenpu_close(wdev);
                    _exit(5);
                }
                u = verify_sample_outputs(&pm, &io, sidx, NULL);
                if (u > max_ulp) {
                    max_ulp = u;
                }
            }
            free_io_set(&io);
            unload_post_model(&pm);
            litenpu_close(wdev);
            _exit((max_ulp == 0u) ? 0 : 6);
        }
        pids[p] = pid;
    }

    for (p = 0u; p < num_procs; ++p) {
        int status = 0;
        if (waitpid(pids[p], &status, 0) < 0) {
            all_ok = false;
            continue;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "[POST-MP] worker %u exited abnormally (status=0x%x)\n", p, status);
            all_ok = false;
        }
    }
    free(pids);

    if (!quiet || !all_ok) {
        printf("[POST-MP] workload=%s workers=%u iters=%u %s\n",
               ent->name, num_procs, iters, all_ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return all_ok ? 0 : -1;
}

static int run_post_kill9(
    const char                  *uri,
    bool                         enable_irqs,
    const post_manifest_entry_t *child_ent,
    const post_manifest_entry_t *parent_ent,
    litenpu_device_t           **dev_out)
{
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    litenpu_device_info_t info_before;
    litenpu_device_info_t info_after;
    post_loaded_model_t pm;
    post_io_set_t io;
    int start_pipe[2] = { -1, -1 };
    int ready_pipe[2] = { -1, -1 };
    pid_t pid;
    int rc;
    int kill_rc = -1;
    int status = 0;
    uint32_t r;
    uint32_t parent_max_ulp = 0u;
    bool parent_ok = true;
    bool mem_ok = false;
    char tok = '\0';
    ssize_t nread;

    *dev_out = NULL;
    if (pipe(start_pipe) != 0 || pipe(ready_pipe) != 0) {
        if (start_pipe[0] >= 0) { close(start_pipe[0]); close(start_pipe[1]); }
        if (ready_pipe[0] >= 0) { close(ready_pipe[0]); close(ready_pipe[1]); }
        fprintf(stderr, "[POST-KILL9] FAIL: pipe() failed: %s\n", strerror(errno));
        return -1;
    }

    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        close(start_pipe[0]); close(start_pipe[1]);
        close(ready_pipe[0]); close(ready_pipe[1]);
        fprintf(stderr, "[POST-KILL9] FAIL: fork() failed: %s\n", strerror(errno));
        return -1;
    }

    if (pid == 0) {
        litenpu_device_cfg_t cdcfg;
        litenpu_device_t *cdev = NULL;
        post_loaded_model_t cpm;
        post_io_set_t cio;
        uint32_t iter = 0u;
        char go = '\0';
        char ready = 'R';
        ssize_t n;

        close(start_pipe[1]);
        close(ready_pipe[0]);

        do {
            n = read(start_pipe[0], &go, 1u);
        } while (n < 0 && errno == EINTR);
        close(start_pipe[0]);
        if (n != 1) {
            close(ready_pipe[1]);
            _exit(1);
        }

        litenpu_device_cfg_init_default(&cdcfg);
        cdcfg.enable_irqs = enable_irqs;
        if (litenpu_open_uri(uri, &cdcfg, &cdev) != LITENPU_OK || cdev == NULL) {
            close(ready_pipe[1]);
            _exit(2);
        }
        if (load_post_model(cdev, child_ent, &cpm) != 0) {
            litenpu_close(cdev);
            close(ready_pipe[1]);
            _exit(3);
        }
        if (alloc_io_set(cdev, &cpm, &cio) != 0) {
            unload_post_model(&cpm);
            litenpu_close(cdev);
            close(ready_pipe[1]);
            _exit(4);
        }
        {
            ssize_t nw;
            do {
                nw = write(ready_pipe[1], &ready, 1u);
            } while (nw < 0 && errno == EINTR);
        }
        close(ready_pipe[1]);

        for (;;) {
            litenpu_run_stats_t stats;
            uint32_t sidx = iter % cpm.bundle.hdr.num_samples;
            copy_sample_inputs(&cpm, &cio, sidx);
            memset(&stats, 0, sizeof(stats));
            if (litenpu_session_run(cpm.sess, cio.in_views, cpm.num_in, cio.out_views, cpm.num_out, &stats) != LITENPU_OK) {
                break;
            }
            iter += 1u;
        }
        free_io_set(&cio);
        unload_post_model(&cpm);
        litenpu_close(cdev);
        _exit(0);
    }

    close(start_pipe[0]);
    close(ready_pipe[1]);

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = enable_irqs;
    rc = litenpu_open_uri(uri, &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        close(start_pipe[1]);
        close(ready_pipe[0]);
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, &status, 0);
        fprintf(stderr, "[POST-KILL9] FAIL: parent litenpu_open_uri('%s') failed: %s\n",
                uri, litenpu_strerror(rc));
        return -1;
    }

    memset(&info_before, 0, sizeof(info_before));
    rc = litenpu_get_device_info(dev, &info_before);
    if (rc != LITENPU_OK) {
        close(start_pipe[1]);
        close(ready_pipe[0]);
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, &status, 0);
        litenpu_close(dev);
        fprintf(stderr, "[POST-KILL9] FAIL: litenpu_get_device_info(before) failed: %s\n",
                litenpu_strerror(rc));
        return -1;
    }

    /* Let child open device and allocate BOs only after info_before was captured, then wait for ready pipe. */
    {
        char go = 'G';
        ssize_t nw;
        do {
            nw = write(start_pipe[1], &go, 1u);
        } while (nw < 0 && errno == EINTR);
        close(start_pipe[1]);
        if (nw != 1) {
            close(ready_pipe[0]);
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            litenpu_close(dev);
            fprintf(stderr, "[POST-KILL9] FAIL: start pipe write failed\n");
            return -1;
        }
    }

    do {
        nread = read(ready_pipe[0], &tok, 1u);
    } while (nread < 0 && errno == EINTR);
    close(ready_pipe[0]);
    if (nread != 1 || tok != 'R') {
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, &status, 0);
        litenpu_close(dev);
        fprintf(stderr, "[POST-KILL9] FAIL: child exited before ready sync\n");
        return -1;
    }

    if (load_post_model(dev, parent_ent, &pm) != 0 || alloc_io_set(dev, &pm, &io) != 0) {
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, &status, 0);
        unload_post_model(&pm);
        litenpu_close(dev);
        fprintf(stderr, "[POST-KILL9] FAIL: parent failed to load/alloc '%s'\n", parent_ent->name);
        return -1;
    }

    for (r = 0u; r < 5u; ++r) {
        litenpu_run_stats_t stats;
        uint32_t sidx = r % pm.bundle.hdr.num_samples;
        uint32_t u;

        if (r == 2u) {
            kill_rc = kill(pid, SIGKILL);
        }
        copy_sample_inputs(&pm, &io, sidx);
        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_run(pm.sess, io.in_views, pm.num_in, io.out_views, pm.num_out, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[POST-KILL9] parent round %u failed: %s\n", r, litenpu_strerror(rc));
            parent_ok = false;
            break;
        }
        u = verify_sample_outputs(&pm, &io, sidx, NULL);
        if (u > parent_max_ulp) {
            parent_max_ulp = u;
        }
    }
    if (kill_rc != 0) {
        kill_rc = kill(pid, SIGKILL);
    }
    (void)waitpid(pid, &status, 0);

    free_io_set(&io);
    unload_post_model(&pm);

    /* Allow kernel file release cleanup to finish returning child BOs. */
    sleep_ms(50u);

    memset(&info_after, 0, sizeof(info_after));
    rc = litenpu_get_device_info(dev, &info_after);
    *dev_out = dev;
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[POST-KILL9] FAIL: litenpu_get_device_info(after) failed: %s\n",
                litenpu_strerror(rc));
        return -1;
    }

    mem_ok = (info_after.mem_free_bytes >= info_before.mem_free_bytes);
    if (parent_ok && parent_max_ulp == 0u && kill_rc == 0 && mem_ok) {
        printf("[POST-KILL9] mem_before=%" PRIu64 " mem_after=%" PRIu64 " parent_max_ulp=%u PASS\n",
               info_before.mem_free_bytes, info_after.mem_free_bytes, parent_max_ulp);
        fflush(stdout);
        return 0;
    }

    fprintf(stderr,
            "[POST-KILL9] mem_before=%" PRIu64 " mem_after=%" PRIu64 " parent_max_ulp=%u FAIL\n",
            info_before.mem_free_bytes, info_after.mem_free_bytes, parent_max_ulp);
    return -1;
}

static const char *resolve_post_npu_hz(litenpu_device_t *dev, double *out_hz)
{
    const char *hz_env = getenv("LITENPU_NPU_HZ");

    if (hz_env != NULL && hz_env[0] != '\0') {
        char *end = NULL;
        double parsed;
        errno = 0;
        parsed = strtod(hz_env, &end);
        if (errno == 0 && end != hz_env && *end == '\0' &&
            parsed > 0.0 && parsed < 1.0e13) {
            *out_hz = parsed;
            fprintf(stderr,
                    "[POST-PERF] NPU clock %.0f Hz from explicit LITENPU_NPU_HZ override\n",
                    parsed);
            return "env-override";
        }
        fprintf(stderr,
                "[POST-PERF] WARN: invalid LITENPU_NPU_HZ='%s'; trying litenpu_get_hw_info()\n",
                hz_env);
    }

    if (dev != NULL) {
        litenpu_hw_info_t hw_info;
        memset(&hw_info, 0, sizeof(hw_info));
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL) {
            *out_hz = (double)hw_info.npu_clk_hz;
            return "hw-info";
        }
    }

    *out_hz = 100000000.0;
    fprintf(stderr,
            "[POST-PERF] WARN: NPU clock unavailable from litenpu_get_hw_info(); "
            "assuming 100.0 MHz (set LITENPU_NPU_HZ to override)\n");
    return "fallback-100MHz";
}

static int run_post_perf(
    litenpu_device_t            *dev,
    const litenpu_device_info_t *dinfo,
    const post_manifest_entry_t *ent,
    uint32_t                     iters,
    uint32_t                     batch)
{
    post_loaded_model_t pm;
    post_io_set_t *io_sets = NULL;
    litenpu_batch_item_t *items = NULL;
    litenpu_model_info_t minfo;
    litenpu_device_stats_t dstats_before;
    litenpu_device_stats_t dstats_after;
    litenpu_run_stats_t bstats;
    uint32_t b, it;
    uint64_t wall_us = 0ULL;
    uint64_t tot_logical_ops = 0ULL;
    uint64_t tot_padded_ops  = 0ULL;
    uint64_t tot_hw_cycles   = 0ULL;
    uint64_t tot_stall_cyc   = 0ULL;
    uint32_t max_ulp         = 0u;
    uint32_t last_hw_layers  = 0u;
    uint32_t last_cpu_fb     = 0u;
    double npu_hz;
    const char *npu_hz_src;
    double gops_wall, gops_busy, gops_padded, busy_us, mac_util, duty_avg, parallel;
    double stall_pct, overhead_us_per_job, balance;
    uint32_t ncores;
    uint64_t min_c = 0ULL, max_c = 0ULL;
    bool pass;
    int rc;

    npu_hz_src = resolve_post_npu_hz(dev, &npu_hz);

    if (load_post_model(dev, ent, &pm) != 0) {
        return -1;
    }
    memset(&minfo, 0, sizeof(minfo));
    (void)litenpu_model_get_info(pm.model, &minfo);

    io_sets = (post_io_set_t *)calloc(batch, sizeof(*io_sets));
    items   = (litenpu_batch_item_t *)calloc(batch, sizeof(*items));
    if (io_sets == NULL || items == NULL) {
        free(io_sets);
        free(items);
        unload_post_model(&pm);
        return -1;
    }

    for (b = 0u; b < batch; ++b) {
        if (alloc_io_set(dev, &pm, &io_sets[b]) != 0) {
            uint32_t k;
            for (k = 0u; k < b; ++k) {
                free_io_set(&io_sets[k]);
            }
            free(io_sets);
            free(items);
            unload_post_model(&pm);
            return -1;
        }
        copy_sample_inputs(&pm, &io_sets[b], b % pm.bundle.hdr.num_samples);
        items[b].inputs  = io_sets[b].in_views;
        items[b].num_in  = pm.num_in;
        items[b].outputs = io_sets[b].out_views;
        items[b].num_out = pm.num_out;
    }

    /* Warmup batch */
    memset(&bstats, 0, sizeof(bstats));
    rc = litenpu_session_run_batch(
        pm.sess, items, batch,
        LITENPU_BATCH_FLAG_GROUP_WAIT,
        &bstats
    );
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[POST-PERF] warmup batch failed: %s (%s)\n",
                litenpu_strerror(rc), litenpu_session_last_error(pm.sess));
        for (b = 0u; b < batch; ++b) free_io_set(&io_sets[b]);
        free(io_sets);
        free(items);
        unload_post_model(&pm);
        return -1;
    }

    memset(&dstats_before, 0, sizeof(dstats_before));
    (void)litenpu_get_device_stats(dev, &dstats_before);

    for (it = 0u; it < iters; ++it) {
        uint64_t t_a, t_b;
        for (b = 0u; b < batch; ++b) {
            uint32_t j;
            for (j = 0u; j < pm.num_out; ++j) {
                memset(io_sets[b].out_ptrs[j], 0, pm.out_infos[j].byte_size);
            }
        }
        memset(&bstats, 0, sizeof(bstats));
        t_a = now_monotonic_us();
        rc = litenpu_session_run_batch(
            pm.sess, items, batch,
            LITENPU_BATCH_FLAG_GROUP_WAIT,
            &bstats
        );
        t_b = now_monotonic_us();
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[POST-PERF] iter %u batch failed: %s (%s)\n",
                    it, litenpu_strerror(rc), litenpu_session_last_error(pm.sess));
            for (b = 0u; b < batch; ++b) free_io_set(&io_sets[b]);
            free(io_sets);
            free(items);
            unload_post_model(&pm);
            return -1;
        }
        wall_us         += (t_b >= t_a) ? (t_b - t_a) : 0ULL;
        tot_logical_ops += bstats.logical_ops;
        tot_padded_ops  += bstats.padded_ops;
        tot_hw_cycles   += bstats.hw_cycles;
        tot_stall_cyc   += bstats.stall_cycles;
        last_hw_layers   = bstats.hw_layers;
        last_cpu_fb      = bstats.cpu_fallback_layers;

        for (b = 0u; b < batch; ++b) {
            uint32_t u = verify_sample_outputs(&pm, &io_sets[b], b % pm.bundle.hdr.num_samples, NULL);
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
    }
    if (wall_us == 0ULL) {
        wall_us = 1ULL;
    }

    memset(&dstats_after, 0, sizeof(dstats_after));
    (void)litenpu_get_device_stats(dev, &dstats_after);

    ncores = (dinfo->num_cores > 0u) ? dinfo->num_cores : 1u;
    if (ncores > LITENPU_MAX_CORES) {
        ncores = LITENPU_MAX_CORES;
    }

    gops_wall   = (double)tot_logical_ops / ((double)wall_us * 1000.0);
    gops_padded = (double)tot_padded_ops / ((double)wall_us * 1000.0);
    busy_us     = (tot_hw_cycles > 0ULL && npu_hz > 0.0)
        ? (((double)tot_hw_cycles * 1000000.0) / npu_hz)
        : 0.0;
    gops_busy   = (busy_us > 0.0)
        ? ((double)tot_logical_ops / (busy_us * 1000.0))
        : 0.0;
    if (tot_hw_cycles > 0ULL && dinfo->simd_k > 0u && dinfo->lanes_n > 0u) {
        double mac_mult = ((((ent->req_feat | minfo.required_features) & LITENPU_FEAT_LOWBIT) != 0u) &&
                           ((dinfo->feature_mask_any & LITENPU_FEAT_LOWBIT) != 0u)) ? 2.0 : 1.0;
        double peak_macs = (double)tot_hw_cycles * (double)dinfo->simd_k * (double)dinfo->lanes_n * mac_mult;
        mac_util = 100.0 * (((double)tot_logical_ops / 2.0) / peak_macs);
    } else {
        mac_util = 0.0;
    }
    duty_avg  = 100.0 * (busy_us / ((double)wall_us * (double)ncores));
    parallel  = busy_us / (double)wall_us;
    stall_pct = (tot_hw_cycles > 0ULL)
        ? (100.0 * (double)tot_stall_cyc / (double)tot_hw_cycles)
        : 0.0;
    {
        uint64_t total_jobs = (uint64_t)iters * (uint64_t)batch;
        double hw_wall_est = busy_us / (double)ncores;
        double ov_us = ((double)wall_us > hw_wall_est) ? ((double)wall_us - hw_wall_est) : 0.0;
        overhead_us_per_job = (total_jobs > 0ULL) ? (ov_us / (double)total_jobs) : 0.0;
    }

    if (ncores <= 1u) {
        balance = 100.0;
    } else {
        uint32_t c;
        for (c = 0u; c < ncores; ++c) {
            uint64_t dc = (dstats_after.per_core_completed[c] >= dstats_before.per_core_completed[c])
                ? (dstats_after.per_core_completed[c] - dstats_before.per_core_completed[c])
                : 0ULL;
            if (c == 0u || dc < min_c) min_c = dc;
            if (c == 0u || dc > max_c) max_c = dc;
        }
        balance = (max_c > 0ULL) ? (100.0 * (double)min_c / (double)max_c) : 100.0;
    }

    pass = (max_ulp == 0u);
    printf("[POST-PERF] workload=%s iters=%u batch=%u wall_us=%" PRIu64 " hw_cyc=%" PRIu64
           " hw_layers=%u cpu_fb=%u max_ulp=%u\n",
           ent->name, iters, batch, wall_us, tot_hw_cycles, last_hw_layers, last_cpu_fb, max_ulp);
    printf("[NPU-PERF] GOPS_wall=%.2f GOPS_busy=%.2f GOPS_padded=%.2f "
           "mac_util=%.1f%% duty_avg=%.1f%% parallel=%.2f stall_pct=%.1f%% "
           "overhead_us_per_job=%.1f qdepth=%u balance=%.1f%% "
           "npu_hz=%.0f npu_hz_src=%s RESULT=%s VERDICT=%s\n",
           gops_wall, gops_busy, gops_padded,
           mac_util, duty_avg, parallel, stall_pct,
           overhead_us_per_job, dstats_after.peak_qdepth, balance,
           npu_hz, npu_hz_src,
           pass ? "PASS" : "FAIL",
           pass ? ((last_hw_layers > 0u && last_cpu_fb == 0u) ? "HW_PASS" : "PASS") : "FAIL");
    fflush(stdout);

    for (b = 0u; b < batch; ++b) {
        free_io_set(&io_sets[b]);
    }
    free(io_sets);
    free(items);
    unload_post_model(&pm);
    return pass ? 0 : -1;
}

/* Main ----------------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    const char *uri_arg   = NULL;
    const char *post_dir  = "/usr/share/litenpu/post";
    const char *perf_mode = "short";
    uint32_t    iters     = 20u;
    bool        iters_set = false;
    uint32_t    batch     = 4u;
    uint32_t    mp_procs  = 1u;
    bool        test_kill9 = false;
    bool        quiet     = false;
    bool        no_irq    = false;
    int         i;

    litenpu_device_cfg_t  dcfg;
    litenpu_device_t     *dev = NULL;
    const char           *resolved_uri = NULL;
    litenpu_device_info_t dinfo;

    post_manifest_entry_t entries[POST_MAX_ENTRIES];
    uint32_t              num_entries = 0u;
    const post_manifest_entry_t *primary_func = NULL;
    const post_manifest_entry_t *primary_perf = NULL;

    uint32_t func_passed  = 0u;
    uint32_t func_skipped = 0u;
    uint32_t func_failed  = 0u;
    uint32_t global_max_ulp = 0u;
    uint64_t total_checked_bytes = 0ULL;
    bool     mp_ok    = true;
    bool     kill9_ok = true;
    bool     perf_ok  = true;
    bool     all_passed;
    int      rc;
    uint32_t idx;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--uri") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --uri requires an argument.\n");
                return 1;
            }
            uri_arg = argv[++i];
        } else if (strncmp(argv[i], "--uri=", 6) == 0) {
            uri_arg = argv[i] + 6;
        } else if (strcmp(argv[i], "--post-dir") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --post-dir requires an argument.\n");
                return 1;
            }
            post_dir = argv[++i];
        } else if (strncmp(argv[i], "--post-dir=", 11) == 0) {
            post_dir = argv[i] + 11;
        } else if (strcmp(argv[i], "--perf") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --perf requires off|short|full.\n");
                return 1;
            }
            perf_mode = argv[++i];
        } else if (strncmp(argv[i], "--perf=", 7) == 0) {
            perf_mode = argv[i] + 7;
        } else if (strcmp(argv[i], "--iters") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &iters)) {
                fprintf(stderr, "Error: --iters requires a valid integer.\n");
                return 1;
            }
            iters_set = true;
            ++i;
        } else if (strncmp(argv[i], "--iters=", 8) == 0) {
            if (!parse_u32_arg(argv[i] + 8, &iters)) {
                fprintf(stderr, "Error: --iters requires a valid integer.\n");
                return 1;
            }
            iters_set = true;
        } else if (strcmp(argv[i], "--batch") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &batch) || batch == 0u) {
                fprintf(stderr, "Error: --batch requires an integer >= 1.\n");
                return 1;
            }
            ++i;
        } else if (strncmp(argv[i], "--batch=", 8) == 0) {
            if (!parse_u32_arg(argv[i] + 8, &batch) || batch == 0u) {
                fprintf(stderr, "Error: --batch requires an integer >= 1.\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--multiprocess") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &mp_procs) || mp_procs == 0u) {
                fprintf(stderr, "Error: --multiprocess requires an integer >= 1.\n");
                return 1;
            }
            ++i;
        } else if (strncmp(argv[i], "--multiprocess=", 15) == 0) {
            if (!parse_u32_arg(argv[i] + 15, &mp_procs) || mp_procs == 0u) {
                fprintf(stderr, "Error: --multiprocess requires an integer >= 1.\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--test-kill9") == 0) {
            test_kill9 = true;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(argv[i], "--no-irq") == 0) {
            no_irq = true;
        } else if (argv[i][0] != '-') {
            uri_arg = argv[i];
        } else {
            fprintf(stderr, "Error: unknown option '%s'. Use --help for usage.\n", argv[i]);
            return 1;
        }
    }

    if (strcmp(perf_mode, "off") != 0 &&
        strcmp(perf_mode, "short") != 0 &&
        strcmp(perf_mode, "full") != 0) {
        fprintf(stderr, "Error: --perf must be off|short|full (got '%s').\n", perf_mode);
        return 1;
    }

    if (!iters_set) {
        if (strcmp(perf_mode, "full") == 0) {
            iters = 100u;
        } else if (strcmp(perf_mode, "short") == 0) {
            iters = 20u;
        } else {
            iters = 0u;
        }
    }

    if (parse_manifest_file(post_dir, entries, POST_MAX_ENTRIES, &num_entries) != 0) {
        return 1;
    }

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = !no_irq;

    if (uri_arg != NULL && uri_arg[0] != '\0') {
        rc = litenpu_open_uri(uri_arg, &dcfg, &dev);
        resolved_uri = uri_arg;
    } else {
        static const char *const k_probe_uris[1] = { "npu://" };
        size_t k;
        rc = LITENPU_ERR_NOT_FOUND;
        for (k = 0u; k < 1u; ++k) {
            rc = litenpu_open(k_probe_uris[k], &dcfg, &dev);
            if (rc == LITENPU_OK && dev != NULL) {
                resolved_uri = k_probe_uris[k];
                break;
            }
            dev = NULL;
        }
    }
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "[POST] FAIL: failed to open LiteNPU device (uri=%s): %s\n",
                (uri_arg != NULL) ? uri_arg : "auto", litenpu_strerror(rc));
        return 1;
    }

    memset(&dinfo, 0, sizeof(dinfo));
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[POST] FAIL: litenpu_get_device_info() failed: %s\n",
                litenpu_strerror(rc));
        litenpu_close(dev);
        return 1;
    }

    printf("[POST] device %s uri=%s cores=%u tile=%ux%ux%u simd_k=%u lanes_n=%u "
           "feature_mask=0x%02X feature_mask_any=0x%02X mem_total=%" PRIu64 " mem_free=%" PRIu64 "\n",
           dinfo.name, resolved_uri, dinfo.num_cores,
           dinfo.tile_m, dinfo.tile_n, dinfo.tile_k,
           dinfo.simd_k, dinfo.lanes_n,
           dinfo.feature_mask, dinfo.feature_mask_any,
           dinfo.mem_total_bytes, dinfo.mem_free_bytes);
    fflush(stdout);

    /* 1. [POST-FUNC] Capability-filtered model-level functional verification */
    for (idx = 0u; idx < num_entries; ++idx) {
        const post_manifest_entry_t *ent = &entries[idx];
        bool compat = ((ent->req_feat & ~dinfo.feature_mask_any) == 0u);

        if (compat) {
            if (primary_func == NULL && (ent->role == POST_ROLE_FUNC || ent->role == POST_ROLE_BOTH)) {
                primary_func = ent;
            }
            if ((ent->role == POST_ROLE_PERF || ent->role == POST_ROLE_BOTH) && primary_perf == NULL) {
                primary_perf = ent;
            }
        }

        if (ent->role != POST_ROLE_FUNC && ent->role != POST_ROLE_BOTH) {
            continue;
        }
        if (!compat) {
            if (!quiet) {
                printf("[POST-FUNC] %s: SKIP (req=0x%02X hw=0x%02X)\n",
                       ent->name, ent->req_feat, dinfo.feature_mask_any);
                fflush(stdout);
            }
            func_skipped += 1u;
            continue;
        }

        {
            uint32_t wulp = 0u;
            uint64_t wbytes = 0ULL;
            if (run_post_func_workload(dev, ent, quiet, &wulp, &wbytes) == 0) {
                func_passed += 1u;
            } else {
                func_failed += 1u;
            }
            if (wulp > global_max_ulp) {
                global_max_ulp = wulp;
            }
            total_checked_bytes += wbytes;
        }
    }

    if (primary_func == NULL) {
        for (idx = 0u; idx < num_entries; ++idx) {
            if ((entries[idx].req_feat & ~dinfo.feature_mask_any) == 0u) {
                primary_func = &entries[idx];
                break;
            }
        }
    }
    if (primary_perf == NULL) {
        primary_perf = primary_func;
    }

    {
        /* Close parent device BEFORE any fork() so child/parent never share open fd across fork. */
        if (mp_procs > 1u || test_kill9) {
            litenpu_close(dev);
            dev = NULL;
        }

        /* 2. [POST-MP] Optional multi-process concurrent 0-ULP stress */
        if (mp_procs > 1u) {
            if (primary_func == NULL) {
                fprintf(stderr, "[POST-MP] FAIL: no compatible functional workload in manifest\n");
                mp_ok = false;
            } else {
                uint32_t mp_iters = iters_set ? iters : 20u;
                if (mp_iters == 0u) {
                    mp_iters = 20u;
                }
                if (run_post_multiprocess(resolved_uri, !no_irq, primary_func, mp_procs, mp_iters, quiet) != 0) {
                    mp_ok = false;
                }
            }
        }

        /* 3. [POST-KILL9] Optional SIGKILL cleanup & concurrent 0-ULP verification */
        if (test_kill9) {
            if (primary_func == NULL || primary_perf == NULL) {
                fprintf(stderr, "[POST-KILL9] FAIL: no compatible workload in manifest\n");
                kill9_ok = false;
            } else if (run_post_kill9(resolved_uri, !no_irq, primary_perf, primary_func, &dev) != 0) {
                kill9_ok = false;
            }
        }

        /* 4. [POST-PERF] Batched sustained throughput & telemetry */
        if (strcmp(perf_mode, "off") != 0 && iters > 0u) {
            if (dev == NULL) {
                rc = litenpu_open_uri(resolved_uri, &dcfg, &dev);
                if (rc != LITENPU_OK || dev == NULL) {
                    fprintf(stderr, "[POST-PERF] FAIL: reopen '%s' failed: %s\n",
                            resolved_uri, litenpu_strerror(rc));
                    perf_ok = false;
                    dev = NULL;
                }
            }
            if (dev != NULL) {
                if (primary_perf == NULL) {
                    fprintf(stderr, "[POST-PERF] FAIL: no compatible workload for POST-PERF\n");
                    perf_ok = false;
                } else if (run_post_perf(dev, &dinfo, primary_perf, iters, batch) != 0) {
                    perf_ok = false;
                }
            }
        }
    }

    if (dev != NULL) {
        litenpu_close(dev);
        dev = NULL;
    }

    all_passed = (func_failed == 0u &&
                  func_passed > 0u &&
                  global_max_ulp == 0u &&
                  mp_ok &&
                  kill9_ok &&
                  perf_ok);

    printf("[POST] summary passed=%u skipped=%u failed=%u checked_bytes=%" PRIu64
           " max_ulp=%u RESULT: %s\n",
           func_passed, func_skipped, func_failed, total_checked_bytes, global_max_ulp,
           all_passed ? "PASS (0-ULP)" : "FAIL");
    printf("[POST] %s\n", all_passed ? "PASS (0-ULP)" : "FAIL");
    fflush(stdout);
    return all_passed ? 0 : 1;
}
