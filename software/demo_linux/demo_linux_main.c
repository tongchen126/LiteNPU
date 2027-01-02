/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Portable C11 user-space inference and performance demo for LiteNPU on RISC-V
 * Linux (NPU character-device kernel driver via `npu://`, or `mock://` in opt-in host test builds).
 *
 * Built strictly against the public `litenpu.h` API and `liblitenpu.so`.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu.h"

#define DEMO_MAX_THREADS 16u

/* `"LNSM"` Sample Bundle Format (`samples.bin`, version 1) ------------------------------------- */

#define LNSM_MAGIC   0x4D534E4Cu
#define LNSM_VERSION 1u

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

/* Helpers -------------------------------------------------------------------------------------- */

static void print_usage(const char *prog)
{
    printf(
        "Usage: %s [OPTIONS...]\n"
        "\n"
        "Run LiteNPU inference on RISC-V Linux (`npu://`; opt-in host test builds may use `mock://`)\n"
        "using `liblitenpu.so` public Session/BO APIs with 0-ULP verification and `[NPU-PERF]`\n"
        "throughput reporting.\n"
        "\n"
        "Options:\n"
        "  --uri <URI>       Device URI (default: auto-probe npu://)\n"
        "  --pkg <PATH>      Compiled .pkg.bin path (default: /usr/share/litenpu/model.pkg.bin)\n"
        "  --samples <PATH>  Golden samples.bin path (default: /usr/share/litenpu/samples.bin)\n"
        "  --limit <N>       Maximum number of samples from samples.bin (default: all)\n"
        "  --batch <N>       Batch size per iteration (default: 1)\n"
        "  --threads <T>     Concurrent worker sessions on shared device/model (default: 1, max: 16)\n"
        "  --iters <N>       Timed iterations reusing samples round-robin (default: 0 = sweep once)\n"
        "  --warmup <M>      Warmup iterations before timing (default: 0, or 1 if --iters > 0)\n"
        "  --async           Use `litenpu_session_run_async` + `litenpu_session_wait` pipelining\n"
        "  --group-wait      Use `LITENPU_BATCH_FLAG_GROUP_WAIT`\n"
        "  --verify-only     Skip warmup/perf loop and verify all samples 0-ULP\n"
        "  --perf-only       Pre-fill inputs once before timed loop and skip ULP checks\n"
        "  --strict-hw       Reject models requiring CPU fallback (`LITENPU_FALLBACK_DISABLED`)\n"
        "  --cpu-only        Force every layer onto CPU (`LITENPU_FALLBACK_FORCE_CPU`, no HW jobs)\n"
        "  --no-irq          Disable interrupt waiting (`enable_irqs = false`)\n"
        "  --zero-copy       Use `litenpu_bo_alloc` zero-copy DMA buffers (default)\n"
        "  --user-buf        Use `calloc` user-space buffers instead of BOs\n"
        "  -h, --help        Show this help message and exit\n"
        "\n"
        "Stress example (strict hardware, async pipeline, batch=8, 200 timed iters):\n"
        "  %s --uri npu://0 \\\n"
        "      --pkg build/demo_pcie_linux/models/model.pkg.bin \\\n"
        "      --samples build/demo_pcie_linux/models/samples.bin \\\n"
        "      --strict-hw --batch 8 --iters 200 --warmup 10 --async --perf-only\n",
        (prog != NULL) ? prog : "litenpu_demo",
        (prog != NULL) ? prog : "litenpu_demo");
}

static uint64_t monotonic_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool parse_u32_arg(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long val;
    if (s == NULL || *s == '\0') {
        return false;
    }
    errno = 0;
    val = strtoul(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0' || val > 0xFFFFFFFFUL) {
        return false;
    }
    *out = (uint32_t)val;
    return true;
}

typedef struct {
    double      mhz;
    const char *source;
} demo_npu_clk_t;

static demo_npu_clk_t resolve_npu_clk(litenpu_device_t *dev)
{
    demo_npu_clk_t clk;
    const char *env = getenv("LITENPU_NPU_HZ");
    char *end = NULL;
    double hz;

    clk.mhz = 100.0;
    clk.source = "fallback-100MHz";

    if (env != NULL && *env != '\0') {
        errno = 0;
        hz = strtod(env, &end);
        if (errno == 0 && end != env && *end == '\0' && isfinite(hz) && hz > 0.0) {
            clk.mhz = hz / 1.0e6;
            clk.source = "env-override";
            fprintf(stderr,
                    "[RISCV-LINUX-DEMO] NPU clock %.1f MHz from explicit LITENPU_NPU_HZ override\n",
                    clk.mhz);
            return clk;
        }
        fprintf(stderr,
                "[RISCV-LINUX-DEMO] WARN: invalid LITENPU_NPU_HZ='%s'; "
                "trying litenpu_get_hw_info()\n",
                env);
    }

    if (dev != NULL) {
        litenpu_hw_info_t hw_info;
        memset(&hw_info, 0, sizeof(hw_info));
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL) {
            clk.mhz = (double)hw_info.npu_clk_hz / 1.0e6;
            clk.source = "hw-info";
            return clk;
        }
    }

    fprintf(stderr,
            "[RISCV-LINUX-DEMO] WARN: NPU clock unavailable from litenpu_get_hw_info(); "
            "assuming 100.0 MHz (set LITENPU_NPU_HZ to override)\n");
    return clk;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    if (va < vb) {
        return -1;
    }
    if (va > vb) {
        return 1;
    }
    return 0;
}

static size_t align_up_64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static bool safe_align_up_64(uint64_t n, size_t *out)
{
    uint64_t aligned;
    if (n > (uint64_t)SIZE_MAX - 63ULL) {
        return false;
    }
    aligned = (n + 63ULL) & ~63ULL;
    if (aligned > (uint64_t)SIZE_MAX) {
        return false;
    }
    *out = (size_t)aligned;
    return true;
}

static const char *dtype_name(uint8_t dt)
{
    switch ((litenpu_dtype_t)dt) {
    case LITENPU_DTYPE_INT8:  return "INT8";
    case LITENPU_DTYPE_UINT8: return "UINT8";
    case LITENPU_DTYPE_INT16: return "INT16";
    case LITENPU_DTYPE_INT32: return "INT32";
    case LITENPU_DTYPE_INT4:  return "INT4";
    case LITENPU_DTYPE_UINT4: return "UINT4";
    case LITENPU_DTYPE_FP16:  return "FP16";
    case LITENPU_DTYPE_BF16:  return "BF16";
    case LITENPU_DTYPE_FP32:  return "FP32";
    default:                  return "UNKNOWN";
    }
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

static void format_feature_mask(uint32_t mask, char *buf, size_t cap)
{
    static const struct {
        uint32_t    bit;
        const char *name;
    } k_feats[] = {
        { LITENPU_FEAT_POINTWISE,   "POINTWISE" },
        { LITENPU_FEAT_SPATIAL2D,   "SPATIAL2D" },
        { LITENPU_FEAT_TRANSFORMER, "TRANSFORMER" },
        { LITENPU_FEAT_LOWBIT,      "LOWBIT" }
    };
    size_t pos = 0u;
    size_t i;

    if (cap == 0u) {
        return;
    }
    pos += (size_t)snprintf(buf + pos, cap - pos, "CORE_BASE");
    for (i = 0u; i < sizeof(k_feats) / sizeof(k_feats[0]); ++i) {
        if ((mask & k_feats[i].bit) != 0u && pos < cap) {
            pos += (size_t)snprintf(buf + pos, cap - pos, "|%s", k_feats[i].name);
        }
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

static int load_samples_bundle(const char *path, lnsm_bundle_t *out)
{
    FILE *fp = NULL;
    long fsz_l;
    uint64_t total_io;
    uint64_t desc_bytes64;
    uint64_t stride64 = 0ULL;
    uint64_t need_bytes64;
    size_t fsz;
    uint8_t *blob = NULL;
    size_t desc_bytes;
    uint32_t j;

    memset(out, 0, sizeof(*out));
    fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: failed to open samples '%s': %s\n",
                path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (fsz_l = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: failed to stat samples '%s'\n", path);
        fclose(fp);
        return -1;
    }
    if ((uint64_t)fsz_l > (uint64_t)SIZE_MAX) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: samples file too large (%ld bytes)\n", fsz_l);
        fclose(fp);
        return -1;
    }
    fsz = (size_t)fsz_l;
    if (fsz < sizeof(lnsm_header_t)) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: samples file too small (%zu bytes)\n", fsz);
        fclose(fp);
        return -1;
    }
    blob = (uint8_t *)malloc(fsz);
    if (blob == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: out of memory reading %zu bytes\n", fsz);
        fclose(fp);
        return -1;
    }
    if (fread(blob, 1u, fsz, fp) != fsz) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: short read on '%s'\n", path);
        free(blob);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    memcpy(&out->hdr, blob, sizeof(lnsm_header_t));
    if (out->hdr.magic != LNSM_MAGIC || out->hdr.version != LNSM_VERSION) {
        fprintf(stderr,
                "[RISCV-LINUX-DEMO] ERROR: invalid samples header magic=0x%08X version=%u\n",
                out->hdr.magic, out->hdr.version);
        free(blob);
        return -1;
    }
    if (out->hdr.num_samples == 0u || out->hdr.num_inputs == 0u || out->hdr.num_outputs == 0u) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: empty sample/IO counts in '%s'\n", path);
        free(blob);
        return -1;
    }

    total_io = (uint64_t)out->hdr.num_inputs + (uint64_t)out->hdr.num_outputs;
    if (total_io > (UINT64_MAX / (uint64_t)sizeof(lnsm_io_desc_t))) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: IO descriptor table overflow in '%s'\n", path);
        free(blob);
        return -1;
    }
    desc_bytes64 = total_io * (uint64_t)sizeof(lnsm_io_desc_t);
    if (desc_bytes64 > (uint64_t)SIZE_MAX - (uint64_t)sizeof(lnsm_header_t) ||
        (uint64_t)fsz < (uint64_t)sizeof(lnsm_header_t) + desc_bytes64) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: truncated IO descriptors in '%s'\n", path);
        free(blob);
        return -1;
    }
    desc_bytes = (size_t)desc_bytes64;

    out->in_descs  = (const lnsm_io_desc_t *)(blob + sizeof(lnsm_header_t));
    out->out_descs = out->in_descs + out->hdr.num_inputs;
    out->payload   = blob + sizeof(lnsm_header_t) + desc_bytes;

    for (j = 0u; j < out->hdr.num_inputs; ++j) {
        uint64_t raw_sz = (uint64_t)out->in_descs[j].byte_size;
        uint64_t aligned_sz = (raw_sz + 63ULL) & ~63ULL;
        if (stride64 > UINT64_MAX - aligned_sz) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: sample input stride overflow in '%s'\n", path);
            free(blob);
            return -1;
        }
        stride64 += aligned_sz;
    }
    for (j = 0u; j < out->hdr.num_outputs; ++j) {
        uint64_t raw_sz = (uint64_t)out->out_descs[j].byte_size;
        uint64_t aligned_sz = (raw_sz + 63ULL) & ~63ULL;
        if (stride64 > UINT64_MAX - aligned_sz) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: sample output stride overflow in '%s'\n", path);
            free(blob);
            return -1;
        }
        stride64 += aligned_sz;
    }
    if (stride64 > (uint64_t)SIZE_MAX) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: sample stride exceeds address space in '%s'\n", path);
        free(blob);
        return -1;
    }
    if (stride64 > 0ULL &&
        (uint64_t)out->hdr.num_samples >
            ((UINT64_MAX - (uint64_t)sizeof(lnsm_header_t) - desc_bytes64) / stride64)) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: samples payload size overflow in '%s'\n", path);
        free(blob);
        return -1;
    }
    need_bytes64 = (uint64_t)sizeof(lnsm_header_t) + desc_bytes64 +
                   (uint64_t)out->hdr.num_samples * stride64;
    if ((uint64_t)fsz < need_bytes64) {
        fprintf(stderr,
                "[RISCV-LINUX-DEMO] ERROR: truncated samples payload (got %zu, need %" PRIu64 ")\n",
                fsz, need_bytes64);
        free(blob);
        return -1;
    }

    out->blob          = blob;
    out->blob_bytes    = fsz;
    out->sample_stride = (size_t)stride64;
    return 0;
}

static void fill_slot_inputs(
    const lnsm_bundle_t     *bundle,
    uint32_t                 sample_idx,
    const litenpu_io_info_t *in_infos,
    uint32_t                 num_in,
    void                   **slot_in_ptrs)
{
    const uint8_t *cursor = bundle->payload + ((size_t)sample_idx * bundle->sample_stride);
    uint32_t j;

    for (j = 0u; j < num_in; ++j) {
        memcpy(slot_in_ptrs[j], cursor, in_infos[j].byte_size);
        cursor += align_up_64((size_t)in_infos[j].byte_size);
    }
}

static void zero_slot_outputs(
    const litenpu_io_info_t *out_infos,
    uint32_t                 num_out,
    void                   **slot_out_ptrs)
{
    uint32_t j;
    for (j = 0u; j < num_out; ++j) {
        memset(slot_out_ptrs[j], 0, out_infos[j].byte_size);
    }
}

static uint32_t check_slot_outputs_ulp(
    const lnsm_bundle_t     *bundle,
    uint32_t                 sample_idx,
    const litenpu_io_info_t *in_infos,
    uint32_t                 num_in,
    const litenpu_io_info_t *out_infos,
    uint32_t                 num_out,
    void *const             *slot_out_ptrs,
    uint64_t                *checked_bytes_inout)
{
    const uint8_t *cursor = bundle->payload + ((size_t)sample_idx * bundle->sample_stride);
    uint32_t max_ulp = 0u;
    uint32_t j;

    for (j = 0u; j < num_in; ++j) {
        cursor += align_up_64((size_t)in_infos[j].byte_size);
    }
    for (j = 0u; j < num_out; ++j) {
        uint32_t u = compute_buffer_max_ulp(
            slot_out_ptrs[j],
            cursor,
            out_infos[j].byte_size,
            out_infos[j].dtype
        );
        if (u > max_ulp) {
            max_ulp = u;
        }
        *checked_bytes_inout += (uint64_t)out_infos[j].byte_size;
        cursor += align_up_64((size_t)out_infos[j].byte_size);
    }
    return max_ulp;
}

static int run_one_batch_exec(
    litenpu_session_t          *sess,
    bool                        use_async,
    bool                        group_wait,
    uint32_t                    chunk_n,
    uint32_t                    num_in,
    uint32_t                    num_out,
    const litenpu_tensor_view_t *in_views,
    litenpu_tensor_view_t       *out_views,
    const litenpu_batch_item_t  *batch_items,
    litenpu_async_handle_t      *handles,
    litenpu_run_stats_t         *stats_out)
{
    int rc = LITENPU_OK;

    memset(stats_out, 0, sizeof(*stats_out));

    if (use_async) {
        uint32_t head = 0u;
        uint32_t tail = 0u;
        uint32_t in_flight = 0u;
        uint32_t k;

        for (k = 0u; k < chunk_n; ++k) {
            const litenpu_tensor_view_t *iv = in_views + ((size_t)k * num_in);
            litenpu_tensor_view_t *ov = out_views + ((size_t)k * num_out);

            for (;;) {
                rc = litenpu_session_run_async(
                    sess, iv, num_in, ov, num_out, &handles[tail]);
                if ((rc == LITENPU_ERR_BUSY || rc == LITENPU_ERR_POOL_EXHAUSTED) && in_flight > 0u) {
                    litenpu_run_stats_t fstats;
                    int wrc;
                    memset(&fstats, 0, sizeof(fstats));
                    wrc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
                    head = (head + 1u) % chunk_n;
                    in_flight -= 1u;
                    if (wrc != LITENPU_OK) {
                        rc = wrc;
                        goto drain_async;
                    }
                    stats_out->hw_cycles          += fstats.hw_cycles;
                    stats_out->stall_cycles       += fstats.stall_cycles;
                    stats_out->logical_ops        += fstats.logical_ops;
                    stats_out->padded_ops         += fstats.padded_ops;
                    stats_out->total_layers        = fstats.total_layers;
                    stats_out->hw_layers           = fstats.hw_layers;
                    stats_out->cpu_fallback_layers = fstats.cpu_fallback_layers;
                    continue;
                }
                break;
            }
            if (rc != LITENPU_OK) {
                goto drain_async;
            }
            tail = (tail + 1u) % chunk_n;
            in_flight += 1u;
        }

drain_async:
        while (in_flight > 0u) {
            litenpu_run_stats_t fstats;
            int wrc;
            memset(&fstats, 0, sizeof(fstats));
            wrc = litenpu_session_wait(sess, handles[head], 0u, &fstats);
            head = (head + 1u) % chunk_n;
            in_flight -= 1u;
            if (rc == LITENPU_OK && wrc != LITENPU_OK) {
                rc = wrc;
            } else if (wrc == LITENPU_OK) {
                stats_out->hw_cycles          += fstats.hw_cycles;
                stats_out->stall_cycles       += fstats.stall_cycles;
                stats_out->logical_ops        += fstats.logical_ops;
                stats_out->padded_ops         += fstats.padded_ops;
                stats_out->total_layers        = fstats.total_layers;
                stats_out->hw_layers           = fstats.hw_layers;
                stats_out->cpu_fallback_layers = fstats.cpu_fallback_layers;
            }
        }
        return rc;
    }

    if (group_wait || chunk_n > 1u) {
        uint32_t flags = group_wait
            ? LITENPU_BATCH_FLAG_GROUP_WAIT
            : 0u;
        return litenpu_session_run_batch(sess, batch_items, chunk_n, flags, stats_out);
    }

    return litenpu_session_run(sess, in_views, num_in, out_views, num_out, stats_out);
}

/* Multi-Thread Worker Support (`--threads <T>`) ------------------------------------------------ */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    uint32_t        count;
    uint32_t        waiting;
    uint32_t        generation;
} demo_barrier_t;

static int demo_barrier_init(demo_barrier_t *bar, uint32_t count)
{
    if (pthread_mutex_init(&bar->mu, NULL) != 0) {
        return -1;
    }
    if (pthread_cond_init(&bar->cv, NULL) != 0) {
        pthread_mutex_destroy(&bar->mu);
        return -1;
    }
    bar->count      = count;
    bar->waiting    = 0u;
    bar->generation = 0u;
    return 0;
}

static void demo_barrier_destroy(demo_barrier_t *bar)
{
    pthread_cond_destroy(&bar->cv);
    pthread_mutex_destroy(&bar->mu);
}

static void demo_barrier_wait(demo_barrier_t *bar)
{
    uint32_t gen;
    pthread_mutex_lock(&bar->mu);
    gen = bar->generation;
    bar->waiting += 1u;
    if (bar->waiting >= bar->count) {
        bar->waiting = 0u;
        bar->generation += 1u;
        pthread_cond_broadcast(&bar->cv);
    } else {
        while (bar->generation == gen) {
            pthread_cond_wait(&bar->cv, &bar->mu);
        }
    }
    pthread_mutex_unlock(&bar->mu);
}

typedef struct {
    litenpu_device_t        *dev;
    litenpu_model_t         *model;
    const lnsm_bundle_t     *bundle;
    const litenpu_io_info_t *in_infos;
    const litenpu_io_info_t *out_infos;
    uint32_t                 num_in;
    uint32_t                 num_out;
    uint32_t                 eff_samples;
    uint32_t                 batch;
    uint32_t                 iters;
    uint32_t                 warmup;
    uint32_t                 num_timed_iters;
    bool                     use_async;
    bool                     group_wait;
    bool                     perf_only;
    bool                     zero_copy;
    demo_barrier_t          *bar_warmup_done;
    demo_barrier_t          *bar_start_timed;
    demo_barrier_t          *bar_timed_done;
} demo_mt_shared_t;

typedef struct {
    uint32_t                 tid;
    const demo_mt_shared_t  *sh;
    litenpu_session_t       *sess;
    litenpu_bo_t           **in_bos;
    litenpu_bo_t           **out_bos;
    void                   **in_ptrs;
    void                   **out_ptrs;
    litenpu_tensor_view_t   *in_views;
    litenpu_tensor_view_t   *out_views;
    litenpu_batch_item_t    *batch_items;
    litenpu_async_handle_t  *async_handles;
    uint64_t                *iter_lats_us;
    uint32_t                 completed_iters;
    uint32_t                 max_ulp;
    uint64_t                 checked_bytes;
    uint64_t                 logical_ops;
    uint64_t                 padded_ops;
    uint64_t                 hw_cycles;
    uint64_t                 stall_cycles;
    uint64_t                 jobs_timed;
    bool                     ok;
} demo_worker_t;

static void demo_worker_destroy(demo_worker_t *w)
{
    uint32_t b, j;
    const demo_mt_shared_t *sh;
    if (w == NULL || w->sh == NULL) {
        return;
    }
    sh = w->sh;
    if (w->in_ptrs != NULL || w->in_bos != NULL) {
        for (b = 0u; b < sh->batch; ++b) {
            for (j = 0u; j < sh->num_in; ++j) {
                size_t idx = (size_t)b * sh->num_in + j;
                if (sh->zero_copy) {
                    if (w->in_bos != NULL && w->in_bos[idx] != NULL && sh->dev != NULL) {
                        (void)litenpu_bo_free(sh->dev, w->in_bos[idx]);
                    }
                } else if (w->in_ptrs != NULL) {
                    free(w->in_ptrs[idx]);
                }
            }
        }
    }
    if (w->out_ptrs != NULL || w->out_bos != NULL) {
        for (b = 0u; b < sh->batch; ++b) {
            for (j = 0u; j < sh->num_out; ++j) {
                size_t idx = (size_t)b * sh->num_out + j;
                if (sh->zero_copy) {
                    if (w->out_bos != NULL && w->out_bos[idx] != NULL && sh->dev != NULL) {
                        (void)litenpu_bo_free(sh->dev, w->out_bos[idx]);
                    }
                } else if (w->out_ptrs != NULL) {
                    free(w->out_ptrs[idx]);
                }
            }
        }
    }
    free(w->iter_lats_us);
    free(w->async_handles);
    free(w->batch_items);
    free(w->in_bos);
    free(w->out_bos);
    free(w->in_ptrs);
    free(w->out_ptrs);
    free(w->in_views);
    free(w->out_views);
    if (w->sess != NULL) {
        litenpu_session_destroy(w->sess);
    }
    memset(w, 0, sizeof(*w));
}

static int demo_worker_init(
    demo_worker_t          *w,
    uint32_t                tid,
    const demo_mt_shared_t *sh)
{
    litenpu_session_cfg_t scfg;
    uint32_t b, j;
    int rc;

    memset(w, 0, sizeof(*w));
    w->tid = tid;
    w->sh  = sh;
    w->ok  = true;

    litenpu_session_cfg_init_default(&scfg);
    scfg.thread_safe = true;
    rc = litenpu_session_create(sh->model, &scfg, &w->sess);
    if (rc != LITENPU_OK || w->sess == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u litenpu_session_create() failed: %s\n",
                tid, litenpu_strerror(rc));
        return -1;
    }

    w->in_bos        = (litenpu_bo_t **)calloc((size_t)sh->batch * sh->num_in, sizeof(*w->in_bos));
    w->out_bos       = (litenpu_bo_t **)calloc((size_t)sh->batch * sh->num_out, sizeof(*w->out_bos));
    w->in_ptrs       = (void **)calloc((size_t)sh->batch * sh->num_in, sizeof(*w->in_ptrs));
    w->out_ptrs      = (void **)calloc((size_t)sh->batch * sh->num_out, sizeof(*w->out_ptrs));
    w->in_views      = (litenpu_tensor_view_t *)calloc((size_t)sh->batch * sh->num_in, sizeof(*w->in_views));
    w->out_views     = (litenpu_tensor_view_t *)calloc((size_t)sh->batch * sh->num_out, sizeof(*w->out_views));
    w->batch_items   = (litenpu_batch_item_t *)calloc(sh->batch, sizeof(*w->batch_items));
    w->async_handles = (litenpu_async_handle_t *)calloc(sh->batch, sizeof(*w->async_handles));
    w->iter_lats_us  = (uint64_t *)calloc(sh->num_timed_iters, sizeof(*w->iter_lats_us));
    if (w->in_bos == NULL || w->out_bos == NULL || w->in_ptrs == NULL || w->out_ptrs == NULL ||
        w->in_views == NULL || w->out_views == NULL || w->batch_items == NULL ||
        w->async_handles == NULL || w->iter_lats_us == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u host allocation failed\n", tid);
        demo_worker_destroy(w);
        return -1;
    }

    for (b = 0u; b < sh->batch; ++b) {
        for (j = 0u; j < sh->num_in; ++j) {
            size_t idx = (size_t)b * sh->num_in + j;
            size_t alloc_sz = 0u;
            if (!safe_align_up_64((uint64_t)sh->in_infos[j].byte_size, &alloc_sz)) {
                demo_worker_destroy(w);
                return -1;
            }
            if (alloc_sz == 0u) alloc_sz = 64u;
            if (sh->zero_copy) {
                rc = litenpu_bo_alloc(sh->dev, LITENPU_BO_INPUT, (uint64_t)alloc_sz, &w->in_bos[idx]);
                if (rc != LITENPU_OK || w->in_bos[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u bo_alloc(in[%u][%u]) failed: %s\n",
                            tid, b, j, litenpu_strerror(rc));
                    demo_worker_destroy(w);
                    return -1;
                }
                w->in_ptrs[idx] = litenpu_bo_host_ptr(w->in_bos[idx]);
                if (w->in_ptrs[idx] == NULL) {
                    demo_worker_destroy(w);
                    return -1;
                }
            } else {
                w->in_ptrs[idx] = calloc(1u, alloc_sz);
                if (w->in_ptrs[idx] == NULL) {
                    demo_worker_destroy(w);
                    return -1;
                }
            }
            litenpu_tensor_view_init(&w->in_views[idx]);
            w->in_views[idx].bo        = sh->zero_copy ? w->in_bos[idx] : NULL;
            w->in_views[idx].bo_offset = 0ULL;
            w->in_views[idx].data      = w->in_ptrs[idx];
            populate_tensor_view_shape(&w->in_views[idx], &sh->in_infos[j]);
        }

        for (j = 0u; j < sh->num_out; ++j) {
            size_t idx = (size_t)b * sh->num_out + j;
            size_t alloc_sz = 0u;
            if (!safe_align_up_64((uint64_t)sh->out_infos[j].byte_size, &alloc_sz)) {
                demo_worker_destroy(w);
                return -1;
            }
            if (alloc_sz == 0u) alloc_sz = 64u;
            if (sh->zero_copy) {
                rc = litenpu_bo_alloc(sh->dev, LITENPU_BO_OUTPUT, (uint64_t)alloc_sz, &w->out_bos[idx]);
                if (rc != LITENPU_OK || w->out_bos[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u bo_alloc(out[%u][%u]) failed: %s\n",
                            tid, b, j, litenpu_strerror(rc));
                    demo_worker_destroy(w);
                    return -1;
                }
                w->out_ptrs[idx] = litenpu_bo_host_ptr(w->out_bos[idx]);
                if (w->out_ptrs[idx] == NULL) {
                    demo_worker_destroy(w);
                    return -1;
                }
            } else {
                w->out_ptrs[idx] = calloc(1u, alloc_sz);
                if (w->out_ptrs[idx] == NULL) {
                    demo_worker_destroy(w);
                    return -1;
                }
            }
            litenpu_tensor_view_init(&w->out_views[idx]);
            w->out_views[idx].bo        = sh->zero_copy ? w->out_bos[idx] : NULL;
            w->out_views[idx].bo_offset = 0ULL;
            w->out_views[idx].data      = w->out_ptrs[idx];
            populate_tensor_view_shape(&w->out_views[idx], &sh->out_infos[j]);
        }

        w->batch_items[b].inputs  = &w->in_views[(size_t)b * sh->num_in];
        w->batch_items[b].num_in  = sh->num_in;
        w->batch_items[b].outputs = &w->out_views[(size_t)b * sh->num_out];
        w->batch_items[b].num_out = sh->num_out;

        fill_slot_inputs(
            sh->bundle,
            (tid * sh->batch + b) % sh->eff_samples,
            sh->in_infos,
            sh->num_in,
            &w->in_ptrs[(size_t)b * sh->num_in]);
        zero_slot_outputs(
            sh->out_infos,
            sh->num_out,
            &w->out_ptrs[(size_t)b * sh->num_out]);
    }
    return 0;
}

static void *demo_worker_thread(void *arg)
{
    demo_worker_t *w = (demo_worker_t *)arg;
    const demo_mt_shared_t *sh = w->sh;
    uint32_t b, it;
    int rc;

    for (b = 0u; b < sh->warmup; ++b) {
        litenpu_run_stats_t wstats;
        rc = run_one_batch_exec(
            w->sess, sh->use_async, sh->group_wait, sh->batch, sh->num_in, sh->num_out,
            w->in_views, w->out_views, w->batch_items, w->async_handles, &wstats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u warmup iter %u failed: %s (%s)\n",
                    w->tid, b, litenpu_strerror(rc), litenpu_session_last_error(w->sess));
            w->ok = false;
            break;
        }
    }

    demo_barrier_wait(sh->bar_warmup_done);
    demo_barrier_wait(sh->bar_start_timed);

    if (w->ok) {
        if (sh->iters > 0u && sh->perf_only) {
            for (it = 0u; it < sh->iters; ++it) {
                litenpu_run_stats_t rstats;
                uint64_t t_a = monotonic_now_ns();
                rc = run_one_batch_exec(
                    w->sess, sh->use_async, sh->group_wait, sh->batch, sh->num_in, sh->num_out,
                    w->in_views, w->out_views, w->batch_items, w->async_handles, &rstats);
                uint64_t t_b = monotonic_now_ns();
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u iter %u failed: %s (%s)\n",
                            w->tid, it, litenpu_strerror(rc), litenpu_session_last_error(w->sess));
                    w->ok = false;
                    break;
                }
                if (w->completed_iters < sh->num_timed_iters) {
                    w->iter_lats_us[w->completed_iters++] = (t_b >= t_a) ? ((t_b - t_a) / 1000ULL) : 0ULL;
                } else {
                    w->completed_iters += 1u;
                }
                w->logical_ops  += rstats.logical_ops;
                w->padded_ops   += rstats.padded_ops;
                w->hw_cycles    += rstats.hw_cycles;
                w->stall_cycles += rstats.stall_cycles;
                w->jobs_timed   += (uint64_t)sh->batch;
            }
        } else if (sh->iters > 0u) {
            for (it = 0u; it < sh->iters; ++it) {
                litenpu_run_stats_t rstats;
                uint64_t t_a, t_b;
                for (b = 0u; b < sh->batch; ++b) {
                    uint32_t s_idx = ((w->tid * sh->iters + it) * sh->batch + b) % sh->eff_samples;
                    fill_slot_inputs(sh->bundle, s_idx, sh->in_infos, sh->num_in,
                                     &w->in_ptrs[(size_t)b * sh->num_in]);
                    zero_slot_outputs(sh->out_infos, sh->num_out,
                                      &w->out_ptrs[(size_t)b * sh->num_out]);
                }
                t_a = monotonic_now_ns();
                rc = run_one_batch_exec(
                    w->sess, sh->use_async, sh->group_wait, sh->batch, sh->num_in, sh->num_out,
                    w->in_views, w->out_views, w->batch_items, w->async_handles, &rstats);
                t_b = monotonic_now_ns();
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u iter %u failed: %s (%s)\n",
                            w->tid, it, litenpu_strerror(rc), litenpu_session_last_error(w->sess));
                    w->ok = false;
                    break;
                }
                if (w->completed_iters < sh->num_timed_iters) {
                    w->iter_lats_us[w->completed_iters++] = (t_b >= t_a) ? ((t_b - t_a) / 1000ULL) : 0ULL;
                } else {
                    w->completed_iters += 1u;
                }
                w->logical_ops  += rstats.logical_ops;
                w->padded_ops   += rstats.padded_ops;
                w->hw_cycles    += rstats.hw_cycles;
                w->stall_cycles += rstats.stall_cycles;
                w->jobs_timed   += (uint64_t)sh->batch;

                for (b = 0u; b < sh->batch; ++b) {
                    uint32_t s_idx = ((w->tid * sh->iters + it) * sh->batch + b) % sh->eff_samples;
                    uint32_t u = check_slot_outputs_ulp(
                        sh->bundle, s_idx, sh->in_infos, sh->num_in, sh->out_infos, sh->num_out,
                        &w->out_ptrs[(size_t)b * sh->num_out], &w->checked_bytes);
                    if (u > w->max_ulp) {
                        w->max_ulp = u;
                    }
                }
            }
        } else {
            uint32_t s_base = 0u;
            while (s_base < sh->eff_samples) {
                uint32_t chunk_n = sh->eff_samples - s_base;
                litenpu_run_stats_t rstats;
                uint64_t t_a, t_b;
                if (chunk_n > sh->batch) {
                    chunk_n = sh->batch;
                }
                for (b = 0u; b < chunk_n; ++b) {
                    fill_slot_inputs(sh->bundle, s_base + b, sh->in_infos, sh->num_in,
                                     &w->in_ptrs[(size_t)b * sh->num_in]);
                    zero_slot_outputs(sh->out_infos, sh->num_out,
                                      &w->out_ptrs[(size_t)b * sh->num_out]);
                }
                t_a = monotonic_now_ns();
                rc = run_one_batch_exec(
                    w->sess, sh->use_async, sh->group_wait, chunk_n, sh->num_in, sh->num_out,
                    w->in_views, w->out_views, w->batch_items, w->async_handles, &rstats);
                t_b = monotonic_now_ns();
                if (rc != LITENPU_OK) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: thread %u sample %u failed: %s (%s)\n",
                            w->tid, s_base, litenpu_strerror(rc), litenpu_session_last_error(w->sess));
                    w->ok = false;
                    break;
                }
                if (w->completed_iters < sh->num_timed_iters) {
                    w->iter_lats_us[w->completed_iters++] = (t_b >= t_a) ? ((t_b - t_a) / 1000ULL) : 0ULL;
                } else {
                    w->completed_iters += 1u;
                }
                w->logical_ops  += rstats.logical_ops;
                w->padded_ops   += rstats.padded_ops;
                w->hw_cycles    += rstats.hw_cycles;
                w->stall_cycles += rstats.stall_cycles;
                w->jobs_timed   += (uint64_t)chunk_n;

                if (!sh->perf_only) {
                    for (b = 0u; b < chunk_n; ++b) {
                        uint32_t u = check_slot_outputs_ulp(
                            sh->bundle, s_base + b, sh->in_infos, sh->num_in, sh->out_infos, sh->num_out,
                            &w->out_ptrs[(size_t)b * sh->num_out], &w->checked_bytes);
                        if (u > w->max_ulp) {
                            w->max_ulp = u;
                        }
                    }
                }
                s_base += chunk_n;
            }
        }
    }

    demo_barrier_wait(sh->bar_timed_done);
    return NULL;
}

/* Main ----------------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    static const char *const k_probe_uris[] = { "npu://" };
    const char *uri          = NULL;
    const char *opened_uri   = NULL;
    const char *pkg_path     = "/usr/share/litenpu/model.pkg.bin";
    const char *samples_path = "/usr/share/litenpu/samples.bin";
    uint32_t    limit        = 0u;
    uint32_t    batch        = 1u;
    uint32_t    threads      = 1u;
    uint32_t    iters        = 0u;
    uint32_t    warmup       = 0u;
    bool        warmup_set   = false;
    bool        use_async    = false;
    bool        group_wait   = false;
    bool        verify_only  = false;
    bool        perf_only    = false;
    bool        strict_hw    = false;
    bool        cpu_only     = false;
    bool        no_irq       = false;
    bool        zero_copy    = true;
    int         i;

    litenpu_device_cfg_t   dcfg;
    litenpu_device_t      *dev   = NULL;
    litenpu_device_info_t  dinfo;
    litenpu_device_stats_t st_before;
    litenpu_device_stats_t st_after;
    litenpu_model_cfg_t    mcfg;
    litenpu_model_t       *model = NULL;
    litenpu_model_info_t   minfo;
    litenpu_session_cfg_t  scfg;
    litenpu_session_t     *sess  = NULL;
    lnsm_bundle_t          bundle;
    bool                   bundle_loaded = false;

    uint32_t               num_cores = 0u;
    uint32_t               num_in    = 0u;
    uint32_t               num_out   = 0u;
    litenpu_io_info_t     *in_infos  = NULL;
    litenpu_io_info_t     *out_infos = NULL;
    litenpu_bo_t         **in_bos    = NULL;
    litenpu_bo_t         **out_bos   = NULL;
    void                 **in_ptrs   = NULL;
    void                 **out_ptrs  = NULL;
    litenpu_tensor_view_t *in_views  = NULL;
    litenpu_tensor_view_t *out_views = NULL;
    litenpu_batch_item_t  *batch_items = NULL;
    litenpu_async_handle_t *async_handles = NULL;
    uint64_t              *iter_lats_us   = NULL;

    uint32_t eff_samples         = 0u;
    uint32_t num_timed_iters     = 0u;
    uint32_t total_lat_cap       = 0u;
    uint32_t completed_iters     = 0u;
    uint32_t global_max_ulp      = 0u;
    uint64_t total_checked_bytes = 0ULL;
    uint64_t total_timed_ns      = 0ULL;
    uint64_t sum_iter_lat_us     = 0ULL;
    uint64_t total_logical_ops   = 0ULL;
    uint64_t total_padded_ops    = 0ULL;
    uint64_t total_hw_cycles     = 0ULL;
    uint64_t total_stall_cycles  = 0ULL;
    uint64_t total_jobs_timed    = 0ULL;
    bool     all_ok              = true;
    int      exit_code           = 1;
    int      rc;
    uint32_t b, j;

    demo_worker_t *mt_workers = NULL;
    uint32_t       mt_inited  = 0u;

    memset(&bundle, 0, sizeof(bundle));
    memset(&dinfo, 0, sizeof(dinfo));
    memset(&st_before, 0, sizeof(st_before));
    memset(&st_after, 0, sizeof(st_after));
    memset(&minfo, 0, sizeof(minfo));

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
            uri = argv[++i];
        } else if (strncmp(argv[i], "--uri=", 6) == 0) {
            uri = argv[i] + 6;
        } else if (strcmp(argv[i], "--pkg") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --pkg requires an argument.\n");
                return 1;
            }
            pkg_path = argv[++i];
        } else if (strncmp(argv[i], "--pkg=", 6) == 0) {
            pkg_path = argv[i] + 6;
        } else if (strcmp(argv[i], "--samples") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --samples requires an argument.\n");
                return 1;
            }
            samples_path = argv[++i];
        } else if (strncmp(argv[i], "--samples=", 10) == 0) {
            samples_path = argv[i] + 10;
        } else if (strcmp(argv[i], "--limit") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &limit)) {
                fprintf(stderr, "Error: --limit requires a valid integer argument.\n");
                return 1;
            }
            ++i;
        } else if (strncmp(argv[i], "--limit=", 8) == 0) {
            if (!parse_u32_arg(argv[i] + 8, &limit)) {
                fprintf(stderr, "Error: invalid --limit value.\n");
                return 1;
            }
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
        } else if (strcmp(argv[i], "--threads") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &threads) ||
                threads == 0u || threads > DEMO_MAX_THREADS) {
                fprintf(stderr, "Error: --threads requires an integer in 1..%u.\n",
                        DEMO_MAX_THREADS);
                return 1;
            }
            ++i;
        } else if (strncmp(argv[i], "--threads=", 10) == 0) {
            if (!parse_u32_arg(argv[i] + 10, &threads) ||
                threads == 0u || threads > DEMO_MAX_THREADS) {
                fprintf(stderr, "Error: --threads requires an integer in 1..%u.\n",
                        DEMO_MAX_THREADS);
                return 1;
            }
        } else if (strcmp(argv[i], "--iters") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &iters)) {
                fprintf(stderr, "Error: --iters requires a valid integer argument.\n");
                return 1;
            }
            ++i;
        } else if (strncmp(argv[i], "--iters=", 8) == 0) {
            if (!parse_u32_arg(argv[i] + 8, &iters)) {
                fprintf(stderr, "Error: invalid --iters value.\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--warmup") == 0) {
            if (i + 1 >= argc || !parse_u32_arg(argv[i + 1], &warmup)) {
                fprintf(stderr, "Error: --warmup requires a valid integer argument.\n");
                return 1;
            }
            warmup_set = true;
            ++i;
        } else if (strncmp(argv[i], "--warmup=", 9) == 0) {
            if (!parse_u32_arg(argv[i] + 9, &warmup)) {
                fprintf(stderr, "Error: invalid --warmup value.\n");
                return 1;
            }
            warmup_set = true;
        } else if (strcmp(argv[i], "--async") == 0) {
            use_async = true;
        } else if (strcmp(argv[i], "--group-wait") == 0) {
            group_wait = true;
        } else if (strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
            perf_only = false;
        } else if (strcmp(argv[i], "--perf-only") == 0) {
            perf_only = true;
            verify_only = false;
        } else if (strcmp(argv[i], "--strict-hw") == 0) {
            strict_hw = true;
        } else if (strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (strcmp(argv[i], "--no-irq") == 0) {
            no_irq = true;
        } else if (strcmp(argv[i], "--zero-copy") == 0) {
            zero_copy = true;
        } else if (strcmp(argv[i], "--user-buf") == 0) {
            zero_copy = false;
        } else {
            fprintf(stderr, "Error: unknown option '%s'. Use --help for usage.\n", argv[i]);
            return 1;
        }
    }

    if (strict_hw && cpu_only) {
        fprintf(stderr, "Error: --strict-hw and --cpu-only are mutually exclusive.\n");
        return 1;
    }

    if (verify_only) {
        iters = 0u;
        warmup = 0u;
    } else if (!warmup_set) {
        warmup = (iters > 0u) ? 1u : 0u;
    }

    /* 1. Open device URI (Linux backends auto-register on `litenpu_open_uri`; auto-probe `npu://`). */
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = !no_irq;

    if (uri != NULL) {
        rc = litenpu_open_uri(uri, &dcfg, &dev);
        if (rc != LITENPU_OK || dev == NULL) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_open_uri('%s') failed: %s\n",
                    uri, litenpu_strerror(rc));
            goto cleanup;
        }
        opened_uri = uri;
    } else {
        size_t p;
        for (p = 0u; p < sizeof(k_probe_uris) / sizeof(k_probe_uris[0]); ++p) {
            rc = litenpu_open_uri(k_probe_uris[p], &dcfg, &dev);
            if (rc == LITENPU_OK && dev != NULL) {
                opened_uri = k_probe_uris[p];
                break;
            }
        }
        if (dev == NULL) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: failed to auto-open npu://\n");
            goto cleanup;
        }
    }

    printf("[RISCV-LINUX-DEMO] Opened uri=%s irq=%s buffer_mode=%s strict_hw=%s cpu_only=%s threads=%u batch=%u iters=%u warmup=%u\n",
           opened_uri,
           dcfg.enable_irqs ? "on" : "off",
           zero_copy ? "zero-copy" : "user-buf",
           strict_hw ? "on" : "off",
           cpu_only ? "on" : "off",
           threads,
           batch,
           iters,
           warmup);

    /* 2. Query & print device capabilities via public `litenpu_get_device_info()`. */
    rc = litenpu_get_device_info(dev, &dinfo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_get_device_info() failed: %s\n",
                litenpu_strerror(rc));
        goto cleanup;
    }
    num_cores = (dinfo.num_cores > 0u) ? dinfo.num_cores : litenpu_get_num_cores(dev);
    if (num_cores == 0u) {
        num_cores = 1u;
    }
    {
        char feat_str[128];
        format_feature_mask(dinfo.feature_mask, feat_str, sizeof(feat_str));
        printf("[RISCV-LINUX-DEMO] Device '%s': cores=%u abi=v%u tile=%ux%ux%u pe=%ux%u "
               "dma_bytes=%u onchip=%" PRIu64 "KiB local_mem=%u mem=%" PRIu64 "MiB features=%s\n",
               dinfo.name[0] != '\0' ? dinfo.name : "npu",
               num_cores, dinfo.abi_version,
               dinfo.tile_m, dinfo.tile_n, dinfo.tile_k,
               dinfo.simd_k, dinfo.lanes_n, dinfo.dma_bytes,
               dinfo.onchip_total_bytes >> 10,
               (unsigned)dinfo.mem_is_device_local,
               dinfo.mem_total_bytes >> 20,
               feat_str);
    }

    /* 3. Load compiled `.pkg.bin` model. */
    litenpu_model_cfg_init_default(&mcfg);
    if (cpu_only) {
        mcfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    } else if (strict_hw) {
        mcfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
    } else {
        mcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    }

    rc = litenpu_model_load_file(dev, pkg_path, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_model_load_file('%s') failed: %s\n",
                pkg_path, litenpu_strerror(rc));
        goto cleanup;
    }

    rc = litenpu_model_get_info(model, &minfo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_model_get_info() failed: %s\n",
                litenpu_strerror(rc));
        goto cleanup;
    }

    /* 4. Inspect & print model inputs/outputs. */
    num_in  = litenpu_model_num_inputs(model);
    num_out = litenpu_model_num_outputs(model);
    if (num_in == 0u || num_out == 0u) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: invalid model IO counts (%u in, %u out)\n",
                num_in, num_out);
        goto cleanup;
    }

    in_infos      = (litenpu_io_info_t *)calloc(num_in, sizeof(*in_infos));
    out_infos     = (litenpu_io_info_t *)calloc(num_out, sizeof(*out_infos));
    in_bos        = (litenpu_bo_t **)calloc((size_t)batch * num_in, sizeof(*in_bos));
    out_bos       = (litenpu_bo_t **)calloc((size_t)batch * num_out, sizeof(*out_bos));
    in_ptrs       = (void **)calloc((size_t)batch * num_in, sizeof(*in_ptrs));
    out_ptrs      = (void **)calloc((size_t)batch * num_out, sizeof(*out_ptrs));
    in_views      = (litenpu_tensor_view_t *)calloc((size_t)batch * num_in, sizeof(*in_views));
    out_views     = (litenpu_tensor_view_t *)calloc((size_t)batch * num_out, sizeof(*out_views));
    batch_items   = (litenpu_batch_item_t *)calloc(batch, sizeof(*batch_items));
    async_handles = (litenpu_async_handle_t *)calloc(batch, sizeof(*async_handles));
    if (in_infos == NULL || out_infos == NULL || in_bos == NULL || out_bos == NULL ||
        in_ptrs == NULL || out_ptrs == NULL || in_views == NULL || out_views == NULL ||
        batch_items == NULL || async_handles == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: host allocation failed for batch=%u IO tables\n",
                batch);
        goto cleanup;
    }

    printf("[RISCV-LINUX-DEMO] Model '%s': layers=%u req_feat=0x%04X arena=%" PRIu64 "B %u input(s), %u output(s)\n",
           pkg_path, minfo.num_layers, minfo.required_features, minfo.total_arena_bytes, num_in, num_out);
    for (j = 0u; j < num_in; ++j) {
        rc = litenpu_model_get_input_info(model, j, &in_infos[j]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: get_input_info(%u): %s\n",
                    j, litenpu_strerror(rc));
            goto cleanup;
        }
        printf("[RISCV-LINUX-DEMO]   in[%u]: name='%s' dtype=%s bytes=%u shape=[%u,%u,%u,%u]\n",
               j, in_infos[j].name, dtype_name(in_infos[j].dtype), in_infos[j].byte_size,
               in_infos[j].shape[0], in_infos[j].shape[1], in_infos[j].shape[2], in_infos[j].shape[3]);
    }
    for (j = 0u; j < num_out; ++j) {
        rc = litenpu_model_get_output_info(model, j, &out_infos[j]);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: get_output_info(%u): %s\n",
                    j, litenpu_strerror(rc));
            goto cleanup;
        }
        printf("[RISCV-LINUX-DEMO]   out[%u]: name='%s' dtype=%s bytes=%u shape=[%u,%u,%u,%u]\n",
               j, out_infos[j].name, dtype_name(out_infos[j].dtype), out_infos[j].byte_size,
               out_infos[j].shape[0], out_infos[j].shape[1], out_infos[j].shape[2], out_infos[j].shape[3]);
    }

    /* 5. Load golden samples (`samples.bin`) and validate against model IO metadata. */
    if (load_samples_bundle(samples_path, &bundle) != 0) {
        goto cleanup;
    }
    bundle_loaded = true;

    if (bundle.hdr.num_inputs != num_in || bundle.hdr.num_outputs != num_out) {
        fprintf(stderr,
                "[RISCV-LINUX-DEMO] ERROR: samples IO count (%u/%u) != model IO count (%u/%u)\n",
                bundle.hdr.num_inputs, bundle.hdr.num_outputs, num_in, num_out);
        goto cleanup;
    }
    for (j = 0u; j < num_in; ++j) {
        if (bundle.in_descs[j].byte_size != in_infos[j].byte_size) {
            fprintf(stderr,
                    "[RISCV-LINUX-DEMO] ERROR: input[%u] byte_size mismatch (samples=%u, model=%u)\n",
                    j, bundle.in_descs[j].byte_size, in_infos[j].byte_size);
            goto cleanup;
        }
    }
    for (j = 0u; j < num_out; ++j) {
        if (bundle.out_descs[j].byte_size != out_infos[j].byte_size) {
            fprintf(stderr,
                    "[RISCV-LINUX-DEMO] ERROR: output[%u] byte_size mismatch (samples=%u, model=%u)\n",
                    j, bundle.out_descs[j].byte_size, out_infos[j].byte_size);
            goto cleanup;
        }
    }

    eff_samples = bundle.hdr.num_samples;
    if (limit > 0u && limit < eff_samples) {
        eff_samples = limit;
    }
    if (eff_samples == 0u) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: no samples selected\n");
        goto cleanup;
    }

    num_timed_iters = (iters > 0u)
        ? iters
        : ((eff_samples + batch - 1u) / batch);
    total_lat_cap = num_timed_iters * threads;
    iter_lats_us = (uint64_t *)calloc(total_lat_cap, sizeof(*iter_lats_us));
    if (iter_lats_us == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: host allocation failed for iter_lats\n");
        goto cleanup;
    }

    /* 6a. Multi-thread concurrent execution path (`--threads > 1`): one session + BO set per thread. */
    if (threads > 1u) {
        demo_barrier_t   bar_warmup_done;
        demo_barrier_t   bar_start_timed;
        demo_barrier_t   bar_timed_done;
        bool             bars_ok[3] = { false, false, false };
        demo_mt_shared_t sh;
        pthread_t        tids[DEMO_MAX_THREADS];
        uint32_t         spawned = 0u;
        uint32_t         t;

        mt_workers = (demo_worker_t *)calloc(threads, sizeof(*mt_workers));
        if (mt_workers == NULL) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: host allocation failed for %u workers\n",
                    threads);
            goto cleanup;
        }
        if (demo_barrier_init(&bar_warmup_done, threads + 1u) == 0) bars_ok[0] = true;
        if (demo_barrier_init(&bar_start_timed, threads + 1u) == 0) bars_ok[1] = true;
        if (demo_barrier_init(&bar_timed_done,  threads + 1u) == 0) bars_ok[2] = true;
        if (!bars_ok[0] || !bars_ok[1] || !bars_ok[2]) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: failed to initialize thread barriers\n");
            if (bars_ok[0]) demo_barrier_destroy(&bar_warmup_done);
            if (bars_ok[1]) demo_barrier_destroy(&bar_start_timed);
            if (bars_ok[2]) demo_barrier_destroy(&bar_timed_done);
            goto cleanup;
        }

        memset(&sh, 0, sizeof(sh));
        sh.dev             = dev;
        sh.model           = model;
        sh.bundle          = &bundle;
        sh.in_infos        = in_infos;
        sh.out_infos       = out_infos;
        sh.num_in          = num_in;
        sh.num_out         = num_out;
        sh.eff_samples     = eff_samples;
        sh.batch           = batch;
        sh.iters           = iters;
        sh.warmup          = warmup;
        sh.num_timed_iters = num_timed_iters;
        sh.use_async       = use_async;
        sh.group_wait      = group_wait;
        sh.perf_only       = perf_only;
        sh.zero_copy       = zero_copy;
        sh.bar_warmup_done = &bar_warmup_done;
        sh.bar_start_timed = &bar_start_timed;
        sh.bar_timed_done  = &bar_timed_done;

        for (t = 0u; t < threads; ++t) {
            if (demo_worker_init(&mt_workers[t], t, &sh) != 0) {
                demo_barrier_destroy(&bar_warmup_done);
                demo_barrier_destroy(&bar_start_timed);
                demo_barrier_destroy(&bar_timed_done);
                goto cleanup;
            }
            mt_inited = t + 1u;
        }

        for (t = 0u; t < threads; ++t) {
            if (pthread_create(&tids[t], NULL, demo_worker_thread, &mt_workers[t]) != 0) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: pthread_create(%u) failed\n", t);
                all_ok = false;
                break;
            }
            spawned = t + 1u;
        }

        if (spawned == threads) {
            uint64_t t_wall0, t_wall1;
            demo_barrier_wait(&bar_warmup_done);
            (void)litenpu_get_device_stats(dev, &st_before);
            t_wall0 = monotonic_now_ns();
            demo_barrier_wait(&bar_start_timed);

            demo_barrier_wait(&bar_timed_done);
            t_wall1 = monotonic_now_ns();
            total_timed_ns = (t_wall1 >= t_wall0) ? (t_wall1 - t_wall0) : 0ULL;

            for (t = 0u; t < threads; ++t) {
                (void)pthread_join(tids[t], NULL);
            }

            for (t = 0u; t < threads; ++t) {
                uint32_t k;
                if (!mt_workers[t].ok) {
                    all_ok = false;
                }
                if (mt_workers[t].max_ulp > global_max_ulp) {
                    global_max_ulp = mt_workers[t].max_ulp;
                }
                total_checked_bytes += mt_workers[t].checked_bytes;
                total_logical_ops   += mt_workers[t].logical_ops;
                total_padded_ops    += mt_workers[t].padded_ops;
                total_hw_cycles     += mt_workers[t].hw_cycles;
                total_stall_cycles  += mt_workers[t].stall_cycles;
                total_jobs_timed    += mt_workers[t].jobs_timed;
                for (k = 0u; k < mt_workers[t].completed_iters && k < num_timed_iters; ++k) {
                    uint64_t lat = mt_workers[t].iter_lats_us[k];
                    sum_iter_lat_us += lat;
                    if (completed_iters < total_lat_cap) {
                        iter_lats_us[completed_iters++] = lat;
                    } else {
                        completed_iters += 1u;
                    }
                }
            }
        } else {
            /* If thread creation failed partway, unblock any already-spawned threads?
             * Since barrier count is threads + 1, exit cleanly after destroying workers below. */
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: spawned only %u/%u worker threads\n",
                    spawned, threads);
            demo_barrier_destroy(&bar_warmup_done);
            demo_barrier_destroy(&bar_start_timed);
            demo_barrier_destroy(&bar_timed_done);
            goto cleanup;
        }

        demo_barrier_destroy(&bar_warmup_done);
        demo_barrier_destroy(&bar_start_timed);
        demo_barrier_destroy(&bar_timed_done);
        goto report;
    }

    /* 6b. Single-thread execution path (`--threads == 1`): create session and allocate BOs ONCE. */
    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    if (rc != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_session_create() failed: %s\n",
                litenpu_strerror(rc));
        goto cleanup;
    }

    for (b = 0u; b < batch; ++b) {
        for (j = 0u; j < num_in; ++j) {
            size_t idx = (size_t)b * num_in + j;
            size_t alloc_sz = 0u;
            if (!safe_align_up_64((uint64_t)in_infos[j].byte_size, &alloc_sz)) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: input tensor %u size overflow\n", j);
                goto cleanup;
            }
            if (alloc_sz == 0u) alloc_sz = 64u;
            if (zero_copy) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)alloc_sz, &in_bos[idx]);
                if (rc != LITENPU_OK || in_bos[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_alloc(in[%u][%u]) failed: %s\n",
                            b, j, litenpu_strerror(rc));
                    goto cleanup;
                }
                in_ptrs[idx] = litenpu_bo_host_ptr(in_bos[idx]);
                if (in_ptrs[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_host_ptr(in[%u][%u]) returned NULL\n",
                            b, j);
                    goto cleanup;
                }
            } else {
                in_ptrs[idx] = calloc(1u, alloc_sz);
                if (in_ptrs[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: calloc(in[%u][%u]) failed\n", b, j);
                    goto cleanup;
                }
            }
            litenpu_tensor_view_init(&in_views[idx]);
            in_views[idx].bo        = zero_copy ? in_bos[idx] : NULL;
            in_views[idx].bo_offset = 0ULL;
            in_views[idx].data      = in_ptrs[idx];
            populate_tensor_view_shape(&in_views[idx], &in_infos[j]);
        }

        for (j = 0u; j < num_out; ++j) {
            size_t idx = (size_t)b * num_out + j;
            size_t alloc_sz = 0u;
            if (!safe_align_up_64((uint64_t)out_infos[j].byte_size, &alloc_sz)) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: output tensor %u size overflow\n", j);
                goto cleanup;
            }
            if (alloc_sz == 0u) alloc_sz = 64u;
            if (zero_copy) {
                rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)alloc_sz, &out_bos[idx]);
                if (rc != LITENPU_OK || out_bos[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_alloc(out[%u][%u]) failed: %s\n",
                            b, j, litenpu_strerror(rc));
                    goto cleanup;
                }
                out_ptrs[idx] = litenpu_bo_host_ptr(out_bos[idx]);
                if (out_ptrs[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_host_ptr(out[%u][%u]) returned NULL\n",
                            b, j);
                    goto cleanup;
                }
            } else {
                out_ptrs[idx] = calloc(1u, alloc_sz);
                if (out_ptrs[idx] == NULL) {
                    fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: calloc(out[%u][%u]) failed\n", b, j);
                    goto cleanup;
                }
            }
            litenpu_tensor_view_init(&out_views[idx]);
            out_views[idx].bo        = zero_copy ? out_bos[idx] : NULL;
            out_views[idx].bo_offset = 0ULL;
            out_views[idx].data      = out_ptrs[idx];
            populate_tensor_view_shape(&out_views[idx], &out_infos[j]);
        }

        batch_items[b].inputs  = &in_views[(size_t)b * num_in];
        batch_items[b].num_in  = num_in;
        batch_items[b].outputs = &out_views[(size_t)b * num_out];
        batch_items[b].num_out = num_out;
    }

    /* Pre-fill inputs once outside warmup & timed loops. */
    for (b = 0u; b < batch; ++b) {
        fill_slot_inputs(&bundle, b % eff_samples, in_infos, num_in, &in_ptrs[(size_t)b * num_in]);
        zero_slot_outputs(out_infos, num_out, &out_ptrs[(size_t)b * num_out]);
    }

    /* Warmup iterations (completely excluded from timing & device stats delta). */
    for (b = 0u; b < warmup; ++b) {
        litenpu_run_stats_t wstats;
        rc = run_one_batch_exec(
            sess, use_async, group_wait, batch, num_in, num_out,
            in_views, out_views, batch_items, async_handles, &wstats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: warmup iter %u failed: %s (%s)\n",
                    b, litenpu_strerror(rc), litenpu_session_last_error(sess));
            all_ok = false;
            goto report;
        }
    }

    /* Snapshot device stats before timed window. */
    (void)litenpu_get_device_stats(dev, &st_before);

    if (iters > 0u && perf_only) {
        uint64_t t_loop0 = monotonic_now_ns();
        uint32_t it;
        for (it = 0u; it < iters; ++it) {
            litenpu_run_stats_t rstats;
            uint64_t t_a = monotonic_now_ns();
            rc = run_one_batch_exec(
                sess, use_async, group_wait, batch, num_in, num_out,
                in_views, out_views, batch_items, async_handles, &rstats);
            uint64_t t_b = monotonic_now_ns();
            if (rc != LITENPU_OK) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: iter %u failed: %s (%s)\n",
                        it, litenpu_strerror(rc), litenpu_session_last_error(sess));
                all_ok = false;
                break;
            }
            if (completed_iters < num_timed_iters) {
                iter_lats_us[completed_iters++] = (t_b >= t_a) ? ((t_b - t_a) / 1000ULL) : 0ULL;
            } else {
                completed_iters += 1u;
            }
            total_logical_ops += rstats.logical_ops;
            total_padded_ops  += rstats.padded_ops;
            total_hw_cycles   += rstats.hw_cycles;
            total_stall_cycles += rstats.stall_cycles;
            total_jobs_timed  += (uint64_t)batch;
        }
        {
            uint64_t t_loop1 = monotonic_now_ns();
            total_timed_ns = (t_loop1 >= t_loop0) ? (t_loop1 - t_loop0) : 0ULL;
        }
    } else if (iters > 0u) {
        uint32_t it;
        for (it = 0u; it < iters; ++it) {
            litenpu_run_stats_t rstats;
            uint64_t t_a;
            uint64_t t_b;
            uint32_t batch_max_ulp = 0u;

            for (b = 0u; b < batch; ++b) {
                uint32_t s_idx = (it * batch + b) % eff_samples;
                fill_slot_inputs(&bundle, s_idx, in_infos, num_in, &in_ptrs[(size_t)b * num_in]);
                zero_slot_outputs(out_infos, num_out, &out_ptrs[(size_t)b * num_out]);
            }

            t_a = monotonic_now_ns();
            rc = run_one_batch_exec(
                sess, use_async, group_wait, batch, num_in, num_out,
                in_views, out_views, batch_items, async_handles, &rstats);
            t_b = monotonic_now_ns();
            if (rc != LITENPU_OK) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: iter %u failed: %s (%s)\n",
                        it, litenpu_strerror(rc), litenpu_session_last_error(sess));
                all_ok = false;
                break;
            }

            {
                uint64_t dt_ns = (t_b >= t_a) ? (t_b - t_a) : 0ULL;
                total_timed_ns    += dt_ns;
                if (completed_iters < num_timed_iters) {
                    iter_lats_us[completed_iters++] = dt_ns / 1000ULL;
                } else {
                    completed_iters += 1u;
                }
            }
            total_logical_ops  += rstats.logical_ops;
            total_padded_ops   += rstats.padded_ops;
            total_hw_cycles    += rstats.hw_cycles;
            total_stall_cycles += rstats.stall_cycles;
            total_jobs_timed   += (uint64_t)batch;

            for (b = 0u; b < batch; ++b) {
                uint32_t s_idx = (it * batch + b) % eff_samples;
                uint32_t u = check_slot_outputs_ulp(
                    &bundle, s_idx, in_infos, num_in, out_infos, num_out,
                    &out_ptrs[(size_t)b * num_out], &total_checked_bytes);
                if (u > batch_max_ulp) {
                    batch_max_ulp = u;
                }
            }
            if (batch_max_ulp > global_max_ulp) {
                global_max_ulp = batch_max_ulp;
            }
        }
    } else {
        uint32_t s_base = 0u;
        while (s_base < eff_samples) {
            uint32_t chunk_n = eff_samples - s_base;
            litenpu_run_stats_t rstats;
            uint64_t t_a;
            uint64_t t_b;
            uint64_t dt_us;
            uint32_t chunk_max_ulp = 0u;

            if (chunk_n > batch) {
                chunk_n = batch;
            }

            for (b = 0u; b < chunk_n; ++b) {
                fill_slot_inputs(&bundle, s_base + b, in_infos, num_in, &in_ptrs[(size_t)b * num_in]);
                zero_slot_outputs(out_infos, num_out, &out_ptrs[(size_t)b * num_out]);
            }

            t_a = monotonic_now_ns();
            rc = run_one_batch_exec(
                sess, use_async, group_wait, chunk_n, num_in, num_out,
                in_views, out_views, batch_items, async_handles, &rstats);
            t_b = monotonic_now_ns();
            if (rc != LITENPU_OK) {
                fprintf(stderr,
                        "[RISCV-LINUX-DEMO] ERROR: sample %u run failed: %s (%s)\n",
                        s_base, litenpu_strerror(rc), litenpu_session_last_error(sess));
                all_ok = false;
                break;
            }

            {
                uint64_t dt_ns = (t_b >= t_a) ? (t_b - t_a) : 0ULL;
                total_timed_ns += dt_ns;
                dt_us = dt_ns / 1000ULL;
                if (completed_iters < num_timed_iters) {
                    iter_lats_us[completed_iters++] = dt_us;
                } else {
                    completed_iters += 1u;
                }
            }
            total_logical_ops  += rstats.logical_ops;
            total_padded_ops   += rstats.padded_ops;
            total_hw_cycles    += rstats.hw_cycles;
            total_stall_cycles += rstats.stall_cycles;
            total_jobs_timed   += (uint64_t)chunk_n;

            if (!perf_only) {
                for (b = 0u; b < chunk_n; ++b) {
                    uint32_t u = check_slot_outputs_ulp(
                        &bundle, s_base + b, in_infos, num_in, out_infos, num_out,
                        &out_ptrs[(size_t)b * num_out], &total_checked_bytes);
                    if (u > chunk_max_ulp) {
                        chunk_max_ulp = u;
                    }
                }
                if (chunk_max_ulp > global_max_ulp) {
                    global_max_ulp = chunk_max_ulp;
                }
            }

            {
                double chunk_gops = (dt_us > 0ULL)
                    ? ((double)rstats.logical_ops / ((double)dt_us * 1000.0))
                    : 0.0;
                printf("[RISCV-LINUX-DEMO] sample=%u count=%u lat_us=%" PRIu64 " hw_cyc=%" PRIu64
                       " stall_cyc=%" PRIu64 " hw_layers=%u cpu_fb=%u gops=%.2f max_ulp=%u\n",
                       s_base,
                       chunk_n,
                       dt_us,
                       rstats.hw_cycles,
                       rstats.stall_cycles,
                       rstats.hw_layers,
                       rstats.cpu_fallback_layers,
                       chunk_gops,
                       chunk_max_ulp);
            }

            s_base    += chunk_n;
        }
    }

report:
    (void)litenpu_get_device_stats(dev, &st_after);

    {
        uint32_t lat_count = (completed_iters <= total_lat_cap) ? completed_iters : total_lat_cap;
        demo_npu_clk_t npu_clk = resolve_npu_clk(dev);
        double f_mhz = npu_clk.mhz;
        uint64_t elapsed_us = total_timed_ns / 1000ULL;
        double elapsed_us_f = (total_timed_ns > 0ULL) ? ((double)total_timed_ns / 1000.0) : 0.0;
        uint64_t avg_lat_us = (completed_iters > 0u)
            ? ((threads > 1u && sum_iter_lat_us > 0ULL)
                ? (sum_iter_lat_us / (uint64_t)completed_iters)
                : (elapsed_us / (uint64_t)completed_iters))
            : 0ULL;
        double img_per_s = (elapsed_us_f > 0.0)
            ? ((double)total_jobs_timed * 1.0e6 / elapsed_us_f)
            : 0.0;
        uint64_t delta_failed = (st_after.failed_jobs >= st_before.failed_jobs)
            ? (st_after.failed_jobs - st_before.failed_jobs) : 0ULL;
        uint32_t delta_wd = (st_after.watchdog_resets >= st_before.watchdog_resets)
            ? (st_after.watchdog_resets - st_before.watchdog_resets) : 0u;
        uint64_t p50_lat_us = 0ULL;
        uint64_t min_lat_us = 0ULL;
        uint64_t max_lat_us = 0ULL;

        uint64_t delta_completed = (st_after.completed_jobs >= st_before.completed_jobs)
            ? (st_after.completed_jobs - st_before.completed_jobs) : 0ULL;
        uint64_t jobs_for_metrics = (delta_completed > 0ULL) ? delta_completed : total_jobs_timed;
        uint64_t per_core_delta[LITENPU_MAX_CORES];
        uint64_t sum_core_jobs = 0ULL;
        uint64_t min_core_jobs = 0ULL;
        uint64_t max_core_jobs = 0ULL;
        uint32_t c;

        /*
         * Prefer the kernel device cumulative counters for the aggregate cycle KPIs:
         * per-job async stats are submit->completion spans that double-count overlapping
         * in-flight jobs on the same core. Only the kernel-backed `npu://` device exposes
         * cumulative totals; mock/direct backends return the last activation's
         * PERF_CYCLES and must keep the per-job sum.
         */
        if (opened_uri != NULL && strncmp(opened_uri, "npu://", 6) == 0 &&
            st_after.total_hw_cycles >= st_before.total_hw_cycles) {
            uint64_t dev_delta_hw = st_after.total_hw_cycles - st_before.total_hw_cycles;
            uint64_t dev_delta_stall = (st_after.total_stall_cycles >= st_before.total_stall_cycles)
                ? (st_after.total_stall_cycles - st_before.total_stall_cycles) : 0ULL;
            if (dev_delta_stall > dev_delta_hw) {
                dev_delta_stall = dev_delta_hw;
            }
            if (dev_delta_hw > 0ULL && dev_delta_hw <= total_hw_cycles) {
                total_hw_cycles    = dev_delta_hw;
                total_stall_cycles = dev_delta_stall;
            }
        }

        double t_core_us = (f_mhz > 0.0) ? ((double)total_hw_cycles / f_mhz) : 0.0;
        double t_span_us = t_core_us;
        double gops_wall = (elapsed_us_f > 0.0)
            ? ((double)total_logical_ops / (elapsed_us_f * 1000.0)) : 0.0;
        double gops_busy = (t_core_us > 0.0)
            ? ((double)total_logical_ops / (t_core_us * 1000.0)) : 0.0;
        double gops_padded = (elapsed_us_f > 0.0)
            ? ((double)total_padded_ops / (elapsed_us_f * 1000.0)) : 0.0;
        double pe_macs = (double)dinfo.lanes_n * (double)dinfo.simd_k;
        double mac_util = (t_core_us > 0.0 && f_mhz > 0.0 && pe_macs > 0.0)
            ? (100.0 * ((double)total_logical_ops / 2.0) / (t_core_us * f_mhz * pe_macs))
            : 0.0;
        double duty_avg = (elapsed_us_f > 0.0 && num_cores > 0u)
            ? (100.0 * t_core_us / ((double)num_cores * elapsed_us_f))
            : 0.0;
        double parallel = (elapsed_us_f > 0.0) ? (t_core_us / elapsed_us_f) : 0.0;
        double stall_pct = (total_hw_cycles > 0ULL)
            ? (100.0 * (double)total_stall_cycles / (double)total_hw_cycles)
            : 0.0;
        double overhead_us_per_job = 0.0;
        double balance = 100.0;
        uint32_t qdepth = st_after.peak_qdepth;
        bool passed = all_ok && (total_jobs_timed > 0ULL) && (perf_only || global_max_ulp == 0u);
        const char *result_str = passed
            ? (perf_only ? "PASS (PERF-ONLY)" : "PASS (0-ULP)")
            : "FAIL";
        const char *verdict_str = "NOMINAL";
        const char *mode_str = use_async
            ? "async"
            : (group_wait ? "group-wait" : ((batch > 1u) ? "batch" : "sync"));

        if (lat_count > 0u && iter_lats_us != NULL) {
            qsort(iter_lats_us, lat_count, sizeof(*iter_lats_us), cmp_u64);
            min_lat_us = iter_lats_us[0];
            p50_lat_us = iter_lats_us[lat_count / 2u];
            max_lat_us = iter_lats_us[lat_count - 1u];
        }

        memset(per_core_delta, 0, sizeof(per_core_delta));
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            uint64_t dc = (st_after.per_core_completed[c] >= st_before.per_core_completed[c])
                ? (st_after.per_core_completed[c] - st_before.per_core_completed[c])
                : 0ULL;
            per_core_delta[c] = dc;
            sum_core_jobs += dc;
            if (c == 0u || dc < min_core_jobs) {
                min_core_jobs = dc;
            }
            if (dc > max_core_jobs) {
                max_core_jobs = dc;
            }
        }
        if (num_cores > 1u) {
            if (sum_core_jobs > 0ULL) {
                t_span_us = t_core_us * ((double)max_core_jobs / (double)sum_core_jobs);
            } else {
                t_span_us = t_core_us / (double)num_cores;
            }
            balance = (max_core_jobs > 0ULL)
                ? (100.0 * (double)min_core_jobs / (double)max_core_jobs)
                : 0.0;
        }
        if (jobs_for_metrics > 0ULL && elapsed_us_f > t_span_us) {
            overhead_us_per_job = (elapsed_us_f - t_span_us) / (double)jobs_for_metrics;
        }

        if (!passed) {
            verdict_str = "FAIL";
        } else if (st_after.failed_jobs > st_before.failed_jobs ||
                   st_after.watchdog_resets > st_before.watchdog_resets) {
            verdict_str = "DEGRADED";
        } else if (total_hw_cycles == 0ULL) {
            verdict_str = "CPU_FALLBACK";
        } else if (duty_avg > 100.0 + 1.0e-6 ||
                   parallel > (double)num_cores + 1.0e-6 ||
                   mac_util > 100.0 + 1.0e-6) {
            verdict_str = "TELEMETRY_INVALID";
        } else if (batch >= 4u && qdepth < 2u) {
            verdict_str = "LOW_QDEPTH";
        }

        printf("[RISCV-LINUX-DEMO] SUMMARY model=%s samples=%" PRIu64 " checked_bytes=%" PRIu64
               " max_ulp=%u avg_lat_us=%" PRIu64 " measured=%.2f GOPS RESULT: %s\n",
               pkg_path,
               total_jobs_timed,
               total_checked_bytes,
               global_max_ulp,
               avg_lat_us,
               gops_wall,
               result_str);

        printf("[NPU-PERF] dev=%s cores=%u tile=%ux%ux%u pe=%ux%u f=%.1fMHz clk_src=%s"
               " feature=0x%08X model_layers=%u req_feat=0x%04X"
               " mode=%s threads=%u batch=%u iters=%u warmup=%u jobs=%" PRIu64
               " elapsed_us=%" PRIu64 " img_s=%.2f lat_us(p50=%" PRIu64 ",min=%" PRIu64 ",max=%" PRIu64 ")\n",
               dinfo.name[0] != '\0' ? dinfo.name : "npu",
               num_cores,
               dinfo.tile_m, dinfo.tile_n, dinfo.tile_k,
               dinfo.simd_k, dinfo.lanes_n,
               f_mhz,
               npu_clk.source,
               dinfo.feature_mask,
               minfo.num_layers,
               minfo.required_features,
               mode_str,
               threads,
               batch,
               iters,
               warmup,
               jobs_for_metrics,
               elapsed_us,
               img_per_s,
               p50_lat_us,
               min_lat_us,
               max_lat_us);

        printf("[NPU-PERF] per_core_jobs=[");
        for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
            printf("%s%" PRIu64, (c > 0u) ? "," : "", per_core_delta[c]);
        }
        printf("] hw_cyc=%" PRIu64 " stall_cyc=%" PRIu64 " T_core_us=%.1f T_span_us=%.1f\n",
               total_hw_cycles,
               total_stall_cycles,
               t_core_us,
               t_span_us);

        printf("[NPU-PERF] GOPS_wall=%.2f GOPS_busy=%.2f GOPS_padded=%.2f"
               " mac_util=%.1f%% duty_avg=%.1f%% parallel=%.2fx stall_pct=%.1f%%"
               " overhead_us_per_job=%.1f qdepth=%u balance=%.1f%%"
               " failed=%" PRIu64 " wd=%u"
               " RESULT=%s VERDICT=%s\n",
               gops_wall,
               gops_busy,
               gops_padded,
               mac_util,
               duty_avg,
               parallel,
               stall_pct,
               overhead_us_per_job,
               qdepth,
               balance,
               delta_failed,
               delta_wd,
               result_str,
               verdict_str);

        exit_code = passed ? 0 : 1;
    }

cleanup:
    if (mt_workers != NULL) {
        uint32_t t;
        for (t = 0u; t < mt_inited; ++t) {
            demo_worker_destroy(&mt_workers[t]);
        }
        free(mt_workers);
    }
    if (bundle_loaded) {
        free(bundle.blob);
    }
    if (in_ptrs != NULL || in_bos != NULL) {
        for (b = 0u; b < batch; ++b) {
            for (j = 0u; j < num_in; ++j) {
                size_t idx = (size_t)b * num_in + j;
                if (zero_copy) {
                    if (in_bos != NULL && in_bos[idx] != NULL && dev != NULL) {
                        (void)litenpu_bo_free(dev, in_bos[idx]);
                    }
                } else if (in_ptrs != NULL) {
                    free(in_ptrs[idx]);
                }
            }
        }
    }
    if (out_ptrs != NULL || out_bos != NULL) {
        for (b = 0u; b < batch; ++b) {
            for (j = 0u; j < num_out; ++j) {
                size_t idx = (size_t)b * num_out + j;
                if (zero_copy) {
                    if (out_bos != NULL && out_bos[idx] != NULL && dev != NULL) {
                        (void)litenpu_bo_free(dev, out_bos[idx]);
                    }
                } else if (out_ptrs != NULL) {
                    free(out_ptrs[idx]);
                }
            }
        }
    }
    free(iter_lats_us);
    free(async_handles);
    free(batch_items);
    free(in_infos);
    free(out_infos);
    free(in_bos);
    free(out_bos);
    free(in_ptrs);
    free(out_ptrs);
    free(in_views);
    free(out_views);
    if (sess != NULL) {
        litenpu_session_destroy(sess);
    }
    if (model != NULL) {
        litenpu_model_destroy(model);
    }
    if (dev != NULL) {
        litenpu_close(dev);
    }
    return exit_code;
}
