/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host `mock://` driver/session boundary probe compiled by `test/profiling/driver_probe.py`.
 * Exercises the real driver/common session/runner/BO stack against the in-tree C mock
 * backend (no FPGA, no kernel module, no external SDK) and reports host wall timings plus
 * wrapper counters for runner compute, boundary quant/dequant, layout-related staging, BO
 * synchronization/allocations and compact rows.
 *
 * All timing values are host wall-clock nanoseconds (clock_gettime(CLOCK_MONOTONIC)); this
 * probe is intended to measure software-stack boundary costs, not hardware cycle accuracy.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runner.h"

#define PROBE_MAX_IO 32u

/* Timing & Wrapper Counters --------------------------------------------------------------------- */

typedef struct {
    uint64_t calls;
    uint64_t wall_ns;
} probe_wrap_t;

static probe_wrap_t g_runner_run_multi;
static probe_wrap_t g_cpu_quantize;
static probe_wrap_t g_cpu_dequantize;
static probe_wrap_t g_cpu_compact;
static probe_wrap_t g_bo_sync;
static probe_wrap_t g_bo_sync_range;
static probe_wrap_t g_bo_alloc;
static uint64_t     g_bo_alloc_bytes;
static uint64_t     g_bo_alloc_by_partition[16];

static uint64_t probe_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

static void probe_reset_run_delta(probe_wrap_t *dst, const probe_wrap_t *start)
{
    dst->calls   = 0ULL;
    dst->wall_ns = 0ULL;
    (void)start;
}

/* Linker-wrapped driver/common entry points ---------------------------------------------------- */

extern int __real_litenpu_runner_run_multi(
    litenpu_runner_t *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t num_inputs,
    litenpu_runner_out_t *outputs,
    uint32_t num_outputs,
    litenpu_run_stats_t *stats_out);

int __wrap_litenpu_runner_run_multi(
    litenpu_runner_t *runner,
    const litenpu_runner_in_t *inputs,
    uint32_t num_inputs,
    litenpu_runner_out_t *outputs,
    uint32_t num_outputs,
    litenpu_run_stats_t *stats_out)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_runner_run_multi(runner, inputs, num_inputs, outputs, num_outputs, stats_out);
    g_runner_run_multi.calls   += 1ULL;
    g_runner_run_multi.wall_ns += (probe_now_ns() - t0);
    return rc;
}

extern int __real_litenpu_cpu_quantize_f32(
    const float *src_f32, void *dst_q, size_t num_elems,
    float scale, int32_t zero_point, litenpu_dtype_t dst_dtype);

int __wrap_litenpu_cpu_quantize_f32(
    const float *src_f32, void *dst_q, size_t num_elems,
    float scale, int32_t zero_point, litenpu_dtype_t dst_dtype)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_cpu_quantize_f32(src_f32, dst_q, num_elems, scale, zero_point, dst_dtype);
    g_cpu_quantize.calls   += 1ULL;
    g_cpu_quantize.wall_ns += (probe_now_ns() - t0);
    return rc;
}

extern int __real_litenpu_cpu_dequantize_f32(
    const void *src_q, float *dst_f32, size_t num_elems,
    float scale, int32_t zero_point, litenpu_dtype_t src_dtype);

int __wrap_litenpu_cpu_dequantize_f32(
    const void *src_q, float *dst_f32, size_t num_elems,
    float scale, int32_t zero_point, litenpu_dtype_t src_dtype)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_cpu_dequantize_f32(src_q, dst_f32, num_elems, scale, zero_point, src_dtype);
    g_cpu_dequantize.calls   += 1ULL;
    g_cpu_dequantize.wall_ns += (probe_now_ns() - t0);
    return rc;
}

extern void __real_litenpu_cpu_compact_rows_inplace(
    void *buf, uint32_t num_rows, uint32_t valid_cols, uint32_t src_row_stride);

void __wrap_litenpu_cpu_compact_rows_inplace(
    void *buf, uint32_t num_rows, uint32_t valid_cols, uint32_t src_row_stride)
{
    uint64_t t0 = probe_now_ns();
    __real_litenpu_cpu_compact_rows_inplace(buf, num_rows, valid_cols, src_row_stride);
    g_cpu_compact.calls   += 1ULL;
    g_cpu_compact.wall_ns += (probe_now_ns() - t0);
}

extern int __real_litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir);

int __wrap_litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_bo_sync(dev, bo, dir);
    g_bo_sync.calls   += 1ULL;
    g_bo_sync.wall_ns += (probe_now_ns() - t0);
    return rc;
}

extern int __real_litenpu_bo_sync_range(
    litenpu_device_t *dev, litenpu_bo_t *bo,
    uint64_t offset_bytes, uint64_t size_bytes, uint32_t dir);

int __wrap_litenpu_bo_sync_range(
    litenpu_device_t *dev, litenpu_bo_t *bo,
    uint64_t offset_bytes, uint64_t size_bytes, uint32_t dir)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_bo_sync_range(dev, bo, offset_bytes, size_bytes, dir);
    g_bo_sync_range.calls   += 1ULL;
    g_bo_sync_range.wall_ns += (probe_now_ns() - t0);
    return rc;
}

extern int __real_litenpu_bo_alloc(
    litenpu_device_t *dev, litenpu_bo_partition_t partition,
    uint64_t size_bytes, litenpu_bo_t **bo_out);

int __wrap_litenpu_bo_alloc(
    litenpu_device_t *dev, litenpu_bo_partition_t partition,
    uint64_t size_bytes, litenpu_bo_t **bo_out)
{
    uint64_t t0 = probe_now_ns();
    int rc = __real_litenpu_bo_alloc(dev, partition, size_bytes, bo_out);
    g_bo_alloc.calls   += 1ULL;
    g_bo_alloc.wall_ns += (probe_now_ns() - t0);
    g_bo_alloc_bytes   += size_bytes;
    if ((uint32_t)partition < 16u) {
        g_bo_alloc_by_partition[(uint32_t)partition] += size_bytes;
    }
    return rc;
}

/* Helpers --------------------------------------------------------------------------------------- */

static int probe_parse_u32(const char *s, uint32_t *out, int base)
{
    char *end = NULL;
    unsigned long v;
    if (s == NULL || out == NULL) return -1;
    v = strtoul(s, &end, base);
    if (end == s || *end != '\0') return -1;
    *out = (uint32_t)v;
    return 0;
}

static void probe_print_json_string(const char *s)
{
    const char *p;
    putchar('"');
    if (s != NULL) {
        for (p = s; *p != '\0'; ++p) {
            unsigned char c = (unsigned char)*p;
            switch (c) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (c < 0x20u) {
                    printf("\\u%04x", (unsigned)c);
                } else {
                    putchar((int)c);
                }
                break;
            }
        }
    }
    putchar('"');
}

static uint32_t probe_dtype_bytes(uint8_t dt)
{
    switch (dt) {
    case (uint8_t)LITENPU_DTYPE_INT8:
    case (uint8_t)LITENPU_DTYPE_UINT8:
        return 1u;
    case (uint8_t)LITENPU_DTYPE_INT16:
        return 2u;
    case (uint8_t)LITENPU_DTYPE_INT32:
    case (uint8_t)LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 1u;
    }
}

static uint32_t probe_view_elem_count(const litenpu_io_info_t *info, uint32_t *ndim_out, int64_t shape_out[6])
{
    uint32_t nd = info->ndim;
    uint32_t d;
    uint64_t prod = 1ULL;
    uint32_t model_eb = probe_dtype_bytes(info->dtype);
    if (nd < 1u || nd > 6u) {
        nd = 1u;
    }
    for (d = 0u; d < nd; ++d) {
        if (info->shape[d] <= 0) {
            prod = 0ULL;
            break;
        }
        prod *= (uint64_t)info->shape[d];
    }
    if (prod == 0ULL || prod * (uint64_t)model_eb != (uint64_t)info->byte_size) {
        nd = 1u;
        prod = (model_eb > 0u) ? ((uint64_t)info->byte_size / (uint64_t)model_eb) : 0ULL;
        shape_out[0] = (int64_t)prod;
    } else {
        for (d = 0u; d < nd; ++d) {
            shape_out[d] = info->shape[d];
        }
    }
    for (d = nd; d < 6u; ++d) {
        shape_out[d] = 0;
    }
    *ndim_out = nd;
    return (uint32_t)prod;
}

static void probe_fill_bytes(void *buf, size_t n, int fill)
{
    uint8_t *p = (uint8_t *)buf;
    size_t i;
    for (i = 0u; i < n; ++i) {
        p[i] = fill ? (uint8_t)(((i * 7u) + 3u) & 0x3Fu) : 0u;
    }
}

static uint8_t *probe_read_file_bytes(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    if (len_out == NULL) return NULL;
    *len_out = 0u;
    if (path == NULL) return NULL;
    fp = fopen(path, "rb");
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((sz > 0L) ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

/* Infer an in-range upper bound for INT32 index inputs (e.g. GATHER embedding tables). */
static uint32_t probe_input_index_upper(const uint8_t *pkg, size_t pkg_len, uint32_t input_idx)
{
    const litenpu_pkg_header_t *hdr;
    uint64_t trailer_off = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint32_t io_cnt = 0u;
    uint32_t binding_dtype = 0u;
    bool have_binding = false;
    uint32_t cur_in = 0u;
    uint32_t i;

    if (pkg == NULL || pkg_len < sizeof(litenpu_pkg_header_t)) return 1u;
    hdr = (const litenpu_pkg_header_t *)pkg;
    if (hdr->magic != LITENPU_PKG_MAGIC) return 1u;
    if (litenpu_pkg_layout64(hdr, &trailer_off, &io_cnt, &total_bytes) != LITENPU_PKG_LAYOUT_OK) {
        return 1u;
    }
    if (total_bytes > (uint64_t)pkg_len) return 1u;

    if (io_cnt > 0u) {
        const uint8_t *trailer = pkg + (size_t)trailer_off;
        for (i = 0u; i < io_cnt; ++i) {
            const litenpu_pkg_io_binding_t *b =
                (const litenpu_pkg_io_binding_t *)(const void *)(trailer + ((size_t)i * sizeof(*b)));
            if (b->direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                b->direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                if (cur_in == input_idx) {
                    binding_dtype = b->dtype;
                    have_binding = true;
                    break;
                }
                ++cur_in;
            }
        }
    }
    if (have_binding && binding_dtype != (uint8_t)LITENPU_DTYPE_INT32) {
        return 1u;
    }
    for (i = 0u; i < (uint32_t)hdr->num_layers; ++i) {
        const litenpu_layer_desc_t *ly = (const litenpu_layer_desc_t *)(const void *)(
            pkg + sizeof(litenpu_pkg_header_t) + ((size_t)i * sizeof(*ly))
        );
        if (ly->op_type == (uint8_t)LITENPU_OP_GATHER &&
            (ly->reserved0 & (uint8_t)LITENPU_GATHER_R0_WEIGHT_TABLE) != 0u &&
            ly->in_dtype == (uint8_t)LITENPU_DTYPE_INT32 &&
            ly->pads_packed > 0u) {
            return (uint32_t)ly->pads_packed;
        }
    }
    return 1u;
}

static void probe_fill_index_sequence(void *buf, uint32_t elem_count, uint32_t dtype, uint32_t upper)
{
    uint32_t range = (upper > 0u) ? upper : 1u;
    uint32_t i;

    if (dtype == (uint32_t)LITENPU_DTYPE_INT32) {
        int32_t *p = (int32_t *)buf;
        for (i = 0u; i < elem_count; ++i) {
            p[i] = (int32_t)(i % range);
        }
    } else if (dtype == (uint32_t)LITENPU_DTYPE_INT16) {
        int16_t *p = (int16_t *)buf;
        for (i = 0u; i < elem_count; ++i) {
            p[i] = (int16_t)(i % range);
        }
    } else {
        probe_fill_bytes(buf, (size_t)elem_count, 1);
    }
}

typedef struct {
    uint32_t calls;
    uint64_t wall_ns;
} probe_delta_t;

static uint32_t probe_delta_calls(const probe_wrap_t *now, const probe_wrap_t *before)
{
    return (uint32_t)(now->calls - before->calls);
}

static uint64_t probe_delta_ns(const probe_wrap_t *now, const probe_wrap_t *before)
{
    return now->wall_ns - before->wall_ns;
}

static void probe_print_json_string_array(const char *const *arr, uint32_t n)
{
    uint32_t i;
    putchar('[');
    for (i = 0u; i < n; ++i) {
        if (i) putchar(',');
        probe_print_json_string(arr[i]);
    }
    putchar(']');
}

/* Main ------------------------------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    const char *pkg_path;
    const char *mode_str;
    uint32_t features_u32 = 0u;
    uint32_t tile_m = 16u, tile_n = 16u, tile_k = 16u;
    uint32_t simd_k = 8u, lanes_n = 8u, dma_bytes = 16u;
    uint32_t iters = 2u;
    uint32_t cores = 1u;
    const char *policy_str = "auto_cpu";
    int mode_fp32 = 0;
    int mode_raw = 0;
    litenpu_mock_cfg_t mock_cfg;
    litenpu_device_cfg_t dev_cfg;
    litenpu_model_cfg_t model_cfg;
    litenpu_session_cfg_t sess_cfg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_model_info_t minfo;
    litenpu_io_info_t in_info[PROBE_MAX_IO];
    litenpu_io_info_t out_info[PROBE_MAX_IO];
    uint32_t in_view_dtype[PROBE_MAX_IO];
    uint32_t out_view_dtype[PROBE_MAX_IO];
    uint32_t in_index_upper[PROBE_MAX_IO];
    uint8_t *pkg_bytes = NULL;
    size_t pkg_len = 0u;
    uint32_t n_in = 0u, n_out = 0u;
    void *in_bufs[PROBE_MAX_IO];
    void *out_bufs[PROBE_MAX_IO];
    uint32_t in_ndim[PROBE_MAX_IO];
    uint32_t out_ndim[PROBE_MAX_IO];
    int64_t in_shape[PROBE_MAX_IO][6];
    int64_t out_shape[PROBE_MAX_IO][6];
    uint32_t in_elems[PROBE_MAX_IO];
    uint32_t out_elems[PROBE_MAX_IO];
    uint64_t open_ns = 0ULL, model_load_ns = 0ULL, session_create_ns = 0ULL;
    int open_rc = LITENPU_OK, model_rc = LITENPU_OK, session_rc = LITENPU_OK;
    int run_rc = LITENPU_OK;
    litenpu_run_stats_t last_stats;
    char err_buf[512];
    uint32_t i, it;

    memset(&last_stats, 0, sizeof(last_stats));
    err_buf[0] = '\0';
    memset(in_bufs, 0, sizeof(in_bufs));
    memset(out_bufs, 0, sizeof(out_bufs));
    memset(in_info, 0, sizeof(in_info));
    memset(out_info, 0, sizeof(out_info));
    memset(in_view_dtype, 0, sizeof(in_view_dtype));
    memset(out_view_dtype, 0, sizeof(out_view_dtype));
    memset(in_index_upper, 0, sizeof(in_index_upper));
    memset(&minfo, 0, sizeof(minfo));
    memset(&g_runner_run_multi, 0, sizeof(g_runner_run_multi));
    memset(&g_cpu_quantize, 0, sizeof(g_cpu_quantize));
    memset(&g_cpu_dequantize, 0, sizeof(g_cpu_dequantize));
    memset(&g_cpu_compact, 0, sizeof(g_cpu_compact));
    memset(&g_bo_sync, 0, sizeof(g_bo_sync));
    memset(&g_bo_sync_range, 0, sizeof(g_bo_sync_range));
    memset(&g_bo_alloc, 0, sizeof(g_bo_alloc));
    memset(g_bo_alloc_by_partition, 0, sizeof(g_bo_alloc_by_partition));

    if (argc < 10) {
        fprintf(stderr,
            "Usage: %s <pkg_path> <features> <tile_m> <tile_n> <tile_k> <simd_k> <lanes_n> "
            "<dma_bytes> <mode:logical_q|logical_fp32|raw_q> [iters] [cores] [policy]\n",
            argv[0]);
        return 2;
    }
    pkg_path = argv[1];
    if (probe_parse_u32(argv[2], &features_u32, 0) != 0 ||
        probe_parse_u32(argv[3], &tile_m, 10) != 0 ||
        probe_parse_u32(argv[4], &tile_n, 10) != 0 ||
        probe_parse_u32(argv[5], &tile_k, 10) != 0 ||
        probe_parse_u32(argv[6], &simd_k, 10) != 0 ||
        probe_parse_u32(argv[7], &lanes_n, 10) != 0 ||
        probe_parse_u32(argv[8], &dma_bytes, 10) != 0) {
        fprintf(stderr, "Invalid numeric argument\n");
        return 2;
    }
    mode_str = argv[9];
    if (strcmp(mode_str, "logical_fp32") == 0) {
        mode_fp32 = 1;
    } else if (strcmp(mode_str, "logical_q") == 0) {
        mode_fp32 = 0;
    } else if (strcmp(mode_str, "raw_q") == 0) {
        mode_fp32 = 0;
        mode_raw = 1;
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode_str);
        return 2;
    }
    if (argc >= 11 && probe_parse_u32(argv[10], &iters, 10) != 0) return 2;
    if (iters == 0u) iters = 1u;
    if (argc >= 12 && probe_parse_u32(argv[11], &cores, 10) != 0) return 2;
    if (cores == 0u) cores = 1u;
    if (argc >= 13) policy_str = argv[12];
    pkg_bytes = probe_read_file_bytes(pkg_path, &pkg_len);

    litenpu_mock_cfg_init_default(&mock_cfg);
    mock_cfg.num_cores        = cores;
    mock_cfg.feature_mask     = features_u32;
    mock_cfg.has_feature_mask = true;
    mock_cfg.tile_m           = (uint8_t)tile_m;
    mock_cfg.tile_n           = (uint8_t)tile_n;
    mock_cfg.tile_k           = (uint8_t)tile_k;
    mock_cfg.simd_k           = (uint8_t)simd_k;
    mock_cfg.lanes_n          = (uint8_t)lanes_n;
    mock_cfg.dma_bytes        = (uint8_t)dma_bytes;
    mock_cfg.use_zero_onchip  = true;
    mock_cfg.mem_is_device_local = 0u;
    mock_cfg.has_mem_local    = true;

    litenpu_device_cfg_init_default(&dev_cfg);
    dev_cfg.enable_irqs   = false;
    dev_cfg.backend_cfg   = &mock_cfg;

    {
        uint64_t t0 = probe_now_ns();
        open_rc = litenpu_open_uri("mock://", &dev_cfg, &dev);
        open_ns = probe_now_ns() - t0;
    }
    if (open_rc == LITENPU_OK) {
        litenpu_model_cfg_init_default(&model_cfg);
        if (strcmp(policy_str, "disabled") == 0) {
            model_cfg.fallback_policy = LITENPU_FALLBACK_DISABLED;
        } else if (strcmp(policy_str, "force_cpu") == 0) {
            model_cfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
        } else {
            model_cfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
        }
        model_cfg.copy_pkg_blob = true;
        {
            uint64_t t0 = probe_now_ns();
            model_rc = litenpu_model_load_file(dev, pkg_path, &model_cfg, &model);
            model_load_ns = probe_now_ns() - t0;
        }
    }
    if (model_rc == LITENPU_OK && model != NULL) {
        litenpu_session_cfg_init_default(&sess_cfg);
        sess_cfg.enable_shape_cache = true;
        sess_cfg.thread_safe        = true;
        {
            uint64_t t0 = probe_now_ns();
            session_rc = litenpu_session_create(model, &sess_cfg, &sess);
            session_create_ns = probe_now_ns() - t0;
        }
        (void)litenpu_model_get_info(model, &minfo);
        n_in  = litenpu_model_num_inputs(model);
        n_out = litenpu_model_num_outputs(model);
        if (n_in > PROBE_MAX_IO) n_in = PROBE_MAX_IO;
        if (n_out > PROBE_MAX_IO) n_out = PROBE_MAX_IO;
        for (i = 0u; i < n_in; ++i) {
            uint32_t model_dtype;
            uint32_t view_dtype;
            (void)litenpu_model_get_input_info(model, i, &in_info[i]);
            model_dtype = (uint32_t)in_info[i].dtype;
            /* `logical_fp32` only quantizes/dequantizes INT8/UINT8 boundaries; integer
             * tensors such as INT32 input_ids must keep their native dtype. */
            view_dtype = (mode_fp32 && (model_dtype == (uint32_t)LITENPU_DTYPE_INT8 ||
                                        model_dtype == (uint32_t)LITENPU_DTYPE_UINT8))
                ? (uint32_t)LITENPU_DTYPE_FP32 : model_dtype;
            in_view_dtype[i] = view_dtype;
            in_index_upper[i] = 1u;
            if (model_dtype == (uint32_t)LITENPU_DTYPE_INT32 ||
                model_dtype == (uint32_t)LITENPU_DTYPE_INT16) {
                in_index_upper[i] = probe_input_index_upper(pkg_bytes, pkg_len, i);
            }
            in_elems[i] = probe_view_elem_count(&in_info[i], &in_ndim[i], in_shape[i]);
            {
                uint32_t vb = probe_dtype_bytes((uint8_t)view_dtype);
                size_t nbytes = (size_t)in_elems[i] * (size_t)vb;
                if (nbytes < 64u) nbytes = 64u;
                in_bufs[i] = calloc(1u, nbytes);
                if (in_bufs[i] != NULL) {
                    if (view_dtype == (uint32_t)LITENPU_DTYPE_FP32) {
                        float *fp = (float *)in_bufs[i];
                        uint32_t k;
                        float sc = (in_info[i].scale > 0.0f) ? in_info[i].scale : 0.02f;
                        for (k = 0u; k < in_elems[i]; ++k) {
                            fp[k] = (float)(((int32_t)(k % 17u)) - 8) * sc * 0.25f;
                        }
                    } else if (view_dtype == (uint32_t)LITENPU_DTYPE_INT32 ||
                               view_dtype == (uint32_t)LITENPU_DTYPE_INT16) {
                        probe_fill_index_sequence(in_bufs[i], in_elems[i], view_dtype, in_index_upper[i]);
                    } else {
                        probe_fill_bytes(in_bufs[i], nbytes, 1);
                    }
                }
            }
        }
        for (i = 0u; i < n_out; ++i) {
            uint32_t model_dtype;
            uint32_t view_dtype;
            (void)litenpu_model_get_output_info(model, i, &out_info[i]);
            model_dtype = (uint32_t)out_info[i].dtype;
            view_dtype = (mode_fp32 && (model_dtype == (uint32_t)LITENPU_DTYPE_INT8 ||
                                        model_dtype == (uint32_t)LITENPU_DTYPE_UINT8))
                ? (uint32_t)LITENPU_DTYPE_FP32 : model_dtype;
            out_view_dtype[i] = view_dtype;
            out_elems[i] = probe_view_elem_count(&out_info[i], &out_ndim[i], out_shape[i]);
            {
                uint32_t vb = probe_dtype_bytes((uint8_t)view_dtype);
                size_t nbytes = (size_t)out_elems[i] * (size_t)vb;
                if (nbytes < 64u) nbytes = 64u;
                out_bufs[i] = calloc(1u, nbytes);
            }
        }
    }

    printf("{");
    printf("\"rc\":%d,", (open_rc != LITENPU_OK) ? open_rc :
                       (model_rc != LITENPU_OK) ? model_rc :
                       (session_rc != LITENPU_OK) ? session_rc : 0);
    printf("\"stage_rc\":{\"open\":%d,\"model_load\":%d,\"session_create\":%d},",
           open_rc, model_rc, session_rc);
    printf("\"error\":");
    if (open_rc != LITENPU_OK) {
        probe_print_json_string("litenpu_open_uri(mock://) failed");
    } else if (model_rc != LITENPU_OK) {
        probe_print_json_string("litenpu_model_load_file failed (caps/features/layout mismatch or package error)");
    } else if (session_rc != LITENPU_OK) {
        probe_print_json_string("litenpu_session_create failed");
    } else {
        probe_print_json_string("");
    }
    printf(",\"mode\":");
    probe_print_json_string(mode_str);
    printf(",\"policy\":");
    probe_print_json_string(policy_str);
    printf(",\"config\":{\"features_mask\":%u,\"tile_m\":%u,\"tile_n\":%u,\"tile_k\":%u,"
           "\"simd_k\":%u,\"lanes_n\":%u,\"dma_bytes\":%u,\"cores\":%u,\"iters\":%u},",
           features_u32, tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bytes, cores, iters);
    printf("\"timing_ns_host_only\":{\"open\":%llu,\"model_load\":%llu,\"session_create\":%llu},",
           (unsigned long long)open_ns, (unsigned long long)model_load_ns,
           (unsigned long long)session_create_ns);
    printf("\"model_info\":{\"num_layers\":%u,\"required_features\":%u,\"total_arena_bytes\":%llu,"
           "\"onchip_arena_bytes\":%llu,\"num_inputs\":%u,\"num_outputs\":%u},",
           minfo.num_layers, minfo.required_features,
           (unsigned long long)minfo.total_arena_bytes,
           (unsigned long long)minfo.onchip_arena_bytes,
           minfo.num_inputs, minfo.num_outputs);

    printf("\"io\":{\"inputs\":[");
    for (i = 0u; i < n_in; ++i) {
        if (i) putchar(',');
        printf("{\"name\":");
        probe_print_json_string(in_info[i].name);
        printf(",\"dtype\":%u,\"view_dtype\":%u,\"layout\":%u,\"ndim\":%u,\"byte_size\":%u,\"model_layout\":%u,"
               "\"shape\":[",
               (unsigned)in_info[i].dtype, (unsigned)in_view_dtype[i], (unsigned)in_info[i].layout,
               (unsigned)in_info[i].ndim, in_info[i].byte_size,
               (unsigned)in_info[i].layout);
        {
            uint32_t d;
            for (d = 0u; d < in_ndim[i]; ++d) {
                if (d) putchar(',');
                printf("%lld", (long long)in_shape[i][d]);
            }
        }
        printf("]}");
    }
    printf("],\"outputs\":[");
    for (i = 0u; i < n_out; ++i) {
        if (i) putchar(',');
        printf("{\"name\":");
        probe_print_json_string(out_info[i].name);
        printf(",\"dtype\":%u,\"view_dtype\":%u,\"layout\":%u,\"ndim\":%u,\"byte_size\":%u,\"model_layout\":%u,"
               "\"shape\":[",
               (unsigned)out_info[i].dtype, (unsigned)out_view_dtype[i], (unsigned)out_info[i].layout,
               (unsigned)out_info[i].ndim, out_info[i].byte_size,
               (unsigned)out_info[i].layout);
        {
            uint32_t d;
            for (d = 0u; d < out_ndim[i]; ++d) {
                if (d) putchar(',');
                printf("%lld", (long long)out_shape[i][d]);
            }
        }
        printf("]}");
    }
    printf("]},");

    printf("\"runs\":[");
    if (session_rc == LITENPU_OK && sess != NULL) {
        for (it = 0u; it < iters; ++it) {
            litenpu_tensor_view_t in_views[PROBE_MAX_IO];
            litenpu_tensor_view_t out_views[PROBE_MAX_IO];
            probe_wrap_t r0 = g_runner_run_multi;
            probe_wrap_t q0 = g_cpu_quantize;
            probe_wrap_t dq0 = g_cpu_dequantize;
            probe_wrap_t c0 = g_cpu_compact;
            probe_wrap_t bs0 = g_bo_sync;
            probe_wrap_t bsr0 = g_bo_sync_range;
            uint64_t run_ns;
            uint64_t t0;
            uint32_t d;
            for (i = 0u; i < n_in; ++i) {
                litenpu_tensor_view_init(&in_views[i]);
                in_views[i].data    = in_bufs[i];
                in_views[i].dtype   = (uint8_t)in_view_dtype[i];
                in_views[i].layout  = mode_raw ? (uint8_t)LITENPU_IO_LAYOUT_RAW : (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
                in_views[i].ndim    = in_ndim[i];
                for (d = 0u; d < in_ndim[i]; ++d) in_views[i].shape[d] = in_shape[i][d];
            }
            for (i = 0u; i < n_out; ++i) {
                litenpu_tensor_view_init(&out_views[i]);
                out_views[i].data   = out_bufs[i];
                out_views[i].dtype  = (uint8_t)out_view_dtype[i];
                out_views[i].layout = mode_raw ? (uint8_t)LITENPU_IO_LAYOUT_RAW : (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
                out_views[i].ndim   = out_ndim[i];
                for (d = 0u; d < out_ndim[i]; ++d) out_views[i].shape[d] = out_shape[i][d];
            }
            t0 = probe_now_ns();
            run_rc = litenpu_session_run(
                sess,
                (n_in > 0u) ? in_views : NULL, n_in,
                (n_out > 0u) ? out_views : NULL, n_out,
                &last_stats);
            run_ns = probe_now_ns() - t0;
            if (run_rc != LITENPU_OK) {
                const char *err = litenpu_session_last_error(sess);
                snprintf(err_buf, sizeof(err_buf), "%s", (err != NULL) ? err : "session_run failed");
            }
            if (it) putchar(',');
            printf("{\"iteration\":%u,\"rc\":%d,\"wall_ns\":%llu,"
                   "\"stats\":{\"elapsed_us\":%llu,\"hw_cycles\":%llu,\"stall_cycles\":%llu,"
                   "\"logical_ops\":%llu,\"padded_ops\":%llu,\"total_layers\":%u,"
                   "\"hw_layers\":%u,\"cpu_fallback_layers\":%u,\"gops_x100\":%u},"
                   "\"wraps\":{\"runner_run_multi_calls\":%u,\"runner_run_multi_wall_ns\":%llu,"
                   "\"quantize_calls\":%u,\"quantize_wall_ns\":%llu,"
                   "\"dequantize_calls\":%u,\"dequantize_wall_ns\":%llu,"
                   "\"compact_calls\":%u,\"compact_wall_ns\":%llu,"
                   "\"bo_sync_calls\":%u,\"bo_sync_wall_ns\":%llu,"
                   "\"bo_sync_range_calls\":%u,\"bo_sync_range_wall_ns\":%llu}}",
                   it, run_rc, (unsigned long long)run_ns,
                   (unsigned long long)last_stats.elapsed_us,
                   (unsigned long long)last_stats.hw_cycles,
                   (unsigned long long)last_stats.stall_cycles,
                   (unsigned long long)last_stats.logical_ops,
                   (unsigned long long)last_stats.padded_ops,
                   last_stats.total_layers, last_stats.hw_layers,
                   last_stats.cpu_fallback_layers, last_stats.gops_x100,
                   probe_delta_calls(&g_runner_run_multi, &r0),
                   (unsigned long long)probe_delta_ns(&g_runner_run_multi, &r0),
                   probe_delta_calls(&g_cpu_quantize, &q0),
                   (unsigned long long)probe_delta_ns(&g_cpu_quantize, &q0),
                   probe_delta_calls(&g_cpu_dequantize, &dq0),
                   (unsigned long long)probe_delta_ns(&g_cpu_dequantize, &dq0),
                   probe_delta_calls(&g_cpu_compact, &c0),
                   (unsigned long long)probe_delta_ns(&g_cpu_compact, &c0),
                   probe_delta_calls(&g_bo_sync, &bs0),
                   (unsigned long long)probe_delta_ns(&g_bo_sync, &bs0),
                   probe_delta_calls(&g_bo_sync_range, &bsr0),
                   (unsigned long long)probe_delta_ns(&g_bo_sync_range, &bsr0));
            if (run_rc != LITENPU_OK) break;
        }
    }
    printf("],");
    printf("\"run_error\":");
    probe_print_json_string(err_buf);
    printf(",\"process_wraps\":{\"runner_run_multi_calls\":%llu,\"runner_run_multi_wall_ns\":%llu,"
           "\"quantize_calls\":%llu,\"quantize_wall_ns\":%llu,"
           "\"dequantize_calls\":%llu,\"dequantize_wall_ns\":%llu,"
           "\"compact_calls\":%llu,\"compact_wall_ns\":%llu,"
           "\"bo_sync_calls\":%llu,\"bo_sync_wall_ns\":%llu,"
           "\"bo_sync_range_calls\":%llu,\"bo_sync_range_wall_ns\":%llu,"
           "\"bo_alloc_calls\":%llu,\"bo_alloc_wall_ns\":%llu,\"bo_alloc_bytes\":%llu,"
           "\"bo_alloc_bytes_by_partition\":{\"raw\":%llu,\"weights\":%llu,\"arena\":%llu,"
           "\"input\":%llu,\"output\":%llu,\"aux_kv\":%llu,\"lut\":%llu,\"onchip\":%llu}}",
           (unsigned long long)g_runner_run_multi.calls,
           (unsigned long long)g_runner_run_multi.wall_ns,
           (unsigned long long)g_cpu_quantize.calls,
           (unsigned long long)g_cpu_quantize.wall_ns,
           (unsigned long long)g_cpu_dequantize.calls,
           (unsigned long long)g_cpu_dequantize.wall_ns,
           (unsigned long long)g_cpu_compact.calls,
           (unsigned long long)g_cpu_compact.wall_ns,
           (unsigned long long)g_bo_sync.calls,
           (unsigned long long)g_bo_sync.wall_ns,
           (unsigned long long)g_bo_sync_range.calls,
           (unsigned long long)g_bo_sync_range.wall_ns,
           (unsigned long long)g_bo_alloc.calls,
           (unsigned long long)g_bo_alloc.wall_ns,
           (unsigned long long)g_bo_alloc_bytes,
           (unsigned long long)g_bo_alloc_by_partition[0],
           (unsigned long long)g_bo_alloc_by_partition[1],
           (unsigned long long)g_bo_alloc_by_partition[2],
           (unsigned long long)g_bo_alloc_by_partition[3],
           (unsigned long long)g_bo_alloc_by_partition[4],
           (unsigned long long)g_bo_alloc_by_partition[5],
           (unsigned long long)g_bo_alloc_by_partition[6],
           (unsigned long long)g_bo_alloc_by_partition[7]);
    printf("}\n");

    for (i = 0u; i < PROBE_MAX_IO; ++i) {
        free(in_bufs[i]);
        free(out_bufs[i]);
    }
    free(pkg_bytes);
    if (sess != NULL) litenpu_session_destroy(sess);
    if (model != NULL) litenpu_model_destroy(model);
    if (dev != NULL) litenpu_close(dev);
    (void)probe_reset_run_delta;
    (void)probe_print_json_string_array;
    return (run_rc == LITENPU_OK && session_rc == LITENPU_OK && model_rc == LITENPU_OK && open_rc == LITENPU_OK) ? 0 : 1;
}
