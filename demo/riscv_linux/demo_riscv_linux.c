/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Tutorial-quality C11 user-space inference demo for LiteNPU on RISC-V Linux
 * (VexRiscvSMP + generic-uio + reserved-memory DMA pool, or `mock://` on host).
 *
 * Demonstrates the public `liblitenpu.so` runtime workflow:
 *   1. Initialize Linux backends and open a device URI (`uio://` or `mock://`).
 *   2. Query and print discovered cores and `litenpu_core_caps_t` capabilities.
 *   3. Load a compiled `.pkg.bin` model (`LITENPU_FALLBACK_AUTO_CPU` or `--strict-hw`).
 *   4. Inspect model input/output tensor descriptors.
 *   5. Create a `litenpu_session_t` inference session.
 *   6. Load `samples.bin` (`"LNSM"` v1), bind `litenpu_tensor_view_t` via either
 *      zero-copy `litenpu_bo_alloc` buffers (`--zero-copy`, default) or host
 *      `malloc()` buffers (`--user-buf`), execute `litenpu_session_run()`, and
 *      verify 0-ULP bit-exactness against golden outputs with cycle/GOPS telemetry.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_driver.h"
#include "litenpu_linux.h"
#include "litenpu_runner.h"
#include "litenpu_session.h"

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
    uint8_t       *blob;
    size_t         blob_bytes;
    lnsm_header_t  hdr;
    const lnsm_io_desc_t *in_descs;
    const lnsm_io_desc_t *out_descs;
    const uint8_t *payload;
    size_t         sample_stride;
} lnsm_bundle_t;

/* Helpers -------------------------------------------------------------------------------------- */

static void print_usage(const char *prog)
{
    printf(
        "Usage: %s [OPTIONS...]\n"
        "\n"
        "Run LiteNPU inference on RISC-V Linux (`uio://`) or host (`mock://`)\n"
        "using `liblitenpu.so` public Session/BO APIs and verify 0-ULP accuracy.\n"
        "\n"
        "Options:\n"
        "  --uri <URI>       Device URI (default: uio://)\n"
        "  --pkg <PATH>      Compiled .pkg.bin path (default: /usr/share/litenpu/model.pkg.bin)\n"
        "  --samples <PATH>  Golden samples.bin path (default: /usr/share/litenpu/samples.bin)\n"
        "  --limit <N>       Maximum number of samples to execute (default: all)\n"
        "  --strict-hw       Reject models requiring CPU fallback (`LITENPU_FALLBACK_DISABLED`)\n"
        "  --no-irq          Disable interrupt waiting (`enable_irqs = false`)\n"
        "  --zero-copy       Use `litenpu_bo_alloc` zero-copy DMA buffers (default)\n"
        "  --user-buf        Use `malloc` user-space buffers instead of BOs\n"
        "  -h, --help        Show this help message and exit\n",
        (prog != NULL) ? prog : "demo_riscv_linux");
}

static size_t align_up_64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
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
    size_t fsz;
    uint8_t *blob = NULL;
    size_t desc_bytes;
    size_t sample_stride = 0u;
    size_t need_bytes;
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

    desc_bytes = ((size_t)out->hdr.num_inputs + (size_t)out->hdr.num_outputs) * sizeof(lnsm_io_desc_t);
    if (fsz < sizeof(lnsm_header_t) + desc_bytes) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: truncated IO descriptors in '%s'\n", path);
        free(blob);
        return -1;
    }

    out->in_descs  = (const lnsm_io_desc_t *)(blob + sizeof(lnsm_header_t));
    out->out_descs = out->in_descs + out->hdr.num_inputs;
    out->payload   = blob + sizeof(lnsm_header_t) + desc_bytes;

    for (j = 0u; j < out->hdr.num_inputs; ++j) {
        sample_stride += align_up_64((size_t)out->in_descs[j].byte_size);
    }
    for (j = 0u; j < out->hdr.num_outputs; ++j) {
        sample_stride += align_up_64((size_t)out->out_descs[j].byte_size);
    }
    need_bytes = sizeof(lnsm_header_t) + desc_bytes + (size_t)out->hdr.num_samples * sample_stride;
    if (fsz < need_bytes) {
        fprintf(stderr,
                "[RISCV-LINUX-DEMO] ERROR: truncated samples payload (got %zu, need %zu)\n",
                fsz, need_bytes);
        free(blob);
        return -1;
    }

    out->blob          = blob;
    out->blob_bytes    = fsz;
    out->sample_stride = sample_stride;
    return 0;
}

/* Main ----------------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    const char *uri          = "uio://";
    const char *pkg_path     = "/usr/share/litenpu/model.pkg.bin";
    const char *samples_path = "/usr/share/litenpu/samples.bin";
    uint32_t    limit        = 0u;
    bool        strict_hw    = false;
    bool        no_irq       = false;
    bool        zero_copy    = true;
    int         i;

    litenpu_device_cfg_t  dcfg;
    litenpu_device_t     *dev   = NULL;
    litenpu_model_cfg_t   mcfg;
    litenpu_model_t      *model = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_session_t    *sess  = NULL;
    lnsm_bundle_t         bundle;
    bool                  bundle_loaded = false;

    uint32_t              num_cores = 0u;
    uint32_t              num_in    = 0u;
    uint32_t              num_out   = 0u;
    litenpu_io_info_t    *in_infos  = NULL;
    litenpu_io_info_t    *out_infos = NULL;
    litenpu_bo_t        **in_bos    = NULL;
    litenpu_bo_t        **out_bos   = NULL;
    void                **in_ptrs   = NULL;
    void                **out_ptrs  = NULL;
    litenpu_tensor_view_t *in_views  = NULL;
    litenpu_tensor_view_t *out_views = NULL;

    uint32_t eff_samples    = 0u;
    uint32_t global_max_ulp = 0u;
    uint64_t total_checked_bytes = 0ULL;
    uint64_t total_lat_us        = 0ULL;
    uint64_t total_logical_ops   = 0ULL;
    uint64_t total_irq_wakeups   = 0ULL;
    bool     all_ok              = true;
    int      exit_code           = 1;
    int      rc;
    uint32_t c, j, s;

    memset(&bundle, 0, sizeof(bundle));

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
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --limit requires an argument.\n");
                return 1;
            }
            limit = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strncmp(argv[i], "--limit=", 8) == 0) {
            limit = (uint32_t)strtoul(argv[i] + 8, NULL, 0);
        } else if (strcmp(argv[i], "--strict-hw") == 0) {
            strict_hw = true;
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

    /* 1. Initialize Linux backends & open the device URI (`uio://`, `mock://`, etc.). */
    rc = litenpu_linux_init();
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_linux_init() failed: %s\n",
                litenpu_strerror(rc));
        goto cleanup;
    }

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = !no_irq;

    printf("[RISCV-LINUX-DEMO] Opening uri=%s irq=%s buffer_mode=%s strict_hw=%s\n",
           uri,
           dcfg.enable_irqs ? "on" : "off",
           zero_copy ? "zero-copy" : "user-buf",
           strict_hw ? "on" : "off");

    rc = litenpu_open_uri(uri, &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_open_uri('%s') failed: %s\n",
                uri, litenpu_strerror(rc));
        goto cleanup;
    }

    /* 2. Query & print discovered hardware cores and capabilities. */
    num_cores = litenpu_get_num_cores(dev);
    printf("[RISCV-LINUX-DEMO] Discovered %u LiteNPU core(s)\n", num_cores);
    for (c = 0u; c < num_cores; ++c) {
        litenpu_core_caps_t caps;
        char feat_str[128];
        rc = litenpu_get_core_caps(dev, c, &caps);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_get_core_caps(%u) failed: %s\n",
                    c, litenpu_strerror(rc));
            goto cleanup;
        }
        format_feature_mask(caps.feature_mask, feat_str, sizeof(feat_str));
        printf("[RISCV-LINUX-DEMO]   core%u: abi=v%u tile=%ux%ux%u simd_k=%u lanes_n=%u "
               "dma_bytes=%u onchip=%uKiB local_mem=%u dma_off=0x%" PRIx64 " features=%s\n",
               caps.core_id, caps.abi_version,
               caps.tile_m, caps.tile_n, caps.tile_k,
               caps.simd_k, caps.lanes_n, caps.dma_bytes,
               caps.onchip_kb, caps.mem_is_device_local,
               (uint64_t)caps.dma_phys_offset, feat_str);
    }

    /* 3. Load compiled `.pkg.bin` model. */
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.fallback_policy = strict_hw ? LITENPU_FALLBACK_DISABLED : LITENPU_FALLBACK_AUTO_CPU;

    rc = litenpu_model_load_file(dev, pkg_path, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_model_load_file('%s') failed: %s\n",
                pkg_path, litenpu_strerror(rc));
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

    in_infos  = (litenpu_io_info_t *)calloc(num_in, sizeof(*in_infos));
    out_infos = (litenpu_io_info_t *)calloc(num_out, sizeof(*out_infos));
    in_bos    = (litenpu_bo_t **)calloc(num_in, sizeof(*in_bos));
    out_bos   = (litenpu_bo_t **)calloc(num_out, sizeof(*out_bos));
    in_ptrs   = (void **)calloc(num_in, sizeof(*in_ptrs));
    out_ptrs  = (void **)calloc(num_out, sizeof(*out_ptrs));
    in_views  = (litenpu_tensor_view_t *)calloc(num_in, sizeof(*in_views));
    out_views = (litenpu_tensor_view_t *)calloc(num_out, sizeof(*out_views));
    if (in_infos == NULL || out_infos == NULL || in_bos == NULL || out_bos == NULL ||
        in_ptrs == NULL || out_ptrs == NULL || in_views == NULL || out_views == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: host allocation failed for IO tables\n");
        goto cleanup;
    }

    printf("[RISCV-LINUX-DEMO] Model '%s': %u input(s), %u output(s)\n",
           pkg_path, num_in, num_out);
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

    /* 5. Create execution session. */
    litenpu_session_cfg_init_default(&scfg);
    rc = litenpu_session_create(model, &scfg, &sess);
    if (rc != LITENPU_OK || sess == NULL) {
        fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_session_create() failed: %s\n",
                litenpu_strerror(rc));
        goto cleanup;
    }

    /* 6. Load golden samples (`samples.bin`), allocate IO buffers, run & verify 0-ULP. */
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

    for (j = 0u; j < num_in; ++j) {
        size_t alloc_sz = align_up_64((size_t)in_infos[j].byte_size);
        if (alloc_sz == 0u) alloc_sz = 64u;
        if (zero_copy) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)alloc_sz, &in_bos[j]);
            if (rc != LITENPU_OK || in_bos[j] == NULL) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_alloc(in[%u]) failed: %s\n",
                        j, litenpu_strerror(rc));
                goto cleanup;
            }
            in_ptrs[j] = litenpu_bo_host_ptr(in_bos[j]);
        } else {
            in_ptrs[j] = calloc(1u, alloc_sz);
            if (in_ptrs[j] == NULL) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: malloc(in[%u]) failed\n", j);
                goto cleanup;
            }
        }
    }
    for (j = 0u; j < num_out; ++j) {
        size_t alloc_sz = align_up_64((size_t)out_infos[j].byte_size);
        if (alloc_sz == 0u) alloc_sz = 64u;
        if (zero_copy) {
            rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)alloc_sz, &out_bos[j]);
            if (rc != LITENPU_OK || out_bos[j] == NULL) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: litenpu_bo_alloc(out[%u]) failed: %s\n",
                        j, litenpu_strerror(rc));
                goto cleanup;
            }
            out_ptrs[j] = litenpu_bo_host_ptr(out_bos[j]);
        } else {
            out_ptrs[j] = calloc(1u, alloc_sz);
            if (out_ptrs[j] == NULL) {
                fprintf(stderr, "[RISCV-LINUX-DEMO] ERROR: malloc(out[%u]) failed\n", j);
                goto cleanup;
            }
        }
    }

    eff_samples = bundle.hdr.num_samples;
    if (limit > 0u && limit < eff_samples) {
        eff_samples = limit;
    }

    for (s = 0u; s < eff_samples; ++s) {
        const uint8_t *sample_ptr = bundle.payload + ((size_t)s * bundle.sample_stride);
        const uint8_t *cursor = sample_ptr;
        litenpu_run_stats_t stats;
        uint32_t sample_max_ulp = 0u;

        for (j = 0u; j < num_in; ++j) {
            memcpy(in_ptrs[j], cursor, in_infos[j].byte_size);
            cursor += align_up_64((size_t)in_infos[j].byte_size);

            litenpu_tensor_view_init(&in_views[j]);
            in_views[j].data      = in_ptrs[j];
            in_views[j].phys_addr = zero_copy ? litenpu_bo_dev_addr(in_bos[j]) : LITENPU_DEV_ADDR_INVALID;
            populate_tensor_view_shape(&in_views[j], &in_infos[j]);
        }
        for (j = 0u; j < num_out; ++j) {
            memset(out_ptrs[j], 0, out_infos[j].byte_size);

            litenpu_tensor_view_init(&out_views[j]);
            out_views[j].data      = out_ptrs[j];
            out_views[j].phys_addr = zero_copy ? litenpu_bo_dev_addr(out_bos[j]) : LITENPU_DEV_ADDR_INVALID;
            populate_tensor_view_shape(&out_views[j], &out_infos[j]);
        }

        memset(&stats, 0, sizeof(stats));
        rc = litenpu_session_run(sess, in_views, num_in, out_views, num_out, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr,
                    "[RISCV-LINUX-DEMO] ERROR: sample %u litenpu_session_run() failed: %s (%s)\n",
                    s, litenpu_strerror(rc), litenpu_session_last_error(sess));
            all_ok = false;
            break;
        }

        for (j = 0u; j < num_out; ++j) {
            uint32_t u = compute_buffer_max_ulp(
                out_ptrs[j],
                cursor,
                out_infos[j].byte_size,
                out_infos[j].dtype
            );
            if (u > sample_max_ulp) {
                sample_max_ulp = u;
            }
            total_checked_bytes += (uint64_t)out_infos[j].byte_size;
            cursor += align_up_64((size_t)out_infos[j].byte_size);
        }

        if (sample_max_ulp > global_max_ulp) {
            global_max_ulp = sample_max_ulp;
        }
        total_lat_us      += stats.elapsed_us;
        total_logical_ops += stats.logical_ops;

        printf("[RISCV-LINUX-DEMO] sample=%u lat_us=%" PRIu64 " hw_cyc=%" PRIu64
               " stall_cyc=%" PRIu64 " hw_layers=%u cpu_fb=%u gops=%u.%02u max_ulp=%u\n",
               s,
               stats.elapsed_us,
               stats.hw_cycles,
               stats.stall_cycles,
               stats.hw_layers,
               stats.cpu_fallback_layers,
               stats.gops_x100 / 100u,
               stats.gops_x100 % 100u,
               sample_max_ulp);
    }

    {
        litenpu_sched_stats_t sstats;
        memset(&sstats, 0, sizeof(sstats));
        if (litenpu_get_sched_stats(dev, &sstats) == LITENPU_OK) {
            for (c = 0u; c < sstats.num_cores && c < LITENPU_MAX_CORES; ++c) {
                total_irq_wakeups += sstats.cores[c].irq_wakeups;
            }
        }
    }

    {
        uint64_t avg_lat_us = (eff_samples > 0u) ? (total_lat_us / (uint64_t)eff_samples) : 0ULL;
        double measured_gops = (total_lat_us > 0ULL)
            ? ((double)total_logical_ops / ((double)total_lat_us * 1000.0))
            : 0.0;
        bool passed = (all_ok && eff_samples > 0u && global_max_ulp == 0u);

        printf("[RISCV-LINUX-DEMO] SUMMARY model=%s samples=%u checked_bytes=%" PRIu64
               " max_ulp=%u avg_lat_us=%" PRIu64 " measured=%.2f GOPS"
               " irq_wakeups=%" PRIu64 " RESULT: %s\n",
               pkg_path,
               eff_samples,
               total_checked_bytes,
               global_max_ulp,
               avg_lat_us,
               measured_gops,
               total_irq_wakeups,
               passed ? "PASS (0-ULP)" : "FAIL");
        exit_code = passed ? 0 : 1;
    }

cleanup:
    if (bundle_loaded) {
        free(bundle.blob);
    }
    if (in_ptrs != NULL || in_bos != NULL) {
        for (j = 0u; j < num_in; ++j) {
            if (zero_copy) {
                if (in_bos != NULL && in_bos[j] != NULL && dev != NULL) {
                    (void)litenpu_bo_free(dev, in_bos[j]);
                }
            } else if (in_ptrs != NULL) {
                free(in_ptrs[j]);
            }
        }
    }
    if (out_ptrs != NULL || out_bos != NULL) {
        for (j = 0u; j < num_out; ++j) {
            if (zero_copy) {
                if (out_bos != NULL && out_bos[j] != NULL && dev != NULL) {
                    (void)litenpu_bo_free(dev, out_bos[j]);
                }
            } else if (out_ptrs != NULL) {
                free(out_ptrs[j]);
            }
        }
    }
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
