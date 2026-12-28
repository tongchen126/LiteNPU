/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Portable Linux C11 hardware diagnostics, capability inspector, sysfs/XADC
 * telemetry reader, and 64-bit DMA Buffer Object round-trip memory tester.
 * Built strictly against the public `litenpu.h` API and `liblitenpu.so`.
 */

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include "litenpu.h"

#ifndef DIAG_SYS_CLASS_NPU_DIR
#define DIAG_SYS_CLASS_NPU_DIR "/sys/class/npu"
#endif
#ifndef DIAG_DEBUGFS_ROOT
#define DIAG_DEBUGFS_ROOT      "/sys/kernel/debug/litenpu"
#endif

/* CLI & Formatting Helpers --------------------------------------------------------------------- */

static void diag_print_usage(const char *prog)
{
    printf(
        "Usage: %s [--list] [--uri <URI>] [--memtest-kb <KB>] [--no-irq] [-h|--help]\n"
        "\n"
        "Inspect LiteNPU device capabilities, runtime telemetry, optional sysfs/XADC\n"
        "attributes, and run a Buffer Object sync round-trip memory test.\n"
        "\n"
        "Options:\n"
        "  --list               Enumerate all installed LiteNPU cards (NPU devices + PCI BDF)\n"
        "  --uri <URI>          Device URI (e.g. npu://, npu://0, npu://1f:00.0, baremetal://, mock://)\n"
        "                       If omitted, auto-probes: npu:// -> baremetal:// -> mock://\n"
        "                       (mock:// is available only in opt-in test builds)\n"
        "  --memtest-kb <KB>    BO sync round-trip test size in KiB (default: 64, 0=skip)\n"
        "  --no-irq             Disable interrupt-driven wait on open\n"
        "  -h, --help           Show this help message and exit\n",
        (prog != NULL) ? prog : "litenpu_diag");
}

static bool diag_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long val;
    if (s == NULL || *s == '\0') {
        return false;
    }
    errno = 0;
    val = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    *out = (uint64_t)val;
    return true;
}

static void diag_print_features(uint32_t mask)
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
    size_t i;

    printf("0x%08X [CORE_BASE", mask);
    for (i = 0u; i < sizeof(k_feats) / sizeof(k_feats[0]); ++i) {
        if ((mask & k_feats[i].bit) != 0u) {
            printf(" %s", k_feats[i].name);
        }
    }
    printf("]");
}

static void diag_print_dtypes(uint32_t dtype_mask)
{
    static const struct {
        uint8_t     dt;
        const char *name;
    } k_dtypes[] = {
        { (uint8_t)LITENPU_DTYPE_INT8,  "INT8" },
        { (uint8_t)LITENPU_DTYPE_UINT8, "UINT8" },
        { (uint8_t)LITENPU_DTYPE_INT16, "INT16" },
        { (uint8_t)LITENPU_DTYPE_INT32, "INT32" },
        { (uint8_t)LITENPU_DTYPE_INT4,  "INT4" },
        { (uint8_t)LITENPU_DTYPE_UINT4, "UINT4" },
        { (uint8_t)LITENPU_DTYPE_FP16,  "FP16" },
        { (uint8_t)LITENPU_DTYPE_BF16,  "BF16" },
        { (uint8_t)LITENPU_DTYPE_FP32,  "FP32" }
    };
    size_t i;
    bool any = false;

    printf("0x%08X [", dtype_mask);
    for (i = 0u; i < sizeof(k_dtypes) / sizeof(k_dtypes[0]); ++i) {
        if ((dtype_mask & (1u << k_dtypes[i].dt)) != 0u) {
            printf("%s%s", any ? " " : "", k_dtypes[i].name);
            any = true;
        }
    }
    if (!any) {
        printf("NONE");
    }
    printf("]");
}

/* Sysfs, Debugfs & Optional Linux IIO XADC Telemetry ------------------------------------------- */

static bool diag_read_sysfs_line(const char *path, char *buf, size_t cap)
{
    int fd;
    ssize_t n;

    if (cap == 0u) {
        return false;
    }
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    n = read(fd, buf, cap - 1u);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[(size_t)n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return true;
}

static bool diag_read_sysfs_f64(const char *path, double *out)
{
    char buf[64];
    char *end = NULL;
    double v;

    if (!diag_read_sysfs_line(path, buf, sizeof(buf))) {
        return false;
    }
    errno = 0;
    v = strtod(buf, &end);
    if (errno != 0 || end == buf || *end != '\0') {
        return false;
    }
    *out = v;
    return true;
}

static bool diag_is_npu_class_entry(const char *name)
{
    size_t i;

    if (name == NULL) {
        return false;
    }
    if (strcmp(name, "npu") == 0) {
        return true;
    }
    if (strncmp(name, "npu", 3u) != 0 || name[3] == '\0') {
        return false;
    }
    for (i = 3u; name[i] != '\0'; ++i) {
        if (!isdigit((unsigned char)name[i])) {
            return false;
        }
    }
    return true;
}

static bool diag_normalize_bdf(const char *s, size_t len, char *out, size_t cap)
{
    size_t i;

    if (s == NULL || out == NULL || cap < 13u) {
        return false;
    }
    if (len == 7u &&
        isxdigit((unsigned char)s[0]) && isxdigit((unsigned char)s[1]) &&
        s[2] == ':' &&
        isxdigit((unsigned char)s[3]) && isxdigit((unsigned char)s[4]) &&
        s[5] == '.' && s[6] >= '0' && s[6] <= '7') {
        snprintf(out, cap, "0000:%c%c:%c%c.%c",
                 (char)tolower((unsigned char)s[0]), (char)tolower((unsigned char)s[1]),
                 (char)tolower((unsigned char)s[3]), (char)tolower((unsigned char)s[4]),
                 s[6]);
        return true;
    }
    if (len == 12u &&
        isxdigit((unsigned char)s[0]) && isxdigit((unsigned char)s[1]) &&
        isxdigit((unsigned char)s[2]) && isxdigit((unsigned char)s[3]) &&
        s[4] == ':' &&
        isxdigit((unsigned char)s[5]) && isxdigit((unsigned char)s[6]) &&
        s[7] == ':' &&
        isxdigit((unsigned char)s[8]) && isxdigit((unsigned char)s[9]) &&
        s[10] == '.' && s[11] >= '0' && s[11] <= '7') {
        for (i = 0u; i < 12u; ++i) {
            out[i] = (char)tolower((unsigned char)s[i]);
        }
        out[12] = '\0';
        return true;
    }
    return false;
}

static bool diag_sysfs_node_exists(const char *node_name)
{
    char path[320];
    struct stat st;
    int sn;

    if (node_name == NULL || node_name[0] == '\0') {
        return false;
    }
    sn = snprintf(path, sizeof(path), "%s/%s", DIAG_SYS_CLASS_NPU_DIR, node_name);
    if (sn < 0 || (size_t)sn >= sizeof(path)) {
        return false;
    }
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static bool diag_resolve_bdf_to_node_name(const char *norm_bdf, char *node_out, size_t cap)
{
    DIR *d = opendir(DIAG_SYS_CLASS_NPU_DIR);
    struct dirent *ent;
    size_t bdf_len;
    char matched[256];
    bool found = false;

    if (d == NULL || norm_bdf == NULL || node_out == NULL || cap == 0u) {
        if (d != NULL) {
            closedir(d);
        }
        return false;
    }
    bdf_len = strlen(norm_bdf);
    matched[0] = '\0';

    while ((ent = readdir(d)) != NULL) {
        char link_path[512];
        char *resolved;
        size_t rlen;
        size_t nlen;
        int sn;

        if (!diag_is_npu_class_entry(ent->d_name)) {
            continue;
        }
        nlen = strlen(ent->d_name);
        if (nlen >= sizeof(matched)) {
            continue;
        }
        sn = snprintf(link_path, sizeof(link_path), "%s/%s/device",
                      DIAG_SYS_CLASS_NPU_DIR, ent->d_name);
        if (sn < 0 || (size_t)sn >= sizeof(link_path)) {
            continue;
        }
        resolved = realpath(link_path, NULL);
        if (resolved == NULL) {
            continue;
        }
        rlen = strlen(resolved);
        if (rlen > bdf_len &&
            resolved[rlen - bdf_len - 1u] == '/' &&
            strcmp(resolved + rlen - bdf_len, norm_bdf) == 0) {
            if (!found || strcmp(ent->d_name, matched) < 0) {
                memcpy(matched, ent->d_name, nlen + 1u);
                found = true;
            }
        }
        free(resolved);
    }
    closedir(d);

    if (!found) {
        return false;
    }
    return snprintf(node_out, cap, "%s", matched) < (int)cap;
}

static bool diag_resolve_npu_node_name(const char *uri, char *node_out, size_t cap)
{
    const char *p = NULL;
    const char *q = NULL;
    const char *query = NULL;
    size_t len = 0u;
    const char *bdf_q = NULL;
    size_t bdf_qlen = 0u;
    unsigned long idx = 0ul;

    if (uri == NULL || node_out == NULL || cap == 0u) {
        return false;
    }
    if (strncmp(uri, "npu://", 6u) == 0) {
        p = uri + 6u;
    } else {
        return false;
    }

    q = strchr(p, '?');
    len = (q != NULL) ? (size_t)(q - p) : strlen(p);
    query = (q != NULL) ? (q + 1) : NULL;

    /* Check `?bdf=...` query parameter if present. */
    if (query != NULL) {
        const char *cur = query;
        while (*cur != '\0') {
            const char *amp = strchr(cur, '&');
            size_t plen = (amp != NULL) ? (size_t)(amp - cur) : strlen(cur);
            const char *eq = (const char *)memchr(cur, '=', plen);
            if (eq != NULL && (size_t)(eq - cur) == 3u && strncmp(cur, "bdf", 3u) == 0) {
                bdf_q    = eq + 1;
                bdf_qlen = plen - 4u;
                break;
            }
            if (amp == NULL) {
                break;
            }
            cur = amp + 1;
        }
    }

    if (bdf_q != NULL && bdf_qlen > 0u) {
        char norm_bdf[32];
        return diag_normalize_bdf(bdf_q, bdf_qlen, norm_bdf, sizeof(norm_bdf)) &&
               diag_resolve_bdf_to_node_name(norm_bdf, node_out, cap);
    }

    if (len == 0u) {
        uint32_t i;
        if (diag_sysfs_node_exists("npu")) {
            return snprintf(node_out, cap, "npu") < (int)cap;
        }
        for (i = 0u; i < 16u; ++i) {
            char cand[16];
            snprintf(cand, sizeof(cand), "npu%u", i);
            if (diag_sysfs_node_exists(cand)) {
                return snprintf(node_out, cap, "%s", cand) < (int)cap;
            }
        }
        return false;
    }

    if (len >= 4u && strncasecmp(p, "bdf=", 4u) == 0) {
        char norm_bdf[32];
        return diag_normalize_bdf(p + 4u, len - 4u, norm_bdf, sizeof(norm_bdf)) &&
               diag_resolve_bdf_to_node_name(norm_bdf, node_out, cap);
    }

    if (memchr(p, ':', len) != NULL && memchr(p, '.', len) != NULL) {
        char norm_bdf[32];
        return diag_normalize_bdf(p, len, norm_bdf, sizeof(norm_bdf)) &&
               diag_resolve_bdf_to_node_name(norm_bdf, node_out, cap);
    }

    if (p[0] == '/') {
        const char *slash = NULL;
        size_t i;
        for (i = 0u; i < len; ++i) {
            if (p[i] == '/') {
                slash = p + i;
            }
        }
        if (slash != NULL) {
            len -= (size_t)((slash + 1) - p);
            p    = slash + 1;
        }
    }

    if (len == 3u && strncmp(p, "npu", 3u) == 0) {
        const char *chosen = diag_sysfs_node_exists("npu") ? "npu"
                           : (diag_sysfs_node_exists("npu0") ? "npu0" : "npu");
        return snprintf(node_out, cap, "%s", chosen) < (int)cap;
    }

    if (len > 3u && strncmp(p, "npu", 3u) == 0) {
        p   += 3u;
        len -= 3u;
    }

    {
        char num_buf[32];
        char *endp = NULL;
        size_t i;
        if (len == 0u || len >= sizeof(num_buf)) {
            return false;
        }
        for (i = 0u; i < len; ++i) {
            if (!isdigit((unsigned char)p[i])) {
                return false;
            }
        }
        memcpy(num_buf, p, len);
        num_buf[len] = '\0';
        errno = 0;
        idx = strtoul(num_buf, &endp, 10);
        if (errno != 0 || endp == num_buf || *endp != '\0' || idx >= 16ul) {
            return false;
        }
        if (idx == 0ul) {
            const char *chosen = diag_sysfs_node_exists("npu") ? "npu"
                               : (diag_sysfs_node_exists("npu0") ? "npu0" : "npu");
            return snprintf(node_out, cap, "%s", chosen) < (int)cap;
        }
        return snprintf(node_out, cap, "npu%lu", idx) < (int)cap;
    }
}

static void diag_probe_npu_sysfs(const char *node_name)
{
    static const char *const k_attrs[] = {
        "num_cores",
        "feature_mask",
        "tile_shape",
        "onchip_bytes",
        "mem_total_bytes",
        "mem_free_bytes",
        "submitted_jobs",
        "completed_jobs",
        "watchdog_resets"
    };
    char sysfs_root[320];
    DIR *d;
    size_t i;

    if (node_name == NULL || node_name[0] == '\0') {
        return;
    }
    if (snprintf(sysfs_root, sizeof(sysfs_root), "%s/%s",
                 DIAG_SYS_CLASS_NPU_DIR, node_name) >= (int)sizeof(sysfs_root)) {
        return;
    }
    d = opendir(sysfs_root);
    if (d == NULL) {
        return;
    }
    closedir(d);

    printf("[SYSFS] %s:", sysfs_root);
    for (i = 0u; i < sizeof(k_attrs) / sizeof(k_attrs[0]); ++i) {
        char path[384];
        char val[128];
        if (snprintf(path, sizeof(path), "%s/%s", sysfs_root, k_attrs[i]) < (int)sizeof(path) &&
            diag_read_sysfs_line(path, val, sizeof(val))) {
            printf(" %s=%s", k_attrs[i], val);
        }
    }
    printf("\n");
}

static void diag_print_debugfs_file(const char *tag, const char *path)
{
    FILE *fp = fopen(path, "r");
    char line[256];

    if (fp == NULL) {
        return;
    }
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
            line[--len] = '\0';
        }
        if (len > 0u) {
            printf("[DEBUGFS] %s: %s\n", tag, line);
        }
    }
    fclose(fp);
}

static void diag_probe_debugfs(const char *node_name, uint32_t num_cores)
{
    DIR *d;
    uint32_t c;
    uint32_t limit;
    char info_tag[80];
    char info_path[320];

    if (node_name == NULL || node_name[0] == '\0') {
        return;
    }
    d = opendir(DIAG_DEBUGFS_ROOT);
    if (d == NULL) {
        return;
    }
    closedir(d);

    snprintf(info_tag, sizeof(info_tag), "%s/info", node_name);
    if (snprintf(info_path, sizeof(info_path), "%s/%s/info",
                 DIAG_DEBUGFS_ROOT, node_name) < (int)sizeof(info_path)) {
        diag_print_debugfs_file(info_tag, info_path);
    }
    limit = (num_cores > 0u && num_cores <= LITENPU_MAX_CORES) ? num_cores : LITENPU_MAX_CORES;
    for (c = 0u; c < limit; ++c) {
        char tag[32];
        char path[320];
        (void)snprintf(tag, sizeof(tag), "core%u", c);
        if ((strcmp(node_name, "npu") == 0 || strcmp(node_name, "npu0") == 0) &&
            snprintf(path, sizeof(path), "%s/core%u", DIAG_DEBUGFS_ROOT, c) < (int)sizeof(path)) {
            diag_print_debugfs_file(tag, path);
        }
        if (snprintf(path, sizeof(path), "%s/%s/core%u",
                     DIAG_DEBUGFS_ROOT, node_name, c) < (int)sizeof(path)) {
            diag_print_debugfs_file(tag, path);
        }
    }
}

static void diag_probe_xadc(void)
{
    static const char *const k_iio_root = "/sys/bus/iio/devices";
    DIR *d = opendir(k_iio_root);
    struct dirent *ent;
    bool found = false;

    if (d == NULL) {
        printf("[XADC] sysfs IIO directory unavailable (%s)\n", k_iio_root);
        return;
    }

    while ((ent = readdir(d)) != NULL) {
        char path[512];
        char name_buf[64];
        double raw = 0.0;
        double offset = 0.0;
        double scale = 0.0;
        double temp_c = 0.0;
        bool has_temp = false;
        bool has_offset;
        bool has_scale;

        if (strncmp(ent->d_name, "iio:device", 10) != 0) {
            continue;
        }
        if (snprintf(path, sizeof(path), "%s/%s/in_temp0_raw", k_iio_root, ent->d_name) >= (int)sizeof(path)) {
            continue;
        }
        if (!diag_read_sysfs_f64(path, &raw)) {
            continue;
        }

        found = true;
        name_buf[0] = '\0';
        if (snprintf(path, sizeof(path), "%s/%s/name", k_iio_root, ent->d_name) < (int)sizeof(path)) {
            (void)diag_read_sysfs_line(path, name_buf, sizeof(name_buf));
        }

        has_offset = (snprintf(path, sizeof(path), "%s/%s/in_temp0_offset", k_iio_root, ent->d_name) < (int)sizeof(path)) &&
                     diag_read_sysfs_f64(path, &offset);
        has_scale  = (snprintf(path, sizeof(path), "%s/%s/in_temp0_scale", k_iio_root, ent->d_name) < (int)sizeof(path)) &&
                     diag_read_sysfs_f64(path, &scale);

        /* No board/ADC-specific guessing: convert only with kernel-provided IIO scale (+ optional offset). */
        if (has_offset && has_scale) {
            temp_c   = ((raw + offset) * scale) / 1000.0;
            has_temp = true;
        } else if (has_scale) {
            temp_c   = (raw * scale) / 1000.0;
            has_temp = true;
        }

        if (has_temp) {
            printf("[XADC] dev=%s(%s) die_temp=%.2f C (raw=%.0f)\n",
                   ent->d_name,
                   (name_buf[0] != '\0') ? name_buf : "iio",
                   temp_c,
                   raw);
        } else {
            printf("[XADC] dev=%s(%s) die_temp=n/a (raw=%.0f, no IIO scale/offset)\n",
                   ent->d_name,
                   (name_buf[0] != '\0') ? name_buf : "iio",
                   raw);
        }

        /* Print any available voltage rails (`in_voltage*_raw`). */
        {
            char dev_dir[320];
            DIR *vd;
            struct dirent *vent;
            if (snprintf(dev_dir, sizeof(dev_dir), "%s/%s", k_iio_root, ent->d_name) < (int)sizeof(dev_dir) &&
                (vd = opendir(dev_dir)) != NULL) {
                while ((vent = readdir(vd)) != NULL) {
                    size_t nlen = strlen(vent->d_name);
                    if (strncmp(vent->d_name, "in_voltage", 10) == 0 &&
                        nlen > 4u &&
                        strcmp(vent->d_name + (nlen - 4u), "_raw") == 0) {
                        char base_name[128];
                        char vpath[512];
                        char spath[512];
                        double vraw = 0.0;
                        double vscale = 0.0;
                        size_t blen = nlen - 4u;
                        if (blen >= sizeof(base_name)) {
                            continue;
                        }
                        memcpy(base_name, vent->d_name, blen);
                        base_name[blen] = '\0';
                        if (snprintf(vpath, sizeof(vpath), "%s/%s", dev_dir, vent->d_name) < (int)sizeof(vpath) &&
                            diag_read_sysfs_f64(vpath, &vraw)) {
                            if (snprintf(spath, sizeof(spath), "%s/%s_scale", dev_dir, base_name) < (int)sizeof(spath) &&
                                diag_read_sysfs_f64(spath, &vscale)) {
                                printf("[XADC]   %s = %.4f V (raw=%.0f scale=%.4f)\n",
                                       base_name, (vraw * vscale) / 1000.0, vraw, vscale);
                            } else {
                                printf("[XADC]   %s raw=%.0f\n", base_name, vraw);
                            }
                        }
                    }
                }
                closedir(vd);
            }
        }
    }

    closedir(d);
    if (!found) {
        printf("[XADC] not detected (no %s/iio:device*/in_temp0_raw)\n", k_iio_root);
    }
}

/* 64-Bit Buffer Object Allocation & Sync Round-Trip Test --------------------------------------- */

static int diag_run_memtest(
    litenpu_device_t            *dev,
    const litenpu_device_info_t *info,
    uint64_t                     memtest_kb)
{
    uint64_t size_bytes;
    uint64_t bo_bytes;
    litenpu_bo_t *bo = NULL;
    uint8_t *host = NULL;
    uint64_t i;
    int rc;

    if (memtest_kb == 0ULL) {
        printf("[MEMTEST] skipped (--memtest-kb 0)\n");
        return LITENPU_OK;
    }

    if (memtest_kb > ((uint64_t)SIZE_MAX / 1024ULL)) {
        fprintf(stderr, "[MEMTEST] FAIL: --memtest-kb %" PRIu64 " overflows size_t\n", memtest_kb);
        return LITENPU_ERR_INVALID_ARG;
    }

    size_bytes = memtest_kb * 1024ULL;
    rc = litenpu_bo_alloc(dev, LITENPU_BO_SCRATCH, size_bytes, &bo);
    if (rc != LITENPU_OK || bo == NULL) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_alloc(%" PRIu64 " B) rc=%d (%s)\n",
                size_bytes, rc, litenpu_strerror(rc));
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_NO_MEM;
    }

    host     = (uint8_t *)litenpu_bo_host_ptr(bo);
    bo_bytes = litenpu_bo_size(bo);
    if (host == NULL || bo_bytes < size_bytes) {
        fprintf(stderr,
                "[MEMTEST] FAIL: invalid BO (host=%p size=%" PRIu64 " need=%" PRIu64 ")\n",
                (void *)host, bo_bytes, size_bytes);
        (void)litenpu_bo_free(dev, bo);
        return LITENPU_ERR_IO;
    }

    for (i = 0ULL; i < size_bytes; ++i) {
        host[i] = (uint8_t)(((i * 131ULL) ^ (i >> 8) ^ 0xA5ULL) & 0xFFULL);
    }

    rc = litenpu_bo_sync(dev, bo, LITENPU_SYNC_TO_DEV);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_sync(TO_DEV) rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        (void)litenpu_bo_free(dev, bo);
        return rc;
    }

    /* On discrete VRAM, poison host staging buffer before C2H DMA to prove real round-trip. */
    if (info->mem_is_device_local != 0u) {
        memset(host, 0x5A, (size_t)size_bytes);
    }

    rc = litenpu_bo_sync(dev, bo, LITENPU_SYNC_FROM_DEV);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_sync(FROM_DEV) rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        (void)litenpu_bo_free(dev, bo);
        return rc;
    }

    for (i = 0ULL; i < size_bytes; ++i) {
        uint8_t exp = (uint8_t)(((i * 131ULL) ^ (i >> 8) ^ 0xA5ULL) & 0xFFULL);
        if (host[i] != exp) {
            fprintf(stderr,
                    "[MEMTEST] FAIL: mismatch at offset=0x%" PRIx64 " got=0x%02X exp=0x%02X\n",
                    i, (unsigned)host[i], (unsigned)exp);
            (void)litenpu_bo_free(dev, bo);
            return LITENPU_ERR_IO;
        }
    }

    rc = litenpu_bo_free(dev, bo);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[MEMTEST] FAIL: litenpu_bo_free rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        return rc;
    }

    printf("[MEMTEST] PASS: %" PRIu64 " KiB (%" PRIu64 " B) host=%p\n",
           memtest_kb, size_bytes, (void *)host);
    return LITENPU_OK;
}

/* Multi-Card Enumeration (`--list`) -------------------------------------------------------------- */

typedef struct {
    char dev_path[280];
    char sys_name[256];
} diag_card_cand_t;

static bool diag_rdev_seen(const dev_t *seen, size_t count, dev_t rdev)
{
    size_t i;
    for (i = 0u; i < count; ++i) {
        if (seen[i] == rdev) {
            return true;
        }
    }
    return false;
}

static bool diag_try_add_card_cand(
    const char       *sys_name,
    diag_card_cand_t *cands,
    size_t           *cand_count,
    size_t            cand_cap,
    dev_t            *seen_rdevs,
    size_t           *seen_count,
    size_t            seen_cap)
{
    char dev_path[280];
    struct stat st;
    int sn;

    if (sys_name == NULL || *cand_count >= cand_cap) {
        return false;
    }
    sn = snprintf(dev_path, sizeof(dev_path), "/dev/%s", sys_name);
    if (sn < 0 || (size_t)sn >= sizeof(dev_path)) {
        return false;
    }
    if (stat(dev_path, &st) != 0 || !S_ISCHR(st.st_mode)) {
        return false;
    }
    if (diag_rdev_seen(seen_rdevs, *seen_count, st.st_rdev)) {
        return false;
    }
    if (*seen_count < seen_cap) {
        seen_rdevs[*seen_count] = st.st_rdev;
        *seen_count += 1u;
    }
    snprintf(cands[*cand_count].dev_path, sizeof(cands[*cand_count].dev_path), "%s", dev_path);
    snprintf(cands[*cand_count].sys_name, sizeof(cands[*cand_count].sys_name), "%s", sys_name);
    *cand_count += 1u;
    return true;
}

static void diag_resolve_sysfs_bdf(const char *sys_name, char *bdf_out, size_t cap)
{
    static const char *const k_class_root = "/sys/class/npu";
    const char *try_names[2] = { sys_name, NULL };
    size_t t;

    if (bdf_out == NULL || cap == 0u) {
        return;
    }
    snprintf(bdf_out, cap, "platform");

    if (strcmp(sys_name, "npu0") == 0) {
        try_names[1] = "npu";
    } else if (strcmp(sys_name, "npu") == 0) {
        try_names[1] = "npu0";
    }

    for (t = 0u; t < 2u && try_names[t] != NULL; ++t) {
        char dev_link[512];
        char sub_link[540];
        char *dev_real;
        char *sub_real;
        const char *base;
        bool is_pci = false;
        int sn;

        sn = snprintf(dev_link, sizeof(dev_link), "%s/%s/device", k_class_root, try_names[t]);
        if (sn < 0 || (size_t)sn >= sizeof(dev_link)) {
            continue;
        }
        dev_real = realpath(dev_link, NULL);
        if (dev_real == NULL) {
            continue;
        }
        base = strrchr(dev_real, '/');
        base = (base != NULL) ? (base + 1) : dev_real;

        sn = snprintf(sub_link, sizeof(sub_link), "%s/%s/device/subsystem", k_class_root, try_names[t]);
        if (sn > 0 && (size_t)sn < sizeof(sub_link)) {
            sub_real = realpath(sub_link, NULL);
            if (sub_real != NULL) {
                const char *sbase = strrchr(sub_real, '/');
                sbase = (sbase != NULL) ? (sbase + 1) : sub_real;
                if (strcmp(sbase, "pci") == 0) {
                    is_pci = true;
                }
                free(sub_real);
            }
        }
        if (!is_pci && strchr(base, ':') != NULL && strchr(base, '.') != NULL) {
            is_pci = true;
        }
        if (is_pci && base[0] != '\0') {
            snprintf(bdf_out, cap, "%s", base);
        }
        free(dev_real);
        return;
    }
}

static int diag_list_cards(bool enable_irqs)
{
    diag_card_cand_t cands[64];
    dev_t seen_rdevs[64];
    size_t cand_count = 0u;
    size_t seen_count = 0u;
    DIR *d;
    size_t k;
    litenpu_device_cfg_t cfg;
    uint32_t idx;

    (void)diag_try_add_card_cand(
        "npu", cands, &cand_count, 64u, seen_rdevs, &seen_count, 64u);
    for (idx = 0u; idx < 16u; ++idx) {
        char name[16];
        snprintf(name, sizeof(name), "npu%u", idx);
        (void)diag_try_add_card_cand(
            name, cands, &cand_count, 64u, seen_rdevs, &seen_count, 64u);
    }

    d = opendir("/sys/class/npu");
    if (d != NULL) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (ent->d_name[0] == '.') {
                continue;
            }
            (void)diag_try_add_card_cand(
                ent->d_name, cands, &cand_count, 64u, seen_rdevs, &seen_count, 64u);
        }
        closedir(d);
    }

    if (cand_count == 0u) {
        printf("[DIAG] No LiteNPU devices found.\n");
        return 0;
    }

    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = enable_irqs;

    for (k = 0u; k < cand_count; ++k) {
        char uri_buf[320];
        char bdf_buf[64];
        litenpu_device_t *dev = NULL;
        litenpu_device_info_t info;
        litenpu_hw_info_t hw_info;
        litenpu_device_stats_t stats;
        bool hw_clocks = false;
        int rc;

        diag_resolve_sysfs_bdf(cands[k].sys_name, bdf_buf, sizeof(bdf_buf));
        snprintf(uri_buf, sizeof(uri_buf), "npu://%s", cands[k].dev_path);
        rc = litenpu_open_uri(uri_buf, &cfg, &dev);
        if (rc != LITENPU_OK || dev == NULL) {
            printf("[DIAG] CARD dev=%s bdf=%s open_failed rc=%d (%s)\n",
                   cands[k].dev_path, bdf_buf, rc, litenpu_strerror(rc));
            continue;
        }

        memset(&info, 0, sizeof(info));
        memset(&stats, 0, sizeof(stats));
        if (litenpu_get_device_info(dev, &info) != LITENPU_OK) {
            printf("[DIAG] CARD dev=%s bdf=%s info_failed\n", cands[k].dev_path, bdf_buf);
            litenpu_close(dev);
            continue;
        }
        memset(&hw_info, 0, sizeof(hw_info));
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL &&
            hw_info.sys_clk_hz > 0ULL) {
            hw_clocks = true;
        }
        (void)litenpu_get_device_stats(dev, &stats);

        printf("[DIAG] CARD dev=%s bdf=%s name=%s cores=%u tile=%ux%ux%u"
               " feat=0x%08X mem_total=%" PRIu64 " mem_free=%" PRIu64 " completed=%" PRIu64,
               cands[k].dev_path,
               bdf_buf,
               (info.name[0] != '\0') ? info.name : "litenpu",
               info.num_cores,
               info.tile_m,
               info.tile_n,
               info.tile_k,
               info.feature_mask,
               info.mem_total_bytes,
               info.mem_free_bytes,
               stats.completed_jobs);
        if (hw_clocks) {
            printf(" npu_clk_hz=%" PRIu64 " sys_clk_hz=%" PRIu64,
                   hw_info.npu_clk_hz,
                   hw_info.sys_clk_hz);
        }
        printf("\n");
        litenpu_close(dev);
    }

    return 0;
}

/* Main Entrypoint ------------------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    static const char *const k_probe_uris[] = { "npu://", "baremetal://", "mock://" };
    const char *uri = NULL;
    const char *opened_uri = NULL;
    uint64_t memtest_kb = 64ULL;
    bool enable_irqs = true;
    bool list_only = false;
    int i;
    int rc;
    litenpu_device_cfg_t cfg;
    litenpu_device_t *dev = NULL;
    litenpu_device_info_t info;
    litenpu_hw_info_t hw_info;
    litenpu_device_stats_t stats;
    bool hw_clocks = false;
    uint32_t c;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            diag_print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--list") == 0) {
            list_only = true;
            continue;
        }
        if (strcmp(argv[i], "--no-irq") == 0) {
            enable_irqs = false;
            continue;
        }
        if (strcmp(argv[i], "--uri") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --uri requires an argument.\n");
                return 1;
            }
            uri = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "--uri=", 6) == 0) {
            uri = argv[i] + 6;
            continue;
        }
        if (strcmp(argv[i], "--memtest-kb") == 0) {
            if (i + 1 >= argc || !diag_parse_u64(argv[i + 1], &memtest_kb)) {
                fprintf(stderr, "Error: --memtest-kb requires a valid integer argument.\n");
                return 1;
            }
            ++i;
            continue;
        }
        if (strncmp(argv[i], "--memtest-kb=", 13) == 0) {
            if (!diag_parse_u64(argv[i] + 13, &memtest_kb)) {
                fprintf(stderr, "Error: invalid --memtest-kb value.\n");
                return 1;
            }
            continue;
        }
        fprintf(stderr, "Error: unknown option '%s'. Use --help for usage.\n", argv[i]);
        return 1;
    }

    if (list_only) {
        return diag_list_cards(enable_irqs);
    }

    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = enable_irqs;

    if (uri != NULL) {
        rc = litenpu_open_uri(uri, &cfg, &dev);
        if (rc != LITENPU_OK || dev == NULL) {
            fprintf(stderr, "[DIAG] FAIL: litenpu_open_uri(\"%s\") rc=%d (%s)\n",
                    uri, rc, litenpu_strerror(rc));
            return 1;
        }
        opened_uri = uri;
    } else {
        size_t p;
        for (p = 0u; p < sizeof(k_probe_uris) / sizeof(k_probe_uris[0]); ++p) {
            rc = litenpu_open_uri(k_probe_uris[p], &cfg, &dev);
            if (rc == LITENPU_OK && dev != NULL) {
                opened_uri = k_probe_uris[p];
                break;
            }
        }
        if (dev == NULL) {
            fprintf(stderr, "[DIAG] FAIL: auto-probe failed for npu://, baremetal://, mock://\n");
            return 1;
        }
    }

    memset(&info, 0, sizeof(info));
    rc = litenpu_get_device_info(dev, &info);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "[DIAG] FAIL: litenpu_get_device_info() rc=%d (%s)\n",
                rc, litenpu_strerror(rc));
        litenpu_close(dev);
        return 1;
    }

    {
        uint64_t int8_macs = (uint64_t)info.simd_k * (uint64_t)info.lanes_n;
        uint64_t int8_ops  = 2ULL * int8_macs;
        uint64_t w4a8_macs = ((info.feature_mask & LITENPU_FEAT_LOWBIT) != 0u) ? (2ULL * int8_macs) : 0ULL;

        memset(&hw_info, 0, sizeof(hw_info));
        if (litenpu_get_hw_info(dev, &hw_info) == LITENPU_OK &&
            (hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
            hw_info.npu_clk_hz > 0ULL &&
            hw_info.sys_clk_hz > 0ULL) {
            hw_clocks = true;
        }

        printf("[DIAG] DEVICE: uri=%s name=%s irq=%s cores=%u abi=v%u drv=0x%08X",
               opened_uri,
               info.name[0] != '\0' ? info.name : "litenpu",
               enable_irqs ? "enabled" : "disabled",
               info.num_cores,
               info.abi_version,
               info.drv_version);
        if (hw_clocks) {
            printf(" npu_clk_hz=%" PRIu64 " sys_clk_hz=%" PRIu64,
                   hw_info.npu_clk_hz,
                   hw_info.sys_clk_hz);
        }
        printf("\n");
        printf("[DIAG] MEMORY: type=%s address_bits=%u mem_total_bytes=%" PRIu64
               " (%" PRIu64 " MiB) mem_free_bytes=%" PRIu64 "\n",
               (info.mem_is_device_local != 0u) ? "device-local-vram" : "shared-dram(zero-copy)",
               (unsigned)info.address_bits,
               info.mem_total_bytes,
               info.mem_total_bytes >> 20,
               info.mem_free_bytes);
        printf("[DIAG] DATAPATH: cores=%u tile=%ux%ux%u pe=%ux%u int8_macs/cyc=%" PRIu64
               " int8_ops/cyc=%" PRIu64 " w4a8_macs/cyc=%" PRIu64
               " dma_bytes=%u (%ub) onchip_total_bytes=%" PRIu64 " (%" PRIu64 " KiB)\n",
               info.num_cores,
               info.tile_m,
               info.tile_n,
               info.tile_k,
               info.simd_k,
               info.lanes_n,
               int8_macs,
               int8_ops,
               w4a8_macs,
               info.dma_bytes,
               info.dma_bytes * 8u,
               info.onchip_total_bytes,
               info.onchip_total_bytes >> 10);
        printf("[DIAG] FEATURES: all=");
        diag_print_features(info.feature_mask);
        printf(" any=");
        diag_print_features(info.feature_mask_any);
        printf(" | DTYPES: ");
        diag_print_dtypes(info.dtype_mask);
        printf("\n");
    }

    memset(&stats, 0, sizeof(stats));
    if (litenpu_get_device_stats(dev, &stats) == LITENPU_OK) {
        printf("[DIAG] STATS: cores=%u active=%u peak_qdepth=%u submitted=%" PRIu64
               " completed=%" PRIu64 " failed=%" PRIu64 " watchdog_resets=%u"
               " hw_cycles=%" PRIu64 " stall_cycles=%" PRIu64 "\n",
               stats.num_cores,
               stats.active_jobs,
               stats.peak_qdepth,
               stats.submitted_jobs,
               stats.completed_jobs,
               stats.failed_jobs,
               stats.watchdog_resets,
               stats.total_hw_cycles,
               stats.total_stall_cycles);
        printf("[DIAG] PER_CORE: completed=[");
        for (c = 0u; c < stats.num_cores && c < LITENPU_MAX_CORES; ++c) {
            printf("%s%" PRIu64, (c > 0u) ? "," : "", stats.per_core_completed[c]);
        }
        printf("]\n");
    }

    {
        char node_name[64];
        if (diag_resolve_npu_node_name(opened_uri, node_name, sizeof(node_name))) {
            diag_probe_npu_sysfs(node_name);
            diag_probe_debugfs(node_name, info.num_cores);
        }
    }
    diag_probe_xadc();

    rc = diag_run_memtest(dev, &info, memtest_kb);
    litenpu_close(dev);
    return (rc == LITENPU_OK) ? 0 : 1;
}
