/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux PCIe Gen2/Gen3 Accelerator Backend (`pcie://`, `pcie_linux://`):
 *   - Opens PCIe BAR0 via `/dev/litenpu_pcieN` or sysfs `/sys/bus/pci/devices/<bdf>/resource0`
 *     (auto-scanning Xilinx vendor `0x10ee` by index).
 *   - Probes `LiteNPUCore` CSR banks (`0x0000`, `0x0800`, ...) via `CAPS0` ABI v3 validation.
 *   - Manages 64-bit device-local VRAM with a dynamic coalescing block allocator and host
 *     staging buffers (`posix_memalign`), syncing via VRAM BAR window, char-dev DMA, or
 *     64-bit `VRAMDMABridge` CSRs.
 *   - Waits for completion via eventfd/MSI or adaptive `nanosleep` polling + `CLOCK_MONOTONIC`.
 */

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "linux_bdf.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"

#ifndef PCIE_SYSFS_PCI_DEVICES_DIR
#define PCIE_SYSFS_PCI_DEVICES_DIR    "/sys/bus/pci/devices"
#endif
#define PCIE_XILINX_VENDOR_ID         0x10EEu
#define PCIE_DEFAULT_BAR0_BYTES       0x00100000u
#define PCIE_DEFAULT_CSR_STRIDE       0x00000800u
#define PCIE_DEFAULT_VRAM_BYTES       0x10000000ULL /* 256 MiB */

/* `VRAMDMABridge` relative CSR offsets (`soc/pcie_bridge.py`). */
#define PCIE_VDMA_H2C_BASE_LO         0x00u
#define PCIE_VDMA_H2C_BASE_HI         0x04u
#define PCIE_VDMA_H2C_LENGTH          0x08u
#define PCIE_VDMA_H2C_CTRL            0x0Cu
#define PCIE_VDMA_H2C_STATUS          0x10u
#define PCIE_VDMA_C2H_BASE_LO         0x14u
#define PCIE_VDMA_C2H_BASE_HI         0x18u
#define PCIE_VDMA_C2H_LENGTH          0x1Cu
#define PCIE_VDMA_C2H_CTRL            0x20u
#define PCIE_VDMA_C2H_STATUS          0x24u

#define PCIE_VDMA_CTRL_START          (1u << 0)
#define PCIE_VDMA_CTRL_ABORT          (1u << 1)
#define PCIE_VDMA_STATUS_BUSY         (1u << 0)
#define PCIE_VDMA_STATUS_DONE         (1u << 1)
#define PCIE_VDMA_STATUS_ERR          (1u << 2)

typedef struct {
    uint64_t offset;
    uint64_t size;
    uint8_t  used;
} pcie_vram_block_t;

typedef struct {
    pthread_mutex_t    lock;
    bool               lock_init;
    int                bar0_fd;
    bool               bar0_is_chardev;
    uint8_t           *bar0_map;
    size_t             bar0_size;
    int                vram_bar_fd;
    uint8_t           *vram_bar_map;
    size_t             vram_bar_size;
    int                event_fd;
    uint32_t           num_cores;
    uint32_t           core_offsets[LITENPU_MAX_CORES];
    bool               has_vram_dma;
    uint32_t           vram_dma_off;
    bool               has_host_dma_phys;
    uint64_t           host_dma_phys;
    uint64_t           vram_base;
    uint64_t           vram_bytes;
    pcie_vram_block_t *blocks;
    uint32_t           num_blocks;
    uint32_t           cap_blocks;
} pcie_ctx_t;

typedef struct {
    char     target[256];
    char     bar0_path[256];
    bool     has_bar0_path;
    char     vram_bar_path[256];
    bool     has_vram_bar_path;
    uint32_t cores_req;
    bool     has_cores_req;
    uint64_t vram_size;
    bool     has_vram_size;
    uint64_t vram_base;
    bool     has_vram_base;
    uint32_t csr_base;
    bool     has_csr_base;
    uint32_t csr_stride;
    uint32_t vram_dma_off;
    bool     has_vram_dma_off;
    uint64_t host_dma_phys;
    bool     has_host_dma_phys;
} pcie_uri_opts_t;

/* Helpers -------------------------------------------------------------------------------------- */

static uint64_t pcie_now_us_monotonic(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000ULL) + ((uint64_t)ts.tv_nsec / 1000ULL);
}

static bool pcie_parse_u64(const char *s, uint64_t *out)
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

static void pcie_parse_uri(const char *uri, pcie_uri_opts_t *opts)
{
    const char *sep;
    const char *q;

    memset(opts, 0, sizeof(*opts));
    opts->csr_stride = PCIE_DEFAULT_CSR_STRIDE;

    if (uri == NULL) {
        return;
    }
    sep = strstr(uri, "://");
    sep = (sep != NULL) ? (sep + 3) : uri;
    q   = strchr(sep, '?');

    {
        size_t tlen = (q != NULL) ? (size_t)(q - sep) : strlen(sep);
        if (tlen >= sizeof(opts->target)) {
            tlen = sizeof(opts->target) - 1u;
        }
        memcpy(opts->target, sep, tlen);
        opts->target[tlen] = '\0';
    }

    if (q != NULL) {
        char qbuf[768];
        char *saveptr = NULL;
        char *tok;
        snprintf(qbuf, sizeof(qbuf), "%s", q + 1);
        for (tok = strtok_r(qbuf, "&", &saveptr); tok != NULL; tok = strtok_r(NULL, "&", &saveptr)) {
            char *eq = strchr(tok, '=');
            uint64_t val = 0ULL;
            if (eq == NULL) {
                continue;
            }
            *eq = '\0';
            const char *k = tok;
            const char *v = eq + 1;
            if (strcmp(k, "bar0_path") == 0) {
                snprintf(opts->bar0_path, sizeof(opts->bar0_path), "%s", v);
                opts->has_bar0_path = (v[0] != '\0');
            } else if (strcmp(k, "vram_bar_path") == 0) {
                snprintf(opts->vram_bar_path, sizeof(opts->vram_bar_path), "%s", v);
                opts->has_vram_bar_path = (v[0] != '\0');
            } else if (strcmp(k, "cores") == 0 && pcie_parse_u64(v, &val)) {
                opts->cores_req     = (uint32_t)val;
                opts->has_cores_req = true;
            } else if (strcmp(k, "vram_size") == 0 && pcie_parse_u64(v, &val)) {
                opts->vram_size     = val;
                opts->has_vram_size = true;
            } else if (strcmp(k, "vram_base") == 0 && pcie_parse_u64(v, &val)) {
                opts->vram_base     = val;
                opts->has_vram_base = true;
            } else if (strcmp(k, "csr_base") == 0 && pcie_parse_u64(v, &val)) {
                opts->csr_base     = (uint32_t)val;
                opts->has_csr_base = true;
            } else if (strcmp(k, "csr_stride") == 0 && pcie_parse_u64(v, &val)) {
                if (val > 0ULL) {
                    opts->csr_stride = (uint32_t)val;
                }
            } else if (strcmp(k, "vram_dma_off") == 0 && pcie_parse_u64(v, &val)) {
                opts->vram_dma_off     = (uint32_t)val;
                opts->has_vram_dma_off = true;
            } else if (strcmp(k, "host_dma_phys") == 0 && pcie_parse_u64(v, &val)) {
                opts->host_dma_phys     = val;
                opts->has_host_dma_phys = true;
            }
        }
    }
}

static bool pcie_read_sysfs_u64(const char *path, uint64_t *val_out)
{
    int fd;
    ssize_t n;
    char buf[32];

    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[(size_t)n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return pcie_parse_u64(buf, val_out);
}

static int pcie_cmp_bdf_name(const void *a, const void *b)
{
    const char *sa = (const char *)a;
    const char *sb = (const char *)b;
    return strcmp(sa, sb);
}

static bool pcie_find_xilinx_sysfs_resource0(uint32_t target_idx, char *path_out, size_t cap)
{
    DIR *d = opendir(PCIE_SYSFS_PCI_DEVICES_DIR);
    struct dirent *ent;
    char (*bdfs)[64] = NULL;
    size_t count = 0u;
    size_t bdf_cap = 0u;
    bool ok = false;

    if (d == NULL || path_out == NULL || cap == 0u) {
        if (d != NULL) {
            closedir(d);
        }
        return false;
    }
    while ((ent = readdir(d)) != NULL) {
        char sys_path[512];
        uint64_t vendor = 0ULL;
        uint64_t pci_class = 0ULL;
        size_t nlen;
        int sn;

        if (ent->d_name[0] == '.') {
            continue;
        }
        nlen = strlen(ent->d_name);
        if (nlen == 0u || nlen >= 64u) {
            continue;
        }
        sn = snprintf(sys_path, sizeof(sys_path), "%s/%s/vendor", PCIE_SYSFS_PCI_DEVICES_DIR, ent->d_name);
        if (sn < 0 || (size_t)sn >= sizeof(sys_path) ||
            !pcie_read_sysfs_u64(sys_path, &vendor) ||
            vendor != (uint64_t)PCIE_XILINX_VENDOR_ID) {
            continue;
        }
        sn = snprintf(sys_path, sizeof(sys_path), "%s/%s/class", PCIE_SYSFS_PCI_DEVICES_DIR, ent->d_name);
        if (sn < 0 || (size_t)sn >= sizeof(sys_path) ||
            !pcie_read_sysfs_u64(sys_path, &pci_class) ||
            ((pci_class >> 16) & 0xFFULL) == 0x06ULL) {
            continue;
        }
        if (count >= bdf_cap) {
            size_t new_cap = (bdf_cap == 0u) ? 16u : (bdf_cap * 2u);
            char (*nb)[64] = (char (*)[64])realloc(bdfs, new_cap * sizeof(*bdfs));
            if (nb == NULL) {
                free(bdfs);
                closedir(d);
                return false;
            }
            bdfs = nb;
            bdf_cap = new_cap;
        }
        memcpy(bdfs[count], ent->d_name, nlen + 1u);
        count += 1u;
    }
    closedir(d);

    if (count > 0u && (size_t)target_idx < count) {
        int sn;
        qsort(bdfs, count, sizeof(bdfs[0]), pcie_cmp_bdf_name);
        sn = snprintf(path_out, cap, "%s/%s/resource0", PCIE_SYSFS_PCI_DEVICES_DIR, bdfs[target_idx]);
        ok = (sn > 0 && (size_t)sn < cap);
    }
    free(bdfs);
    return ok;
}

static bool pcie_bank_looks_like_litenpu(const volatile uint8_t *bank)
{
    uint32_t caps0 = *(volatile const uint32_t *)(bank + LITENPU_REG_CAPS0);
    uint32_t caps1 = *(volatile const uint32_t *)(bank + LITENPU_REG_CAPS1);
    uint8_t abi, simd_k, lanes_n, dma_b, tm, tn, tk;

    if (caps0 == 0xFFFFFFFFu || caps0 == 0u) {
        return false;
    }
    abi     = (uint8_t)((caps0 >> LITENPU_CAPS0_ABI_VERSION_SHIFT) & 0xFFu);
    simd_k  = (uint8_t)((caps0 >> LITENPU_CAPS0_SIMD_K_SHIFT)      & 0xFFu);
    lanes_n = (uint8_t)((caps0 >> LITENPU_CAPS0_LANES_N_SHIFT)     & 0xFFu);
    dma_b   = (uint8_t)((caps0 >> LITENPU_CAPS0_DMA_BYTES_SHIFT)   & 0xFFu);
    tm      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_M_SHIFT)      & 0xFFu);
    tn      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_N_SHIFT)      & 0xFFu);
    tk      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_K_SHIFT)      & 0xFFu);

    if (abi != (uint8_t)LITENPU_ABI_VERSION) {
        return false;
    }
    if (simd_k == 0u || lanes_n == 0u || dma_b < 4u || dma_b > 64u ||
        (dma_b & (dma_b - 1u)) != 0u || tm == 0u || tn == 0u || tk == 0u) {
        return false;
    }
    return true;
}

static int pcie_pwrite_all(int fd, const void *buf, size_t count, off_t offset)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < count) {
        ssize_t n = pwrite(fd, p + done, count - done, offset + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return LITENPU_ERR_IO;
        }
        if (n == 0) {
            return LITENPU_ERR_IO;
        }
        done += (size_t)n;
    }
    return LITENPU_OK;
}

static int pcie_pread_all(int fd, void *buf, size_t count, off_t offset)
{
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < count) {
        ssize_t n = pread(fd, p + done, count - done, offset + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return LITENPU_ERR_IO;
        }
        if (n == 0) {
            return LITENPU_ERR_IO;
        }
        done += (size_t)n;
    }
    return LITENPU_OK;
}

/* Backend Operations --------------------------------------------------------------------------- */

static void pcie_close(void *bctx);

static int pcie_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    pcie_uri_opts_t opts;
    pcie_ctx_t *ctx;
    char resolved_bar0[320];
    struct stat st;
    uint32_t max_cores;
    uint32_t c;

    (void)backend_cfg;
    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bctx_out = NULL;

    pcie_parse_uri(uri, &opts);
    max_cores = opts.has_cores_req ? opts.cores_req : LITENPU_MAX_CORES;
    if (max_cores == 0u || max_cores > LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    ctx = (pcie_ctx_t *)calloc(1u, sizeof(*ctx));
    if (ctx == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    ctx->bar0_fd     = -1;
    ctx->vram_bar_fd = -1;
    ctx->event_fd    = -1;
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) {
        free(ctx);
        return LITENPU_ERR_BACKEND;
    }
    ctx->lock_init = true;

    resolved_bar0[0] = '\0';
    if (opts.has_bar0_path) {
        snprintf(resolved_bar0, sizeof(resolved_bar0), "%s", opts.bar0_path);
    } else if (opts.target[0] == '/') {
        snprintf(resolved_bar0, sizeof(resolved_bar0), "%s", opts.target);
    } else if (strchr(opts.target, ':') != NULL || strchr(opts.target, '.') != NULL) {
        char norm_bdf[32];
        int sn;
        if (!litenpu_linux_normalize_bdf(opts.target, strlen(opts.target), norm_bdf, sizeof(norm_bdf))) {
            pcie_close(ctx);
            return LITENPU_ERR_INVALID_ARG;
        }
        sn = snprintf(resolved_bar0, sizeof(resolved_bar0),
                      "%s/%s/resource0", PCIE_SYSFS_PCI_DEVICES_DIR, norm_bdf);
        if (sn < 0 || (size_t)sn >= sizeof(resolved_bar0)) {
            pcie_close(ctx);
            return LITENPU_ERR_INVALID_ARG;
        }
    } else {
        uint64_t idx = 0ULL;
        if (opts.target[0] != '\0' && !pcie_parse_u64(opts.target, &idx)) {
            pcie_close(ctx);
            return LITENPU_ERR_INVALID_ARG;
        }
        snprintf(resolved_bar0, sizeof(resolved_bar0), "/dev/litenpu_pcie%llu", (unsigned long long)idx);
        if (access(resolved_bar0, R_OK | W_OK) != 0) {
            snprintf(resolved_bar0, sizeof(resolved_bar0), "/dev/litepcie%llu", (unsigned long long)idx);
            if (access(resolved_bar0, R_OK | W_OK) != 0) {
                if (!pcie_find_xilinx_sysfs_resource0((uint32_t)idx, resolved_bar0, sizeof(resolved_bar0))) {
                    pcie_close(ctx);
                    return LITENPU_ERR_NOT_FOUND;
                }
            }
        }
    }

    ctx->bar0_fd = open(resolved_bar0, O_RDWR | O_CLOEXEC);
    if (ctx->bar0_fd < 0) {
        int err = errno;
        pcie_close(ctx);
        if (err == ENOENT || err == ENXIO || err == ENODEV) {
            return LITENPU_ERR_NOT_FOUND;
        }
        return LITENPU_ERR_IO;
    }

    ctx->bar0_size = PCIE_DEFAULT_BAR0_BYTES;
    if (fstat(ctx->bar0_fd, &st) == 0) {
        ctx->bar0_is_chardev = S_ISCHR(st.st_mode);
        if (st.st_size > 0) {
            ctx->bar0_size = (size_t)st.st_size;
        }
    }

    {
        void *m = mmap(NULL, ctx->bar0_size, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->bar0_fd, 0);
        if (m == MAP_FAILED) {
            pcie_close(ctx);
            return LITENPU_ERR_IO;
        }
        ctx->bar0_map = (uint8_t *)m;
    }

    /* Probe `LiteNPUCore` CSR banks in BAR0 (`0x0000`, `0x0800`, ...). */
    if (opts.has_csr_base) {
        for (c = 0u; c < max_cores; ++c) {
            uint32_t off = opts.csr_base + (c * opts.csr_stride);
            if ((size_t)off + LITENPU_REG_BANK_BYTES > ctx->bar0_size) {
                break;
            }
            if (!pcie_bank_looks_like_litenpu(ctx->bar0_map + off)) {
                break;
            }
            ctx->core_offsets[ctx->num_cores++] = off;
        }
    } else {
        /* LiteX PCIe CSR window (BAR0 CSR map) spans 64 KiB (`0x0000..0xFFFF`); never scan beyond it. */
        uint32_t scan_limit = (ctx->bar0_size > 0x10000u) ? 0x10000u : (uint32_t)ctx->bar0_size;
        uint32_t off;
        if (ctx->bar0_size >= 8u) {
            uint32_t probe0 = *(volatile const uint32_t *)(ctx->bar0_map + 0x0000u);
            uint32_t probe1 = *(volatile const uint32_t *)(ctx->bar0_map + 0x0004u);
            if (probe0 == 0xFFFFFFFFu && probe1 == 0xFFFFFFFFu) {
                pcie_close(ctx);
                return LITENPU_ERR_IO;
            }
        }
        for (off = 0u;
             (off + LITENPU_REG_BANK_BYTES) <= scan_limit && ctx->num_cores < max_cores;
             off += opts.csr_stride) {
            if (pcie_bank_looks_like_litenpu(ctx->bar0_map + off)) {
                ctx->core_offsets[ctx->num_cores++] = off;
            }
        }
    }

    if (ctx->num_cores == 0u) {
        pcie_close(ctx);
        return LITENPU_ERR_NOT_FOUND;
    }

    /* Optional VRAM BAR window / file-backed VRAM mapping (`vram_bar_path`). */
    if (opts.has_vram_bar_path) {
        struct stat vst;
        ctx->vram_bar_fd = open(opts.vram_bar_path, O_RDWR | O_CLOEXEC);
        if (ctx->vram_bar_fd < 0) {
            pcie_close(ctx);
            return LITENPU_ERR_IO;
        }
        if (fstat(ctx->vram_bar_fd, &vst) == 0 && vst.st_size > 0) {
            ctx->vram_bar_size = (size_t)vst.st_size;
            void *vm = mmap(NULL, ctx->vram_bar_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                            ctx->vram_bar_fd, 0);
            if (vm == MAP_FAILED) {
                pcie_close(ctx);
                return LITENPU_ERR_IO;
            }
            ctx->vram_bar_map = (uint8_t *)vm;
        }
    }

    if (opts.has_vram_dma_off) {
        ctx->has_vram_dma = true;
        ctx->vram_dma_off = opts.vram_dma_off;
    }
    if (opts.has_host_dma_phys) {
        ctx->has_host_dma_phys = true;
        ctx->host_dma_phys     = opts.host_dma_phys;
    }

    /* Determine device-local VRAM capacity and allocatable window. */
    {
        uint32_t off0 = ctx->core_offsets[0];
        uint32_t vlo  = *(volatile const uint32_t *)(ctx->bar0_map + off0 + LITENPU_REG_VRAM_BYTES_LO);
        uint32_t vhi  = *(volatile const uint32_t *)(ctx->bar0_map + off0 + LITENPU_REG_VRAM_BYTES_HI);
        uint64_t hw_vram = (((uint64_t)vhi) << 32) | (uint64_t)vlo;

        ctx->vram_bytes = opts.has_vram_size
            ? opts.vram_size
            : ((hw_vram != 0ULL) ? hw_vram : PCIE_DEFAULT_VRAM_BYTES);
        if (ctx->vram_bar_size > 0u && !opts.has_vram_size && (uint64_t)ctx->vram_bar_size < ctx->vram_bytes) {
            ctx->vram_bytes = (uint64_t)ctx->vram_bar_size;
        }

        if (opts.has_vram_base) {
            ctx->vram_base = opts.vram_base;
        } else if (ctx->vram_bar_map == NULL && ctx->vram_bytes > 0x00400000ULL) {
            ctx->vram_base = 0x00100000ULL;
        } else {
            ctx->vram_base = 0ULL;
        }
        if (ctx->vram_base >= ctx->vram_bytes) {
            pcie_close(ctx);
            return LITENPU_ERR_NO_MEM;
        }
    }

    ctx->cap_blocks = 256u;
    ctx->blocks     = (pcie_vram_block_t *)calloc(ctx->cap_blocks, sizeof(pcie_vram_block_t));
    if (ctx->blocks == NULL) {
        pcie_close(ctx);
        return LITENPU_ERR_NO_MEM;
    }
    ctx->num_blocks       = 1u;
    ctx->blocks[0].offset = ctx->vram_base;
    ctx->blocks[0].size   = ctx->vram_bytes - ctx->vram_base;
    ctx->blocks[0].used   = 0u;

    *bctx_out = ctx;
    return LITENPU_OK;
}

static void pcie_close(void *bctx)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    if (ctx == NULL) {
        return;
    }
    if (ctx->vram_bar_map != NULL && ctx->vram_bar_size > 0u) {
        munmap(ctx->vram_bar_map, ctx->vram_bar_size);
    }
    if (ctx->vram_bar_fd >= 0) {
        close(ctx->vram_bar_fd);
    }
    if (ctx->event_fd >= 0) {
        close(ctx->event_fd);
    }
    if (ctx->bar0_map != NULL && ctx->bar0_size > 0u) {
        munmap(ctx->bar0_map, ctx->bar0_size);
    }
    if (ctx->bar0_fd >= 0) {
        close(ctx->bar0_fd);
    }
    free(ctx->blocks);
    if (ctx->lock_init) {
        pthread_mutex_destroy(&ctx->lock);
    }
    free(ctx);
}

static uint32_t pcie_get_num_cores(void *bctx)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    return (ctx != NULL) ? ctx->num_cores : 0u;
}

static uint32_t pcie_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    uint32_t off;
    if (ctx == NULL || core_id >= ctx->num_cores || ctx->bar0_map == NULL) {
        return 0u;
    }
    off = ctx->core_offsets[core_id] + reg_offset;
    if ((size_t)off + 4u > ctx->bar0_size) {
        return 0u;
    }
    return *(volatile const uint32_t *)(ctx->bar0_map + off);
}

static void pcie_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    uint32_t off;
    if (ctx == NULL || core_id >= ctx->num_cores || ctx->bar0_map == NULL) {
        return;
    }
    off = ctx->core_offsets[core_id] + reg_offset;
    if ((size_t)off + 4u > ctx->bar0_size) {
        return;
    }
    *(volatile uint32_t *)(ctx->bar0_map + off) = val;
}

static int pcie_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= ctx->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_decode_core_caps_csrs(
        core_id,
        pcie_reg_read32(bctx, core_id, LITENPU_REG_CAPS0),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_CAPS1),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_DTYPE_MASK),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_FEATURE_MASK),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_TOPOLOGY_INFO),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_CMDQ_STATUS),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_LO),
        pcie_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_HI),
        0ULL,
        out
    );
    out->mem_is_device_local = 1u;
    if (out->vram_bytes == 0ULL) {
        out->vram_bytes = ctx->vram_bytes;
    }
    return LITENPU_OK;
}

static int pcie_insert_block(pcie_ctx_t *ctx, uint32_t idx, uint64_t off, uint64_t sz, uint8_t used)
{
    uint32_t k;
    if (ctx->num_blocks >= ctx->cap_blocks) {
        uint32_t new_cap = ctx->cap_blocks * 2u;
        pcie_vram_block_t *nb = (pcie_vram_block_t *)realloc(ctx->blocks, (size_t)new_cap * sizeof(*nb));
        if (nb == NULL) {
            return LITENPU_ERR_NO_MEM;
        }
        ctx->blocks     = nb;
        ctx->cap_blocks = new_cap;
    }
    for (k = ctx->num_blocks; k > idx; --k) {
        ctx->blocks[k] = ctx->blocks[k - 1u];
    }
    ctx->blocks[idx].offset = off;
    ctx->blocks[idx].size   = sz;
    ctx->blocks[idx].used   = used;
    ctx->num_blocks += 1u;
    return LITENPU_OK;
}

static int pcie_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    uint64_t eff_align = (align < (uint64_t)LITENPU_ALIGN_BYTES) ? (uint64_t)LITENPU_ALIGN_BYTES : align;
    uint64_t req_size;
    void *host_buf = NULL;
    uint32_t i;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size == 0ULL || size > (ctx->vram_bytes - ctx->vram_base)) {
        return LITENPU_ERR_NO_MEM;
    }
    if ((eff_align & (eff_align - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    req_size = LITENPU_PAD64(size);
    if (req_size < size || req_size > (uint64_t)SIZE_MAX) {
        return LITENPU_ERR_NO_MEM;
    }

    {
        size_t ha = (eff_align < sizeof(void *)) ? sizeof(void *) : (size_t)eff_align;
        if (posix_memalign(&host_buf, ha, (size_t)req_size) != 0) {
            return LITENPU_ERR_NO_MEM;
        }
        memset(host_buf, 0, (size_t)req_size);
    }

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->num_blocks; ++i) {
        uint64_t aligned_off;
        uint64_t pad;
        if (ctx->blocks[i].used != 0u) {
            continue;
        }
        aligned_off = LITENPU_ALIGN_UP64(ctx->blocks[i].offset, eff_align);
        pad         = aligned_off - ctx->blocks[i].offset;
        if (ctx->blocks[i].size < pad || (ctx->blocks[i].size - pad) < req_size) {
            continue;
        }
        if (pad > 0ULL) {
            int irc = pcie_insert_block(ctx, i, ctx->blocks[i].offset, pad, 0u);
            if (irc != LITENPU_OK) {
                pthread_mutex_unlock(&ctx->lock);
                free(host_buf);
                return irc;
            }
            i += 1u;
            ctx->blocks[i].offset += pad;
            ctx->blocks[i].size   -= pad;
        }
        if (ctx->blocks[i].size > req_size) {
            int irc = pcie_insert_block(
                ctx, i + 1u, ctx->blocks[i].offset + req_size, ctx->blocks[i].size - req_size, 0u);
            if (irc != LITENPU_OK) {
                pthread_mutex_unlock(&ctx->lock);
                free(host_buf);
                return irc;
            }
            ctx->blocks[i].size = req_size;
        }
        ctx->blocks[i].used = 1u;
        *dev_addr_out       = ctx->blocks[i].offset;
        *host_ptr_out       = host_buf;
        pthread_mutex_unlock(&ctx->lock);
        return LITENPU_OK;
    }
    pthread_mutex_unlock(&ctx->lock);
    free(host_buf);
    return LITENPU_ERR_NO_MEM;
}

static void pcie_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    uint32_t i;

    (void)size;
    free(host_ptr);
    if (ctx == NULL || dev_addr == LITENPU_DEV_ADDR_INVALID) {
        return;
    }

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->num_blocks; ++i) {
        if (ctx->blocks[i].offset == dev_addr && ctx->blocks[i].used != 0u) {
            ctx->blocks[i].used = 0u;
            if (i + 1u < ctx->num_blocks && ctx->blocks[i + 1u].used == 0u) {
                ctx->blocks[i].size += ctx->blocks[i + 1u].size;
                memmove(&ctx->blocks[i + 1u], &ctx->blocks[i + 2u],
                        (size_t)(ctx->num_blocks - i - 2u) * sizeof(pcie_vram_block_t));
                ctx->num_blocks -= 1u;
            }
            if (i > 0u && ctx->blocks[i - 1u].used == 0u) {
                ctx->blocks[i - 1u].size += ctx->blocks[i].size;
                memmove(&ctx->blocks[i], &ctx->blocks[i + 1u],
                        (size_t)(ctx->num_blocks - i - 1u) * sizeof(pcie_vram_block_t));
                ctx->num_blocks -= 1u;
            }
            break;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
}

static int pcie_vdma_xfer(pcie_ctx_t *ctx, uint64_t dev_addr, uint64_t size, bool h2c)
{
    uint32_t base_lo_reg = h2c ? PCIE_VDMA_H2C_BASE_LO : PCIE_VDMA_C2H_BASE_LO;
    uint32_t base_hi_reg = h2c ? PCIE_VDMA_H2C_BASE_HI : PCIE_VDMA_C2H_BASE_HI;
    uint32_t len_reg     = h2c ? PCIE_VDMA_H2C_LENGTH  : PCIE_VDMA_C2H_LENGTH;
    uint32_t ctrl_reg    = h2c ? PCIE_VDMA_H2C_CTRL    : PCIE_VDMA_C2H_CTRL;
    uint32_t stat_reg    = h2c ? PCIE_VDMA_H2C_STATUS  : PCIE_VDMA_C2H_STATUS;
    volatile uint8_t *vdma = ctx->bar0_map + ctx->vram_dma_off;
    uint64_t start_us;

    if (size > 0xFFFFFFFFULL || (ctx->vram_dma_off + PCIE_VDMA_C2H_STATUS + 4u) > ctx->bar0_size) {
        return LITENPU_ERR_BOUNDS;
    }

    *(volatile uint32_t *)(vdma + base_lo_reg) = (uint32_t)(dev_addr & 0xFFFFFFFFULL);
    *(volatile uint32_t *)(vdma + base_hi_reg) = (uint32_t)((dev_addr >> 32) & 0xFFFFFFFFULL);
    *(volatile uint32_t *)(vdma + len_reg)     = (uint32_t)size;
    __sync_synchronize();
    *(volatile uint32_t *)(vdma + ctrl_reg)    = PCIE_VDMA_CTRL_START;

    start_us = pcie_now_us_monotonic();
    for (;;) {
        uint32_t st = *(volatile const uint32_t *)(vdma + stat_reg);
        if ((st & PCIE_VDMA_STATUS_ERR) != 0u) {
            return LITENPU_ERR_HAL_DMA;
        }
        if ((st & PCIE_VDMA_STATUS_DONE) != 0u && (st & PCIE_VDMA_STATUS_BUSY) == 0u) {
            return LITENPU_OK;
        }
        if ((pcie_now_us_monotonic() - start_us) > 5000000ULL) {
            *(volatile uint32_t *)(vdma + ctrl_reg) = PCIE_VDMA_CTRL_ABORT;
            return LITENPU_ERR_HAL_TIMEOUT;
        }
        struct timespec slp = { 0, 5000L };
        (void)nanosleep(&slp, NULL);
    }
}

static int pcie_mem_sync64(
    void               *bctx,
    litenpu_dev_addr_t  dev_addr,
    void               *host_ptr,
    uint64_t            size,
    uint32_t            dir)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;

    if (ctx == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size == 0ULL || host_ptr == NULL) {
        return LITENPU_OK;
    }
    if (dev_addr >= ctx->vram_bytes || size > (ctx->vram_bytes - dev_addr)) {
        return LITENPU_ERR_BOUNDS;
    }

    /* 1. Direct BAR1/BAR2 or mapped VRAM window transfer. */
    if (ctx->vram_bar_map != NULL) {
        if (dev_addr + size > (uint64_t)ctx->vram_bar_size) {
            return LITENPU_ERR_BOUNDS;
        }
        if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
            memcpy(ctx->vram_bar_map + (size_t)dev_addr, host_ptr, (size_t)size);
            __sync_synchronize();
        }
        if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
            __sync_synchronize();
            memcpy(host_ptr, ctx->vram_bar_map + (size_t)dev_addr, (size_t)size);
        }
        return LITENPU_OK;
    }

    /* 2. Kernel character device `/dev/litenpu_pcieN` DMA `pwrite`/`pread`. */
    if (ctx->bar0_is_chardev && ctx->bar0_fd >= 0) {
        int rc = LITENPU_OK;
        if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
            rc = pcie_pwrite_all(ctx->bar0_fd, host_ptr, (size_t)size, (off_t)dev_addr);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
            rc = pcie_pread_all(ctx->bar0_fd, host_ptr, (size_t)size, (off_t)dev_addr);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    /* 3. Direct `VRAMDMABridge` CSR transfer when host DMA phys address is supplied. */
    if (ctx->has_vram_dma && ctx->has_host_dma_phys) {
        int rc = LITENPU_OK;
        if ((dir & LITENPU_SYNC_TO_DEV) != 0u) {
            rc = pcie_vdma_xfer(ctx, dev_addr, size, true);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        if ((dir & LITENPU_SYNC_FROM_DEV) != 0u) {
            rc = pcie_vdma_xfer(ctx, dev_addr, size, false);
            if (rc != LITENPU_OK) {
                return rc;
            }
        }
        return LITENPU_OK;
    }

    return LITENPU_ERR_BACKEND;
}

static int pcie_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    pcie_ctx_t *ctx = (pcie_ctx_t *)bctx;
    uint64_t start_us;
    uint64_t timeout_us;
    long sleep_ns = 10000L;

    if (ctx == NULL || ready_mask_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ready_mask_out = 0u;

    start_us   = pcie_now_us_monotonic();
    timeout_us = (uint64_t)timeout_ms * 1000ULL;

    for (;;) {
        uint32_t ready = 0u;
        uint32_t c;

        for (c = 0u; c < ctx->num_cores; ++c) {
            if ((core_mask & (1u << c)) != 0u) {
                uint32_t irq = pcie_reg_read32(bctx, c, LITENPU_REG_IRQ_STATUS);
                uint32_t st  = pcie_reg_read32(bctx, c, LITENPU_REG_STATUS);
                if ((irq & LITENPU_IRQ_ALL_MASK) != 0u || (st & LITENPU_STATUS_ERR_MASK) != 0u) {
                    ready |= (1u << c);
                }
            }
        }
        if (ready != 0u) {
            *ready_mask_out = ready;
            return LITENPU_OK;
        }
        if (timeout_ms == 0u || (pcie_now_us_monotonic() - start_us) >= timeout_us) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }

        if (ctx->event_fd >= 0) {
            struct pollfd pfd;
            uint64_t rem_us = timeout_us - (pcie_now_us_monotonic() - start_us);
            int slice_ms = (rem_us > 20000ULL) ? 20 : (int)((rem_us + 999ULL) / 1000ULL);
            pfd.fd      = ctx->event_fd;
            pfd.events  = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1u, slice_ms) > 0 && (pfd.revents & POLLIN) != 0) {
                uint64_t ev_cnt = 0ULL;
                ssize_t rrc = read(ctx->event_fd, &ev_cnt, sizeof(ev_cnt));
                (void)rrc;
            }
        } else {
            struct timespec slp = { 0, sleep_ns };
            (void)nanosleep(&slp, NULL);
            if (sleep_ns < 200000L) {
                sleep_ns *= 2L;
            }
        }
    }
}

static uint64_t pcie_now_us(void *bctx)
{
    (void)bctx;
    return pcie_now_us_monotonic();
}

static const litenpu_backend_ops_t g_pcie_ops = {
    "pcie",
    pcie_open,
    pcie_close,
    pcie_get_num_cores,
    pcie_get_core_topology,
    pcie_reg_read32,
    pcie_reg_write32,
    pcie_mem_alloc64,
    pcie_mem_free64,
    pcie_mem_sync64,
    pcie_wait_irq,
    pcie_now_us
};

const litenpu_backend_ops_t *litenpu_backend_pcie_ops(void)
{
    return &g_pcie_ops;
}
