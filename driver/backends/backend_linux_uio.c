/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux UIO / `/dev/mem` SoC Backend (`uio://`, `linux_uio://`, `devmem://`):
 *   - Discovers `/dev/uio0..N-1` (sysfs `name` + `maps/map0` + optional `map1`) or `/dev/mem`.
 *   - Discovers reserved DMA RAM pool from URI, UIO `map1`, or `/proc/device-tree/reserved-memory`
 *     (including 64-bit `dma-ranges` translation).
 *   - Dynamic 64-bit coalescing block allocator (`pthread_mutex_t` protected).
 *   - Interrupt waiting via `poll()` + `read()`/`write(1)` on `/dev/uioX` (or `nanosleep` fallback).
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
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_linux.h"

typedef struct {
    uint64_t offset;
    uint64_t size;
    uint8_t  used;
} uio_mem_block_t;

typedef struct {
    int       fd;
    bool      owns_fd;
    void     *map_base;
    size_t    map_len;
    uint8_t  *csr_ptr;
    uint32_t  uio_idx;
    bool      has_uio_irq;
} uio_core_map_t;

typedef struct {
    pthread_mutex_t    lock;
    bool               lock_init;
    uint32_t           num_cores;
    uio_core_map_t     cores[LITENPU_MAX_CORES];
    int                mem_fd;
    int                pool_mem_fd;
    void              *pool_map_base;
    size_t             pool_map_len;
    uint8_t           *pool_vaddr;
    uint64_t           pool_phys_base;
    uint64_t           pool_bytes;
    uint64_t           dma_phys_offset;
    uint8_t            mem_is_device_local;
    bool               use_vexriscv_dcache_flush;
    uio_mem_block_t   *blocks;
    uint32_t           num_blocks;
    uint32_t           cap_blocks;
} uio_ctx_t;

typedef struct {
    bool     is_devmem;
    char     dev_path[256];
    bool     has_dev_path;
    uint32_t uio_base;
    bool     has_uio_base;
    uint32_t cores_req;
    bool     has_cores_req;
    uint64_t mem_base;
    bool     has_mem_base;
    uint64_t mem_size;
    bool     has_mem_size;
    uint64_t dma_offset;
    bool     has_dma_offset;
    uint64_t csr_base;
    bool     has_csr_base;
    uint32_t csr_stride;
    uint8_t  device_local;
    bool     has_device_local;
    bool     cached_mem;
    int      cache_sync_mode; /* 0=auto, 1=fence, 2=vexriscv */
} uio_uri_opts_t;

/* Helpers -------------------------------------------------------------------------------------- */

static uint64_t uio_now_us_monotonic(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000ULL) + ((uint64_t)ts.tv_nsec / 1000ULL);
}

static bool uio_parse_u64(const char *s, uint64_t *out)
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

static bool uio_str_icontains(const char *hay, const char *needle)
{
    size_t hlen, nlen, i, j;
    if (hay == NULL || needle == NULL) {
        return false;
    }
    hlen = strlen(hay);
    nlen = strlen(needle);
    if (nlen == 0u || nlen > hlen) {
        return false;
    }
    for (i = 0u; i <= hlen - nlen; ++i) {
        bool match = true;
        for (j = 0u; j < nlen; ++j) {
            if (tolower((unsigned char)hay[i + j]) != tolower((unsigned char)needle[j])) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

static int uio_read_sysfs_str(const char *path, char *buf, size_t cap)
{
    int fd;
    ssize_t n;
    if (cap == 0u) {
        return -1;
    }
    fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    n = read(fd, buf, cap - 1u);
    close(fd);
    if (n < 0) {
        return -1;
    }
    buf[(size_t)n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return 0;
}

static bool uio_read_sysfs_u64(const char *path, uint64_t *out)
{
    char buf[64];
    if (uio_read_sysfs_str(path, buf, sizeof(buf)) != 0) {
        return false;
    }
    return uio_parse_u64(buf, out);
}

static uint32_t uio_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           (uint32_t)p[3];
}

static uint64_t uio_read_dt_cells(const uint8_t *p, uint32_t cells)
{
    uint64_t v = 0ULL;
    uint32_t i;
    for (i = 0u; i < cells; ++i) {
        v = (v << 32) | (uint64_t)uio_be32(p + ((size_t)i * 4u));
    }
    return v;
}

static bool uio_read_dt_u32(const char *path, uint32_t *out)
{
    uint8_t buf[4];
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    ssize_t n;
    if (fd < 0) {
        return false;
    }
    n = read(fd, buf, sizeof(buf));
    close(fd);
    if (n != 4) {
        return false;
    }
    *out = uio_be32(buf);
    return true;
}

static bool uio_dt_prop_icontains(const char *path, const char *needle)
{
    char buf[256];
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    ssize_t n;
    ssize_t i;
    if (fd < 0) {
        return false;
    }
    n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) {
        return false;
    }
    for (i = 0; i < n; ++i) {
        if (buf[i] == '\0') {
            buf[i] = ' ';
        }
    }
    buf[(size_t)n] = '\0';
    return uio_str_icontains(buf, needle);
}

static bool uio_dt_reserved_is_blacklisted(const char *name, const char *compat_path)
{
    static const char *const k_blacklist[] = {
        "opensbi", "mmode_resv", "pmp", "atf", "bl31",
        "secmon", "optee", "ramoops", "pstore"
    };
    size_t i;
    for (i = 0u; i < sizeof(k_blacklist) / sizeof(k_blacklist[0]); ++i) {
        if (uio_str_icontains(name, k_blacklist[i]) ||
            uio_dt_prop_icontains(compat_path, k_blacklist[i])) {
            return true;
        }
    }
    return false;
}

static void uio_parse_uri(const char *uri, uio_uri_opts_t *opts)
{
    const char *sep;
    const char *q;
    char path_buf[256];

    memset(opts, 0, sizeof(*opts));
    opts->csr_base   = 0xF0008000ULL;
    opts->csr_stride = 0x800u;

    if (uri == NULL) {
        return;
    }

    sep = strstr(uri, "://");
    if (sep != NULL) {
        size_t slen = (size_t)(sep - uri);
        if (slen == 6u && strncasecmp(uri, "devmem", 6u) == 0) {
            opts->is_devmem = true;
        }
        sep += 3;
    } else {
        sep = uri;
    }

    q = strchr(sep, '?');
    {
        size_t plen = (q != NULL) ? (size_t)(q - sep) : strlen(sep);
        if (plen >= sizeof(path_buf)) {
            plen = sizeof(path_buf) - 1u;
        }
        memcpy(path_buf, sep, plen);
        path_buf[plen] = '\0';
    }

    if (path_buf[0] != '\0') {
        uint64_t val = 0ULL;
        if (opts->is_devmem && uio_parse_u64(path_buf, &val)) {
            opts->csr_base     = val;
            opts->has_csr_base = true;
        } else if (!opts->is_devmem && uio_parse_u64(path_buf, &val)) {
            opts->uio_base     = (uint32_t)val;
            opts->has_uio_base = true;
        } else if (path_buf[0] == '/') {
            snprintf(opts->dev_path, sizeof(opts->dev_path), "%s", path_buf);
            opts->has_dev_path = true;
        }
    }

    if (q != NULL) {
        char qbuf[512];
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
            if (strcmp(k, "cores") == 0 && uio_parse_u64(v, &val)) {
                opts->cores_req     = (uint32_t)val;
                opts->has_cores_req = true;
            } else if (strcmp(k, "uio_base") == 0 && uio_parse_u64(v, &val)) {
                opts->uio_base     = (uint32_t)val;
                opts->has_uio_base = true;
            } else if (strcmp(k, "mem_base") == 0 && uio_parse_u64(v, &val)) {
                opts->mem_base     = val;
                opts->has_mem_base = true;
            } else if (strcmp(k, "mem_size") == 0 && uio_parse_u64(v, &val)) {
                opts->mem_size     = val;
                opts->has_mem_size = true;
            } else if (strcmp(k, "dma_offset") == 0 && uio_parse_u64(v, &val)) {
                opts->dma_offset     = val;
                opts->has_dma_offset = true;
            } else if (strcmp(k, "csr_base") == 0 && uio_parse_u64(v, &val)) {
                opts->csr_base     = val;
                opts->has_csr_base = true;
            } else if (strcmp(k, "csr_stride") == 0 && uio_parse_u64(v, &val)) {
                opts->csr_stride = (uint32_t)val;
            } else if (strcmp(k, "device_local") == 0 && uio_parse_u64(v, &val)) {
                opts->device_local     = (val != 0ULL) ? 1u : 0u;
                opts->has_device_local = true;
            } else if (strcmp(k, "cached") == 0 && uio_parse_u64(v, &val)) {
                opts->cached_mem = (val != 0ULL);
            } else if (strcmp(k, "cache_sync") == 0) {
                if (strcasecmp(v, "vexriscv") == 0) {
                    opts->cache_sync_mode = 2;
                } else if (strcasecmp(v, "fence") == 0) {
                    opts->cache_sync_mode = 1;
                } else if (strcasecmp(v, "auto") == 0) {
                    opts->cache_sync_mode = 0;
                }
            }
        }
    }
}

static bool uio_probe_dt_reserved_mem(uint64_t *base_out, uint64_t *size_out, uint64_t *dma_off_out, bool *has_dma_off)
{
    static const char *const dt_roots[] = {
        "/proc/device-tree",
        "/sys/firmware/devicetree/base"
    };
    size_t r;

    *base_out    = 0ULL;
    *size_out    = 0ULL;
    *dma_off_out = 0ULL;
    *has_dma_off = false;
    for (r = 0u; r < sizeof(dt_roots) / sizeof(dt_roots[0]); ++r) {
        char rm_dir[256];
        char ac_path[300];
        char sc_path[300];
        uint32_t ac = 2u;
        uint32_t sc = 2u;
        DIR *d;
        struct dirent *ent;
        int best_prio = 0;
        bool best_nomap = false;
        uint64_t best_base = 0ULL;
        uint64_t best_size = 0ULL;

        snprintf(rm_dir, sizeof(rm_dir), "%s/reserved-memory", dt_roots[r]);
        d = opendir(rm_dir);
        if (d == NULL) {
            continue;
        }

        snprintf(ac_path, sizeof(ac_path), "%s/#address-cells", rm_dir);
        snprintf(sc_path, sizeof(sc_path), "%s/#size-cells", rm_dir);
        (void)uio_read_dt_u32(ac_path, &ac);
        (void)uio_read_dt_u32(sc_path, &sc);
        if (ac == 0u || ac > 2u) ac = 2u;
        if (sc == 0u || sc > 2u) sc = 2u;

        while ((ent = readdir(d)) != NULL) {
            char reg_path[1024];
            char compat_path[1024];
            char nomap_path[1024];
            uint8_t reg_buf[32];
            int fd;
            ssize_t n;
            size_t need = (size_t)(ac + sc) * 4u;
            uint64_t b, sz;
            bool has_nomap;
            int prio = 0;

            if (ent->d_name[0] == '.' || ent->d_name[0] == '#') {
                continue;
            }
            if (snprintf(reg_path, sizeof(reg_path), "%s/%s/reg", rm_dir, ent->d_name) >= (int)sizeof(reg_path) ||
                snprintf(compat_path, sizeof(compat_path), "%s/%s/compatible", rm_dir, ent->d_name) >= (int)sizeof(compat_path) ||
                snprintf(nomap_path, sizeof(nomap_path), "%s/%s/no-map", rm_dir, ent->d_name) >= (int)sizeof(nomap_path)) {
                continue;
            }
            fd = open(reg_path, O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                continue;
            }
            n = read(fd, reg_buf, sizeof(reg_buf));
            close(fd);
            if (n < (ssize_t)need) {
                continue;
            }
            b  = uio_read_dt_cells(reg_buf, ac);
            sz = uio_read_dt_cells(reg_buf + ((size_t)ac * 4u), sc);
            if (sz == 0ULL) {
                continue;
            }
            if (uio_dt_reserved_is_blacklisted(ent->d_name, compat_path)) {
                continue;
            }
            has_nomap = (access(nomap_path, F_OK) == 0);
            if (uio_str_icontains(ent->d_name, "litenpu") ||
                uio_str_icontains(ent->d_name, "npu") ||
                uio_dt_prop_icontains(compat_path, "litenpu") ||
                uio_dt_prop_icontains(compat_path, "npu")) {
                prio = 3;
            } else if (uio_str_icontains(ent->d_name, "dma") ||
                       uio_str_icontains(ent->d_name, "buffer") ||
                       uio_dt_prop_icontains(compat_path, "dma") ||
                       uio_dt_prop_icontains(compat_path, "buffer")) {
                prio = 2;
            } else if (has_nomap) {
                prio = 1;
            } else {
                continue;
            }

            if (prio > best_prio ||
                (prio == best_prio && ((has_nomap && !best_nomap) ||
                                       (has_nomap == best_nomap && sz > best_size)))) {
                best_prio  = prio;
                best_nomap = has_nomap;
                best_base  = b;
                best_size  = sz;
            }
        }
        closedir(d);

        if (best_prio > 0) {
            static const char *const dr_paths[] = { "dma-ranges", "soc/dma-ranges" };
            size_t dp;
            *base_out = best_base;
            *size_out = best_size;
            for (dp = 0u; dp < 2u; ++dp) {
                char dr_path[300];
                uint8_t dr_buf[48];
                uint32_t child_ac  = ac;
                uint32_t parent_ac = ac;
                uint32_t child_sc  = sc;
                int fd;
                ssize_t n;
                if (dp == 1u) {
                    char cac_path[300], csc_path[300], pac_path[300];
                    uint32_t v = 0u;
                    snprintf(cac_path, sizeof(cac_path), "%s/soc/#address-cells", dt_roots[r]);
                    snprintf(csc_path, sizeof(csc_path), "%s/soc/#size-cells", dt_roots[r]);
                    snprintf(pac_path, sizeof(pac_path), "%s/#address-cells", dt_roots[r]);
                    if (uio_read_dt_u32(cac_path, &v) && v >= 1u && v <= 2u) child_ac  = v;
                    if (uio_read_dt_u32(csc_path, &v) && v >= 1u && v <= 2u) child_sc  = v;
                    if (uio_read_dt_u32(pac_path, &v) && v >= 1u && v <= 2u) parent_ac = v;
                }
                snprintf(dr_path, sizeof(dr_path), "%s/%s", dt_roots[r], dr_paths[dp]);
                fd = open(dr_path, O_RDONLY | O_CLOEXEC);
                if (fd >= 0) {
                    n = read(fd, dr_buf, sizeof(dr_buf));
                    close(fd);
                    if (n >= (ssize_t)((child_ac + parent_ac + child_sc) * 4u)) {
                        uint64_t child_addr = uio_read_dt_cells(dr_buf, child_ac);
                        uint64_t parent_addr = uio_read_dt_cells(dr_buf + ((size_t)child_ac * 4u), parent_ac);
                        if (parent_addr >= child_addr) {
                            *dma_off_out = parent_addr - child_addr;
                            *has_dma_off = true;
                        }
                        break;
                    }
                }
            }
            return true;
        }
    }
    return false;
}

static bool uio_verify_csr_bank(const volatile uint8_t *csr)
{
    uint32_t caps0 = *(volatile const uint32_t *)(csr + LITENPU_REG_CAPS0);
    uint32_t caps1 = *(volatile const uint32_t *)(csr + LITENPU_REG_CAPS1);
    uint8_t abi;
    uint8_t simd_k, lanes_n, dma_b, tm, tn, tk;

    if (caps0 == 0xFFFFFFFFu || caps0 == 0u) {
        return false;
    }
    abi     = (uint8_t)((caps0 >> LITENPU_CAPS0_ABI_VERSION_SHIFT) & 0xFFu);
    simd_k  = (uint8_t)((caps0 >> LITENPU_CAPS0_SIMD_K_SHIFT) & 0xFFu);
    lanes_n = (uint8_t)((caps0 >> LITENPU_CAPS0_LANES_N_SHIFT) & 0xFFu);
    dma_b   = (uint8_t)((caps0 >> LITENPU_CAPS0_DMA_BYTES_SHIFT) & 0xFFu);
    tm      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_M_SHIFT) & 0xFFu);
    tn      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_N_SHIFT) & 0xFFu);
    tk      = (uint8_t)((caps1 >> LITENPU_CAPS1_TILE_K_SHIFT) & 0xFFu);

    if (abi != (uint8_t)LITENPU_ABI_VERSION) {
        return false;
    }
    if (simd_k == 0u || lanes_n == 0u || dma_b == 0u || tm == 0u || tn == 0u || tk == 0u) {
        return false;
    }
    return true;
}

/* Backend Operations --------------------------------------------------------------------------- */

static void uio_close(void *bctx);

static int uio_open(const char *uri, const void *backend_cfg, void **bctx_out)
{
    uio_uri_opts_t opts;
    uio_ctx_t *ctx;
    long page_sz_l;
    size_t page_sz;
    uint32_t max_cores;
    uint32_t c;

    (void)backend_cfg;
    if (bctx_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *bctx_out = NULL;

    uio_parse_uri(uri, &opts);
    page_sz_l = sysconf(_SC_PAGESIZE);
    page_sz   = (page_sz_l > 0) ? (size_t)page_sz_l : 4096u;
    max_cores = opts.has_cores_req ? opts.cores_req : LITENPU_MAX_CORES;
    if (max_cores == 0u || max_cores > LITENPU_MAX_CORES) {
        return LITENPU_ERR_INVALID_ARG;
    }

    ctx = (uio_ctx_t *)calloc(1u, sizeof(*ctx));
    if (ctx == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    ctx->mem_fd      = -1;
    ctx->pool_mem_fd = -1;
    for (c = 0u; c < LITENPU_MAX_CORES; ++c) {
        ctx->cores[c].fd = -1;
    }
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) {
        free(ctx);
        return LITENPU_ERR_BACKEND;
    }
    ctx->lock_init = true;

    /* 1. Discover & map per-core CSR MMIO banks. */
    if (opts.is_devmem) {
        int mfd = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
        if (mfd < 0) {
            uio_close(ctx);
            return LITENPU_ERR_IO;
        }
        ctx->mem_fd = mfd;
        for (c = 0u; c < max_cores; ++c) {
            uint64_t phys = opts.csr_base + ((uint64_t)c * (uint64_t)opts.csr_stride);
            uint64_t pg_off = phys & (uint64_t)(page_sz - 1u);
            off_t map_off   = (off_t)(phys - pg_off);
            size_t map_len  = ((pg_off + LITENPU_REG_BANK_BYTES + page_sz - 1u) / page_sz) * page_sz;
            void *m = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, map_off);
            if (m == MAP_FAILED) {
                break;
            }
            if (!uio_verify_csr_bank((uint8_t *)m + pg_off)) {
                munmap(m, map_len);
                break;
            }
            ctx->cores[ctx->num_cores].fd          = -1;
            ctx->cores[ctx->num_cores].owns_fd     = false;
            ctx->cores[ctx->num_cores].map_base    = m;
            ctx->cores[ctx->num_cores].map_len     = map_len;
            ctx->cores[ctx->num_cores].csr_ptr     = (uint8_t *)m + pg_off;
            ctx->cores[ctx->num_cores].has_uio_irq = false;
            ctx->num_cores += 1u;
        }
    } else if (opts.has_dev_path) {
        int fd = open(opts.dev_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) {
            uio_close(ctx);
            return LITENPU_ERR_IO;
        }
        struct stat st;
        bool have_stat = (fstat(fd, &st) == 0);
        size_t mlen = page_sz;
        if (have_stat && S_ISREG(st.st_mode) && (size_t)st.st_size >= LITENPU_REG_BANK_BYTES) {
            mlen = (size_t)st.st_size;
        }
        void *m = mmap(NULL, mlen, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            close(fd);
            uio_close(ctx);
            return LITENPU_ERR_IO;
        }
        if (!uio_verify_csr_bank((uint8_t *)m)) {
            munmap(m, mlen);
            close(fd);
            uio_close(ctx);
            return LITENPU_ERR_BAD_ABI;
        }
        ctx->cores[0].fd          = fd;
        ctx->cores[0].owns_fd     = true;
        ctx->cores[0].map_base    = m;
        ctx->cores[0].map_len     = mlen;
        ctx->cores[0].csr_ptr     = (uint8_t *)m;
        ctx->cores[0].has_uio_irq = have_stat && S_ISCHR(st.st_mode);
        ctx->num_cores            = 1u;
    } else {
        typedef struct {
            uint32_t uio_idx;
            uint64_t eff_phys;
        } uio_match_t;
        uio_match_t matched[32];
        uint32_t matched_cnt = 0u;
        if (!opts.has_uio_base) {
            uint32_t idx;
            for (idx = 0u; idx < 32u; ++idx) {
                char npath[128], nbuf[128];
                snprintf(npath, sizeof(npath), "/sys/class/uio/uio%u/name", idx);
                if (uio_read_sysfs_str(npath, nbuf, sizeof(nbuf)) == 0 &&
                    (uio_str_icontains(nbuf, "litenpu") || uio_str_icontains(nbuf, "npu"))) {
                    char apath[128], opath[128];
                    uint64_t addr = 0ULL;
                    uint64_t map0_off = 0ULL;
                    uint64_t addr_in_page;
                    uint64_t eff_off;
                    uint64_t eff_phys;
                    snprintf(apath, sizeof(apath), "/sys/class/uio/uio%u/maps/map0/addr", idx);
                    snprintf(opath, sizeof(opath), "/sys/class/uio/uio%u/maps/map0/offset", idx);
                    (void)uio_read_sysfs_u64(apath, &addr);
                    (void)uio_read_sysfs_u64(opath, &map0_off);
                    addr_in_page = addr & (uint64_t)(page_sz - 1u);
                    eff_off      = (map0_off != 0ULL) ? map0_off : addr_in_page;
                    eff_phys     = (addr & ~(uint64_t)(page_sz - 1u)) + eff_off;
                    matched[matched_cnt].uio_idx  = idx;
                    matched[matched_cnt].eff_phys = eff_phys;
                    matched_cnt += 1u;
                }
            }
            for (uint32_t i = 1u; i < matched_cnt; ++i) {
                uio_match_t key = matched[i];
                uint32_t j = i;
                while (j > 0u &&
                       (matched[j - 1u].eff_phys > key.eff_phys ||
                        (matched[j - 1u].eff_phys == key.eff_phys &&
                         matched[j - 1u].uio_idx > key.uio_idx))) {
                    matched[j] = matched[j - 1u];
                    --j;
                }
                matched[j] = key;
            }
        }
        if (matched_cnt == 0u) {
            uint32_t base_idx = opts.has_uio_base ? opts.uio_base : 0u;
            uint32_t limit = opts.has_cores_req ? max_cores : 1u;
            for (c = 0u; c < limit && matched_cnt < 32u; ++c) {
                matched[matched_cnt].uio_idx  = base_idx + c;
                matched[matched_cnt].eff_phys = 0ULL;
                matched_cnt += 1u;
            }
        }
        for (c = 0u; c < matched_cnt && ctx->num_cores < max_cores; ++c) {
            uint32_t u_idx = matched[c].uio_idx;
            char devp[64], addrp[128], offp[128], sizep[128];
            uint64_t map0_addr = 0ULL, map0_off = 0ULL, map0_size = 0ULL;
            size_t addr_in_page = 0u, pg_off = 0u, map_len = page_sz;
            int fd;
            void *m;

            snprintf(devp, sizeof(devp), "/dev/uio%u", u_idx);
            fd = open(devp, O_RDWR | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                continue;
            }
            snprintf(addrp, sizeof(addrp), "/sys/class/uio/uio%u/maps/map0/addr", u_idx);
            snprintf(offp,  sizeof(offp),  "/sys/class/uio/uio%u/maps/map0/offset", u_idx);
            snprintf(sizep, sizeof(sizep), "/sys/class/uio/uio%u/maps/map0/size", u_idx);
            if (uio_read_sysfs_u64(addrp, &map0_addr)) {
                addr_in_page = (size_t)(map0_addr & (uint64_t)(page_sz - 1u));
            }
            (void)uio_read_sysfs_u64(offp, &map0_off);
            pg_off = (map0_off != 0ULL) ? (size_t)map0_off : addr_in_page;
            if (uio_read_sysfs_u64(sizep, &map0_size) && map0_size > 0ULL) {
                map_len = (size_t)((((uint64_t)addr_in_page + map0_size) + (uint64_t)(page_sz - 1u)) &
                                   ~(uint64_t)(page_sz - 1u));
            }
            if (pg_off + LITENPU_REG_BANK_BYTES > map_len) {
                close(fd);
                continue;
            }
            m = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (m == MAP_FAILED) {
                close(fd);
                continue;
            }
            if (!uio_verify_csr_bank((uint8_t *)m + pg_off)) {
                munmap(m, map_len);
                close(fd);
                continue;
            }
            ctx->cores[ctx->num_cores].fd          = fd;
            ctx->cores[ctx->num_cores].owns_fd     = true;
            ctx->cores[ctx->num_cores].map_base    = m;
            ctx->cores[ctx->num_cores].map_len     = map_len;
            ctx->cores[ctx->num_cores].csr_ptr     = (uint8_t *)m + pg_off;
            ctx->cores[ctx->num_cores].uio_idx     = u_idx;
            ctx->cores[ctx->num_cores].has_uio_irq = true;
            ctx->num_cores += 1u;
        }
    }

    if (ctx->num_cores == 0u) {
        uio_close(ctx);
        return LITENPU_ERR_NOT_FOUND;
    }

    /* 2. Discover and map DMA memory pool (URI -> UIO map1 -> Device-Tree reserved-memory). */
    {
        uint64_t pool_phys  = 0ULL;
        uint64_t pool_sz    = 0ULL;
        uint64_t m1_addr    = 0ULL;
        uint64_t m1_off     = 0ULL;
        uint64_t m1_size    = 0ULL;
        uint64_t dt_dma_off = 0ULL;
        bool has_dt_dma_off = false;
        bool use_uio_map1   = false;

        if (opts.has_mem_base && opts.has_mem_size && opts.mem_size > 0ULL) {
            pool_phys = opts.mem_base;
            pool_sz   = opts.mem_size;
        } else if (!opts.is_devmem && ctx->cores[0].fd >= 0 && !opts.has_dev_path) {
            char addrp[128], offp[128], sizep[128];
            snprintf(addrp, sizeof(addrp), "/sys/class/uio/uio%u/maps/map1/addr", ctx->cores[0].uio_idx);
            snprintf(offp,  sizeof(offp),  "/sys/class/uio/uio%u/maps/map1/offset", ctx->cores[0].uio_idx);
            snprintf(sizep, sizeof(sizep), "/sys/class/uio/uio%u/maps/map1/size", ctx->cores[0].uio_idx);
            if (uio_read_sysfs_u64(addrp, &m1_addr) &&
                uio_read_sysfs_u64(sizep, &m1_size) &&
                m1_size > 0ULL) {
                (void)uio_read_sysfs_u64(offp, &m1_off);
                pool_phys    = m1_addr;
                pool_sz      = m1_size;
                use_uio_map1 = true;
            }
        }

        if (pool_sz == 0ULL) {
            (void)uio_probe_dt_reserved_mem(&pool_phys, &pool_sz, &dt_dma_off, &has_dt_dma_off);
        }

        if (pool_sz == 0ULL) {
            uio_close(ctx);
            return LITENPU_ERR_NO_MEM;
        }

        if (use_uio_map1) {
            size_t addr_in_page = (size_t)(m1_addr & (uint64_t)(page_sz - 1u));
            size_t pg_off = (m1_off != 0ULL) ? (size_t)m1_off : addr_in_page;
            size_t map_len = (size_t)((((uint64_t)addr_in_page + m1_size) + (uint64_t)(page_sz - 1u)) &
                                      ~(uint64_t)(page_sz - 1u));
            void *pm;
            if (pg_off >= map_len) {
                uio_close(ctx);
                return LITENPU_ERR_IO;
            }
            if ((uint64_t)pg_off + pool_sz > (uint64_t)map_len) {
                pool_sz = (uint64_t)map_len - (uint64_t)pg_off;
            }
            if (m1_off != 0ULL && addr_in_page == 0u) {
                pool_phys = (m1_addr & ~(uint64_t)(page_sz - 1u)) + (uint64_t)pg_off;
            }
            pm = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED,
                      ctx->cores[0].fd, (off_t)page_sz);
            if (pm == MAP_FAILED) {
                uio_close(ctx);
                return LITENPU_ERR_IO;
            }
            ctx->pool_map_base = pm;
            ctx->pool_map_len  = map_len;
            ctx->pool_vaddr    = (uint8_t *)pm + pg_off;
        } else {
            int pfd = -1;
            int mem_flags = O_RDWR | O_CLOEXEC | (opts.cached_mem ? 0 : O_SYNC);
            if (ctx->mem_fd >= 0 && !opts.cached_mem) {
                pfd = ctx->mem_fd;
            } else if (ctx->mem_fd < 0) {
                ctx->mem_fd = open("/dev/mem", mem_flags);
                pfd = ctx->mem_fd;
            } else {
                ctx->pool_mem_fd = open("/dev/mem", mem_flags);
                pfd = ctx->pool_mem_fd;
            }
            if (pfd < 0) {
                uio_close(ctx);
                return LITENPU_ERR_IO;
            }
            size_t pg_off  = (size_t)(pool_phys & (uint64_t)(page_sz - 1u));
            size_t map_len = (size_t)(((pg_off + pool_sz) + page_sz - 1u) & ~(uint64_t)(page_sz - 1u));
            off_t map_off  = (off_t)(pool_phys - pg_off);
            void *pm = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, pfd, map_off);
            if (pm == MAP_FAILED) {
                uio_close(ctx);
                return LITENPU_ERR_IO;
            }
            ctx->pool_map_base = pm;
            ctx->pool_map_len  = map_len;
            ctx->pool_vaddr    = (uint8_t *)pm + pg_off;
        }

        ctx->pool_phys_base = pool_phys;
        ctx->pool_bytes     = pool_sz;
        if (opts.has_dma_offset) {
            ctx->dma_phys_offset = opts.dma_offset;
        } else if (has_dt_dma_off) {
            ctx->dma_phys_offset = dt_dma_off;
        } else {
            ctx->dma_phys_offset = (pool_phys >= 0x40000000ULL) ? 0x40000000ULL : 0ULL;
        }

        if (opts.has_device_local) {
            ctx->mem_is_device_local = opts.device_local;
        } else {
            uint32_t topo = *(volatile const uint32_t *)(ctx->cores[0].csr_ptr + LITENPU_REG_TOPOLOGY_INFO);
            ctx->mem_is_device_local = (uint8_t)((topo & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u);
        }
    }

    ctx->cap_blocks = 256u;
    ctx->blocks     = (uio_mem_block_t *)calloc(ctx->cap_blocks, sizeof(uio_mem_block_t));
    if (ctx->blocks == NULL) {
        uio_close(ctx);
        return LITENPU_ERR_NO_MEM;
    }
    ctx->num_blocks       = 1u;
    ctx->blocks[0].offset = 0ULL;
    ctx->blocks[0].size   = ctx->pool_bytes;
    ctx->blocks[0].used   = 0u;

#if defined(__riscv)
    if (opts.cache_sync_mode == 2) {
        ctx->use_vexriscv_dcache_flush = true;
    } else if (opts.cache_sync_mode == 0) {
        static const char *const dt_compat_paths[] = {
            "/proc/device-tree/cpus/cpu@0/compatible",
            "/proc/device-tree/compatible",
            "/sys/firmware/devicetree/base/cpus/cpu@0/compatible",
            "/sys/firmware/devicetree/base/compatible"
        };
        size_t p;
        for (p = 0u; p < sizeof(dt_compat_paths) / sizeof(dt_compat_paths[0]); ++p) {
            if (uio_dt_prop_icontains(dt_compat_paths[p], "vexriscv") ||
                uio_dt_prop_icontains(dt_compat_paths[p], "litex")) {
                ctx->use_vexriscv_dcache_flush = true;
                break;
            }
        }
    }
#endif

    *bctx_out = ctx;
    return LITENPU_OK;
}

static void uio_close(void *bctx)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    uint32_t c;

    if (ctx == NULL) {
        return;
    }
    if (ctx->pool_map_base != NULL && ctx->pool_map_len > 0u) {
        munmap(ctx->pool_map_base, ctx->pool_map_len);
    }
    if (ctx->pool_mem_fd >= 0) {
        close(ctx->pool_mem_fd);
    }
    if (ctx->mem_fd >= 0) {
        close(ctx->mem_fd);
    }
    for (c = 0u; c < LITENPU_MAX_CORES; ++c) {
        if (ctx->cores[c].map_base != NULL && ctx->cores[c].map_len > 0u) {
            munmap(ctx->cores[c].map_base, ctx->cores[c].map_len);
        }
        if (ctx->cores[c].owns_fd && ctx->cores[c].fd >= 0) {
            close(ctx->cores[c].fd);
        }
    }
    free(ctx->blocks);
    if (ctx->lock_init) {
        pthread_mutex_destroy(&ctx->lock);
    }
    free(ctx);
}

static uint32_t uio_get_num_cores(void *bctx)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    return (ctx != NULL) ? ctx->num_cores : 0u;
}

static uint32_t uio_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    if (ctx == NULL || core_id >= ctx->num_cores || ctx->cores[core_id].csr_ptr == NULL) {
        return 0u;
    }
    return *(volatile const uint32_t *)(ctx->cores[core_id].csr_ptr + reg_offset);
}

static void uio_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    if (ctx == NULL || core_id >= ctx->num_cores || ctx->cores[core_id].csr_ptr == NULL) {
        return;
    }
    *(volatile uint32_t *)(ctx->cores[core_id].csr_ptr + reg_offset) = val;
}

static int uio_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    if (ctx == NULL || out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (core_id >= ctx->num_cores) {
        return LITENPU_ERR_INVALID_ARG;
    }
    litenpu_decode_core_caps_csrs(
        core_id,
        uio_reg_read32(bctx, core_id, LITENPU_REG_CAPS0),
        uio_reg_read32(bctx, core_id, LITENPU_REG_CAPS1),
        uio_reg_read32(bctx, core_id, LITENPU_REG_DTYPE_MASK),
        uio_reg_read32(bctx, core_id, LITENPU_REG_FEATURE_MASK),
        uio_reg_read32(bctx, core_id, LITENPU_REG_TOPOLOGY_INFO),
        uio_reg_read32(bctx, core_id, LITENPU_REG_CMDQ_STATUS),
        uio_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_LO),
        uio_reg_read32(bctx, core_id, LITENPU_REG_VRAM_BYTES_HI),
        ctx->dma_phys_offset,
        out
    );
    out->mem_is_device_local = ctx->mem_is_device_local;
    return LITENPU_OK;
}

static int uio_insert_block(uio_ctx_t *ctx, uint32_t idx, uint64_t off, uint64_t sz, uint8_t used)
{
    uint32_t k;
    if (ctx->num_blocks >= ctx->cap_blocks) {
        uint32_t new_cap = ctx->cap_blocks * 2u;
        uio_mem_block_t *nb = (uio_mem_block_t *)realloc(ctx->blocks, (size_t)new_cap * sizeof(*nb));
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

static int uio_mem_alloc64(
    void               *bctx,
    uint64_t            size,
    uint64_t            align,
    litenpu_dev_addr_t *dev_addr_out,
    void              **host_ptr_out)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    uint64_t eff_align = (align < (uint64_t)LITENPU_ALIGN_BYTES) ? (uint64_t)LITENPU_ALIGN_BYTES : align;
    uint64_t req_size;
    uint32_t i;

    if (ctx == NULL || dev_addr_out == NULL || host_ptr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (size == 0ULL || size > ctx->pool_bytes) {
        return LITENPU_ERR_NO_MEM;
    }
    if ((eff_align & (eff_align - 1ULL)) != 0ULL) {
        return LITENPU_ERR_ALIGNMENT;
    }
    req_size = LITENPU_PAD64(size);
    if (req_size < size) {
        return LITENPU_ERR_NO_MEM;
    }

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->num_blocks; ++i) {
        uint64_t phys_base;
        uint64_t aligned_phys;
        uint64_t pad;
        if (ctx->blocks[i].used != 0u) {
            continue;
        }
        phys_base    = ctx->pool_phys_base + ctx->blocks[i].offset;
        aligned_phys = LITENPU_ALIGN_UP64(phys_base, eff_align);
        pad          = aligned_phys - phys_base;
        if (ctx->blocks[i].size < pad || (ctx->blocks[i].size - pad) < req_size) {
            continue;
        }
        if (pad > 0ULL) {
            int irc = uio_insert_block(ctx, i, ctx->blocks[i].offset, pad, 0u);
            if (irc != LITENPU_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return irc;
            }
            i += 1u;
            ctx->blocks[i].offset += pad;
            ctx->blocks[i].size   -= pad;
        }
        if (ctx->blocks[i].size > req_size) {
            int irc = uio_insert_block(
                ctx, i + 1u, ctx->blocks[i].offset + req_size, ctx->blocks[i].size - req_size, 0u);
            if (irc != LITENPU_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return irc;
            }
            ctx->blocks[i].size = req_size;
        }
        ctx->blocks[i].used = 1u;
        {
            uint64_t off  = ctx->blocks[i].offset;
            uint64_t phys = ctx->pool_phys_base + off;
            if (phys < ctx->dma_phys_offset) {
                ctx->blocks[i].used = 0u;
                pthread_mutex_unlock(&ctx->lock);
                return LITENPU_ERR_BOUNDS;
            }
            *host_ptr_out = (void *)(ctx->pool_vaddr + (size_t)off);
            *dev_addr_out = phys - ctx->dma_phys_offset;
        }
        pthread_mutex_unlock(&ctx->lock);
        return LITENPU_OK;
    }
    pthread_mutex_unlock(&ctx->lock);
    return LITENPU_ERR_NO_MEM;
}

static void uio_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    uint64_t phys;
    uint64_t off;
    uint32_t i;

    (void)host_ptr;
    (void)size;
    if (ctx == NULL || dev_addr == LITENPU_DEV_ADDR_INVALID) {
        return;
    }

    phys = dev_addr + ctx->dma_phys_offset;
    if (phys < ctx->pool_phys_base || phys >= (ctx->pool_phys_base + ctx->pool_bytes)) {
        return;
    }
    off = phys - ctx->pool_phys_base;

    pthread_mutex_lock(&ctx->lock);
    for (i = 0u; i < ctx->num_blocks; ++i) {
        if (ctx->blocks[i].offset == off && ctx->blocks[i].used != 0u) {
            ctx->blocks[i].used = 0u;
            if (i + 1u < ctx->num_blocks && ctx->blocks[i + 1u].used == 0u) {
                ctx->blocks[i].size += ctx->blocks[i + 1u].size;
                memmove(&ctx->blocks[i + 1u], &ctx->blocks[i + 2u],
                        (size_t)(ctx->num_blocks - i - 2u) * sizeof(uio_mem_block_t));
                ctx->num_blocks -= 1u;
            }
            if (i > 0u && ctx->blocks[i - 1u].used == 0u) {
                ctx->blocks[i - 1u].size += ctx->blocks[i].size;
                memmove(&ctx->blocks[i], &ctx->blocks[i + 1u],
                        (size_t)(ctx->num_blocks - i - 1u) * sizeof(uio_mem_block_t));
                ctx->num_blocks -= 1u;
            }
            break;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
}

static int uio_mem_sync64(
    void               *bctx,
    litenpu_dev_addr_t  dev_addr,
    void               *host_ptr,
    uint64_t            size,
    uint32_t            dir)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    (void)ctx;
    (void)dev_addr;
    (void)host_ptr;
    (void)size;
    (void)dir;
#if defined(__riscv)
    if (ctx != NULL && ctx->use_vexriscv_dcache_flush) {
        __asm__ __volatile__(".word 0x0000500f\n\tfence iorw, iorw" : : : "memory");
    } else {
        __asm__ __volatile__("fence iorw, iorw" : : : "memory");
    }
#else
    __sync_synchronize();
#endif
    return LITENPU_OK;
}

static int uio_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    uio_ctx_t *ctx = (uio_ctx_t *)bctx;
    struct pollfd pfds[LITENPU_MAX_CORES];
    uint32_t pcores[LITENPU_MAX_CORES];
    nfds_t nfds = 0u;
    uint32_t c;

    if (ctx == NULL || ready_mask_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *ready_mask_out = 0u;

    /* Check if any masked core already has IRQ_STATUS or error status asserted. */
    for (c = 0u; c < ctx->num_cores; ++c) {
        if ((core_mask & (1u << c)) != 0u) {
            uint32_t irq = uio_reg_read32(bctx, c, LITENPU_REG_IRQ_STATUS);
            uint32_t st  = uio_reg_read32(bctx, c, LITENPU_REG_STATUS);
            if ((irq & LITENPU_IRQ_ALL_MASK) != 0u || (st & LITENPU_STATUS_ERR_MASK) != 0u) {
                *ready_mask_out |= (1u << c);
            }
        }
    }

    if (*ready_mask_out != 0u) {
        for (c = 0u; c < ctx->num_cores; ++c) {
            if ((core_mask & (1u << c)) != 0u &&
                ctx->cores[c].has_uio_irq && ctx->cores[c].fd >= 0) {
                uint32_t cnt = 0u;
                while (read(ctx->cores[c].fd, &cnt, sizeof(cnt)) > 0) {
                }
            }
        }
        return LITENPU_OK;
    }

    /* Arm UIO IRQs only after draining any stale event counts. */
    for (c = 0u; c < ctx->num_cores; ++c) {
        if ((core_mask & (1u << c)) != 0u &&
            ctx->cores[c].has_uio_irq && ctx->cores[c].fd >= 0) {
            uint32_t cnt = 0u;
            uint32_t en  = 1u;
            ssize_t wrc;
            while (read(ctx->cores[c].fd, &cnt, sizeof(cnt)) > 0) {
            }
            wrc = write(ctx->cores[c].fd, &en, sizeof(en));
            (void)wrc;
            pfds[nfds].fd      = ctx->cores[c].fd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            pcores[nfds]       = c;
            nfds += 1u;
        }
    }

    if (nfds > 0u) {
        /* Re-check IRQ/status after arming UIO IRQ so an edge between initial read and arm cannot be missed. */
        for (c = 0u; c < ctx->num_cores; ++c) {
            if ((core_mask & (1u << c)) != 0u &&
                ctx->cores[c].has_uio_irq && ctx->cores[c].fd >= 0) {
                uint32_t irq = uio_reg_read32(bctx, c, LITENPU_REG_IRQ_STATUS);
                uint32_t st  = uio_reg_read32(bctx, c, LITENPU_REG_STATUS);
                if ((irq & LITENPU_IRQ_ALL_MASK) != 0u || (st & LITENPU_STATUS_ERR_MASK) != 0u) {
                    *ready_mask_out |= (1u << c);
                }
            }
        }
        if (*ready_mask_out != 0u) {
            for (nfds_t k = 0u; k < nfds; ++k) {
                uint32_t cnt = 0u;
                while (read(pfds[k].fd, &cnt, sizeof(cnt)) > 0) {
                }
            }
            return LITENPU_OK;
        }
        int to_ms = (timeout_ms > (uint32_t)INT32_MAX) ? INT32_MAX : (int)timeout_ms;
        int prc = poll(pfds, nfds, to_ms);
        if (prc < 0) {
            return (errno == EINTR) ? LITENPU_ERR_HAL_TIMEOUT : LITENPU_ERR_IO;
        }
        if (prc == 0) {
            return LITENPU_ERR_HAL_TIMEOUT;
        }
        for (nfds_t k = 0u; k < nfds; ++k) {
            if ((pfds[k].revents & POLLIN) != 0) {
                uint32_t cnt = 0u;
                ssize_t rrc  = read(pfds[k].fd, &cnt, sizeof(cnt));
                (void)rrc;
                *ready_mask_out |= (1u << pcores[k]);
            }
        }
        return (*ready_mask_out != 0u) ? LITENPU_OK : LITENPU_ERR_HAL_TIMEOUT;
    }

    /* Fallback polling for `/dev/mem` or non-IRQ descriptors. */
    {
        uint64_t start_us   = uio_now_us_monotonic();
        uint64_t timeout_us = (uint64_t)timeout_ms * 1000ULL;
        for (;;) {
            uint32_t ready = 0u;
            struct timespec slp;
            for (c = 0u; c < ctx->num_cores; ++c) {
                if ((core_mask & (1u << c)) != 0u) {
                    uint32_t irq = uio_reg_read32(bctx, c, LITENPU_REG_IRQ_STATUS);
                    uint32_t st  = uio_reg_read32(bctx, c, LITENPU_REG_STATUS);
                    if ((irq & LITENPU_IRQ_ALL_MASK) != 0u || (st & LITENPU_STATUS_ERR_MASK) != 0u) {
                        ready |= (1u << c);
                    }
                }
            }
            if (ready != 0u) {
                *ready_mask_out = ready;
                return LITENPU_OK;
            }
            if (timeout_ms == 0u || (uio_now_us_monotonic() - start_us) >= timeout_us) {
                return LITENPU_ERR_HAL_TIMEOUT;
            }
            slp.tv_sec  = 0;
            slp.tv_nsec = 50000L;
            (void)nanosleep(&slp, NULL);
        }
    }
}

static uint64_t uio_now_us(void *bctx)
{
    (void)bctx;
    return uio_now_us_monotonic();
}

static const litenpu_backend_ops_t g_linux_uio_ops = {
    "linux_uio",
    uio_open,
    uio_close,
    uio_get_num_cores,
    uio_get_core_topology,
    uio_reg_read32,
    uio_reg_write32,
    uio_mem_alloc64,
    uio_mem_free64,
    uio_mem_sync64,
    uio_wait_irq,
    uio_now_us
};

const litenpu_backend_ops_t *litenpu_backend_linux_uio_ops(void)
{
    return &g_linux_uio_ops;
}
