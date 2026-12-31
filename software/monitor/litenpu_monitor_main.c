/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * `litenpu_monitor` — portable C11 nvtop-like Linux NPU monitor for PCIe and
 * RISC-V Linux. Built strictly against the public `litenpu.h` monitoring API
 * (`litenpu_monitor_*` functions only) and POSIX/C11 headers.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/types.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "litenpu.h"

/* Constants ------------------------------------------------------------------------------------ */

#define MON_APP_VERSION          "1.1.0"
#define MON_HISTORY_LEN          120u
#define MON_DEFAULT_INTERVAL_MS  500u
#define MON_MIN_INTERVAL_MS      1u
#define MON_MAX_INTERVAL_MS      60000u
#define MON_DEFAULT_NPU_HZ       100000000.0
#define MON_MAX_PAUSE_SEC        60.0
#define MON_ERROR_MAX            256
#define MON_URI_MAX              256
#define MON_CLIENT_CAP           4096u
#define MON_MIN_TERM_COLS        56u
#define MON_MIN_TERM_ROWS        18u
#define MON_MAX_CORES            LITENPU_MONITOR_MAX_CORES
#define MON_TEXT_BAR_WIDTH_MEMORY  48u
#define MON_TEXT_BAR_WIDTH_OVERALL 60u
#define MON_TEXT_BAR_WIDTH_TILE    36u
#define MON_TEXT_BAR_MAX_WIDTH     60u
#define MON_TEXT_BAR_BUF_SIZE      (MON_TEXT_BAR_MAX_WIDTH * 4u + 16u)

/* Small Types & Enums -------------------------------------------------------------------------- */

typedef enum {
    MON_SORT_UTIL = 0,
    MON_SORT_MEM  = 1,
    MON_SORT_PID  = 2,
    MON_SORT_NAME = 3
} mon_sort_t;

typedef struct {
    bool     json;
    bool     once;
    bool     list;
    bool     samples_set;
    bool     no_color;
    bool     ascii;
    uint32_t interval_ms;
    uint32_t samples;
    double   npu_hz;
    bool     npu_hz_set;
    const char *npu_hz_source;   /* NULL = auto per-device; "cli" or "env" override */
    mon_sort_t sort;
    uint32_t num_uris;
    char     uris[LITENPU_MONITOR_MAX_DEVICES][MON_URI_MAX];
} mon_opts_t;

typedef struct {
    uint32_t pid;
    char     comm[16];
    uint32_t open_fds;
    uint64_t memory_bytes;
    double   memory_pct;
    uint64_t bo_count;
    uint32_t active_jobs;
    double   util_pct;
    double   per_core_util_pct[MON_MAX_CORES];
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint64_t per_core_busy_cycles[MON_MAX_CORES];
} mon_proc_row_t;

typedef struct {
    litenpu_monitor_t     *handle;
    litenpu_monitor_info_t info;
    litenpu_hw_info_t      hw_info;
    double                 npu_hz;
    bool                   npu_hz_estimated;
    const char            *npu_hz_source;
    char                   uri[MON_URI_MAX];
    char                   error[MON_ERROR_MAX];
    bool                   telemetry_ok;
    bool                   have_snapshot;
    litenpu_monitor_snapshot_t snap;
    bool                   prev_valid;
    litenpu_monitor_snapshot_t prev_snap;
    uint64_t               prev_ts_ns;
    uint32_t               prev_num_cores;
    uint64_t               last_ts_ns;
    bool                   rate_valid;
    double                 h2c_rate;
    double                 c2h_rate;
    double                 total_rate;
    bool                   pcie_capacity_valid;
    double                 pcie_capacity_bytes_per_s;
    bool                   link_util_valid;
    double                 link_util_pct;
    double                 h2c_link_util_pct;
    double                 c2h_link_util_pct;
    bool                   util_valid;
    bool                   clock_warning;
    double                 core_util[MON_MAX_CORES];
    double                 overall_util;
    double                 aggregate_util;
    double                 mem_used_pct;
    mon_proc_row_t        *procs;
    uint32_t               num_procs;
    litenpu_monitor_client_t *prev_clients;
    uint32_t               num_prev_clients;
    bool                   proc_baseline_reset;
    double                 hist_h2c_rate[MON_HISTORY_LEN];
    double                 hist_c2h_rate[MON_HISTORY_LEN];
    double                 hist_util[MON_HISTORY_LEN];
    double                 hist_mem[MON_HISTORY_LEN];
    uint32_t               hist_head;
    uint32_t               hist_count;
} mon_device_t;

typedef struct {
    mon_device_t *devs;
    uint32_t      num_devs;
    uint32_t      selected;
    mon_sort_t    sort;
    bool          paused;
    bool          help;
    bool          ascii;
    bool          no_color;
    uint32_t      interval_ms;
    bool          clk_override_valid;
    double        clk_override_hz;
    const char   *clk_override_source;
    uint32_t      sample_seq;
    uint32_t      self_pid;
} mon_app_t;

/* Global Sort Key & Signal Flags (single-threaded process) ------------------------------------- */

static mon_sort_t g_proc_sort_key = MON_SORT_UTIL;
static volatile sig_atomic_t g_quit_signal = 0;
static volatile sig_atomic_t g_resize_flag = 0;

/* Basic Utility Helpers ------------------------------------------------------------------------ */

static uint64_t mono_now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void sleep_ms_interruptible(uint32_t ms)
{
    struct timespec req;
    if (ms == 0u) {
        return;
    }
    req.tv_sec = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((uint64_t)(ms % 1000u) * 1000000ULL);
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
        if (g_quit_signal != 0) {
            return;
        }
    }
}

static double clamp_double(double v, double lo, double hi)
{
    if (!isfinite(v)) {
        return lo;
    }
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static bool parse_u32_strict(const char *s, uint32_t *out, uint32_t min_v, uint32_t max_v)
{
    uint64_t v = 0ULL;
    size_t i = 0u;

    if (s == NULL || s[0] == '\0') {
        return false;
    }
    for (i = 0u; s[i] != '\0'; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        v = v * 10ULL + (uint64_t)(s[i] - '0');
        if (v > 0xFFFFFFFFULL) {
            return false;
        }
    }
    if (v < (uint64_t)min_v || v > (uint64_t)max_v) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_double_positive(const char *s, double *out)
{
    char *end = NULL;
    double v;

    if (s == NULL || s[0] == '\0' || s[0] == ' ' || s[0] == '\t') {
        return false;
    }
    errno = 0;
    v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v <= 0.0) {
        return false;
    }
    *out = v;
    return true;
}

static void sanitize_copy(const char *src, char *dst, size_t cap)
{
    size_t i = 0u;

    if (cap == 0u) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    while (src[i] != '\0' && i + 1u < cap) {
        unsigned char c = (unsigned char)src[i];
        dst[i] = (c >= 0x20u && c <= 0x7eu) ? (char)c : '?';
        ++i;
    }
    dst[i] = '\0';
}

static void copy_str(char *dst, size_t cap, const char *src)
{
    size_t n;
    if (cap == 0u) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static const char *mon_err_symbol(int rc)
{
    switch (rc) {
    case LITENPU_OK:                     return "LITENPU_OK";
    case LITENPU_ERR_NULL_PTR:           return "LITENPU_ERR_NULL_PTR";
    case LITENPU_ERR_ALIGNMENT:          return "LITENPU_ERR_ALIGNMENT";
    case LITENPU_ERR_BAD_MAGIC:          return "LITENPU_ERR_BAD_MAGIC";
    case LITENPU_ERR_BAD_ABI:            return "LITENPU_ERR_BAD_ABI";
    case LITENPU_ERR_PKG_TRUNCATED:      return "LITENPU_ERR_PKG_TRUNCATED";
    case LITENPU_ERR_CRC_MISMATCH:       return "LITENPU_ERR_CRC_MISMATCH";
    case LITENPU_ERR_ARENA_TOO_SMALL:    return "LITENPU_ERR_ARENA_TOO_SMALL";
    case LITENPU_ERR_HW_CAPS_MISMATCH:   return "LITENPU_ERR_HW_CAPS_MISMATCH";
    case LITENPU_ERR_UNSUPPORTED_OP:     return "LITENPU_ERR_UNSUPPORTED_OP";
    case LITENPU_ERR_UNSUPPORTED_DTYPE:  return "LITENPU_ERR_UNSUPPORTED_DTYPE";
    case LITENPU_ERR_HAL_DMA:            return "LITENPU_ERR_HAL_DMA";
    case LITENPU_ERR_HAL_CFG:            return "LITENPU_ERR_HAL_CFG";
    case LITENPU_ERR_HAL_TIMEOUT:        return "LITENPU_ERR_HAL_TIMEOUT";
    case LITENPU_ERR_BOUNDS:             return "LITENPU_ERR_BOUNDS";
    case LITENPU_ERR_IO:                 return "LITENPU_ERR_IO";
    case LITENPU_ERR_JOB_TABLE_FULL:     return "LITENPU_ERR_JOB_TABLE_FULL";
    case LITENPU_ERR_JOB_NOT_FOUND:      return "LITENPU_ERR_JOB_NOT_FOUND";
    case LITENPU_ERR_JOB_BUSY:           return "LITENPU_ERR_JOB_BUSY";
    case LITENPU_ERR_INVALID_ARG:        return "LITENPU_ERR_INVALID_ARG";
    case LITENPU_ERR_NO_MEM:             return "LITENPU_ERR_NO_MEM";
    case LITENPU_ERR_POOL_EXHAUSTED:     return "LITENPU_ERR_POOL_EXHAUSTED";
    case LITENPU_ERR_NOT_FOUND:          return "LITENPU_ERR_NOT_FOUND";
    case LITENPU_ERR_BUSY:               return "LITENPU_ERR_BUSY";
    case LITENPU_ERR_BACKEND:            return "LITENPU_ERR_BACKEND";
    case LITENPU_ERR_CORE_RESET:         return "LITENPU_ERR_CORE_RESET";
    case LITENPU_ERR_BAD_PACKAGE:        return "LITENPU_ERR_BAD_PACKAGE";
    case LITENPU_ERR_BAD_PLAN:           return "LITENPU_ERR_BAD_PLAN";
    case LITENPU_ERR_PLAN_COUNT:         return "LITENPU_ERR_PLAN_COUNT";
    default:                             return "LITENPU_ERR_UNKNOWN";
    }
}

static void format_device_error(char *buf, size_t cap, const char *context, int rc)
{
    if (rc == LITENPU_ERR_UNSUPPORTED_OP) {
        (void)snprintf(buf, cap,
                       "%s: %s (%d): kernel telemetry unsupported; rebuild and load the matching "
                       "litenpu_npu kernel module",
                       context, mon_err_symbol(rc), rc);
    } else {
        (void)snprintf(buf, cap, "%s: %s (%d)", context, mon_err_symbol(rc), rc);
    }
}

static void format_bytes(uint64_t bytes, char *out, size_t cap, bool compact)
{
    static const char *const units[] = { "B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB" };
    double v = (double)bytes;
    size_t u = 0u;

    while (v >= 1024.0 && u < 6u) {
        v /= 1024.0;
        ++u;
    }
    if (u == 0u) {
        (void)snprintf(out, cap, compact ? "%" PRIu64 "B" : "%" PRIu64 " B", bytes);
    } else if (v >= 100.0) {
        (void)snprintf(out, cap, compact ? "%.0f%s" : "%.0f %s", v, units[u]);
    } else if (v >= 10.0) {
        (void)snprintf(out, cap, compact ? "%.1f%s" : "%.1f %s", v, units[u]);
    } else {
        (void)snprintf(out, cap, compact ? "%.2f%s" : "%.2f %s", v, units[u]);
    }
}

static void format_rate(double bps, char *out, size_t cap, bool compact)
{
    static const char *const units[] = { "B/s", "KiB/s", "MiB/s", "GiB/s", "TiB/s" };
    double v;

    if (!isfinite(bps) || bps < 0.0) {
        bps = 0.0;
    }
    v = bps;
    {
        size_t u = 0u;
        while (v >= 1024.0 && u < 4u) {
            v /= 1024.0;
            ++u;
        }
        if (u == 0u) {
            (void)snprintf(out, cap, compact ? "%.0f%s" : "%.0f %s", v, units[u]);
        } else if (v >= 100.0) {
            (void)snprintf(out, cap, compact ? "%.0f%s" : "%.0f %s", v, units[u]);
        } else if (v >= 10.0) {
            (void)snprintf(out, cap, compact ? "%.1f%s" : "%.1f %s", v, units[u]);
        } else {
            (void)snprintf(out, cap, compact ? "%.2f%s" : "%.2f %s", v, units[u]);
        }
    }
}

static void format_pct_compact(double pct, char *out, size_t cap)
{
    if (!isfinite(pct) || pct < 0.0) {
        pct = 0.0;
    }
    if (pct > 0.0 && pct < 10.0) {
        (void)snprintf(out, cap, "%.2f%%", pct);
    } else {
        (void)snprintf(out, cap, "%.1f%%", pct);
    }
}

static void format_npu_hz(double hz, char *out, size_t cap)
{
    if (!isfinite(hz) || hz <= 0.0) {
        (void)snprintf(out, cap, "invalid");
        return;
    }
    if (hz >= 1000000.0) {
        double mhz = hz / 1000000.0;
        if (mhz >= 10.0) {
            (void)snprintf(out, cap, "%.0f MHz", mhz);
        } else {
            (void)snprintf(out, cap, "%.1f MHz", mhz);
        }
    } else if (hz >= 1000.0) {
        (void)snprintf(out, cap, "%.1f kHz", hz / 1000.0);
    } else {
        (void)snprintf(out, cap, "%.0f Hz", hz);
    }
}

static const char *sort_name(mon_sort_t s)
{
    switch (s) {
    case MON_SORT_MEM:  return "mem";
    case MON_SORT_PID:  return "pid";
    case MON_SORT_NAME: return "name";
    case MON_SORT_UTIL:
    default:            return "util";
    }
}

static const char *bus_type_str(uint32_t bus)
{
    switch (bus) {
    case LITENPU_MONITOR_BUS_PCI:      return "pci";
    case LITENPU_MONITOR_BUS_PLATFORM: return "platform";
    default:                           return "unknown";
    }
}

static uint32_t effective_bus_type(const mon_device_t *d)
{
    if (d->info.bus_type != (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN) {
        return d->info.bus_type;
    }
    if (d->have_snapshot) {
        return d->snap.bus_type;
    }
    return (uint32_t)LITENPU_MONITOR_BUS_UNKNOWN;
}

static bool format_link_desc(const mon_device_t *d, char *out, size_t cap)
{
    uint32_t bus = effective_bus_type(d);

    if (bus != (uint32_t)LITENPU_MONITOR_BUS_PCI) {
        if (bus == (uint32_t)LITENPU_MONITOR_BUS_PLATFORM) {
            (void)snprintf(out, cap, "N/A (platform bus)");
        } else {
            (void)snprintf(out, cap, "N/A (unknown bus)");
        }
        return false;
    }
    if (d->info.pci_link_speed_mts == 0u || d->info.pci_link_width == 0u) {
        (void)snprintf(out, cap, "N/A (link info unknown)");
        return false;
    }
    if (d->info.pci_link_speed_mts >= 1000u) {
        (void)snprintf(out, cap, "%.1f GT/s x%u",
                       (double)d->info.pci_link_speed_mts / 1000.0, d->info.pci_link_width);
    } else {
        (void)snprintf(out, cap, "%u MT/s x%u",
                       d->info.pci_link_speed_mts, d->info.pci_link_width);
    }
    if (d->info.pci_max_link_width > 0u) {
        bool speed_differs = (d->info.pci_max_link_speed_mts > 0u &&
                              d->info.pci_max_link_speed_mts != d->info.pci_link_speed_mts);
        if (speed_differs) {
            size_t cur = strlen(out);
            if (d->info.pci_max_link_speed_mts >= 1000u) {
                (void)snprintf(out + cur, cur < cap ? cap - cur : 0u,
                               " (max %.1f GT/s x%u)",
                               (double)d->info.pci_max_link_speed_mts / 1000.0,
                               d->info.pci_max_link_width);
            } else {
                (void)snprintf(out + cur, cur < cap ? cap - cur : 0u,
                               " (max %u MT/s x%u)",
                               d->info.pci_max_link_speed_mts,
                               d->info.pci_max_link_width);
            }
        } else {
            size_t cur = strlen(out);
            (void)snprintf(out + cur, cur < cap ? cap - cur : 0u,
                           " (max x%u)", d->info.pci_max_link_width);
        }
    } else if (d->info.pci_max_link_speed_mts > d->info.pci_link_speed_mts) {
        size_t cur = strlen(out);
        if (d->info.pci_max_link_speed_mts >= 1000u) {
            (void)snprintf(out + cur, cur < cap ? cap - cur : 0u,
                           " (max %.1f GT/s)",
                           (double)d->info.pci_max_link_speed_mts / 1000.0);
        } else {
            (void)snprintf(out + cur, cur < cap ? cap - cur : 0u,
                           " (max %u MT/s)", d->info.pci_max_link_speed_mts);
        }
    }
    return true;
}

/* History & Process Sorting -------------------------------------------------------------------- */

static void update_pcie_capacity(mon_device_t *d)
{
    uint32_t bus = effective_bus_type(d);
    double cap;

    d->pcie_capacity_valid = false;
    d->pcie_capacity_bytes_per_s = 0.0;
    if (bus != (uint32_t)LITENPU_MONITOR_BUS_PCI) {
        return;
    }
    if (d->info.pci_link_speed_mts == 0u || d->info.pci_link_width == 0u) {
        return;
    }
    cap = ((double)d->info.pci_link_speed_mts * 1.0e6 / 8.0) *
          (double)d->info.pci_link_width;
    if (isfinite(cap) && cap > 0.0) {
        d->pcie_capacity_valid = true;
        d->pcie_capacity_bytes_per_s = cap;
    }
}

static void push_history(mon_device_t *d, double h2c_rate, double c2h_rate, double util, double mem)
{
    d->hist_h2c_rate[d->hist_head] = h2c_rate;
    d->hist_c2h_rate[d->hist_head] = c2h_rate;
    d->hist_util[d->hist_head] = util;
    d->hist_mem[d->hist_head] = mem;
    d->hist_head = (d->hist_head + 1u) % MON_HISTORY_LEN;
    if (d->hist_count < MON_HISTORY_LEN) {
        d->hist_count += 1u;
    }
}

static double hist_get_from_newest(const double *ring, uint32_t head, uint32_t count, uint32_t age)
{
    uint32_t idx;
    if (age >= count) {
        return 0.0;
    }
    idx = (head + MON_HISTORY_LEN - 1u - age) % MON_HISTORY_LEN;
    return ring[idx];
}

static int cmp_u32_asc(uint32_t a, uint32_t b)
{
    if (a < b) {
        return -1;
    }
    if (a > b) {
        return 1;
    }
    return 0;
}

static int cmp_u64_desc(uint64_t a, uint64_t b)
{
    if (a > b) {
        return -1;
    }
    if (a < b) {
        return 1;
    }
    return 0;
}

static int cmp_double_desc(double a, double b)
{
    if (a > b) {
        return -1;
    }
    if (a < b) {
        return 1;
    }
    return 0;
}

static int proc_row_cmp(const void *pa, const void *pb)
{
    const mon_proc_row_t *a = (const mon_proc_row_t *)pa;
    const mon_proc_row_t *b = (const mon_proc_row_t *)pb;
    int r;

    switch (g_proc_sort_key) {
    case MON_SORT_MEM:
        r = cmp_u64_desc(a->memory_bytes, b->memory_bytes);
        if (r != 0) {
            return r;
        }
        r = cmp_double_desc(a->util_pct, b->util_pct);
        if (r != 0) {
            return r;
        }
        return cmp_u32_asc(a->pid, b->pid);
    case MON_SORT_PID:
        return cmp_u32_asc(a->pid, b->pid);
    case MON_SORT_NAME:
        r = strcmp(a->comm, b->comm);
        if (r != 0) {
            return r;
        }
        return cmp_u32_asc(a->pid, b->pid);
    case MON_SORT_UTIL:
    default:
        r = cmp_double_desc(a->util_pct, b->util_pct);
        if (r != 0) {
            return r;
        }
        r = cmp_u64_desc(a->memory_bytes, b->memory_bytes);
        if (r != 0) {
            return r;
        }
        return cmp_u32_asc(a->pid, b->pid);
    }
}

static void sort_device_procs(mon_device_t *d, mon_sort_t sort)
{
    if (d->procs == NULL || d->num_procs < 2u) {
        return;
    }
    g_proc_sort_key = sort;
    qsort(d->procs, d->num_procs, sizeof(d->procs[0]), proc_row_cmp);
}

/* Device State & Sampling ---------------------------------------------------------------------- */

static void reset_baselines(mon_device_t *d, bool clear_history)
{
    free(d->prev_clients);
    d->prev_clients = NULL;
    d->num_prev_clients = 0u;
    d->proc_baseline_reset = true;
    d->prev_valid = false;
    d->prev_ts_ns = 0ULL;
    d->prev_num_cores = 0u;
    d->rate_valid = false;
    d->h2c_rate = 0.0;
    d->c2h_rate = 0.0;
    d->total_rate = 0.0;
    d->link_util_valid = false;
    d->link_util_pct = 0.0;
    d->h2c_link_util_pct = 0.0;
    d->c2h_link_util_pct = 0.0;
    d->util_valid = false;
    d->clock_warning = false;
    d->overall_util = 0.0;
    d->aggregate_util = 0.0;
    for (uint32_t c = 0u; c < MON_MAX_CORES; ++c) {
        d->core_util[c] = 0.0;
    }
    if (d->procs != NULL) {
        for (uint32_t i = 0u; i < d->num_procs; ++i) {
            d->procs[i].util_pct = 0.0;
            for (uint32_t c = 0u; c < MON_MAX_CORES; ++c) {
                d->procs[i].per_core_util_pct[c] = 0.0;
            }
        }
    }
    if (clear_history) {
        memset(d->hist_h2c_rate, 0, sizeof(d->hist_h2c_rate));
        memset(d->hist_c2h_rate, 0, sizeof(d->hist_c2h_rate));
        memset(d->hist_util, 0, sizeof(d->hist_util));
        memset(d->hist_mem, 0, sizeof(d->hist_mem));
        d->hist_head = 0u;
        d->hist_count = 0u;
    }
}

static void clear_process_state(mon_device_t *d)
{
    free(d->procs);
    d->procs = NULL;
    d->num_procs = 0u;
    free(d->prev_clients);
    d->prev_clients = NULL;
    d->num_prev_clients = 0u;
    d->proc_baseline_reset = true;
}

static void free_device(mon_device_t *d)
{
    if (d == NULL) {
        return;
    }
    if (d->handle != NULL) {
        litenpu_monitor_close(d->handle);
        d->handle = NULL;
    }
    free(d->procs);
    d->procs = NULL;
    d->num_procs = 0u;
    free(d->prev_clients);
    d->prev_clients = NULL;
    d->num_prev_clients = 0u;
}

static void free_app(mon_app_t *app)
{
    if (app == NULL) {
        return;
    }
    if (app->devs != NULL) {
        for (uint32_t i = 0u; i < app->num_devs; ++i) {
            free_device(&app->devs[i]);
        }
        free(app->devs);
        app->devs = NULL;
    }
    free(app);
}

static bool client_in_prev(const litenpu_monitor_client_t *prev, uint32_t count, uint32_t pid,
                           uint32_t *idx_out)
{
    for (uint32_t i = 0u; i < count; ++i) {
        if (prev[i].pid == pid) {
            if (idx_out != NULL) {
                *idx_out = i;
            }
            return true;
        }
    }
    return false;
}

static void sample_device(mon_device_t *d, uint32_t self_pid, mon_sort_t sort)
{
    litenpu_monitor_snapshot_t snap;
    int rc;
    double npu_hz;
    uint32_t nc = 0u;
    uint64_t ts_ns;
    uint32_t client_total = 0u;
    uint32_t clients_n = 0u;
    litenpu_monitor_client_t *clients = NULL;
    bool clients_ok = false;

    npu_hz = d->npu_hz;
    memset(&snap, 0, sizeof(snap));
    rc = litenpu_monitor_query(d->handle, &snap);
    if (rc != LITENPU_OK) {
        format_device_error(d->error, sizeof(d->error), "telemetry query failed", rc);
        d->telemetry_ok = false;
        d->rate_valid = false;
        d->h2c_rate = 0.0;
        d->c2h_rate = 0.0;
        d->total_rate = 0.0;
        d->link_util_valid = false;
        d->link_util_pct = 0.0;
        d->h2c_link_util_pct = 0.0;
        d->c2h_link_util_pct = 0.0;
        d->util_valid = false;
        d->clock_warning = false;
        d->overall_util = 0.0;
        d->aggregate_util = 0.0;
        for (uint32_t c = 0u; c < MON_MAX_CORES; ++c) {
            d->core_util[c] = 0.0;
        }
        clear_process_state(d);
        push_history(d, 0.0, 0.0, 0.0, d->have_snapshot ? d->mem_used_pct : 0.0);
        return;
    }

    d->error[0] = '\0';
    d->telemetry_ok = true;
    d->snap = snap;
    d->have_snapshot = true;
    (void)litenpu_monitor_get_info(d->handle, &d->info);
    update_pcie_capacity(d);

    nc = snap.num_cores;
    if (nc == 0u) {
        nc = d->info.num_cores;
    }
    if (nc > MON_MAX_CORES) {
        nc = MON_MAX_CORES;
    }
    ts_ns = (snap.timestamp_ns != 0ULL) ? snap.timestamp_ns : mono_now_ns();
    d->last_ts_ns = ts_ns;

    /* Query clients (count-only then full). */
    rc = litenpu_monitor_query_clients(d->handle, NULL, 0u, &client_total);
    if (rc == LITENPU_OK) {
        clients_ok = true;
        if (client_total > 0u) {
            uint32_t cap = (client_total > MON_CLIENT_CAP) ? MON_CLIENT_CAP : client_total;
            clients = (litenpu_monitor_client_t *)calloc(cap, sizeof(*clients));
            if (clients == NULL) {
                clients_ok = false;
                if (d->error[0] == '\0') {
                    copy_str(d->error, sizeof(d->error), "client query failed: out of memory");
                }
            } else {
                uint32_t total2 = 0u;
                rc = litenpu_monitor_query_clients(d->handle, clients, cap, &total2);
                if (rc != LITENPU_OK) {
                    clients_ok = false;
                    free(clients);
                    clients = NULL;
                    if (d->error[0] == '\0') {
                        format_device_error(d->error, sizeof(d->error),
                                            "client query failed", rc);
                    }
                } else {
                    clients_n = (total2 < cap) ? total2 : cap;
                }
            }
        }
    } else {
        if (d->error[0] == '\0') {
            format_device_error(d->error, sizeof(d->error), "client query failed", rc);
        }
    }
    if (!clients_ok) {
        clear_process_state(d);
    }

    {
        bool reset = !d->prev_valid;
        double dt = 0.0;

        if (!reset) {
            if (ts_ns <= d->prev_ts_ns) {
                reset = true;
            } else {
                dt = (double)(ts_ns - d->prev_ts_ns) / 1.0e9;
                if (!(dt > 0.0) || dt > MON_MAX_PAUSE_SEC) {
                    reset = true;
                }
            }
        }
        if (!reset) {
            if (snap.h2c_bytes < d->prev_snap.h2c_bytes ||
                snap.c2h_bytes < d->prev_snap.c2h_bytes ||
                snap.submitted_jobs < d->prev_snap.submitted_jobs ||
                snap.completed_jobs < d->prev_snap.completed_jobs ||
                snap.failed_jobs < d->prev_snap.failed_jobs ||
                nc != d->prev_num_cores) {
                reset = true;
            }
        }
        if (!reset) {
            for (uint32_t c = 0u; c < nc; ++c) {
                if (snap.cores[c].busy_cycles < d->prev_snap.cores[c].busy_cycles ||
                    snap.cores[c].completed_jobs < d->prev_snap.cores[c].completed_jobs) {
                    reset = true;
                    break;
                }
            }
        }

        d->mem_used_pct = (snap.mem_total_bytes > 0ULL)
            ? ((double)snap.mem_used_bytes / (double)snap.mem_total_bytes) * 100.0
            : 0.0;
        d->mem_used_pct = clamp_double(d->mem_used_pct, 0.0, 100.0);

        bool compute_deltas = !reset;

        if (reset) {
            d->rate_valid = false;
            d->h2c_rate = 0.0;
            d->c2h_rate = 0.0;
            d->total_rate = 0.0;
            d->link_util_valid = false;
            d->link_util_pct = 0.0;
            d->h2c_link_util_pct = 0.0;
            d->c2h_link_util_pct = 0.0;
            d->util_valid = false;
            d->clock_warning = false;
            d->overall_util = 0.0;
            d->aggregate_util = 0.0;
            for (uint32_t c = 0u; c < MON_MAX_CORES; ++c) {
                d->core_util[c] = 0.0;
            }
        } else {
            uint64_t dh2c = snap.h2c_bytes - d->prev_snap.h2c_bytes;
            uint64_t dc2h = snap.c2h_bytes - d->prev_snap.c2h_bytes;
            d->h2c_rate = (double)dh2c / dt;
            d->c2h_rate = (double)dc2h / dt;
            d->total_rate = d->h2c_rate + d->c2h_rate;
            d->rate_valid = true;

            if (d->pcie_capacity_valid && d->pcie_capacity_bytes_per_s > 0.0) {
                double h2c_util = d->h2c_rate / d->pcie_capacity_bytes_per_s * 100.0;
                double c2h_util = d->c2h_rate / d->pcie_capacity_bytes_per_s * 100.0;
                d->h2c_link_util_pct = clamp_double(h2c_util, 0.0, 100.0);
                d->c2h_link_util_pct = clamp_double(c2h_util, 0.0, 100.0);
                d->link_util_pct = (d->h2c_link_util_pct >= d->c2h_link_util_pct)
                    ? d->h2c_link_util_pct : d->c2h_link_util_pct;
                d->link_util_valid = true;
            } else {
                d->link_util_valid = false;
                d->link_util_pct = 0.0;
                d->h2c_link_util_pct = 0.0;
                d->c2h_link_util_pct = 0.0;
            }

            if (isfinite(npu_hz) && npu_hz > 0.0 && nc > 0u) {
                double raw_sum = 0.0;
                double clamped_sum = 0.0;
                bool over = false;
                double cycles_per_pct = dt * npu_hz;
                for (uint32_t c = 0u; c < nc; ++c) {
                    uint64_t db = snap.cores[c].busy_cycles - d->prev_snap.cores[c].busy_cycles;
                    double raw = ((double)db / cycles_per_pct) * 100.0;
                    if (!isfinite(raw) || raw < 0.0) {
                        raw = 0.0;
                    }
                    if (raw > 100.0) {
                        over = true;
                    }
                    d->core_util[c] = clamp_double(raw, 0.0, 100.0);
                    raw_sum += raw;
                    clamped_sum += d->core_util[c];
                }
                for (uint32_t c = nc; c < MON_MAX_CORES; ++c) {
                    d->core_util[c] = 0.0;
                }
                if ((raw_sum / (double)nc) > 100.0) {
                    over = true;
                }
                d->clock_warning = over;
                d->overall_util = clamp_double(clamped_sum / (double)nc, 0.0, 100.0);
                d->aggregate_util = clamp_double(clamped_sum, 0.0, (double)nc * 100.0);
                d->util_valid = true;
            } else {
                d->util_valid = false;
                d->clock_warning = false;
                d->overall_util = 0.0;
                d->aggregate_util = 0.0;
                for (uint32_t c = 0u; c < MON_MAX_CORES; ++c) {
                    d->core_util[c] = 0.0;
                }
            }
        }

        if (clients_ok) {
            uint32_t filtered = 0u;
            for (uint32_t i = 0u; i < clients_n; ++i) {
                if (clients[i].pid != self_pid) {
                    filtered += 1u;
                }
            }
            mon_proc_row_t *rows = NULL;
            litenpu_monitor_client_t *new_prev = NULL;
            if (filtered > 0u) {
                rows = (mon_proc_row_t *)calloc(filtered, sizeof(*rows));
                new_prev = (litenpu_monitor_client_t *)calloc(filtered, sizeof(*new_prev));
                if (rows == NULL || new_prev == NULL) {
                    free(rows);
                    free(new_prev);
                    rows = NULL;
                    new_prev = NULL;
                    filtered = 0u;
                    d->proc_baseline_reset = true;
                    if (d->error[0] == '\0') {
                        copy_str(d->error, sizeof(d->error),
                                 "process query failed: out of memory");
                    }
                }
            }
            if (rows != NULL || filtered == 0u) {
                uint32_t nrows = 0u;
                uint32_t nprev = 0u;
                for (uint32_t i = 0u; i < clients_n; ++i) {
                    const litenpu_monitor_client_t *c = &clients[i];
                    mon_proc_row_t *r;
                    uint32_t prev_idx = 0u;
                    bool have_prev = false;

                    if (c->pid == self_pid) {
                        continue;
                    }
                    if (rows == NULL) {
                        break;
                    }
                    r = &rows[nrows];
                    memset(r, 0, sizeof(*r));
                    r->pid = c->pid;
                    sanitize_copy(c->comm, r->comm, sizeof(r->comm));
                    if (r->comm[0] == '\0') {
                        copy_str(r->comm, sizeof(r->comm), "?");
                    }
                    r->open_fds = c->open_fds;
                    r->memory_bytes = c->memory_bytes;
                    r->memory_pct = (snap.mem_total_bytes > 0ULL)
                        ? ((double)c->memory_bytes / (double)snap.mem_total_bytes) * 100.0
                        : 0.0;
                    r->memory_pct = clamp_double(r->memory_pct, 0.0, 100.0);
                    r->bo_count = c->bo_count;
                    r->active_jobs = c->active_jobs;
                    r->submitted_jobs = c->submitted_jobs;
                    r->completed_jobs = c->completed_jobs;
                    r->failed_jobs = c->failed_jobs;
                    if (compute_deltas && !d->proc_baseline_reset &&
                        d->prev_clients != NULL) {
                        have_prev = client_in_prev(d->prev_clients, d->num_prev_clients,
                                                   c->pid, &prev_idx);
                    }
                    for (uint32_t core = 0u; core < MON_MAX_CORES; ++core) {
                        uint64_t cur = c->per_core_busy_cycles[core];
                        r->per_core_busy_cycles[core] = cur;
                        double putil = 0.0;
                        if (compute_deltas && !d->proc_baseline_reset && have_prev &&
                            core < nc && npu_hz > 0.0 && isfinite(npu_hz) && dt > 0.0) {
                            uint64_t pv = d->prev_clients[prev_idx]
                                              .per_core_busy_cycles[core];
                            uint64_t delta = (cur >= pv) ? (cur - pv) : (uint64_t)0;
                            double raw = ((double)delta / (dt * npu_hz)) * 100.0;
                            if (!isfinite(raw) || raw < 0.0) {
                                raw = 0.0;
                            }
                            putil = clamp_double(raw, 0.0, 100.0);
                        }
                        r->per_core_util_pct[core] = (core < nc) ? putil : 0.0;
                    }
                    {
                        double sum = 0.0;
                        if (compute_deltas && !d->proc_baseline_reset && nc > 0u) {
                            for (uint32_t core = 0u; core < nc; ++core) {
                                sum += r->per_core_util_pct[core];
                            }
                            r->util_pct = clamp_double(sum / (double)nc, 0.0, 100.0);
                        } else {
                            r->util_pct = 0.0;
                        }
                    }
                    if (new_prev != NULL) {
                        new_prev[nprev] = *c;
                        nprev += 1u;
                    }
                    nrows += 1u;
                }
                free(d->procs);
                d->procs = rows;
                d->num_procs = nrows;
                free(d->prev_clients);
                d->prev_clients = new_prev;
                d->num_prev_clients = nprev;
                d->proc_baseline_reset = false;
            }
        }

        if (reset) {
            d->prev_snap = snap;
            d->prev_ts_ns = ts_ns;
            d->prev_num_cores = nc;
            d->prev_valid = true;
            push_history(d, 0.0, 0.0, 0.0, d->mem_used_pct);
        } else {
            d->prev_snap = snap;
            d->prev_ts_ns = ts_ns;
            d->prev_num_cores = nc;
            d->prev_valid = true;
            push_history(d,
                         d->rate_valid ? d->h2c_rate : 0.0,
                         d->rate_valid ? d->c2h_rate : 0.0,
                         d->util_valid ? d->overall_util : 0.0,
                         d->mem_used_pct);
        }
    }

    free(clients);
    sort_device_procs(d, sort);
}

static void sample_all(mon_app_t *app)
{
    for (uint32_t i = 0u; i < app->num_devs; ++i) {
        sample_device(&app->devs[i], app->self_pid, app->sort);
    }
    app->sample_seq += 1u;
}

static void resolve_device_clock(mon_device_t *d, const mon_app_t *app)
{
    if (app->clk_override_valid && app->clk_override_source != NULL) {
        d->npu_hz = app->clk_override_hz;
        d->npu_hz_estimated = false;
        d->npu_hz_source = app->clk_override_source;
        return;
    }
    if ((d->hw_info.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID) != 0u &&
        d->hw_info.npu_clk_hz > 0ULL) {
        d->npu_hz = (double)d->hw_info.npu_clk_hz;
        d->npu_hz_estimated = false;
        d->npu_hz_source = "hw-info";
        return;
    }
    d->npu_hz = MON_DEFAULT_NPU_HZ;
    d->npu_hz_estimated = true;
    d->npu_hz_source = "assumed";
    {
        char uri_s[MON_URI_MAX];
        sanitize_copy(d->uri, uri_s, sizeof(uri_s));
        fprintf(stderr,
                "litenpu_monitor: warning: %s: NPU clock unavailable from hardware info; "
                "assuming 100 MHz (assumed; pass --npu-hz <Hz> or set LITENPU_NPU_HZ)\n",
                uri_s);
    }
}

/* Top-level JSON compatibility summary: mirrors the first device when devices exist. */
static void compute_app_clock_summary(const mon_app_t *app, double *hz_out,
                                      bool *estimated_out, const char **source_out,
                                      bool *mixed_out)
{
    *mixed_out = false;
    if (app->num_devs > 0u && app->devs[0].npu_hz_source != NULL) {
        const mon_device_t *d0 = &app->devs[0];
        *hz_out = d0->npu_hz;
        *estimated_out = d0->npu_hz_estimated;
        *source_out = d0->npu_hz_source;
        for (uint32_t i = 1u; i < app->num_devs; ++i) {
            const mon_device_t *d = &app->devs[i];
            if (d->npu_hz != d0->npu_hz ||
                d->npu_hz_estimated != d0->npu_hz_estimated ||
                d->npu_hz_source == NULL ||
                strcmp(d->npu_hz_source, d0->npu_hz_source) != 0) {
                *mixed_out = true;
                break;
            }
        }
        return;
    }
    if (app->clk_override_valid && app->clk_override_source != NULL) {
        *hz_out = app->clk_override_hz;
        *estimated_out = false;
        *source_out = app->clk_override_source;
        return;
    }
    *hz_out = MON_DEFAULT_NPU_HZ;
    *estimated_out = true;
    *source_out = "assumed";
}

/* Device Opening ------------------------------------------------------------------------------- */

static bool open_one_device(mon_app_t *app, const char *uri, bool warn_failure)
{
    litenpu_monitor_t *handle = NULL;
    litenpu_monitor_info_t info;
    litenpu_hw_info_t hw_info;
    int rc;

    if (uri == NULL || uri[0] == '\0') {
        return false;
    }
    rc = litenpu_monitor_open(uri, &handle);
    if (rc != LITENPU_OK || handle == NULL) {
        if (warn_failure) {
            char msg[MON_ERROR_MAX];
            char context[320];
            (void)snprintf(context, sizeof(context), "failed to open '%s'", uri);
            format_device_error(msg, sizeof(msg), context, rc);
            fprintf(stderr, "litenpu_monitor: warning: %s\n", msg);
        }
        if (handle != NULL) {
            litenpu_monitor_close(handle);
        }
        return false;
    }
    memset(&info, 0, sizeof(info));
    rc = litenpu_monitor_get_info(handle, &info);
    if (rc != LITENPU_OK) {
        if (warn_failure) {
            char msg[MON_ERROR_MAX];
            char context[320];
            (void)snprintf(context, sizeof(context), "failed to query info for '%s'", uri);
            format_device_error(msg, sizeof(msg), context, rc);
            fprintf(stderr, "litenpu_monitor: warning: %s\n", msg);
        }
        litenpu_monitor_close(handle);
        return false;
    }
    if (app->num_devs >= LITENPU_MONITOR_MAX_DEVICES) {
        litenpu_monitor_close(handle);
        return false;
    }
    memset(&hw_info, 0, sizeof(hw_info));
    rc = litenpu_monitor_get_hw_info(handle, &hw_info);
    if (rc != LITENPU_OK) {
        memset(&hw_info, 0, sizeof(hw_info));
    }
    {
        mon_device_t *d = &app->devs[app->num_devs];
        memset(d, 0, sizeof(*d));
        d->handle = handle;
        d->info = info;
        d->hw_info = hw_info;
        if (info.uri[0] != '\0') {
            copy_str(d->uri, sizeof(d->uri), info.uri);
        } else {
            copy_str(d->uri, sizeof(d->uri), uri);
        }
        update_pcie_capacity(d);
        resolve_device_clock(d, app);
        app->num_devs += 1u;
    }
    return true;
}

static bool open_devices(mon_app_t *app, const mon_opts_t *opts)
{
    bool any = false;

    if (opts->num_uris > 0u) {
        for (uint32_t i = 0u; i < opts->num_uris; ++i) {
            if (open_one_device(app, opts->uris[i], true)) {
                any = true;
            }
        }
    } else {
        const char *env = getenv("LITENPU_DEVICE_URI");
        if (env != NULL && env[0] != '\0') {
            any = open_one_device(app, env, true);
        } else {
            litenpu_monitor_device_desc_t descs[LITENPU_MONITOR_MAX_DEVICES];
            uint32_t count = 0u;
            int rc = litenpu_monitor_list_devices(descs, LITENPU_MONITOR_MAX_DEVICES, &count);
            if (rc == LITENPU_OK && count > 0u) {
                uint32_t n = (count < LITENPU_MONITOR_MAX_DEVICES)
                    ? count : LITENPU_MONITOR_MAX_DEVICES;
                if (count > LITENPU_MONITOR_MAX_DEVICES) {
                    fprintf(stderr,
                            "litenpu_monitor: warning: %u devices enumerated; using first %u.\n",
                            count, n);
                }
                for (uint32_t i = 0u; i < n; ++i) {
                    if (open_one_device(app, descs[i].uri, true)) {
                        any = true;
                    }
                }
            } else {
                any = open_one_device(app, "npu://0", true);
            }
        }
    }
    if (!any || app->num_devs == 0u) {
        fprintf(stderr, "litenpu_monitor: error: no LiteNPU device could be opened.\n");
        return false;
    }
    return true;
}

/* JSON Output ---------------------------------------------------------------------------------- */

static void json_print_string(FILE *f, const char *s)
{
    const unsigned char *p = (const unsigned char *)((s != NULL) ? s : "");
    fputc('"', f);
    for (; *p != '\0'; ++p) {
        unsigned char c = *p;
        if (c == '"') {
            fputs("\\\"", f);
        } else if (c == '\\') {
            fputs("\\\\", f);
        } else if (c >= 0x20u && c <= 0x7eu) {
            fputc((int)c, f);
        } else {
            fputc('?', f);
        }
    }
    fputc('"', f);
}

static void json_print_double(FILE *f, double v)
{
    if (!isfinite(v)) {
        v = 0.0;
    }
    fprintf(f, "%.6f", v);
}

static void json_print_hz(FILE *f, double hz)
{
    if (isfinite(hz) && fabs(hz - floor(hz)) < 1.0e-9 && hz < 1.0e15) {
        fprintf(f, "%.0f", hz);
    } else {
        json_print_double(f, hz);
    }
}

static void emit_json(const mon_app_t *app, const mon_opts_t *opts, uint32_t samples_taken)
{
    uint64_t top_ts = 0ULL;
    double top_hz;
    bool top_estimated;
    const char *top_source;
    bool top_mixed;

    compute_app_clock_summary(app, &top_hz, &top_estimated, &top_source, &top_mixed);
    (void)top_source;
    (void)top_mixed;
    for (uint32_t i = 0u; i < app->num_devs; ++i) {
        if (app->devs[i].last_ts_ns > top_ts) {
            top_ts = app->devs[i].last_ts_ns;
        }
    }
    if (top_ts == 0ULL) {
        top_ts = mono_now_ns();
    }

    fputs("{\n", stdout);
    fprintf(stdout, "  \"schema_version\": 2,\n");
    fprintf(stdout, "  \"interval_ms\": %" PRIu32 ",\n", opts->interval_ms);
    fprintf(stdout, "  \"samples\": %" PRIu32 ",\n", samples_taken);
    fputs("  \"npu_hz\": ", stdout);
    json_print_hz(stdout, top_hz);
    fprintf(stdout, ",\n  \"npu_hz_estimated\": %s,\n",
            top_estimated ? "true" : "false");
    fprintf(stdout, "  \"timestamp_ns\": %" PRIu64 ",\n", top_ts);
    fputs("  \"devices\": [", stdout);

    for (uint32_t di = 0u; di < app->num_devs; ++di) {
        const mon_device_t *d = &app->devs[di];
        const litenpu_monitor_info_t *info = &d->info;
        const litenpu_monitor_snapshot_t *snap = &d->snap;
        uint32_t nc = info->num_cores;
        uint32_t eff_bus = effective_bus_type(d);

        if (di > 0u) {
            fputc(',', stdout);
        }
        fputs("\n    {\n", stdout);
        fputs("      \"uri\": ", stdout);
        json_print_string(stdout, d->uri);
        fputs(",\n      \"name\": ", stdout);
        json_print_string(stdout, info->name);
        fputs(",\n      \"pci_bdf\": ", stdout);
        json_print_string(stdout, info->pci_bdf);
        fputs(",\n      \"bus_type\": ", stdout);
        json_print_string(stdout, bus_type_str(eff_bus));
        fprintf(stdout, ",\n      \"dev_index\": %" PRIu32, info->dev_index);
        fputs(",\n      \"npu_hz\": ", stdout);
        json_print_hz(stdout, d->npu_hz);
        fprintf(stdout, ",\n      \"npu_hz_estimated\": %s",
                d->npu_hz_estimated ? "true" : "false");
        fputs(",\n      \"npu_hz_source\": ", stdout);
        json_print_string(stdout, (d->npu_hz_source != NULL) ? d->npu_hz_source : "assumed");
        fprintf(stdout, ",\n      \"num_cores\": %" PRIu32, info->num_cores);
        fprintf(stdout, ",\n      \"tile_m\": %" PRIu32, info->tile_m);
        fprintf(stdout, ",\n      \"tile_n\": %" PRIu32, info->tile_n);
        fprintf(stdout, ",\n      \"tile_k\": %" PRIu32, info->tile_k);
        fprintf(stdout, ",\n      \"mem_is_device_local\": %u",
                (info->mem_is_device_local != 0u) ? 1u : 0u);
        fprintf(stdout, ",\n      \"pci_link_speed_mts\": %" PRIu32, info->pci_link_speed_mts);
        fprintf(stdout, ",\n      \"pci_link_width\": %" PRIu32, info->pci_link_width);
        fprintf(stdout, ",\n      \"pci_max_link_speed_mts\": %" PRIu32,
                info->pci_max_link_speed_mts);
        fprintf(stdout, ",\n      \"pci_max_link_width\": %" PRIu32, info->pci_max_link_width);
        fprintf(stdout, ",\n      \"memory_total_bytes\": %" PRIu64 ",\n",
                d->have_snapshot ? snap->mem_total_bytes : (uint64_t)0);
        fprintf(stdout, "      \"memory_used_bytes\": %" PRIu64 ",\n",
                d->have_snapshot ? snap->mem_used_bytes : (uint64_t)0);
        fprintf(stdout, "      \"memory_free_bytes\": %" PRIu64 ",\n",
                d->have_snapshot ? snap->mem_free_bytes : (uint64_t)0);
        fputs("      \"memory_used_pct\": ", stdout);
        json_print_double(stdout, d->have_snapshot ? clamp_double(d->mem_used_pct, 0.0, 100.0) : 0.0);
        fputs(",\n      \"h2c_bytes_per_s\": ", stdout);
        json_print_double(stdout, d->rate_valid ? d->h2c_rate : 0.0);
        fputs(",\n      \"c2h_bytes_per_s\": ", stdout);
        json_print_double(stdout, d->rate_valid ? d->c2h_rate : 0.0);
        fputs(",\n      \"pcie_bytes_per_s\": ", stdout);
        json_print_double(stdout, d->rate_valid ? d->total_rate : 0.0);
        fputs(",\n      \"pcie_link_capacity_bytes_per_s\": ", stdout);
        if (d->pcie_capacity_valid) {
            json_print_double(stdout, d->pcie_capacity_bytes_per_s);
        } else {
            fputs("null", stdout);
        }
        fputs(",\n      \"pcie_link_util_pct\": ", stdout);
        if (d->rate_valid && d->link_util_valid) {
            json_print_double(stdout, clamp_double(d->link_util_pct, 0.0, 100.0));
        } else {
            fputs("null", stdout);
        }
        fputs(",\n      \"h2c_link_util_pct\": ", stdout);
        if (d->rate_valid && d->link_util_valid) {
            json_print_double(stdout, clamp_double(d->h2c_link_util_pct, 0.0, 100.0));
        } else {
            fputs("null", stdout);
        }
        fputs(",\n      \"c2h_link_util_pct\": ", stdout);
        if (d->rate_valid && d->link_util_valid) {
            json_print_double(stdout, clamp_double(d->c2h_link_util_pct, 0.0, 100.0));
        } else {
            fputs("null", stdout);
        }
        fprintf(stdout, ",\n      \"h2c_total_bytes\": %" PRIu64 ",\n",
                d->have_snapshot ? snap->h2c_bytes : (uint64_t)0);
        fprintf(stdout, "      \"c2h_total_bytes\": %" PRIu64 ",\n",
                d->have_snapshot ? snap->c2h_bytes : (uint64_t)0);
        fprintf(stdout, "      \"utilization_valid\": %s,\n",
                d->util_valid ? "true" : "false");
        fputs("      \"overall_util_pct\": ", stdout);
        json_print_double(stdout, d->util_valid ? clamp_double(d->overall_util, 0.0, 100.0) : 0.0);
        fputs(",\n      \"aggregate_util_pct\": ", stdout);
        json_print_double(stdout, d->util_valid
            ? clamp_double(d->aggregate_util, 0.0, 100.0 * (double)((nc < MON_MAX_CORES)
                                                                 ? nc : MON_MAX_CORES))
            : 0.0);
        fprintf(stdout, ",\n      \"clock_warning\": %s,\n",
                d->clock_warning ? "true" : "false");

        fputs("      \"jobs\": {", stdout);
        fprintf(stdout, "\"submitted\": %" PRIu64 ", \"completed\": %" PRIu64
                        ", \"failed\": %" PRIu64 ", \"active\": %" PRIu32
                        ", \"peak_qdepth\": %" PRIu32 ", \"watchdog_resets\": %" PRIu32 "},\n",
                d->have_snapshot ? snap->submitted_jobs : (uint64_t)0,
                d->have_snapshot ? snap->completed_jobs : (uint64_t)0,
                d->have_snapshot ? snap->failed_jobs : (uint64_t)0,
                d->have_snapshot ? snap->active_jobs : 0u,
                d->have_snapshot ? snap->peak_qdepth : 0u,
                d->have_snapshot ? snap->watchdog_resets : 0u);

        fputs("      \"cores\": [", stdout);
        for (uint32_t c = 0u; c < nc && c < MON_MAX_CORES; ++c) {
            if (c > 0u) {
                fputc(',', stdout);
            }
            fputs("{\"index\": ", stdout);
            fprintf(stdout, "%" PRIu32 ", \"busy_pct\": ", c);
            json_print_double(stdout, d->util_valid ? clamp_double(d->core_util[c], 0.0, 100.0) : 0.0);
            fprintf(stdout, ", \"active_jobs\": %" PRIu32,
                    d->have_snapshot ? snap->cores[c].active_jobs : 0u);
            fprintf(stdout, ", \"in_flight_descs\": %" PRIu32,
                    d->have_snapshot ? snap->cores[c].in_flight_descs : 0u);
            fprintf(stdout, ", \"queued_descs\": %" PRIu32,
                    d->have_snapshot ? snap->cores[c].queued_descs : 0u);
            fprintf(stdout, ", \"completed_jobs\": %" PRIu64,
                    d->have_snapshot ? snap->cores[c].completed_jobs : (uint64_t)0);
            fprintf(stdout, ", \"watchdog_resets\": %" PRIu32 "}",
                    d->have_snapshot ? snap->cores[c].watchdog_resets : 0u);
        }
        fputs("],\n      \"processes\": [", stdout);
        for (uint32_t pi = 0u; pi < d->num_procs; ++pi) {
            const mon_proc_row_t *p = &d->procs[pi];
            if (pi > 0u) {
                fputc(',', stdout);
            }
            fputs("\n        {\"pid\": ", stdout);
            fprintf(stdout, "%" PRIu32 ", \"comm\": ", p->pid);
            json_print_string(stdout, p->comm);
            fprintf(stdout, ", \"open_fds\": %" PRIu32, p->open_fds);
            fprintf(stdout, ", \"memory_bytes\": %" PRIu64, p->memory_bytes);
            fputs(", \"memory_pct\": ", stdout);
            json_print_double(stdout, clamp_double(p->memory_pct, 0.0, 100.0));
            fprintf(stdout, ", \"bo_count\": %" PRIu64, p->bo_count);
            fprintf(stdout, ", \"active_jobs\": %" PRIu32, p->active_jobs);
            fputs(", \"util_pct\": ", stdout);
            json_print_double(stdout, clamp_double(p->util_pct, 0.0, 100.0));
            fputs(", \"per_core_util_pct\": [", stdout);
            for (uint32_t c = 0u; c < nc && c < MON_MAX_CORES; ++c) {
                if (c > 0u) {
                    fputc(',', stdout);
                }
                json_print_double(stdout, clamp_double(p->per_core_util_pct[c], 0.0, 100.0));
            }
            fputs("], \"submitted_jobs\": ", stdout);
            fprintf(stdout, "%" PRIu64 ", \"completed_jobs\": %" PRIu64
                            ", \"failed_jobs\": %" PRIu64,
                    p->submitted_jobs, p->completed_jobs, p->failed_jobs);
            fputs(", \"per_core_busy_cycles\": [", stdout);
            for (uint32_t c = 0u; c < nc && c < MON_MAX_CORES; ++c) {
                if (c > 0u) {
                    fputc(',', stdout);
                }
                fprintf(stdout, "%" PRIu64, p->per_core_busy_cycles[c]);
            }
            fputs("]}", stdout);
        }
        if (d->num_procs > 0u) {
            fputs("\n      ", stdout);
        }
        fputs("],\n      \"error\": ", stdout);
        if (d->error[0] != '\0') {
            json_print_string(stdout, d->error);
        } else {
            fputs("null", stdout);
        }
        fputs("\n    }", stdout);
    }
    if (app->num_devs > 0u) {
        fputs("\n  ", stdout);
    }
    fputs("]\n}\n", stdout);
}

/* Headless Text Output ------------------------------------------------------------------------- */

static void build_text_bar(char *out, size_t cap, uint32_t width, double pct, bool ascii)
{
    size_t pos = 0u;
    double dpct = clamp_double(pct, 0.0, 100.0);
    uint32_t inner = (width >= 2u) ? (width - 2u) : 0u;
    uint32_t fill = (uint32_t)(dpct * (double)inner / 100.0 + 0.5);

    if (fill > inner) {
        fill = inner;
    }
    if (cap == 0u) {
        return;
    }
    if (pos + 1u < cap) {
        out[pos++] = '[';
    }
    for (uint32_t i = 0u; i < inner; ++i) {
        if (ascii) {
            if (pos + 2u >= cap) {
                break;
            }
            out[pos++] = (i < fill) ? '#' : '-';
        } else {
            const char *glyph = (i < fill) ? "\xe2\x96\x88" : "\xe2\x96\x91";
            size_t gl = strlen(glyph);
            if (pos + gl + 1u >= cap) {
                break;
            }
            memcpy(out + pos, glyph, gl);
            pos += gl;
        }
    }
    if (pos + 1u < cap) {
        out[pos++] = ']';
    }
    out[pos] = '\0';
}

static void emit_text(const mon_app_t *app, const mon_opts_t *opts, uint32_t samples_taken)
{
    bool ascii = opts->ascii;
    char hz_str[32];
    double summary_hz;
    bool summary_estimated;
    const char *summary_source;
    bool summary_mixed;
    FILE *out = stdout;

    compute_app_clock_summary(app, &summary_hz, &summary_estimated, &summary_source,
                              &summary_mixed);
    format_npu_hz(summary_hz, hz_str, sizeof(hz_str));
    fprintf(out,
            "==============================================================================================\n");
    if (summary_mixed) {
        fprintf(out, " LiteNPU Monitor %s  |  interval %" PRIu32 " ms  |  NPU clk per-device"
                     "  |  samples %" PRIu32 "\n",
                MON_APP_VERSION, opts->interval_ms, samples_taken);
    } else {
        fprintf(out, " LiteNPU Monitor %s  |  interval %" PRIu32 " ms  |  NPU clk %s (%s)"
                     "  |  samples %" PRIu32 "\n",
                MON_APP_VERSION, opts->interval_ms, hz_str,
                (summary_source != NULL) ? summary_source : "assumed", samples_taken);
    }
    fprintf(out,
            "==============================================================================================\n");

    if (app->num_devs == 0u) {
        fprintf(out, " No LiteNPU devices could be opened.\n");
        return;
    }

    for (uint32_t di = 0u; di < app->num_devs; ++di) {
        const mon_device_t *d = &app->devs[di];
        const litenpu_monitor_info_t *info = &d->info;
        uint32_t nc = info->num_cores;
        uint32_t eff_bus = effective_bus_type(d);
        char safe_name[64];
        char safe_uri[MON_URI_MAX];
        char safe_bdf[32];
        char safe_err[MON_ERROR_MAX];
        char slink[128];
        char s_used[32], s_free[32], s_total[32];
        char bar[MON_TEXT_BAR_BUF_SIZE];
        bool pci_has_link;

        if (nc > MON_MAX_CORES) {
            nc = MON_MAX_CORES;
        }
        sanitize_copy(info->name, safe_name, sizeof(safe_name));
        sanitize_copy(d->uri, safe_uri, sizeof(safe_uri));
        sanitize_copy(info->pci_bdf, safe_bdf, sizeof(safe_bdf));
        sanitize_copy(d->error, safe_err, sizeof(safe_err));

        if (di > 0u) {
            fprintf(out, "\n");
        }
        fprintf(out, "Device [%" PRIu32 "/%" PRIu32 "] %s  %s\n",
                di + 1u, app->num_devs, safe_uri,
                safe_name[0] != '\0' ? safe_name : "npu");
        fprintf(out, "  Bus: %s", bus_type_str(eff_bus));
        if (safe_bdf[0] != '\0') {
            fprintf(out, " %s", safe_bdf);
        }
        fprintf(out, "   Cores: %" PRIu32 "   Tile: %" PRIu32 "x%" PRIu32 "x%" PRIu32
                     "   Device-local mem: %s\n",
                info->num_cores, info->tile_m, info->tile_n, info->tile_k,
                (info->mem_is_device_local != 0u) ? "yes" : "no");
        {
            char dev_hz[32];
            format_npu_hz(d->npu_hz, dev_hz, sizeof(dev_hz));
            fprintf(out, "  NPU clock: %s (%s)\n", dev_hz,
                    (d->npu_hz_source != NULL) ? d->npu_hz_source : "assumed");
        }
        if (safe_err[0] != '\0') {
            fprintf(out, "  Error: %s\n", safe_err);
        }

        if (d->have_snapshot) {
            format_bytes(d->snap.mem_used_bytes, s_used, sizeof(s_used), false);
            format_bytes(d->snap.mem_free_bytes, s_free, sizeof(s_free), false);
            format_bytes(d->snap.mem_total_bytes, s_total, sizeof(s_total), false);
            build_text_bar(bar, sizeof(bar), MON_TEXT_BAR_WIDTH_MEMORY,
                           d->mem_used_pct, ascii);
            fprintf(out, "  Memory: %s %5.1f%%  Used %s  Free %s  Total %s\n",
                    bar, clamp_double(d->mem_used_pct, 0.0, 100.0),
                    s_used, s_free, s_total);
        } else {
            build_text_bar(bar, sizeof(bar), MON_TEXT_BAR_WIDTH_MEMORY, 0.0, ascii);
            fprintf(out, "  Memory: %s %5.1f%%  Used 0 B  Free 0 B  Total 0 B\n", bar, 0.0);
        }

        pci_has_link = format_link_desc(d, slink, sizeof(slink));
        sanitize_copy(slink, slink, sizeof(slink));
        {
            char cap_s[32];
            char h2c_s[32], c2h_s[32], tot_s[32];
            char h2c_pct[32], c2h_pct[32];

            if (d->pcie_capacity_valid) {
                format_rate(d->pcie_capacity_bytes_per_s, cap_s, sizeof(cap_s), false);
            } else {
                copy_str(cap_s, sizeof(cap_s), "N/A");
            }
            fprintf(out, "  PCIe: %s  Capacity %s per direction (raw line rate)",
                    slink, cap_s);
            if (!pci_has_link) {
                fprintf(out, "  Link util N/A\n");
            } else if (d->rate_valid && d->link_util_valid) {
                fprintf(out, "  Link util %.2f%%\n",
                        clamp_double(d->link_util_pct, 0.0, 100.0));
            } else {
                fprintf(out, "  Link util warming up\n");
            }
            format_rate(d->rate_valid ? d->h2c_rate : 0.0, h2c_s, sizeof(h2c_s), false);
            format_rate(d->rate_valid ? d->c2h_rate : 0.0, c2h_s, sizeof(c2h_s), false);
            format_rate(d->rate_valid ? d->total_rate : 0.0, tot_s, sizeof(tot_s), false);
            if (d->rate_valid && d->link_util_valid) {
                (void)snprintf(h2c_pct, sizeof(h2c_pct), "%.2f%%",
                               clamp_double(d->h2c_link_util_pct, 0.0, 100.0));
                (void)snprintf(c2h_pct, sizeof(c2h_pct), "%.2f%%",
                               clamp_double(d->c2h_link_util_pct, 0.0, 100.0));
                fprintf(out, "        H2C %s (%s)  C2H %s (%s)  Total %s\n",
                        h2c_s, h2c_pct, c2h_s, c2h_pct, tot_s);
            } else if (d->rate_valid) {
                fprintf(out, "        H2C %s (N/A)  C2H %s (N/A)  Total %s\n",
                        h2c_s, c2h_s, tot_s);
            } else {
                fprintf(out, "        H2C %s  C2H %s  Total %s"
                             "  (warming up; need at least 2 samples)\n",
                        h2c_s, c2h_s, tot_s);
            }
        }

        {
            double avg = d->util_valid ? clamp_double(d->overall_util, 0.0, 100.0) : 0.0;
            double agg = d->util_valid
                ? clamp_double(d->aggregate_util, 0.0, 100.0 * (double)nc)
                : 0.0;
            build_text_bar(bar, sizeof(bar), MON_TEXT_BAR_WIDTH_OVERALL, avg, ascii);
            fprintf(out, "  NPU Utilization: Overall(avg/core) %s %5.1f%%"
                         "  Aggregate(sum) %5.1f%%%s%s\n",
                    bar, avg, agg,
                    d->util_valid ? "" : "  (warming up; need at least 2 samples)",
                    d->clock_warning ? "  !clk" : "");
        }
        for (uint32_t c = 0u; c < nc; ++c) {
            litenpu_monitor_core_t zero_core;
            const litenpu_monitor_core_t *core;
            double cpct = d->util_valid ? clamp_double(d->core_util[c], 0.0, 100.0) : 0.0;
            memset(&zero_core, 0, sizeof(zero_core));
            core = (d->have_snapshot && c < d->snap.num_cores) ? &d->snap.cores[c] : &zero_core;
            build_text_bar(bar, sizeof(bar), MON_TEXT_BAR_WIDTH_TILE, cpct, ascii);
            fprintf(out,
                    "    Tile %" PRIu32 " %s %5.1f%%  active %" PRIu32 "  in-flight %" PRIu32
                    "  queued %" PRIu32 "  resets %" PRIu32 "  completed %" PRIu64 "\n",
                    c, bar, cpct, core->active_jobs, core->in_flight_descs,
                    core->queued_descs, core->watchdog_resets, core->completed_jobs);
        }
        fprintf(out, "  Jobs: submitted %" PRIu64 "  completed %" PRIu64 "  failed %" PRIu64
                     "  active %" PRIu32 "  peak_qdepth %" PRIu32 "  watchdog_resets %" PRIu32 "\n",
                d->have_snapshot ? d->snap.submitted_jobs : (uint64_t)0,
                d->have_snapshot ? d->snap.completed_jobs : (uint64_t)0,
                d->have_snapshot ? d->snap.failed_jobs : (uint64_t)0,
                d->have_snapshot ? d->snap.active_jobs : 0u,
                d->have_snapshot ? d->snap.peak_qdepth : 0u,
                d->have_snapshot ? d->snap.watchdog_resets : 0u);

        fprintf(out, "  Processes (%" PRIu32 ") [sort: %s]:\n",
                d->num_procs, sort_name(app->sort));
        if (d->num_procs == 0u) {
            fprintf(out, "    No active processes\n");
        } else {
            char hdr[512];
            size_t pos = 0u;
            pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos,
                                    "    %-6s %-16s %6s", "PID", "COMMAND", "NPU%");
            for (uint32_t c = 0u; c < nc && pos < sizeof(hdr); ++c) {
                pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, " %5s%u%%", "C", c);
            }
            if (pos < sizeof(hdr)) {
                (void)snprintf(hdr + pos, sizeof(hdr) - pos, " %10s %6s %12s",
                               "MEMORY", "MEM%", "JOBS");
            }
            fprintf(out, "%s\n", hdr);
            for (uint32_t pi = 0u; pi < d->num_procs; ++pi) {
                const mon_proc_row_t *p = &d->procs[pi];
                char comm_s[32];
                char mem_s[32];
                char jobs_s[64];
                char line[1024];
                size_t lpos = 0u;

                sanitize_copy(p->comm, comm_s, sizeof(comm_s));
                format_bytes(p->memory_bytes, mem_s, sizeof(mem_s), false);
                (void)snprintf(jobs_s, sizeof(jobs_s), "%" PRIu32 "/%" PRIu64,
                               p->active_jobs, p->submitted_jobs);
                lpos += (size_t)snprintf(line + lpos, sizeof(line) - lpos,
                                         "    %-6" PRIu32 " %-16s %5.1f%%",
                                         p->pid, comm_s, p->util_pct);
                for (uint32_t c = 0u; c < nc && lpos < sizeof(line); ++c) {
                    lpos += (size_t)snprintf(line + lpos, sizeof(line) - lpos,
                                             " %5.1f%%", p->per_core_util_pct[c]);
                }
                if (lpos < sizeof(line)) {
                    (void)snprintf(line + lpos, sizeof(line) - lpos,
                                   " %10s %5.1f%% %12s",
                                   mem_s, p->memory_pct, jobs_s);
                }
                fprintf(out, "%s\n", line);
            }
        }
        fprintf(out,
                "----------------------------------------------------------------------------------------------\n");
    }
}

/* TUI Screen Buffer & Styles ------------------------------------------------------------------- */

typedef enum {
    ST_DEFAULT = 0,
    ST_DIM,
    ST_BOLD,
    ST_BORDER,
    ST_TITLE,
    ST_TAB,
    ST_TAB_SEL,
    ST_CYAN,
    ST_GREEN,
    ST_YELLOW,
    ST_RED,
    ST_TOPROW,
    ST_WARN,
    ST_ERROR
} tui_style_t;

typedef struct {
    uint32_t cp;
    uint8_t  style;
} tui_cell_t;

typedef struct {
    uint32_t    rows;
    uint32_t    cols;
    tui_cell_t *cells;
} tui_screen_t;

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} mon_buf_t;

static const char *tui_style_sgr(uint8_t style, bool color)
{
    if (!color) {
        switch (style) {
        case ST_BORDER:
        case ST_DIM:
            return "\x1b[2m";
        case ST_TITLE:
        case ST_TAB_SEL:
        case ST_TOPROW:
        case ST_BOLD:
        case ST_WARN:
        case ST_ERROR:
            return "\x1b[1m";
        default:
            return "";
        }
    }
    switch (style) {
    case ST_DIM:     return "\x1b[2m";
    case ST_BOLD:    return "\x1b[1m";
    case ST_BORDER:  return "\x1b[2;36m";
    case ST_TITLE:   return "\x1b[1;36m";
    case ST_TAB:     return "\x1b[36m";
    case ST_TAB_SEL: return "\x1b[1;96m";
    case ST_CYAN:    return "\x1b[36m";
    case ST_GREEN:   return "\x1b[32m";
    case ST_YELLOW:  return "\x1b[33m";
    case ST_RED:     return "\x1b[31m";
    case ST_TOPROW:  return "\x1b[1;97m";
    case ST_WARN:    return "\x1b[1;33m";
    case ST_ERROR:   return "\x1b[1;31m";
    case ST_DEFAULT:
    default:         return "";
    }
}

static uint8_t tui_util_style(double pct)
{
    if (pct >= 80.0) {
        return ST_RED;
    }
    if (pct >= 50.0) {
        return ST_YELLOW;
    }
    return ST_GREEN;
}

static bool buf_reserve(mon_buf_t *b, size_t extra)
{
    size_t need;
    size_t ncap;
    char *np;

    if (extra > SIZE_MAX - b->len - 1u) {
        return false;
    }
    need = b->len + extra + 1u;
    if (need <= b->cap) {
        return true;
    }
    ncap = (b->cap == 0u) ? 65536u : b->cap;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) {
            return false;
        }
        ncap *= 2u;
    }
    np = (char *)realloc(b->data, ncap);
    if (np == NULL) {
        return false;
    }
    b->data = np;
    b->cap = ncap;
    return true;
}

static void buf_append(mon_buf_t *b, const char *s)
{
    size_t n = strlen(s);
    if (!buf_reserve(b, n)) {
        return;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void buf_append_cp(mon_buf_t *b, uint32_t cp)
{
    if (!buf_reserve(b, 4u)) {
        return;
    }
    if (cp <= 0x7fu) {
        b->data[b->len++] = (char)cp;
    } else if (cp <= 0x7ffu) {
        b->data[b->len++] = (char)(0xc0u | (cp >> 6));
        b->data[b->len++] = (char)(0x80u | (cp & 0x3fu));
    } else if (cp <= 0xffffu) {
        b->data[b->len++] = (char)(0xe0u | (cp >> 12));
        b->data[b->len++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        b->data[b->len++] = (char)(0x80u | (cp & 0x3fu));
    } else {
        b->data[b->len++] = (char)(0xf0u | (cp >> 18));
        b->data[b->len++] = (char)(0x80u | ((cp >> 12) & 0x3fu));
        b->data[b->len++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        b->data[b->len++] = (char)(0x80u | (cp & 0x3fu));
    }
    b->data[b->len] = '\0';
}

static bool screen_init(tui_screen_t *s, uint32_t rows, uint32_t cols)
{
    size_t total;
    tui_screen_t ns;

    memset(&ns, 0, sizeof(ns));
    ns.rows = rows;
    ns.cols = cols;
    if (rows == 0u || cols == 0u) {
        *s = ns;
        return true;
    }
    if (rows > SIZE_MAX / cols) {
        return false;
    }
    total = (size_t)rows * (size_t)cols;
    if (total > SIZE_MAX / sizeof(tui_cell_t)) {
        return false;
    }
    ns.cells = (tui_cell_t *)calloc(total, sizeof(tui_cell_t));
    if (ns.cells == NULL) {
        return false;
    }
    *s = ns;
    return true;
}

static void screen_free(tui_screen_t *s)
{
    if (s == NULL) {
        return;
    }
    free(s->cells);
    s->cells = NULL;
    s->rows = 0u;
    s->cols = 0u;
}

static void screen_clear(tui_screen_t *s)
{
    size_t total = (size_t)s->rows * (size_t)s->cols;
    for (size_t i = 0u; i < total; ++i) {
        s->cells[i].cp = ' ';
        s->cells[i].style = ST_DEFAULT;
    }
}

static void screen_put(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t cp, uint8_t style)
{
    if (y >= s->rows || x >= s->cols || s->cells == NULL) {
        return;
    }
    s->cells[(size_t)y * (size_t)s->cols + (size_t)x].cp = (cp == 0u) ? ' ' : cp;
    s->cells[(size_t)y * (size_t)s->cols + (size_t)x].style = style;
}

static void screen_fill(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t w, uint32_t cp,
                        uint8_t style)
{
    for (uint32_t i = 0u; i < w; ++i) {
        screen_put(s, y, x + i, cp, style);
    }
}

static uint32_t screen_puts(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t max_cells,
                            const char *str, uint8_t style)
{
    const unsigned char *p = (const unsigned char *)str;
    uint32_t written = 0u;

    if (str == NULL) {
        return 0u;
    }
    while (*p != '\0' && written < max_cells) {
        uint32_t cp;
        size_t need;

        if (*p < 0x80u) {
            cp = *p;
            need = 1u;
        } else if ((*p & 0xe0u) == 0xc0u && p[1] != '\0') {
            cp = ((uint32_t)(p[0] & 0x1fu) << 6) | (uint32_t)(p[1] & 0x3fu);
            need = 2u;
        } else if ((*p & 0xf0u) == 0xe0u && p[1] != '\0' && p[2] != '\0') {
            cp = ((uint32_t)(p[0] & 0x0fu) << 12) |
                 ((uint32_t)(p[1] & 0x3fu) << 6) | (uint32_t)(p[2] & 0x3fu);
            need = 3u;
        } else if ((*p & 0xf8u) == 0xf0u && p[1] != '\0' && p[2] != '\0' && p[3] != '\0') {
            cp = ((uint32_t)(p[0] & 0x07u) << 18) |
                 ((uint32_t)(p[1] & 0x3fu) << 12) |
                 ((uint32_t)(p[2] & 0x3fu) << 6) | (uint32_t)(p[3] & 0x3fu);
            need = 4u;
        } else {
            cp = '?';
            need = 1u;
        }
        screen_put(s, y, x + written, cp, style);
        written += 1u;
        p += need;
    }
    return written;
}

static void screen_box(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t h, uint32_t w,
                       const char *title, bool ascii, uint8_t title_style, uint8_t border_style)
{
    uint32_t tl, tr, bl, br, hz, vt;
    if (h < 2u || w < 2u || y >= s->rows || x >= s->cols) {
        return;
    }
    if (ascii) {
        tl = '+';
        tr = '+';
        bl = '+';
        br = '+';
        hz = '-';
        vt = '|';
    } else {
        tl = 0x250cu;
        tr = 0x2510u;
        bl = 0x2514u;
        br = 0x2518u;
        hz = 0x2500u;
        vt = 0x2502u;
    }
    for (uint32_t r = 1u; r + 1u < h; ++r) {
        screen_fill(s, y + r, x + 1u, w - 2u, ' ', ST_DEFAULT);
    }
    for (uint32_t c = 1u; c + 1u < w; ++c) {
        screen_put(s, y, x + c, hz, border_style);
        screen_put(s, y + h - 1u, x + c, hz, border_style);
    }
    for (uint32_t r = 1u; r + 1u < h; ++r) {
        screen_put(s, y + r, x, vt, border_style);
        screen_put(s, y + r, x + w - 1u, vt, border_style);
    }
    screen_put(s, y, x, tl, border_style);
    screen_put(s, y, x + w - 1u, tr, border_style);
    screen_put(s, y + h - 1u, x, bl, border_style);
    screen_put(s, y + h - 1u, x + w - 1u, br, border_style);

    if (title != NULL && title[0] != '\0' && w > 4u) {
        char tbuf[160];
        (void)snprintf(tbuf, sizeof(tbuf), " %s ", title);
        (void)screen_puts(s, y, x + 1u, w - 2u, tbuf, title_style);
    }
}

static uint32_t tui_draw_bar(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t width,
                             double pct, bool ascii)
{
    uint32_t inner;
    uint32_t fill;
    uint32_t fill_cp;
    uint32_t empty_cp;
    uint8_t fill_st;

    if (width < 2u) {
        return 0u;
    }
    pct = clamp_double(pct, 0.0, 100.0);
    inner = width - 2u;
    fill = (uint32_t)(pct * (double)inner / 100.0 + 0.5);
    if (fill > inner) {
        fill = inner;
    }
    fill_st = tui_util_style(pct);
    fill_cp = ascii ? '#' : 0x2588u;
    empty_cp = ascii ? '-' : 0x2591u;
    screen_put(s, y, x, '[', ST_DIM);
    for (uint32_t i = 0u; i < inner; ++i) {
        screen_put(s, y, x + 1u + i, (i < fill) ? fill_cp : empty_cp,
                   (i < fill) ? fill_st : ST_DIM);
    }
    screen_put(s, y, x + width - 1u, ']', ST_DIM);
    return width;
}

static uint32_t tui_draw_sparkline(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t width,
                                   const double *ring, uint32_t head, uint32_t count,
                                   bool normalize, bool ascii, uint8_t style)
{
    static const char ascii_levels[8] = { '_', '.', ':', '-', '=', '+', '*', '#' };
    double maxv = 0.0;
    uint32_t visible = (count < width) ? count : width;

    if (width == 0u) {
        return 0u;
    }
    if (normalize) {
        for (uint32_t age = 0u; age < visible; ++age) {
            double v = hist_get_from_newest(ring, head, count, age);
            if (isfinite(v) && v > maxv) {
                maxv = v;
            }
        }
    }
    for (uint32_t pos = 0u; pos < width; ++pos) {
        uint32_t age = width - 1u - pos;
        if (age >= count) {
            screen_put(s, y, x + pos, ' ', ST_DEFAULT);
            continue;
        } else {
            double v = hist_get_from_newest(ring, head, count, age);
            int level;
            if (!isfinite(v) || v < 0.0) {
                v = 0.0;
            }
            if (normalize) {
                if (maxv > 0.0) {
                    level = (int)((v / maxv) * 7.0);
                } else {
                    level = 0;
                }
            } else {
                level = (int)(clamp_double(v, 0.0, 100.0) / 100.0 * 7.0);
            }
            if (level < 0) {
                level = 0;
            }
            if (level > 7) {
                level = 7;
            }
            if (ascii) {
                screen_put(s, y, x + pos, (uint32_t)(unsigned char)ascii_levels[level], style);
            } else {
                screen_put(s, y, x + pos, (uint32_t)(0x2581 + level), style);
            }
        }
    }
    return width;
}

/* TUI Serialization ---------------------------------------------------------------------------- */

static bool tui_serialize(const tui_screen_t *s, mon_buf_t *out, bool color, bool clear_screen);

/* TUI Panels ----------------------------------------------------------------------------------- */

static void format_usage_pair_compact(uint64_t used, uint64_t total, char *out, size_t cap)
{
    char su[32], st[32];
    const char *uu;
    const char *tu;

    format_bytes(used, su, sizeof(su), true);
    format_bytes(total, st, sizeof(st), true);
    uu = su;
    while (*uu != '\0' && ((*uu >= '0' && *uu <= '9') || *uu == '.')) {
        ++uu;
    }
    tu = st;
    while (*tu != '\0' && ((*tu >= '0' && *tu <= '9') || *tu == '.')) {
        ++tu;
    }
    if (uu != su && tu != st && *uu != '\0' && strcmp(uu, tu) == 0) {
        (void)snprintf(out, cap, "%.*s/%.*s%s",
                       (int)(uu - su), su, (int)(tu - st), st, uu);
    } else {
        (void)snprintf(out, cap, "%s/%s", su, st);
    }
}

static void tui_draw_memory_panel(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t h,
                                  uint32_t w, const mon_device_t *dev, bool ascii)
{
    uint32_t cw;
    uint32_t ch;
    uint32_t cy;
    uint32_t cx;
    double pct;
    double dpct;
    uint64_t total;
    uint64_t used;
    uint64_t freeb;

    if (h < 2u || w < 4u) {
        return;
    }
    screen_box(s, y, x, h, w, "Memory", ascii, ST_TITLE, ST_BORDER);
    cw = w - 2u;
    ch = h - 2u;
    if (cw == 0u || ch == 0u) {
        return;
    }
    cy = y + 1u;
    cx = x + 1u;
    pct = dev->have_snapshot ? dev->mem_used_pct : 0.0;
    if (!isfinite(pct)) {
        pct = 0.0;
    }
    dpct = clamp_double(pct, 0.0, 100.0);
    total = dev->have_snapshot ? dev->snap.mem_total_bytes : (uint64_t)0;
    used = dev->have_snapshot ? dev->snap.mem_used_bytes : (uint64_t)0;
    freeb = dev->have_snapshot ? dev->snap.mem_free_bytes : (uint64_t)0;

    if (ch == 1u) {
        char pair[64], line[160], pctbuf[32];
        uint32_t tail_len;
        uint32_t barw;
        uint32_t xoff;
        format_usage_pair_compact(used, total, pair, sizeof(pair));
        format_pct_compact(dpct, pctbuf, sizeof(pctbuf));
        (void)snprintf(line, sizeof(line), " %s %s", pctbuf, pair);
        tail_len = (uint32_t)strlen(line);
        barw = (cw > tail_len) ? (cw - tail_len) : 4u;
        if (barw < 4u) {
            barw = 4u;
        }
        if (barw > cw) {
            barw = cw;
        }
        xoff = tui_draw_bar(s, cy, cx, barw, dpct, ascii);
        (void)screen_puts(s, cy, cx + xoff, cw - xoff, line, ST_DEFAULT);
    } else {
        char su[32], sf[32], st[32];
        char pbuf[64];
        char pctstr[32];
        uint32_t pctlen;
        uint32_t barw;
        uint32_t xoff;
        format_pct_compact(dpct, pctstr, sizeof(pctstr));
        pctlen = (uint32_t)strlen(pctstr);
        barw = (cw > pctlen + 1u) ? (cw - pctlen - 1u) : 4u;
        if (barw < 4u) {
            barw = 4u;
        }
        if (barw + 1u + pctlen > cw) {
            barw = (cw > pctlen + 2u) ? (cw - pctlen - 1u) : 4u;
        }
        format_bytes(used, su, sizeof(su), false);
        format_bytes(freeb, sf, sizeof(sf), false);
        format_bytes(total, st, sizeof(st), false);
        xoff = tui_draw_bar(s, cy, cx, barw, dpct, ascii);
        (void)snprintf(pbuf, sizeof(pbuf), " %s", pctstr);
        (void)screen_puts(s, cy, cx + xoff, cw - xoff, pbuf, tui_util_style(dpct));

        if (ch == 2u) {
            char line[256];
            char compact[256];
            (void)snprintf(line, sizeof(line), "Used %s  Free %s  Total %s", su, sf, st);
            if (strlen(line) > (size_t)cw) {
                char suc[32], sfc[32], stc[32];
                format_bytes(used, suc, sizeof(suc), true);
                format_bytes(freeb, sfc, sizeof(sfc), true);
                format_bytes(total, stc, sizeof(stc), true);
                (void)snprintf(compact, sizeof(compact), "Used %s/%s  Free %s",
                               suc, stc, sfc);
                (void)screen_puts(s, cy + 1u, cx, cw, compact, ST_DEFAULT);
            } else {
                uint32_t line_len = (uint32_t)strlen(line);
                (void)screen_puts(s, cy + 1u, cx, cw, line, ST_DEFAULT);
                if (cw >= line_len + 7u + 8u) {
                    uint32_t used_x = line_len;
                    (void)screen_puts(s, cy + 1u, cx + used_x, cw - used_x,
                                      "  Hist ", ST_DIM);
                    used_x += 7u;
                    (void)tui_draw_sparkline(s, cy + 1u, cx + used_x, cw - used_x,
                                             dev->hist_mem, dev->hist_head,
                                             dev->hist_count, false, ascii, ST_CYAN);
                }
            }
        } else {
            char line1[256];
            char line2[256];
            (void)snprintf(line1, sizeof(line1), "Used %s  Free %s", su, sf);
            if (strlen(line1) > (size_t)cw) {
                char suc[32], sfc[32];
                format_bytes(used, suc, sizeof(suc), true);
                format_bytes(freeb, sfc, sizeof(sfc), true);
                (void)snprintf(line1, sizeof(line1), "Used %s  Free %s", suc, sfc);
            }
            (void)snprintf(line2, sizeof(line2), "Total %s%s", st,
                           (dev->info.mem_is_device_local != 0u) ? "  (device-local)" : "");
            if (strlen(line2) > (size_t)cw) {
                (void)snprintf(line2, sizeof(line2), "Total %s", st);
            }
            (void)screen_puts(s, cy + 1u, cx, cw, line1, ST_DEFAULT);
            (void)screen_puts(s, cy + 2u, cx, cw, line2, ST_DEFAULT);
            if (ch >= 4u && cw > 7u) {
                (void)screen_puts(s, cy + 3u, cx, 5u, "Hist ", ST_DIM);
                (void)tui_draw_sparkline(s, cy + 3u, cx + 5u, cw - 5u,
                                         dev->hist_mem, dev->hist_head, dev->hist_count,
                                         false, ascii, ST_CYAN);
            }
        }
    }
}

static bool tui_pcie_cap_valid(const mon_device_t *dev)
{
    return dev->pcie_capacity_valid &&
           isfinite(dev->pcie_capacity_bytes_per_s) &&
           dev->pcie_capacity_bytes_per_s > 0.0;
}

static bool tui_pcie_trend_ready(const mon_device_t *dev)
{
    return tui_pcie_cap_valid(dev) && dev->rate_valid && dev->link_util_valid;
}

static void tui_format_pcie_pct(const mon_device_t *dev, bool h2c, char *out, size_t cap)
{
    double pct;

    if (!tui_pcie_cap_valid(dev)) {
        copy_str(out, cap, "N/A");
        return;
    }
    if (!dev->rate_valid || !dev->link_util_valid) {
        copy_str(out, cap, "warming up");
        return;
    }
    pct = h2c ? dev->h2c_link_util_pct : dev->c2h_link_util_pct;
    if (!isfinite(pct)) {
        pct = 0.0;
    }
    pct = clamp_double(pct, 0.0, 100.0);
    (void)snprintf(out, cap, "%.2f%%", pct);
}

static void tui_build_pcie_dir_info(const mon_device_t *dev, bool h2c, bool compact,
                                    char *out, size_t cap)
{
    char rate[32];
    char pct[32];
    const char *label = h2c ? "H2C" : "C2H";
    double r = h2c ? dev->h2c_rate : dev->c2h_rate;

    format_rate(dev->rate_valid ? r : 0.0, rate, sizeof(rate), compact);
    tui_format_pcie_pct(dev, h2c, pct, sizeof(pct));
    if (!tui_pcie_cap_valid(dev) || !dev->rate_valid || !dev->link_util_valid) {
        (void)snprintf(out, cap, "%s %s  (%s)", label, rate, pct);
    } else if (compact) {
        (void)snprintf(out, cap, "%s %s (%s)", label, rate, pct);
    } else {
        (void)snprintf(out, cap, "%s %s  (%s of raw link)", label, rate, pct);
    }
}

static void tui_build_pcie_cap_line(const mon_device_t *dev, const char *link, uint32_t cw,
                                    char *out, size_t cap)
{
    char cap_s[32];
    char link_base[128];
    const char *maxp;
    bool cap_valid = tui_pcie_cap_valid(dev);

    if (out == NULL || cap == 0u) {
        return;
    }
    if (cap_valid) {
        format_rate(dev->pcie_capacity_bytes_per_s, cap_s, sizeof(cap_s), false);
    } else {
        copy_str(cap_s, sizeof(cap_s), "N/A");
    }
    copy_str(link_base, sizeof(link_base), link);
    maxp = strstr(link_base, " (max");
    if (maxp != NULL) {
        link_base[(size_t)(maxp - link_base)] = '\0';
    }
    if (cap_valid) {
        (void)snprintf(out, cap, "%s  Capacity %s per direction (raw line rate)",
                       link, cap_s);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "%s  Cap %s/dir (raw line rate)", link, cap_s);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "%s  Cap %s/dir (raw)", link, cap_s);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "%s  Cap %s/dir (raw)", link_base, cap_s);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "Cap %s/dir (raw)", cap_s);
    } else {
        (void)snprintf(out, cap, "%s  Capacity N/A", link);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "%s  Cap N/A", link);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "%s  Cap N/A", link_base);
        if (strlen(out) <= (size_t)cw) {
            return;
        }
        (void)snprintf(out, cap, "Cap N/A");
    }
}

static uint32_t tui_draw_trend(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t width,
                               const double *ring, uint32_t head, uint32_t count,
                               double capacity, bool ascii, uint8_t style)
{
    static const char ascii_levels[8] = { '_', '.', ':', '-', '=', '+', '*', '#' };

    if (width == 0u) {
        return 0u;
    }
    if (!isfinite(capacity) || capacity <= 0.0) {
        screen_fill(s, y, x, width, ' ', ST_DEFAULT);
        return width;
    }
    for (uint32_t pos = 0u; pos < width; ++pos) {
        uint32_t age = width - 1u - pos;
        if (age >= count) {
            screen_put(s, y, x + pos, ' ', ST_DEFAULT);
            continue;
        } else {
            double v = hist_get_from_newest(ring, head, count, age);
            double ratio;
            int level;
            if (!isfinite(v) || v < 0.0) {
                v = 0.0;
            }
            ratio = clamp_double(v / capacity, 0.0, 1.0);
            level = (int)(ratio * 7.0);
            if (level < 0) {
                level = 0;
            }
            if (level > 7) {
                level = 7;
            }
            if (ascii) {
                screen_put(s, y, x + pos, (uint32_t)(unsigned char)ascii_levels[level], style);
            } else {
                screen_put(s, y, x + pos, (uint32_t)(0x2581 + level), style);
            }
        }
    }
    return width;
}

static void tui_draw_pcie_inline_row(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t cw,
                                     const mon_device_t *dev, bool h2c, bool ascii)
{
    char info[256];
    uint32_t n;

    tui_build_pcie_dir_info(dev, h2c, false, info, sizeof(info));
    if (strlen(info) + 4u > (size_t)cw) {
        tui_build_pcie_dir_info(dev, h2c, true, info, sizeof(info));
    }
    n = (uint32_t)screen_puts(s, y, x, cw, info, ST_DEFAULT);
    if (tui_pcie_trend_ready(dev) && n + 1u < cw && cw - n - 1u >= 4u) {
        screen_put(s, y, x + n, ' ', ST_DEFAULT);
        (void)tui_draw_trend(s, y, x + n + 1u, cw - n - 1u,
                             h2c ? dev->hist_h2c_rate : dev->hist_c2h_rate,
                             dev->hist_head, dev->hist_count,
                             dev->pcie_capacity_bytes_per_s, ascii, ST_CYAN);
    }
}

static void tui_draw_pcie_trend_full(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t cw,
                                     const mon_device_t *dev, bool h2c, bool ascii)
{
    if (!tui_pcie_trend_ready(dev)) {
        char msg[128];
        if (!tui_pcie_cap_valid(dev)) {
            (void)snprintf(msg, sizeof(msg), "%s trend N/A (no link capacity)",
                           h2c ? "H2C" : "C2H");
        } else {
            (void)snprintf(msg, sizeof(msg), "%s trend warming up", h2c ? "H2C" : "C2H");
        }
        (void)screen_puts(s, y, x, cw, msg, ST_DIM);
        return;
    }
    (void)tui_draw_trend(s, y, x, cw,
                         h2c ? dev->hist_h2c_rate : dev->hist_c2h_rate,
                         dev->hist_head, dev->hist_count,
                         dev->pcie_capacity_bytes_per_s, ascii, ST_CYAN);
}

static void tui_draw_pcie_panel(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t h,
                                uint32_t w, const mon_device_t *dev, bool ascii)
{
    uint32_t cw;
    uint32_t ch;
    uint32_t cy;
    uint32_t cx;
    char link[128];
    char capline[512];

    if (h < 2u || w < 4u) {
        return;
    }
    screen_box(s, y, x, h, w, "PCIe", ascii, ST_TITLE, ST_BORDER);
    cw = w - 2u;
    ch = h - 2u;
    if (cw == 0u || ch == 0u) {
        return;
    }
    cy = y + 1u;
    cx = x + 1u;
    (void)format_link_desc(dev, link, sizeof(link));
    tui_build_pcie_cap_line(dev, link, cw, capline, sizeof(capline));

    if (ch == 1u) {
        char pcth[32], pctc[32], h2cc[32], c2hc[32];
        char cands[4][512];
        const char *pick = NULL;
        tui_format_pcie_pct(dev, true, pcth, sizeof(pcth));
        tui_format_pcie_pct(dev, false, pctc, sizeof(pctc));
        format_rate(dev->rate_valid ? dev->h2c_rate : 0.0, h2cc, sizeof(h2cc), true);
        format_rate(dev->rate_valid ? dev->c2h_rate : 0.0, c2hc, sizeof(c2hc), true);
        (void)snprintf(cands[0], sizeof(cands[0]), "%s  H2C %s C2H %s",
                       link, pcth, pctc);
        (void)snprintf(cands[1], sizeof(cands[1]), "%s  H2C %s C2H %s",
                       link, h2cc, c2hc);
        (void)snprintf(cands[2], sizeof(cands[2]), "H2C %s C2H %s", pcth, pctc);
        (void)snprintf(cands[3], sizeof(cands[3]), "H2C %s C2H %s", h2cc, c2hc);
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (strlen(cands[i]) <= (size_t)cw) {
                pick = cands[i];
                break;
            }
        }
        if (pick == NULL) {
            pick = cands[3];
        }
        (void)screen_puts(s, cy, cx, cw, pick, ST_DEFAULT);
        return;
    }

    (void)screen_puts(s, cy, cx, cw, capline, ST_DEFAULT);
    if (ch == 2u) {
        char h2cf[32], c2hf[32], totf[32];
        char h2cc[32], c2hc[32], totc[32];
        char pcth[32], pctc[32];
        char cands[7][512];
        uint32_t ncands = 0u;
        const char *pick = NULL;
        format_rate(dev->rate_valid ? dev->h2c_rate : 0.0, h2cf, sizeof(h2cf), false);
        format_rate(dev->rate_valid ? dev->c2h_rate : 0.0, c2hf, sizeof(c2hf), false);
        format_rate(dev->rate_valid ? dev->total_rate : 0.0, totf, sizeof(totf), false);
        format_rate(dev->rate_valid ? dev->h2c_rate : 0.0, h2cc, sizeof(h2cc), true);
        format_rate(dev->rate_valid ? dev->c2h_rate : 0.0, c2hc, sizeof(c2hc), true);
        format_rate(dev->rate_valid ? dev->total_rate : 0.0, totc, sizeof(totc), true);
        tui_format_pcie_pct(dev, true, pcth, sizeof(pcth));
        tui_format_pcie_pct(dev, false, pctc, sizeof(pctc));
        (void)snprintf(cands[ncands++], sizeof(cands[0]),
                       "H2C %s (%s)  C2H %s (%s)  Total %s",
                       h2cf, pcth, c2hf, pctc, totf);
        (void)snprintf(cands[ncands++], sizeof(cands[0]),
                       "H2C %s (%s)  C2H %s (%s)  T %s",
                       h2cc, pcth, c2hc, pctc, totc);
        if (!dev->rate_valid) {
            (void)snprintf(cands[ncands++], sizeof(cands[0]),
                           "H2C %s  C2H %s  Total %s  (warming up)",
                           h2cc, c2hc, totc);
        }
        (void)snprintf(cands[ncands++], sizeof(cands[0]),
                       "H2C %s %s  C2H %s %s  T %s",
                       h2cc, pcth, c2hc, pctc, totc);
        (void)snprintf(cands[ncands++], sizeof(cands[0]),
                       "H2C %s %s  C2H %s %s", h2cc, pcth, c2hc, pctc);
        (void)snprintf(cands[ncands++], sizeof(cands[0]),
                       "H2C %s  C2H %s", h2cc, c2hc);
        for (uint32_t i = 0u; i < ncands; ++i) {
            if (strlen(cands[i]) <= (size_t)cw) {
                pick = cands[i];
                break;
            }
        }
        if (pick == NULL) {
            pick = cands[ncands - 1u];
        }
        (void)screen_puts(s, cy + 1u, cx, cw, pick, ST_DEFAULT);
        return;
    }

    if (ch == 3u) {
        tui_draw_pcie_inline_row(s, cy + 1u, cx, cw, dev, true, ascii);
        tui_draw_pcie_inline_row(s, cy + 2u, cx, cw, dev, false, ascii);
        return;
    }

    if (ch == 4u) {
        char totf[32], totc[32];
        char line[256];
        format_rate(dev->rate_valid ? dev->total_rate : 0.0, totf, sizeof(totf), false);
        format_rate(dev->rate_valid ? dev->total_rate : 0.0, totc, sizeof(totc), true);
        tui_draw_pcie_inline_row(s, cy + 1u, cx, cw, dev, true, ascii);
        tui_draw_pcie_inline_row(s, cy + 2u, cx, cw, dev, false, ascii);
        if (!dev->rate_valid) {
            (void)snprintf(line, sizeof(line), "Total %s  (warming up)", totf);
        } else if (!tui_pcie_cap_valid(dev)) {
            (void)snprintf(line, sizeof(line), "Total %s  (link capacity N/A)", totf);
        } else {
            (void)snprintf(line, sizeof(line), "Total %s  (H2C+C2H)", totf);
        }
        if (strlen(line) > (size_t)cw) {
            (void)snprintf(line, sizeof(line), "Total %s", totc);
        }
        (void)screen_puts(s, cy + 3u, cx, cw, line, ST_DIM);
        return;
    }

    {
        char info[256];
        tui_build_pcie_dir_info(dev, true, false, info, sizeof(info));
        if (strlen(info) > (size_t)cw) {
            tui_build_pcie_dir_info(dev, true, true, info, sizeof(info));
        }
        (void)screen_puts(s, cy + 1u, cx, cw, info, ST_DEFAULT);
        tui_draw_pcie_trend_full(s, cy + 2u, cx, cw, dev, true, ascii);
        tui_build_pcie_dir_info(dev, false, false, info, sizeof(info));
        if (strlen(info) > (size_t)cw) {
            tui_build_pcie_dir_info(dev, false, true, info, sizeof(info));
        }
        (void)screen_puts(s, cy + 3u, cx, cw, info, ST_DEFAULT);
        tui_draw_pcie_trend_full(s, cy + 4u, cx, cw, dev, false, ascii);
    }
}

static void tui_draw_tile_cell(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t width,
                               const mon_device_t *dev, uint32_t idx, bool ascii)
{
    char prefix[32];
    char pctbuf[32];
    char meta_full[96];
    char meta_compact[96];
    const char *meta = "";
    size_t meta_len = 0u;
    uint32_t plen;
    uint32_t pctlen;
    uint32_t avail;
    uint32_t barw;
    uint32_t used;
    uint32_t curx;
    double pct;
    litenpu_monitor_core_t zero_core;
    const litenpu_monitor_core_t *core;

    if (width == 0u) {
        return;
    }
    pct = dev->util_valid ? dev->core_util[idx] : 0.0;
    pct = clamp_double(pct, 0.0, 100.0);
    memset(&zero_core, 0, sizeof(zero_core));
    core = (dev->have_snapshot && idx < dev->snap.num_cores) ? &dev->snap.cores[idx] : &zero_core;

    if (width >= 34u) {
        (void)snprintf(prefix, sizeof(prefix), "Tile %" PRIu32 " ", idx);
    } else {
        (void)snprintf(prefix, sizeof(prefix), "T%" PRIu32 " ", idx);
    }
    plen = (uint32_t)strlen(prefix);
    if (plen >= width) {
        (void)screen_puts(s, y, x, width, prefix, ST_CYAN);
        return;
    }
    (void)snprintf(pctbuf, sizeof(pctbuf), "%5.1f%%", pct);
    pctlen = (uint32_t)strlen(pctbuf);
    /* Width-6 percentage (right aligned); small non-zero values get 2 decimals. */
    {
        char compact[32];
        format_pct_compact(pct, compact, sizeof(compact));
        if (strlen(compact) < 6u) {
            (void)snprintf(pctbuf, sizeof(pctbuf), "%5s", compact);
        } else {
            (void)snprintf(pctbuf, sizeof(pctbuf), "%s", compact);
        }
        pctlen = (uint32_t)strlen(pctbuf);
    }
    if (plen + 1u + pctlen + 4u > width) {
        (void)screen_puts(s, y, x, width, prefix, ST_CYAN);
        if (plen < width) {
            (void)screen_puts(s, y, x + plen, width - plen, pctbuf, tui_util_style(pct));
        }
        return;
    }
    (void)snprintf(meta_full, sizeof(meta_full),
                   "  act %" PRIu32 "  fl %" PRIu32 "/%" PRIu32 "  rst %" PRIu32,
                   core->active_jobs, core->in_flight_descs, core->queued_descs,
                   core->watchdog_resets);
    (void)snprintf(meta_compact, sizeof(meta_compact),
                   " a%" PRIu32 " f%" PRIu32 "/%" PRIu32 " r%" PRIu32,
                   core->active_jobs, core->in_flight_descs, core->queued_descs,
                   core->watchdog_resets);
    avail = width - plen - 1u - pctlen;
    if (avail >= (uint32_t)strlen(meta_full) + 36u) {
        meta = meta_full;
    } else if (avail >= (uint32_t)strlen(meta_compact) + 30u) {
        meta = meta_compact;
    } else {
        meta = "";
    }
    meta_len = strlen(meta);
    barw = avail - (uint32_t)meta_len;
    if (barw > 48u) {
        barw = 48u;
    }
    if (barw < 4u) {
        barw = 4u;
    }
    if (plen + barw + 1u + pctlen > width) {
        (void)screen_puts(s, y, x, width, prefix, ST_CYAN);
        if (plen < width) {
            (void)screen_puts(s, y, x + plen, width - plen, pctbuf, tui_util_style(pct));
        }
        return;
    }
    (void)screen_puts(s, y, x, plen, prefix, ST_CYAN);
    curx = x + plen;
    curx += tui_draw_bar(s, y, curx, barw, pct, ascii);
    screen_put(s, y, curx, ' ', ST_DEFAULT);
    curx += 1u;
    (void)screen_puts(s, y, curx, pctlen, pctbuf, tui_util_style(pct));
    curx += pctlen;
    used = curx - x;
    if (meta_len > 0u && used + (uint32_t)meta_len <= width) {
        (void)screen_puts(s, y, curx, width - used, meta, ST_DEFAULT);
    }
}

static void tui_draw_util_panel(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t h,
                                uint32_t w, const mon_device_t *dev, uint32_t ncols,
                                bool ascii)
{
    uint32_t cw;
    uint32_t ch;
    uint32_t cy;
    uint32_t cx;
    uint32_t nc;
    uint32_t core_rows;
    double pct;
    uint32_t barw;
    char pbuf[32];
    char aggbuf[32];
    uint32_t used;

    if (h < 2u || w < 4u) {
        return;
    }
    screen_box(s, y, x, h, w, "NPU Utilization", ascii, ST_TITLE, ST_BORDER);
    cw = w - 2u;
    ch = h - 2u;
    if (cw == 0u || ch == 0u) {
        return;
    }
    cy = y + 1u;
    cx = x + 1u;
    nc = dev->info.num_cores;
    if (nc > MON_MAX_CORES) {
        nc = MON_MAX_CORES;
    }
    if (ncols == 0u) {
        ncols = 1u;
    }
    core_rows = (nc + ncols - 1u) / ncols;
    if (core_rows == 0u) {
        core_rows = 1u;
    }

    pct = dev->util_valid ? dev->overall_util : 0.0;
    pct = clamp_double(pct, 0.0, 100.0);
    format_pct_compact(pct, pbuf, sizeof(pbuf));
    {
        double agg = dev->util_valid ? dev->aggregate_util : 0.0;
        const char *prefix;
        char status[32];
        char sum_piece[64];
        size_t prefix_len;
        size_t pct_len;
        size_t status_len;
        size_t sum_len;
        uint32_t sparkw = 0u;
        uint32_t gap = 0u;
        bool show_sum = false;
        bool show_spark = false;
        uint32_t n;
        const uint32_t min_bar = 32u;
        const uint32_t spark_target = 10u;

        if (nc > 0u) {
            agg = clamp_double(agg, 0.0, (double)nc * 100.0);
        } else {
            agg = 0.0;
        }
        format_pct_compact(agg, aggbuf, sizeof(aggbuf));
        if (dev->clock_warning) {
            copy_str(status, sizeof(status), " !clk");
        } else if (!dev->util_valid) {
            copy_str(status, sizeof(status), " warming up");
        } else {
            status[0] = '\0';
        }
        prefix = (cw >= 72u) ? "Overall avg " : "Overall ";
        prefix_len = strlen(prefix);
        pct_len = strlen(pbuf);
        status_len = strlen(status);
        (void)snprintf(sum_piece, sizeof(sum_piece), " sum %s", aggbuf);
        sum_len = strlen(sum_piece);
        barw = 0u;
        if (cw > prefix_len + 1u + pct_len + status_len) {
            uint32_t avail = cw - (uint32_t)(prefix_len + 1u + pct_len + status_len);
            if (avail >= (uint32_t)sum_len + 2u + spark_target + min_bar) {
                show_sum = true;
                show_spark = true;
                gap = 2u;
                sparkw = spark_target;
                barw = avail - (uint32_t)sum_len - gap - sparkw;
            } else if (avail >= (uint32_t)sum_len + min_bar) {
                show_sum = true;
                barw = avail - (uint32_t)sum_len;
            } else if (avail >= 2u + spark_target + min_bar) {
                show_spark = true;
                gap = 2u;
                sparkw = spark_target;
                barw = avail - gap - sparkw;
            } else {
                barw = avail;
            }
            if (barw > 64u) {
                barw = 64u;
            }
        }
        used = 0u;
        if (used < cw) {
            n = (uint32_t)screen_puts(s, cy, cx + used, cw - used, prefix, ST_CYAN);
            used += n;
        }
        if (barw >= 2u && used + barw + 1u + pct_len <= cw) {
            used += tui_draw_bar(s, cy, cx + used, barw, pct, ascii);
            if (used < cw) {
                screen_put(s, cy, cx + used, ' ', ST_DEFAULT);
                used += 1u;
            }
            if (used < cw) {
                n = (uint32_t)screen_puts(s, cy, cx + used, cw - used, pbuf,
                                          dev->util_valid ? tui_util_style(pct) : ST_DIM);
                used += n;
            }
        } else if (used < cw) {
            n = (uint32_t)screen_puts(s, cy, cx + used, cw - used, pbuf,
                                      dev->util_valid ? tui_util_style(pct) : ST_DIM);
            used += n;
        }
        if (status[0] != '\0' && used < cw) {
            n = (uint32_t)screen_puts(s, cy, cx + used, cw - used, status,
                                      dev->clock_warning ? ST_WARN : ST_DIM);
            used += n;
        }
        if (show_sum && used < cw) {
            n = (uint32_t)screen_puts(s, cy, cx + used, cw - used, sum_piece,
                                      tui_util_style(pct));
            used += n;
        }
        if (show_spark && gap + sparkw > 0u && used + gap + sparkw <= cw) {
            screen_fill(s, cy, cx + used, gap, ' ', ST_DEFAULT);
            used += gap;
            (void)tui_draw_sparkline(s, cy, cx + used, sparkw,
                                     dev->hist_util, dev->hist_head, dev->hist_count,
                                     false, ascii, ST_CYAN);
            used += sparkw;
        }
    }
    if (used > cw) {
        used = cw;
    }

    if (ch > 1u) {
        uint32_t colw = cw / ncols;
        if (colw == 0u) {
            return;
        }
        for (uint32_t r = 0u; r < core_rows && (1u + r) < ch; ++r) {
            uint32_t rowy = cy + 1u + r;
            for (uint32_t j = 0u; j < ncols; ++j) {
                uint32_t idx = r * ncols + j;
                uint32_t colx;
                uint32_t cellw;
                if (idx >= nc) {
                    continue;
                }
                colx = cx + j * colw;
                cellw = (j + 1u == ncols) ? (cx + cw - colx) : (colw - 1u);
                if (cellw == 0u || colx >= cx + cw) {
                    continue;
                }
                if (colx + cellw > cx + cw) {
                    cellw = cx + cw - colx;
                }
                tui_draw_tile_cell(s, rowy, colx, cellw, dev, idx, ascii);
            }
        }
    }
}

static void tui_field(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t w, const char *text,
                      bool right_align, uint8_t style)
{
    size_t len = strlen(text);
    if (w == 0u) {
        return;
    }
    if (right_align && len < (size_t)w) {
        uint32_t pad = (uint32_t)((size_t)w - len);
        (void)screen_puts(s, y, x + pad, (uint32_t)len, text, style);
    } else {
        (void)screen_puts(s, y, x, w, text, style);
    }
}

static void tui_draw_process_panel(tui_screen_t *s, uint32_t y, uint32_t x, uint32_t h,
                                   uint32_t w, const mon_device_t *dev, mon_sort_t sort,
                                   bool ascii)
{
    uint32_t cw;
    uint32_t ch;
    uint32_t cy;
    uint32_t cx;
    uint32_t nc;
    uint32_t comm_w;
    bool show_cores;
    char title[128];
    uint32_t colw_pid = 6u;
    uint32_t colw_npu = 6u;
    uint32_t colw_core = 5u;
    uint32_t colw_mem = 10u;
    uint32_t colw_memp = 6u;
    uint32_t colw_jobs = 12u;
    uint32_t x_pid;
    uint32_t x_comm;
    uint32_t x_npu;
    uint32_t x_mem;
    uint32_t x_memp;
    uint32_t x_jobs;
    uint32_t x_core[MON_MAX_CORES];

    if (h < 2u || w < 4u) {
        return;
    }
    (void)snprintf(title, sizeof(title), "Processes (%" PRIu32 ")  sort: %s",
                   dev->num_procs, sort_name(sort));
    screen_box(s, y, x, h, w, title, ascii, ST_TITLE, ST_BORDER);
    cw = w - 2u;
    ch = h - 2u;
    if (cw == 0u || ch == 0u) {
        return;
    }
    cy = y + 1u;
    cx = x + 1u;
    nc = dev->info.num_cores;
    if (nc > MON_MAX_CORES) {
        nc = MON_MAX_CORES;
    }
    if (ch == 1u) {
        char line[256];
        if (dev->num_procs == 0u) {
            copy_str(line, sizeof(line), "No active NPU client processes");
        } else {
            const mon_proc_row_t *p = &dev->procs[0];
            char ps[32];
            char ms[32];
            format_pct_compact(p->util_pct, ps, sizeof(ps));
            format_bytes(p->memory_bytes, ms, sizeof(ms), true);
            (void)snprintf(line, sizeof(line),
                           "Procs %" PRIu32 "  top %s(%" PRIu32 ")  %s  %s",
                           dev->num_procs, p->comm, p->pid, ps, ms);
            if (strlen(line) > (size_t)cw) {
                (void)snprintf(line, sizeof(line), "Procs %" PRIu32 "  top %s %s",
                               dev->num_procs, p->comm, ps);
            }
        }
        (void)screen_puts(s, cy, cx, cw, line, ST_DEFAULT);
        return;
    }

    {
        uint32_t fixed_no_cores = colw_pid + colw_npu + colw_mem + colw_memp + colw_jobs + 5u;
        uint32_t fixed_with_cores = fixed_no_cores + nc * (colw_core + 1u);
        show_cores = false;
        if (nc > 0u && fixed_with_cores + 8u <= cw) {
            show_cores = true;
            comm_w = cw - fixed_with_cores;
            if (comm_w > 24u) {
                comm_w = 24u;
            }
            if (comm_w < 8u) {
                comm_w = 8u;
            }
        } else {
            if (cw > fixed_no_cores) {
                comm_w = cw - fixed_no_cores;
                if (comm_w > 24u) {
                    comm_w = 24u;
                }
                if (comm_w < 4u) {
                    comm_w = 4u;
                }
            } else {
                comm_w = 4u;
            }
        }
    }

    x_pid = cx;
    x_comm = x_pid + colw_pid + 1u;
    x_npu = x_comm + comm_w + 1u;
    if (show_cores) {
        for (uint32_t c = 0u; c < nc; ++c) {
            x_core[c] = x_npu + colw_npu + 1u + c * (colw_core + 1u);
        }
        x_mem = x_npu + colw_npu + 1u + nc * (colw_core + 1u);
    } else {
        x_mem = x_npu + colw_npu + 1u;
    }
    x_memp = x_mem + colw_mem + 1u;
    x_jobs = x_memp + colw_memp + 1u;

    /* Header row. */
    if (ch >= 2u) {
        tui_field(s, cy, x_pid, colw_pid, "PID", true, ST_CYAN);
        tui_field(s, cy, x_comm, comm_w, "PROCESS", false, ST_CYAN);
        tui_field(s, cy, x_npu, colw_npu, "NPU%", true, ST_CYAN);
        if (show_cores) {
            for (uint32_t c = 0u; c < nc; ++c) {
                char hdr[16];
                (void)snprintf(hdr, sizeof(hdr), "T%" PRIu32 "%%", c);
                tui_field(s, cy, x_core[c], colw_core, hdr, true, ST_CYAN);
            }
        }
        tui_field(s, cy, x_mem, colw_mem, "MEMORY", true, ST_CYAN);
        tui_field(s, cy, x_memp, colw_memp, "MEM%", true, ST_CYAN);
        tui_field(s, cy, x_jobs, colw_jobs, "JOBS", true, ST_CYAN);
    }

    if (dev->num_procs == 0u) {
        uint32_t my = (ch >= 2u) ? (cy + 1u) : cy;
        if (my < cy + ch) {
            (void)screen_puts(s, my, cx, cw, "No active NPU client processes", ST_DIM);
        }
        return;
    }

    {
        uint32_t max_rows = (ch > 1u) ? (ch - 1u) : 0u;
        uint32_t limit;
        bool overflow = false;

        if (max_rows == 0u) {
            return;
        }
        if (dev->num_procs > max_rows) {
            overflow = true;
            limit = (max_rows > 1u) ? (max_rows - 1u) : max_rows;
        } else {
            limit = dev->num_procs;
        }
        for (uint32_t i = 0u; i < limit; ++i) {
            const mon_proc_row_t *p = &dev->procs[i];
            uint32_t rowy = cy + 1u + i;
            uint8_t base_style = (i == 0u) ? ST_TOPROW : ST_DEFAULT;
            char pid_s[32], npu_s[32], mem_s[32], memp_s[32], jobs_s[64];

            if (rowy >= cy + ch) {
                break;
            }
            (void)snprintf(pid_s, sizeof(pid_s), "%" PRIu32, p->pid);
            {
                char pctstr[32];
                format_pct_compact(p->util_pct, pctstr, sizeof(pctstr));
                (void)snprintf(npu_s, sizeof(npu_s), "%5s", pctstr);
            }
            format_bytes(p->memory_bytes, mem_s, sizeof(mem_s), false);
            {
                char pctstr[32];
                format_pct_compact(p->memory_pct, pctstr, sizeof(pctstr));
                (void)snprintf(memp_s, sizeof(memp_s), "%5s", pctstr);
            }
            (void)snprintf(jobs_s, sizeof(jobs_s), "%" PRIu32 "/%" PRIu64,
                           p->active_jobs, p->submitted_jobs);

            tui_field(s, rowy, x_pid, colw_pid, pid_s, true, base_style);
            tui_field(s, rowy, x_comm, comm_w, p->comm, false, base_style);
            tui_field(s, rowy, x_npu, colw_npu, npu_s, true,
                      tui_util_style(p->util_pct));
            if (show_cores) {
                for (uint32_t c = 0u; c < nc; ++c) {
                    char cpct[32];
                    (void)snprintf(cpct, sizeof(cpct), "%.1f", p->per_core_util_pct[c]);
                    tui_field(s, rowy, x_core[c], colw_core, cpct, true,
                              tui_util_style(p->per_core_util_pct[c]));
                }
            }
            tui_field(s, rowy, x_mem, colw_mem, mem_s, true, base_style);
            tui_field(s, rowy, x_memp, colw_memp, memp_s, true, base_style);
            tui_field(s, rowy, x_jobs, colw_jobs, jobs_s, true, base_style);
        }
        if (overflow && max_rows > 1u) {
            uint32_t rowy = cy + ch - 1u;
            char msg[64];
            uint32_t more = dev->num_procs - limit;
            (void)snprintf(msg, sizeof(msg), "... +%" PRIu32 " more (resize)", more);
            (void)screen_puts(s, rowy, cx, cw, msg, ST_DIM);
        }
    }
}

static void tui_draw_banner(tui_screen_t *s, uint32_t y, const char *text, uint8_t style)
{
    screen_fill(s, y, 0u, s->cols, ' ', style);
    (void)screen_puts(s, y, 0u, s->cols, text, style);
}

static void tui_format_tab(const mon_device_t *d, uint32_t idx, bool selected, char *out,
                           size_t cap)
{
    char uri_s[MON_URI_MAX];
    sanitize_copy(d->uri, uri_s, sizeof(uri_s));
    (void)snprintf(out, cap, "[%" PRIu32 "] %s%s%s", idx, uri_s,
                   selected ? " *" : "", (d->error[0] != '\0') ? " !" : "");
}

static void tui_draw_header(tui_screen_t *s, const mon_app_t *app, const mon_opts_t *opts)
{
    char hz[32];
    char right_full[192];
    char right_medium[128];
    char right_short[64];
    const char *right = "";
    size_t right_len = 0u;
    char title_full[64];
    char title_short[32];
    const char *title;
    const mon_device_t *sel_dev = NULL;
    bool sel_clk_warn = false;
    bool sel_assumed;
    double sel_hz = MON_DEFAULT_NPU_HZ;
    const char *sel_src = "assumed";
    char tabs[LITENPU_MONITOR_MAX_DEVICES][MON_URI_MAX + 32u];
    size_t tab_len[LITENPU_MONITOR_MAX_DEVICES];
    size_t tabs_total = 0u;
    uint32_t left_avail;
    uint32_t tx;

    (void)opts;
    screen_fill(s, 0u, 0u, s->cols, ' ', ST_DEFAULT);
    if (app->num_devs > 0u && app->selected < app->num_devs) {
        sel_dev = &app->devs[app->selected];
        sel_hz = sel_dev->npu_hz;
        sel_assumed = sel_dev->npu_hz_estimated;
        sel_src = (sel_dev->npu_hz_source != NULL) ? sel_dev->npu_hz_source : "assumed";
        sel_clk_warn = sel_dev->clock_warning;
    } else {
        bool mixed = false;
        compute_app_clock_summary(app, &sel_hz, &sel_assumed, &sel_src, &mixed);
        (void)mixed;
    }
    format_npu_hz(sel_hz, hz, sizeof(hz));

    (void)snprintf(right_full, sizeof(right_full),
                   "NPU %s (%s)  int %" PRIu32 "ms  #%" PRIu32 "%s%s",
                   hz, sel_src, app->interval_ms, app->sample_seq,
                   app->paused ? "  PAUSED" : "",
                   sel_clk_warn ? "  !clk" : "");
    (void)snprintf(right_medium, sizeof(right_medium), "NPU %s (%s)%s%s", hz, sel_src,
                   app->paused ? " PAUSED" : "",
                   sel_clk_warn ? " !clk" : "");
    (void)snprintf(right_short, sizeof(right_short), "%s%s%s",
                   app->paused ? "PAUSED" : "",
                   sel_assumed ? (app->paused ? " assumed" : "assumed") : "",
                   sel_clk_warn ? ((app->paused || sel_assumed) ? " !clk" : "!clk") : "");

    (void)snprintf(title_full, sizeof(title_full), "LiteNPU Monitor %s", MON_APP_VERSION);
    (void)snprintf(title_short, sizeof(title_short), "LiteNPU");
    {
        size_t total = 0u;
        for (uint32_t i = 0u; i < app->num_devs; ++i) {
            tui_format_tab(&app->devs[i], i, i == app->selected, tabs[i], sizeof(tabs[i]));
            tab_len[i] = strlen(tabs[i]);
            total += tab_len[i];
            if (i > 0u) {
                total += 1u;
            }
        }
        tabs_total = total;
    }

    {
        const char *right_cands[3];
        const char *title_cands[2];
        size_t rl[3];
        size_t tl[2];
        static const int order[6][2] = {
            { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 2, 0 }, { 2, 1 }
        };

        right_cands[0] = right_full;
        right_cands[1] = right_medium;
        right_cands[2] = right_short;
        title_cands[0] = title_full;
        title_cands[1] = title_short;
        for (int ri = 0; ri < 3; ++ri) {
            rl[ri] = strlen(right_cands[ri]);
        }
        for (int ti = 0; ti < 2; ++ti) {
            tl[ti] = strlen(title_cands[ti]);
        }
        right = NULL;
        title = NULL;
        for (int k = 0; k < 6; ++k) {
            int ri = order[k][0];
            int ti = order[k][1];
            size_t left = tl[ti] + ((tabs_total > 0u) ? (1u + tabs_total) : 0u);
            size_t need = left + ((rl[ri] > 0u) ? (1u + rl[ri]) : 0u);
            if (need <= (size_t)s->cols) {
                right = right_cands[ri];
                title = title_cands[ti];
                break;
            }
        }
        if (right == NULL) {
            for (int ri = 0; ri < 3 && right == NULL; ++ri) {
                for (int ti = 0; ti < 2; ++ti) {
                    size_t need = tl[ti] + ((rl[ri] > 0u) ? (1u + rl[ri]) : 0u) + 1u;
                    if (need <= (size_t)s->cols) {
                        right = right_cands[ri];
                        title = title_cands[ti];
                        break;
                    }
                }
            }
            if (right == NULL) {
                right = right_short;
                title = title_short;
            }
        }
        right_len = strlen(right);
    }
    if (right_len > 0u && right_len < (size_t)s->cols) {
        (void)screen_puts(s, 0u, s->cols - (uint32_t)right_len, (uint32_t)right_len,
                          right, ST_CYAN);
    }
    left_avail = (right_len > 0u && right_len + 1u < (size_t)s->cols)
        ? (uint32_t)(s->cols - right_len - 1u)
        : s->cols;
    if (left_avail > 0u) {
        uint32_t tw = (uint32_t)screen_puts(s, 0u, 0u, left_avail, title, ST_TITLE);
        tx = tw;
        if (tx < left_avail && app->num_devs > 0u) {
            tx += (uint32_t)screen_puts(s, 0u, tx, left_avail - tx, " ", ST_DEFAULT);
            if (tabs_total + 1u <= (size_t)(left_avail - tx)) {
                for (uint32_t i = 0u; i < app->num_devs && tx < left_avail; ++i) {
                    uint8_t st = (i == app->selected) ? ST_TAB_SEL : ST_TAB;
                    tx += (uint32_t)screen_puts(s, 0u, tx, left_avail - tx, tabs[i], st);
                    if (i + 1u < app->num_devs && tx < left_avail) {
                        screen_put(s, 0u, tx, ' ', ST_DEFAULT);
                        tx += 1u;
                    }
                }
            } else {
                uint32_t start = app->selected;
                uint32_t end = app->selected + 1u;
                uint32_t used = (uint32_t)tab_len[app->selected] + 2u;
                bool grew = true;
                while (grew) {
                    grew = false;
                    if (end < app->num_devs && used + 1u + (uint32_t)tab_len[end] <=
                        left_avail - tx) {
                        used += 1u + (uint32_t)tab_len[end];
                        end += 1u;
                        grew = true;
                    }
                    if (start > 0u && used + 1u + (uint32_t)tab_len[start - 1u] <=
                        left_avail - tx) {
                        used += 1u + (uint32_t)tab_len[start - 1u];
                        start -= 1u;
                        grew = true;
                    }
                }
                if (start > 0u && tx + 2u <= left_avail) {
                    tx += (uint32_t)screen_puts(s, 0u, tx, left_avail - tx, "..", ST_DIM);
                    if (tx < left_avail) {
                        screen_put(s, 0u, tx++, ' ', ST_DEFAULT);
                    }
                }
                for (uint32_t i = start; i < end && tx < left_avail; ++i) {
                    uint8_t st = (i == app->selected) ? ST_TAB_SEL : ST_TAB;
                    tx += (uint32_t)screen_puts(s, 0u, tx, left_avail - tx, tabs[i], st);
                    if (i + 1u < end && tx < left_avail) {
                        screen_put(s, 0u, tx++, ' ', ST_DEFAULT);
                    }
                }
                if (end < app->num_devs && tx + 2u <= left_avail) {
                    tx += (uint32_t)screen_puts(s, 0u, tx, left_avail - tx, "..", ST_DIM);
                }
            }
            if (tx + 3u < left_avail && app->selected < app->num_devs) {
                char nm[48];
                char info[64];
                sanitize_copy(app->devs[app->selected].info.name, nm, sizeof(nm));
                if (nm[0] != '\0') {
                    (void)snprintf(info, sizeof(info), "  %s", nm);
                    (void)screen_puts(s, 0u, tx, left_avail - tx, info, ST_DIM);
                }
            }
        }
    }
}

static void tui_draw_footer(tui_screen_t *s, const mon_app_t *app, bool ascii)
{
    uint32_t y = s->rows - 1u;
    const char *text;

    screen_fill(s, y, 0u, s->cols, ' ', ST_DEFAULT);
    if (app->help) {
        text = (s->cols >= 40u) ? "q quit  h/?/Esc close help" : "q quit  Esc help";
    } else if (s->cols >= 78u) {
        text = ascii
            ? "q quit  Tab/Left/Right switch  s sort  p pause  r reset  a ascii  h help"
            : "q quit  Tab/\xe2\x86\x90/\xe2\x86\x92 switch  s sort  p pause  r reset  a ascii  h help";
    } else if (s->cols >= 52u) {
        text = ascii
            ? "q quit  Tab/<-/-> switch  s sort  p pause  h help"
            : "q quit  Tab/\xe2\x86\x90/\xe2\x86\x92 switch  s sort  p pause  h help";
    } else {
        text = "q quit  h help";
    }
    (void)screen_puts(s, y, 0u, s->cols, text, ST_DIM);
}

static void tui_draw_help_overlay(tui_screen_t *s, bool ascii)
{
    static const char *const lines[] = {
        "LiteNPU Monitor - Help",
        "",
        "q / Ctrl-C         Quit",
        "Tab, Shift-Tab     Switch NPU tab",
        "Left / Right       Switch NPU tab",
        "1..9               Jump to NPU tab",
        "s                  Cycle process sort",
        "p                  Pause / resume sampling",
        "r                  Reset baselines & history",
        "a                  Toggle Unicode / ASCII glyphs",
        "h / ?              Toggle this help",
        "Esc                Close help",
        "",
        "Sort order: util -> mem -> pid -> name"
    };
    const uint32_t nlines = (uint32_t)(sizeof(lines) / sizeof(lines[0]));
    uint32_t max_len = 0u;
    uint32_t bw;
    uint32_t bh;
    uint32_t by;
    uint32_t bx;

    for (uint32_t i = 0u; i < nlines; ++i) {
        size_t l = strlen(lines[i]);
        if (l > max_len) {
            max_len = (uint32_t)l;
        }
    }
    bw = max_len + 4u;
    if (bw > s->cols - 2u) {
        bw = (s->cols > 2u) ? (s->cols - 2u) : s->cols;
    }
    if (bw < 4u) {
        bw = s->cols;
    }
    bh = nlines + 2u;
    if (bh > s->rows - 2u) {
        bh = (s->rows > 2u) ? (s->rows - 2u) : s->rows;
    }
    by = (s->rows > bh) ? ((s->rows - bh) / 2u) : 0u;
    bx = (s->cols > bw) ? ((s->cols - bw) / 2u) : 0u;
    screen_box(s, by, bx, bh, bw, "Help", ascii, ST_TITLE, ST_BORDER);
    if (bh <= 2u || bw <= 2u) {
        return;
    }
    for (uint32_t i = 0u; i < nlines && i + 1u < bh - 1u; ++i) {
        uint8_t st = (i == 0u) ? ST_TITLE : ST_DEFAULT;
        (void)screen_puts(s, by + 1u + i, bx + 1u, bw - 2u, lines[i], st);
    }
}

static bool tui_render(tui_screen_t *s, mon_buf_t *frame, const mon_app_t *app,
                       const mon_opts_t *opts, bool clear_screen)
{
    uint32_t rows = s->rows;
    uint32_t cols = s->cols;
    const mon_device_t *dev;
    uint32_t nc;
    uint32_t ncols;
    uint32_t core_rows;
    uint32_t util_h;
    uint32_t body_start;
    uint32_t body_end;
    uint32_t body_h;
    bool banner = false;
    char banner_text[MON_ERROR_MAX + MON_URI_MAX + 64];
    uint8_t banner_style = ST_ERROR;
    uint32_t mem_h = 0u;
    uint32_t pcie_h = 0u;
    uint32_t y;

    screen_clear(s);

    if (cols < MON_MIN_TERM_COLS || rows < MON_MIN_TERM_ROWS) {
        char msg[128];
        (void)screen_puts(s, 0u, 0u, cols, "LiteNPU Monitor", ST_TITLE);
        (void)snprintf(msg, sizeof(msg), "Terminal too small (min %ux%u)",
                       MON_MIN_TERM_COLS, MON_MIN_TERM_ROWS);
        (void)screen_puts(s, 1u, 0u, cols, msg, ST_WARN);
        (void)screen_puts(s, 2u, 0u, cols, "Resize or press q to quit.", ST_DEFAULT);
        if (rows > 0u) {
            screen_fill(s, rows - 1u, 0u, cols, ' ', ST_DEFAULT);
            (void)screen_puts(s, rows - 1u, 0u, cols, "q quit", ST_DIM);
        }
        return tui_serialize(s, frame, !opts->no_color, clear_screen);
    }

    if (app->num_devs == 0u) {
        (void)screen_puts(s, 0u, 0u, cols, "LiteNPU Monitor - no devices opened", ST_ERROR);
        return tui_serialize(s, frame, !opts->no_color, clear_screen);
    }
    dev = &app->devs[app->selected];
    nc = dev->info.num_cores;
    if (nc > MON_MAX_CORES) {
        nc = MON_MAX_CORES;
    }

    tui_draw_header(s, app, opts);
    tui_draw_footer(s, app, opts->ascii);

    if (dev->error[0] != '\0') {
        char uri_s[MON_URI_MAX];
        char err_s[MON_ERROR_MAX];
        sanitize_copy(dev->uri, uri_s, sizeof(uri_s));
        sanitize_copy(dev->error, err_s, sizeof(err_s));
        (void)snprintf(banner_text, sizeof(banner_text), "! ERROR [%s]: %s", uri_s, err_s);
        banner = true;
        banner_style = ST_ERROR;
    } else if (dev->clock_warning) {
        (void)snprintf(banner_text, sizeof(banner_text),
                       "! !clk: utilization exceeded 100%%; check --npu-hz / LITENPU_NPU_HZ");
        banner = true;
        banner_style = ST_WARN;
    }

    body_start = 1u;
    if (banner) {
        tui_draw_banner(s, 1u, banner_text, banner_style);
        body_start = 2u;
    }
    body_end = rows - 1u;
    if (body_end <= body_start) {
        if (app->help) {
            tui_draw_help_overlay(s, opts->ascii);
        }
        return tui_serialize(s, frame, !opts->no_color, clear_screen);
    }
    body_h = body_end - body_start;

    ncols = 1u;
    if (nc > 4u) {
        if (cols >= 72u && body_h >= (3u + nc) + 15u) {
            ncols = 1u;
        } else if (cols >= 72u &&
                   body_h >= (3u + ((nc + 1u) / 2u)) + 10u) {
            ncols = 2u;
        } else {
            ncols = 3u;
        }
    } else if (nc > 2u && cols < 68u && cols >= 52u) {
        ncols = 2u;
    } else {
        ncols = 1u;
    }
    if (ncols == 0u) {
        ncols = 1u;
    }
    core_rows = (nc + ncols - 1u) / ncols;
    if (core_rows == 0u) {
        core_rows = 1u;
    }
    util_h = 3u + core_rows;
    while (nc > ncols && ncols < 3u && body_h < util_h + 10u) {
        ncols += 1u;
        core_rows = (nc + ncols - 1u) / ncols;
        if (core_rows == 0u) {
            core_rows = 1u;
        }
        util_h = 3u + core_rows;
    }

    if (body_h >= util_h + 4u + 7u + 4u) {
        mem_h = 4u;
        pcie_h = 7u;
    } else if (body_h >= util_h + 3u + 5u + 4u) {
        mem_h = 3u;
        pcie_h = 5u;
    } else if (body_h >= util_h + 3u + 4u + 4u) {
        mem_h = 3u;
        pcie_h = 4u;
    } else {
        mem_h = 3u;
        pcie_h = 3u;
    }

    y = body_start;
    tui_draw_memory_panel(s, y, 0u, mem_h, cols, dev, opts->ascii);
    y += mem_h;
    tui_draw_pcie_panel(s, y, 0u, pcie_h, cols, dev, opts->ascii);
    y += pcie_h;
    tui_draw_util_panel(s, y, 0u, util_h, cols, dev, ncols, opts->ascii);
    y += util_h;
    if (y < body_end) {
        tui_draw_process_panel(s, y, 0u, body_end - y, cols, dev, app->sort, opts->ascii);
    }
    if (app->help) {
        tui_draw_help_overlay(s, opts->ascii);
    }
    return tui_serialize(s, frame, !opts->no_color, clear_screen);
}

/* TUI Serialization ---------------------------------------------------------------------------- */

static bool tui_serialize(const tui_screen_t *s, mon_buf_t *out, bool color, bool clear_screen)
{
    const char *cur_sgr = "";

    out->len = 0u;
    if (out->data != NULL) {
        out->data[0] = '\0';
    }
    if (clear_screen) {
        buf_append(out, "\x1b[2J");
    }
    buf_append(out, "\x1b[H");
    for (uint32_t y = 0u; y < s->rows; ++y) {
        cur_sgr = "";
        for (uint32_t x = 0u; x < s->cols; ++x) {
            const tui_cell_t *cell = &s->cells[(size_t)y * (size_t)s->cols + (size_t)x];
            const char *sgr = tui_style_sgr(cell->style, color);
            if (strcmp(sgr, cur_sgr) != 0) {
                if (cur_sgr[0] != '\0' || sgr[0] != '\0') {
                    buf_append(out, "\x1b[0m");
                    if (sgr[0] != '\0') {
                        buf_append(out, sgr);
                    }
                }
                cur_sgr = sgr;
            }
            buf_append_cp(out, cell->cp);
        }
        if (cur_sgr[0] != '\0') {
            buf_append(out, "\x1b[0m");
        }
        if (y + 1u < s->rows) {
            buf_append(out, "\r\n");
        }
    }
    return out->len > 0u;
}

/* Terminal & TUI Runtime ----------------------------------------------------------------------- */

static bool g_term_active = false;
static bool g_have_orig_termios = false;
static struct termios g_orig_termios;

static void write_all_fd(int fd, const char *data, size_t len)
{
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n > 0) {
            off += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            (void)poll(&pfd, 1, 100);
        } else {
            break;
        }
    }
}

static void tui_restore_terminal(void)
{
    if (!g_term_active) {
        return;
    }
    {
        static const char seq[] = "\x1b[0m\x1b[?25h\x1b[?1049l";
        write_all_fd(STDOUT_FILENO, seq, sizeof(seq) - 1u);
    }
    if (g_have_orig_termios) {
        (void)tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    }
    g_term_active = false;
}

static void tui_signal_handler(int sig)
{
    if (sig == SIGWINCH) {
        g_resize_flag = 1;
    } else {
        g_quit_signal = 1;
    }
}

static bool tui_enter_terminal(void)
{
    struct termios raw;
    static const char enter_seq[] = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H";

    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) {
        return false;
    }
    g_have_orig_termios = true;
    raw = g_orig_termios;
    raw.c_iflag &= (tcflag_t)~(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_oflag &= (tcflag_t)~OPOST;
    raw.c_cflag &= (tcflag_t)~(CSIZE | PARENB);
    raw.c_cflag |= (tcflag_t)CS8;
    raw.c_lflag &= (tcflag_t)~(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) {
        return false;
    }
    write_all_fd(STDOUT_FILENO, enter_seq, sizeof(enter_seq) - 1u);
    g_term_active = true;
    return true;
}

static void tui_term_size(uint32_t *cols_out, uint32_t *rows_out)
{
    struct winsize ws;
    uint32_t cols = 100u;
    uint32_t rows = 30u;

    memset(&ws, 0, sizeof(ws));
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 ||
        ioctl(STDIN_FILENO, TIOCGWINSZ, &ws) == 0) {
        if (ws.ws_col > 0u) {
            cols = (uint32_t)ws.ws_col;
        }
        if (ws.ws_row > 0u) {
            rows = (uint32_t)ws.ws_row;
        }
    }
    if (cols > 500u) {
        cols = 500u;
    }
    if (rows > 200u) {
        rows = 200u;
    }
    if (cols == 0u) {
        cols = 100u;
    }
    if (rows == 0u) {
        rows = 30u;
    }
    *cols_out = cols;
    *rows_out = rows;
}

/* TUI Input Handling --------------------------------------------------------------------------- */

typedef struct {
    unsigned char bytes[64];
    size_t        len;
    uint32_t      cols;
    uint32_t      rows;
} tui_input_t;

static bool try_read_more(tui_input_t *in, int timeout_ms)
{
    struct pollfd pfd;
    ssize_t n;

    if (in->len >= sizeof(in->bytes)) {
        return false;
    }
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, timeout_ms) <= 0 || (pfd.revents & POLLIN) == 0) {
        return false;
    }
    n = read(STDIN_FILENO, in->bytes + in->len, sizeof(in->bytes) - in->len);
    if (n <= 0) {
        return false;
    }
    in->len += (size_t)n;
    return true;
}

static void tui_consume(tui_input_t *in, size_t n)
{
    if (n >= in->len) {
        in->len = 0u;
        return;
    }
    memmove(in->bytes, in->bytes + n, in->len - n);
    in->len -= n;
}

static void tui_select_tab(mon_app_t *app, uint32_t idx)
{
    if (app->num_devs > 0u && idx < app->num_devs) {
        app->selected = idx;
    }
}

static void tui_next_tab(mon_app_t *app, int delta)
{
    if (app->num_devs == 0u) {
        return;
    }
    if (delta >= 0) {
        app->selected = (app->selected + 1u) % app->num_devs;
    } else {
        app->selected = (app->selected + app->num_devs - 1u) % app->num_devs;
    }
}

static void tui_cycle_sort(mon_app_t *app)
{
    switch (app->sort) {
    case MON_SORT_UTIL: app->sort = MON_SORT_MEM;  break;
    case MON_SORT_MEM:  app->sort = MON_SORT_PID;  break;
    case MON_SORT_PID:  app->sort = MON_SORT_NAME; break;
    case MON_SORT_NAME:
    default:            app->sort = MON_SORT_UTIL; break;
    }
    for (uint32_t i = 0u; i < app->num_devs; ++i) {
        sort_device_procs(&app->devs[i], app->sort);
    }
}

static int run_tui(mon_opts_t *opts)
{
    mon_app_t *app = NULL;
    tui_screen_t screen;
    mon_buf_t frame;
    tui_input_t input;
    uint32_t cols = 100u;
    uint32_t rows = 30u;
    bool need_render = true;
    bool need_clear = true;
    bool need_sample_now = true;
    uint64_t next_sample_ns;
    struct sigaction sa;
    int rc = 0;

    app = (mon_app_t *)calloc(1u, sizeof(*app));
    if (app == NULL) {
        fprintf(stderr, "litenpu_monitor: error: out of memory\n");
        return 1;
    }
    app->selected = 0u;
    app->sort = opts->sort;
    app->ascii = opts->ascii;
    app->no_color = opts->no_color;
    app->interval_ms = opts->interval_ms;
    app->clk_override_valid = (opts->npu_hz_source != NULL);
    app->clk_override_hz = opts->npu_hz;
    app->clk_override_source = opts->npu_hz_source;
    app->self_pid = (uint32_t)getpid();
    app->devs = (mon_device_t *)calloc(LITENPU_MONITOR_MAX_DEVICES, sizeof(*app->devs));
    if (app->devs == NULL) {
        fprintf(stderr, "litenpu_monitor: error: out of memory\n");
        free(app);
        return 1;
    }
    if (!open_devices(app, opts)) {
        free_app(app);
        return 1;
    }

    memset(&screen, 0, sizeof(screen));
    memset(&frame, 0, sizeof(frame));
    memset(&input, 0, sizeof(input));
    g_quit_signal = 0;
    g_resize_flag = 0;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = tui_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
    (void)sigaction(SIGHUP, &sa, NULL);
    (void)sigaction(SIGQUIT, &sa, NULL);
    (void)sigaction(SIGWINCH, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    if (!tui_enter_terminal()) {
        fprintf(stderr, "litenpu_monitor: error: failed to configure terminal\n");
        free_app(app);
        free(frame.data);
        return 1;
    }
    atexit(tui_restore_terminal);

    tui_term_size(&cols, &rows);
    if (!screen_init(&screen, rows, cols)) {
        fprintf(stderr, "litenpu_monitor: error: out of memory for screen\n");
        tui_restore_terminal();
        free_app(app);
        return 1;
    }
    input.cols = cols;
    input.rows = rows;
    next_sample_ns = mono_now_ns();

    while (g_quit_signal == 0) {
        uint64_t now = mono_now_ns();

        if (g_resize_flag != 0) {
            g_resize_flag = 0;
            tui_term_size(&cols, &rows);
            if (cols != screen.cols || rows != screen.rows) {
                screen_free(&screen);
                if (!screen_init(&screen, rows, cols)) {
                    fprintf(stderr, "litenpu_monitor: error: out of memory for screen\n");
                    rc = 1;
                    break;
                }
                input.cols = cols;
                input.rows = rows;
                need_clear = true;
            }
            need_render = true;
        }

        if (!app->paused && (need_sample_now || now >= next_sample_ns)) {
            sample_all(app);
            need_sample_now = false;
            need_render = true;
            next_sample_ns = now + (uint64_t)app->interval_ms * 1000000ULL;
        }

        if (need_render) {
            if (!tui_render(&screen, &frame, app, opts, need_clear)) {
                rc = 1;
                break;
            }
            if (frame.len > 0u) {
                write_all_fd(STDOUT_FILENO, frame.data, frame.len);
            }
            need_clear = false;
            need_render = false;
        }

        {
            int timeout_ms;
            struct pollfd pfd;
            int pr;
            if (app->paused) {
                timeout_ms = 100;
            } else {
                uint64_t now2 = mono_now_ns();
                if (now2 >= next_sample_ns) {
                    timeout_ms = 0;
                } else {
                    uint64_t diff = next_sample_ns - now2;
                    uint64_t ms = diff / 1000000ULL;
                    timeout_ms = (ms > 1000ULL) ? 1000 : (int)ms;
                }
            }
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            pfd.revents = 0;
            pr = poll(&pfd, 1, timeout_ms);
            if (pr > 0) {
                if ((pfd.revents & POLLIN) != 0) {
                    if (input.len < sizeof(input.bytes)) {
                        ssize_t n = read(STDIN_FILENO, input.bytes + input.len,
                                          sizeof(input.bytes) - input.len);
                        if (n > 0) {
                            input.len += (size_t)n;
                        }
                    }
                } else if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
                    g_quit_signal = 1;
                }
            }
        }

        while (input.len > 0u && g_quit_signal == 0) {
            unsigned char c = input.bytes[0];
            if (c == 0x1bu) {
                if (input.len == 1u) {
                    if (!try_read_more(&input, 25)) {
                        tui_consume(&input, 1u);
                        if (app->help) {
                            app->help = false;
                            need_render = true;
                        }
                    }
                    continue;
                }
                if (input.bytes[1] == '[' || input.bytes[1] == 'O') {
                    size_t pos = 2u;
                    while (pos < input.len &&
                           !(input.bytes[pos] >= 0x40u && input.bytes[pos] <= 0x7eu)) {
                        pos += 1u;
                    }
                    if (pos >= input.len) {
                        if (input.len < sizeof(input.bytes) && try_read_more(&input, 25)) {
                            continue;
                        }
                        tui_consume(&input, input.len);
                        continue;
                    }
                    {
                        unsigned char final = input.bytes[pos];
                        tui_consume(&input, pos + 1u);
                        if (final == 'C') {
                            tui_next_tab(app, 1);
                            need_render = true;
                        } else if (final == 'D' || final == 'Z') {
                            tui_next_tab(app, -1);
                            need_render = true;
                        }
                    }
                } else {
                    tui_consume(&input, 1u);
                    if (app->help) {
                        app->help = false;
                        need_render = true;
                    }
                }
                continue;
            }
            tui_consume(&input, 1u);
            if (c == 'q' || c == 'Q' || c == 0x03) {
                g_quit_signal = 1;
                break;
            } else if (c == '\t') {
                tui_next_tab(app, 1);
                need_render = true;
            } else if (c >= '1' && c <= '9') {
                tui_select_tab(app, (uint32_t)(c - '1'));
                need_render = true;
            } else if (c == 's' || c == 'S') {
                tui_cycle_sort(app);
                need_render = true;
            } else if (c == 'p' || c == 'P') {
                app->paused = !app->paused;
                if (!app->paused) {
                    need_sample_now = true;
                    next_sample_ns = mono_now_ns();
                }
                need_render = true;
            } else if (c == 'r' || c == 'R') {
                for (uint32_t i = 0u; i < app->num_devs; ++i) {
                    reset_baselines(&app->devs[i], true);
                    if (app->devs[i].handle != NULL) {
                        /* Re-query immediately when running. */
                    }
                }
                if (!app->paused) {
                    sample_all(app);
                    next_sample_ns = mono_now_ns() +
                        (uint64_t)app->interval_ms * 1000000ULL;
                }
                need_render = true;
            } else if (c == 'a' || c == 'A') {
                app->ascii = !app->ascii;
                opts->ascii = app->ascii;
                need_render = true;
            } else if (c == 'h' || c == 'H' || c == '?') {
                app->help = !app->help;
                need_render = true;
            }
        }
    }

    tui_restore_terminal();
    screen_free(&screen);
    free(frame.data);
    free_app(app);
    return rc;
}

/* CLI Parsing & Help --------------------------------------------------------------------------- */

static void print_brief_usage(FILE *f, const char *prog)
{
    const char *p = (prog != NULL && prog[0] != '\0') ? prog : "litenpu_monitor";
    fprintf(f, "Usage: %s [options]\n", p);
    fprintf(f, "Try '%s --help' for more information.\n", p);
}

static void print_help(const char *prog)
{
    const char *p = (prog != NULL && prog[0] != '\0') ? prog : "litenpu_monitor";
    printf(
        "Usage: %s [OPTIONS...]\n"
        "\n"
        "LiteNPU Monitor %s - nvtop-like NPU telemetry monitor (PCIe and RISC-V Linux).\n"
        "Shows multiple NPUs, memory usage, realtime PCIe H2C/C2H bandwidth with raw\n"
        "per-direction line-rate capacity, mean and aggregate (sum) per-tile utilization,\n"
        "and per-process memory / per-tile utilization. The TUI stacks full-width\n"
        "memory and PCIe panels (fixed-scale H2C/C2H link-capacity trend charts) with\n"
        "responsive wide bars. Headless text uses wide 36/48/60 cell bars; JSON output\n"
        "uses schema_version 2.\n"
        "\n"
        "Options:\n"
        "  --uri <URI>          Device URI to open; repeatable (up to 16). If omitted uses\n"
        "                       LITENPU_DEVICE_URI when set, otherwise enumerates all NPUs\n"
        "                       (falls back to trying npu://0 when enumeration fails/empty).\n"
        "  --interval-ms <N>    Sampling/render period in ms (default 500, valid range\n"
        "                       1..60000; 100+ recommended for interactive use).\n"
        "  --npu-hz <HZ>        Explicit NPU clock override in Hz for cycle->time conversion\n"
        "                       (positive number; applies to all devices). Auto-detection\n"
        "                       priority: --npu-hz (cli) > valid LITENPU_NPU_HZ (env) >\n"
        "                       per-device hardware info clock (litenpu_monitor_get_hw_info,\n"
        "                       hw-info when LITENPU_HW_INFO_FLAG_CLOCKS_VALID and\n"
        "                       npu_clk_hz > 0) > assumed 100000000 (100 MHz) fallback marked\n"
        "                       (assumed) in text/TUI and npu_hz_estimated:true /\n"
        "                       npu_hz_source:\"assumed\" in JSON. A missing-clock warning is\n"
        "                       emitted only for devices with no explicit override or valid\n"
        "                       hardware-info clock; invalid LITENPU_NPU_HZ warns and continues.\n"
        "                       !clk / clock_warning is a non-sticky per-current-sample\n"
        "                       diagnostic when raw utilization exceeds 100%%; it is not\n"
        "                       triggered merely by an assumed clock.\n"
        "  --once               Non-interactive plain text snapshot (no ANSI), then exit.\n"
        "                       Reports per-device NPU clock/source, Overall(avg/core) mean\n"
        "                       utilization and Aggregate(sum) of clamped per-tile utilization,\n"
        "                       PCIe raw per-direction capacity, and H2C/C2H rates with link\n"
        "                       percentages.\n"
        "  --json               Non-interactive JSON output (schema_version 2), then exit.\n"
        "                       Top-level npu_hz/npu_hz_estimated mirror the first device for\n"
        "                       compatibility; per-device npu_hz, npu_hz_estimated and\n"
        "                       npu_hz_source (cli|env|hw-info|assumed) are authoritative.\n"
        "                       Includes overall_util_pct (mean per core),\n"
        "                       aggregate_util_pct (sum of clamped cores),\n"
        "                       pcie_link_capacity_bytes_per_s, pcie_link_util_pct (max),\n"
        "                       h2c_link_util_pct, c2h_link_util_pct.\n"
        "  --samples <N>        Headless-only number of samples (default 1, N>=1). Waits\n"
        "                       --interval-ms between samples and prints only the final\n"
        "                       sample. Sample 1 has no previous sample (zero rates,\n"
        "                       utilization_valid:false). Without --once/--json implies a\n"
        "                       headless text snapshot.\n"
        "  --list               List discovered NPU devices (one per line: uri, name,\n"
        "                       bus, PCI BDF) and exit. Enumeration error -> stderr, exit 1;\n"
        "                       zero devices -> notice on stderr, no lines, exit 0.\n"
        "  --sort <KEY>         Process table sort key: util|mem|pid|name (default util).\n"
        "  --no-color           Disable SGR colors in the TUI (layout is preserved).\n"
        "  --ascii              Use ASCII box drawing, bars and sparklines in the TUI/--once.\n"
        "  -h, --help           Show this help message and exit.\n"
        "  --version            Show version and exit.\n"
        "\n"
        "Environment:\n"
        "  LITENPU_DEVICE_URI   Default device URI when --uri is not given.\n"
        "  LITENPU_NPU_HZ       Explicit global NPU clock override in Hz when --npu-hz is not\n"
        "                       given (overrides hardware-info clocks; invalid values are\n"
        "                       ignored with a warning and auto-detection continues).\n"
        "\n"
        "Non-TTY stdout with no --once/--json/--samples/--list defaults to one text snapshot.\n"
        "Exit codes: 0 success, 1 runtime failure (no device opened, telemetry unsupported\n"
        "on all devices in headless mode), 2 usage error.\n"
        "\n"
        "Interactive TUI keys:\n"
        "  q / Ctrl-C           Quit\n"
        "  Tab, Shift-Tab       Switch NPU tab\n"
        "  Left / Right         Switch NPU tab\n"
        "  1..9                 Jump to NPU tab by index\n"
        "  s                    Cycle process sort (util -> mem -> pid -> name)\n"
        "  p                    Pause / resume sampling and updates\n"
        "  r                    Reset rate/utilization baselines and history\n"
        "  a                    Toggle Unicode / ASCII glyphs\n"
        "  h / ?                Toggle help overlay\n"
        "  Esc                  Close help overlay\n",
        p, MON_APP_VERSION);
}

static bool parse_value_opt(int argc, char **argv, int *i, const char *name, const char *arg,
                            const char **val_out, const char *prog)
{
    size_t n = strlen(name);
    if (strncmp(arg, name, n) != 0) {
        return false;
    }
    if (arg[n] == '=') {
        *val_out = arg + n + 1u;
        return true;
    }
    if (arg[n] != '\0') {
        return false;
    }
    if (*i + 1 >= argc ||
        (argv[*i + 1][0] == '-' && argv[*i + 1][1] == '-')) {
        fprintf(stderr, "Error: option '%s' requires an argument.\n", name);
        print_brief_usage(stderr, prog);
        *val_out = NULL;
        return true;
    }
    *i += 1;
    *val_out = argv[*i];
    return true;
}

/* Main ----------------------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    mon_opts_t opts;
    const char *prog = (argc > 0) ? argv[0] : "litenpu_monitor";
    int i;

    memset(&opts, 0, sizeof(opts));
    opts.interval_ms = MON_DEFAULT_INTERVAL_MS;
    opts.samples = 1u;
    opts.sort = MON_SORT_UTIL;
    opts.npu_hz = MON_DEFAULT_NPU_HZ;

    for (i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = NULL;
        bool handled;

        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(prog);
            return 0;
        }
        if (strcmp(a, "--version") == 0) {
            printf("litenpu_monitor %s\n", MON_APP_VERSION);
            return 0;
        }
        if (strcmp(a, "--once") == 0) {
            opts.once = true;
            continue;
        }
        if (strcmp(a, "--json") == 0) {
            opts.json = true;
            continue;
        }
        if (strcmp(a, "--list") == 0) {
            opts.list = true;
            continue;
        }
        if (strcmp(a, "--no-color") == 0) {
            opts.no_color = true;
            continue;
        }
        if (strcmp(a, "--ascii") == 0) {
            opts.ascii = true;
            continue;
        }

        handled = parse_value_opt(argc, argv, &i, "--uri", a, &v, prog);
        if (handled) {
            if (v == NULL) {
                return 2;
            }
            if (v[0] == '\0') {
                fprintf(stderr, "Error: --uri requires a non-empty value.\n");
                print_brief_usage(stderr, prog);
                return 2;
            }
            if (opts.num_uris >= LITENPU_MONITOR_MAX_DEVICES) {
                fprintf(stderr, "Error: too many --uri options (max %u).\n",
                        LITENPU_MONITOR_MAX_DEVICES);
                print_brief_usage(stderr, prog);
                return 2;
            }
            if (strlen(v) >= sizeof(opts.uris[0])) {
                fprintf(stderr, "Error: --uri value is too long.\n");
                print_brief_usage(stderr, prog);
                return 2;
            }
            copy_str(opts.uris[opts.num_uris], sizeof(opts.uris[0]), v);
            opts.num_uris += 1u;
            continue;
        }

        handled = parse_value_opt(argc, argv, &i, "--interval-ms", a, &v, prog);
        if (handled) {
            if (v == NULL) {
                return 2;
            }
            if (!parse_u32_strict(v, &opts.interval_ms,
                                  MON_MIN_INTERVAL_MS, MON_MAX_INTERVAL_MS)) {
                fprintf(stderr,
                        "Error: invalid --interval-ms value '%s' (expected %u..%u).\n",
                        v, MON_MIN_INTERVAL_MS, MON_MAX_INTERVAL_MS);
                print_brief_usage(stderr, prog);
                return 2;
            }
            continue;
        }

        handled = parse_value_opt(argc, argv, &i, "--npu-hz", a, &v, prog);
        if (handled) {
            if (v == NULL) {
                return 2;
            }
            if (!parse_double_positive(v, &opts.npu_hz)) {
                fprintf(stderr, "Error: invalid --npu-hz value '%s' (expected positive Hz).\n", v);
                print_brief_usage(stderr, prog);
                return 2;
            }
            opts.npu_hz_set = true;
            continue;
        }

        handled = parse_value_opt(argc, argv, &i, "--samples", a, &v, prog);
        if (handled) {
            if (v == NULL) {
                return 2;
            }
            if (!parse_u32_strict(v, &opts.samples, 1u, 1000000u)) {
                fprintf(stderr, "Error: invalid --samples value '%s' (expected integer >= 1).\n",
                        v);
                print_brief_usage(stderr, prog);
                return 2;
            }
            opts.samples_set = true;
            continue;
        }

        handled = parse_value_opt(argc, argv, &i, "--sort", a, &v, prog);
        if (handled) {
            if (v == NULL) {
                return 2;
            }
            if (strcmp(v, "util") == 0) {
                opts.sort = MON_SORT_UTIL;
            } else if (strcmp(v, "mem") == 0) {
                opts.sort = MON_SORT_MEM;
            } else if (strcmp(v, "pid") == 0) {
                opts.sort = MON_SORT_PID;
            } else if (strcmp(v, "name") == 0) {
                opts.sort = MON_SORT_NAME;
            } else {
                fprintf(stderr, "Error: invalid --sort value '%s' (expected util|mem|pid|name).\n",
                        v);
                print_brief_usage(stderr, prog);
                return 2;
            }
            continue;
        }

        fprintf(stderr, "Error: unknown option '%s'.\n", a);
        print_brief_usage(stderr, prog);
        return 2;
    }

    if (opts.list) {
        litenpu_monitor_device_desc_t descs[LITENPU_MONITOR_MAX_DEVICES];
        uint32_t count = 0u;
        int rc = litenpu_monitor_list_devices(descs, LITENPU_MONITOR_MAX_DEVICES, &count);
        if (rc != LITENPU_OK) {
            char msg[MON_ERROR_MAX];
            format_device_error(msg, sizeof(msg), "device enumeration failed", rc);
            fprintf(stderr, "litenpu_monitor: error: %s\n", msg);
            return 1;
        }
        if (count == 0u) {
            fprintf(stderr, "litenpu_monitor: no LiteNPU devices found.\n");
            return 0;
        }
        {
            uint32_t n = (count < LITENPU_MONITOR_MAX_DEVICES)
                ? count : LITENPU_MONITOR_MAX_DEVICES;
            if (count > LITENPU_MONITOR_MAX_DEVICES) {
                fprintf(stderr,
                        "litenpu_monitor: warning: %u devices enumerated; listing first %u.\n",
                        count, n);
            }
            for (uint32_t d = 0u; d < n; ++d) {
                char name_s[32];
                char bdf_s[32];
                sanitize_copy(descs[d].sysfs_name, name_s, sizeof(name_s));
                sanitize_copy(descs[d].pci_bdf, bdf_s, sizeof(bdf_s));
                if (bdf_s[0] != '\0') {
                    printf("%s  %s  %s %s\n", descs[d].uri, name_s,
                           bus_type_str(descs[d].bus_type), bdf_s);
                } else {
                    printf("%s  %s  %s\n", descs[d].uri, name_s,
                           bus_type_str(descs[d].bus_type));
                }
            }
        }
        return 0;
    }

    if (opts.npu_hz_set) {
        opts.npu_hz_source = "cli";
    } else {
        const char *env = getenv("LITENPU_NPU_HZ");
        if (env != NULL && env[0] != '\0') {
            double hz = 0.0;
            if (parse_double_positive(env, &hz)) {
                opts.npu_hz = hz;
                opts.npu_hz_source = "env";
            } else {
                opts.npu_hz = MON_DEFAULT_NPU_HZ;
                opts.npu_hz_source = NULL;
                fprintf(stderr,
                        "litenpu_monitor: warning: invalid LITENPU_NPU_HZ='%s'; ignoring "
                        "(trying hardware info, else assuming 100 MHz)\n", env);
            }
        } else {
            opts.npu_hz = MON_DEFAULT_NPU_HZ;
            opts.npu_hz_source = NULL;
        }
    }

    {
        bool headless = opts.once || opts.json || opts.samples_set;
        bool tui = false;
        bool json_mode = false;
        bool text_once = false;

        if (!headless) {
            if (isatty(STDOUT_FILENO) && isatty(STDIN_FILENO)) {
                tui = true;
            } else {
                headless = true;
                text_once = true;
            }
        }
        if (!tui) {
            if (opts.json) {
                json_mode = true;
            } else {
                text_once = true;
            }
        }

        if (tui) {
            return run_tui(&opts);
        } else {
            mon_app_t *app = (mon_app_t *)calloc(1u, sizeof(*app));
            uint32_t samples_taken = opts.samples;
            uint32_t ok_count = 0u;
            int rc = 0;

            if (app == NULL) {
                fprintf(stderr, "litenpu_monitor: error: out of memory\n");
                return 1;
            }
            app->selected = 0u;
            app->sort = opts.sort;
            app->ascii = opts.ascii;
            app->no_color = opts.no_color;
            app->interval_ms = opts.interval_ms;
            app->clk_override_valid = (opts.npu_hz_source != NULL);
            app->clk_override_hz = opts.npu_hz;
            app->clk_override_source = opts.npu_hz_source;
            app->self_pid = (uint32_t)getpid();
            app->devs = (mon_device_t *)calloc(LITENPU_MONITOR_MAX_DEVICES,
                                               sizeof(*app->devs));
            if (app->devs == NULL) {
                fprintf(stderr, "litenpu_monitor: error: out of memory\n");
                free(app);
                return 1;
            }
            if (!open_devices(app, &opts)) {
                if (json_mode) {
                    emit_json(app, &opts, samples_taken);
                } else {
                    emit_text(app, &opts, samples_taken);
                }
                free_app(app);
                return 1;
            }
            for (uint32_t s = 0u; s < samples_taken; ++s) {
                if (s > 0u) {
                    sleep_ms_interruptible(opts.interval_ms);
                }
                sample_all(app);
            }
            for (uint32_t d = 0u; d < app->num_devs; ++d) {
                if (app->devs[d].error[0] == '\0' && app->devs[d].telemetry_ok) {
                    ok_count += 1u;
                }
            }
            for (uint32_t d = 0u; d < app->num_devs; ++d) {
                if (app->devs[d].error[0] != '\0') {
                    fprintf(stderr, "litenpu_monitor: %s: %s: %s\n",
                            (ok_count > 0u) ? "warning" : "error",
                            app->devs[d].uri, app->devs[d].error);
                }
            }
            if (json_mode) {
                emit_json(app, &opts, samples_taken);
            } else if (text_once) {
                emit_text(app, &opts, samples_taken);
            }
            if (ok_count == 0u) {
                rc = 1;
            }
            free_app(app);
            return rc;
        }
    }
}
