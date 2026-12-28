/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Public user-space monitor API for `liblitenpu.so`.
 *
 * The library owns Linux UAPI translation, device enumeration, sysfs/PCIe BDF
 * and link enrichment, per-TGID client aggregation, sorting, and error mapping.
 * Rate computation, utilization history, and presentation belong to callers.
 * All returned strings are NUL-terminated and all output arrays are caller-owned.
 */

#ifndef LITENPU_MONITOR_H
#define LITENPU_MONITOR_H

#include <stdint.h>

#include "litenpu_hw_info.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Symbol Visibility & Limits --------------------------------------------------------------- */

#ifndef LITENPU_API
#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_API __attribute__((visibility("default")))
#else
#define LITENPU_API
#endif
#endif

#define LITENPU_MONITOR_MAX_DEVICES 16u
#define LITENPU_MONITOR_MAX_CORES   8u

/* Public Enumerations & Descriptors -------------------------------------------------------- */

typedef enum {
    LITENPU_MONITOR_BUS_UNKNOWN = 0,
    LITENPU_MONITOR_BUS_PCI = 1,
    LITENPU_MONITOR_BUS_PLATFORM = 2
} litenpu_monitor_bus_t;

/*
 * Enumerated device descriptor (`litenpu_monitor_list_devices`).
 * `uri` is the canonical openable URI (`npu://0`, `npu://1`, ...), `sysfs_name` is
 * the class directory entry name, `pci_bdf` is normalized `dddd:bb:dd.f` or empty,
 * and `bus_type` is a `litenpu_monitor_bus_t` value.
 */
typedef struct {
    char     uri[32];
    char     sysfs_name[16];
    char     pci_bdf[16];
    uint32_t dev_index;
    uint32_t bus_type;
    uint32_t reserved[2];
} litenpu_monitor_device_desc_t;

/*
 * Static device information plus sysfs/PCIe enrichment (`litenpu_monitor_get_info`).
 * `uri` and `name` are NUL-terminated. `pci_link_*` values are per-lane MT/s and
 * lane widths; 0 means unknown. `mem_is_device_local` is 0 or 1.
 */
typedef struct {
    char     uri[32];
    char     name[32];
    char     pci_bdf[16];
    uint32_t bus_type;
    uint32_t dev_index;
    uint32_t num_cores;
    uint32_t tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bytes;
    uint32_t feature_mask, feature_mask_any, dtype_mask;
    uint32_t mem_is_device_local;
    uint32_t pci_link_speed_mts;
    uint32_t pci_link_width;
    uint32_t pci_max_link_speed_mts;
    uint32_t pci_max_link_width;
    uint64_t mem_total_bytes;
    uint64_t onchip_total_bytes;
} litenpu_monitor_info_t;

/*
 * Raw per-core telemetry subset (`litenpu_monitor_snapshot_t.cores[]`).
 * Hardware cycle and job counters are cumulative monotonic values.
 */
typedef struct {
    uint64_t busy_cycles;
    uint64_t stall_cycles;
    uint64_t completed_jobs;
    uint32_t active_jobs;
    uint32_t in_flight_descs;
    uint32_t queued_descs;
    uint32_t watchdog_resets;
    uint32_t reset_epoch;
    uint32_t reserved[3];
} litenpu_monitor_core_t;

/*
 * Point-in-time device telemetry snapshot (`litenpu_monitor_query`).
 * `mem_used_bytes` is clamped to zero when free exceeds total.
 * `cores[0..num_cores-1]` are populated; unused entries are zeroed.
 */
typedef struct {
    uint64_t timestamp_ns;
    uint32_t num_cores;
    uint32_t bus_type;
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
    uint64_t mem_used_bytes;
    uint64_t h2c_bytes;
    uint64_t c2h_bytes;
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint32_t active_jobs;
    uint32_t peak_qdepth;
    uint32_t watchdog_resets;
    uint32_t reserved;
    litenpu_monitor_core_t cores[LITENPU_MONITOR_MAX_CORES];
} litenpu_monitor_snapshot_t;

/*
 * Aggregated per-process (TGID) client row (`litenpu_monitor_query_clients`).
 * Multiple open fds sharing a TGID are summed into one row; `open_fds` counts
 * those fds and `comm` is the first non-empty command name or `"?"`.
 * Rows are returned sorted ascending by `pid`.
 */
typedef struct {
    uint32_t pid;
    uint32_t open_fds;
    char     comm[16];
    uint32_t active_jobs;
    uint32_t reserved0;
    uint64_t memory_bytes;
    uint64_t bo_count;
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint64_t per_core_busy_cycles[LITENPU_MONITOR_MAX_CORES];
    uint32_t per_core_active_jobs[LITENPU_MONITOR_MAX_CORES];
    uint32_t reserved1[LITENPU_MONITOR_MAX_CORES];
} litenpu_monitor_client_t;

typedef struct litenpu_monitor litenpu_monitor_t;

/* Public Monitoring APIs ------------------------------------------------------------------- */

/*
 * Enumerate NPU class devices ordered ascending by `dev_index`.
 * `count_out` is required and receives the total number of devices found.
 * `devices_out` may be NULL only when `max_devices == 0`; when non-NULL, up to
 * `max_devices` descriptors are written (short-write returns `LITENPU_OK`).
 * Returns `LITENPU_ERR_NOT_FOUND` if the class directory cannot be opened and
 * `LITENPU_OK` with count 0 for an empty class directory.
 */
LITENPU_API int litenpu_monitor_list_devices(
    litenpu_monitor_device_desc_t *devices_out, uint32_t max_devices, uint32_t *count_out);

/*
 * Open a monitor handle for `uri` (`npu://`, `npu://N`, BDF, or explicit device
 * suffix following library URI resolution). Succeeds even when the kernel lacks
 * telemetry ioctls; telemetry queries then return `LITENPU_ERR_UNSUPPORTED_OP`.
 * On success `*mon_out` is a new handle released with `litenpu_monitor_close`.
 */
LITENPU_API int litenpu_monitor_open(const char *uri, litenpu_monitor_t **mon_out);

/* Close a monitor handle. Safe on NULL. */
LITENPU_API void litenpu_monitor_close(litenpu_monitor_t *mon);

/* Copy the device's cached static information. Null pointers return `LITENPU_ERR_NULL_PTR`. */
LITENPU_API int litenpu_monitor_get_info(litenpu_monitor_t *mon, litenpu_monitor_info_t *info_out);

/*
 * Copy the cached hardware information captured when the monitor handle was opened.
 * For legacy kernels without `NPU_IOC_QUERY_HW_INFO`, `info_flags` and clocks are 0.
 * Null pointers return `LITENPU_ERR_NULL_PTR`.
 */
LITENPU_API int litenpu_monitor_get_hw_info(litenpu_monitor_t *mon, litenpu_hw_info_t *out);

/*
 * Query a device telemetry snapshot. The snapshot is zeroed before filling.
 * If the stored bus type is unknown and telemetry reports a known bus type, the
 * stored info is updated accordingly. Returns `LITENPU_ERR_UNSUPPORTED_OP` when
 * the kernel lacks the telemetry ioctl and `LITENPU_ERR_BAD_ABI` on mismatch.
 */
LITENPU_API int litenpu_monitor_query(litenpu_monitor_t *mon, litenpu_monitor_snapshot_t *snapshot_out);

/*
 * Query per-process client telemetry aggregated across open fds by TGID and
 * sorted ascending by PID. `count_out` is required and receives the total
 * number of aggregated processes; up to `max_clients` rows are written to
 * `clients_out` (short-write returns `LITENPU_OK`). `clients_out` may be NULL
 * only when `max_clients == 0`. Per-core arrays sum across fds.
 */
LITENPU_API int litenpu_monitor_query_clients(
    litenpu_monitor_t *mon, litenpu_monitor_client_t *clients_out,
    uint32_t max_clients, uint32_t *count_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_MONITOR_H */
