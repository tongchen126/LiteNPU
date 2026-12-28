/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0 */
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Pure UAPI header for the LiteNPU resident Linux NPU character-device driver.
 * All ioctl structures are fixed-size, 8-byte aligned, and carry explicit ABI
 * versioning without exposing hardware CSRs, physical addresses, or core IDs.
 */

#ifndef _UAPI_LITENPU_H
#define _UAPI_LITENPU_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <stddef.h>
#include <stdint.h>
#include <sys/ioctl.h>
#endif

#include "litenpu_contract_gen.h"

#define NPU_IOC_MAGIC           'N'
/*
 * UAPI ABI version 4 (ADR-0017 single cutover; v1/v2/v3 command numbers & layouts preserved):
 *   - All existing v1/v2/v3 ioctl command numbers (`0x00..0x04`, `0x10..0x15`,
 *     `0x20..0x22`, `0x30..0x32`) and structure layouts are preserved verbatim;
 *     `NPU_UAPI_ABI_VERSION` advances atomically from 3 to 4.
 *   - `NPU_IOC_GRAPH_CREATE` (v1) remains deterministic: zero-reloc TILE-only
 *     graphs only; non-zero `num_relocs`, `OP_SET_BASE`, `OP_NOP_FENCE`, and
 *     unknown opcodes are rejected (`-EINVAL`).
 *   - `NPU_IOC_GRAPH_CREATE_V2` accepts `TILE`, `OP_SET_BASE`, and
 *     `OP_NOP_FENCE` templates plus `npu_graph_reloc_v2` structural relocation
 *     records. Templates must be address-free; no raw physical/base address is
 *     accepted from user space. Its `abi_version` field validates against
 *     `NPU_UAPI_ABI_VERSION` (4); the v2 struct layout is unchanged.
 *   - Batch flags: bit 0 (former `NPU_BATCH_SPREAD` in v2) remains removed and
 *     reserved-rejected with `-EOPNOTSUPP`; only `NPU_BATCH_GROUP_FENCE`
 *     (bit 1) remains supported (`NPU_BATCH_FLAG_MASK`). Unknown bits are
 *     rejected with `-EINVAL`.
 *   - Telemetry & hardware info ioctls (`NPU_IOC_QUERY_TELEMETRY`,
 *     `NPU_IOC_QUERY_CLIENTS`, `NPU_IOC_QUERY_HW_INFO`) retain their fixed-size,
 *     8-byte aligned pointer-free layouts (`npu_ioc_hw_info` 176B) with
 *     `abi_version` validated against `NPU_UAPI_ABI_VERSION` (4).
 *   - `NPU_IOC_BO_CREATE` (`0x10`) enforces strict mutual exclusion
 *     `NPU_BO_FLAG_HOST_RW` XOR `NPU_BO_FLAG_DEVICE_ONLY`, rejecting both-set,
 *     neither-set, unknown flag bits, and non-zero `reserved` with `-EINVAL`.
 *   - `NPU_IOC_BO_SYNC` (`0x13`) returns explicit `-EOPNOTSUPP` on `DEVICE_ONLY`
 *     BOs (no longer a silent no-op).
 *   - `0x14 NPU_IOC_BO_IMPORT_DMABUF` and `0x15 NPU_IOC_BO_EXPORT_DMABUF` retain
 *     `struct npu_ioc_bo_dmabuf` and continue returning `-EOPNOTSUPP` until Stage 2B.
 *   - Additive fixed-size, 8-byte aligned, self-describing v4 BO ioctls
 *     (`0x16 NPU_IOC_BO_WRITE`, `0x17 NPU_IOC_BO_READ`, `0x18 NPU_IOC_BO_QUERY`,
 *     `0x19 NPU_IOC_BO_IMPORT_USERPTR`) validate `abi_version`, `struct_size`,
 *     and zero reserved fields with identical LP64 and RV32 ILP32 layouts.
 */
#define NPU_UAPI_ABI_VERSION    4u
#define NPU_UAPI_MAX_CORES      NPU_CONTRACT_MAX_CORES
#define NPU_UAPI_MAX_CLIENTS    1024u
#define NPU_UAPI_MAX_BINDINGS   8u
#define NPU_UAPI_MAX_DESCS      65536u
#define NPU_UAPI_MAX_RELOCS     4096u
#define NPU_UAPI_MAX_BATCH      1024u
#define NPU_UAPI_MAX_REPEAT     4096u

/* Logical address spaces bindable via `npu_space_binding` (1..6; 0=RAW, 7=ONCHIP) */
#define NPU_SPACE_WEIGHTS       1u
#define NPU_SPACE_ARENA         2u
#define NPU_SPACE_INPUT         3u
#define NPU_SPACE_OUTPUT        4u
#define NPU_SPACE_AUX_KV        5u
#define NPU_SPACE_LUT           6u

/* Bus types reported by `npu_ioc_telemetry.bus_type` */
#define NPU_BUS_TYPE_UNKNOWN    0u
#define NPU_BUS_TYPE_PCI        1u
#define NPU_BUS_TYPE_PLATFORM   2u

/* Hardware info flags reported by `npu_ioc_hw_info.info_flags` */
#define NPU_HW_INFO_FLAG_CLOCKS_VALID          (1u << 0)
#define NPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY   (1u << 1)
#define NPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC    (1u << 2)
#define NPU_HW_INFO_FLAG_CONFIG_ID_VALID       (1u << 3)
#define NPU_HW_INFO_FLAG_MASK                  0x0Fu

/* BO creation flags (`NPU_IOC_BO_CREATE`: strict `HOST_RW` XOR `DEVICE_ONLY`) */
#define NPU_BO_FLAG_HOST_RW      (1u << 0)
#define NPU_BO_FLAG_DEVICE_ONLY  (1u << 1)
#define NPU_BO_FLAG_RING_HINT    (1u << 2)
#define NPU_BO_FLAG_ACCESS_MASK  (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY)
#define NPU_BO_FLAG_MASK         (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY | NPU_BO_FLAG_RING_HINT)

/* Logical BO memory-kind classification reported by `npu_ioc_bo_query.memory_kind` */
#define NPU_BO_MEM_KIND_UNKNOWN          0u
#define NPU_BO_MEM_KIND_HOST_VISIBLE     1u
#define NPU_BO_MEM_KIND_DEVICE_ONLY      2u
#define NPU_BO_MEM_KIND_IMPORTED_USERPTR 3u
#define NPU_BO_MEM_KIND_IMPORTED_DMABUF  4u

/* BO read/write transfer flags (`NPU_IOC_BO_WRITE` / `NPU_IOC_BO_READ`) */
#define NPU_BO_RW_FLAG_MASK              0u

/* BO metadata query input flags (`NPU_IOC_BO_QUERY`) */
#define NPU_BO_QUERY_FLAG_MASK           0u

/* BO USERPTR import flags (`NPU_IOC_BO_IMPORT_USERPTR`; 0 = device read-only) */
#define NPU_BO_USERPTR_FLAG_WRITE        (1u << 0)
#define NPU_BO_USERPTR_FLAG_MASK         (NPU_BO_USERPTR_FLAG_WRITE)

/* BO cache/DMA sync directions */
#define NPU_BO_SYNC_TO_DEVICE   (1u << 0)
#define NPU_BO_SYNC_FROM_DEVICE (1u << 1)

/* Binding sync & access flags */
#define NPU_BIND_READ           (1u << 0)
#define NPU_BIND_WRITE          (1u << 1)
#define NPU_BIND_NO_SYNC        (1u << 2)
#define NPU_BIND_FLAG_MASK      (NPU_BIND_READ | NPU_BIND_WRITE | NPU_BIND_NO_SYNC)

/* Submission priorities */
#define NPU_PRIO_LOW            0u
#define NPU_PRIO_NORMAL         1u
#define NPU_PRIO_HIGH           2u

/* Submission flags */
#define NPU_SUBMIT_FLAG_NONE        0u
#define NPU_SUBMIT_FLAG_SINGLE_TILE (1u << 0)
#define NPU_SUBMIT_FLAG_KEEP_BASES  (1u << 1)
#define NPU_SUBMIT_FLAG_MASK        (NPU_SUBMIT_FLAG_SINGLE_TILE | NPU_SUBMIT_FLAG_KEEP_BASES)

/*
 * Batch submission flags (UAPI ABI v3).
 * Bit 0 was `NPU_BATCH_SPREAD` in v2; it is removed as a supported semantic in
 * v3 and explicitly reserved-rejected (`-EOPNOTSUPP`, never a silent no-op).
 * `NPU_BATCH_GROUP_FENCE` keeps bit 1; `NPU_BATCH_FLAG_MASK` lists only
 * supported flags.
 */
#define NPU_BATCH_SPREAD_REMOVED (1u << 0)
#define NPU_BATCH_GROUP_FENCE   (1u << 1)
#define NPU_BATCH_FLAG_MASK     (NPU_BATCH_GROUP_FENCE)

/* Device & Telemetry Structures ---------------------------------------------------------------- */

struct npu_ioc_device_info {
	uint32_t abi_version;         /* OUT: NPU_UAPI_ABI_VERSION */
	uint32_t drv_version;         /* OUT: driver version */
	uint32_t hw_abi_version;      /* OUT: hardware CAPS0 ABI version */
	uint32_t num_cores;           /* OUT: active NPU core count */
	uint32_t tile_m;              /* OUT: Tile M */
	uint32_t tile_n;              /* OUT: Tile N */
	uint32_t tile_k;              /* OUT: Tile K */
	uint32_t simd_k;              /* OUT: SIMD K */
	uint32_t lanes_n;             /* OUT: Lanes N */
	uint32_t dma_bytes;           /* OUT: DMA bus width in bytes */
	uint32_t feature_mask;        /* OUT: common intersection of core feature_masks */
	uint32_t feature_mask_any;    /* OUT: union of core feature_masks */
	uint32_t dtype_mask;          /* OUT: common intersection of dtype_masks */
	uint8_t  mem_is_device_local; /* OUT: 1 = discrete VRAM, 0 = shared DRAM */
	uint8_t  phys_addr_bits;      /* OUT: physical DMA address bits */
	uint8_t  reserved0[10];
	uint64_t mem_total_bytes;     /* OUT: total managed device memory pool */
	uint64_t mem_free_bytes;      /* OUT: currently free device memory pool */
	uint64_t onchip_total_bytes;  /* OUT: total on-chip BRAM across cores */
	char     name[32];            /* OUT: driver / transport name */
};

/*
 * Hardware information record (176 bytes, 8-byte aligned, pointer-free).
 * Same field order/layout as the public `litenpu_hw_info_t`; `abi_version` is
 * the UAPI ABI version (`NPU_UAPI_ABI_VERSION = 4`) validated on input/output,
 * `struct_size` must equal `sizeof(struct npu_ioc_hw_info)`.
 */
struct npu_ioc_hw_info {
	uint32_t abi_version;            /* IN/OUT: NPU_UAPI_ABI_VERSION */
	uint32_t struct_size;            /* IN/OUT: sizeof(struct npu_ioc_hw_info) */
	uint32_t info_flags;             /* OUT: NPU_HW_INFO_FLAG_* (0 = legacy/unknown) */
	uint32_t num_cores;              /* OUT: active NPU core count */
	uint32_t hw_abi_version;         /* OUT: hardware CAPS0 ABI version */
	uint32_t drv_version;            /* OUT: driver version */
	uint32_t tile_m;                 /* OUT: Tile M */
	uint32_t tile_n;                 /* OUT: Tile N */
	uint32_t tile_k;                 /* OUT: Tile K */
	uint32_t simd_k;                 /* OUT: SIMD K */
	uint32_t lanes_n;                /* OUT: Lanes N */
	uint32_t dma_bytes;              /* OUT: DMA bus width in bytes */
	uint32_t feature_mask;           /* OUT: common intersection of core feature_masks */
	uint32_t feature_mask_any;       /* OUT: union of core feature_masks */
	uint32_t dtype_mask;             /* OUT: common intersection of core dtype_masks */
	uint32_t cmdq_fifo_depth;        /* OUT: CommandRing FIFO depth */
	uint32_t max_ring_order;         /* OUT: maximum log2(ring_size) */
	uint32_t mem_is_device_local;    /* OUT: 1 = discrete VRAM, 0 = shared DRAM */
	uint32_t phys_addr_bits;         /* OUT: physical DMA address bits */
	uint32_t hw_config_id;           /* OUT: hardware configuration fingerprint */
	uint32_t reserved0[2];           /* OUT: reserved (zero) */
	uint64_t sys_clk_hz;             /* OUT: system clock Hz (0 if invalid) */
	uint64_t npu_clk_hz;             /* OUT: NPU clock Hz (0 if invalid) */
	uint64_t vram_bytes;             /* OUT: device memory capacity */
	uint64_t onchip_per_core_bytes;  /* OUT: minimum per-core on-chip bytes */
	uint64_t onchip_total_bytes;     /* OUT: total on-chip bytes across cores */
	uint64_t mem_total_bytes;        /* OUT: total managed device memory */
	uint64_t reserved[5];            /* OUT: reserved (zero) */
};

struct npu_ioc_device_stats {
	uint32_t num_cores;
	uint32_t watchdog_resets;
	uint32_t active_jobs;
	uint32_t peak_qdepth;
	uint64_t submitted_jobs;
	uint64_t completed_jobs;
	uint64_t failed_jobs;
	uint64_t total_hw_cycles;
	uint64_t total_stall_cycles;
	uint64_t per_core_completed[NPU_UAPI_MAX_CORES];
};

/*
 * Raw kernel telemetry (additive UAPI ABI v3). Fixed-size, 8-byte aligned, and
 * pointer-free so x86_64 and RV32 user space share the exact same layout.
 */
struct npu_ioc_core_telemetry {
	uint64_t busy_cycles;      /* OUT: cumulative monotonic hardware busy cycles */
	uint64_t stall_cycles;     /* OUT: cumulative monotonic hardware DMA stall cycles */
	uint64_t completed_jobs;   /* OUT: jobs completed on this core */
	uint32_t active_jobs;      /* OUT: current active jobs on this core */
	uint32_t in_flight_descs;  /* OUT: sw_wptr - hw_rptr descriptors in flight */
	uint32_t queued_descs;     /* OUT: software-deferred queued descriptors */
	uint32_t watchdog_resets;  /* OUT: automatic core resets */
	uint32_t reset_epoch;      /* OUT: per-core reset/recovery epoch */
	uint32_t reserved0;
	uint32_t reserved1;
	uint32_t reserved2;
};

struct npu_ioc_telemetry {
	uint32_t abi_version;      /* IN: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size;      /* IN: must be sizeof(struct npu_ioc_telemetry) */
	uint64_t timestamp_ns;     /* OUT: monotonic ktime_get_ns() stamp */
	uint32_t num_cores;        /* OUT: active NPU core count */
	uint32_t bus_type;         /* OUT: NPU_BUS_TYPE_* */
	uint64_t mem_total_bytes;  /* OUT: total managed device memory pool */
	uint64_t mem_free_bytes;   /* OUT: currently free device memory pool */
	uint64_t h2c_bytes;        /* OUT: cumulative host-to-device DMA bytes */
	uint64_t c2h_bytes;        /* OUT: cumulative device-to-host DMA bytes */
	uint64_t submitted_jobs;   /* OUT: jobs submitted */
	uint64_t completed_jobs;   /* OUT: jobs completed successfully */
	uint64_t failed_jobs;      /* OUT: jobs failed */
	uint32_t active_jobs;      /* OUT: current active jobs across cores */
	uint32_t peak_qdepth;      /* OUT: peak queue depth */
	uint32_t watchdog_resets;  /* OUT: automatic core resets */
	uint32_t reserved0;
	uint32_t reserved1;        /* reserved: keeps cores[] 8-byte aligned (552B total) */
	struct npu_ioc_core_telemetry cores[NPU_UAPI_MAX_CORES];
};

/* Per-open-file raw telemetry record (168 bytes, 8-byte aligned). */
struct npu_ioc_client_telemetry {
	uint32_t tgid;             /* OUT: thread-group (process) id */
	uint32_t pid;              /* OUT: thread id of the open() caller */
	char     comm[16];         /* OUT: NUL-padded task command name */
	uint64_t memory_bytes;     /* OUT: allocated/pinned BO bytes */
	uint64_t bo_count;         /* OUT: live BO handle count */
	uint64_t submitted_jobs;   /* OUT: submitted HW fence items */
	uint64_t completed_jobs;   /* OUT: completed HW fence items */
	uint64_t failed_jobs;      /* OUT: failed HW fence items */
	uint32_t active_jobs;      /* OUT: currently pending HW fence items */
	uint32_t reserved0;
	uint64_t per_core_busy_cycles[NPU_UAPI_MAX_CORES];
	uint32_t per_core_active_jobs[NPU_UAPI_MAX_CORES];
};

struct npu_ioc_clients_query {
	uint64_t clients_ptr;      /* IN: user ptr to max_clients records (0 if max=0) */
	uint32_t max_clients;      /* IN: record capacity (<= NPU_UAPI_MAX_CLIENTS) */
	uint32_t num_clients;      /* OUT: total active open files (short-write count) */
	uint32_t abi_version;      /* IN: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size;      /* IN: must be sizeof(struct npu_ioc_clients_query) */
};

/* Buffer Object (BO) Structures ---------------------------------------------------------------- */

struct npu_ioc_bo_create {
	uint64_t size;       /* IN: requested byte size */
	uint64_t align;      /* IN: requested alignment (0 -> 64B / page) */
	uint32_t flags;      /* IN: NPU_BO_FLAG_* */
	uint32_t space_hint; /* IN: logical AddrSpaceID hint (0..6) */
	uint32_t handle;     /* OUT: per-device BO handle owned by this fd */
	uint32_t reserved;
};

struct npu_ioc_bo_destroy {
	uint32_t handle;     /* IN: BO handle */
	uint32_t reserved;
};

struct npu_ioc_bo_map {
	uint32_t handle;      /* IN: BO handle */
	uint32_t reserved;
	uint64_t mmap_offset; /* OUT: byte offset for mmap(fd, ...) */
	uint64_t size;        /* OUT: mappable byte size */
};

struct npu_ioc_bo_sync {
	uint64_t offset; /* IN: byte offset within BO */
	uint64_t size;   /* IN: byte length (0 = full remaining/BO) */
	uint32_t handle; /* IN: BO handle */
	uint32_t dir;    /* IN: NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE */
};

struct npu_ioc_bo_dmabuf {
	uint32_t handle;
	int32_t  dmabuf_fd;
	uint32_t flags;
	uint32_t reserved;
};

/*
 * Explicit host <-> BO data transfer (`NPU_IOC_BO_WRITE` / `NPU_IOC_BO_READ`).
 * Fixed-size (48 bytes), 8-byte aligned, identical on LP64 and RV32 ILP32.
 * Both `abi_version` (`NPU_UAPI_ABI_VERSION`) and `struct_size` are validated;
 * `flags` and `reserved[]` must be 0.
 */
struct npu_ioc_bo_rw {
	uint32_t abi_version; /* IN: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size; /* IN: must be sizeof(struct npu_ioc_bo_rw) */
	uint32_t bo_handle;   /* IN: fd-owned BO handle */
	uint32_t flags;       /* IN: must be 0 (NPU_BO_RW_FLAG_MASK) */
	uint64_t bo_offset;   /* IN: byte offset within BO */
	uint64_t user_ptr;    /* IN: user-space virtual address (cast to uint64_t) */
	uint64_t size;        /* IN: transfer byte count (> 0) */
	uint32_t reserved[2]; /* IN: must be 0 */
};

/*
 * Single-BO metadata query (`NPU_IOC_BO_QUERY`).
 * Fixed-size (64 bytes), 8-byte aligned, identical on LP64 and RV32 ILP32.
 * Exposes logical BO metadata only; never leaks physical addresses, kernel
 * pointers, CSRs, core IDs, or foreign/global handles.
 */
struct npu_ioc_bo_query {
	uint32_t abi_version; /* IN/OUT: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size; /* IN/OUT: must be sizeof(struct npu_ioc_bo_query) */
	uint32_t bo_handle;   /* IN/OUT: fd-owned BO handle */
	uint32_t flags;       /* IN: must be 0 (query flags); OUT: BO flags (NPU_BO_FLAG_*) */
	uint64_t size;        /* OUT: logical requested BO byte size */
	uint64_t alloc_size;  /* OUT: backing aligned allocation size in bytes */
	uint64_t align;       /* OUT: effective backing alignment in bytes */
	uint32_t memory_kind; /* OUT: NPU_BO_MEM_KIND_* */
	uint32_t usage;       /* OUT: logical space/usage hint (NPU_SPACE_* / 0) */
	uint32_t can_mmap;    /* OUT: 1 if BO_MAP/mmap() is permitted, 0 otherwise */
	uint32_t can_sync;    /* OUT: 1 if BO_SYNC is permitted, 0 otherwise */
	uint32_t reserved[2]; /* IN: must be 0; OUT: 0 */
};

/*
 * User-pointer zero-copy BO import (`NPU_IOC_BO_IMPORT_USERPTR`).
 * Fixed-size (40 bytes), 8-byte aligned, identical on LP64 and RV32 ILP32.
 * Supported on shared-memory platforms only (`mem_is_device_local == 0`);
 * discrete VRAM returns `-EOPNOTSUPP`.
 */
struct npu_ioc_bo_import_userptr {
	uint32_t abi_version; /* IN: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size; /* IN: must be sizeof(struct npu_ioc_bo_import_userptr) */
	uint64_t user_ptr;    /* IN: 64B-aligned user-space virtual address */
	uint64_t size;        /* IN: byte length (> 0) */
	uint32_t usage;       /* IN: logical space/usage hint (0..6) */
	uint32_t flags;       /* IN: NPU_BO_USERPTR_FLAG_* (0 = device read-only) */
	uint32_t bo_handle;   /* OUT: per-device BO handle owned by this fd */
	uint32_t reserved;    /* IN: must be 0; OUT: 0 */
};

/* Immutable Graph & Job Submission Structures -------------------------------------------------- */

struct npu_graph_reloc {
	uint32_t desc_index;
	uint8_t  space_id;
	uint8_t  irq_fence;
	uint16_t reserved;
	uint64_t base_delta;
};

struct npu_ioc_graph_create {
	uint64_t descs_ptr;         /* IN: user ptr to num_descs * 64B descriptors */
	uint64_t relocs_ptr;        /* IN: must be 0 (v1 rejects relocs) */
	uint32_t num_descs;         /* IN: descriptor count (> 0) */
	uint32_t num_relocs;        /* IN: must be 0 in v1 */
	uint32_t required_features; /* IN: required LITENPU_FEAT_* mask */
	uint32_t flags;             /* IN: reserved (must be 0) */
	uint32_t graph_handle;      /* OUT: immutable kernel graph handle */
	uint32_t used_space_mask;   /* OUT: bitmask of bindable spaces 1..6 */
};

/* Graph Create v2 structural relocation record (24B, 8-byte aligned). */
#define NPU_GRAPH_RELOC_WIDTH_32         32u
#define NPU_GRAPH_RELOC_WIDTH_64         64u
#define NPU_GRAPH_RELOC_KIND_ABS_BASE     0u
#define NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET 1u

struct npu_graph_reloc_v2 {
	uint32_t template_index; /* IN: 0-based target 64B template index */
	uint32_t field_offset;   /* IN: byte offset within 64B template */
	uint64_t offset;         /* IN: width32 byte offset / width64 base delta */
	uint8_t  width;          /* IN: 32 or 64 */
	uint8_t  kind;           /* IN: ABS_BASE (0) / BASE_PLUS_OFFSET (1) */
	uint8_t  space_id;       /* IN: bindable NPU_SPACE_* (1..6) */
	uint8_t  flags;          /* IN: must be 0 */
	uint32_t reserved;       /* IN: must be 0 */
};

struct npu_ioc_graph_create_v2 {
	uint64_t descs_ptr;         /* IN: user ptr to num_descs * 64B templates */
	uint64_t relocs_ptr;        /* IN: user ptr to num_relocs * npu_graph_reloc_v2 */
	uint32_t num_descs;         /* IN: template count (1..MAX_DESCS) */
	uint32_t num_relocs;        /* IN: relocation count (0..MAX_RELOCS) */
	uint32_t required_features; /* IN: required LITENPU_FEAT_* mask */
	uint32_t flags;             /* IN: must be 0 */
	uint32_t graph_handle;      /* OUT: immutable kernel graph handle */
	uint32_t used_space_mask;   /* OUT: bitmask of bindable spaces 1..6 */
	uint32_t abi_version;       /* IN: must be NPU_UAPI_ABI_VERSION */
	uint32_t struct_size;       /* IN: must be sizeof(struct npu_ioc_graph_create_v2) */
	uint32_t reserved0;         /* IN: must be 0 */
	uint32_t reserved1;         /* IN: must be 0 */
};

struct npu_ioc_graph_destroy {
	uint32_t graph_handle; /* IN: graph handle */
	uint32_t reserved;
};

struct npu_space_binding {
	uint32_t space_id;  /* IN: NPU_SPACE_* (1..6) */
	uint32_t bo_handle; /* IN: BO handle owned by this fd */
	uint64_t offset;    /* IN: 64B-aligned byte offset within BO */
	uint32_t flags;     /* IN: NPU_BIND_* */
	uint32_t reserved;
};

struct npu_ioc_submit {
	uint64_t bindings_ptr; /* IN: user ptr to num_bindings * npu_space_binding */
	uint32_t graph_handle; /* IN: graph handle owned by this fd */
	uint32_t num_bindings; /* IN: number of space bindings */
	uint32_t priority;     /* IN: NPU_PRIO_* */
	uint32_t flags;        /* IN: NPU_SUBMIT_FLAG_* */
	uint32_t repeat;       /* IN: repeat count (0/1 = once) */
	uint32_t fence_id;     /* OUT: fence handle (last fence if repeat > 1) */
};

struct npu_ioc_submit_batch {
	uint64_t submits_ptr;    /* IN: user ptr to num_submits * npu_ioc_submit */
	uint64_t fences_out_ptr; /* IN/OUT: optional user ptr to num_submits * uint32_t */
	uint32_t num_submits;    /* IN: number of submits */
	uint32_t flags;          /* IN: NPU_BATCH_GROUP_FENCE (bit0 removed/rejected) */
	uint32_t group_fence;    /* OUT: fence covering all submits in batch */
	uint32_t reserved;
};

struct npu_ioc_wait {
	uint32_t fence_id;     /* IN: fence handle */
	uint32_t timeout_ms;   /* IN: timeout in ms (0 -> default) */
	int32_t  status;       /* OUT: 0 on completion, -errno on error/timeout */
	uint32_t core_mask;    /* OUT: bitmask of cores executed on */
	uint64_t hw_cycles;    /* OUT: hardware execution cycles */
	uint64_t stall_cycles; /* OUT: hardware DMA stall cycles */
};

/* IOCTL Command Numbers ------------------------------------------------------------------------ */

#define NPU_IOC_QUERY_DEVICE     _IOR(NPU_IOC_MAGIC, 0x00, struct npu_ioc_device_info)
#define NPU_IOC_QUERY_STATS      _IOR(NPU_IOC_MAGIC, 0x01, struct npu_ioc_device_stats)
#define NPU_IOC_QUERY_TELEMETRY  _IOWR(NPU_IOC_MAGIC, 0x02, struct npu_ioc_telemetry)
#define NPU_IOC_QUERY_CLIENTS    _IOWR(NPU_IOC_MAGIC, 0x03, struct npu_ioc_clients_query)
#define NPU_IOC_QUERY_HW_INFO    _IOWR(NPU_IOC_MAGIC, 0x04, struct npu_ioc_hw_info)

#define NPU_IOC_BO_CREATE         _IOWR(NPU_IOC_MAGIC, 0x10, struct npu_ioc_bo_create)
#define NPU_IOC_BO_DESTROY        _IOW(NPU_IOC_MAGIC,  0x11, struct npu_ioc_bo_destroy)
#define NPU_IOC_BO_MAP            _IOWR(NPU_IOC_MAGIC, 0x12, struct npu_ioc_bo_map)
#define NPU_IOC_BO_SYNC           _IOW(NPU_IOC_MAGIC,  0x13, struct npu_ioc_bo_sync)
#define NPU_IOC_BO_IMPORT_DMABUF  _IOWR(NPU_IOC_MAGIC, 0x14, struct npu_ioc_bo_dmabuf)
#define NPU_IOC_BO_EXPORT_DMABUF  _IOWR(NPU_IOC_MAGIC, 0x15, struct npu_ioc_bo_dmabuf)
#define NPU_IOC_BO_WRITE          _IOW(NPU_IOC_MAGIC,  0x16, struct npu_ioc_bo_rw)
#define NPU_IOC_BO_READ           _IOW(NPU_IOC_MAGIC,  0x17, struct npu_ioc_bo_rw)
#define NPU_IOC_BO_QUERY          _IOWR(NPU_IOC_MAGIC, 0x18, struct npu_ioc_bo_query)
#define NPU_IOC_BO_IMPORT_USERPTR _IOWR(NPU_IOC_MAGIC, 0x19, struct npu_ioc_bo_import_userptr)

#define NPU_IOC_GRAPH_CREATE     _IOWR(NPU_IOC_MAGIC, 0x20, struct npu_ioc_graph_create)
#define NPU_IOC_GRAPH_DESTROY    _IOW(NPU_IOC_MAGIC,  0x21, struct npu_ioc_graph_destroy)
#define NPU_IOC_GRAPH_CREATE_V2  _IOWR(NPU_IOC_MAGIC, 0x22, struct npu_ioc_graph_create_v2)

#define NPU_IOC_SUBMIT           _IOWR(NPU_IOC_MAGIC, 0x30, struct npu_ioc_submit)
#define NPU_IOC_SUBMIT_BATCH     _IOWR(NPU_IOC_MAGIC, 0x31, struct npu_ioc_submit_batch)
#define NPU_IOC_WAIT             _IOWR(NPU_IOC_MAGIC, 0x32, struct npu_ioc_wait)

/* Compile-Time Layout Checks (LP64 & RV32 ILP32 Parity, C99/C11/C++/Kernel Compatible) --------- */

#ifdef offsetof
#define NPU_UAPI_OFFSETOF_(type, member) offsetof(type, member)
#elif defined(__GNUC__) || defined(__clang__)
#define NPU_UAPI_OFFSETOF_(type, member) __builtin_offsetof(type, member)
#else
#define NPU_UAPI_OFFSETOF_(type, member) ((unsigned long)&(((type *)0)->member))
#endif

#if defined(__cplusplus) && __cplusplus >= 201103L
#define NPU_UAPI_STATIC_ASSERT_(cond, ident) static_assert((cond), #ident)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NPU_UAPI_STATIC_ASSERT_(cond, ident) _Static_assert((cond), #ident)
#else
#define NPU_UAPI_STATIC_ASSERT_(cond, ident) \
	typedef char npu_uapi_static_assert_##ident[(cond) ? 1 : -1]
#endif

/* Preserved v1/v2/v3 structure sizes (exact LP64/RV32 parity) */
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_device_info) == 120u, size_device_info);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_hw_info) == 176u, size_hw_info);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_device_stats) == 120u, size_device_stats);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_core_telemetry) == 56u, size_core_telemetry);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_telemetry) == 552u, size_telemetry);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_client_telemetry) == 168u, size_client_telemetry);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_clients_query) == 24u, size_clients_query);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_create) == 32u, size_bo_create);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_destroy) == 8u, size_bo_destroy);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_map) == 24u, size_bo_map);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_sync) == 24u, size_bo_sync);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_dmabuf) == 16u, size_bo_dmabuf);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_graph_reloc) == 16u, size_graph_reloc);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_graph_create) == 40u, size_graph_create);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_graph_reloc_v2) == 24u, size_graph_reloc_v2);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_graph_create_v2) == 56u, size_graph_create_v2);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_graph_destroy) == 8u, size_graph_destroy);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_space_binding) == 24u, size_space_binding);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_submit) == 32u, size_submit);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_submit_batch) == 32u, size_submit_batch);
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_wait) == 32u, size_wait);

/* UAPI v4 structure sizes & field offsets (zero implicit padding on LP64 and RV32 ILP32) */
NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_rw) == 48u, size_bo_rw);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, abi_version) == 0u, off_bo_rw_abi);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, struct_size) == 4u, off_bo_rw_sz);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, bo_handle) == 8u, off_bo_rw_handle);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, flags) == 12u, off_bo_rw_flags);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, bo_offset) == 16u, off_bo_rw_offset);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, user_ptr) == 24u, off_bo_rw_uptr);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, size) == 32u, off_bo_rw_size);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_rw, reserved) == 40u, off_bo_rw_rsvd);

NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_query) == 64u, size_bo_query);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, abi_version) == 0u, off_bo_q_abi);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, struct_size) == 4u, off_bo_q_sz);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, bo_handle) == 8u, off_bo_q_handle);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, flags) == 12u, off_bo_q_flags);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, size) == 16u, off_bo_q_size);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, alloc_size) == 24u, off_bo_q_alloc);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, align) == 32u, off_bo_q_align);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, memory_kind) == 40u, off_bo_q_mkind);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, usage) == 44u, off_bo_q_usage);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, can_mmap) == 48u, off_bo_q_mmap);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, can_sync) == 52u, off_bo_q_sync);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_query, reserved) == 56u, off_bo_q_rsvd);

NPU_UAPI_STATIC_ASSERT_(sizeof(struct npu_ioc_bo_import_userptr) == 40u, size_bo_import_userptr);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, abi_version) == 0u, off_bo_up_abi);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, struct_size) == 4u, off_bo_up_sz);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, user_ptr) == 8u, off_bo_up_uptr);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, size) == 16u, off_bo_up_size);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, usage) == 24u, off_bo_up_usage);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, flags) == 28u, off_bo_up_flags);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, bo_handle) == 32u, off_bo_up_handle);
NPU_UAPI_STATIC_ASSERT_(NPU_UAPI_OFFSETOF_(struct npu_ioc_bo_import_userptr, reserved) == 36u, off_bo_up_rsvd);

#undef NPU_UAPI_STATIC_ASSERT_
#undef NPU_UAPI_OFFSETOF_

#endif /* _UAPI_LITENPU_H */
