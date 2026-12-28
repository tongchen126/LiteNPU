/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pointer-free public hardware information record (`litenpu_hw_info_t`, 176 bytes)
 * shared by `litenpu_get_hw_info()` and `litenpu_monitor_get_hw_info()`.
 * Strictly freestanding C99/C++17/RV32-safe with explicit 8-byte alignment.
 */

#ifndef LITENPU_HW_INFO_H
#define LITENPU_HW_INFO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Hardware Information ABI Version & Capability Flags ----------------------------------------- */

#define LITENPU_HW_INFO_ABI_VERSION           1u

#define LITENPU_HW_INFO_FLAG_CLOCKS_VALID     (1u << 0)
#define LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY (1u << 1)
#define LITENPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC  (1u << 2)
#define LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID  (1u << 3)

#define LITENPU_HW_INFO_FLAG_MASK             0x0Fu

#ifndef LITENPU_HW_INFO_T_DEFINED
#define LITENPU_HW_INFO_T_DEFINED
typedef struct {
    uint32_t abi_version;            /* `LITENPU_HW_INFO_ABI_VERSION` */
    uint32_t struct_size;            /* `sizeof(litenpu_hw_info_t)` (`176`) */
    uint32_t info_flags;             /* `LITENPU_HW_INFO_FLAG_*` (0 = legacy/unknown) */
    uint32_t num_cores;              /* Active NPU core count */
    uint32_t hw_abi_version;         /* Hardware `CAPS0[31:24]` ABI version */
    uint32_t drv_version;            /* Library/driver version */
    uint32_t tile_m;                 /* Tile M */
    uint32_t tile_n;                 /* Tile N */
    uint32_t tile_k;                 /* Tile K */
    uint32_t simd_k;                 /* SIMD K */
    uint32_t lanes_n;                /* Lanes N */
    uint32_t dma_bytes;              /* DMA bus width in bytes */
    uint32_t feature_mask;           /* Common intersection of core feature masks */
    uint32_t feature_mask_any;       /* Union of core feature masks */
    uint32_t dtype_mask;             /* Common intersection of core dtype masks */
    uint32_t cmdq_fifo_depth;        /* CommandRing FIFO depth */
    uint32_t max_ring_order;         /* Maximum `log2(ring_size)` */
    uint32_t mem_is_device_local;    /* 1 = discrete VRAM, 0 = shared DRAM */
    uint32_t phys_addr_bits;         /* Physical DMA address bits */
    uint32_t hw_config_id;           /* Hardware configuration fingerprint (if valid) */
    uint32_t reserved0[2];           /* Reserved (zero) */
    uint64_t sys_clk_hz;             /* System clock in Hz (0 if unknown/invalid) */
    uint64_t npu_clk_hz;             /* NPU clock in Hz (0 if unknown/invalid) */
    uint64_t vram_bytes;             /* Device memory capacity */
    uint64_t onchip_per_core_bytes;  /* Minimum per-core on-chip arena capacity */
    uint64_t onchip_total_bytes;     /* Total on-chip arena capacity across cores */
    uint64_t mem_total_bytes;        /* Total managed device memory bytes */
    uint64_t reserved[5];            /* Reserved (zero) */
} litenpu_hw_info_t;
#endif /* !LITENPU_HW_INFO_T_DEFINED */

/*
 * Layout parity assertions shared by the public header and the internal mirror in
 * `internal/litenpu_bo.h` (both headers run these checks against whichever definition of
 * `litenpu_hw_info_t` is active). Keep size/offset changes in lockstep across both copies.
 */
#define LITENPU_HW_INFO_STATIC_ASSERT_(cond, ident) \
    typedef char litenpu_hw_info_static_assert_##ident[(cond) ? 1 : -1]
LITENPU_HW_INFO_STATIC_ASSERT_(sizeof(litenpu_hw_info_t) == 176u, size_176);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, abi_version) == 0u, off_abi_version);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, struct_size) == 4u, off_struct_size);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, info_flags) == 8u, off_info_flags);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, num_cores) == 12u, off_num_cores);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, hw_abi_version) == 16u, off_hw_abi_version);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, drv_version) == 20u, off_drv_version);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, tile_m) == 24u, off_tile_m);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, tile_n) == 28u, off_tile_n);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, tile_k) == 32u, off_tile_k);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, simd_k) == 36u, off_simd_k);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, lanes_n) == 40u, off_lanes_n);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, dma_bytes) == 44u, off_dma_bytes);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, feature_mask) == 48u, off_feature_mask);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, feature_mask_any) == 52u, off_feature_mask_any);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, dtype_mask) == 56u, off_dtype_mask);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, cmdq_fifo_depth) == 60u, off_cmdq_fifo_depth);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, max_ring_order) == 64u, off_max_ring_order);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, mem_is_device_local) == 68u, off_mem_is_device_local);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, phys_addr_bits) == 72u, off_phys_addr_bits);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, hw_config_id) == 76u, off_hw_config_id);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, reserved0) == 80u, off_reserved0);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, sys_clk_hz) == 88u, off_sys_clk_hz);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, npu_clk_hz) == 96u, off_npu_clk_hz);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, vram_bytes) == 104u, off_vram_bytes);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, onchip_per_core_bytes) == 112u, off_onchip_per_core_bytes);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, onchip_total_bytes) == 120u, off_onchip_total_bytes);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, mem_total_bytes) == 128u, off_mem_total_bytes);
LITENPU_HW_INFO_STATIC_ASSERT_(offsetof(litenpu_hw_info_t, reserved) == 136u, off_reserved);
#undef LITENPU_HW_INFO_STATIC_ASSERT_

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_HW_INFO_H */
