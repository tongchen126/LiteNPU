/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Pluggable Hardware Abstraction Layer (HAL) shared between Host SW Emulation
 * (`litenpu_hal_sw.c`) and Bare-Metal LiteX CSR + Cache (`litenpu_hal_litex.c`).
 */

#ifndef LITENPU_HAL_H
#define LITENPU_HAL_H

#include <stddef.h>
#include <stdint.h>
#include "litenpu_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Freestanding-safe fast word-aligned memory helpers (no host/newlib <string.h> dependency) */
#if defined(__GNUC__) || defined(__clang__)
typedef uint32_t litenpu_u32_alias_t __attribute__((__may_alias__));
#else
typedef uint32_t litenpu_u32_alias_t;
#endif

static inline void *litenpu_memcpy(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;

    if (n >= 16u && ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0u)) {
        while (((uintptr_t)d & 3u) != 0u) {
            *d++ = *s++;
            --n;
        }
        litenpu_u32_alias_t       *dw = (litenpu_u32_alias_t *)d;
        const litenpu_u32_alias_t *sw = (const litenpu_u32_alias_t *)s;
        while (n >= 16u) {
            uint32_t w0 = sw[0];
            uint32_t w1 = sw[1];
            uint32_t w2 = sw[2];
            uint32_t w3 = sw[3];
            dw[0] = w0;
            dw[1] = w1;
            dw[2] = w2;
            dw[3] = w3;
            dw += 4;
            sw += 4;
            n  -= 16u;
        }
        while (n >= 4u) {
            *dw++ = *sw++;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
    } else if (n >= 4u && ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u)) {
        litenpu_u32_alias_t       *dw = (litenpu_u32_alias_t *)d;
        const litenpu_u32_alias_t *sw = (const litenpu_u32_alias_t *)s;
        while (n >= 4u) {
            *dw++ = *sw++;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
    }

    while (n > 0u) {
        *d++ = *s++;
        --n;
    }
    return dst;
}

static inline void *litenpu_memmove(void *dst, const void *src, size_t n)
{
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d == s || n == 0u) {
        return dst;
    }
    if ((uintptr_t)d < (uintptr_t)s) {
        if (((uintptr_t)s - (uintptr_t)d) >= n || ((uintptr_t)s - (uintptr_t)d) >= 16u) {
            return litenpu_memcpy(dst, src, n);
        }
        if (n >= 8u && ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0u) &&
            (((uintptr_t)s - (uintptr_t)d) >= 4u)) {
            while (((uintptr_t)d & 3u) != 0u) {
                *d++ = *s++;
                --n;
            }
            litenpu_u32_alias_t       *dw = (litenpu_u32_alias_t *)d;
            const litenpu_u32_alias_t *sw = (const litenpu_u32_alias_t *)s;
            while (n >= 4u) {
                *dw++ = *sw++;
                n    -= 4u;
            }
            d = (uint8_t *)dw;
            s = (const uint8_t *)sw;
        }
        while (n > 0u) {
            *d++ = *s++;
            --n;
        }
    } else {
        if (((uintptr_t)d - (uintptr_t)s) >= n) {
            return litenpu_memcpy(dst, src, n);
        }
        for (size_t i = n; i > 0u; --i) {
            d[i - 1u] = s[i - 1u];
        }
    }
    return dst;
}

static inline void *litenpu_memset(void *dst, int val, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    uint8_t  b = (uint8_t)val;

    if (n >= 8u) {
        while (((uintptr_t)d & 3u) != 0u) {
            *d++ = b;
            --n;
        }
        uint32_t w4 = (uint32_t)b * 0x01010101u;
        litenpu_u32_alias_t *dw = (litenpu_u32_alias_t *)d;
        while (n >= 16u) {
            dw[0] = w4;
            dw[1] = w4;
            dw[2] = w4;
            dw[3] = w4;
            dw += 4;
            n  -= 16u;
        }
        while (n >= 4u) {
            *dw++ = w4;
            n    -= 4u;
        }
        d = (uint8_t *)dw;
    }

    while (n > 0u) {
        *d++ = b;
        --n;
    }
    return dst;
}

/* Limits for static software emulation & multi-engine cluster tracking */
#define LITENPU_MAX_ENGINES  8u
#define LITENPU_MAX_TILE_DIM 64u

/* Status / error codes shared across HAL, loader, and runtime */
#define LITENPU_OK                     0
#define LITENPU_ERR_NULL_PTR          (-1)
#define LITENPU_ERR_ALIGNMENT         (-2)
#define LITENPU_ERR_BAD_MAGIC         (-3)
#define LITENPU_ERR_BAD_ABI           (-4)
#define LITENPU_ERR_PKG_TRUNCATED     (-5)
#define LITENPU_ERR_CRC_MISMATCH      (-6)
#define LITENPU_ERR_ARENA_TOO_SMALL   (-7)
#define LITENPU_ERR_HW_CAPS_MISMATCH  (-8)
#define LITENPU_ERR_UNSUPPORTED_OP    (-9)
#define LITENPU_ERR_UNSUPPORTED_DTYPE (-10)
#define LITENPU_ERR_HAL_DMA           (-11)
#define LITENPU_ERR_HAL_CFG           (-12)
#define LITENPU_ERR_HAL_TIMEOUT       (-13)
#define LITENPU_ERR_BOUNDS            (-14)
#define LITENPU_ERR_IO                (-15)
#define LITENPU_ERR_JOB_TABLE_FULL    (-16)
#define LITENPU_ERR_JOB_NOT_FOUND     (-17)
#define LITENPU_ERR_JOB_BUSY          (-18)
#ifndef LITENPU_ERR_INVALID_ARG
#define LITENPU_ERR_INVALID_ARG       (-19)
#endif
#ifndef LITENPU_ERR_NO_MEM
#define LITENPU_ERR_NO_MEM            (-20)
#endif
#ifndef LITENPU_ERR_POOL_EXHAUSTED
#define LITENPU_ERR_POOL_EXHAUSTED    (-21)
#endif
#ifndef LITENPU_ERR_NOT_FOUND
#define LITENPU_ERR_NOT_FOUND         (-22)
#endif
#ifndef LITENPU_ERR_BUSY
#define LITENPU_ERR_BUSY              (-23)
#endif
#ifndef LITENPU_ERR_BACKEND
#define LITENPU_ERR_BACKEND           (-24)
#endif
#ifndef LITENPU_ERR_CORE_RESET
#define LITENPU_ERR_CORE_RESET        (-25)
#endif
#ifndef LITENPU_ERR_BAD_PACKAGE
#define LITENPU_ERR_BAD_PACKAGE       (-26)
#endif
#ifndef LITENPU_ERR_BAD_PLAN
#define LITENPU_ERR_BAD_PLAN          (-27)
#endif
#ifndef LITENPU_ERR_PLAN_COUNT
#define LITENPU_ERR_PLAN_COUNT        (-28)
#endif

/* Tile Engine CSR bit definitions */
#define LITENPU_CTRL_START           (1u << 0)
#define LITENPU_CTRL_SOFT_RESET      (1u << 1)

#define LITENPU_STATUS_BUSY          (1u << 0)
#define LITENPU_STATUS_DONE          (1u << 1)
#define LITENPU_STATUS_DMA_ERR       (1u << 2)
#define LITENPU_STATUS_CFG_ERR       (1u << 3)
#define LITENPU_STATUS_DMA_TIMEOUT   (1u << 4)

/* Hardware Tile Descriptor Ring (`CommandRing v2`) CSR bits & sizing */
#define LITENPU_HW_DESC_BYTES            64u
#define LITENPU_HW_DESC_WORDS            16u
#define LITENPU_CMD_RING_DEFAULT_CAP     2048u
#define LITENPU_BAKED_CACHE_SLOTS        4u
#define LITENPU_BAKED_MAX_SEGMENTS       16u

#define LITENPU_CMDQ_CTRL_ABORT          (1u << 0)

#define LITENPU_CMDQ_STATUS_BUSY         (1u << 0)
#define LITENPU_CMDQ_STATUS_IDLE         (1u << 1)
#define LITENPU_CMDQ_STATUS_DONE         LITENPU_CMDQ_STATUS_IDLE
#define LITENPU_CMDQ_STATUS_ERR          (1u << 2)
#define LITENPU_CMDQ_STATUS_DMA_ERR      (1u << 3)
#define LITENPU_CMDQ_STATUS_CFG_ERR      (1u << 4)
#define LITENPU_CMDQ_STATUS_DMA_TIMEOUT  (1u << 5)
#define LITENPU_CMDQ_STATUS_DEPTH_SHIFT     8u
#define LITENPU_CMDQ_STATUS_DEPTH_MASK      0xFFu
#define LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT 16u
#define LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK  0xFFFFu

/*
 * Architecture-safe C runtime virtual pointer tag for On-Chip Block RAM Scratchpad (`AddrSpaceID=7`):
 *   - 32-bit RV32: `0xE0000000 | sc_off` (disjoint from DDR `0x40000000+` & CSRs `0xF0000000+`).
 *   - 64-bit Host: `0x4F4E434880000000ULL | sc_off` (disjoint from canonical user-space `0x00007f..` addresses).
 * Never emitted into hardware DMA address words; translated to `(space_id = 7, pure offset32)` in `w15`.
 */
#if UINTPTR_MAX > 0xFFFFFFFFUL
#define LITENPU_ONCHIP_VIRT_BASE ((uintptr_t)0x4F4E434880000000ULL)
#define LITENPU_ONCHIP_VIRT_MASK ((uintptr_t)0xFFFFFFFFF0000000ULL)
#else
#define LITENPU_ONCHIP_VIRT_BASE ((uintptr_t)0xE0000000UL)
#define LITENPU_ONCHIP_VIRT_MASK ((uintptr_t)0xF0000000UL)
#endif

#define LITENPU_ONCHIP_PTR_OFF_MASK ((uintptr_t)0x0FFFFFFFUL)

static inline int litenpu_is_onchip_ptr(const void *ptr)
{
    return (ptr != NULL) && ((((uintptr_t)ptr) & LITENPU_ONCHIP_VIRT_MASK) == LITENPU_ONCHIP_VIRT_BASE);
}

static inline void *litenpu_onchip_ptr_from_off(uint32_t sc_off)
{
    return (void *)(LITENPU_ONCHIP_VIRT_BASE | ((uintptr_t)sc_off & LITENPU_ONCHIP_PTR_OFF_MASK));
}

static inline uint32_t litenpu_onchip_off_from_ptr(const void *ptr)
{
    return (uint32_t)(((uintptr_t)ptr) & LITENPU_ONCHIP_PTR_OFF_MASK);
}

#define LITENPU_FLAG_ACCUM_INIT      (1u << 0)
#define LITENPU_FLAG_ACCUM_OUT       (1u << 1)
#define LITENPU_FLAG_PER_CHANNEL     (1u << 2)
#define LITENPU_FLAG_FUSED_LUT       (1u << 28)
#define LITENPU_FLAG_ASYM_W_ZP       (1u << 29)
#define LITENPU_FLAG_MODIFIER        (1u << 30)
#define LITENPU_FLAG_SPATIAL_IM2COL  (1u << 31)

#define LITENPU_QUANT_REUSE_EPI       (1u << 24)
#define LITENPU_QUANT_SP_CACHE_RESET  (1u << 25)
#define LITENPU_QUANT_TILE_BLOCKED_IN (1u << 26)
#define LITENPU_QUANT_REUSE_LUT       (1u << 27)
#define LITENPU_QUANT_WIN_SW_HI       (1u << 28)
#define LITENPU_QUANT_WIN_SH_HI       (1u << 29)
#define LITENPU_QUANT_WIN_KW_HI       (1u << 30)
#define LITENPU_QUANT_WIN_KH_HI       (1u << 31)

/* `window_cfg[7:0]` auxiliary mode bits for `SPATIAL2D` ops */
#define LITENPU_SPATIAL_AUX_GLOBAL_POOL (1u << 0)
#define LITENPU_SPATIAL_AUX_EXCLUDE_PAD (1u << 1)
#define LITENPU_SPATIAL_AUX_POOL_BYPASS (1u << 2)
#define LITENPU_SPATIAL_AUX_CACHE_RESET (1u << 3)

/* `window_cfg[7:4]` group-size K-tile shift (`log2(group_size / tile_k)`) for `LOWBIT` `GROUP_QUANT` */
#define LITENPU_WINDOW_GRP_KT_SHIFT(s)     (((uint32_t)(s) & 0x0Fu) << 4)
#define LITENPU_WINDOW_GET_GRP_KT_SHIFT(w) (((uint32_t)(w) >> 4) & 0x0Fu)
#define LITENPU_LOWBIT_GROUP_ENTRY_BYTES   2u
#define LITENPU_LOWBIT_GROUP_MAX_MULT      1023u

/* TileEngine hardware `op_mode` values (matches litenpu.common.HWOpMode) */
typedef enum {
    LITENPU_HW_OP_GEMM         = 0,
    LITENPU_HW_OP_DW_CONV      = 1,
    LITENPU_HW_OP_MAXPOOL      = 2,
    LITENPU_HW_OP_AVGPOOL      = 3,
    LITENPU_HW_OP_ELEMWISE_ADD = 4,
    LITENPU_HW_OP_ELEMWISE_MUL = 5,
    LITENPU_HW_OP_LUT_ACT      = 6,
    LITENPU_HW_OP_DMA_2D_OP    = 7,
    LITENPU_HW_OP_TRANSPOSE_2D = 8,
    LITENPU_HW_OP_BMM_DYN      = 9,
    LITENPU_HW_OP_LAYERNORM    = 10,
    LITENPU_HW_OP_RMSNORM      = 11,
    LITENPU_HW_OP_ROW_SOFTMAX  = 12
} litenpu_hw_op_mode_t;

/* DMA_2D_OP sub-modes (`window_cfg[7:0]`, matches litenpu.common.DMAOpSubMode) */
typedef enum {
    LITENPU_DMA_OP_COPY_2D     = 0,
    LITENPU_DMA_OP_FILL_CONST  = 1,
    LITENPU_DMA_OP_RESIZE_NN   = 2,
    LITENPU_DMA_OP_GATHER_ROWS = 3
} litenpu_dma_submode_t;

/* `window_cfg[7:0]` auxiliary mode bits for `ROW_SOFTMAX` (`NormReduceEngine`) */
#define LITENPU_NORM_AUX_CAUSAL_ROW_INC (1u << 0)

/* Synthesized Hardware Capability Descriptor read from CAPS0 / CAPS1 / DTYPE_MASK / FEATURE_MASK */
typedef struct {
    uint8_t  abi_version;
    uint8_t  simd_k;
    uint8_t  lanes_n;
    uint8_t  dma_bytes;
    uint8_t  tile_m;
    uint8_t  tile_n;
    uint8_t  tile_k;
    uint8_t  num_engines;
    uint32_t dtype_mask;
    uint32_t feature_mask;
    uint32_t onchip_arena_bytes;
} litenpu_hw_caps_t;

/* Self-describing Hardware Memory & CommandRing v2 Topology read from TOPOLOGY_INFO / VRAM_BYTES */
typedef struct {
    uint8_t  mem_is_device_local; /* 1 = discrete PCIe VRAM, 0 = shared SoC DRAM */
    uint8_t  phys_addr_bits;      /* Physical DMA address width (default 48) */
    uint8_t  cmdq_fifo_depth;     /* On-chip BRAM descriptor prefetch FIFO depth */
    uint8_t  max_ring_order;      /* Maximum supported log2(ring_size) (default 16 = 65536) */
    uint32_t onchip_kb;           /* Synthesized On-Chip Scratchpad size in KiB */
    uint64_t vram_bytes;          /* Synthesized 64-bit physical DRAM/VRAM capacity in bytes */
} litenpu_hw_topology_t;

/* Single Hardware Tile / Streaming Job Descriptor */
typedef struct {
    const int8_t *in_base;        /* Pointer to primary input in memory */
    const int8_t *weight_base;    /* Pointer to packed weights (GEMM / DW_CONV) */
    const void   *epi_base;       /* Pointer to ChannelEpilogue records (or LUT base) */
    int8_t       *out_base;       /* Pointer to output buffer in memory */
    const void   *in2_base;       /* Secondary input (ELEMWISE/BMM) */
    const void   *lut_base;       /* Optional 256B LUT address (when fused_lut or LUT_ACT) */
    uint32_t      in_row_stride;  /* Input row stride in bytes */
    uint32_t      out_row_stride; /* Output row stride in bytes */
    uint32_t      in2_stride;     /* Secondary input row stride in bytes */
    uint32_t      k_len;          /* Reduction length K_padded (or row_bytes / c_bytes) */
    uint32_t      spatial_cfg;    /* [31:16]=in_h, [15:0]=in_w or num_rows */
    uint32_t      window_cfg;     /* [31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux */
    uint32_t      pad_zp_cfg;     /* [31:24]=pad_t, [23:16]=pad_l, [15:8]=in2_zp, [7:0]=in_zp */
    uint8_t       op_mode;        /* litenpu_hw_op_mode_t (0 = GEMM) */
    uint8_t       accum_init;     /* 1 = clear accumulator before K loop */
    uint8_t       accum_out;      /* 1 = run epilogue & write [TM, TN] output */
    uint8_t       per_channel;    /* 1 = per-channel epilogue, 0 = broadcast record 0 */
    uint8_t       in_dtype;       /* Input 1 DType */
    uint8_t       w_dtype;        /* Weight / Input 2 DType */
    uint8_t       out_dtype;      /* Output DType (0 or INT8 -> INT8; UINT8 -> UINT8) */
    uint8_t       fused_lut;      /* 1 = apply 256B LUT after epilogue */
    uint8_t       asym_w_zp;      /* 1 = apply `- w_zp * row_sum_x` correction */
    uint8_t       modifier_flag;  /* 1 = BROADCAST_IN2 or TRANSPOSE_B */
    int8_t        out_zp;         /* Output zero-point byte (int8 for INT8, uint8 for UINT8) */
    int8_t        clamp_min;      /* Clamp min byte (int8 for INT8, uint8 for UINT8) */
    int8_t        clamp_max;      /* Clamp max byte (int8 for INT8, uint8 for UINT8) */
    uint8_t       m_valid;        /* 0 = full TILE_M rows; 1..TILE_M = valid rows for this tile */
    uint8_t       spatial_im2col; /* 1 = on-the-fly 2D sliding-window im2col on GEMM (`SPATIAL2D`) */
    uint8_t       reuse_epi;       /* 1 = reuse resident EpilogueParamBuffer when `epi_base` matches */
    uint8_t       sp_cache_reset;  /* 1 = force Spatial2DUnit line-buffer invalidation on tile start */
    uint8_t       tile_blocked_in; /* 1 = input activation stored in `[M/TM, K/TK, TM, TK]` tile blocks */
    uint8_t       reuse_lut;       /* 1 = reuse resident 256B LutTableBuffer (`quant_cfg[27]`) */
    uint8_t       win_hi4;         /* [3:0] = {kh_b4, kw_b4, sh_b4, sw_b4} (`quant_cfg[31:28]`) */
    uint32_t      tile_coord;     /* [31:16]=out_w, [15:0]=oh_start (`SPATIAL2D`) */
    uint32_t      in2_raw_u32;    /* Raw 32-bit `in2_base` override (`[31:16]=ow_start, [15:0]=c_blocks`) */
    uint32_t      addr_space_cfg; /* Optional explicit `w15` `AddrSpaceID` word (0 = RAW; ONCHIP auto-set) */
} litenpu_tile_desc_t;

/*
 * 64-byte (`512-bit`, `16 x uint32`, `4 x 128-bit` DMA beats) Hardware CommandRing Descriptor
 * (matches `litenpu.common.HWTileDesc` and `core/cmd_ring.py`).
 * Naturally 4-byte aligned (without `__attribute__((packed))`) so RV32 GCC emits 16 `sw`
 * word stores instead of 64 `sb` byte stores!
 */
typedef struct {
    uint32_t flags;          /*  0: TileEngine `flags` CSR word */
    uint32_t in_base;        /*  4: Primary input DMA byte offset */
    uint32_t weight_base;    /*  8: Weight / BMM-LUT DMA byte offset */
    uint32_t epi_base;       /* 12: Epilogue table DMA byte offset */
    uint32_t out_base;       /* 16: Output sub-matrix DMA byte offset */
    uint32_t in_row_stride;  /* 20: Input 1 row byte stride */
    uint32_t out_row_stride; /* 24: Output row byte stride */
    uint32_t k_len;          /* 28: Reduction length K or streaming row_bytes */
    uint32_t quant_cfg;      /* 32: [7:0]=out_zp, [15:8]=cmin, [23:16]=cmax, [27:24]=REUSE/SP/TB */
    uint32_t in2_base;       /* 36: Secondary input DMA byte offset or SPATIAL2D raw */
    uint32_t in2_stride;     /* 40: Secondary stride or 256B LUT DMA byte offset */
    uint32_t spatial_cfg;    /* 44: [31:16]=in_h/ch, [15:0]=in_w/num_rows */
    uint32_t window_cfg;     /* 48: [31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:8]=dh/dw, [7:0]=aux */
    uint32_t pad_zp_cfg;     /* 52: [31:24]=pad_t, [23:16]=pad_l, [15:8]=in2_zp, [7:0]=in_zp */
    uint32_t tile_coord;     /* 56: [31:16]=out_w, [15:0]=oh_start / eff_n */
    union {
        uint32_t addr_space_cfg; /* 60: `w15` 3-bit `AddrSpaceID`s, `irq_fence`, & `desc_opcode` */
        uint32_t desc_meta;
    };
} litenpu_hw_tile_desc_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(litenpu_hw_tile_desc_t) == 64, "litenpu_hw_tile_desc_t must be 64 bytes");
#endif

static inline void litenpu_hw_desc_init_set_base(
    litenpu_hw_tile_desc_t *hwd,
    uint8_t                 space_id,
    uint64_t                base_addr64,
    uint8_t                 irq_fence)
{
    litenpu_memset(hwd, 0, sizeof(*hwd));
    hwd->in_base        = (uint32_t)(base_addr64 & 0xFFFFFFFFULL);
    hwd->weight_base    = (uint32_t)((base_addr64 >> 32) & 0xFFFFFFFFULL);
    hwd->addr_space_cfg = litenpu_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence,
        space_id,
        (uint8_t)LITENPU_DESC_OP_SET_BASE
    );
}

static inline void litenpu_hw_desc_init_nop_fence(
    litenpu_hw_tile_desc_t *hwd,
    uint8_t                 irq_fence)
{
    litenpu_memset(hwd, 0, sizeof(*hwd));
    hwd->addr_space_cfg = litenpu_pack_addr_space_cfg(
        0u, 0u, 0u, 0u, 0u, 0u,
        irq_fence,
        0u,
        (uint8_t)LITENPU_DESC_OP_NOP_FENCE
    );
}

/* Cumulative HAL-level hardware & cache telemetry */
typedef struct {
    uint64_t hw_cycles;
    uint64_t hw_stall_cycles;
    uint32_t tile_dispatches;
    uint32_t cache_flushes;
} litenpu_hal_perf_t;

/* Core HAL interface implemented by both litenpu_hal_sw.c and litenpu_hal_litex.c */
int      litenpu_hal_read_caps(litenpu_hw_caps_t *caps);
int      litenpu_hal_read_topology(litenpu_hw_topology_t *topo_out);
int      litenpu_hal_set_base_reg(uint8_t engine_id, uint8_t space_id, uint64_t base_addr);
uint64_t litenpu_hal_get_base_reg(uint8_t engine_id, uint8_t space_id);
uint32_t litenpu_hal_read_irq_status(uint8_t engine_id);
void     litenpu_hal_clear_irq_status(uint8_t engine_id, uint32_t w1c_mask);
void     litenpu_hal_set_irq_enable(uint8_t engine_id, uint32_t enable_mask);
int      litenpu_hal_ptr_to_dma_addr(const void *ptr, uint32_t *dma_addr_out);
int      litenpu_hal_ptr_to_dma_loc(const void *ptr, uint32_t *dma_off_out, uint8_t *space_id_out);
void     litenpu_hal_get_desc_scratch(litenpu_hw_tile_desc_t **default_ring_out,
                                      uint32_t *ring_cap_out,
                                      litenpu_hw_tile_desc_t **bake_pools_out,
                                      uint32_t *bake_slot_cap_out);
int      litenpu_hal_run_tile(uint8_t engine_id, const litenpu_tile_desc_t *desc,
                              uint32_t *cycles_out, uint32_t *stall_cycles_out);
uint32_t litenpu_hal_get_cmd_ring_depth(uint8_t engine_id);
int      litenpu_hal_pack_hw_desc(uint8_t engine_id, const litenpu_tile_desc_t *desc,
                                  litenpu_hw_tile_desc_t *hw_desc_out);
int      litenpu_hal_cmdq_reset(uint8_t engine_id);
int      litenpu_hal_cmdq_configure_ring(uint8_t engine_id,
                                         const litenpu_hw_tile_desc_t *ring_base,
                                         uint8_t ring_order);
int      litenpu_hal_submit_cmd_ring(uint8_t engine_id,
                                     uint32_t new_wptr,
                                     uint32_t target_fence_seq,
                                     int wait_completion,
                                     uint32_t *rptr_out,
                                     uint32_t *completed_seq_out,
                                     uint32_t *err_idx_out);
int      litenpu_hal_submit_desc_batch_ex(uint8_t engine_id, const litenpu_hw_tile_desc_t *descs,
                                          uint32_t count, int flush_descs,
                                          uint32_t *completed_out, uint32_t *err_idx_out,
                                          uint32_t *cycles_out, uint32_t *stall_cycles_out);
int      litenpu_hal_submit_desc_batch(uint8_t engine_id, const litenpu_hw_tile_desc_t *descs,
                                       uint32_t count, uint32_t *completed_out, uint32_t *err_idx_out,
                                       uint32_t *cycles_out, uint32_t *stall_cycles_out);
void     litenpu_hal_sync_for_device(const void *addr, uint32_t bytes);
void     litenpu_hal_sync_for_cpu(const void *addr, uint32_t bytes);

void litenpu_hal_get_perf(litenpu_hal_perf_t *perf_out);
void litenpu_hal_reset_perf(void);

/* Scheduler Queue & Status Register HAL (implemented by litenpu_hal_sw.c and litenpu_hal_litex.c) */
int32_t   litenpu_hal_sched_get_pending(void);
void      litenpu_hal_sched_set_pending(int32_t count);
int32_t   litenpu_hal_sched_add_pending(int32_t delta);
uintptr_t litenpu_hal_sched_get_table_base(void);
void      litenpu_hal_sched_set_table_base(uintptr_t addr);
uint32_t  litenpu_hal_sched_get_status(void);
void      litenpu_hal_sched_set_status(uint32_t status_word);
uint32_t  litenpu_hal_read_cycles32(void);

/* Host Software Emulation configuration hooks (implemented in litenpu_hal_sw.c) */
void     litenpu_hal_sw_set_caps(const litenpu_hw_caps_t *caps);
void     litenpu_hal_sw_reset_default_caps(void);
void     litenpu_hal_sw_set_cmdq_depth(uint32_t depth);
void     litenpu_hal_sw_set_dma_base(uintptr_t base);
void     litenpu_hal_sw_set_base_reg(uint8_t engine_id, uint8_t space_id, uint64_t base_addr);
uint64_t litenpu_hal_sw_get_base_reg(uint8_t engine_id, uint8_t space_id);

/* Shared bit-exact 64-bit integer requantization helper */
static inline int8_t litenpu_requantize_scalar(
    int32_t acc_i32,
    int32_t effective_bias,
    int32_t mult,
    uint8_t rshift,
    int8_t  out_zp,
    int16_t clamp_min,
    int16_t clamp_max)
{
    int64_t acc    = (int64_t)acc_i32 + (int64_t)effective_bias;
    int64_t prod   = (rshift > 62u) ? 0 : (acc * (int64_t)mult);
    uint8_t sh     = (rshift > 62u) ? 0u : rshift;
    int64_t nudged = (sh > 0u) ? (prod + ((int64_t)1 << (sh - 1u))) : prod;
    int64_t scaled = ((sh > 0u) ? (nudged >> sh) : nudged) + (int64_t)out_zp;
    if (scaled < (int64_t)clamp_min) {
        scaled = (int64_t)clamp_min;
    }
    if (scaled > (int64_t)clamp_max) {
        scaled = (int64_t)clamp_max;
    }
    return (int8_t)scaled;
}

/* Exact floor integer square-root (`floor(sqrt(n))`) for 64-bit unsigned integers (`n < 2^62`) */
static inline uint64_t litenpu_isqrt_u64(uint64_t n)
{
    uint64_t x   = n;
    uint64_t res = 0u;
    uint64_t bit = (uint64_t)1u << 60;
    while (bit > x) {
        bit >>= 2;
    }
    while (bit != 0u) {
        if (x >= (res + bit)) {
            x   -= (res + bit);
            res  = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* Shared 4-bit `W4A8` (`FEAT_LOWBIT`) nibble & group-header decode helpers */
static inline int litenpu_w4_is_double_k(
    uint32_t tile_k,
    uint32_t simd_k,
    uint32_t lanes_n,
    uint32_t dma_bytes)
{
    if (simd_k == 0u || dma_bytes == 0u) {
        return 0;
    }
    return (((tile_k / simd_k) % 2u) == 0u &&
            (dma_bytes / simd_k) >= 2u &&
            (lanes_n * simd_k) >= dma_bytes) ? 1 : 0;
}

static inline int32_t litenpu_decode_nibble_s4(uint8_t nib_u4, int is_u4)
{
    uint8_t x = (uint8_t)((nib_u4 & 0x0Fu) ^ (is_u4 ? 0x08u : 0x00u));
    return (x >= 8u) ? ((int32_t)x - 16) : (int32_t)x;
}

static inline void litenpu_decode_group_param_u16(
    const uint8_t *p,
    uint32_t      *g_mult_out,
    int32_t       *g_wzp_out)
{
    uint16_t w16 = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    uint16_t r6  = (uint16_t)((w16 >> 10) & 0x3Fu);
    *g_mult_out  = (uint32_t)(w16 & 0x03FFu);
    *g_wzp_out   = (r6 >= 32u) ? ((int32_t)r6 - 64) : (int32_t)r6;
}

static inline int32_t litenpu_read_packed_w4_elem(
    const uint8_t *ktile_bytes,
    uint32_t       tn,
    uint32_t       tk,
    uint32_t       simd_k,
    uint32_t       lanes_n,
    int            double_k,
    int            is_u4,
    uint32_t       nl,
    uint32_t       kl)
{
    (void)tk;
    uint32_t n_groups   = tn / lanes_n;
    uint32_t ng         = nl / lanes_n;
    uint32_t lane       = nl % lanes_n;
    uint32_t ks         = kl / simd_k;
    uint32_t s          = kl % simd_k;
    uint32_t nibble_idx = double_k
        ? ((((((ks >> 1) * n_groups + ng) * lanes_n + lane) * 2u + (ks & 1u)) * simd_k) + s)
        : ((((ks * n_groups + ng) * lanes_n + lane) * simd_k) + s);
    uint8_t raw_b = ktile_bytes[nibble_idx >> 1];
    uint8_t nib   = ((nibble_idx & 1u) != 0u) ? (uint8_t)(raw_b >> 4) : (uint8_t)(raw_b & 0x0Fu);
    return litenpu_decode_nibble_s4(nib, is_u4);
}

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_HAL_H */
