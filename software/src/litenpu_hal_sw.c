/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host GCC bit-exact software Tile Engine HAL backend (Unit U6).
 */

#include <stddef.h>

#include "litenpu_hal.h"

/* Default Hardware Capabilities (matches litenpu.common.HardwareConfig(features=HWFeature.CNN)) */
static litenpu_hw_caps_t g_sw_caps = {
    .abi_version        = (uint8_t)LITENPU_ABI_VERSION,
    .simd_k             = 8u,
    .lanes_n            = 8u,
    .dma_bytes          = 16u,
    .tile_m             = 16u,
    .tile_n             = 16u,
    .tile_k             = 16u,
    .num_engines        = 1u,
    .dtype_mask         = (1u << LITENPU_DTYPE_INT8) | (1u << LITENPU_DTYPE_UINT8),
    .feature_mask       = LITENPU_FEAT_CNN,
    .onchip_arena_bytes = 0u
};

#define LITENPU_SW_MAX_ONCHIP_BYTES (512u * 1024u)
static uint8_t g_sw_onchip_mem[LITENPU_SW_MAX_ONCHIP_BYTES] __attribute__((aligned(64)));

/* Static on-chip [TM, TN] INT32 accumulators, row/col sums & 256B LUT per simulated engine (zero malloc) */
static int32_t g_sw_acc[LITENPU_MAX_ENGINES][LITENPU_MAX_TILE_DIM][LITENPU_MAX_TILE_DIM];
static int32_t g_sw_row_sum_x[LITENPU_MAX_ENGINES][LITENPU_MAX_TILE_DIM];
static int32_t g_sw_col_sum_b[LITENPU_MAX_ENGINES][LITENPU_MAX_TILE_DIM];
static uint8_t                  g_sw_lut[LITENPU_MAX_ENGINES][256];
static uint8_t                  g_sw_lut_valid[LITENPU_MAX_ENGINES];
static litenpu_channel_epilogue_t g_sw_epi_cache[LITENPU_MAX_ENGINES][LITENPU_MAX_TILE_DIM];
static const void              *g_sw_epi_addr[LITENPU_MAX_ENGINES];
static uint8_t                  g_sw_epi_bmm_sc[LITENPU_MAX_ENGINES];
static uint8_t                  g_sw_epi_pw_mode[LITENPU_MAX_ENGINES];
static uint8_t                  g_sw_epi_valid[LITENPU_MAX_ENGINES];
static uint8_t                  g_sw_norm_row[LITENPU_MAX_ENGINES][4096];
static uint8_t                  g_sw_win_hi4[LITENPU_MAX_ENGINES];

/* Deterministic Q16 exp(-i / 32.0) LUT for i = 1..377 (matches litenpu.common.SOFTMAX_EXP_LUT_Q16) */
static const uint16_t k_sw_softmax_exp_lut_tail[377] = {
    63520u, 61565u, 59671u, 57835u, 56056u, 54331u, 52660u, 51039u, 49469u, 47947u, 46472u, 45042u,
    43656u, 42313u, 41011u, 39750u, 38527u, 37341u, 36192u, 35079u, 34000u, 32954u, 31940u, 30957u,
    30005u, 29081u, 28187u, 27319u, 26479u, 25664u, 24875u, 24109u, 23368u, 22649u, 21952u, 21276u,
    20622u, 19987u, 19372u, 18776u, 18199u, 17639u, 17096u, 16570u, 16060u, 15566u, 15087u, 14623u,
    14173u, 13737u, 13314u, 12905u, 12508u, 12123u, 11750u, 11388u, 11038u, 10698u, 10369u, 10050u,
     9741u,  9441u,  9151u,  8869u,  8596u,  8332u,  8076u,  7827u,  7586u,  7353u,  7127u,  6907u,
     6695u,  6489u,  6289u,  6096u,  5908u,  5726u,  5550u,  5380u,  5214u,  5054u,  4898u,  4747u,
     4601u,  4460u,  4323u,  4190u,  4061u,  3936u,  3815u,  3697u,  3584u,  3473u,  3366u,  3263u,
     3162u,  3065u,  2971u,  2879u,  2791u,  2705u,  2622u,  2541u,  2463u,  2387u,  2314u,  2243u,
     2174u,  2107u,  2042u,  1979u,  1918u,  1859u,  1802u,  1746u,  1693u,  1641u,  1590u,  1541u,
     1494u,  1448u,  1403u,  1360u,  1318u,  1278u,  1238u,  1200u,  1163u,  1128u,  1093u,  1059u,
     1027u,   995u,   964u,   935u,   906u,   878u,   851u,   825u,   800u,   775u,   751u,   728u,
      706u,   684u,   663u,   642u,   623u,   604u,   585u,   567u,   550u,   533u,   516u,   500u,
      485u,   470u,   456u,   442u,   428u,   415u,   402u,   390u,   378u,   366u,   355u,   344u,
      333u,   323u,   313u,   303u,   294u,   285u,   276u,   268u,   260u,   252u,   244u,   236u,
      229u,   222u,   215u,   209u,   202u,   196u,   190u,   184u,   178u,   173u,   168u,   162u,
      157u,   153u,   148u,   143u,   139u,   135u,   131u,   127u,   123u,   119u,   115u,   112u,
      108u,   105u,   102u,    99u,    95u,    93u,    90u,    87u,    84u,    82u,    79u,    77u,
       74u,    72u,    70u,    68u,    66u,    64u,    62u,    60u,    58u,    56u,    54u,    53u,
       51u,    50u,    48u,    47u,    45u,    44u,    42u,    41u,    40u,    39u,    37u,    36u,
       35u,    34u,    33u,    32u,    31u,    30u,    29u,    28u,    27u,    27u,    26u,    25u,
       24u,    23u,    23u,    22u,    21u,    21u,    20u,    19u,    19u,    18u,    18u,    17u,
       17u,    16u,    16u,    15u,    15u,    14u,    14u,    13u,    13u,    13u,    12u,    12u,
       11u,    11u,    11u,    10u,    10u,    10u,     9u,     9u,     9u,     9u,     8u,     8u,
        8u,     8u,     7u,     7u,     7u,     7u,     6u,     6u,     6u,     6u,     6u,     6u,
        5u,     5u,     5u,     5u,     5u,     5u,     4u,     4u,     4u,     4u,     4u,     4u,
        4u,     4u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,     3u,
        3u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,     2u,
        2u,     2u,     2u,     2u,     2u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,     1u,
        1u,     1u,     1u,     1u,     1u
};

static inline uint32_t sw_softmax_exp_q16(uint64_t idx)
{
    if (idx == 0u) {
        return 65536u;
    }
    if (idx >= 378u) {
        return 0u;
    }
    return (uint32_t)k_sw_softmax_exp_lut_tail[(size_t)(idx - 1u)];
}

/* Cumulative HAL telemetry counters & simulated scheduler CSR state */
static litenpu_hal_perf_t  g_sw_perf;
static int32_t             g_sw_sched_pending;
static uintptr_t           g_sw_sched_table_base;
static uint32_t            g_sw_sched_status;
static uint32_t            g_sw_cycles32;
static uint32_t            g_sw_cmdq_depth = 32u;
static uintptr_t           g_sw_dma_base   = 0u;
static uint64_t            g_sw_base_regs[LITENPU_MAX_ENGINES][8];
static uint32_t            g_sw_irq_status[LITENPU_MAX_ENGINES];
static uint32_t            g_sw_irq_enable[LITENPU_MAX_ENGINES];
static const litenpu_hw_tile_desc_t *g_sw_ring_base[LITENPU_MAX_ENGINES];
static uint8_t             g_sw_ring_order[LITENPU_MAX_ENGINES];
static uint32_t            g_sw_ring_wptr[LITENPU_MAX_ENGINES];
static uint32_t            g_sw_ring_rptr[LITENPU_MAX_ENGINES];
static uint32_t            g_sw_completed_seq[LITENPU_MAX_ENGINES];
static uint32_t            g_sw_ring_err_idx[LITENPU_MAX_ENGINES];
static int                 g_sw_ring_last_rc[LITENPU_MAX_ENGINES];

#define LITENPU_SW_SHADOW_SLOTS 32768u
typedef struct {
    uintptr_t              hwd_addr;
    litenpu_hw_tile_desc_t hwd_snap;
    litenpu_tile_desc_t    td;
} litenpu_sw_shadow_entry_t;

static litenpu_sw_shadow_entry_t g_sw_shadow_static[LITENPU_SW_SHADOW_SLOTS];
static uint32_t                  g_sw_shadow_wr = 0u;
static litenpu_hw_tile_desc_t g_sw_default_cmd_ring[LITENPU_CMD_RING_DEFAULT_CAP]
    __attribute__((aligned(64)));
static litenpu_hw_tile_desc_t g_sw_bake_pools[LITENPU_BAKED_CACHE_SLOTS * LITENPU_CMD_RING_DEFAULT_CAP]
    __attribute__((aligned(64)));

void litenpu_hal_get_desc_scratch(
    litenpu_hw_tile_desc_t **default_ring_out,
    uint32_t                *ring_cap_out,
    litenpu_hw_tile_desc_t **bake_pools_out,
    uint32_t                *bake_slot_cap_out)
{
    if (default_ring_out != NULL) {
        *default_ring_out = g_sw_default_cmd_ring;
    }
    if (ring_cap_out != NULL) {
        *ring_cap_out = LITENPU_CMD_RING_DEFAULT_CAP;
    }
    if (bake_pools_out != NULL) {
        *bake_pools_out = g_sw_bake_pools;
    }
    if (bake_slot_cap_out != NULL) {
        *bake_slot_cap_out = LITENPU_CMD_RING_DEFAULT_CAP;
    }
}

void litenpu_hal_sw_set_shadow_buffer(litenpu_tile_desc_t *buf, uint32_t capacity)
{
    (void)buf;
    (void)capacity;
    g_sw_shadow_wr = 0u;
}

void litenpu_hal_sw_set_cmdq_depth(uint32_t depth)
{
    g_sw_cmdq_depth = depth & 0xFFu;
}

void litenpu_hal_sw_set_dma_base(uintptr_t base)
{
    g_sw_dma_base = base;
}

static inline void sw_invalidate_engine_caches(uint8_t engine_id)
{
    if (engine_id < LITENPU_MAX_ENGINES) {
        g_sw_lut_valid[engine_id] = 0u;
        g_sw_epi_valid[engine_id] = 0u;
    }
}

void litenpu_hal_sw_set_base_reg(uint8_t engine_id, uint8_t space_id, uint64_t base_addr)
{
    if (engine_id < LITENPU_MAX_ENGINES && space_id < 8u) {
        g_sw_base_regs[engine_id][space_id] = base_addr;
        sw_invalidate_engine_caches(engine_id);
    }
}

uint64_t litenpu_hal_sw_get_base_reg(uint8_t engine_id, uint8_t space_id)
{
    if (engine_id < LITENPU_MAX_ENGINES && space_id < 8u) {
        return g_sw_base_regs[engine_id][space_id];
    }
    return 0ULL;
}

int litenpu_hal_set_base_reg(uint8_t engine_id, uint8_t space_id, uint64_t base_addr)
{
    if (engine_id >= LITENPU_MAX_ENGINES || space_id >= 7u) {
        return LITENPU_ERR_HAL_CFG;
    }
    g_sw_base_regs[engine_id][space_id] = base_addr;
    sw_invalidate_engine_caches(engine_id);
    return LITENPU_OK;
}

uint64_t litenpu_hal_get_base_reg(uint8_t engine_id, uint8_t space_id)
{
    return litenpu_hal_sw_get_base_reg(engine_id, space_id);
}

uint32_t litenpu_hal_read_irq_status(uint8_t engine_id)
{
    return (engine_id < LITENPU_MAX_ENGINES) ? g_sw_irq_status[engine_id] : 0u;
}

void litenpu_hal_clear_irq_status(uint8_t engine_id, uint32_t w1c_mask)
{
    if (engine_id < LITENPU_MAX_ENGINES) {
        g_sw_irq_status[engine_id] &= ~(w1c_mask & (LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT));
    }
}

void litenpu_hal_set_irq_enable(uint8_t engine_id, uint32_t enable_mask)
{
    if (engine_id < LITENPU_MAX_ENGINES) {
        g_sw_irq_enable[engine_id] = enable_mask & (LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
    }
}

int litenpu_hal_read_topology(litenpu_hw_topology_t *topo_out)
{
    if (topo_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    topo_out->mem_is_device_local = 0u;
    topo_out->phys_addr_bits      = (uint8_t)LITENPU_PHYS_ADDR_BITS;
    topo_out->cmdq_fifo_depth     = (uint8_t)(g_sw_cmdq_depth & 0xFFu);
    topo_out->max_ring_order      = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    topo_out->onchip_kb           = g_sw_caps.onchip_arena_bytes / 1024u;
    topo_out->vram_bytes          = 0ULL;
    return LITENPU_OK;
}

void litenpu_hal_sw_reset_default_caps(void)
{
    g_sw_caps.abi_version  = (uint8_t)LITENPU_ABI_VERSION;
    g_sw_caps.simd_k       = 8u;
    g_sw_caps.lanes_n      = 8u;
    g_sw_caps.dma_bytes    = 16u;
    g_sw_caps.tile_m       = 16u;
    g_sw_caps.tile_n       = 16u;
    g_sw_caps.tile_k       = 16u;
    g_sw_caps.num_engines  = 1u;
    g_sw_caps.dtype_mask         = (1u << LITENPU_DTYPE_INT8) | (1u << LITENPU_DTYPE_UINT8);
    g_sw_caps.feature_mask       = LITENPU_FEAT_CNN;
    g_sw_caps.onchip_arena_bytes = 0u;
    g_sw_cmdq_depth              = 32u;
    g_sw_dma_base                = 0u;
    litenpu_memset(g_sw_base_regs,     0, sizeof(g_sw_base_regs));
    litenpu_memset(g_sw_irq_status,    0, sizeof(g_sw_irq_status));
    litenpu_memset(g_sw_irq_enable,    0, sizeof(g_sw_irq_enable));
    litenpu_memset(g_sw_ring_base,     0, sizeof(g_sw_ring_base));
    litenpu_memset(g_sw_ring_order,    0, sizeof(g_sw_ring_order));
    litenpu_memset(g_sw_ring_wptr,     0, sizeof(g_sw_ring_wptr));
    litenpu_memset(g_sw_ring_rptr,     0, sizeof(g_sw_ring_rptr));
    litenpu_memset(g_sw_completed_seq, 0, sizeof(g_sw_completed_seq));
    litenpu_memset(g_sw_ring_err_idx,  0, sizeof(g_sw_ring_err_idx));
    litenpu_memset(g_sw_ring_last_rc,  0, sizeof(g_sw_ring_last_rc));
    litenpu_memset(g_sw_lut_valid,     0, sizeof(g_sw_lut_valid));
    litenpu_memset(g_sw_epi_valid,     0, sizeof(g_sw_epi_valid));
}

void litenpu_hal_sw_set_caps(const litenpu_hw_caps_t *caps)
{
    if (caps == NULL) {
        return;
    }
    g_sw_caps = *caps;
    if (g_sw_caps.num_engines == 0u) {
        g_sw_caps.num_engines = 1u;
    }
    if (g_sw_caps.onchip_arena_bytes > LITENPU_SW_MAX_ONCHIP_BYTES) {
        g_sw_caps.onchip_arena_bytes = LITENPU_SW_MAX_ONCHIP_BYTES;
    }
    litenpu_memset(g_sw_lut_valid, 0, sizeof(g_sw_lut_valid));
    litenpu_memset(g_sw_epi_valid, 0, sizeof(g_sw_epi_valid));
}

int litenpu_hal_read_caps(litenpu_hw_caps_t *caps)
{
    if (caps == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *caps = g_sw_caps;
    if (caps->num_engines == 0u) {
        caps->num_engines = 1u;
    }
    return LITENPU_OK;
}

static inline litenpu_channel_epilogue_t read_epi_record(const void *epi_base, uint32_t index)
{
    litenpu_channel_epilogue_t rec;
    const uint8_t *p = (const uint8_t *)epi_base + ((size_t)index * sizeof(litenpu_channel_epilogue_t));
    litenpu_memcpy(&rec, p, sizeof(rec));
    return rec;
}

static inline int is_valid_8bit_dtype(uint8_t dt, uint32_t dtype_mask)
{
    if (dt != (uint8_t)LITENPU_DTYPE_INT8 && dt != (uint8_t)LITENPU_DTYPE_UINT8) {
        return 0;
    }
    return ((dtype_mask & (1u << dt)) != 0u) ? 1 : 0;
}

static void load_epi_if_needed(
    uint8_t                    engine_id,
    const litenpu_tile_desc_t *desc,
    uint32_t                   tn)
{
    uint8_t is_bmm_sc = (desc->op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN && desc->per_channel == 0u) ? 1u : 0u;
    uint8_t is_pw_epi = (desc->op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
                         desc->op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) ? 1u : 0u;
    if (desc->reuse_epi != 0u &&
        g_sw_epi_valid[engine_id] != 0u &&
        g_sw_epi_addr[engine_id] == desc->epi_base &&
        g_sw_epi_bmm_sc[engine_id] == is_bmm_sc &&
        g_sw_epi_pw_mode[engine_id] == is_pw_epi) {
        return;
    }
    uint32_t n_rec = is_bmm_sc ? 1u : (is_pw_epi ? (tn < 2u ? tn : 2u) : tn);
    for (uint32_t i = 0u; i < n_rec; ++i) {
        g_sw_epi_cache[engine_id][i] = read_epi_record(desc->epi_base, i);
    }
    g_sw_epi_addr[engine_id]    = desc->epi_base;
    g_sw_epi_bmm_sc[engine_id]  = is_bmm_sc;
    g_sw_epi_pw_mode[engine_id] = is_pw_epi;
    g_sw_epi_valid[engine_id]   = 1u;
}

static int load_lut_if_needed(
    uint8_t                    engine_id,
    const litenpu_tile_desc_t *desc,
    const void                *fallback_lut_ptr)
{
    uint8_t can_reuse = ((desc->reuse_lut != 0u) &&
                         (g_sw_lut_valid[engine_id] != 0u)) ? 1u : 0u;
    if (can_reuse != 0u) {
        return LITENPU_OK;
    }
    const void *src_lut = (desc->lut_base != NULL) ? desc->lut_base : fallback_lut_ptr;
    if (src_lut == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_memcpy(g_sw_lut[engine_id], src_lut, 256u);
    g_sw_lut_valid[engine_id] = 1u;
    return LITENPU_OK;
}

static inline int sw_resolve_data_ptr(const void *ptr, void **resolved_out)
{
    if (!litenpu_is_onchip_ptr(ptr)) {
        *resolved_out = (void *)ptr;
        return LITENPU_OK;
    }
    uint32_t sc_off = litenpu_onchip_off_from_ptr(ptr);
    if (g_sw_caps.onchip_arena_bytes == 0u || sc_off >= g_sw_caps.onchip_arena_bytes) {
        return LITENPU_ERR_HAL_DMA;
    }
    *resolved_out = (void *)&g_sw_onchip_mem[sc_off];
    return LITENPU_OK;
}

int litenpu_hal_run_tile(
    uint8_t engine_id,
    const litenpu_tile_desc_t *raw_desc,
    uint32_t *cycles_out,
    uint32_t *stall_cycles_out)
{
    if (raw_desc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_tile_desc_t desc_local = *raw_desc;
    void               *tmp_ptr    = NULL;
    if (sw_resolve_data_ptr(desc_local.in_base, &tmp_ptr) != LITENPU_OK) {
        return LITENPU_ERR_HAL_DMA;
    }
    desc_local.in_base = (const int8_t *)tmp_ptr;
    if (sw_resolve_data_ptr(desc_local.in2_base, &tmp_ptr) != LITENPU_OK) {
        return LITENPU_ERR_HAL_DMA;
    }
    desc_local.in2_base = (const void *)tmp_ptr;
    if (sw_resolve_data_ptr(desc_local.out_base, &tmp_ptr) != LITENPU_OK) {
        return LITENPU_ERR_HAL_DMA;
    }
    desc_local.out_base = (int8_t *)tmp_ptr;
    const litenpu_tile_desc_t *desc = &desc_local;

    uint8_t num_eng = (g_sw_caps.num_engines == 0u) ? 1u : g_sw_caps.num_engines;
    if (engine_id >= num_eng || engine_id >= LITENPU_MAX_ENGINES) {
        return LITENPU_ERR_HAL_CFG;
    }

    uint32_t tm        = g_sw_caps.tile_m;
    uint32_t tn        = g_sw_caps.tile_n;
    uint32_t tk        = (g_sw_caps.tile_k == 0u) ? tm : g_sw_caps.tile_k;
    uint32_t simd_k    = g_sw_caps.simd_k;
    uint32_t lanes     = (g_sw_caps.lanes_n == 0u) ? 1u : g_sw_caps.lanes_n;
    uint32_t dma_bytes = (g_sw_caps.dma_bytes == 0u) ? 16u : g_sw_caps.dma_bytes;

    if (tm == 0u || tn == 0u || tk == 0u || simd_k == 0u ||
        tm > LITENPU_MAX_TILE_DIM || tn > LITENPU_MAX_TILE_DIM) {
        return LITENPU_ERR_HAL_CFG;
    }

    uint32_t eff_m           = (desc->m_valid == 0u) ? tm : (uint32_t)desc->m_valid;
    int      has_pointwise   = ((g_sw_caps.feature_mask & LITENPU_FEAT_POINTWISE)   != 0u) ? 1 : 0;
    int      has_spatial2d   = ((g_sw_caps.feature_mask & LITENPU_FEAT_SPATIAL2D)   != 0u) ? 1 : 0;
    int      has_transformer = ((g_sw_caps.feature_mask & LITENPU_FEAT_TRANSFORMER) != 0u) ? 1 : 0;
    int      has_lowbit      = ((g_sw_caps.feature_mask & LITENPU_FEAT_LOWBIT)      != 0u) ? 1 : 0;
    uint8_t  op_mode         = desc->op_mode;
    uint8_t  out_dt_eff      = (desc->out_dtype == 0u) ? (uint8_t)LITENPU_DTYPE_INT8 : desc->out_dtype;
    int      w_is_4b         = (desc->w_dtype == (uint8_t)LITENPU_DTYPE_INT4 ||
                                desc->w_dtype == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
    int      is_sp_red       = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV ||
                                op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL ||
                                op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL) ? 1 : 0;
    int      is_trans        = (op_mode == (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D) ? 1 : 0;
    int      is_bmm          = (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN)      ? 1 : 0;
    int      is_norm         = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM ||
                                op_mode == (uint8_t)LITENPU_HW_OP_RMSNORM   ||
                                op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) ? 1 : 0;

    if (desc->spatial_im2col != 0u && (!has_spatial2d || op_mode != (uint8_t)LITENPU_HW_OP_GEMM)) {
        return LITENPU_ERR_HAL_CFG;
    }
    if (is_sp_red && !has_spatial2d) {
        return LITENPU_ERR_HAL_CFG;
    }
    if ((is_trans || is_bmm || is_norm) && !has_transformer) {
        return LITENPU_ERR_HAL_CFG;
    }

    if (!has_pointwise) {
        int is_allowed_no_pw = (op_mode == (uint8_t)LITENPU_HW_OP_GEMM ||
                                is_sp_red || is_trans || is_bmm || is_norm) ? 1 : 0;
        if (!is_allowed_no_pw ||
            desc->in_dtype  != (uint8_t)LITENPU_DTYPE_INT8 ||
            out_dt_eff      != (uint8_t)LITENPU_DTYPE_INT8 ||
            desc->fused_lut != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
            int w_ok = (desc->w_dtype == (uint8_t)LITENPU_DTYPE_INT8) || (has_lowbit && w_is_4b);
            if (!w_ok) {
                return LITENPU_ERR_HAL_CFG;
            }
            if (!(has_lowbit && w_is_4b) && (desc->asym_w_zp != 0u || desc->modifier_flag != 0u)) {
                return LITENPU_ERR_HAL_CFG;
            }
        } else if ((is_sp_red || is_bmm) && desc->w_dtype != (uint8_t)LITENPU_DTYPE_INT8) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (is_sp_red && (desc->asym_w_zp != 0u || desc->modifier_flag != 0u)) {
            return LITENPU_ERR_HAL_CFG;
        }
    }

    uint32_t sim_cycles = 1u;

    /* 1. GEMM / Conv Tile Reduction Mode (Direct or On-the-Fly `spatial_im2col`, W8A8 & W4A8) */
    if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
        if (desc->in_base == NULL || desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (eff_m > tm) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->k_len == 0u || desc->k_len < tk ||
            (desc->k_len % tk) != 0u || (desc->k_len % simd_k) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }

        int      double_k       = litenpu_w4_is_double_k(tk, simd_k, lanes, dma_bytes);
        int      lowbit_geom_ok = (double_k || ((lanes * simd_k) >= (2u * dma_bytes))) && ((tk % 2u) == 0u);
        int      grp_quant      = (desc->modifier_flag != 0u) ? 1 : 0;
        uint32_t grp_kt_sh      = LITENPU_WINDOW_GET_GRP_KT_SHIFT(desc->window_cfg);

        if (w_is_4b) {
            if (!has_lowbit || !lowbit_geom_ok ||
                ((g_sw_caps.dtype_mask & (1u << desc->w_dtype)) == 0u)) {
                return LITENPU_ERR_HAL_CFG;
            }
            if (grp_quant && grp_kt_sh > 4u) {
                return LITENPU_ERR_HAL_CFG;
            }
        } else {
            if (!is_valid_8bit_dtype(desc->w_dtype, g_sw_caps.dtype_mask) || grp_quant) {
                return LITENPU_ERR_HAL_CFG;
            }
        }

        uint32_t sp_in_h = (desc->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t sp_in_w = desc->spatial_cfg & 0xFFFFu;
        uint32_t win_hi4 = (uint32_t)(((desc->win_hi4 != 0u) ? desc->win_hi4 : g_sw_win_hi4[engine_id]) & 0x0Fu);
        uint32_t sp_kh   = ((desc->window_cfg >> 28) & 0x0Fu) | (((win_hi4 >> 3) & 1u) << 4);
        uint32_t sp_kw   = ((desc->window_cfg >> 24) & 0x0Fu) | (((win_hi4 >> 2) & 1u) << 4);
        uint32_t sh_5    = ((desc->window_cfg >> 20) & 0x0Fu) | (((win_hi4 >> 1) & 1u) << 4);
        uint32_t sw_5    = ((desc->window_cfg >> 16) & 0x0Fu) | ((win_hi4 & 1u) << 4);
        uint32_t sp_sh   = (sh_5 != 0u) ? sh_5 : 1u;
        uint32_t sp_sw   = (sw_5 != 0u) ? sw_5 : 1u;
        uint32_t sp_dh   = ((desc->window_cfg >> 12) & 0x0Fu) ? ((desc->window_cfg >> 12) & 0x0Fu) : 1u;
        uint32_t sp_dw   = ((desc->window_cfg >>  8) & 0x0Fu) ? ((desc->window_cfg >>  8) & 0x0Fu) : 1u;
        uint32_t sp_aux  = desc->window_cfg & 0xFFu;
        uint32_t out_w   = (desc->tile_coord >> 16) & 0xFFFFu;
        uint32_t oh0     = desc->tile_coord & 0xFFFFu;
        uint32_t ow0     = (desc->in2_raw_u32 >> 16) & 0xFFFFu;
        uint32_t c_blks  = desc->in2_raw_u32 & 0xFFFFu;
        int32_t  pad_t   = (int32_t)((desc->pad_zp_cfg >> 24) & 0xFFu);
        int32_t  pad_l   = (int32_t)((desc->pad_zp_cfg >> 16) & 0xFFu);
        uint8_t  in_zp_b = (uint8_t)(desc->pad_zp_cfg & 0xFFu);

        if (desc->spatial_im2col != 0u) {
            if (sp_in_h == 0u || sp_in_w == 0u || sp_kh == 0u || sp_kw == 0u ||
                out_w == 0u || ow0 >= out_w ||
                (desc->in_row_stride % dma_bytes) != 0u || desc->in_row_stride < tk ||
                c_blks == 0u || (c_blks * tk) > desc->in_row_stride ||
                desc->k_len != (sp_kh * sp_kw * c_blks * tk) ||
                (sp_aux & LITENPU_SPATIAL_AUX_GLOBAL_POOL) != 0u) {
                return LITENPU_ERR_HAL_CFG;
            }
        }

        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u) {
            int lrc = load_lut_if_needed(engine_id, desc, NULL);
            if (lrc != LITENPU_OK) {
                return lrc;
            }
        }

        int in_is_u8  = (desc->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u8   = (desc->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u4   = (desc->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT4) ? 1 : 0;
        int out_is_u8 = (out_dt_eff     == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;

        if (desc->accum_init != 0u) {
            for (uint32_t m = 0; m < eff_m; ++m) {
                g_sw_row_sum_x[engine_id][m] = 0;
                for (uint32_t nl = 0; nl < tn; ++nl) {
                    g_sw_acc[engine_id][m][nl] = 0;
                }
            }
        }

        uint32_t k_steps   = desc->k_len / simd_k;
        uint32_t ks_per_tk = tk / simd_k;

        if (w_is_4b) {
            uint32_t num_ktiles    = desc->k_len / tk;
            uint32_t kt_per_grp    = 1u << grp_kt_sh;
            uint32_t grp_hdr_bytes = (((2u * tn) + dma_bytes - 1u) / dma_bytes) * dma_bytes;
            uint32_t w4_kt_bytes   = (tn * tk) / 2u;
            uint32_t cur_gmult[LITENPU_MAX_TILE_DIM];
            int32_t  cur_gwzp[LITENPU_MAX_TILE_DIM];
            litenpu_memset(cur_gmult, 0, sizeof(cur_gmult));
            litenpu_memset(cur_gwzp,  0, sizeof(cur_gwzp));

            const uint8_t *w_cursor = (const uint8_t *)desc->weight_base;
            for (uint32_t kt = 0u; kt < num_ktiles; ++kt) {
                if (grp_quant && ((kt % kt_per_grp) == 0u)) {
                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        litenpu_decode_group_param_u16(
                            w_cursor + ((size_t)nl * 2u),
                            &cur_gmult[nl],
                            &cur_gwzp[nl]
                        );
                    }
                    w_cursor += grp_hdr_bytes;
                }
                const uint8_t *ktile_w = w_cursor;
                w_cursor += w4_kt_bytes;

                uint32_t cur_oh = oh0;
                uint32_t cur_ow = ow0;
                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int8_t  act_s8[LITENPU_MAX_TILE_DIM];
                    int32_t tile_rsum = 0;

                    if (desc->spatial_im2col != 0u) {
                        uint32_t tap_idx   = kt / c_blks;
                        uint32_t c_blk_idx = kt % c_blks;
                        uint32_t kh_i      = tap_idx / sp_kw;
                        uint32_t kw_i      = tap_idx % sp_kw;
                        int32_t  ih        = (int32_t)(cur_oh * sp_sh + kh_i * sp_dh) - pad_t;
                        int32_t  iw        = (int32_t)(cur_ow * sp_sw + kw_i * sp_dw) - pad_l;

                        if (ih < 0 || ih >= (int32_t)sp_in_h || iw < 0 || iw >= (int32_t)sp_in_w) {
                            uint8_t zb = in_is_u8 ? (uint8_t)(in_zp_b ^ 0x80u) : in_zp_b;
                            for (uint32_t kl = 0u; kl < tk; ++kl) {
                                act_s8[kl] = (int8_t)zb;
                                tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                            }
                        } else {
                            const uint8_t *pix = (const uint8_t *)desc->in_base +
                                ((((size_t)(uint32_t)ih * sp_in_w) + (size_t)(uint32_t)iw) * desc->in_row_stride) +
                                ((size_t)c_blk_idx * tk);
                            for (uint32_t kl = 0u; kl < tk; ++kl) {
                                uint8_t ab = in_is_u8 ? (uint8_t)(pix[kl] ^ 0x80u) : pix[kl];
                                act_s8[kl] = (int8_t)ab;
                                tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                            }
                        }

                        if ((cur_ow + 1u) >= out_w) {
                            cur_oh += 1u;
                            cur_ow  = 0u;
                        } else {
                            cur_ow += 1u;
                        }
                    } else {
                        size_t kt_off = (desc->tile_blocked_in != 0u)
                            ? ((size_t)kt * tm * tk)
                            : ((size_t)kt * tk);
                        const uint8_t *act_ptr = (const uint8_t *)desc->in_base +
                            ((size_t)m * desc->in_row_stride) + kt_off;
                        for (uint32_t kl = 0u; kl < tk; ++kl) {
                            uint8_t ab = in_is_u8 ? (uint8_t)(act_ptr[kl] ^ 0x80u) : act_ptr[kl];
                            act_s8[kl] = (int8_t)ab;
                            tile_rsum  = (int32_t)((uint32_t)tile_rsum + (uint32_t)(int32_t)act_s8[kl]);
                        }
                    }

                    g_sw_row_sum_x[engine_id][m] = (int32_t)(
                        (uint32_t)g_sw_row_sum_x[engine_id][m] + (uint32_t)tile_rsum
                    );

                    for (uint32_t nl = 0u; nl < tn; ++nl) {
                        int32_t wzp_g = grp_quant ? cur_gwzp[nl] : 0;
                        int32_t dot   = 0;
                        for (uint32_t kl = 0u; kl < tk; ++kl) {
                            int32_t w_s4 = litenpu_read_packed_w4_elem(
                                ktile_w, tn, tk, simd_k, lanes, double_k, w_is_u4, nl, kl
                            );
                            dot += (int32_t)act_s8[kl] * (w_s4 - wzp_g);
                        }
                        int32_t contrib = grp_quant ? (dot * (int32_t)cur_gmult[nl]) : dot;
                        g_sw_acc[engine_id][m][nl] = (int32_t)(
                            (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)contrib
                        );
                    }
                }
            }
        } else {
            for (uint32_t ks = 0; ks < k_steps; ++ks) {
                uint32_t kt      = ks / ks_per_tk;
                uint32_t sub_ks  = ks % ks_per_tk;
                uint32_t cur_oh  = oh0;
                uint32_t cur_ow  = ow0;

                for (uint32_t m = 0; m < eff_m; ++m) {
                    int8_t  act_s8[LITENPU_MAX_TILE_DIM];
                    int32_t step_sum = 0;

                    if (desc->spatial_im2col != 0u) {
                        uint32_t tap_idx   = kt / c_blks;
                        uint32_t c_blk_idx = kt % c_blks;
                        uint32_t kh_i      = tap_idx / sp_kw;
                        uint32_t kw_i      = tap_idx % sp_kw;
                        int32_t  ih        = (int32_t)(cur_oh * sp_sh + kh_i * sp_dh) - pad_t;
                        int32_t  iw        = (int32_t)(cur_ow * sp_sw + kw_i * sp_dw) - pad_l;

                        if (ih < 0 || ih >= (int32_t)sp_in_h || iw < 0 || iw >= (int32_t)sp_in_w) {
                            uint8_t zb = in_is_u8 ? (uint8_t)(in_zp_b ^ 0x80u) : in_zp_b;
                            for (uint32_t s = 0; s < simd_k; ++s) {
                                act_s8[s] = (int8_t)zb;
                                step_sum  = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                            }
                        } else {
                            const uint8_t *pix = (const uint8_t *)desc->in_base +
                                ((((size_t)(uint32_t)ih * sp_in_w) + (size_t)(uint32_t)iw) * desc->in_row_stride) +
                                ((size_t)c_blk_idx * tk) + ((size_t)sub_ks * simd_k);
                            for (uint32_t s = 0; s < simd_k; ++s) {
                                uint8_t ab = in_is_u8 ? (uint8_t)(pix[s] ^ 0x80u) : pix[s];
                                act_s8[s]  = (int8_t)ab;
                                step_sum   = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                            }
                        }

                        if ((cur_ow + 1u) >= out_w) {
                            cur_oh += 1u;
                            cur_ow  = 0u;
                        } else {
                            cur_ow += 1u;
                        }
                    } else {
                        size_t ks_off = (desc->tile_blocked_in != 0u)
                            ? (((size_t)kt * tm * tk) + ((size_t)sub_ks * simd_k))
                            : ((size_t)ks * simd_k);
                        const uint8_t *act_ptr = (const uint8_t *)desc->in_base +
                            ((size_t)m * desc->in_row_stride) + ks_off;
                        for (uint32_t s = 0; s < simd_k; ++s) {
                            uint8_t ab = in_is_u8 ? (uint8_t)(act_ptr[s] ^ 0x80u) : act_ptr[s];
                            act_s8[s] = (int8_t)ab;
                            step_sum = (int32_t)((uint32_t)step_sum + (uint32_t)(int32_t)act_s8[s]);
                        }
                    }

                    g_sw_row_sum_x[engine_id][m] = (int32_t)(
                        (uint32_t)g_sw_row_sum_x[engine_id][m] + (uint32_t)step_sum
                    );

                    for (uint32_t nl = 0; nl < tn; ++nl) {
                        const uint8_t *w_ptr = (const uint8_t *)desc->weight_base +
                            ((((size_t)ks * tn) + (size_t)nl) * simd_k);
                        int32_t dot = 0;
                        for (uint32_t s = 0; s < simd_k; ++s) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(w_ptr[s] ^ 0x80u) : w_ptr[s];
                            dot += (int32_t)act_s8[s] * (int32_t)(int8_t)wb;
                        }
                        g_sw_acc[engine_id][m][nl] = (int32_t)(
                            (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)dot
                        );
                    }
                }
            }
        }

        if (desc->accum_out != 0u) {
            load_epi_if_needed(engine_id, desc, tn);
            litenpu_channel_epilogue_t broadcast_epi = g_sw_epi_cache[engine_id][0];

            int8_t  zp_s8   = (int8_t)(out_is_u8 ? ((uint8_t)desc->out_zp    ^ 0x80u) : (uint8_t)desc->out_zp);
            int16_t cmin_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_min ^ 0x80u) : (uint8_t)desc->clamp_min);
            int16_t cmax_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_max ^ 0x80u) : (uint8_t)desc->clamp_max);

            for (uint32_t nl = 0; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = (desc->per_channel != 0u)
                    ? g_sw_epi_cache[engine_id][nl]
                    : broadcast_epi;

                for (uint32_t m = 0; m < eff_m; ++m) {
                    int32_t acc_val = g_sw_acc[engine_id][m][nl];
                    if (desc->asym_w_zp != 0u && !grp_quant) {
                        int32_t corr = (int32_t)epi.w_zp * g_sw_row_sum_x[engine_id][m];
                        acc_val = (int32_t)((uint32_t)acc_val - (uint32_t)corr);
                    }
                    int8_t q_s8 = litenpu_requantize_scalar(
                        acc_val,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        zp_s8,
                        cmin_s,
                        cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (desc->fused_lut != 0u) ? g_sw_lut[engine_id][pre_b] : pre_b;
                    uint8_t *out_row = (uint8_t *)desc->out_base + ((size_t)m * desc->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = (w_is_4b && double_k)
            ? ((k_steps / 2u) * eff_m * n_groups)
            : (k_steps * eff_m * n_groups);
    }
    /* 1b. Spatial2D Window Reduction (`DW_CONV`, `MAXPOOL`, `AVGPOOL` / `GLOBAL_AVGPOOL`) */
    else if (is_sp_red) {
        if (desc->in_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV && desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (eff_m > tm || desc->modifier_flag != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(desc->w_dtype,  g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }

        uint32_t in_h   = (desc->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t in_w   = desc->spatial_cfg & 0xFFFFu;
        uint32_t aux    = desc->window_cfg & 0xFFu;
        int      is_glb = ((aux & LITENPU_SPATIAL_AUX_GLOBAL_POOL) != 0u) ? 1 : 0;
        int      excl_p = ((aux & LITENPU_SPATIAL_AUX_EXCLUDE_PAD) != 0u) ? 1 : 0;
        int      bypass = ((aux & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u) ? 1 : 0;

        uint32_t win_hi4 = (uint32_t)(((desc->win_hi4 != 0u) ? desc->win_hi4 : g_sw_win_hi4[engine_id]) & 0x0Fu);
        uint32_t kh_5    = ((desc->window_cfg >> 28) & 0x0Fu) | (((win_hi4 >> 3) & 1u) << 4);
        uint32_t kw_5    = ((desc->window_cfg >> 24) & 0x0Fu) | (((win_hi4 >> 2) & 1u) << 4);
        uint32_t sh_5    = ((desc->window_cfg >> 20) & 0x0Fu) | (((win_hi4 >> 1) & 1u) << 4);
        uint32_t sw_5    = ((desc->window_cfg >> 16) & 0x0Fu) | ((win_hi4 & 1u) << 4);
        uint32_t kh = is_glb ? in_h : kh_5;
        uint32_t kw = is_glb ? in_w : kw_5;
        uint32_t sh = is_glb ? 1u : ((sh_5 != 0u) ? sh_5 : 1u);
        uint32_t sw = is_glb ? 1u : ((sw_5 != 0u) ? sw_5 : 1u);
        uint32_t dh = is_glb ? 1u : (((desc->window_cfg >> 12) & 0x0Fu) ? ((desc->window_cfg >> 12) & 0x0Fu) : 1u);
        uint32_t dw = is_glb ? 1u : (((desc->window_cfg >>  8) & 0x0Fu) ? ((desc->window_cfg >>  8) & 0x0Fu) : 1u);
        int32_t  pad_t = is_glb ? 0 : (int32_t)((desc->pad_zp_cfg >> 24) & 0xFFu);
        int32_t  pad_l = is_glb ? 0 : (int32_t)((desc->pad_zp_cfg >> 16) & 0xFFu);
        uint8_t  in_zp_b = (uint8_t)(desc->pad_zp_cfg & 0xFFu);

        uint32_t out_w = (desc->tile_coord >> 16) & 0xFFFFu;
        uint32_t oh0   = desc->tile_coord & 0xFFFFu;
        uint32_t ow0   = (desc->in2_raw_u32 >> 16) & 0xFFFFu;

        if (in_h == 0u || in_w == 0u || kh == 0u || kw == 0u ||
            out_w == 0u || ow0 >= out_w ||
            (desc->in_row_stride % dma_bytes) != 0u || desc->in_row_stride < tn ||
            (bypass && op_mode != (uint8_t)LITENPU_HW_OP_MAXPOOL) ||
            (excl_p && op_mode != (uint8_t)LITENPU_HW_OP_AVGPOOL)) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->accum_out != 0u && (desc->out_base == NULL || (!bypass && desc->epi_base == NULL))) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u) {
            int lrc = load_lut_if_needed(engine_id, desc, NULL);
            if (lrc != LITENPU_OK) {
                return lrc;
            }
        }

        int in_is_u8  = (desc->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int w_is_u8   = (desc->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int out_is_u8 = (out_dt_eff     == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int32_t in_zp_val = in_is_u8 ? (int32_t)in_zp_b : (int32_t)(int8_t)in_zp_b;

        int8_t dw_wzp[LITENPU_MAX_TILE_DIM];
        litenpu_memset(dw_wzp, 0, sizeof(dw_wzp));
        if (desc->accum_out != 0u && !bypass && desc->epi_base != NULL) {
            load_epi_if_needed(engine_id, desc, tn);
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV && desc->asym_w_zp != 0u && desc->epi_base != NULL) {
            if (desc->accum_out != 0u && !bypass) {
                litenpu_channel_epilogue_t b_rec = g_sw_epi_cache[engine_id][0];
                for (uint32_t nl = 0; nl < tn; ++nl) {
                    litenpu_channel_epilogue_t r = (desc->per_channel != 0u)
                        ? g_sw_epi_cache[engine_id][nl]
                        : b_rec;
                    dw_wzp[nl] = r.w_zp;
                }
            } else {
                litenpu_channel_epilogue_t b_rec = read_epi_record(desc->epi_base, 0u);
                for (uint32_t nl = 0; nl < tn; ++nl) {
                    litenpu_channel_epilogue_t r = (desc->per_channel != 0u)
                        ? read_epi_record(desc->epi_base, nl)
                        : b_rec;
                    dw_wzp[nl] = r.w_zp;
                }
            }
        }

        if (desc->accum_init != 0u || op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL) {
            for (uint32_t m = 0; m < eff_m; ++m) {
                for (uint32_t nl = 0; nl < tn; ++nl) {
                    g_sw_acc[engine_id][m][nl] = 0;
                }
            }
        }

        uint32_t valid_cnt[LITENPU_MAX_TILE_DIM];
        litenpu_memset(valid_cnt, 0, sizeof(valid_cnt));

        uint32_t tap_idx = 0u;
        for (uint32_t kh_i = 0; kh_i < kh; ++kh_i) {
            for (uint32_t kw_i = 0; kw_i < kw; ++kw_i, ++tap_idx) {
                const uint8_t *w_tap = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV)
                    ? ((const uint8_t *)desc->weight_base + ((size_t)tap_idx * tn))
                    : NULL;
                uint32_t cur_oh = oh0;
                uint32_t cur_ow = ow0;

                for (uint32_t m = 0; m < eff_m; ++m) {
                    int32_t ih  = (int32_t)(cur_oh * sh + kh_i * dh) - pad_t;
                    int32_t iw  = (int32_t)(cur_ow * sw + kw_i * dw) - pad_l;
                    int     inb = (ih >= 0 && ih < (int32_t)in_h && iw >= 0 && iw < (int32_t)in_w) ? 1 : 0;
                    if (inb) {
                        valid_cnt[m] += 1u;
                    }
                    const uint8_t *pix = inb
                        ? ((const uint8_t *)desc->in_base +
                           ((((size_t)(uint32_t)ih * in_w) + (size_t)(uint32_t)iw) * desc->in_row_stride))
                        : NULL;

                    for (uint32_t nl = 0; nl < tn; ++nl) {
                        uint8_t oob_b = (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL)
                            ? (in_is_u8 ? 0x00u : 0x80u)
                            : in_zp_b;
                        uint8_t raw_b = inb ? pix[nl] : oob_b;
                        uint8_t s8_b  = in_is_u8 ? (uint8_t)(raw_b ^ 0x80u) : raw_b;
                        int32_t x_s8  = (int32_t)(int8_t)s8_b;
                        int32_t x_dec = in_is_u8 ? (int32_t)raw_b : x_s8;

                        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(w_tap[nl] ^ 0x80u) : w_tap[nl];
                            int32_t wd = (int32_t)(int8_t)wb - (int32_t)dw_wzp[nl];
                            int32_t pr = x_s8 * wd;
                            g_sw_acc[engine_id][m][nl] = (int32_t)(
                                (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)pr
                            );
                        } else if (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL) {
                            if (tap_idx == 0u || x_dec > g_sw_acc[engine_id][m][nl]) {
                                g_sw_acc[engine_id][m][nl] = x_dec;
                            }
                        } else {
                            if (!excl_p || inb) {
                                g_sw_acc[engine_id][m][nl] = (int32_t)(
                                    (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)x_dec
                                );
                            }
                        }
                    }

                    if ((cur_ow + 1u) >= out_w) {
                        cur_oh += 1u;
                        cur_ow  = 0u;
                    } else {
                        cur_ow += 1u;
                    }
                }
            }
        }

        if (op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL && excl_p) {
            int32_t denom = (int32_t)(kh * kw);
            for (uint32_t m = 0; m < eff_m; ++m) {
                int32_t eff_den = (valid_cnt[m] > 0u) ? (int32_t)valid_cnt[m] : 1;
                if (eff_den == denom) {
                    continue;
                }
                for (uint32_t nl = 0; nl < tn; ++nl) {
                    int32_t s_val      = g_sw_acc[engine_id][m][nl];
                    int32_t diff       = s_val - (eff_den * in_zp_val);
                    int64_t num_scaled = (int64_t)diff * (int64_t)denom;
                    int32_t adj_diff   = (num_scaled >= 0)
                        ? (int32_t)((num_scaled + (eff_den / 2)) / eff_den)
                        : (int32_t)-(((-num_scaled) + (eff_den / 2)) / eff_den);
                    g_sw_acc[engine_id][m][nl] = adj_diff + (denom * in_zp_val);
                }
            }
        }

        if (desc->accum_out != 0u) {
            int8_t  zp_s8  = (int8_t)(out_is_u8 ? ((uint8_t)desc->out_zp    ^ 0x80u) : (uint8_t)desc->out_zp);
            int16_t cmin_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_min ^ 0x80u) : (uint8_t)desc->clamp_min);
            int16_t cmax_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_max ^ 0x80u) : (uint8_t)desc->clamp_max);

            litenpu_channel_epilogue_t broadcast_epi = { 0, 0, 0u, 0, { 0u, 0u } };
            if (!bypass) {
                load_epi_if_needed(engine_id, desc, tn);
                broadcast_epi = g_sw_epi_cache[engine_id][0];
            }

            for (uint32_t nl = 0; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = broadcast_epi;
                if (bypass) {
                    epi.effective_bias = -(int32_t)zp_s8;
                    epi.mult           = 1;
                    epi.rshift         = 0u;
                } else if (desc->per_channel != 0u) {
                    epi = g_sw_epi_cache[engine_id][nl];
                }

                for (uint32_t m = 0; m < eff_m; ++m) {
                    int32_t acc_in = g_sw_acc[engine_id][m][nl];
                    if (bypass && out_is_u8) {
                        acc_in -= 128;
                    }
                    int8_t q_s8 = litenpu_requantize_scalar(
                        acc_in,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        zp_s8,
                        cmin_s,
                        cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b = (desc->fused_lut != 0u) ? g_sw_lut[engine_id][pre_b] : pre_b;
                    uint8_t *out_row = (uint8_t *)desc->out_base + ((size_t)m * desc->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = kh * kw * eff_m * n_groups;
    }
    /* 2. Streaming Pointwise ELEMWISE_ADD / ELEMWISE_MUL */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
             op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) {
        if (desc->in_base == NULL || desc->in2_base == NULL ||
            desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        uint32_t sp_low  = desc->spatial_cfg & 0xFFFFu;
        uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
        if (sp_low == 0u && eff_m > tm) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (pw_rows == 0u || desc->k_len == 0u || (desc->k_len % dma_bytes) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(desc->w_dtype,  g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->fused_lut != 0u) {
            const void *fallback_lut = (const uint8_t *)desc->epi_base + 64u;
            int lrc = load_lut_if_needed(engine_id, desc, fallback_lut);
            if (lrc != LITENPU_OK) {
                return lrc;
            }
        }

        int in1_is_u8 = (desc->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int in2_is_u8 = (desc->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int out_is_u8 = (out_dt_eff     == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int bcast_in2 = (desc->modifier_flag != 0u) ? 1 : 0;

        int8_t  zp_s8  = (int8_t)(out_is_u8 ? ((uint8_t)desc->out_zp    ^ 0x80u) : (uint8_t)desc->out_zp);
        int16_t cmin_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_min ^ 0x80u) : (uint8_t)desc->clamp_min);
        int16_t cmax_s = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_max ^ 0x80u) : (uint8_t)desc->clamp_max);

        load_epi_if_needed(engine_id, desc, tn);
        litenpu_channel_epilogue_t rec0 = g_sw_epi_cache[engine_id][0];

        if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD) {
            litenpu_channel_epilogue_t rec1 = g_sw_epi_cache[engine_id][(tn < 2u) ? 0u : 1u];
            uint8_t r0 = (rec0.rshift > 62u) ? 0u : rec0.rshift;
            uint8_t r1 = (rec1.rshift > 62u) ? 0u : rec1.rshift;

            for (uint32_t r = 0; r < pw_rows; ++r) {
                const uint8_t *s1 = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
                const uint8_t *s2 = (const uint8_t *)desc->in2_base +
                    (bcast_in2 ? 0u : ((size_t)r * desc->in2_stride));
                uint8_t *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);

                for (uint32_t c = 0; c < desc->k_len; ++c) {
                    int8_t a1 = (int8_t)(in1_is_u8 ? (uint8_t)(s1[c] ^ 0x80u) : s1[c]);
                    int8_t a2 = (int8_t)(in2_is_u8 ? (uint8_t)(s2[c] ^ 0x80u) : s2[c]);
                    int64_t d1 = (int64_t)a1 + (int64_t)rec0.effective_bias;
                    int64_t d2 = (int64_t)a2 + (int64_t)rec1.effective_bias;
                    int64_t p1 = (rec0.rshift > 62u) ? 0 : (d1 * (int64_t)rec0.mult);
                    int64_t p2 = (rec1.rshift > 62u) ? 0 : (d2 * (int64_t)rec1.mult);
                    int64_t sh1 = (r0 > 0u) ? ((p1 + ((int64_t)1 << (r0 - 1u))) >> r0) : p1;
                    int64_t sh2 = (r1 > 0u) ? ((p2 + ((int64_t)1 << (r1 - 1u))) >> r1) : p2;
                    int64_t y_s = sh1 + sh2 + (int64_t)zp_s8;
                    if (y_s < (int64_t)cmin_s) {
                        y_s = (int64_t)cmin_s;
                    }
                    if (y_s > (int64_t)cmax_s) {
                        y_s = (int64_t)cmax_s;
                    }
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)(int8_t)y_s ^ 0x80u) : (uint8_t)(int8_t)y_s;
                    dst[c] = (desc->fused_lut != 0u) ? g_sw_lut[engine_id][pre_b] : pre_b;
                }
            }
            sim_cycles = (pw_rows * desc->k_len * 2u) / lanes;
        } else {
            uint8_t zp1_raw = (uint8_t)(desc->pad_zp_cfg & 0xFFu);
            uint8_t zp2_raw = (uint8_t)((desc->pad_zp_cfg >> 8) & 0xFFu);
            int32_t zp1_s   = (int32_t)(int8_t)(in1_is_u8 ? (uint8_t)(zp1_raw ^ 0x80u) : zp1_raw);
            int32_t zp2_s   = (int32_t)(int8_t)(in2_is_u8 ? (uint8_t)(zp2_raw ^ 0x80u) : zp2_raw);

            for (uint32_t r = 0; r < pw_rows; ++r) {
                const uint8_t *s1 = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
                const uint8_t *s2 = (const uint8_t *)desc->in2_base +
                    (bcast_in2 ? 0u : ((size_t)r * desc->in2_stride));
                uint8_t *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);

                for (uint32_t c = 0; c < desc->k_len; ++c) {
                    int32_t a1 = (int32_t)(int8_t)(in1_is_u8 ? (uint8_t)(s1[c] ^ 0x80u) : s1[c]);
                    int32_t a2 = (int32_t)(int8_t)(in2_is_u8 ? (uint8_t)(s2[c] ^ 0x80u) : s2[c]);
                    int32_t prod = (a1 - zp1_s) * (a2 - zp2_s);
                    int8_t q_s8 = litenpu_requantize_scalar(
                        prod,
                        rec0.effective_bias,
                        rec0.mult,
                        rec0.rshift,
                        zp_s8,
                        cmin_s,
                        cmax_s
                    );
                    uint8_t pre_b = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    dst[c] = (desc->fused_lut != 0u) ? g_sw_lut[engine_id][pre_b] : pre_b;
                }
            }
            sim_cycles = (pw_rows * desc->k_len) / lanes;
        }
    }
    /* 3. Standalone 256B Programmable Lookup Table (`LUT_ACT`) */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        uint32_t sp_low  = desc->spatial_cfg & 0xFFFFu;
        uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
        if (sp_low == 0u && eff_m > tm) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (pw_rows == 0u || desc->k_len == 0u || (desc->k_len % dma_bytes) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        int lrc = load_lut_if_needed(engine_id, desc, desc->epi_base);
        if (lrc != LITENPU_OK) {
            return lrc;
        }

        for (uint32_t r = 0; r < pw_rows; ++r) {
            const uint8_t *src = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
            uint8_t       *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
            for (uint32_t c = 0; c < desc->k_len; ++c) {
                dst[c] = g_sw_lut[engine_id][src[c]];
            }
        }
        sim_cycles = (pw_rows * desc->k_len) / lanes;
    }
    /* 4. 2D Streaming DMA Operations (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`) */
    else if (op_mode == (uint8_t)LITENPU_HW_OP_DMA_2D_OP) {
        if (desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->k_len == 0u || (desc->k_len % dma_bytes) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint8_t submode = (uint8_t)(desc->window_cfg & 0xFFu);

        if (submode == (uint8_t)LITENPU_DMA_OP_COPY_2D) {
            if (desc->in_base == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            uint32_t sp_low  = desc->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return LITENPU_ERR_HAL_CFG;
            }
            for (uint32_t r = 0; r < pw_rows; ++r) {
                const uint8_t *src = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
                uint8_t       *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
                litenpu_memmove(dst, src, (size_t)desc->k_len);
            }
            sim_cycles = (pw_rows * desc->k_len) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_FILL_CONST) {
            uint32_t sp_low  = desc->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return LITENPU_ERR_HAL_CFG;
            }
            uint8_t fill_b = (uint8_t)(desc->pad_zp_cfg & 0xFFu);
            for (uint32_t r = 0; r < pw_rows; ++r) {
                uint8_t *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
                litenpu_memset(dst, (int)fill_b, (size_t)desc->k_len);
            }
            sim_cycles = (pw_rows * desc->k_len) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_RESIZE_NN) {
            if (desc->in_base == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            uint32_t rsz_h  = (desc->spatial_cfg >> 16) & 0xFFFFu;
            uint32_t rsz_w  = desc->spatial_cfg & 0xFFFFu;
            uint32_t rsz_sh = (desc->window_cfg >> 20) & 0x0Fu;
            uint32_t rsz_sw = (desc->window_cfg >> 16) & 0x0Fu;
            uint32_t max_px = ((tm * tk) > 1024u) ? (tm * tk) : 1024u;
            if (rsz_h == 0u || rsz_w == 0u || rsz_sh == 0u || rsz_sw == 0u ||
                desc->k_len > max_px) {
                return LITENPU_ERR_HAL_CFG;
            }
            uint32_t pix_bytes = desc->k_len;
            for (uint32_t ih = 0; ih < rsz_h; ++ih) {
                const uint8_t *src_row = (const uint8_t *)desc->in_base + ((size_t)ih * desc->in_row_stride);
                for (uint32_t rh = 0; rh < rsz_sh; ++rh) {
                    uint32_t out_y = ih * rsz_sh + rh;
                    uint8_t *dst_row = (uint8_t *)desc->out_base + ((size_t)out_y * desc->out_row_stride);
                    for (uint32_t iw = 0; iw < rsz_w; ++iw) {
                        const uint8_t *pix = src_row + ((size_t)iw * pix_bytes);
                        for (uint32_t rw = 0; rw < rsz_sw; ++rw) {
                            uint8_t *dst_pix = dst_row + ((size_t)(iw * rsz_sw + rw) * pix_bytes);
                            litenpu_memcpy(dst_pix, pix, (size_t)pix_bytes);
                        }
                    }
                }
            }
            sim_cycles = (rsz_h * rsz_sh * rsz_w * rsz_sw * pix_bytes) / dma_bytes;
        } else if (submode == (uint8_t)LITENPU_DMA_OP_GATHER_ROWS) {
            if (desc->in_base == NULL || desc->in2_base == NULL) {
                return LITENPU_ERR_NULL_PTR;
            }
            uint32_t sp_low  = desc->spatial_cfg & 0xFFFFu;
            uint32_t pw_rows = (sp_low == 0u) ? eff_m : sp_low;
            if ((sp_low == 0u && eff_m > tm) || pw_rows == 0u) {
                return LITENPU_ERR_HAL_CFG;
            }
            if ((desc->in_row_stride % dma_bytes) != 0u ||
                (pw_rows > 1u && (desc->out_row_stride % dma_bytes) != 0u)) {
                return LITENPU_ERR_HAL_CFG;
            }
            int      in_is_onchip = litenpu_is_onchip_ptr(raw_desc->in_base);
            uint32_t in_sc_off    = in_is_onchip ? litenpu_onchip_off_from_ptr(raw_desc->in_base) : 0u;
            for (uint32_t r = 0u; r < pw_rows; ++r) {
                const uint8_t *ip = (const uint8_t *)desc->in2_base + ((size_t)r * 4u);
                uint32_t idx_u32  = (uint32_t)ip[0] |
                                    ((uint32_t)ip[1] << 8) |
                                    ((uint32_t)ip[2] << 16) |
                                    ((uint32_t)ip[3] << 24);
                if ((idx_u32 >> 31) != 0u ||
                    (desc->tile_coord != 0u && idx_u32 >= desc->tile_coord)) {
                    return LITENPU_ERR_HAL_DMA;
                }
                uint64_t off64 = (uint64_t)idx_u32 * (uint64_t)desc->in_row_stride;
                if ((off64 >> LITENPU_PHYS_ADDR_BITS) != 0ULL) {
                    return LITENPU_ERR_HAL_DMA;
                }
                if (in_is_onchip) {
                    if (((uint64_t)in_sc_off + off64 + (uint64_t)desc->k_len) > (uint64_t)g_sw_caps.onchip_arena_bytes) {
                        return LITENPU_ERR_HAL_DMA;
                    }
                } else if (g_sw_dma_base != 0u && (uintptr_t)desc->in_base >= g_sw_dma_base) {
                    uint64_t phys_in = (uint64_t)((uintptr_t)desc->in_base - g_sw_dma_base);
                    if (((phys_in + off64) >> LITENPU_PHYS_ADDR_BITS) != 0ULL) {
                        return LITENPU_ERR_HAL_DMA;
                    }
                }
                const uint8_t *src = (const uint8_t *)desc->in_base + (size_t)off64;
                uint8_t       *dst = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
                litenpu_memmove(dst, src, (size_t)desc->k_len);
            }
            sim_cycles = (pw_rows * desc->k_len) / dma_bytes + ((pw_rows + (dma_bytes / 4u) - 1u) / (dma_bytes / 4u));
        } else {
            return LITENPU_ERR_HAL_CFG;
        }
    }
    /* 5. On-Chip `[eff_m, eff_n] -> [eff_n, TM]` 2D Tile Transpose (`TRANSPOSE_2D`) */
    else if (is_trans) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (tm < dma_bytes || (tm % dma_bytes) != 0u ||
            tn < dma_bytes || (tn % dma_bytes) != 0u ||
            desc->fused_lut != 0u || desc->spatial_im2col != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint32_t req_n = desc->tile_coord & 0xFFu;
        uint32_t eff_n = (req_n == 0u) ? tn : req_n;
        if (eff_m == 0u || eff_m > tm || eff_n == 0u || req_n > tn) {
            return LITENPU_ERR_HAL_CFG;
        }
        if ((desc->in_row_stride % dma_bytes) != 0u || desc->in_row_stride < tn ||
            (desc->out_row_stride % dma_bytes) != 0u || desc->out_row_stride < tm) {
            return LITENPU_ERR_HAL_CFG;
        }

        uint8_t fill_b = (uint8_t)(desc->pad_zp_cfg & 0xFFu);
        uint8_t mat[LITENPU_MAX_TILE_DIM][LITENPU_MAX_TILE_DIM];
        for (uint32_t r = 0u; r < tm; ++r) {
            litenpu_memset(mat[r], (int)fill_b, (size_t)tn);
        }
        for (uint32_t r = 0u; r < eff_m; ++r) {
            const uint8_t *srow = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
            for (uint32_t c = 0u; c < eff_n; ++c) {
                mat[r][c] = srow[c];
            }
        }
        for (uint32_t c = 0u; c < eff_n; ++c) {
            uint8_t *drow = (uint8_t *)desc->out_base + ((size_t)c * desc->out_row_stride);
            for (uint32_t r = 0u; r < tm; ++r) {
                drow[r] = mat[r][c];
            }
        }
        sim_cycles = ((eff_m * tn) + (eff_n * tm)) / dma_bytes;
    }
    /* 6. Dynamic Activation x Activation Batched MatMul (`BMM_DYN`: `A @ B` or `A @ B^T`) */
    else if (is_bmm) {
        if (desc->in_base == NULL || desc->in2_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (eff_m == 0u || eff_m > tm || desc->spatial_im2col != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->k_len == 0u || desc->k_len < tk ||
            (desc->k_len % tk) != 0u || (desc->k_len % simd_k) != 0u || tk > LITENPU_MAX_TILE_DIM) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(desc->w_dtype,  g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint32_t req_n     = desc->tile_coord & 0xFFu;
        uint32_t eff_n     = (req_n == 0u) ? tn : req_n;
        uint32_t b_min_str = (desc->modifier_flag != 0u) ? tk : tn;
        if (req_n > tn || (desc->in2_stride % dma_bytes) != 0u || desc->in2_stride < b_min_str) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->spatial_cfg != 0u && desc->spatial_cfg > desc->k_len) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u) {
            int lrc = load_lut_if_needed(engine_id, desc, desc->weight_base);
            if (lrc != LITENPU_OK) {
                return lrc;
            }
        }

        int     in_is_u8  = (desc->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     w_is_u8   = (desc->w_dtype  == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     out_is_u8 = (out_dt_eff     == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     trans_b   = (desc->modifier_flag != 0u) ? 1 : 0;
        uint8_t zpa_raw   = (uint8_t)(desc->pad_zp_cfg & 0xFFu);
        uint8_t zpb_raw   = (uint8_t)((desc->pad_zp_cfg >> 8) & 0xFFu);
        int8_t  zpa_s8    = (int8_t)(in_is_u8 ? (uint8_t)(zpa_raw ^ 0x80u) : zpa_raw);
        int8_t  zpb_s8    = (int8_t)(w_is_u8  ? (uint8_t)(zpb_raw ^ 0x80u) : zpb_raw);
        uint32_t k_valid  = (desc->spatial_cfg == 0u) ? desc->k_len : desc->spatial_cfg;

        if (desc->accum_init != 0u) {
            for (uint32_t nl = 0u; nl < tn; ++nl) {
                g_sw_col_sum_b[engine_id][nl] = 0;
            }
            for (uint32_t m = 0u; m < eff_m; ++m) {
                g_sw_row_sum_x[engine_id][m] = 0;
                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    g_sw_acc[engine_id][m][nl] = 0;
                }
            }
        }

        uint32_t k_tiles = desc->k_len / tk;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            uint32_t k_base    = kt * tk;
            uint32_t cur_eff_k = (k_valid >= (k_base + tk))
                ? tk
                : ((k_valid > k_base) ? (k_valid - k_base) : 0u);

            int8_t b_s8[LITENPU_MAX_TILE_DIM][LITENPU_MAX_TILE_DIM];
            for (uint32_t kl = 0u; kl < tk; ++kl) {
                litenpu_memset(b_s8[kl], (int)(uint8_t)zpb_s8, (size_t)tn);
            }

            if (cur_eff_k > 0u) {
                if (trans_b) {
                    for (uint32_t nl = 0u; nl < eff_n; ++nl) {
                        const uint8_t *brow = (const uint8_t *)desc->in2_base +
                            ((size_t)nl * desc->in2_stride) + (size_t)k_base;
                        for (uint32_t kl = 0u; kl < cur_eff_k; ++kl) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(brow[kl] ^ 0x80u) : brow[kl];
                            b_s8[kl][nl] = (int8_t)wb;
                        }
                    }
                } else {
                    for (uint32_t kl = 0u; kl < cur_eff_k; ++kl) {
                        const uint8_t *brow = (const uint8_t *)desc->in2_base +
                            ((size_t)(k_base + kl) * desc->in2_stride);
                        for (uint32_t nl = 0u; nl < eff_n; ++nl) {
                            uint8_t wb = w_is_u8 ? (uint8_t)(brow[nl] ^ 0x80u) : brow[nl];
                            b_s8[kl][nl] = (int8_t)wb;
                        }
                    }
                }
            }

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                int32_t c_step = 0;
                for (uint32_t kl = 0u; kl < tk; ++kl) {
                    c_step = (int32_t)((uint32_t)c_step + (uint32_t)(int32_t)b_s8[kl][nl]);
                }
                g_sw_col_sum_b[engine_id][nl] = (int32_t)(
                    (uint32_t)g_sw_col_sum_b[engine_id][nl] + (uint32_t)c_step
                );
            }

            for (uint32_t m = 0u; m < eff_m; ++m) {
                const uint8_t *arow = (const uint8_t *)desc->in_base +
                    ((size_t)m * desc->in_row_stride) + (size_t)k_base;
                int8_t  a_vec[LITENPU_MAX_TILE_DIM];
                int32_t r_step = 0;
                for (uint32_t kl = 0u; kl < tk; ++kl) {
                    int8_t av = ((k_base + kl) >= k_valid)
                        ? zpa_s8
                        : (int8_t)(in_is_u8 ? (uint8_t)(arow[kl] ^ 0x80u) : arow[kl]);
                    a_vec[kl] = av;
                    r_step = (int32_t)((uint32_t)r_step + (uint32_t)(int32_t)av);
                }
                g_sw_row_sum_x[engine_id][m] = (int32_t)(
                    (uint32_t)g_sw_row_sum_x[engine_id][m] + (uint32_t)r_step
                );

                for (uint32_t nl = 0u; nl < tn; ++nl) {
                    int32_t dot = 0;
                    for (uint32_t kl = 0u; kl < tk; ++kl) {
                        dot += (int32_t)a_vec[kl] * (int32_t)b_s8[kl][nl];
                    }
                    g_sw_acc[engine_id][m][nl] = (int32_t)(
                        (uint32_t)g_sw_acc[engine_id][m][nl] + (uint32_t)dot
                    );
                }
            }
        }

        if (desc->accum_out != 0u) {
            load_epi_if_needed(engine_id, desc, tn);
            litenpu_channel_epilogue_t broadcast_epi = g_sw_epi_cache[engine_id][0];

            int32_t zpa_s32 = (int32_t)zpa_s8;
            int32_t zpb_s32 = (int32_t)zpb_s8;
            int8_t  zp_s8   = (int8_t)(out_is_u8 ? ((uint8_t)desc->out_zp    ^ 0x80u) : (uint8_t)desc->out_zp);
            int16_t cmin_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_min ^ 0x80u) : (uint8_t)desc->clamp_min);
            int16_t cmax_s  = (int16_t)(int8_t)(out_is_u8 ? ((uint8_t)desc->clamp_max ^ 0x80u) : (uint8_t)desc->clamp_max);

            for (uint32_t nl = 0u; nl < tn; ++nl) {
                litenpu_channel_epilogue_t epi = (desc->per_channel != 0u)
                    ? g_sw_epi_cache[engine_id][nl]
                    : broadcast_epi;
                int32_t c_corr = (int32_t)((uint32_t)zpa_s32 * (uint32_t)g_sw_col_sum_b[engine_id][nl]);

                for (uint32_t m = 0u; m < eff_m; ++m) {
                    int32_t r_corr  = (int32_t)((uint32_t)zpb_s32 * (uint32_t)g_sw_row_sum_x[engine_id][m]);
                    int32_t acc_val = (int32_t)(
                        (uint32_t)g_sw_acc[engine_id][m][nl] - (uint32_t)r_corr - (uint32_t)c_corr
                    );
                    int8_t q_s8 = litenpu_requantize_scalar(
                        acc_val,
                        epi.effective_bias,
                        epi.mult,
                        epi.rshift,
                        zp_s8,
                        cmin_s,
                        cmax_s
                    );
                    uint8_t pre_b   = out_is_u8 ? (uint8_t)((uint8_t)q_s8 ^ 0x80u) : (uint8_t)q_s8;
                    uint8_t out_b   = (desc->fused_lut != 0u) ? g_sw_lut[engine_id][pre_b] : pre_b;
                    uint8_t *out_row = (uint8_t *)desc->out_base + ((size_t)m * desc->out_row_stride);
                    out_row[nl] = out_b;
                }
            }
        }

        uint32_t k_steps  = desc->k_len / simd_k;
        uint32_t n_groups = (tn + lanes - 1u) / lanes;
        sim_cycles = k_steps * eff_m * n_groups;
    }
    /* 7. Row Normalization & Softmax Peer Engine (`LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`) */
    else if (is_norm) {
        if (desc->in_base == NULL || desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->spatial_im2col != 0u || desc->fused_lut != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (!is_valid_8bit_dtype(desc->in_dtype, g_sw_caps.dtype_mask) ||
            !is_valid_8bit_dtype(out_dt_eff,     g_sw_caps.dtype_mask)) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint32_t row_bytes = desc->k_len;
        if (row_bytes == 0u || row_bytes > 4096u || (row_bytes % dma_bytes) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint32_t sp_hi       = (desc->spatial_cfg >> 16) & 0xFFFFu;
        uint32_t sp_lo       = desc->spatial_cfg & 0xFFFFu;
        uint8_t  aux_low8    = (uint8_t)(desc->window_cfg & 0xFFu);
        int      causal_inc  = ((aux_low8 & LITENPU_NORM_AUX_CAUSAL_ROW_INC) != 0u) ? 1 : 0;
        uint32_t tc_lo16     = desc->tile_coord & 0xFFFFu;
        uint32_t max_c_valid = (tc_lo16 == 0u) ? row_bytes : tc_lo16;
        uint32_t c_valid     = (sp_hi == 0u) ? row_bytes : sp_hi;
        if ((aux_low8 & ~LITENPU_NORM_AUX_CAUSAL_ROW_INC) != 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (causal_inc) {
            if (op_mode != (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX ||
                sp_hi == 0u || sp_hi > max_c_valid || max_c_valid > row_bytes) {
                return LITENPU_ERR_HAL_CFG;
            }
        } else if (c_valid == 0u || c_valid > row_bytes) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (sp_lo == 0u && eff_m > tm) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint32_t num_rows = (sp_lo == 0u) ? eff_m : sp_lo;
        if (num_rows == 0u) {
            return LITENPU_ERR_HAL_CFG;
        }
        if (num_rows > 1u) {
            if ((desc->in_row_stride % dma_bytes) != 0u || desc->in_row_stride < row_bytes ||
                (desc->out_row_stride % dma_bytes) != 0u || desc->out_row_stride < row_bytes) {
                return LITENPU_ERR_HAL_CFG;
            }
        }

        int     in_is_u8   = (desc->in_dtype == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        int     out_is_u8  = (out_dt_eff     == (uint8_t)LITENPU_DTYPE_UINT8) ? 1 : 0;
        uint8_t in_zp_raw  = (uint8_t)(desc->pad_zp_cfg & 0xFFu);
        uint8_t out_zp_raw = (uint8_t)desc->out_zp;
        int32_t in_zp_val  = in_is_u8  ? (int32_t)in_zp_raw  : (int32_t)(int8_t)in_zp_raw;
        int32_t out_zp_s32 = out_is_u8 ? (int32_t)out_zp_raw : (int32_t)(int8_t)out_zp_raw;
        int32_t cmin_s32   = out_is_u8 ? (int32_t)(uint8_t)desc->clamp_min : (int32_t)(int8_t)desc->clamp_min;
        int32_t cmax_s32   = out_is_u8 ? (int32_t)(uint8_t)desc->clamp_max : (int32_t)(int8_t)desc->clamp_max;
        int32_t mz_s32     = (out_zp_s32 < cmin_s32)
            ? cmin_s32
            : ((out_zp_s32 > cmax_s32) ? cmax_s32 : out_zp_s32);
        uint8_t tail_pad_b = causal_inc ? (uint8_t)mz_s32 : out_zp_raw;

        litenpu_channel_epilogue_t hdr_rec = read_epi_record(desc->epi_base, 0u);
        uint8_t *rbuf = g_sw_norm_row[engine_id];

        if (op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) {
            uint64_t inv_out_q16 = (uint64_t)(uint32_t)hdr_rec.effective_bias;
            uint32_t exp_mult    = (hdr_rec.mult < 0 || hdr_rec.rshift > 62u) ? 0u : (uint32_t)hdr_rec.mult;
            uint8_t  exp_rsh     = hdr_rec.rshift;
            uint32_t row_cv      = c_valid;

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint8_t *srow = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
                uint8_t       *drow = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
                litenpu_memcpy(rbuf, srow, (size_t)row_bytes);

                int32_t r_max = in_is_u8 ? (int32_t)rbuf[0] : (int32_t)(int8_t)rbuf[0];
                for (uint32_t c = 1u; c < row_cv; ++c) {
                    int32_t v = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    if (v > r_max) {
                        r_max = v;
                    }
                }

                uint64_t sum_w = 0u;
                for (uint32_t c = 0u; c < row_cv; ++c) {
                    int32_t  v    = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    uint64_t diff = (r_max > v) ? (uint64_t)(uint32_t)(r_max - v) : 0u;
                    uint64_t prod = diff * (uint64_t)exp_mult;
                    uint64_t idx  = (exp_rsh == 0u)
                        ? prod
                        : ((exp_rsh <= 47u) ? ((prod + (1ULL << (exp_rsh - 1u))) >> exp_rsh) : 0u);
                    if (idx > 512u) {
                        idx = 512u;
                    }
                    sum_w += (uint64_t)sw_softmax_exp_q16(idx);
                }

                uint64_t den = sum_w << 16;
                for (uint32_t c = 0u; c < row_bytes; ++c) {
                    if (c >= row_cv) {
                        drow[c] = tail_pad_b;
                        continue;
                    }
                    int32_t  v    = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    uint64_t diff = (r_max > v) ? (uint64_t)(uint32_t)(r_max - v) : 0u;
                    uint64_t prod = diff * (uint64_t)exp_mult;
                    uint64_t idx  = (exp_rsh == 0u)
                        ? prod
                        : ((exp_rsh <= 47u) ? ((prod + (1ULL << (exp_rsh - 1u))) >> exp_rsh) : 0u);
                    if (idx > 512u) {
                        idx = 512u;
                    }
                    uint64_t w_c  = (uint64_t)sw_softmax_exp_q16(idx);
                    uint64_t rem0 = (w_c * inv_out_q16) + (den >> 1);
                    uint64_t q_in = (rem0 < den)
                        ? 0u
                        : ((rem0 >= (den << 9)) ? 512u : (rem0 / den));
                    int32_t q_s32 = (int32_t)q_in + out_zp_s32;
                    if (q_s32 < cmin_s32) {
                        q_s32 = cmin_s32;
                    }
                    if (q_s32 > cmax_s32) {
                        q_s32 = cmax_s32;
                    }
                    drow[c] = (uint8_t)q_s32;
                }
                if (causal_inc && row_cv < max_c_valid) {
                    row_cv += 1u;
                }
            }
        } else {
            int      is_ln     = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM) ? 1 : 0;
            uint32_t raw_eps   = (uint32_t)hdr_rec.effective_bias;
            uint32_t eff_eps   = (raw_eps == 0u) ? 1u : raw_eps;
            litenpu_channel_epilogue_t bcast_aff = read_epi_record(desc->epi_base, 1u);

            for (uint32_t r = 0u; r < num_rows; ++r) {
                const uint8_t *srow = (const uint8_t *)desc->in_base + ((size_t)r * desc->in_row_stride);
                uint8_t       *drow = (uint8_t *)desc->out_base + ((size_t)r * desc->out_row_stride);
                litenpu_memcpy(rbuf, srow, (size_t)row_bytes);

                int64_t mean_q8 = 0;
                if (is_ln) {
                    int64_t sum_d = 0;
                    for (uint32_t c = 0u; c < c_valid; ++c) {
                        int32_t v = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                        sum_d += (int64_t)(v - in_zp_val);
                    }
                    int64_t num_m  = sum_d * 256LL;
                    int64_t half_c = (int64_t)(c_valid >> 1);
                    mean_q8 = (num_m >= 0)
                        ? ((num_m + half_c) / (int64_t)c_valid)
                        : -(((-num_m) + half_c) / (int64_t)c_valid);
                }

                uint64_t sum_sq = 0u;
                for (uint32_t c = 0u; c < c_valid; ++c) {
                    int32_t  v        = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    int64_t  diff_q8  = ((int64_t)(v - in_zp_val) * 256LL) - mean_q8;
                    uint64_t abs_diff = (diff_q8 < 0) ? (uint64_t)(-diff_q8) : (uint64_t)diff_q8;
                    sum_sq += abs_diff * abs_diff;
                }

                uint64_t var_q16     = ((sum_sq + (uint64_t)(c_valid >> 1)) / (uint64_t)c_valid) + (uint64_t)eff_eps;
                uint64_t std_q16     = litenpu_isqrt_u64(var_q16 << 16);
                if (std_q16 == 0u) {
                    std_q16 = 1u;
                }
                uint64_t inv_std_q20 = (((uint64_t)1u << 36) + (std_q16 >> 1)) / std_q16;

                for (uint32_t c = 0u; c < row_bytes; ++c) {
                    if (c >= c_valid) {
                        drow[c] = out_zp_raw;
                        continue;
                    }
                    litenpu_channel_epilogue_t aff = (desc->per_channel != 0u)
                        ? read_epi_record(desc->epi_base, c + 1u)
                        : bcast_aff;
                    int64_t gamma_q16 = (int64_t)aff.mult;
                    int64_t beta_q16  = is_ln ? (int64_t)aff.effective_bias : 0;
                    int32_t v         = in_is_u8 ? (int32_t)rbuf[c] : (int32_t)(int8_t)rbuf[c];
                    int64_t diff_q8   = ((int64_t)(v - in_zp_val) * 256LL) - mean_q8;
                    int64_t prod_norm = diff_q8 * (int64_t)inv_std_q20;
                    int64_t norm_q16  = (prod_norm + (1LL << 11)) >> 12;
                    int64_t acc_q32   = (norm_q16 * gamma_q16) + (beta_q16 * 65536LL);
                    int64_t scaled    = ((acc_q32 + (1LL << 31)) >> 32) + (int64_t)out_zp_s32;
                    if (scaled < (int64_t)cmin_s32) {
                        scaled = (int64_t)cmin_s32;
                    }
                    if (scaled > (int64_t)cmax_s32) {
                        scaled = (int64_t)cmax_s32;
                    }
                    drow[c] = (uint8_t)scaled;
                }
            }
        }
        sim_cycles = num_rows * (row_bytes + (c_valid * 2u) + 80u);
    } else {
        return LITENPU_ERR_HAL_CFG;
    }

    if (sim_cycles == 0u) {
        sim_cycles = 1u;
    }

    g_sw_perf.hw_cycles       += sim_cycles;
    g_sw_perf.tile_dispatches += 1u;
    g_sw_cycles32             += sim_cycles;

    if (cycles_out != NULL) {
        *cycles_out = sim_cycles;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 0u;
    }
    return LITENPU_OK;
}

uint32_t litenpu_hal_get_cmd_ring_depth(uint8_t engine_id)
{
    uint8_t num_eng = (g_sw_caps.num_engines == 0u) ? 1u : g_sw_caps.num_engines;
    if (engine_id >= num_eng || engine_id >= LITENPU_MAX_ENGINES) {
        return 0u;
    }
    return g_sw_cmdq_depth;
}

static inline void sw_ptr_to_loc(const void *p, uint8_t default_space, uint32_t *off_out, uint8_t *space_out)
{
    if (p == NULL) {
        *off_out   = 0u;
        *space_out = (uint8_t)(default_space & LITENPU_W15_SPACE_MASK);
        return;
    }
    if (litenpu_is_onchip_ptr(p)) {
        *off_out   = litenpu_onchip_off_from_ptr(p);
        *space_out = (uint8_t)LITENPU_SPACE_ONCHIP;
        return;
    }
    *off_out   = (uint32_t)((uintptr_t)p - g_sw_dma_base);
    *space_out = (uint8_t)(default_space & LITENPU_W15_SPACE_MASK);
}

static inline int sw_base_regs_all_zero(uint8_t engine_id)
{
    uint8_t eid = (engine_id < LITENPU_MAX_ENGINES) ? engine_id : 0u;
    for (uint32_t s = 0u; s < 7u; ++s) {
        if (g_sw_base_regs[eid][s] != 0ULL) {
            return 0;
        }
    }
    return 1;
}

static inline int sw_reloc_u32_to_ptr(
    uint8_t     engine_id,
    uint32_t    off32,
    uint8_t     space_id,
    uint8_t     ptr_used,
    const void **ptr_out)
{
    if (ptr_used == 0u) {
        *ptr_out = NULL;
        return LITENPU_OK;
    }
    uint8_t sp = (uint8_t)(space_id & LITENPU_W15_SPACE_MASK);
    if (sp == (uint8_t)LITENPU_SPACE_ONCHIP) {
        *ptr_out = litenpu_onchip_ptr_from_off(off32);
        return LITENPU_OK;
    }
    uint8_t  eid    = (engine_id < LITENPU_MAX_ENGINES) ? engine_id : 0u;
    uint64_t base64 = g_sw_base_regs[eid][sp];
    uint64_t phys48 = (base64 & 0x0000FFFFFFFFFFFFULL) + (uint64_t)off32;
    if ((base64 >> LITENPU_PHYS_ADDR_BITS) != 0ULL || (phys48 >> LITENPU_PHYS_ADDR_BITS) != 0ULL) {
        return LITENPU_ERR_HAL_DMA;
    }
    if (phys48 != 0ULL || g_sw_dma_base != 0u) {
        *ptr_out = (const void *)(g_sw_dma_base + (uintptr_t)phys48);
    } else {
        *ptr_out = NULL;
    }
    return LITENPU_OK;
}

int litenpu_hal_ptr_to_dma_loc(const void *ptr, uint32_t *dma_off_out, uint8_t *space_id_out)
{
    if (dma_off_out == NULL || space_id_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ptr == NULL) {
        *dma_off_out  = 0u;
        *space_id_out = (uint8_t)LITENPU_SPACE_RAW;
        return LITENPU_OK;
    }
    if (litenpu_is_onchip_ptr(ptr)) {
        *dma_off_out  = litenpu_onchip_off_from_ptr(ptr);
        *space_id_out = (uint8_t)LITENPU_SPACE_ONCHIP;
        return LITENPU_OK;
    }
    if (g_sw_dma_base != 0u) {
        if ((uintptr_t)ptr < g_sw_dma_base) {
            return LITENPU_ERR_HAL_CFG;
        }
        uint64_t diff = (uint64_t)((uintptr_t)ptr - g_sw_dma_base);
        if (diff > 0xFFFFFFFFULL) {
            return LITENPU_ERR_HAL_CFG;
        }
        *dma_off_out  = (uint32_t)diff;
        *space_id_out = (uint8_t)LITENPU_SPACE_RAW;
        return LITENPU_OK;
    }
    if (sizeof(uintptr_t) > 4u && (uintptr_t)ptr > 0xFFFFFFFFULL) {
        /* 64-bit host pointer without a unified DRAM base: refuse 32-bit truncation unless mapped */
        return LITENPU_ERR_HAL_CFG;
    }
    *dma_off_out  = (uint32_t)(uintptr_t)ptr;
    *space_id_out = (uint8_t)LITENPU_SPACE_RAW;
    return LITENPU_OK;
}

int litenpu_hal_ptr_to_dma_addr(const void *ptr, uint32_t *dma_addr_out)
{
    if (dma_addr_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (ptr == NULL) {
        *dma_addr_out = 0u;
        return LITENPU_OK;
    }
    if (litenpu_is_onchip_ptr(ptr)) {
        return LITENPU_ERR_HAL_CFG;
    }
    uint8_t sp = 0u;
    return litenpu_hal_ptr_to_dma_loc(ptr, dma_addr_out, &sp);
}

int litenpu_hal_pack_hw_desc(
    uint8_t                    engine_id,
    const litenpu_tile_desc_t *desc,
    litenpu_hw_tile_desc_t    *hw_desc_out)
{
    if (desc == NULL || hw_desc_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint8_t op_mode    = desc->op_mode;
    uint8_t is_sp_red  = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV ||
                          op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL ||
                          op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL) ? 1u : 0u;
    uint8_t is_norm_op = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM ||
                          op_mode == (uint8_t)LITENPU_HW_OP_RMSNORM ||
                          op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) ? 1u : 0u;
    uint8_t reuse_lut  = (desc->reuse_lut != 0u) ? 1u : 0u;

    if (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) {
        if (desc->in_base == NULL || desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (is_sp_red != 0u) {
        if (desc->in_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV && desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        uint8_t pool_bypass = (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL &&
                               ((desc->window_cfg & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u)) ? 1u : 0u;
        if (desc->accum_out != 0u && (desc->out_base == NULL || (pool_bypass == 0u && desc->epi_base == NULL))) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
               op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) {
        if (desc->in_base == NULL || desc->in2_base == NULL ||
            desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (reuse_lut == 0u && desc->lut_base == NULL && desc->epi_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_DMA_2D_OP) {
        uint8_t submode = (uint8_t)(desc->window_cfg & 0xFFu);
        if (desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (submode != (uint8_t)LITENPU_DMA_OP_FILL_CONST && desc->in_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (submode == (uint8_t)LITENPU_DMA_OP_GATHER_ROWS && desc->in2_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D) {
        if (desc->in_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) {
        if (desc->in_base == NULL || desc->in2_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && (desc->epi_base == NULL || desc->out_base == NULL)) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->accum_out != 0u && desc->fused_lut != 0u && reuse_lut == 0u &&
            desc->lut_base == NULL && desc->weight_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    } else if (is_norm_op != 0u) {
        if (desc->in_base == NULL || desc->epi_base == NULL || desc->out_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
        if (desc->fused_lut != 0u && reuse_lut == 0u && desc->lut_base == NULL) {
            return LITENPU_ERR_NULL_PTR;
        }
    }

    uint32_t cfg_w15 = desc->addr_space_cfg;
    uint8_t  in_sp   = (uint8_t)((cfg_w15 >> LITENPU_W15_IN_SPACE_SHIFT)     & LITENPU_W15_SPACE_MASK);
    uint8_t  w_sp    = (uint8_t)((cfg_w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK);
    uint8_t  epi_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_EPI_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  out_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_OUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  in2_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_IN2_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
    uint8_t  lut_sp  = (uint8_t)((cfg_w15 >> LITENPU_W15_LUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);

    uint32_t in_dma  = 0u, w_dma   = 0u, epi_dma = 0u, out_dma = 0u, in2_dma = 0u, lut_dma = 0u;
    const void *eff_lut_ptr = (desc->lut_base != NULL)
        ? desc->lut_base
        : ((op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) ? desc->epi_base : NULL);

    sw_ptr_to_loc(desc->in_base,     in_sp,  &in_dma,  &in_sp);
    sw_ptr_to_loc(desc->weight_base, w_sp,   &w_dma,   &w_sp);
    sw_ptr_to_loc(desc->epi_base,    epi_sp, &epi_dma, &epi_sp);
    sw_ptr_to_loc(desc->out_base,    out_sp, &out_dma, &out_sp);
    if (desc->in2_base != NULL) {
        sw_ptr_to_loc(desc->in2_base, in2_sp, &in2_dma, &in2_sp);
    } else if (desc->spatial_im2col != 0u || is_sp_red != 0u) {
        in2_dma = desc->in2_raw_u32;
        in2_sp  = 0u;
    }
    if (eff_lut_ptr != NULL) {
        sw_ptr_to_loc(eff_lut_ptr, lut_sp, &lut_dma, &lut_sp);
    }

    uint32_t in2_stride_csr = desc->in2_stride;
    if (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) {
        if (desc->fused_lut != 0u && eff_lut_ptr != NULL) {
            w_dma = lut_dma;
            w_sp  = lut_sp;
        }
        lut_sp = 0u;
    } else if ((op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) ||
               ((op_mode == (uint8_t)LITENPU_HW_OP_GEMM || is_sp_red != 0u || is_norm_op != 0u) &&
                desc->fused_lut != 0u)) {
        in2_stride_csr = lut_dma;
    } else {
        lut_sp = 0u;
    }

    hw_desc_out->flags =
        ((desc->accum_init     != 0u) ? LITENPU_FLAG_ACCUM_INIT     : 0u) |
        ((desc->accum_out      != 0u) ? LITENPU_FLAG_ACCUM_OUT      : 0u) |
        ((desc->per_channel    != 0u) ? LITENPU_FLAG_PER_CHANNEL    : 0u) |
        (((uint32_t)op_mode           & 0x1Fu) << 3)  |
        (((uint32_t)desc->in_dtype    & 0x0Fu) << 8)  |
        (((uint32_t)desc->w_dtype     & 0x0Fu) << 12) |
        (((uint32_t)desc->m_valid     & 0xFFu) << 16) |
        (((uint32_t)desc->out_dtype   & 0x0Fu) << 24) |
        ((desc->fused_lut      != 0u) ? LITENPU_FLAG_FUSED_LUT      : 0u) |
        ((desc->asym_w_zp      != 0u) ? LITENPU_FLAG_ASYM_W_ZP      : 0u) |
        ((desc->modifier_flag  != 0u) ? LITENPU_FLAG_MODIFIER       : 0u) |
        ((desc->spatial_im2col != 0u) ? LITENPU_FLAG_SPATIAL_IM2COL : 0u);
    hw_desc_out->in_base        = in_dma;
    hw_desc_out->weight_base    = w_dma;
    hw_desc_out->epi_base       = epi_dma;
    hw_desc_out->out_base       = out_dma;
    hw_desc_out->in_row_stride  = desc->in_row_stride;
    hw_desc_out->out_row_stride = desc->out_row_stride;
    hw_desc_out->k_len          = desc->k_len;
    hw_desc_out->quant_cfg      =
        ((uint32_t)(uint8_t)desc->out_zp) |
        (((uint32_t)(uint8_t)desc->clamp_min) << 8) |
        (((uint32_t)(uint8_t)desc->clamp_max) << 16) |
        ((desc->reuse_epi       != 0u) ? LITENPU_QUANT_REUSE_EPI       : 0u) |
        ((desc->sp_cache_reset  != 0u) ? LITENPU_QUANT_SP_CACHE_RESET  : 0u) |
        ((desc->tile_blocked_in != 0u) ? LITENPU_QUANT_TILE_BLOCKED_IN : 0u) |
        ((reuse_lut             != 0u) ? LITENPU_QUANT_REUSE_LUT       : 0u) |
        (((uint32_t)(desc->win_hi4 & 0x0Fu)) << 28);
    hw_desc_out->in2_base       = in2_dma;
    hw_desc_out->in2_stride     = in2_stride_csr;
    hw_desc_out->spatial_cfg    = desc->spatial_cfg;
    hw_desc_out->window_cfg     = desc->window_cfg;
    hw_desc_out->pad_zp_cfg     = desc->pad_zp_cfg;
    hw_desc_out->tile_coord     = desc->tile_coord;
    hw_desc_out->addr_space_cfg = litenpu_pack_addr_space_cfg(
        in_sp, w_sp, epi_sp, out_sp, in2_sp, lut_sp,
        ((cfg_w15 & LITENPU_W15_IRQ_FENCE) != 0u) ? 1u : 0u,
        (uint8_t)((cfg_w15 >> LITENPU_W15_OP_SPACE_ID_SHIFT) & LITENPU_W15_SPACE_MASK),
        (uint8_t)((cfg_w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK)
    );

    if (sizeof(uintptr_t) > 4u && g_sw_dma_base == 0u && sw_base_regs_all_zero(engine_id)) {
        uint32_t slot = g_sw_shadow_wr % LITENPU_SW_SHADOW_SLOTS;
        g_sw_shadow_static[slot].hwd_addr = (uintptr_t)hw_desc_out;
        g_sw_shadow_static[slot].hwd_snap = *hw_desc_out;
        g_sw_shadow_static[slot].td       = *desc;
        g_sw_shadow_wr += 1u;
    }
    return LITENPU_OK;
}

static int sw_unpack_hw_desc(uint8_t engine_id, const litenpu_hw_tile_desc_t *hwd, litenpu_tile_desc_t *td)
{
    litenpu_memset(td, 0, sizeof(*td));
    uint32_t w15         = hwd->addr_space_cfg;
    uint8_t  desc_opcode = (uint8_t)((w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK);
    if (desc_opcode != (uint8_t)LITENPU_DESC_OP_TILE) {
        return LITENPU_ERR_HAL_CFG;
    }

    uint32_t fl      = hwd->flags;
    uint8_t  op_mode = (uint8_t)((fl >> 3) & 0x1Fu);

    int matched_shadow = 0;
    if (sizeof(uintptr_t) > 4u && g_sw_dma_base == 0u && sw_base_regs_all_zero(engine_id)) {
        uint32_t n_valid = (g_sw_shadow_wr < LITENPU_SW_SHADOW_SLOTS) ? g_sw_shadow_wr : LITENPU_SW_SHADOW_SLOTS;
        for (uint32_t k = 0u; k < n_valid; ++k) {
            uint32_t idx = (g_sw_shadow_wr - 1u - k) % LITENPU_SW_SHADOW_SLOTS;
            const litenpu_sw_shadow_entry_t *ent = &g_sw_shadow_static[idx];
            if (ent->hwd_addr == (uintptr_t)hwd &&
                ent->hwd_snap.flags          == hwd->flags          &&
                ent->hwd_snap.in_base        == hwd->in_base        &&
                ent->hwd_snap.weight_base    == hwd->weight_base    &&
                ent->hwd_snap.epi_base       == hwd->epi_base       &&
                ent->hwd_snap.out_base       == hwd->out_base       &&
                ent->hwd_snap.quant_cfg      == hwd->quant_cfg      &&
                ent->hwd_snap.in2_base       == hwd->in2_base       &&
                ent->hwd_snap.in2_stride     == hwd->in2_stride     &&
                ent->hwd_snap.window_cfg     == hwd->window_cfg     &&
                (ent->hwd_snap.addr_space_cfg & ~LITENPU_W15_IRQ_FENCE) ==
                    (hwd->addr_space_cfg & ~LITENPU_W15_IRQ_FENCE)) {
                *td            = ent->td;
                matched_shadow = 1;
                break;
            }
        }
    }

    if (!matched_shadow) {
        uint8_t is_gemm   = (op_mode == (uint8_t)LITENPU_HW_OP_GEMM) ? 1u : 0u;
        uint8_t is_dw     = (op_mode == (uint8_t)LITENPU_HW_OP_DW_CONV) ? 1u : 0u;
        uint8_t is_maxp   = (op_mode == (uint8_t)LITENPU_HW_OP_MAXPOOL) ? 1u : 0u;
        uint8_t is_avgp   = (op_mode == (uint8_t)LITENPU_HW_OP_AVGPOOL) ? 1u : 0u;
        uint8_t is_sp_red = (is_dw | is_maxp | is_avgp) ? 1u : 0u;
        uint8_t sp_im2col = ((fl & LITENPU_FLAG_SPATIAL_IM2COL) != 0u) ? 1u : 0u;
        uint8_t is_add    = (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD) ? 1u : 0u;
        uint8_t is_mul    = (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL) ? 1u : 0u;
        uint8_t is_lut    = (op_mode == (uint8_t)LITENPU_HW_OP_LUT_ACT) ? 1u : 0u;
        uint8_t is_dma    = (op_mode == (uint8_t)LITENPU_HW_OP_DMA_2D_OP) ? 1u : 0u;
        uint8_t is_trans  = (op_mode == (uint8_t)LITENPU_HW_OP_TRANSPOSE_2D) ? 1u : 0u;
        uint8_t is_bmm    = (op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) ? 1u : 0u;
        uint8_t is_norm   = (op_mode == (uint8_t)LITENPU_HW_OP_LAYERNORM ||
                             op_mode == (uint8_t)LITENPU_HW_OP_RMSNORM ||
                             op_mode == (uint8_t)LITENPU_HW_OP_ROW_SOFTMAX) ? 1u : 0u;
        uint8_t fused_l   = ((fl & LITENPU_FLAG_FUSED_LUT) != 0u) ? 1u : 0u;
        uint8_t acc_out   = ((fl & LITENPU_FLAG_ACCUM_OUT) != 0u) ? 1u : 0u;
        uint8_t submode   = (uint8_t)(hwd->window_cfg & 0xFFu);
        uint8_t pool_byp  = (is_maxp != 0u && ((hwd->window_cfg & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u)) ? 1u : 0u;

        uint8_t in_used  = (is_dma != 0u && submode == (uint8_t)LITENPU_DMA_OP_FILL_CONST) ? 0u : 1u;
        uint8_t w_used   = (is_gemm | is_dw | (is_bmm & fused_l)) ? 1u : 0u;
        uint8_t epi_used = (((is_gemm | is_bmm | is_sp_red) && acc_out != 0u && pool_byp == 0u) ||
                            is_add != 0u || is_mul != 0u || is_norm != 0u) ? 1u : 0u;
        uint8_t out_used = (((is_gemm | is_bmm | is_sp_red) && acc_out != 0u) ||
                            is_add != 0u || is_mul != 0u || is_lut != 0u ||
                            is_dma != 0u || is_trans != 0u || is_norm != 0u) ? 1u : 0u;
        uint8_t in2_used = (is_add != 0u || is_mul != 0u || is_bmm != 0u ||
                            (is_dma != 0u && submode == (uint8_t)LITENPU_DMA_OP_GATHER_ROWS)) ? 1u : 0u;
        uint8_t lut_used = (is_lut != 0u ||
                            (fused_l != 0u && is_add == 0u && is_mul == 0u && is_bmm == 0u)) ? 1u : 0u;

        uint8_t in_sp  = (uint8_t)((w15 >> LITENPU_W15_IN_SPACE_SHIFT)     & LITENPU_W15_SPACE_MASK);
        uint8_t w_sp   = (uint8_t)((w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK);
        uint8_t epi_sp = (uint8_t)((w15 >> LITENPU_W15_EPI_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
        uint8_t out_sp = (uint8_t)((w15 >> LITENPU_W15_OUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
        uint8_t in2_sp = (uint8_t)((w15 >> LITENPU_W15_IN2_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);
        uint8_t lut_sp = (uint8_t)((w15 >> LITENPU_W15_LUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK);

        const void *p_in = NULL, *p_w = NULL, *p_epi = NULL, *p_out = NULL, *p_in2 = NULL, *p_lut = NULL;
        int rc = sw_reloc_u32_to_ptr(engine_id, hwd->in_base,     in_sp,  in_used,  &p_in);
        if (rc == LITENPU_OK) rc = sw_reloc_u32_to_ptr(engine_id, hwd->weight_base, w_sp,   w_used,   &p_w);
        if (rc == LITENPU_OK) rc = sw_reloc_u32_to_ptr(engine_id, hwd->epi_base,    epi_sp, epi_used, &p_epi);
        if (rc == LITENPU_OK) rc = sw_reloc_u32_to_ptr(engine_id, hwd->out_base,    out_sp, out_used, &p_out);
        if (rc == LITENPU_OK) rc = sw_reloc_u32_to_ptr(engine_id, hwd->in2_base,    in2_sp, in2_used, &p_in2);
        if (rc == LITENPU_OK) rc = sw_reloc_u32_to_ptr(engine_id, hwd->in2_stride,  lut_sp, lut_used, &p_lut);
        if (rc != LITENPU_OK) {
            return rc;
        }

        td->in_base     = (const int8_t *)p_in;
        td->weight_base = (const int8_t *)p_w;
        td->epi_base    = p_epi;
        td->out_base    = (int8_t *)p_out;
        if (in2_used != 0u) {
            td->in2_base = p_in2;
        } else if (sp_im2col != 0u || is_sp_red != 0u) {
            td->in2_raw_u32 = hwd->in2_base;
        }
        if (is_bmm != 0u && fused_l != 0u) {
            td->lut_base = p_w;
        } else if (lut_used != 0u) {
            td->lut_base = p_lut;
        } else if ((is_add != 0u || is_mul != 0u) && fused_l != 0u && p_epi != NULL) {
            td->lut_base = (const uint8_t *)p_epi + 64u;
        }
    }

    td->op_mode         = op_mode;
    td->accum_init      = ((fl & LITENPU_FLAG_ACCUM_INIT)     != 0u) ? 1u : 0u;
    td->accum_out       = ((fl & LITENPU_FLAG_ACCUM_OUT)      != 0u) ? 1u : 0u;
    td->per_channel     = ((fl & LITENPU_FLAG_PER_CHANNEL)    != 0u) ? 1u : 0u;
    td->in_dtype        = (uint8_t)((fl >> 8)  & 0x0Fu);
    td->w_dtype         = (uint8_t)((fl >> 12) & 0x0Fu);
    td->m_valid         = (uint8_t)((fl >> 16) & 0xFFu);
    td->out_dtype       = (uint8_t)((fl >> 24) & 0x0Fu);
    td->fused_lut       = ((fl & LITENPU_FLAG_FUSED_LUT)      != 0u) ? 1u : 0u;
    td->asym_w_zp       = ((fl & LITENPU_FLAG_ASYM_W_ZP)      != 0u) ? 1u : 0u;
    td->modifier_flag   = ((fl & LITENPU_FLAG_MODIFIER)       != 0u) ? 1u : 0u;
    td->spatial_im2col  = ((fl & LITENPU_FLAG_SPATIAL_IM2COL) != 0u) ? 1u : 0u;
    td->in_row_stride   = hwd->in_row_stride;
    td->out_row_stride  = hwd->out_row_stride;
    if (op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_ADD ||
        op_mode == (uint8_t)LITENPU_HW_OP_ELEMWISE_MUL ||
        op_mode == (uint8_t)LITENPU_HW_OP_BMM_DYN) {
        td->in2_stride = hwd->in2_stride;
    }
    td->k_len           = hwd->k_len;
    td->out_zp          = (int8_t)(uint8_t)(hwd->quant_cfg & 0xFFu);
    td->clamp_min       = (int8_t)(uint8_t)((hwd->quant_cfg >> 8) & 0xFFu);
    td->clamp_max       = (int8_t)(uint8_t)((hwd->quant_cfg >> 16) & 0xFFu);
    td->reuse_epi       = ((hwd->quant_cfg & LITENPU_QUANT_REUSE_EPI)       != 0u) ? 1u : 0u;
    td->sp_cache_reset  = ((hwd->quant_cfg & LITENPU_QUANT_SP_CACHE_RESET)  != 0u) ? 1u : 0u;
    td->tile_blocked_in = ((hwd->quant_cfg & LITENPU_QUANT_TILE_BLOCKED_IN) != 0u) ? 1u : 0u;
    td->reuse_lut       = ((hwd->quant_cfg & LITENPU_QUANT_REUSE_LUT)       != 0u) ? 1u : 0u;
    td->spatial_cfg     = hwd->spatial_cfg;
    td->window_cfg      = hwd->window_cfg;
    td->pad_zp_cfg      = hwd->pad_zp_cfg;
    td->tile_coord      = hwd->tile_coord;
    td->addr_space_cfg  = w15;
    return LITENPU_OK;
}

static int sw_exec_one_ring_desc(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *hwd,
    uint32_t                     *cyc_out,
    uint32_t                     *stl_out)
{
    *cyc_out = 0u;
    *stl_out = 0u;

    uint32_t w15         = hwd->addr_space_cfg;
    uint8_t  desc_opcode = (uint8_t)((w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK);
    uint8_t  irq_fence   = ((w15 & LITENPU_W15_IRQ_FENCE) != 0u) ? 1u : 0u;

    if (desc_opcode == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
        uint8_t op_space = (uint8_t)((w15 >> LITENPU_W15_OP_SPACE_ID_SHIFT) & LITENPU_W15_SPACE_MASK);
        if (op_space == (uint8_t)LITENPU_SPACE_ONCHIP) {
            if (engine_id < LITENPU_MAX_ENGINES) {
                g_sw_irq_status[engine_id] |= LITENPU_IRQ_ERR_HALT;
            }
            return LITENPU_ERR_HAL_CFG;
        }
        uint64_t new_base = ((uint64_t)hwd->weight_base << 32) | (uint64_t)hwd->in_base;
        if (engine_id < LITENPU_MAX_ENGINES) {
            g_sw_base_regs[engine_id][op_space] = new_base;
            sw_invalidate_engine_caches(engine_id);
        }
        *cyc_out = 1u;
    } else if (desc_opcode == (uint8_t)LITENPU_DESC_OP_NOP_FENCE) {
        *cyc_out = 1u;
    } else if (desc_opcode == (uint8_t)LITENPU_DESC_OP_TILE) {
        litenpu_tile_desc_t td;
        int urc = sw_unpack_hw_desc(engine_id, hwd, &td);
        if (urc != LITENPU_OK) {
            if (engine_id < LITENPU_MAX_ENGINES) {
                g_sw_irq_status[engine_id] |= LITENPU_IRQ_ERR_HALT;
            }
            return urc;
        }
        if (engine_id < LITENPU_MAX_ENGINES) {
            g_sw_win_hi4[engine_id] = (uint8_t)((hwd->quant_cfg >> 28) & 0x0Fu);
        }
        int rc = litenpu_hal_run_tile(engine_id, &td, cyc_out, stl_out);
        if (engine_id < LITENPU_MAX_ENGINES) {
            g_sw_win_hi4[engine_id] = 0u;
        }
        if (rc != LITENPU_OK) {
            if (engine_id < LITENPU_MAX_ENGINES) {
                g_sw_irq_status[engine_id] |= LITENPU_IRQ_ERR_HALT;
            }
            return rc;
        }
    } else {
        if (engine_id < LITENPU_MAX_ENGINES) {
            g_sw_irq_status[engine_id] |= LITENPU_IRQ_ERR_HALT;
        }
        return LITENPU_ERR_HAL_CFG;
    }

    if (irq_fence != 0u && engine_id < LITENPU_MAX_ENGINES) {
        g_sw_completed_seq[engine_id] += 1u;
        g_sw_irq_status[engine_id]    |= LITENPU_IRQ_FENCE_DONE;
    }
    return LITENPU_OK;
}

int litenpu_hal_cmdq_reset(uint8_t engine_id)
{
    if (engine_id >= LITENPU_MAX_ENGINES || g_sw_cmdq_depth == 0u) {
        return LITENPU_ERR_HAL_CFG;
    }
    g_sw_ring_wptr[engine_id]     = 0u;
    g_sw_ring_rptr[engine_id]     = 0u;
    g_sw_completed_seq[engine_id] = 0u;
    g_sw_ring_err_idx[engine_id]  = 0u;
    g_sw_ring_last_rc[engine_id]  = LITENPU_OK;
    g_sw_win_hi4[engine_id]       = 0u;
    sw_invalidate_engine_caches(engine_id);
    litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
    return LITENPU_OK;
}

int litenpu_hal_cmdq_configure_ring(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *ring_base,
    uint8_t                       ring_order)
{
    if (ring_base == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((uintptr_t)ring_base & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (engine_id >= LITENPU_MAX_ENGINES || g_sw_cmdq_depth == 0u ||
        ring_order < LITENPU_CMDQ_MIN_RING_ORDER || ring_order > LITENPU_CMDQ_MAX_RING_ORDER) {
        return LITENPU_ERR_HAL_CFG;
    }
    int rc = litenpu_hal_cmdq_reset(engine_id);
    if (rc != LITENPU_OK) {
        return rc;
    }
    g_sw_ring_base[engine_id]  = ring_base;
    g_sw_ring_order[engine_id] = ring_order;
    return LITENPU_OK;
}

int litenpu_hal_submit_cmd_ring(
    uint8_t   engine_id,
    uint32_t  new_wptr,
    uint32_t  target_fence_seq,
    int       wait_completion,
    uint32_t *rptr_out,
    uint32_t *completed_seq_out,
    uint32_t *err_idx_out)
{
    if (engine_id >= LITENPU_MAX_ENGINES || g_sw_cmdq_depth == 0u ||
        g_sw_ring_base[engine_id] == NULL ||
        g_sw_ring_order[engine_id] < LITENPU_CMDQ_MIN_RING_ORDER ||
        g_sw_ring_order[engine_id] > LITENPU_CMDQ_MAX_RING_ORDER) {
        return LITENPU_ERR_HAL_CFG;
    }

    uint32_t ring_size = 1u << g_sw_ring_order[engine_id];
    uint32_t ring_mask = ring_size - 1u;
    g_sw_ring_wptr[engine_id] = new_wptr;

    if (g_sw_ring_last_rc[engine_id] == LITENPU_OK) {
        uint32_t pending = new_wptr - g_sw_ring_rptr[engine_id];
        if (pending > ring_size) {
            g_sw_ring_err_idx[engine_id] = g_sw_ring_rptr[engine_id];
            g_sw_ring_last_rc[engine_id] = LITENPU_ERR_HAL_CFG;
            g_sw_irq_status[engine_id]  |= LITENPU_IRQ_ERR_HALT;
        } else {
            while (g_sw_ring_rptr[engine_id] != new_wptr) {
                uint32_t slot = g_sw_ring_rptr[engine_id] & ring_mask;
                uint32_t cyc  = 0u;
                uint32_t stl  = 0u;
                int rc = sw_exec_one_ring_desc(engine_id, &g_sw_ring_base[engine_id][slot], &cyc, &stl);
                if (rc != LITENPU_OK) {
                    g_sw_ring_err_idx[engine_id] = g_sw_ring_rptr[engine_id];
                    g_sw_ring_last_rc[engine_id] = rc;
                    break;
                }
                g_sw_ring_rptr[engine_id] += 1u;
            }
        }
    }

    if (wait_completion != 0 && target_fence_seq != 0u && g_sw_ring_last_rc[engine_id] == LITENPU_OK) {
        litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE);
    }
    if (rptr_out != NULL) {
        *rptr_out = g_sw_ring_rptr[engine_id];
    }
    if (completed_seq_out != NULL) {
        *completed_seq_out = g_sw_completed_seq[engine_id];
    }
    if (err_idx_out != NULL) {
        *err_idx_out = g_sw_ring_err_idx[engine_id];
    }
    if (g_sw_ring_last_rc[engine_id] != LITENPU_OK) {
        litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_ERR_HALT | LITENPU_IRQ_FENCE_DONE);
        return g_sw_ring_last_rc[engine_id];
    }
    return LITENPU_OK;
}

int litenpu_hal_submit_desc_batch_ex(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count,
    int                           flush_descs,
    uint32_t                     *completed_out,
    uint32_t                     *err_idx_out,
    uint32_t                     *cycles_out,
    uint32_t                     *stall_cycles_out)
{
    if (completed_out != NULL) {
        *completed_out = 0u;
    }
    if (err_idx_out != NULL) {
        *err_idx_out = 0u;
    }
    if (cycles_out != NULL) {
        *cycles_out = 0u;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = 0u;
    }
    if (descs == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((uintptr_t)descs & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (count == 0u || g_sw_cmdq_depth == 0u || engine_id >= LITENPU_MAX_ENGINES) {
        return LITENPU_ERR_HAL_CFG;
    }

    if (flush_descs != 0) {
        litenpu_hal_sync_for_device(descs, count * (uint32_t)sizeof(litenpu_hw_tile_desc_t));
    }

    uint32_t tot_cyc    = 0u;
    uint32_t tot_stalls = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t cyc = 0u;
        uint32_t stl = 0u;
        int rc = sw_exec_one_ring_desc(engine_id, &descs[i], &cyc, &stl);
        if (rc != LITENPU_OK) {
            if (completed_out != NULL) {
                *completed_out = i;
            }
            if (err_idx_out != NULL) {
                *err_idx_out = i;
            }
            if (cycles_out != NULL) {
                *cycles_out = tot_cyc;
            }
            if (stall_cycles_out != NULL) {
                *stall_cycles_out = tot_stalls;
            }
            litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_ERR_HALT | LITENPU_IRQ_FENCE_DONE);
            return rc;
        }
        g_sw_ring_rptr[engine_id] += 1u;
        tot_cyc    += cyc + ((i > 0u) ? 2u : 0u);
        tot_stalls += stl;
    }

    litenpu_hal_clear_irq_status(engine_id, LITENPU_IRQ_FENCE_DONE);
    if (completed_out != NULL) {
        *completed_out = count;
    }
    if (cycles_out != NULL) {
        *cycles_out = tot_cyc;
    }
    if (stall_cycles_out != NULL) {
        *stall_cycles_out = tot_stalls;
    }
    return LITENPU_OK;
}

int litenpu_hal_submit_desc_batch(
    uint8_t                       engine_id,
    const litenpu_hw_tile_desc_t *descs,
    uint32_t                      count,
    uint32_t                     *completed_out,
    uint32_t                     *err_idx_out,
    uint32_t                     *cycles_out,
    uint32_t                     *stall_cycles_out)
{
    return litenpu_hal_submit_desc_batch_ex(
        engine_id, descs, count, 1,
        completed_out, err_idx_out, cycles_out, stall_cycles_out
    );
}

void litenpu_hal_sync_for_device(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
    g_sw_perf.cache_flushes += 1u;
}

void litenpu_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    (void)addr;
    (void)bytes;
    g_sw_perf.cache_flushes += 1u;
}

void litenpu_hal_get_perf(litenpu_hal_perf_t *perf_out)
{
    if (perf_out != NULL) {
        *perf_out = g_sw_perf;
    }
}

void litenpu_hal_reset_perf(void)
{
    litenpu_memset(&g_sw_perf, 0, sizeof(g_sw_perf));
    g_sw_sched_pending    = 0;
    g_sw_sched_table_base = 0u;
    g_sw_sched_status     = 0u;
    g_sw_cycles32         = 0u;
}

int32_t litenpu_hal_sched_get_pending(void)
{
    return g_sw_sched_pending;
}

void litenpu_hal_sched_set_pending(int32_t count)
{
    g_sw_sched_pending = (count < 0) ? 0 : count;
}

int32_t litenpu_hal_sched_add_pending(int32_t delta)
{
    int64_t next = (int64_t)g_sw_sched_pending + (int64_t)delta;
    if (next < 0) {
        next = 0;
    }
    if (next > 0x7FFFFFFF) {
        next = 0x7FFFFFFF;
    }
    g_sw_sched_pending = (int32_t)next;
    return g_sw_sched_pending;
}

uintptr_t litenpu_hal_sched_get_table_base(void)
{
    return g_sw_sched_table_base;
}

void litenpu_hal_sched_set_table_base(uintptr_t addr)
{
    g_sw_sched_table_base = addr;
}

uint32_t litenpu_hal_sched_get_status(void)
{
    return g_sw_sched_status;
}

void litenpu_hal_sched_set_status(uint32_t status_word)
{
    g_sw_sched_status = status_word;
}

uint32_t litenpu_hal_read_cycles32(void)
{
    g_sw_cycles32 += 1u;
    return g_sw_cycles32;
}
