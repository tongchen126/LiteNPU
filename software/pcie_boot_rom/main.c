/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Auto-Running Onboard Boot Micro-Core ROM (`pcie_boot_rom.bin`) for LiteNPU
 * PCIe accelerator targets; external memory bring-up follows the generated CSR
 * map (no board-specific compile flags):
 *   1. Initializes the board UART (`115200 8N1`) and prints boot banner;
 *   2. Brings up external memory: when `CSR_MEM_STATUS_BASE` is present, polls
 *      the generic `mem_status.ready` CSR with a bounded timeout; otherwise when
 *      `CSR_SDRAM_BASE` is present, runs `sdram_init()` (`liblitedram`) to
 *      calibrate the board's DDR interface;
 *   3. Verifies `LiteNPUCore` ABI v3, feature mask, `HW_TOPOLOGY` (`mem_is_device_local == 1`,
 *      `phys_addr_bits == 48`), and synthesized `vram_bytes`;
 *   4. Executes an onboard `CommandRing v2` 0-ULP self-test in DDR VRAM exercising 64-bit
 *      `OP_SET_BASE` relocation registers, `SpaceID=7` On-Chip BRAM Scratchpad write+read,
 *      `INT8 GEMM` tile execution + 64-bit `RequantEpilogue`, `IRQ_FENCE=1`, `completed_seq`,
 *      and `W1C` `irq_status` clear;
 *   5. Resets/clears `LiteNPUCore` + `VRAMDMABridge` + `LitePCIeMSI` cleanly for Host PCIe
 *      takeover, reports System Monitor die temperature & VCCINT, and idles passively.
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <irq.h>
#include <libbase/uart.h>
#include <system.h>

/* `<liblitedram/sdram.h>` is only required for LiteDRAM targets exposing
 * `CSR_SDRAM_BASE`; generic memory-ready targets do not include it. */
#ifdef CSR_SDRAM_BASE
#include <liblitedram/sdram.h>
#endif

#include "litenpu_abi.h"
#include "litenpu_hal.h"

#ifndef MAIN_RAM_BASE
#define MAIN_RAM_BASE 0x40000000UL
#endif

/* LiteNPU CSR byte offsets within `CSR_LITENPU_BASE` (`0x00..0xD8`) */
#define REG_CAPS0_OFF              0x00u
#define REG_CAPS1_OFF              0x04u
#define REG_DTYPE_MASK_OFF         0x08u
#define REG_CTRL_OFF               0x0Cu
#define REG_STATUS_OFF             0x10u
#define REG_PERF_CYCLES_OFF        0x38u
#define REG_PERF_STALL_OFF         0x3Cu
#define REG_FEATURE_MASK_OFF       0x40u
#define REG_BASE_REG0_LO_OFF       0x60u
#define REG_DMA_TIMEOUT_OFF        0xA0u
#define REG_IRQ_STATUS_OFF         0xA4u
#define REG_IRQ_ENABLE_OFF         0xA8u
#define REG_TOPOLOGY_INFO_OFF      0xACu
#define REG_VRAM_BYTES_LO_OFF      0xB0u
#define REG_VRAM_BYTES_HI_OFF      0xB4u
#define REG_CMDQ_CTRL_OFF          0xB8u
#define REG_CMDQ_STATUS_OFF        0xBCu
#define REG_CMDQ_RING_BASE_LO_OFF  0xC0u
#define REG_CMDQ_RING_BASE_HI_OFF  0xC4u
#define REG_CMDQ_RING_ORDER_OFF    0xC8u
#define REG_CMDQ_WPTR_OFF          0xCCu
#define REG_CMDQ_RPTR_OFF          0xD0u
#define REG_CMDQ_COMPLETED_SEQ_OFF 0xD4u
#define REG_CMDQ_ERR_IDX_OFF       0xD8u

/* Self-test VRAM scratch layout (at +1 MiB in DDR VRAM, scrubbed after self-test) */
#define TEST_RING_ORDER        5u /* 32 descriptors = 2 KiB */
#define TEST_VRAM_SCRATCH_BASE 0x00100000ULL
#define TEST_VRAM_SCRATCH_SPAN 0x00060000UL
#define TEST_RING_VRAM_BASE    (TEST_VRAM_SCRATCH_BASE + 0x00000000ULL)
#define TEST_IN_SPACE_BASE     (TEST_VRAM_SCRATCH_BASE + 0x00010000ULL)
#define TEST_W_SPACE_BASE      (TEST_VRAM_SCRATCH_BASE + 0x00020000ULL)
#define TEST_OUT_SPACE_BASE    (TEST_VRAM_SCRATCH_BASE + 0x00030000ULL)
#define TEST_REF_VRAM_BASE     (TEST_VRAM_SCRATCH_BASE + 0x00040000ULL)

#define TEST_IN_REL_OFF        0x0040u
#define TEST_W1_REL_OFF        0x0000u
#define TEST_EPI1_REL_OFF      0x1000u
#define TEST_W2_REL_OFF        0x2000u
#define TEST_EPI2_REL_OFF      0x3000u
#define TEST_OUT_REL_OFF       0x0080u
#define TEST_ONCHIP_REL_OFF    0x0100u

#define POLL_LIMIT_CYCLES      20000000UL

/* Generic memory-ready poll bound (generous cold memory-controller calibration budget;
 * every iteration performs a volatile generated CSR read). */
#define MEM_READY_TIMEOUT_POLLS 50000000UL

/* System Monitor raw-code conversion: no board defaults. Every target with a System Monitor
 * (7-Series XADC: 12-bit, UltraScale(+) SYSMONE1/4: 10-bit) must export these into `generated/soc.h`
 * (copied from the upstream `xadc_hwmon_*` constants via the `soc/` System Monitor helper). */
#ifdef CSR_XADC_BASE
#if !defined(LITENPU_XADC_TEMP_SCALE)   || !defined(LITENPU_XADC_TEMP_OFFSET)     || \
    !defined(LITENPU_XADC_ADC_DIVISOR)  || !defined(LITENPU_XADC_VOLTAGE_SCALE)   || \
    !defined(LITENPU_XADC_VOLTAGE_DIVISOR)
#error "CSR_XADC_BASE is defined but generated/soc.h lacks LITENPU_XADC_{TEMP_SCALE,TEMP_OFFSET,ADC_DIVISOR,VOLTAGE_SCALE,VOLTAGE_DIVISOR}; export them from the board target via the soc/ System Monitor helper (copied from xadc_hwmon_*)."
#endif
#endif

#define PCIE_BOOT_MAGIC_BOOTING 0x4C4E4230u /* "LNB0" */
#define PCIE_BOOT_MAGIC_READY   0x4C4E5052u /* "LNPR" */
#define PCIE_BOOT_MAGIC_DDR_ERR 0x4C4E4544u /* "LNED" */
#define PCIE_BOOT_MAGIC_ST_ERR  0x4C4E4553u /* "LNES" */

static inline uint32_t litenpu_rd_at(uintptr_t base, uint32_t off)
{
    return *(volatile const uint32_t *)(base + (uintptr_t)off);
}

static inline void litenpu_wr_at(uintptr_t base, uint32_t off, uint32_t val)
{
    *(volatile uint32_t *)(base + (uintptr_t)off) = val;
}

static inline uint32_t litenpu_rd(uint32_t off)
{
    return litenpu_rd_at((uintptr_t)CSR_LITENPU_BASE, off);
}

static inline void litenpu_wr(uint32_t off, uint32_t val)
{
    litenpu_wr_at((uintptr_t)CSR_LITENPU_BASE, off, val);
}

static inline void set_boot_status_magic(uint32_t magic)
{
#ifdef CSR_CTRL_SCRATCH_ADDR
    ctrl_scratch_write(magic);
#else
    (void)magic;
#endif
}

static inline uint32_t select_final_boot_magic(int sdr_ok, int st_rc)
{
    if (sdr_ok && st_rc == 0) {
        return PCIE_BOOT_MAGIC_READY;
    }
    return (!sdr_ok) ? PCIE_BOOT_MAGIC_DDR_ERR : PCIE_BOOT_MAGIC_ST_ERR;
}

static inline volatile uint8_t *vram_cpu_ptr(uint64_t vram_off)
{
    return (volatile uint8_t *)((uintptr_t)MAIN_RAM_BASE + (uintptr_t)vram_off);
}

static void sync_caches_after_cpu_write(void)
{
    __asm__ volatile("fence rw, rw" ::: "memory");
    flush_cpu_dcache();
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
}

static void sync_caches_before_cpu_read(void)
{
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
    flush_cpu_dcache();
    __asm__ volatile("fence rw, rw" ::: "memory");
}

static void ref_gemm_tile(
    const int8_t                     *x,
    const int8_t                     *w_nk,
    const litenpu_channel_epilogue_t *epi,
    int8_t                           *y,
    uint32_t                          tm,
    uint32_t                          tn,
    uint32_t                          tk,
    int8_t                            out_zp,
    int8_t                            clamp_min,
    int8_t                            clamp_max)
{
    for (uint32_t m = 0u; m < tm; ++m) {
        for (uint32_t n = 0u; n < tn; ++n) {
            int32_t acc = 0;
            for (uint32_t k = 0u; k < tk; ++k) {
                acc += (int32_t)x[m * tk + k] * (int32_t)w_nk[n * tk + k];
            }
            /* Shared bit-exact 64-bit integer requantization helper (`litenpu_hal.h`). */
            y[m * tn + n] = litenpu_requantize_scalar(
                acc,
                epi[n].effective_bias,
                epi[n].mult,
                epi[n].rshift,
                out_zp,
                clamp_min,
                clamp_max
            );
        }
    }
}

static void pack_weight_tile(
    const int8_t   *w_nk,
    volatile int8_t *dst_packed,
    uint32_t        tn,
    uint32_t        tk,
    uint32_t        simd_k)
{
    uint32_t k_blocks = tk / simd_k;
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        for (uint32_t n = 0u; n < tn; ++n) {
            for (uint32_t ks = 0u; ks < simd_k; ++ks) {
                uint32_t k = kb * simd_k + ks;
                dst_packed[((kb * tn) + n) * simd_k + ks] = w_nk[n * tk + k];
            }
        }
    }
}

static void reset_litenpu_core_at(uintptr_t base)
{
    litenpu_wr_at(base, REG_IRQ_ENABLE_OFF, 0u);
    litenpu_wr_at(base, REG_CMDQ_CTRL_OFF, LITENPU_CMDQ_CTRL_ABORT);
    litenpu_wr_at(base, REG_CTRL_OFF, LITENPU_CTRL_SOFT_RESET);

    for (uint32_t poll = 0u; poll < POLL_LIMIT_CYCLES; ++poll) {
        uint32_t st  = litenpu_rd_at(base, REG_STATUS_OFF);
        uint32_t qst = litenpu_rd_at(base, REG_CMDQ_STATUS_OFF);
        if (((st & LITENPU_STATUS_BUSY) == 0u) &&
            ((qst & LITENPU_CMDQ_STATUS_BUSY) == 0u) &&
            ((qst & LITENPU_CMDQ_STATUS_IDLE) != 0u)) {
            break;
        }
    }

    for (uint32_t s = 0u; s < 8u; ++s) {
        litenpu_wr_at(base, REG_BASE_REG0_LO_OFF + (s * 8u),      0u);
        litenpu_wr_at(base, REG_BASE_REG0_LO_OFF + (s * 8u) + 4u, 0u);
    }
    litenpu_wr_at(base, REG_CMDQ_RING_BASE_LO_OFF, 0u);
    litenpu_wr_at(base, REG_CMDQ_RING_BASE_HI_OFF, 0u);
    litenpu_wr_at(base, REG_CMDQ_RING_ORDER_OFF, LITENPU_CMDQ_DEFAULT_RING_ORDER);
    litenpu_wr_at(base, REG_DMA_TIMEOUT_OFF, LITENPU_DMA_TIMEOUT_DEFAULT);
    litenpu_wr_at(base, REG_IRQ_STATUS_OFF, LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
}

static void reset_litenpu_for_host(void)
{
#ifdef CSR_LITENPU_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU_BASE);
#endif
#ifdef CSR_LITENPU1_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU1_BASE);
#endif
#ifdef CSR_LITENPU2_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU2_BASE);
#endif
#ifdef CSR_LITENPU3_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU3_BASE);
#endif
#ifdef CSR_LITENPU4_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU4_BASE);
#endif
#ifdef CSR_LITENPU5_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU5_BASE);
#endif
#ifdef CSR_LITENPU6_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU6_BASE);
#endif
#ifdef CSR_LITENPU7_BASE
    reset_litenpu_core_at((uintptr_t)CSR_LITENPU7_BASE);
#endif

#ifdef CSR_VRAM_DMA_BASE
    vram_dma_h2c_ctrl_write(1u << 1); /* abort/clear H2C */
    vram_dma_c2h_ctrl_write(1u << 1); /* abort/clear C2H */
    vram_dma_h2c_base_lo_write(0u);
    vram_dma_h2c_base_hi_write(0u);
    vram_dma_h2c_length_write(0u);
    vram_dma_c2h_base_lo_write(0u);
    vram_dma_c2h_base_hi_write(0u);
    vram_dma_c2h_length_write(0u);
#endif

#ifdef CSR_PCIE_DMA0_BASE
    pcie_dma0_writer_enable_write(0u);
    pcie_dma0_writer_table_loop_prog_n_write(0u);
    pcie_dma0_writer_table_reset_write(1u);
    pcie_dma0_reader_enable_write(0u);
    pcie_dma0_reader_table_loop_prog_n_write(0u);
    pcie_dma0_reader_table_reset_write(1u);
#endif

#ifdef CSR_PCIE_MSI_BASE
    pcie_msi_enable_write(0u);
#ifdef CSR_PCIE_MSI_CLEAR_ADDR
    pcie_msi_clear_write(0xFFFFFFFFu);
#endif
#endif
}

static void print_xadc_telemetry(void)
{
#ifdef CSR_XADC_BASE
    /* Raw code width and scaling come from the target (7-Series XADC: 12-bit, UltraScale(+) SYSMON: 10-bit). */
    uint32_t temp_raw   = xadc_temperature_read() & ((uint32_t)LITENPU_XADC_ADC_DIVISOR - 1u);
    uint32_t vccint_raw = xadc_vccint_read()      & ((uint32_t)LITENPU_XADC_VOLTAGE_DIVISOR - 1u);
    int32_t  temp_mc    = (int32_t)(((int64_t)temp_raw * (int64_t)LITENPU_XADC_TEMP_SCALE) /
                                    (int64_t)LITENPU_XADC_ADC_DIVISOR) -
                          (int32_t)LITENPU_XADC_TEMP_OFFSET;
    int32_t  temp_abs   = (temp_mc < 0) ? -temp_mc : temp_mc;
    int32_t  temp_c     = temp_mc / 1000;
    int32_t  temp_d1    = (temp_abs % 1000) / 100;
    uint32_t vccint_mv  = (uint32_t)(((uint64_t)vccint_raw * (uint64_t)LITENPU_XADC_VOLTAGE_SCALE) /
                                     (uint64_t)LITENPU_XADC_VOLTAGE_DIVISOR);

    printf("[PCIE-BOOT] XADC: TEMP=%s%" PRId32 ".%" PRId32 "C VCCINT=%" PRIu32 ".%03" PRIu32 "V\n",
        (temp_mc < 0 && temp_c == 0) ? "-" : "",
        temp_c,
        temp_d1,
        vccint_mv / 1000u,
        vccint_mv % 1000u);
#endif
}

static void print_pcie_phy_status(void)
{
#ifdef CSR_PCIE_PHY_LINK_STATUS_ADDR
    uint32_t lnk = pcie_phy_link_status_read();
#if !defined(CSR_PCIE_PHY_LINK_STATUS_STATUS_OFFSET) || !defined(CSR_PCIE_PHY_LINK_STATUS_STATUS_SIZE) || \
    !defined(CSR_PCIE_PHY_LINK_STATUS_RATE_OFFSET)   || !defined(CSR_PCIE_PHY_LINK_STATUS_RATE_SIZE)   || \
    !defined(CSR_PCIE_PHY_LINK_STATUS_WIDTH_OFFSET)  || !defined(CSR_PCIE_PHY_LINK_STATUS_WIDTH_SIZE)  || \
    !defined(CSR_PCIE_PHY_LINK_STATUS_LTSSM_OFFSET)  || !defined(CSR_PCIE_PHY_LINK_STATUS_LTSSM_SIZE)
#error "pcie_phy_link_status is present but generated/csr.h lacks CSR_PCIE_PHY_LINK_STATUS_{STATUS,RATE,WIDTH,LTSSM}_{OFFSET,SIZE}; the field layout differs per PHY (7-Series vs UltraScale+) and has no board default."
#endif
    /* Field layout is taken from the generated CSR header (7-Series: 1-bit rate/2-bit width; UltraScale+: 2/3 bits). */
    #define LNK_FIELD(name) \
        ((lnk >> CSR_PCIE_PHY_LINK_STATUS_##name##_OFFSET) & ((1u << CSR_PCIE_PHY_LINK_STATUS_##name##_SIZE) - 1u))
    uint32_t up    = LNK_FIELD(STATUS);
    uint32_t rate  = LNK_FIELD(RATE);
    uint32_t width = 1u << LNK_FIELD(WIDTH);
    uint32_t ltssm = LNK_FIELD(LTSSM);
    #undef LNK_FIELD
    printf("[PCIE-BOOT] PCIE_LINK: %s (Gen%u x%u, LTSSM=0x%02" PRIx32 ")\n",
        up ? "UP" : "DOWN/OFFLINE",
        (unsigned)(rate + 1u),
        (unsigned)width,
        ltssm);
#endif
}

#ifdef CSR_MEM_STATUS_BASE
static int wait_mem_status_ready(uint32_t timeout_polls)
{
    /* Poll the generated ready bit with a bounded, deterministic timeout. The
     * generated register-level accessor performs a volatile CSR read on every
     * iteration, so the loop cannot be optimized away. */
    for (uint32_t poll = 0u; poll < timeout_polls; ++poll) {
        if ((mem_status_ready_read() & 1u) != 0u) {
            return 1;
        }
    }
    return 0;
}
#endif

static int verify_csrs_and_run_selftest(void)
{
    uint32_t caps0     = litenpu_rd(REG_CAPS0_OFF);
    uint32_t caps1     = litenpu_rd(REG_CAPS1_OFF);
    uint32_t feat_mask = litenpu_rd(REG_FEATURE_MASK_OFF);
    uint32_t topo      = litenpu_rd(REG_TOPOLOGY_INFO_OFF);
    uint32_t vram_lo   = litenpu_rd(REG_VRAM_BYTES_LO_OFF);
    uint32_t vram_hi   = litenpu_rd(REG_VRAM_BYTES_HI_OFF);
    uint64_t vram_sz   = ((uint64_t)vram_hi << 32) | (uint64_t)vram_lo;

    uint32_t abi       = (caps0 >> 24) & 0xFFu;
    uint32_t simd_k    = (caps0 >> 16) & 0xFFu;
    uint32_t lanes_n   = (caps0 >>  8) & 0xFFu;
    uint32_t dma_bytes =  caps0        & 0xFFu;
    uint32_t tm        = (caps1 >> 24) & 0xFFu;
    uint32_t tn        = (caps1 >> 16) & 0xFFu;
    uint32_t tk        = (caps1 >>  8) & 0xFFu;

    uint32_t mem_local = (topo & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u;
    uint32_t addr_bits = (topo >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) & LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK;
    uint32_t q_depth   = (topo >> LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT)     & LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK;
    uint32_t onchip_kb = (topo >> LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT)      & LITENPU_TOPOLOGY_ONCHIP_KB_MASK;

    printf("[PCIE-BOOT] CAPS: ABI=%" PRIu32 " TILE=%" PRIu32 "x%" PRIu32 "x%" PRIu32
           " SIMD_K=%" PRIu32 " LANES_N=%" PRIu32 " DMA_B=%" PRIu32
           " FEAT=0x%02" PRIx32 " LOCAL=%" PRIu32 " ADDR_BITS=%" PRIu32
           " CMDQ=%" PRIu32 " ONCHIP=%" PRIu32 "KiB VRAM=%" PRIu32 "MiB\n",
        abi, tm, tn, tk, simd_k, lanes_n, dma_bytes,
        feat_mask, mem_local, addr_bits, q_depth, onchip_kb,
        (uint32_t)(vram_sz >> 20));

    uint64_t expected_vram = ((uint64_t)LITENPU_VRAM_BYTES_HI << 32) | (uint64_t)LITENPU_VRAM_BYTES_LO;
    if (abi != LITENPU_ABI_VERSION ||
        mem_local != 1u ||
        addr_bits != (uint32_t)LITENPU_PHYS_ADDR_BITS ||
        vram_sz != expected_vram ||
        tm == 0u || tn == 0u || tk == 0u ||
        tm > 64u || tn > 64u || tk > 64u ||
        simd_k == 0u || (tk % simd_k) != 0u) {
        printf("[PCIE-BOOT] CSR_CHECK: FAIL\n");
        return -1;
    }

    reset_litenpu_for_host();
    litenpu_memset((void *)vram_cpu_ptr(TEST_VRAM_SCRATCH_BASE), 0, TEST_VRAM_SCRATCH_SPAN);

    /* Reference buffers in calibrated DDR scratch (`TEST_REF_VRAM_BASE`, max 64x64 = 4 KiB each) */
    int8_t                     *x_ref    = (int8_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x00000ULL);
    int8_t                     *w1_ref   = (int8_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x01000ULL);
    int8_t                     *w2_ref   = (int8_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x02000ULL);
    int8_t                     *h_ref    = (int8_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x03000ULL);
    int8_t                     *y_ref    = (int8_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x04000ULL);
    litenpu_channel_epilogue_t *epi1_ref = (litenpu_channel_epilogue_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x05000ULL);
    litenpu_channel_epilogue_t *epi2_ref = (litenpu_channel_epilogue_t *)vram_cpu_ptr(TEST_REF_VRAM_BASE + 0x05800ULL);

    for (uint32_t i = 0u; i < tm * tk; ++i) {
        x_ref[i] = (int8_t)((int32_t)((i * 13u + 7u) % 97u) - 48);
    }
    for (uint32_t n = 0u; n < tn; ++n) {
        for (uint32_t k = 0u; k < tk; ++k) {
            w1_ref[n * tk + k] = (int8_t)((int32_t)((n * 11u + k * 5u + 3u) % 41u) - 20);
        }
        epi1_ref[n].effective_bias = (int32_t)(n * 37u) - 240;
        epi1_ref[n].mult           = 0x40000000 + (int32_t)(n * 0x00800000);
        epi1_ref[n].rshift         = 34u;
        epi1_ref[n].w_zp           = 0;
        epi1_ref[n].reserved[0]    = 0u;
        epi1_ref[n].reserved[1]    = 0u;
    }
    for (uint32_t n = 0u; n < tn; ++n) {
        for (uint32_t k = 0u; k < tn; ++k) {
            w2_ref[n * tn + k] = (int8_t)((int32_t)((n * 7u + k * 17u + 9u) % 37u) - 18);
        }
        epi2_ref[n].effective_bias = 180 - (int32_t)(n * 29u);
        epi2_ref[n].mult           = 0x48000000 - (int32_t)(n * 0x00400000);
        epi2_ref[n].rshift         = 33u;
        epi2_ref[n].w_zp           = 0;
        epi2_ref[n].reserved[0]    = 0u;
        epi2_ref[n].reserved[1]    = 0u;
    }

    const int8_t h_zp    = -5;
    const int8_t h_cmin  = -120;
    const int8_t h_cmax  = 120;
    const int8_t y_zp    = 9;
    const int8_t y_cmin  = -128;
    const int8_t y_cmax  = 127;
    const int    use_sc  = (onchip_kb > 0u) && ((TEST_ONCHIP_REL_OFF + (tm * tn)) <= (onchip_kb * 1024u));

    if (use_sc) {
        /* Two-tile pipeline: DDR VRAM (`SpaceID=3`) -> OnChip BRAM (`SpaceID=7`) -> DDR VRAM (`SpaceID=4`). */
        ref_gemm_tile(x_ref, w1_ref, epi1_ref, h_ref, tm, tn, tk, h_zp, h_cmin, h_cmax);
        ref_gemm_tile(h_ref, w2_ref, epi2_ref, y_ref, tm, tn, tn, y_zp, y_cmin, y_cmax);
    } else {
        ref_gemm_tile(x_ref, w1_ref, epi1_ref, y_ref, tm, tn, tk, y_zp, y_cmin, y_cmax);
    }

    /* Stage inputs, packed weights, epilogue tables, and sentinel output buffer in DDR VRAM */
    litenpu_memcpy((void *)vram_cpu_ptr(TEST_IN_SPACE_BASE + TEST_IN_REL_OFF), x_ref, tm * tk);
    pack_weight_tile(w1_ref, (volatile int8_t *)vram_cpu_ptr(TEST_W_SPACE_BASE + TEST_W1_REL_OFF), tn, tk, simd_k);
    litenpu_memcpy((void *)vram_cpu_ptr(TEST_W_SPACE_BASE + TEST_EPI1_REL_OFF), epi1_ref, tn * sizeof(litenpu_channel_epilogue_t));
    if (use_sc) {
        pack_weight_tile(w2_ref, (volatile int8_t *)vram_cpu_ptr(TEST_W_SPACE_BASE + TEST_W2_REL_OFF), tn, tn, simd_k);
        litenpu_memcpy((void *)vram_cpu_ptr(TEST_W_SPACE_BASE + TEST_EPI2_REL_OFF), epi2_ref, tn * sizeof(litenpu_channel_epilogue_t));
    }
    litenpu_memset((void *)vram_cpu_ptr(TEST_OUT_SPACE_BASE + TEST_OUT_REL_OFF), 0xA5, tm * tn);

    /* Build `CommandRing v2` descriptors in DDR VRAM */
    litenpu_hw_tile_desc_t *ring = (litenpu_hw_tile_desc_t *)vram_cpu_ptr(TEST_RING_VRAM_BASE);
    uint32_t                wptr = 0u;

    litenpu_hw_desc_init_set_base(&ring[wptr++], (uint8_t)LITENPU_SPACE_INPUT,   TEST_IN_SPACE_BASE,  0u);
    litenpu_hw_desc_init_set_base(&ring[wptr++], (uint8_t)LITENPU_SPACE_WEIGHTS, TEST_W_SPACE_BASE,   0u);
    litenpu_hw_desc_init_set_base(&ring[wptr++], (uint8_t)LITENPU_SPACE_OUTPUT,  TEST_OUT_SPACE_BASE, 0u);

    const uint32_t gemm_flags =
        LITENPU_FLAG_ACCUM_INIT |
        LITENPU_FLAG_ACCUM_OUT |
        LITENPU_FLAG_PER_CHANNEL |
        ((uint32_t)LITENPU_HW_OP_GEMM << 3) |
        ((uint32_t)LITENPU_DTYPE_INT8 << 8) |
        ((uint32_t)LITENPU_DTYPE_INT8 << 12) |
        ((uint32_t)LITENPU_DTYPE_INT8 << 24);

    if (use_sc) {
        litenpu_hw_tile_desc_t *d1 = &ring[wptr++];
        litenpu_memset(d1, 0, sizeof(*d1));
        d1->flags          = gemm_flags;
        d1->in_base        = TEST_IN_REL_OFF;
        d1->weight_base    = TEST_W1_REL_OFF;
        d1->epi_base       = TEST_EPI1_REL_OFF;
        d1->out_base       = TEST_ONCHIP_REL_OFF;
        d1->in_row_stride  = tk;
        d1->out_row_stride = tn;
        d1->k_len          = tk;
        d1->quant_cfg      = ((uint32_t)(uint8_t)h_zp) |
                             (((uint32_t)(uint8_t)h_cmin) << 8) |
                             (((uint32_t)(uint8_t)h_cmax) << 16);
        d1->addr_space_cfg = litenpu_pack_addr_space_cfg(
            (uint8_t)LITENPU_SPACE_INPUT,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_ONCHIP,
            0u, 0u,
            0u, 0u,
            (uint8_t)LITENPU_DESC_OP_TILE
        );

        litenpu_hw_tile_desc_t *d2 = &ring[wptr++];
        litenpu_memset(d2, 0, sizeof(*d2));
        d2->flags          = gemm_flags;
        d2->in_base        = TEST_ONCHIP_REL_OFF;
        d2->weight_base    = TEST_W2_REL_OFF;
        d2->epi_base       = TEST_EPI2_REL_OFF;
        d2->out_base       = TEST_OUT_REL_OFF;
        d2->in_row_stride  = tn;
        d2->out_row_stride = tn;
        d2->k_len          = tn;
        d2->quant_cfg      = ((uint32_t)(uint8_t)y_zp) |
                             (((uint32_t)(uint8_t)y_cmin) << 8) |
                             (((uint32_t)(uint8_t)y_cmax) << 16);
        d2->addr_space_cfg = litenpu_pack_addr_space_cfg(
            (uint8_t)LITENPU_SPACE_ONCHIP,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_OUTPUT,
            0u, 0u,
            1u, /* IRQ_FENCE = 1 */
            0u,
            (uint8_t)LITENPU_DESC_OP_TILE
        );
    } else {
        litenpu_hw_tile_desc_t *d1 = &ring[wptr++];
        litenpu_memset(d1, 0, sizeof(*d1));
        d1->flags          = gemm_flags;
        d1->in_base        = TEST_IN_REL_OFF;
        d1->weight_base    = TEST_W1_REL_OFF;
        d1->epi_base       = TEST_EPI1_REL_OFF;
        d1->out_base       = TEST_OUT_REL_OFF;
        d1->in_row_stride  = tk;
        d1->out_row_stride = tn;
        d1->k_len          = tk;
        d1->quant_cfg      = ((uint32_t)(uint8_t)y_zp) |
                             (((uint32_t)(uint8_t)y_cmin) << 8) |
                             (((uint32_t)(uint8_t)y_cmax) << 16);
        d1->addr_space_cfg = litenpu_pack_addr_space_cfg(
            (uint8_t)LITENPU_SPACE_INPUT,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_WEIGHTS,
            (uint8_t)LITENPU_SPACE_OUTPUT,
            0u, 0u,
            1u, /* IRQ_FENCE = 1 */
            0u,
            (uint8_t)LITENPU_DESC_OP_TILE
        );
    }

    sync_caches_after_cpu_write();

    /* Configure `CommandRing v2` & ring `wptr` doorbell (`irq_enable = 0` so zero premature MSI) */
    litenpu_wr(REG_IRQ_ENABLE_OFF, 0u);
    litenpu_wr(REG_IRQ_STATUS_OFF, LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT);
    litenpu_wr(REG_CMDQ_RING_BASE_LO_OFF, (uint32_t)(TEST_RING_VRAM_BASE & 0xFFFFFFFFULL));
    litenpu_wr(REG_CMDQ_RING_BASE_HI_OFF, (uint32_t)((TEST_RING_VRAM_BASE >> 32) & 0xFFFFFFFFULL));
    litenpu_wr(REG_CMDQ_RING_ORDER_OFF, TEST_RING_ORDER);
    litenpu_wr(REG_CMDQ_WPTR_OFF, wptr);

    int timed_out = 1;
    for (uint32_t poll = 0u; poll < POLL_LIMIT_CYCLES; ++poll) {
        uint32_t qst = litenpu_rd(REG_CMDQ_STATUS_OFF);
        if ((qst & LITENPU_CMDQ_STATUS_ERR) != 0u) {
            printf("[PCIE-BOOT] CMDQ_ERR: qst=0x%08" PRIx32 " err_idx=%" PRIu32 "\n",
                qst, litenpu_rd(REG_CMDQ_ERR_IDX_OFF));
            return -2;
        }
        if (((qst & LITENPU_CMDQ_STATUS_BUSY) == 0u) &&
            ((qst & LITENPU_CMDQ_STATUS_IDLE) != 0u) &&
            (litenpu_rd(REG_CMDQ_RPTR_OFF) == wptr)) {
            timed_out = 0;
            break;
        }
    }
    if (timed_out) {
        printf("[PCIE-BOOT] CMDQ_TIMEOUT: rptr=%" PRIu32 "/%" PRIu32 " qst=0x%08" PRIx32 "\n",
            litenpu_rd(REG_CMDQ_RPTR_OFF), wptr, litenpu_rd(REG_CMDQ_STATUS_OFF));
        return -3;
    }

    /* Verify `OP_SET_BASE` CSR readback, `completed_seq`, `irq_status` `FENCE_DONE`, and `W1C` clear */
    uint32_t seq      = litenpu_rd(REG_CMDQ_COMPLETED_SEQ_OFF);
    uint32_t irq_st   = litenpu_rd(REG_IRQ_STATUS_OFF);
    uint32_t b3_lo    = litenpu_rd(REG_BASE_REG0_LO_OFF + (uint32_t)LITENPU_SPACE_INPUT * 8u);
    uint32_t b1_lo    = litenpu_rd(REG_BASE_REG0_LO_OFF + (uint32_t)LITENPU_SPACE_WEIGHTS * 8u);
    uint32_t b4_lo    = litenpu_rd(REG_BASE_REG0_LO_OFF + (uint32_t)LITENPU_SPACE_OUTPUT * 8u);
    uint32_t hw_cyc   = litenpu_rd(REG_PERF_CYCLES_OFF);
    uint32_t hw_stall = litenpu_rd(REG_PERF_STALL_OFF);

    if (seq != 1u ||
        (irq_st & LITENPU_IRQ_FENCE_DONE) == 0u ||
        (irq_st & LITENPU_IRQ_ERR_HALT) != 0u ||
        b3_lo != (uint32_t)TEST_IN_SPACE_BASE ||
        b1_lo != (uint32_t)TEST_W_SPACE_BASE ||
        b4_lo != (uint32_t)TEST_OUT_SPACE_BASE) {
        printf("[PCIE-BOOT] FENCE_OR_BASE_MISMATCH: seq=%" PRIu32 " irq_st=0x%" PRIx32
               " b1=0x%" PRIx32 " b3=0x%" PRIx32 " b4=0x%" PRIx32 "\n",
            seq, irq_st, b1_lo, b3_lo, b4_lo);
        return -4;
    }

    litenpu_wr(REG_IRQ_STATUS_OFF, LITENPU_IRQ_FENCE_DONE);
    if ((litenpu_rd(REG_IRQ_STATUS_OFF) & (LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT)) != 0u) {
        printf("[PCIE-BOOT] W1C_CLEAR_FAIL: irq_st=0x%" PRIx32 "\n", litenpu_rd(REG_IRQ_STATUS_OFF));
        return -5;
    }

    /* Verify 0-ULP output tensor bytes in DDR VRAM */
    sync_caches_before_cpu_read();
    const volatile int8_t *y_hw = (const volatile int8_t *)vram_cpu_ptr(TEST_OUT_SPACE_BASE + TEST_OUT_REL_OFF);
    uint32_t               mism = 0u;
    for (uint32_t i = 0u; i < tm * tn; ++i) {
        int8_t got = y_hw[i];
        int8_t exp = y_ref[i];
        if (got != exp) {
            if (mism == 0u) {
                printf("[PCIE-BOOT] ULP_MISMATCH idx=%" PRIu32 " got=%d exp=%d\n",
                    i, (int)got, (int)exp);
            }
            ++mism;
        }
    }

    /* Scrub self-test DDR VRAM region and restore pristine hardware state for Host PCIe takeover */
    litenpu_memset((void *)vram_cpu_ptr(TEST_VRAM_SCRATCH_BASE), 0, TEST_VRAM_SCRATCH_SPAN);
    sync_caches_after_cpu_write();
    reset_litenpu_for_host();

    if (mism != 0u) {
        printf("[PCIE-BOOT] SELFTEST: FAIL (%" PRIu32 " mismatches)\n", mism);
        return -6;
    }

    printf("[PCIE-BOOT] CMDQ_V2_RUN: descs=%" PRIu32 " onchip=%s cycles=%" PRIu32 " stalls=%" PRIu32 "\n",
        wptr, use_sc ? "USED" : "BYPASSED", hw_cyc, hw_stall);
    return 0;
}

__attribute__((__used__)) int main(void)
{
#ifdef CONFIG_CPU_HAS_INTERRUPT
    irq_setmask(0);
    irq_setie(0);
#endif
#ifdef CSR_UART_BASE
    uart_init();
#endif
    set_boot_status_magic(PCIE_BOOT_MAGIC_BOOTING);

    printf("\n[PCIE-BOOT] LiteNPU PCIe Boot Micro-Core\n");
    print_pcie_phy_status();

    int sdr_ok = 1;
#ifdef CSR_MEM_STATUS_BASE
    /* Generic memory-ready handshake takes precedence when exposed by the SoC:
     * `mem_status.ready` asserts only after external memory initialization /
     * calibration and its interconnect resets are released. On timeout leave
     * `sdr_ok = 0` so the self-test is skipped and DDR_ERR magic is published. */
    sdr_ok = wait_mem_status_ready(MEM_READY_TIMEOUT_POLLS);
    printf("[PCIE-BOOT] MEM_READY: %s\n", sdr_ok ? "PASS" : "TIMEOUT");
#else
#ifdef CSR_SDRAM_BASE
    /* LiteDRAM PHY pull-in calibration path (generated CSR map has CSR_SDRAM_BASE). */
    sdr_ok = sdram_init();
    printf("[PCIE-BOOT] SDRAM_INIT: %s\n", sdr_ok ? "PASS" : "FAIL");
#endif
#endif

    int st_rc = -1;
    if (sdr_ok) {
        st_rc = verify_csrs_and_run_selftest();
    }
    if (!sdr_ok || st_rc != 0) {
        reset_litenpu_for_host();
    }

    print_xadc_telemetry();
    print_pcie_phy_status();

    uint32_t final_magic = select_final_boot_magic(sdr_ok, st_rc);
    if (sdr_ok && st_rc == 0) {
        printf("[PCIE-BOOT] SELFTEST: PASS (0-ULP, magic=0x%08" PRIx32 ") — READY FOR HOST PCIE\n",
            final_magic);
    } else {
        printf("[PCIE-BOOT] SELFTEST: FAIL (sdr_ok=%d rc=%d)\n", sdr_ok, st_rc);
    }
#ifdef CSR_UART_BASE
    uart_sync();
#endif
    /* Publish final status magic only after UART flush, right before cpu_rst self-park. */
    set_boot_status_magic(final_magic);
#if defined(CSR_CTRL_RESET_ADDR) && defined(CSR_CTRL_RESET_CPU_RST_OFFSET)
    ctrl_reset_write(1u << CSR_CTRL_RESET_CPU_RST_OFFSET);
#endif

    for (;;) {
        __asm__ volatile("nop");
    }
    return 0;
}
