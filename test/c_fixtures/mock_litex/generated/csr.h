/*
 * Static mock LiteX generated/csr.h for standalone RV32 freestanding compilation tests (v4 Phase 1B).
 */
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H

#include <stdint.h>

#define CSR_LITENPU_BASE                             0xf0008000UL
#define CSR_LITENPU_ENGINE_CAPS0_ADDR                (CSR_LITENPU_BASE + 0x00UL)
#define CSR_LITENPU_ENGINE_ADDR_SPACE_CFG_ADDR       (CSR_LITENPU_BASE + 0x5cUL)
#define CSR_LITENPU_ENGINE_BASE_REG0_LO_ADDR         (CSR_LITENPU_BASE + 0x60UL)
#define CSR_LITENPU_ENGINE_BASE_REG0_HI_ADDR         (CSR_LITENPU_BASE + 0x64UL)
#define CSR_LITENPU_ENGINE_DMA_TIMEOUT_CYCLES_ADDR   (CSR_LITENPU_BASE + 0xa0UL)
#define CSR_LITENPU_ENGINE_IRQ_STATUS_ADDR           (CSR_LITENPU_BASE + 0xa4UL)
#define CSR_LITENPU_ENGINE_IRQ_ENABLE_ADDR           (CSR_LITENPU_BASE + 0xa8UL)
#define CSR_LITENPU_ENGINE_TOPOLOGY_INFO_ADDR        (CSR_LITENPU_BASE + 0xacUL)
#define CSR_LITENPU_ENGINE_VRAM_BYTES_LO_ADDR        (CSR_LITENPU_BASE + 0xb0UL)
#define CSR_LITENPU_ENGINE_VRAM_BYTES_HI_ADDR        (CSR_LITENPU_BASE + 0xb4UL)
#define CSR_LITENPU_CMDQ_CTRL_ADDR                   (CSR_LITENPU_BASE + 0xb8UL)
#define CSR_LITENPU_CMDQ_STATUS_ADDR                 (CSR_LITENPU_BASE + 0xbcUL)
#define CSR_LITENPU_CMDQ_RING_BASE_LO_ADDR           (CSR_LITENPU_BASE + 0xc0UL)
#define CSR_LITENPU_CMDQ_RING_BASE_HI_ADDR           (CSR_LITENPU_BASE + 0xc4UL)
#define CSR_LITENPU_CMDQ_RING_ORDER_ADDR             (CSR_LITENPU_BASE + 0xc8UL)
#define CSR_LITENPU_CMDQ_WPTR_ADDR                   (CSR_LITENPU_BASE + 0xccUL)
#define CSR_LITENPU_CMDQ_RPTR_ADDR                   (CSR_LITENPU_BASE + 0xd0UL)
#define CSR_LITENPU_CMDQ_COMPLETED_SEQ_ADDR          (CSR_LITENPU_BASE + 0xd4UL)
#define CSR_LITENPU_CMDQ_ERR_IDX_ADDR                (CSR_LITENPU_BASE + 0xd8UL)

#define CSR_TIMER0_BASE                              0xf0003000UL
#define CSR_UART_BASE                                0xf0003800UL

static inline uint32_t litenpu_engine_caps0_read(void) { return 0x03080810u; }
static inline uint32_t litenpu_engine_caps1_read(void) { return 0x10101001u; }
static inline uint32_t litenpu_engine_dtype_mask_read(void) { return 0x6u; }
static inline uint32_t litenpu_engine_feature_mask_read(void) { return 0x3u; }
static inline uint32_t litenpu_engine_status_read(void) { return 0x2u; }
static inline uint32_t litenpu_engine_perf_cycles_read(void) { return 16u; }
static inline uint32_t litenpu_engine_perf_stall_cycles_read(void) { return 0u; }
static inline uint32_t litenpu_engine_irq_status_read(void) { return 0x1u; }
static inline void litenpu_engine_irq_status_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_engine_irq_enable_read(void) { return 0u; }
static inline void litenpu_engine_irq_enable_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_engine_topology_info_read(void) { return 0x00102060u; }
static inline uint32_t litenpu_engine_vram_bytes_lo_read(void) { return 0x10000000u; }
static inline uint32_t litenpu_engine_vram_bytes_hi_read(void) { return 0x00000000u; }
static inline void litenpu_engine_ctrl_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_flags_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_in_base_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_weight_base_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_epi_base_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_out_base_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_in_row_stride_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_out_row_stride_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_k_len_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_quant_cfg_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_in2_base_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_in2_stride_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_spatial_cfg_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_window_cfg_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_pad_zp_cfg_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_tile_coord_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_addr_space_cfg_write(uint32_t v) { (void)v; }
static inline void litenpu_engine_dma_timeout_cycles_write(uint32_t v) { (void)v; }

static inline void litenpu_cmdq_ctrl_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_cmdq_status_read(void) { return 0x2002u; }
static inline uint32_t litenpu_cmdq_ring_base_lo_read(void) { return 0u; }
static inline void litenpu_cmdq_ring_base_lo_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_cmdq_ring_base_hi_read(void) { return 0u; }
static inline void litenpu_cmdq_ring_base_hi_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_cmdq_ring_order_read(void) { return 16u; }
static inline void litenpu_cmdq_ring_order_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_cmdq_wptr_read(void) { return 0u; }
static inline void litenpu_cmdq_wptr_write(uint32_t v) { (void)v; }
static inline uint32_t litenpu_cmdq_rptr_read(void) { return 1u; }
static inline uint32_t litenpu_cmdq_completed_seq_read(void) { return 1u; }
static inline uint32_t litenpu_cmdq_err_idx_read(void) { return 0u; }

static inline uint32_t timer0_en_read(void) { return 1u; }
static inline void timer0_en_write(uint32_t v) { (void)v; }
static inline uint32_t timer0_reload_read(void) { return 0xFFFFFFFFu; }
static inline void timer0_reload_write(uint32_t v) { (void)v; }
static inline void timer0_load_write(uint32_t v) { (void)v; }
static inline void timer0_update_value_write(uint32_t v) { (void)v; }
static inline uint32_t timer0_value_read(void) { return 0xFFFFFF00u; }

static inline uint32_t uart_rxempty_read(void) { return 1u; }
static inline uint32_t uart_txfull_read(void) { return 0u; }
static inline uint32_t uart_rxtx_read(void) { return 0u; }
static inline void uart_rxtx_write(uint32_t v) { (void)v; }
static inline void uart_ev_pending_write(uint32_t v) { (void)v; }

#endif /* __GENERATED_CSR_H */
