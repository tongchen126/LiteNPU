/*
 * Static mock LiteX generated/csr.h for standalone RV32 freestanding compilation tests.
 */
#ifndef __GENERATED_CSR_H
#define __GENERATED_CSR_H

#include <stdint.h>

#define CSR_LITEXNN_BASE                     0xf0008000UL
#define CSR_LITEXNN_ENGINE_CAPS0_ADDR        (CSR_LITEXNN_BASE + 0x00UL)
#define CSR_LITEXNN_SCHED_PENDING_ADDR       (CSR_LITEXNN_BASE + 0x5cUL)
#define CSR_LITEXNN_SCHED_PENDING_SET_ADDR   (CSR_LITEXNN_BASE + 0x60UL)
#define CSR_LITEXNN_SCHED_PENDING_DELTA_ADDR (CSR_LITEXNN_BASE + 0x64UL)
#define CSR_LITEXNN_SCHED_TABLE_BASE_ADDR    (CSR_LITEXNN_BASE + 0x68UL)
#define CSR_LITEXNN_SCHED_STATUS_ADDR        (CSR_LITEXNN_BASE + 0x6cUL)
#define CSR_TIMER0_BASE                      0xf0003000UL
#define CSR_UART_BASE                        0xf0003800UL

static inline uint32_t litexnn_engine_caps0_read(void) { return 0x02080810u; }
static inline uint32_t litexnn_engine_caps1_read(void) { return 0x10101001u; }
static inline uint32_t litexnn_engine_dtype_mask_read(void) { return 0x6u; }
static inline uint32_t litexnn_engine_feature_mask_read(void) { return 0x3u; }
static inline uint32_t litexnn_engine_status_read(void) { return 0x2u; }
static inline uint32_t litexnn_engine_perf_cycles_read(void) { return 16u; }
static inline uint32_t litexnn_engine_perf_stall_cycles_read(void) { return 0u; }
static inline void litexnn_engine_ctrl_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_flags_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_in_base_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_weight_base_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_epi_base_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_out_base_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_in_row_stride_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_out_row_stride_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_k_len_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_quant_cfg_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_in2_base_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_in2_stride_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_spatial_cfg_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_window_cfg_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_pad_zp_cfg_write(uint32_t v) { (void)v; }
static inline void litexnn_engine_tile_coord_write(uint32_t v) { (void)v; }

static inline uint32_t litexnn_sched_pending_read(void) { return 0u; }
static inline void litexnn_sched_pending_set_write(uint32_t v) { (void)v; }
static inline void litexnn_sched_pending_delta_write(uint32_t v) { (void)v; }
static inline uint32_t litexnn_sched_table_base_read(void) { return 0x40040000u; }
static inline void litexnn_sched_table_base_write(uint32_t v) { (void)v; }
static inline uint32_t litexnn_sched_status_read(void) { return 0u; }
static inline void litexnn_sched_status_write(uint32_t v) { (void)v; }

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
