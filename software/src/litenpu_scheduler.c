/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Persistent VexRiscv / Host C99/C11 Dynamic Model Job Scheduler & Framed "LXSL"
 * Runtime Control Server (Zero-Malloc).
 */

#include <stdarg.h>
#include <stddef.h>

#include "litenpu_scheduler.h"

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    define LITENPU_SCHED_HAS_CSR 1
#    include <generated/csr.h>
#  endif
#  if __has_include(<generated/soc.h>)
#    include <generated/soc.h>
#  endif
#  if __has_include(<libbase/uart.h>)
#    define LITENPU_SCHED_HAS_LIBBASE_UART 1
#    include <libbase/uart.h>
#  endif
#endif

#if (LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO) && !defined(LITENPU_SCHED_HAS_LIBBASE_UART) && \
    !(defined(LITENPU_SCHED_HAS_CSR) && defined(CSR_UART_BASE)) && \
    defined(__STDC_HOSTED__) && (__STDC_HOSTED__ == 1)
#  include <stdio.h>
#  define LITENPU_SCHED_HAS_HOST_STDIO 1
#endif

#define LITENPU_SCHED_MAX_CAPACITY     65536u
#define LITENPU_SCHED_RX_BLOCK_TIMEOUT 2000000u
#define LITENPU_SCHED_MAX_READ_MEM     1024u

/* Zero-Malloc Debug Formatter & Bottleneck Diagnostics (`LITENPU_SCHED_DEBUG`) ----------------- */

int litenpu_sched_debug_level(void)
{
    return (int)LITENPU_SCHED_DEBUG;
}

void litenpu_sched_set_log_putc(litenpu_scheduler_t *sched, litenpu_uart_putc_fn log_putc)
{
    if (sched != NULL) {
        sched->log_putc = log_putc;
    }
}

void litenpu_sched_reset(litenpu_scheduler_t *sched)
{
    if (sched != NULL) {
        litenpu_memset(sched, 0, sizeof(*sched));
    }
}

#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO

static void sched_noop_putc(uint8_t ch)
{
    (void)ch;
}

static void sched_log_emit_char(const litenpu_scheduler_t *sched, char ch)
{
    if (sched != NULL && sched->log_putc != NULL) {
        sched->log_putc((uint8_t)ch);
        return;
    }
#if defined(LITENPU_SCHED_HAS_LIBBASE_UART)
#  if defined(CSR_UART_BASE)
    if (ch == '\n') {
        uart_write('\r');
    }
    uart_write(ch);
#  else
    (void)ch;
#  endif
#elif defined(LITENPU_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
    if (ch == '\n') {
        while (uart_txfull_read()) {
        }
        uart_rxtx_write((uint32_t)'\r');
    }
    while (uart_txfull_read()) {
    }
    uart_rxtx_write((uint32_t)(uint8_t)ch);
#elif defined(LITENPU_SCHED_HAS_HOST_STDIO)
    (void)putchar((int)(uint8_t)ch);
#else
    (void)ch;
#endif
}

static void sched_log_flush(const litenpu_scheduler_t *sched)
{
    if (sched != NULL && sched->log_putc != NULL) {
        return;
    }
#if defined(LITENPU_SCHED_HAS_LIBBASE_UART)
#  if defined(CSR_UART_BASE)
    uart_sync();
#  endif
#elif defined(LITENPU_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
#  if defined(CSR_UART_TXEMPTY_ADDR)
    while (!uart_txempty_read()) {
    }
#  else
    while (uart_txfull_read()) {
    }
#  endif
#elif defined(LITENPU_SCHED_HAS_HOST_STDIO)
    (void)fflush(stdout);
#endif
}

static void sched_log_emit_str(const litenpu_scheduler_t *sched, const char *s)
{
    const char *p = (s != NULL) ? s : "(null)";
    while (*p != '\0') {
        sched_log_emit_char(sched, *p++);
    }
}

static void sched_log_emit_uint(
    const litenpu_scheduler_t *sched,
    unsigned long              val,
    unsigned                   base,
    unsigned                   width,
    char                       pad_ch)
{
    char     buf[24];
    unsigned len = 0u;
    if (val == 0UL) {
        buf[len++] = '0';
    } else {
        while (val > 0UL && len < sizeof(buf)) {
            unsigned d = (unsigned)(val % base);
            buf[len++] = (char)((d < 10u) ? ('0' + d) : ('a' + (d - 10u)));
            val /= base;
        }
    }
    while (len < width) {
        sched_log_emit_char(sched, pad_ch);
        width--;
    }
    while (len > 0u) {
        sched_log_emit_char(sched, buf[--len]);
    }
}

static void sched_log_printf(const litenpu_scheduler_t *sched, const char *fmt, ...)
{
    if (fmt == NULL) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    while (*fmt != '\0') {
        if (*fmt != '%') {
            sched_log_emit_char(sched, *fmt++);
            continue;
        }
        fmt++;
        if (*fmt == '%') {
            sched_log_emit_char(sched, *fmt++);
            continue;
        }
        char pad_ch = ' ';
        if (*fmt == '0') {
            pad_ch = '0';
            fmt++;
        }
        unsigned width = 0u;
        while (*fmt >= '0' && *fmt <= '9') {
            width = (width * 10u) + (unsigned)(*fmt - '0');
            fmt++;
        }
        int is_long = 0;
        if (*fmt == 'l') {
            is_long = 1;
            fmt++;
        }
        char spec = *fmt;
        if (spec == '\0') {
            break;
        }
        fmt++;
        switch (spec) {
        case 'c': {
            char c = (char)va_arg(ap, int);
            sched_log_emit_char(sched, c);
            break;
        }
        case 's': {
            const char *s = va_arg(ap, const char *);
            sched_log_emit_str(sched, s);
            break;
        }
        case 'd': {
            long sv = is_long ? va_arg(ap, long) : (long)va_arg(ap, int);
            unsigned long uv;
            if (sv < 0L) {
                sched_log_emit_char(sched, '-');
                uv = (unsigned long)(-(sv + 1L)) + 1UL;
                if (width > 0u) {
                    width--;
                }
            } else {
                uv = (unsigned long)sv;
            }
            sched_log_emit_uint(sched, uv, 10u, width, pad_ch);
            break;
        }
        case 'u': {
            unsigned long uv = is_long ? va_arg(ap, unsigned long) : (unsigned long)va_arg(ap, unsigned int);
            sched_log_emit_uint(sched, uv, 10u, width, pad_ch);
            break;
        }
        case 'x': {
            unsigned long uv = is_long ? va_arg(ap, unsigned long) : (unsigned long)va_arg(ap, unsigned int);
            sched_log_emit_uint(sched, uv, 16u, width, pad_ch);
            break;
        }
        default:
            sched_log_emit_char(sched, '%');
            sched_log_emit_char(sched, spec);
            break;
        }
    }
    va_end(ap);
}

static unsigned long sched_clamp_u64_to_ul(uint64_t val)
{
    if (sizeof(unsigned long) == 4u && val > 0xFFFFFFFFULL) {
        return 0xFFFFFFFFUL;
    }
    return (unsigned long)val;
}

static uint32_t sched_pct_tenths(uint64_t part, uint64_t total)
{
    if (total == 0ULL || part == 0ULL) {
        return 0u;
    }
    if (part >= total) {
        return 1000u;
    }
    while (total > 0x003FFFFFULL) {
        part  >>= 1;
        total >>= 1;
    }
    if (total == 0ULL) {
        return 0u;
    }
    uint32_t p32 = (uint32_t)part;
    uint32_t t32 = (uint32_t)total;
    return (p32 * 1000u + (t32 >> 1)) / t32;
}

static const char *sched_rc_name(int rc)
{
    switch (rc) {
    case LITENPU_OK:                    return "OK";
    case LITENPU_ERR_NULL_PTR:          return "NULL_PTR";
    case LITENPU_ERR_ALIGNMENT:         return "ALIGNMENT";
    case LITENPU_ERR_BAD_MAGIC:         return "BAD_MAGIC";
    case LITENPU_ERR_BAD_ABI:           return "BAD_ABI";
    case LITENPU_ERR_PKG_TRUNCATED:     return "PKG_TRUNCATED";
    case LITENPU_ERR_CRC_MISMATCH:      return "CRC_MISMATCH";
    case LITENPU_ERR_ARENA_TOO_SMALL:   return "ARENA_TOO_SMALL";
    case LITENPU_ERR_HW_CAPS_MISMATCH:  return "HW_CAPS_MISMATCH";
    case LITENPU_ERR_UNSUPPORTED_OP:    return "UNSUPPORTED_OP";
    case LITENPU_ERR_UNSUPPORTED_DTYPE: return "UNSUPPORTED_DTYPE";
    case LITENPU_ERR_HAL_DMA:           return "HAL_DMA";
    case LITENPU_ERR_HAL_CFG:           return "HAL_CFG";
    case LITENPU_ERR_HAL_TIMEOUT:       return "HAL_TIMEOUT";
    case LITENPU_ERR_BOUNDS:            return "BOUNDS";
    case LITENPU_ERR_IO:                return "IO";
    case LITENPU_ERR_JOB_TABLE_FULL:    return "JOB_TABLE_FULL";
    case LITENPU_ERR_JOB_NOT_FOUND:     return "JOB_NOT_FOUND";
    case LITENPU_ERR_JOB_BUSY:          return "JOB_BUSY";
    case LITENPU_ERR_INVALID_ARG:       return "INVALID_ARG";
    default:                            return "ERR";
    }
}

static const char *sched_classify_bottleneck(
    uint64_t e2e_cyc,
    uint64_t hw_cyc,
    uint64_t stall_cyc,
    uint64_t im2col_cyc,
    uint64_t cpu_op_cyc,
    uint64_t compact_cyc,
    uint64_t sync_cyc,
    uint64_t mmio_cyc)
{
    if (e2e_cyc == 0ULL && hw_cyc == 0ULL) {
        return "NONE";
    }
    uint64_t hw_comp_cyc = (hw_cyc > stall_cyc) ? (hw_cyc - stall_cyc) : 0ULL;
    const char *best_tag = "HW_COMPUTE";
    uint64_t    best_val = hw_comp_cyc;

    if (stall_cyc > best_val) {
        best_val = stall_cyc;
        best_tag = "DRAM_STALL";
    }
    if (im2col_cyc > best_val) {
        best_val = im2col_cyc;
        best_tag = "CPU_IM2COL";
    }
    if (cpu_op_cyc > best_val) {
        best_val = cpu_op_cyc;
        best_tag = "CPU_FALLBACK";
    }
    if (sync_cyc > best_val) {
        best_val = sync_cyc;
        best_tag = "CACHE_SYNC";
    }
    if (compact_cyc > best_val) {
        best_val = compact_cyc;
        best_tag = "CPU_COMPACT";
    }
    if (mmio_cyc > best_val) {
        best_val = mmio_cyc;
        best_tag = "CPU_DISPATCH";
    }
    return best_tag;
}

#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_PROFILE
static const char *sched_op_name(uint8_t op_type)
{
    switch (op_type) {
    case LITENPU_OP_NOP:               return "NOP";
    case LITENPU_OP_GEMM:              return "GEMM";
    case LITENPU_OP_CONV2D:            return "CONV2D";
    case LITENPU_OP_DEPTHWISE_CONV2D:  return "DWCONV2D";
    case LITENPU_OP_CONV_TRANSPOSE2D:  return "CONV_T2D";
    case LITENPU_OP_BATCHED_MATMUL:    return "BMM";
    case LITENPU_OP_QUANTIZE_INPUT:    return "QUANT_IN";
    case LITENPU_OP_DEQUANTIZE_OUTPUT: return "DEQUANT_OUT";
    case LITENPU_OP_MAXPOOL2D:         return "MAXPOOL2D";
    case LITENPU_OP_AVGPOOL2D:         return "AVGPOOL2D";
    case LITENPU_OP_GLOBAL_AVGPOOL2D:  return "GLOBAL_AVGPOOL";
    case LITENPU_OP_FLATTEN_RESHAPE:   return "FLATTEN";
    case LITENPU_OP_ELEMWISE_ADD:      return "ADD";
    case LITENPU_OP_ARGMAX:            return "ARGMAX";
    case LITENPU_OP_SOFTMAX_FP32:      return "SOFTMAX";
    case LITENPU_OP_ELEMWISE_MUL:      return "MUL";
    case LITENPU_OP_LUT_ACT:           return "LUT_ACT";
    case LITENPU_OP_CONCAT:            return "CONCAT";
    case LITENPU_OP_SLICE:             return "SLICE";
    case LITENPU_OP_RESIZE_NEAREST:    return "RESIZE_NN";
    case LITENPU_OP_PAD:               return "PAD";
    case LITENPU_OP_TRANSPOSE_2D:      return "TRANSPOSE";
    case LITENPU_OP_LAYERNORM:         return "LAYERNORM";
    case LITENPU_OP_RMSNORM:           return "RMSNORM";
    case LITENPU_OP_GATHER:            return "GATHER";
    case LITENPU_OP_GLOBAL_MAXPOOL2D:  return "GLOBAL_MAXPOOL";
    case LITENPU_OP_RESIZE_BILINEAR:   return "RESIZE_BILIN";
    case LITENPU_OP_DEPTH_TO_SPACE:    return "DEPTH_TO_SPACE";
    case LITENPU_OP_GROUPNORM:         return "GROUPNORM";
    case LITENPU_OP_REDUCE_OP:         return "REDUCE";
    case LITENPU_OP_WHERE_SELECT:      return "WHERE_SELECT";
    case LITENPU_OP_PRELU:             return "PRELU";
    default:                           return "UNKNOWN";
    }
}

static void sched_log_layers_prof(const litenpu_scheduler_t *sched)
{
    const litenpu_context_t *ctx = &sched->model_ctx;
    if (ctx->hdr == NULL || ctx->layers == NULL) {
        return;
    }
    uint32_t count = ctx->last_stats.profiled_layers;
    for (uint32_t l = 0u; l < count; ++l) {
        const litenpu_layer_desc_t *ly = &ctx->layers[l];
        const litenpu_layer_prof_t *pr = &sched->layer_prof[l];
        if (ly->op_type == (uint8_t)LITENPU_OP_NOP) {
            continue;
        }

        if ((ly->flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u) {
            uint32_t m_log = (uint32_t)ly->out_h * (uint32_t)ly->out_w;
            uint32_t n_log = (uint32_t)ly->out_c;
            uint32_t k_log = (uint32_t)ly->in_c;
            if (ly->op_type == (uint8_t)LITENPU_OP_CONV2D) {
                uint32_t kh = (uint32_t)((ly->kernel_packed >> 12) & 0x0Fu) |
                              ((((uint32_t)ly->reserved1 >> 7) & 1u) << 4);
                uint32_t kw = (uint32_t)((ly->kernel_packed >> 8)  & 0x0Fu) |
                              ((((uint32_t)ly->reserved1 >> 6) & 1u) << 4);
                uint32_t gr = (uint32_t)ly->reserved3 | ((uint32_t)ly->reserved4 << 8);
                if (gr == 0u) {
                    gr = 1u;
                }
                k_log = kh * kw * ((uint32_t)ly->in_c / gr);
            } else if (ly->op_type == (uint8_t)LITENPU_OP_DEPTHWISE_CONV2D) {
                uint32_t kh = (uint32_t)((ly->kernel_packed >> 12) & 0x0Fu) |
                              ((((uint32_t)ly->reserved1 >> 7) & 1u) << 4);
                uint32_t kw = (uint32_t)((ly->kernel_packed >> 8)  & 0x0Fu) |
                              ((((uint32_t)ly->reserved1 >> 6) & 1u) << 4);
                k_log = kh * kw;
            }
            uint64_t log_macs = (uint64_t)m_log * (uint64_t)n_log * (uint64_t)k_log;
            uint64_t pad_macs = (uint64_t)ly->m_padded * (uint64_t)ly->n_padded * (uint64_t)ly->k_padded;
            uint32_t util_p   = sched_pct_tenths(log_macs, pad_macs);
            uint32_t st_p     = sched_pct_tenths(pr->hw_stall_cycles, pr->hw_cycles);

            sched_log_printf(
                sched,
                "[SCHED]   layer[%u] op=%s(HW) shape=%ux%ux%u->%ux%ux%u "
                "mnk=%ux%ux%u(pad=%ux%ux%u,util=%u.%u%%) tiles=%u "
                "cyc=%lu hw=%lu stall=%lu(%u.%u%%) im2col=%lu compact=%lu sync=%lu\n",
                (unsigned)l,
                sched_op_name(ly->op_type),
                (unsigned)ly->in_h, (unsigned)ly->in_w, (unsigned)ly->in_c,
                (unsigned)ly->out_h, (unsigned)ly->out_w, (unsigned)ly->out_c,
                (unsigned)m_log, (unsigned)n_log, (unsigned)k_log,
                (unsigned)ly->m_padded, (unsigned)ly->n_padded, (unsigned)ly->k_padded,
                (unsigned)(util_p / 10u), (unsigned)(util_p % 10u),
                (unsigned)pr->tile_dispatches,
                (unsigned long)pr->total_cycles,
                (unsigned long)pr->hw_cycles,
                (unsigned long)pr->hw_stall_cycles,
                (unsigned)(st_p / 10u), (unsigned)(st_p % 10u),
                (unsigned long)pr->im2col_cycles,
                (unsigned long)pr->compact_cycles,
                (unsigned long)pr->cache_sync_cycles
            );
        } else {
            const char *mode_str =
                (ly->op_type == (uint8_t)LITENPU_OP_FLATTEN_RESHAPE &&
                 (ly->flags & LITENPU_LAYER_FLAG_IN_PLACE_ALIAS) != 0u &&
                 ly->in_arena_off == ly->out_arena_off &&
                 ((ly->out_dtype & LITENPU_LAYER_SPACE_IN_ONCHIP) != 0u) ==
                 ((ly->out_dtype & LITENPU_LAYER_SPACE_OUT_ONCHIP) != 0u))
                ? "ALIAS"
                : "CPU";
            sched_log_printf(
                sched,
                "[SCHED]   layer[%u] op=%s(%s) shape=%ux%ux%u->%ux%ux%u cyc=%lu cpu_op=%lu sync=%lu\n",
                (unsigned)l,
                sched_op_name(ly->op_type),
                mode_str,
                (unsigned)ly->in_h, (unsigned)ly->in_w, (unsigned)ly->in_c,
                (unsigned)ly->out_h, (unsigned)ly->out_w, (unsigned)ly->out_c,
                (unsigned long)pr->total_cycles,
                (unsigned long)pr->cpu_op_cycles,
                (unsigned long)pr->cache_sync_cycles
            );
        }
    }
}
#endif /* LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_PROFILE */

#define SCHED_LOG(sched, ...)   sched_log_printf((sched), __VA_ARGS__)
#define SCHED_LOG_FLUSH(sched)  sched_log_flush((sched))

#else /* LITENPU_SCHED_DEBUG == LITENPU_SCHED_DEBUG_SILENT */

#define SCHED_LOG(sched, ...)   do { (void)(sched); } while (0)
#define SCHED_LOG_FLUSH(sched)  do { (void)(sched); } while (0)

#endif /* LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO */

/* Little-Endian Wire Helpers ------------------------------------------------------------------- */

static inline uint16_t sched_decode_le16(const uint8_t b[2])
{
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static inline uint32_t sched_decode_le32(const uint8_t b[4])
{
    return ((uint32_t)b[0]) |
           (((uint32_t)b[1]) << 8) |
           (((uint32_t)b[2]) << 16) |
           (((uint32_t)b[3]) << 24);
}

static inline void sched_encode_le16(uint8_t dst[2], uint16_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
}

static inline void sched_encode_le32(uint8_t dst[4], uint32_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
}

static inline uint32_t sched_make_status_word(uint8_t busy, uint8_t slot_u8, uint32_t completed)
{
    return ((uint32_t)(busy & 1u)) |
           (((uint32_t)slot_u8) << 8) |
           ((completed & 0xFFFFu) << 16);
}

/* Address Translation Helpers (32-bit Physical RV32 vs 64-bit Host Arena) ---------------------- */

static inline void *sched_resolve_job_ptr(const litenpu_scheduler_t *sched, uint32_t addr32)
{
    if (addr32 == 0u) {
        return NULL;
    }
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u) {
        return (void *)(sched->addr_base + (uintptr_t)addr32);
    }
    return (void *)(uintptr_t)addr32;
}

static inline void *sched_resolve_mem_ptr(const litenpu_scheduler_t *sched, uint32_t addr32)
{
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u) {
        return (void *)(sched->addr_base + (uintptr_t)addr32);
    }
    return (void *)(uintptr_t)addr32;
}

static inline uint32_t sched_encode_table_addr32(const litenpu_scheduler_t *sched)
{
    if (sizeof(uintptr_t) > 4u && sched->addr_base != 0u && sched->table != NULL &&
        (uintptr_t)sched->table >= sched->addr_base) {
        return (uint32_t)((uintptr_t)sched->table - sched->addr_base);
    }
    return (uint32_t)litenpu_hal_sched_get_table_base();
}

size_t litenpu_sched_sizeof(void)
{
    return sizeof(litenpu_scheduler_t);
}

static void sched_clear_ctx_cache(litenpu_scheduler_t *sched)
{
    litenpu_memset(sched->ctx_cache, 0, sizeof(sched->ctx_cache));
    sched->ctx_lru_tick       = 0u;
    sched->cached_pkg_addr    = 0u;
    sched->cached_arena_addr  = 0u;
    sched->cached_arena_bytes = 0u;
    sched->ctx_valid          = 0u;
}

static int32_t sched_lookup_ctx_cache(
    litenpu_scheduler_t *sched,
    uint32_t             pkg_addr,
    uint32_t             pkg_max_bytes,
    uint32_t             arena_addr,
    uint32_t             arena_bytes)
{
    for (uint32_t i = 0u; i < LITENPU_SCHED_CTX_CACHE_SLOTS; ++i) {
        litenpu_sched_ctx_slot_t *s = &sched->ctx_cache[i];
        if (s->valid != 0u &&
            s->pkg_addr == pkg_addr &&
            s->arena_addr == arena_addr &&
            s->arena_bytes == arena_bytes &&
            (pkg_max_bytes == 0u || s->ctx.pkg_total_bytes <= pkg_max_bytes)) {
            s->last_used_tick = ++sched->ctx_lru_tick;
            return (int32_t)i;
        }
    }
    return -1;
}

static int32_t sched_select_ctx_victim(litenpu_scheduler_t *sched)
{
    for (uint32_t i = 0u; i < LITENPU_SCHED_CTX_CACHE_SLOTS; ++i) {
        if (sched->ctx_cache[i].valid == 0u) {
            return (int32_t)i;
        }
    }
    uint32_t victim_idx = 0u;
    uint32_t best_age   = sched->ctx_lru_tick - sched->ctx_cache[0].last_used_tick;
    for (uint32_t i = 1u; i < LITENPU_SCHED_CTX_CACHE_SLOTS; ++i) {
        uint32_t age = sched->ctx_lru_tick - sched->ctx_cache[i].last_used_tick;
        if (age > best_age) {
            best_age   = age;
            victim_idx = i;
        }
    }
    return (int32_t)victim_idx;
}

/* Table Initialization & Attachment ------------------------------------------------------------ */

int litenpu_sched_init_table(
    litenpu_scheduler_t *sched,
    void                *table_mem,
    size_t               mem_bytes,
    uint32_t             capacity,
    uint32_t             default_arena_addr,
    uint32_t             default_arena_bytes)
{
    if (sched == NULL || table_mem == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if ((((uintptr_t)table_mem & (LITENPU_ALIGN_BYTES - 1u)) != 0u) ||
        (default_arena_addr != 0u && ((default_arena_addr & (LITENPU_ALIGN_BYTES - 1u)) != 0u))) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (capacity == 0u || capacity > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    size_t total_bytes = ((size_t)1u + (size_t)capacity) * sizeof(litenpu_job_desc_t);
    if (mem_bytes < total_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    /*
     * Preserve pre-configured `addr_base` / `log_putc` across `init_table` so callers using
     * zero-initialized structs (`.bss`, `AlignedBuffer`, or `litenpu_sched_reset()`) can invoke
     * setters either before or after `litenpu_sched_init_table()`.
     */
    uintptr_t            saved_base = (sizeof(uintptr_t) > 4u) ? sched->addr_base : (uintptr_t)0u;
    litenpu_uart_putc_fn saved_putc = sched->log_putc;
    litenpu_memset(sched, 0, sizeof(*sched));
    sched->addr_base = saved_base;
    sched->log_putc  = saved_putc;

    litenpu_memset(table_mem, 0, total_bytes);
    litenpu_job_table_t *table = (litenpu_job_table_t *)table_mem;
    table->magic               = LITENPU_JOB_MAGIC;
    table->abi_version         = LITENPU_JOB_ABI_VERSION;
    table->capacity            = capacity;
    table->boot_pending        = 0;
    table->default_arena_addr  = default_arena_addr;
    table->default_arena_bytes = default_arena_bytes;
    table->active_slot         = -1;
    table->active_job_id       = -1;
    table->next_seq            = 0u;
    table->completed_jobs      = 0u;
    table->failed_jobs         = 0u;
    table->cancelled_jobs      = 0u;
    table->flags               = 0u;

    sched->table = table;
    sched->slots = (litenpu_job_desc_t *)((uint8_t *)table_mem + sizeof(litenpu_job_table_t));
    sched_clear_ctx_cache(sched);

    litenpu_hal_sched_set_table_base((uintptr_t)table_mem);
    litenpu_hal_sched_set_pending(0);
    litenpu_hal_sched_set_status(0u);

    SCHED_LOG(
        sched,
        "[SCHED] stage=INIT_TABLE table=0x%08lx cap=%lu arena=0x%08lx(%luB)\n",
        (unsigned long)sched_encode_table_addr32(sched),
        (unsigned long)capacity,
        (unsigned long)default_arena_addr,
        (unsigned long)default_arena_bytes
    );
    SCHED_LOG_FLUSH(sched);
    return LITENPU_OK;
}

int litenpu_sched_attach(
    litenpu_scheduler_t *sched,
    void                *table_mem,
    size_t               max_bytes)
{
    if (sched == NULL || table_mem == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((uintptr_t)table_mem & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (max_bytes != 0u && max_bytes < sizeof(litenpu_job_table_t)) {
        return LITENPU_ERR_BOUNDS;
    }

    litenpu_hal_sync_for_cpu(table_mem, (uint32_t)sizeof(litenpu_job_table_t));

    litenpu_job_table_t *table = (litenpu_job_table_t *)table_mem;
    if (table->magic != LITENPU_JOB_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (table->abi_version != LITENPU_JOB_ABI_VERSION) {
        return LITENPU_ERR_BAD_ABI;
    }
    if (table->capacity == 0u || table->capacity > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    size_t total_bytes = ((size_t)1u + (size_t)table->capacity) * sizeof(litenpu_job_desc_t);
    if (max_bytes != 0u && total_bytes > max_bytes) {
        return LITENPU_ERR_BOUNDS;
    }

    litenpu_hal_sync_for_cpu(table_mem, (uint32_t)total_bytes);

    sched->table              = table;
    sched->slots              = (litenpu_job_desc_t *)((uint8_t *)table_mem + sizeof(litenpu_job_table_t));
    sched_clear_ctx_cache(sched);
    sched->batch_jobs_ok      = 0u;
    sched->batch_jobs_fail    = 0u;
    sched->batch_e2e_cycles   = 0ULL;
    sched->batch_init_cycles  = 0ULL;
    sched->batch_hw_cycles    = 0ULL;
    sched->batch_stall_cycles = 0ULL;
    sched->batch_im2col_cycles  = 0ULL;
    sched->batch_cpu_op_cycles  = 0ULL;
    sched->batch_compact_cycles = 0ULL;
    sched->batch_sync_cycles  = 0ULL;
    sched->batch_io_cycles    = 0ULL;
    sched->batch_mmio_cycles  = 0ULL;
    sched->batch_tiles        = 0u;
    sched->batch_syncs        = 0u;

    litenpu_hal_sched_set_table_base((uintptr_t)table_mem);

    int32_t actual_pending = 0;
    for (uint32_t i = 0u; i < table->capacity; ++i) {
        if (sched->slots[i].state == (uint8_t)LITENPU_JOB_PENDING) {
            actual_pending += 1;
        }
    }

    int32_t boot_p = table->boot_pending;
    if (boot_p > 0) {
        table->boot_pending = 0;
        if (litenpu_hal_sched_get_pending() == 0) {
            litenpu_hal_sched_set_pending((actual_pending > boot_p) ? actual_pending : boot_p);
        } else {
            (void)litenpu_hal_sched_add_pending(boot_p);
        }
    } else {
        if (boot_p < 0) {
            table->boot_pending = 0;
        }
        litenpu_hal_sched_set_pending(actual_pending);
    }

    litenpu_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, table->completed_jobs));

    SCHED_LOG(
        sched,
        "[SCHED] stage=ATTACH table=0x%08lx cap=%lu pending=%ld done=%lu fail=%lu arena=0x%08lx(%luB)\n",
        (unsigned long)sched_encode_table_addr32(sched),
        (unsigned long)table->capacity,
        (long)litenpu_hal_sched_get_pending(),
        (unsigned long)table->completed_jobs,
        (unsigned long)table->failed_jobs,
        (unsigned long)table->default_arena_addr,
        (unsigned long)table->default_arena_bytes
    );
    SCHED_LOG_FLUSH(sched);
    return LITENPU_OK;
}

void litenpu_sched_set_addr_base(litenpu_scheduler_t *sched, uintptr_t addr_base)
{
    if (sched != NULL) {
        sched->addr_base = addr_base;
    }
}

void litenpu_sched_set_running_hook(
    litenpu_scheduler_t  *sched,
    litenpu_sched_hook_fn fn,
    void                 *user_data)
{
    if (sched != NULL) {
        sched->on_running_hook = fn;
        sched->on_running_user = user_data;
    }
}

/* Dynamic Job Addition, Cancellation & Reclamation --------------------------------------------- */

int litenpu_sched_add_job(
    litenpu_scheduler_t      *sched,
    const litenpu_job_desc_t *spec,
    uint32_t                 *slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL || spec == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (spec->pkg_addr == 0u) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((spec->pkg_addr & (LITENPU_ALIGN_BYTES - 1u)) != 0u) ||
        (spec->arena_addr != 0u && ((spec->arena_addr & (LITENPU_ALIGN_BYTES - 1u)) != 0u))) {
        return LITENPU_ERR_ALIGNMENT;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    int32_t chosen = -1;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITENPU_JOB_FREE) {
            chosen = (int32_t)i;
            break;
        }
    }
    if (chosen < 0) {
        for (uint32_t i = 0u; i < cap; ++i) {
            uint8_t st = sched->slots[i].state;
            if ((st == (uint8_t)LITENPU_JOB_DONE || st == (uint8_t)LITENPU_JOB_CANCELLED) &&
                ((sched->slots[i].flags & LITENPU_JOB_FLAG_AUTO_FREE) != 0u)) {
                chosen = (int32_t)i;
                break;
            }
        }
    }
    if (chosen < 0) {
        return LITENPU_ERR_JOB_TABLE_FULL;
    }

    litenpu_job_desc_t *slot = &sched->slots[chosen];
    slot->state           = (uint8_t)LITENPU_JOB_WRITING;
    slot->job_id          = spec->job_id;
    slot->priority        = spec->priority;
    slot->flags           = spec->flags;
    slot->submit_seq      = sched->table->next_seq++;
    slot->pkg_addr        = spec->pkg_addr;
    slot->pkg_bytes       = spec->pkg_bytes;
    slot->input_addr      = spec->input_addr;
    slot->output_addr     = spec->output_addr;
    slot->arena_addr      = spec->arena_addr;
    slot->arena_bytes     = spec->arena_bytes;
    slot->max_k_chunk     = spec->max_k_chunk;
    slot->result_rc       = 0;
    slot->cpu_cycles      = 0u;
    slot->hw_cycles       = 0ULL;
    slot->hw_stall_cycles = 0ULL;
    slot->state           = (uint8_t)LITENPU_JOB_PENDING;

    (void)litenpu_hal_sched_add_pending(1);

    if (slot_out != NULL) {
        *slot_out = (uint32_t)chosen;
    }
    return LITENPU_OK;
}

int litenpu_sched_remove_job(
    litenpu_scheduler_t *sched,
    uint32_t             job_id,
    uint32_t            *slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    /* 1. Never cancel or mutate an actively RUNNING job */
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITENPU_JOB_RUNNING &&
            sched->slots[i].job_id == job_id) {
            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITENPU_ERR_JOB_BUSY;
        }
    }

    /* 2. Cancel a queued PENDING job and decrement `sched_pending` */
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state == (uint8_t)LITENPU_JOB_PENDING &&
            sched->slots[i].job_id == job_id) {
            sched->slots[i].state = ((sched->slots[i].flags & LITENPU_JOB_FLAG_AUTO_FREE) != 0u)
                ? (uint8_t)LITENPU_JOB_FREE
                : (uint8_t)LITENPU_JOB_CANCELLED;
            sched->table->cancelled_jobs += 1u;

            (void)litenpu_hal_sched_add_pending(-1);

            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITENPU_OK;
        }
    }

    /* 3. Reclaim a historical DONE / ERROR / CANCELLED slot back to FREE */
    for (uint32_t i = 0u; i < cap; ++i) {
        uint8_t st = sched->slots[i].state;
        if ((st == (uint8_t)LITENPU_JOB_DONE ||
             st == (uint8_t)LITENPU_JOB_ERROR ||
             st == (uint8_t)LITENPU_JOB_CANCELLED) &&
            sched->slots[i].job_id == job_id) {
            litenpu_memset(&sched->slots[i], 0, sizeof(litenpu_job_desc_t));
            if (slot_out != NULL) {
                *slot_out = i;
            }
            return LITENPU_OK;
        }
    }

    return LITENPU_ERR_JOB_NOT_FOUND;
}

int litenpu_sched_reclaim_finished(litenpu_scheduler_t *sched)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    int reclaimed = 0;
    for (uint32_t i = 0u; i < cap; ++i) {
        uint8_t st = sched->slots[i].state;
        if (st == (uint8_t)LITENPU_JOB_DONE ||
            st == (uint8_t)LITENPU_JOB_ERROR ||
            st == (uint8_t)LITENPU_JOB_CANCELLED) {
            litenpu_memset(&sched->slots[i], 0, sizeof(litenpu_job_desc_t));
            reclaimed += 1;
        }
    }
    return reclaimed;
}

/* Single-Job Dispatch & Persistent Execution Loop ---------------------------------------------- */

int litenpu_sched_step(litenpu_scheduler_t *sched, int *executed_slot_out)
{
    if (sched == NULL || sched->table == NULL || sched->slots == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (executed_slot_out != NULL) {
        *executed_slot_out = -1;
    }

    int32_t pending = litenpu_hal_sched_get_pending();
    if (pending <= 0) {
        litenpu_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));
        return LITENPU_OK;
    }

    uint32_t cap = sched->table->capacity;
    if (cap == 0u || cap > LITENPU_SCHED_MAX_CAPACITY) {
        return LITENPU_ERR_BOUNDS;
    }

    int32_t best_idx = -1;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (sched->slots[i].state != (uint8_t)LITENPU_JOB_PENDING) {
            continue;
        }
        if (best_idx < 0) {
            best_idx = (int32_t)i;
        } else {
            const litenpu_job_desc_t *cand = &sched->slots[i];
            const litenpu_job_desc_t *best = &sched->slots[best_idx];
            if (cand->priority > best->priority) {
                best_idx = (int32_t)i;
            } else if (cand->priority == best->priority &&
                       ((int32_t)(cand->submit_seq - best->submit_seq) < 0)) {
                best_idx = (int32_t)i;
            }
        }
    }

    if (best_idx < 0) {
        litenpu_hal_sched_set_pending(0);
        litenpu_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));
        return LITENPU_OK;
    }

    litenpu_job_desc_t *slot = &sched->slots[best_idx];
    slot->state                 = (uint8_t)LITENPU_JOB_RUNNING;
    sched->table->active_slot   = best_idx;
    sched->table->active_job_id = (int32_t)slot->job_id;

    litenpu_hal_sched_set_status(
        sched_make_status_word(1u, (uint8_t)(best_idx & 0xFF), sched->table->completed_jobs)
    );

    if (sched->on_running_hook != NULL) {
        (void)sched->on_running_hook(sched, sched->on_running_user);
    }

    uint32_t job_id       = slot->job_id;
    int8_t   job_prio     = slot->priority;
    uint32_t job_seq      = slot->submit_seq;
    uint32_t pkg_addr32   = slot->pkg_addr;
    uint32_t pkg_bytes    = slot->pkg_bytes;
    uint32_t in_addr32    = slot->input_addr;
    uint32_t out_addr32   = slot->output_addr;
    uint32_t arena_addr32 = (slot->arena_addr != 0u) ? slot->arena_addr : sched->table->default_arena_addr;
    uint32_t arena_bytes  = (slot->arena_bytes != 0u) ? slot->arena_bytes : sched->table->default_arena_bytes;
    uint32_t max_k_chunk  = slot->max_k_chunk;
    uint16_t job_flags    = slot->flags;
    (void)job_id;
    (void)job_prio;
    (void)job_seq;

    SCHED_LOG(
        sched,
        "[SCHED] stage=DISPATCH job=%lu slot=%ld prio=%d seq=%lu pkg=0x%08lx pending=%ld\n",
        (unsigned long)job_id,
        (long)best_idx,
        (int)job_prio,
        (unsigned long)job_seq,
        (unsigned long)pkg_addr32,
        (long)pending
    );

    const void *pkg_ptr = sched_resolve_job_ptr(sched, pkg_addr32);
    void       *arn_ptr = sched_resolve_job_ptr(sched, arena_addr32);
    const void *in_ptr  = sched_resolve_job_ptr(sched, in_addr32);
    void       *out_ptr = sched_resolve_job_ptr(sched, out_addr32);

    int                 rc              = LITENPU_OK;
    uint8_t             ctx_hit         = 1u;
    uint32_t            init_elapsed    = 0u;
    uint32_t            cpu_elapsed     = 0u;
    uint64_t            hw_cycles       = 0ULL;
    uint64_t            hw_stall_cycles = 0ULL;
    litenpu_run_stats_t stats;
    litenpu_memset(&stats, 0, sizeof(stats));
    (void)ctx_hit;

    int32_t cache_slot = sched_lookup_ctx_cache(
        sched, pkg_addr32, pkg_bytes, arena_addr32, arena_bytes
    );
    if (cache_slot >= 0) {
        sched->model_ctx          = sched->ctx_cache[cache_slot].ctx;
        sched->cached_pkg_addr    = pkg_addr32;
        sched->cached_arena_addr  = arena_addr32;
        sched->cached_arena_bytes = arena_bytes;
        sched->ctx_valid          = 1u;
    } else {
        ctx_hit = 0u;
        uint32_t t_init0 = litenpu_hal_read_cycles32();
        if (pkg_bytes < (uint32_t)sizeof(litenpu_pkg_header_t)) {
            /* Bounded length is mandatory: `pkg_bytes == 0` ("derive from header") is no longer accepted. */
            rc = LITENPU_ERR_PKG_TRUNCATED;
        } else {
            if (pkg_ptr != NULL) {
                litenpu_hal_sync_for_cpu(pkg_ptr, pkg_bytes);
            }
            rc = litenpu_init(
                &sched->model_ctx,
                pkg_ptr,
                (size_t)pkg_bytes,
                arn_ptr,
                (size_t)arena_bytes
            );
        }
        init_elapsed = litenpu_hal_read_cycles32() - t_init0;
        if (rc == LITENPU_OK) {
            if (arn_ptr != NULL && sched->model_ctx.hdr->arena_bytes > 0u) {
                litenpu_hal_sync_for_device(arn_ptr, sched->model_ctx.hdr->arena_bytes);
                sched->model_ctx.arena_dirty_cpu_lo = 0u;
                sched->model_ctx.arena_dirty_cpu_hi = 0u;
            }
            cache_slot = sched_select_ctx_victim(sched);
            sched->ctx_cache[cache_slot].ctx            = sched->model_ctx;
            sched->ctx_cache[cache_slot].pkg_addr       = pkg_addr32;
            sched->ctx_cache[cache_slot].arena_addr     = arena_addr32;
            sched->ctx_cache[cache_slot].arena_bytes    = arena_bytes;
            sched->ctx_cache[cache_slot].last_used_tick = ++sched->ctx_lru_tick;
            sched->ctx_cache[cache_slot].valid          = 1u;

            sched->cached_pkg_addr    = pkg_addr32;
            sched->cached_arena_addr  = arena_addr32;
            sched->cached_arena_bytes = arena_bytes;
            sched->ctx_valid          = 1u;
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO
            uint32_t hw_l = 0u, cpu_l = 0u;
            for (uint32_t li = 0u; li < sched->model_ctx.hdr->num_layers; ++li) {
                uint8_t op = sched->model_ctx.layers[li].op_type;
                if (op == (uint8_t)LITENPU_OP_NOP) {
                    continue;
                }
                if ((sched->model_ctx.layers[li].flags & LITENPU_LAYER_FLAG_HW_ACCEL) != 0u) {
                    hw_l += 1u;
                } else {
                    cpu_l += 1u;
                }
            }
            SCHED_LOG(
                sched,
                "[SCHED] stage=MODEL_INIT job=%lu pkg=0x%08lx bytes=%lu layers=%lu(hw=%lu,cpu=%lu) "
                "arena=%luB/%luB tile=%ux%ux%u init_cyc=%lu\n",
                (unsigned long)job_id,
                (unsigned long)pkg_addr32,
                (unsigned long)sched->model_ctx.pkg_total_bytes,
                (unsigned long)sched->model_ctx.hdr->num_layers,
                (unsigned long)hw_l,
                (unsigned long)cpu_l,
                (unsigned long)sched->model_ctx.hdr->arena_bytes,
                (unsigned long)arena_bytes,
                (unsigned)(uint8_t)sched->model_ctx.hdr->tile_m,
                (unsigned)(uint8_t)sched->model_ctx.hdr->tile_n,
                (unsigned)(uint8_t)sched->model_ctx.hdr->tile_k,
                (unsigned long)init_elapsed
            );
#endif
        } else {
            sched->ctx_valid = 0u;
            SCHED_LOG(
                sched,
                "[SCHED] stage=MODEL_INIT_ERR job=%lu pkg=0x%08lx rc=%d(%s) init_cyc=%lu\n",
                (unsigned long)job_id,
                (unsigned long)pkg_addr32,
                rc,
                sched_rc_name(rc),
                (unsigned long)init_elapsed
            );
        }
    }

    if (rc == LITENPU_OK) {
        /* If another cached context sharing an overlapping arena modified it on CPU, mark arena dirty */
        for (uint32_t ci = 0u; ci < LITENPU_SCHED_CTX_CACHE_SLOTS; ++ci) {
            if ((int32_t)ci == cache_slot || sched->ctx_cache[ci].valid == 0u) {
                continue;
            }
            uint64_t oa_lo = (uint64_t)sched->ctx_cache[ci].arena_addr;
            uint64_t oa_hi = oa_lo + (uint64_t)sched->ctx_cache[ci].arena_bytes;
            uint64_t my_lo = (uint64_t)arena_addr32;
            uint64_t my_hi = my_lo + (uint64_t)arena_bytes;
            if (my_lo < oa_hi && oa_lo < my_hi &&
                sched->ctx_cache[ci].ctx.arena_dirty_cpu_lo <
                sched->ctx_cache[ci].ctx.arena_dirty_cpu_hi) {
                sched->model_ctx.arena_dirty_cpu_lo = 0u;
                sched->model_ctx.arena_dirty_cpu_hi = sched->model_ctx.hdr->arena_bytes;
            }
        }

        litenpu_set_max_k_chunk(&sched->model_ctx, max_k_chunk);
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_PROFILE
        litenpu_set_layer_prof_buffer(&sched->model_ctx, sched->layer_prof, LITENPU_MAX_LAYER_PROF);
#else
        litenpu_set_layer_prof_buffer(&sched->model_ctx, NULL, 0u);
#endif

        SCHED_LOG(
            sched,
            "[SCHED] stage=INFER job=%lu ctx=%s layers=%lu k_chunk=%lu\n",
            (unsigned long)job_id,
            (ctx_hit != 0u) ? "HIT" : "LOAD",
            (unsigned long)((sched->model_ctx.hdr != NULL) ? sched->model_ctx.hdr->num_layers : 0u),
            (unsigned long)sched->model_ctx.max_k_chunk
        );
        /* Drain UART TX before starting `t0..t1` so debug prints never perturb cycle telemetry */
        SCHED_LOG_FLUSH(sched);

        int prev_ring_en = litenpu_get_cmd_ring_enabled();
        litenpu_set_cmd_ring_enabled(((job_flags & LITENPU_JOB_FLAG_NO_CMD_RING) == 0u) ? 1 : 0);

        uint32_t t0 = litenpu_hal_read_cycles32();
        if ((job_flags & LITENPU_JOB_FLAG_MULTI_IO) != 0u) {
            uint32_t n_in  = litenpu_get_num_inputs(&sched->model_ctx);
            uint32_t n_out = litenpu_get_num_outputs(&sched->model_ctx);
            if (n_in > LITENPU_SCHED_MAX_MULTI_IO || n_out > LITENPU_SCHED_MAX_MULTI_IO) {
                rc = LITENPU_ERR_INVALID_ARG;
            } else {
                const void *in_ptrs[LITENPU_SCHED_MAX_MULTI_IO];
                void       *out_ptrs[LITENPU_SCHED_MAX_MULTI_IO];
                litenpu_memset(in_ptrs, 0, sizeof(in_ptrs));
                litenpu_memset(out_ptrs, 0, sizeof(out_ptrs));
                if (in_addr32 != 0u && in_ptr != NULL && n_in > 0u) {
                    litenpu_hal_sync_for_cpu(in_ptr, n_in * 4u);
                    const uint8_t *in_tbl = (const uint8_t *)in_ptr;
                    for (uint32_t ii = 0u; ii < n_in; ++ii) {
                        uint32_t a32 = sched_decode_le32(in_tbl + ((size_t)ii * 4u));
                        in_ptrs[ii]  = sched_resolve_job_ptr(sched, a32);
                    }
                }
                if (out_addr32 != 0u && out_ptr != NULL && n_out > 0u) {
                    litenpu_hal_sync_for_cpu(out_ptr, n_out * 4u);
                    const uint8_t *out_tbl = (const uint8_t *)out_ptr;
                    for (uint32_t oi = 0u; oi < n_out; ++oi) {
                        uint32_t a32 = sched_decode_le32(out_tbl + ((size_t)oi * 4u));
                        out_ptrs[oi] = sched_resolve_job_ptr(sched, a32);
                    }
                }
                rc = litenpu_run_multi(&sched->model_ctx, n_in, in_ptrs, n_out, out_ptrs);
            }
        } else {
            rc = litenpu_run(&sched->model_ctx, in_ptr, out_ptr);
        }
        uint32_t t1 = litenpu_hal_read_cycles32();
        cpu_elapsed = t1 - t0;

        litenpu_set_cmd_ring_enabled(prev_ring_en);

        litenpu_get_last_stats(&sched->model_ctx, &stats);
        hw_cycles       = stats.hw_cycles;
        hw_stall_cycles = stats.hw_stall_cycles;

        if (cache_slot >= 0) {
            sched->ctx_cache[cache_slot].ctx = sched->model_ctx;
            if (sched->model_ctx.arena_dirty_cpu_lo >= sched->model_ctx.arena_dirty_cpu_hi) {
                for (uint32_t ci = 0u; ci < LITENPU_SCHED_CTX_CACHE_SLOTS; ++ci) {
                    if ((int32_t)ci == cache_slot || sched->ctx_cache[ci].valid == 0u) {
                        continue;
                    }
                    if (sched->ctx_cache[ci].arena_addr == arena_addr32 &&
                        sched->ctx_cache[ci].arena_bytes <= arena_bytes) {
                        sched->ctx_cache[ci].ctx.arena_dirty_cpu_lo = 0u;
                        sched->ctx_cache[ci].ctx.arena_dirty_cpu_hi = 0u;
                    }
                }
            }
        }
    }

    if (rc != LITENPU_OK) {
        if (cache_slot >= 0) {
            sched->ctx_cache[cache_slot].valid = 0u;
        }
        sched->ctx_valid = 0u;
    }

    slot->result_rc       = (int32_t)rc;
    slot->cpu_cycles      = cpu_elapsed;
    slot->hw_cycles       = hw_cycles;
    slot->hw_stall_cycles = hw_stall_cycles;

    sched->table->active_slot   = -1;
    sched->table->active_job_id = -1;
    if (rc == LITENPU_OK) {
        sched->table->completed_jobs += 1u;
        sched->batch_jobs_ok         += 1u;
        slot->state = ((job_flags & LITENPU_JOB_FLAG_AUTO_FREE) != 0u)
            ? (uint8_t)LITENPU_JOB_FREE
            : (uint8_t)LITENPU_JOB_DONE;
    } else {
        sched->table->failed_jobs += 1u;
        sched->batch_jobs_fail    += 1u;
        slot->state = (uint8_t)LITENPU_JOB_ERROR;
    }

    uint32_t mmio_ovh = ((uint64_t)stats.hw_wall_cycles > hw_cycles)
        ? (uint32_t)((uint64_t)stats.hw_wall_cycles - hw_cycles)
        : 0u;

    sched->batch_e2e_cycles     += (uint64_t)cpu_elapsed;
    sched->batch_init_cycles    += (uint64_t)init_elapsed;
    sched->batch_hw_cycles      += hw_cycles;
    sched->batch_stall_cycles   += hw_stall_cycles;
    sched->batch_im2col_cycles  += (uint64_t)stats.im2col_cycles;
    sched->batch_cpu_op_cycles  += (uint64_t)stats.cpu_op_cycles;
    sched->batch_compact_cycles += (uint64_t)stats.compact_cycles;
    sched->batch_sync_cycles    += (uint64_t)stats.cache_sync_cycles;
    sched->batch_io_cycles      += (uint64_t)stats.io_copy_cycles;
    sched->batch_mmio_cycles    += (uint64_t)mmio_ovh;
    sched->batch_tiles          += stats.tile_dispatches;
    sched->batch_syncs          += stats.cache_sync_count;

    int32_t  rem_pending = litenpu_hal_sched_add_pending(-1);
    uint32_t batch_done  = sched->batch_jobs_ok + sched->batch_jobs_fail;
    litenpu_hal_sched_set_status(sched_make_status_word(0u, 0xFFu, sched->table->completed_jobs));

#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO
    uint32_t batch_total = batch_done + (uint32_t)((rem_pending > 0) ? rem_pending : 0);
    if (rc == LITENPU_OK) {
        uint32_t hw_p  = sched_pct_tenths(hw_cycles,               cpu_elapsed);
        uint32_t st_p  = sched_pct_tenths(hw_stall_cycles,         hw_cycles);
        uint32_t im_p  = sched_pct_tenths(stats.im2col_cycles,     cpu_elapsed);
        uint32_t op_p  = sched_pct_tenths(stats.cpu_op_cycles,     cpu_elapsed);
        uint32_t cp_p  = sched_pct_tenths(stats.compact_cycles,    cpu_elapsed);
        uint32_t sy_p  = sched_pct_tenths(stats.cache_sync_cycles, cpu_elapsed);
        const char *bound = sched_classify_bottleneck(
            cpu_elapsed, hw_cycles, hw_stall_cycles,
            stats.im2col_cycles, stats.cpu_op_cycles,
            stats.compact_cycles, stats.cache_sync_cycles, mmio_ovh
        );
#if defined(CONFIG_CLOCK_FREQUENCY) && (CONFIG_CLOCK_FREQUENCY >= 1000000)
        uint32_t clk_mhz   = (uint32_t)(CONFIG_CLOCK_FREQUENCY / 1000000UL);
        uint64_t us_tenths = (clk_mhz > 0u)
            ? ((((uint64_t)cpu_elapsed * 10ULL) + ((uint64_t)clk_mhz >> 1)) / (uint64_t)clk_mhz)
            : 0ULL;
        SCHED_LOG(
            sched,
            "[SCHED] stage=DONE job=%lu slot=%ld rc=0(OK) done=%lu/%lu "
            "(total_ok=%lu fail=%lu cancel=%lu rem=%ld) lat=%lu.%luus | "
            "cyc: e2e=%lu hw=%lu(%u.%u%%) stall=%lu(%u.%u%%) im2col=%lu(%u.%u%%) "
            "cpu_op=%lu(%u.%u%%) compact=%lu(%u.%u%%) sync=%lu(%u.%u%%,n=%lu) "
            "io=%lu mmio=%lu tiles=%lu | bound=%s\n",
            (unsigned long)job_id,
            (long)best_idx,
            (unsigned long)batch_done,
            (unsigned long)batch_total,
            (unsigned long)sched->table->completed_jobs,
            (unsigned long)sched->table->failed_jobs,
            (unsigned long)sched->table->cancelled_jobs,
            (long)rem_pending,
            sched_clamp_u64_to_ul(us_tenths / 10ULL), (unsigned long)(us_tenths % 10ULL),
            (unsigned long)cpu_elapsed,
            sched_clamp_u64_to_ul(hw_cycles),       (unsigned)(hw_p / 10u), (unsigned)(hw_p % 10u),
            sched_clamp_u64_to_ul(hw_stall_cycles), (unsigned)(st_p / 10u), (unsigned)(st_p % 10u),
            (unsigned long)stats.im2col_cycles,     (unsigned)(im_p / 10u), (unsigned)(im_p % 10u),
            (unsigned long)stats.cpu_op_cycles,     (unsigned)(op_p / 10u), (unsigned)(op_p % 10u),
            (unsigned long)stats.compact_cycles,    (unsigned)(cp_p / 10u), (unsigned)(cp_p % 10u),
            (unsigned long)stats.cache_sync_cycles, (unsigned)(sy_p / 10u), (unsigned)(sy_p % 10u),
            (unsigned long)stats.cache_sync_count,
            (unsigned long)stats.io_copy_cycles,
            (unsigned long)mmio_ovh,
            (unsigned long)stats.tile_dispatches,
            bound
        );
#else
        SCHED_LOG(
            sched,
            "[SCHED] stage=DONE job=%lu slot=%ld rc=0(OK) done=%lu/%lu "
            "(total_ok=%lu fail=%lu cancel=%lu rem=%ld) | "
            "cyc: e2e=%lu hw=%lu(%u.%u%%) stall=%lu(%u.%u%%) im2col=%lu(%u.%u%%) "
            "cpu_op=%lu(%u.%u%%) compact=%lu(%u.%u%%) sync=%lu(%u.%u%%,n=%lu) "
            "io=%lu mmio=%lu tiles=%lu | bound=%s\n",
            (unsigned long)job_id,
            (long)best_idx,
            (unsigned long)batch_done,
            (unsigned long)batch_total,
            (unsigned long)sched->table->completed_jobs,
            (unsigned long)sched->table->failed_jobs,
            (unsigned long)sched->table->cancelled_jobs,
            (long)rem_pending,
            (unsigned long)cpu_elapsed,
            sched_clamp_u64_to_ul(hw_cycles),       (unsigned)(hw_p / 10u), (unsigned)(hw_p % 10u),
            sched_clamp_u64_to_ul(hw_stall_cycles), (unsigned)(st_p / 10u), (unsigned)(st_p % 10u),
            (unsigned long)stats.im2col_cycles,     (unsigned)(im_p / 10u), (unsigned)(im_p % 10u),
            (unsigned long)stats.cpu_op_cycles,     (unsigned)(op_p / 10u), (unsigned)(op_p % 10u),
            (unsigned long)stats.compact_cycles,    (unsigned)(cp_p / 10u), (unsigned)(cp_p % 10u),
            (unsigned long)stats.cache_sync_cycles, (unsigned)(sy_p / 10u), (unsigned)(sy_p % 10u),
            (unsigned long)stats.cache_sync_count,
            (unsigned long)stats.io_copy_cycles,
            (unsigned long)mmio_ovh,
            (unsigned long)stats.tile_dispatches,
            bound
        );
#endif
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_PROFILE
        sched_log_layers_prof(sched);
#endif
    } else {
        SCHED_LOG(
            sched,
            "[SCHED] stage=ERROR job=%lu slot=%ld rc=%d(%s) done=%lu/%lu "
            "(total_ok=%lu fail=%lu cancel=%lu rem=%ld)\n",
            (unsigned long)job_id,
            (long)best_idx,
            rc,
            sched_rc_name(rc),
            (unsigned long)batch_done,
            (unsigned long)batch_total,
            (unsigned long)sched->table->completed_jobs,
            (unsigned long)sched->table->failed_jobs,
            (unsigned long)sched->table->cancelled_jobs,
            (long)rem_pending
        );
    }
#endif /* LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO */

    if (rem_pending == 0 && batch_done > 0u) {
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO
        uint32_t b_hw_p = sched_pct_tenths(sched->batch_hw_cycles,      sched->batch_e2e_cycles);
        uint32_t b_st_p = sched_pct_tenths(sched->batch_stall_cycles,   sched->batch_hw_cycles);
        uint32_t b_im_p = sched_pct_tenths(sched->batch_im2col_cycles,  sched->batch_e2e_cycles);
        uint32_t b_op_p = sched_pct_tenths(sched->batch_cpu_op_cycles,  sched->batch_e2e_cycles);
        uint32_t b_cp_p = sched_pct_tenths(sched->batch_compact_cycles, sched->batch_e2e_cycles);
        uint32_t b_sy_p = sched_pct_tenths(sched->batch_sync_cycles,    sched->batch_e2e_cycles);
        const char *b_bound = sched_classify_bottleneck(
            sched->batch_e2e_cycles, sched->batch_hw_cycles, sched->batch_stall_cycles,
            sched->batch_im2col_cycles, sched->batch_cpu_op_cycles,
            sched->batch_compact_cycles, sched->batch_sync_cycles, sched->batch_mmio_cycles
        );
        SCHED_LOG(
            sched,
            "[SCHED] stage=IDLE completed=%lu/%lu (ok=%lu fail=%lu total_ok=%lu cancel=%lu) | "
            "sum_cyc: e2e=%lu init=%lu hw=%lu(%u.%u%%) stall=%lu(%u.%u%%) "
            "im2col=%lu(%u.%u%%) cpu_op=%lu(%u.%u%%) compact=%lu(%u.%u%%) "
            "sync=%lu(%u.%u%%,n=%lu) io=%lu mmio=%lu tiles=%lu | bound=%s\n",
            (unsigned long)sched->batch_jobs_ok,
            (unsigned long)batch_done,
            (unsigned long)sched->batch_jobs_ok,
            (unsigned long)sched->batch_jobs_fail,
            (unsigned long)sched->table->completed_jobs,
            (unsigned long)sched->table->cancelled_jobs,
            sched_clamp_u64_to_ul(sched->batch_e2e_cycles),
            sched_clamp_u64_to_ul(sched->batch_init_cycles),
            sched_clamp_u64_to_ul(sched->batch_hw_cycles),      (unsigned)(b_hw_p / 10u), (unsigned)(b_hw_p % 10u),
            sched_clamp_u64_to_ul(sched->batch_stall_cycles),   (unsigned)(b_st_p / 10u), (unsigned)(b_st_p % 10u),
            sched_clamp_u64_to_ul(sched->batch_im2col_cycles),  (unsigned)(b_im_p / 10u), (unsigned)(b_im_p % 10u),
            sched_clamp_u64_to_ul(sched->batch_cpu_op_cycles),  (unsigned)(b_op_p / 10u), (unsigned)(b_op_p % 10u),
            sched_clamp_u64_to_ul(sched->batch_compact_cycles), (unsigned)(b_cp_p / 10u), (unsigned)(b_cp_p % 10u),
            sched_clamp_u64_to_ul(sched->batch_sync_cycles),    (unsigned)(b_sy_p / 10u), (unsigned)(b_sy_p % 10u),
            (unsigned long)sched->batch_syncs,
            sched_clamp_u64_to_ul(sched->batch_io_cycles),
            sched_clamp_u64_to_ul(sched->batch_mmio_cycles),
            (unsigned long)sched->batch_tiles,
            b_bound
        );
        SCHED_LOG_FLUSH(sched);
#endif /* LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO */

        sched->batch_jobs_ok        = 0u;
        sched->batch_jobs_fail      = 0u;
        sched->batch_e2e_cycles     = 0ULL;
        sched->batch_init_cycles    = 0ULL;
        sched->batch_hw_cycles      = 0ULL;
        sched->batch_stall_cycles   = 0ULL;
        sched->batch_im2col_cycles  = 0ULL;
        sched->batch_cpu_op_cycles  = 0ULL;
        sched->batch_compact_cycles = 0ULL;
        sched->batch_sync_cycles    = 0ULL;
        sched->batch_io_cycles      = 0ULL;
        sched->batch_mmio_cycles    = 0ULL;
        sched->batch_tiles          = 0u;
        sched->batch_syncs          = 0u;
    }

    if (executed_slot_out != NULL) {
        *executed_slot_out = (int)best_idx;
    }
    return rc;
}

int litenpu_sched_run_forever(
    litenpu_scheduler_t  *sched,
    litenpu_sched_hook_fn idle_or_poll_hook,
    void                 *user_data)
{
    if (sched == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    for (;;) {
        if (idle_or_poll_hook != NULL) {
            int hrc = idle_or_poll_hook(sched, user_data);
            if (hrc != 0) {
                return hrc;
            }
        }
        if (sched->table != NULL && litenpu_hal_sched_get_pending() > 0) {
            (void)litenpu_sched_step(sched, NULL);
        }
    }
}

/* Framed "LXSL" Runtime Serial Control Server -------------------------------------------------- */

static int sched_read_exact(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *dst,
    size_t               len)
{
    for (size_t i = 0u; i < len; ++i) {
        if (getc_fn(&dst[i], timeout_loops) != LITENPU_OK) {
            return LITENPU_ERR_IO;
        }
    }
    return LITENPU_OK;
}

static void sched_drain_rx(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    size_t               len)
{
    uint8_t dummy = 0u;
    for (size_t i = 0u; i < len; ++i) {
        if (getc_fn(&dummy, timeout_loops) != LITENPU_OK) {
            break;
        }
    }
}

static void sched_send_reply_frame(
    litenpu_uart_putc_fn tx_putc,
    const uint8_t       *payload,
    uint32_t             len)
{
    uint8_t hdr[15];
    sched_encode_le32(&hdr[0], LITENPU_SERIAL_SYNC);
    hdr[4] = (uint8_t)LITENPU_SERIAL_CMD_REPLY;
    sched_encode_le16(&hdr[5], 0u);
    sched_encode_le32(&hdr[7], len);
    sched_encode_le32(&hdr[11], len);

    for (size_t i = 0u; i < sizeof(hdr); ++i) {
        tx_putc(hdr[i]);
    }
    for (uint32_t i = 0u; i < len; ++i) {
        tx_putc(payload[i]);
    }

    uint32_t crc = litenpu_crc32(payload, (size_t)len);
    uint8_t  crc_bytes[4];
    sched_encode_le32(crc_bytes, crc);
    for (size_t i = 0u; i < sizeof(crc_bytes); ++i) {
        tx_putc(crc_bytes[i]);
    }
}

int litenpu_sched_service_serial_once(
    litenpu_scheduler_t *sched,
    litenpu_uart_getc_fn rx_poll_getc,
    litenpu_uart_getc_fn rx_blocking_getc,
    litenpu_uart_putc_fn tx_putc)
{
    if (sched == NULL || rx_poll_getc == NULL || rx_blocking_getc == NULL || tx_putc == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint8_t ch      = 0u;
    uint8_t matched = 0u;
    while (rx_poll_getc(&ch, 0u) == LITENPU_OK) {
        sched->sync_win = (sched->sync_win >> 8) | (((uint32_t)ch) << 24);
        if (sched->sync_cnt < 4u) {
            sched->sync_cnt += 1u;
        }
        if (sched->sync_cnt >= 4u && sched->sync_win == LITENPU_SERIAL_SYNC) {
            sched->sync_win = 0u;
            sched->sync_cnt = 0u;
            matched         = 1u;
            break;
        }
    }

    if (matched == 0u) {
        return LITENPU_OK;
    }

    uint8_t meta[11];
    if (sched_read_exact(rx_blocking_getc, LITENPU_SCHED_RX_BLOCK_TIMEOUT, meta, sizeof(meta)) != LITENPU_OK) {
        tx_putc((uint8_t)LITENPU_SERIAL_NAK);
        return LITENPU_OK;
    }

    uint8_t  cmd         = meta[0];
    uint16_t seq         = sched_decode_le16(&meta[1]);
    uint32_t chunk_len   = sched_decode_le32(&meta[3]);
    uint32_t total_bytes = sched_decode_le32(&meta[7]);
    (void)seq;
    (void)total_bytes;

    if (chunk_len > (uint32_t)sizeof(sched->rx_scratch)) {
        if (chunk_len <= (64u * 1024u)) {
            sched_drain_rx(rx_blocking_getc, LITENPU_SCHED_RX_BLOCK_TIMEOUT, (size_t)chunk_len + 4u);
        }
        tx_putc((uint8_t)LITENPU_SERIAL_NAK);
        return LITENPU_OK;
    }

    if (chunk_len > 0u) {
        if (sched_read_exact(
                rx_blocking_getc,
                LITENPU_SCHED_RX_BLOCK_TIMEOUT,
                sched->rx_scratch,
                (size_t)chunk_len) != LITENPU_OK) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
    }

    uint8_t crc_raw[4];
    if (sched_read_exact(
            rx_blocking_getc,
            LITENPU_SCHED_RX_BLOCK_TIMEOUT,
            crc_raw,
            sizeof(crc_raw)) != LITENPU_OK) {
        tx_putc((uint8_t)LITENPU_SERIAL_NAK);
        return LITENPU_OK;
    }

    uint32_t rx_crc   = sched_decode_le32(crc_raw);
    uint32_t calc_crc = litenpu_crc32(sched->rx_scratch, (size_t)chunk_len);
    if (calc_crc != rx_crc) {
        tx_putc((uint8_t)LITENPU_SERIAL_NAK);
        return LITENPU_OK;
    }

    switch (cmd) {
    case LITENPU_SERIAL_CMD_PING: {
        static const uint8_t k_pong[4] = { 'P', 'O', 'N', 'G' };
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        sched_send_reply_frame(tx_putc, k_pong, 4u);
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_WRITE_MEM: {
        if (chunk_len < 4u) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        uint32_t dst_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t write_len  = chunk_len - 4u;
        void    *dst_ptr    = sched_resolve_mem_ptr(sched, dst_addr32);
        if (write_len > 0u && dst_ptr != NULL) {
            litenpu_memcpy(dst_ptr, &sched->rx_scratch[4], (size_t)write_len);
            litenpu_hal_sync_for_device(dst_ptr, write_len);
        }
        uint64_t wr_lo  = (uint64_t)dst_addr32;
        uint64_t wr_end = wr_lo + (uint64_t)write_len;
        for (uint32_t ci = 0u; ci < LITENPU_SCHED_CTX_CACHE_SLOTS; ++ci) {
            if (sched->ctx_cache[ci].valid == 0u) {
                continue;
            }
            uint64_t pkg_start = (uint64_t)sched->ctx_cache[ci].pkg_addr;
            uint64_t pkg_end   = pkg_start + (uint64_t)sched->ctx_cache[ci].ctx.pkg_total_bytes;
            if (wr_lo == pkg_start || (wr_lo < pkg_end && wr_end > pkg_start)) {
                sched->ctx_cache[ci].valid = 0u;
                if (sched->cached_pkg_addr == sched->ctx_cache[ci].pkg_addr) {
                    sched->ctx_valid = 0u;
                }
            }
        }
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_READ_MEM: {
        if (chunk_len != 8u) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
        uint32_t src_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t read_len   = sched_decode_le32(&sched->rx_scratch[4]);
        if (read_len > LITENPU_SCHED_MAX_READ_MEM) {
            read_len = LITENPU_SCHED_MAX_READ_MEM;
        }
        if (read_len > (uint32_t)sizeof(sched->rx_scratch)) {
            read_len = (uint32_t)sizeof(sched->rx_scratch);
        }
        const void *src_ptr  = sched_resolve_mem_ptr(sched, src_addr32);
        uint32_t    snap_len = 0u;
        if (read_len > 0u && src_ptr != NULL) {
            /* Snapshot live MMIO / DDR into `rx_scratch` before any UART byte is sent so
             * the transmitted payload and trailing CRC32 observe one atomic, tear-free sample. */
            if ((((uintptr_t)src_ptr & 3u) == 0u) && ((read_len & 3u) == 0u)) {
                const volatile uint32_t *src_w   = (const volatile uint32_t *)src_ptr;
                uint32_t                 n_words = read_len >> 2;
                for (uint32_t wi = 0u; wi < n_words; ++wi) {
                    sched_encode_le32(&sched->rx_scratch[wi * 4u], src_w[wi]);
                }
            } else {
                const volatile uint8_t *src_b = (const volatile uint8_t *)src_ptr;
                for (uint32_t bi = 0u; bi < read_len; ++bi) {
                    sched->rx_scratch[bi] = src_b[bi];
                }
            }
            snap_len = read_len;
        }
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        sched_send_reply_frame(tx_putc, sched->rx_scratch, snap_len);
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_ADD_JOB: {
        if (chunk_len != (uint32_t)sizeof(litenpu_job_desc_t)) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        litenpu_job_desc_t spec;
        litenpu_memcpy(&spec, sched->rx_scratch, sizeof(spec));
        uint32_t slot_idx = 0xFFFFFFFFu;
        int      rc       = litenpu_sched_add_job(sched, &spec, &slot_idx);
        int32_t  pend_now = litenpu_hal_sched_get_pending();
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], slot_idx);
        sched_encode_le32(&reply[8], (uint32_t)pend_now);
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        SCHED_LOG(
            sched,
            "[SCHED] stage=ENQUEUE job=%lu slot=%ld prio=%d pkg=0x%08lx pending=%ld rc=%d(%s)\n",
            (unsigned long)spec.job_id,
            (long)(int32_t)slot_idx,
            (int)spec.priority,
            (unsigned long)spec.pkg_addr,
            (long)pend_now,
            rc,
            sched_rc_name(rc)
        );
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_REMOVE_JOB: {
        if (chunk_len != 4u) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        uint32_t job_id   = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t slot_idx = 0xFFFFFFFFu;
        int      rc       = litenpu_sched_remove_job(sched, job_id, &slot_idx);
        int32_t  pend_now = litenpu_hal_sched_get_pending();
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], slot_idx);
        sched_encode_le32(&reply[8], (uint32_t)pend_now);
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        SCHED_LOG(
            sched,
            "[SCHED] stage=REMOVE job=%lu slot=%ld pending=%ld rc=%d(%s)\n",
            (unsigned long)job_id,
            (long)(int32_t)slot_idx,
            (long)pend_now,
            rc,
            sched_rc_name(rc)
        );
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_QUERY_STATUS: {
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        int32_t  pending        = litenpu_hal_sched_get_pending();
        int32_t  active_slot    = (sched->table != NULL) ? sched->table->active_slot : -1;
        int32_t  active_job_id  = (sched->table != NULL) ? sched->table->active_job_id : -1;
        uint32_t completed_jobs = (sched->table != NULL) ? sched->table->completed_jobs : 0u;
        uint32_t failed_jobs    = (sched->table != NULL) ? sched->table->failed_jobs : 0u;
        uint32_t cancelled_jobs = (sched->table != NULL) ? sched->table->cancelled_jobs : 0u;
        uint32_t table_base32   = sched_encode_table_addr32(sched);

        uint8_t reply[28];
        sched_encode_le32(&reply[0],  (uint32_t)pending);
        sched_encode_le32(&reply[4],  (uint32_t)active_slot);
        sched_encode_le32(&reply[8],  (uint32_t)active_job_id);
        sched_encode_le32(&reply[12], completed_jobs);
        sched_encode_le32(&reply[16], failed_jobs);
        sched_encode_le32(&reply[20], cancelled_jobs);
        sched_encode_le32(&reply[24], table_base32);
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_SET_TABLE: {
        if (chunk_len != 8u) {
            tx_putc((uint8_t)LITENPU_SERIAL_NAK);
            return LITENPU_OK;
        }
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        uint32_t table_addr32 = sched_decode_le32(&sched->rx_scratch[0]);
        uint32_t max_bytes    = sched_decode_le32(&sched->rx_scratch[4]);
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO
        litenpu_uart_putc_fn saved_putc = sched->log_putc;
        sched->log_putc = sched_noop_putc;
#endif
        int32_t prev_pending = litenpu_hal_sched_get_pending();
        litenpu_hal_sched_set_pending(0);
        int rc = litenpu_sched_attach(
            sched,
            sched_resolve_mem_ptr(sched, table_addr32),
            (size_t)max_bytes
        );
        if (rc != LITENPU_OK) {
            litenpu_hal_sched_set_pending(prev_pending);
        }
#if LITENPU_SCHED_DEBUG >= LITENPU_SCHED_DEBUG_INFO
        sched->log_putc = saved_putc;
#endif
        uint32_t cap      = (rc == LITENPU_OK && sched->table != NULL) ? sched->table->capacity : 0u;
        int32_t  pend_now = litenpu_hal_sched_get_pending();
        uint8_t  reply[12];
        sched_encode_le32(&reply[0], (uint32_t)(int32_t)rc);
        sched_encode_le32(&reply[4], cap);
        sched_encode_le32(&reply[8], (uint32_t)pend_now);
        sched_send_reply_frame(tx_putc, reply, sizeof(reply));
        SCHED_LOG(
            sched,
            "[SCHED] stage=SET_TABLE table=0x%08lx cap=%lu pending=%ld rc=%d(%s)\n",
            (unsigned long)table_addr32,
            (unsigned long)cap,
            (long)pend_now,
            rc,
            sched_rc_name(rc)
        );
        return LITENPU_OK;
    }

    case LITENPU_SERIAL_CMD_REBOOT:
        tx_putc((uint8_t)LITENPU_SERIAL_ACK);
        SCHED_LOG(sched, "[SCHED] stage=REBOOT\n");
        SCHED_LOG_FLUSH(sched);
        return 1;

    default:
        tx_putc((uint8_t)LITENPU_SERIAL_NAK);
        return LITENPU_OK;
    }
}

/* LiteX Hardware UART Non-Blocking Poll Hook --------------------------------------------------- */

#if defined(LITENPU_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
static int sched_litex_uart_poll_getc(uint8_t *ch, uint32_t timeout_loops)
{
    (void)timeout_loops;
#if defined(LITENPU_SCHED_HAS_LIBBASE_UART)
    if (!uart_read_nonblock()) {
        return LITENPU_ERR_IO;
    }
    *ch = (uint8_t)uart_read();
    return LITENPU_OK;
#else
    if (uart_rxempty_read()) {
        return LITENPU_ERR_IO;
    }
    *ch = (uint8_t)uart_rxtx_read();
    uart_ev_pending_write(2u); /* UART_EV_RX = bit 1 */
    return LITENPU_OK;
#endif
}

static int sched_litex_uart_blocking_getc(uint8_t *ch, uint32_t timeout_loops)
{
    uint32_t loops = 0u;
#if defined(LITENPU_SCHED_HAS_LIBBASE_UART)
    while (!uart_read_nonblock()) {
        if (timeout_loops != 0u && ++loops >= timeout_loops) {
            return LITENPU_ERR_IO;
        }
    }
    *ch = (uint8_t)uart_read();
    return LITENPU_OK;
#else
    while (uart_rxempty_read()) {
        if (timeout_loops != 0u && ++loops >= timeout_loops) {
            return LITENPU_ERR_IO;
        }
    }
    *ch = (uint8_t)uart_rxtx_read();
    uart_ev_pending_write(2u); /* UART_EV_RX = bit 1 */
    return LITENPU_OK;
#endif
}

static void sched_litex_uart_putc(uint8_t ch)
{
#if defined(LITENPU_SCHED_HAS_LIBBASE_UART)
    uart_write((char)ch);
#else
    while (uart_txfull_read()) {
    }
    uart_rxtx_write((uint32_t)ch);
#endif
}
#endif /* LITENPU_SCHED_HAS_CSR && CSR_UART_BASE */

int litenpu_sched_poll_litex_uart(litenpu_scheduler_t *sched, void *user_data)
{
    (void)user_data;
#if defined(LITENPU_SCHED_HAS_CSR) && defined(CSR_UART_BASE)
    return litenpu_sched_service_serial_once(
        sched,
        sched_litex_uart_poll_getc,
        sched_litex_uart_blocking_getc,
        sched_litex_uart_putc
    );
#else
    (void)sched;
    return LITENPU_OK;
#endif
}
