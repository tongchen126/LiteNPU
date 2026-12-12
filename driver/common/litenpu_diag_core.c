/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Strictly Freestanding C99 CSR snapshot capture & human-readable descriptor/core
 * formatter (`litenpu_diag_core_snapshot`, `litenpu_diag_format_desc`,
 * `litenpu_diag_format_snapshot`).
 *
 * Zero `<stdio.h>` / `snprintf` / 64-bit software division calls.
 */

#include "litenpu_types.h"

#include "litenpu_internal.h"

/* Freestanding Bounded Buffer Writer Helpers --------------------------------------------------- */

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
} litenpu_diag_buf_t;

static void diag_putc(litenpu_diag_buf_t *w, char c)
{
    if (w->buf != NULL && w->cap > 1u && w->len < (w->cap - 1u)) {
        w->buf[w->len] = c;
    }
    w->len += 1u;
}

static void diag_puts(litenpu_diag_buf_t *w, const char *s)
{
    if (s == NULL) {
        return;
    }
    while (*s != '\0') {
        diag_putc(w, *s);
        ++s;
    }
}

static void diag_finish(litenpu_diag_buf_t *w)
{
    if (w->buf != NULL && w->cap > 0u) {
        size_t term = (w->len < (w->cap - 1u)) ? w->len : (w->cap - 1u);
        w->buf[term] = '\0';
    }
}

static void diag_put_u32(litenpu_diag_buf_t *w, uint32_t val)
{
    char digits[12];
    size_t n = 0u;

    if (val == 0u) {
        diag_putc(w, '0');
        return;
    }
    while (val > 0u) {
        uint32_t rem = val % 10u;
        digits[n++]  = (char)('0' + rem);
        val         /= 10u;
    }
    while (n > 0u) {
        --n;
        diag_putc(w, digits[n]);
    }
}

static void diag_put_hex32(litenpu_diag_buf_t *w, uint32_t val, uint32_t min_digits)
{
    static const char k_hex[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    uint32_t digits = 8u;

    diag_puts(w, "0x");
    if (min_digits == 0u) {
        min_digits = 1u;
    }
    if (min_digits > 8u) {
        min_digits = 8u;
    }
    while (digits > min_digits && ((val >> ((digits - 1u) * 4u)) & 0xFu) == 0u) {
        --digits;
    }
    while (digits > 0u) {
        --digits;
        diag_putc(w, k_hex[(val >> (digits * 4u)) & 0xFu]);
    }
}

static void diag_put_hex64(litenpu_diag_buf_t *w, uint64_t val)
{
    static const char k_hex[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    uint32_t hi = (uint32_t)((val >> 32) & 0xFFFFFFFFULL);
    uint32_t lo = (uint32_t)(val & 0xFFFFFFFFULL);
    uint32_t d;

    if (hi == 0u) {
        diag_put_hex32(w, lo, 1u);
        return;
    }

    diag_puts(w, "0x");
    d = 8u;
    while (d > 1u && ((hi >> ((d - 1u) * 4u)) & 0xFu) == 0u) {
        --d;
    }
    while (d > 0u) {
        --d;
        diag_putc(w, k_hex[(hi >> (d * 4u)) & 0xFu]);
    }
    for (d = 8u; d > 0u; --d) {
        diag_putc(w, k_hex[(lo >> ((d - 1u) * 4u)) & 0xFu]);
    }
}

static const char *diag_hw_op_name(uint8_t op_mode)
{
    switch ((litenpu_hw_op_mode_t)op_mode) {
    case LITENPU_HW_OP_GEMM:         return "GEMM";
    case LITENPU_HW_OP_DW_CONV:      return "DW_CONV";
    case LITENPU_HW_OP_MAXPOOL:      return "MAXPOOL";
    case LITENPU_HW_OP_AVGPOOL:      return "AVGPOOL";
    case LITENPU_HW_OP_ELEMWISE_ADD: return "ELEMWISE_ADD";
    case LITENPU_HW_OP_ELEMWISE_MUL: return "ELEMWISE_MUL";
    case LITENPU_HW_OP_LUT_ACT:      return "LUT_ACT";
    case LITENPU_HW_OP_DMA_2D_OP:    return "DMA_2D_OP";
    case LITENPU_HW_OP_TRANSPOSE_2D: return "TRANSPOSE_2D";
    case LITENPU_HW_OP_BMM_DYN:      return "BMM_DYN";
    case LITENPU_HW_OP_LAYERNORM:    return "LAYERNORM";
    case LITENPU_HW_OP_RMSNORM:      return "RMSNORM";
    case LITENPU_HW_OP_ROW_SOFTMAX:  return "ROW_SOFTMAX";
    default:                         return "UNKNOWN_OP";
    }
}

static const char *diag_dtype_name(uint8_t dt)
{
    switch (dt) {
    case 0u:                         return "DEF_I8";
    case (uint8_t)LITENPU_DTYPE_INT8:  return "I8";
    case (uint8_t)LITENPU_DTYPE_UINT8: return "U8";
    case (uint8_t)LITENPU_DTYPE_INT16: return "I16";
    case (uint8_t)LITENPU_DTYPE_INT32: return "I32";
    case (uint8_t)LITENPU_DTYPE_INT4:  return "I4";
    case (uint8_t)LITENPU_DTYPE_UINT4: return "U4";
    case (uint8_t)LITENPU_DTYPE_FP16:  return "F16";
    case (uint8_t)LITENPU_DTYPE_BF16:  return "BF16";
    case (uint8_t)LITENPU_DTYPE_FP32:  return "F32";
    default:                         return "DT?";
    }
}

/* Public Diagnostics API Implementation -------------------------------------------------------- */

int litenpu_diag_core_snapshot(
    litenpu_device_t        *dev,
    uint32_t                 core_id,
    litenpu_core_snapshot_t *snap_out)
{
    void *bctx;
    uint32_t (*rd)(void *, uint32_t, uint32_t);
    uint32_t rlo;
    uint32_t rhi;
    uint32_t s;

    if (dev == NULL || snap_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    litenpu_dev_lock(dev);
    if (core_id >= dev->num_cores) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_INVALID_ARG;
    }

    bctx = dev->bctx;
    rd   = (dev->ops != NULL) ? dev->ops->reg_read32 : NULL;
    if (rd == NULL) {
        litenpu_dev_unlock(dev);
        return LITENPU_ERR_UNSUPPORTED_OP;
    }

    litenpu_drv_memzero(snap_out, sizeof(*snap_out));
    snap_out->core_id            = core_id;
    snap_out->status             = rd(bctx, core_id, LITENPU_REG_STATUS);
    snap_out->flags              = rd(bctx, core_id, LITENPU_REG_FLAGS);
    snap_out->perf_cycles        = rd(bctx, core_id, LITENPU_REG_PERF_CYCLES);
    snap_out->perf_stall_cycles  = rd(bctx, core_id, LITENPU_REG_PERF_STALL_CYCLES);
    snap_out->dma_timeout_cycles = rd(bctx, core_id, LITENPU_REG_DMA_TIMEOUT_CYCLES);
    snap_out->irq_status         = rd(bctx, core_id, LITENPU_REG_IRQ_STATUS);
    snap_out->irq_enable         = rd(bctx, core_id, LITENPU_REG_IRQ_ENABLE);
    snap_out->cmdq_status        = rd(bctx, core_id, LITENPU_REG_CMDQ_STATUS);

    rlo = rd(bctx, core_id, LITENPU_REG_CMDQ_RING_BASE_LO);
    rhi = rd(bctx, core_id, LITENPU_REG_CMDQ_RING_BASE_HI);
    snap_out->cmdq_ring_base     = (((uint64_t)rhi) << 32) | (uint64_t)rlo;
    snap_out->cmdq_ring_order    = rd(bctx, core_id, LITENPU_REG_CMDQ_RING_ORDER);
    snap_out->cmdq_wptr          = rd(bctx, core_id, LITENPU_REG_CMDQ_WPTR);
    snap_out->cmdq_rptr          = rd(bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    snap_out->cmdq_completed_seq = rd(bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    snap_out->cmdq_err_idx       = rd(bctx, core_id, LITENPU_REG_CMDQ_ERR_IDX);

    for (s = 0u; s < 8u; ++s) {
        uint32_t blo = rd(bctx, core_id, LITENPU_REG_BASE_LO(s));
        uint32_t bhi = rd(bctx, core_id, LITENPU_REG_BASE_HI(s));
        snap_out->base_regs[s] = (((uint64_t)bhi) << 32) | (uint64_t)blo;
    }

    litenpu_dev_unlock(dev);
    return LITENPU_OK;
}

size_t litenpu_diag_format_desc(
    const litenpu_hw_tile_desc_t *desc,
    char                         *buf,
    size_t                        buf_cap)
{
    litenpu_diag_buf_t w;
    uint32_t w15;
    uint8_t opcode;
    uint32_t fence;

    w.buf = buf;
    w.cap = buf_cap;
    w.len = 0u;

    if (desc == NULL) {
        diag_puts(&w, "<null desc>");
        diag_finish(&w);
        return w.len;
    }

    w15    = desc->addr_space_cfg;
    opcode = (uint8_t)((w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK);
    fence  = ((w15 & LITENPU_W15_IRQ_FENCE) != 0u) ? 1u : 0u;

    if (opcode == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
        uint32_t sp      = (w15 >> LITENPU_W15_OP_SPACE_ID_SHIFT) & LITENPU_W15_SPACE_MASK;
        uint64_t base64  = (((uint64_t)desc->weight_base) << 32) | (uint64_t)desc->in_base;
        diag_puts(&w, "OP_SET_BASE space=");
        diag_put_u32(&w, sp);
        diag_puts(&w, " base=");
        diag_put_hex64(&w, base64);
        diag_puts(&w, " fence=");
        diag_put_u32(&w, fence);
        diag_finish(&w);
        return w.len;
    }

    if (opcode == (uint8_t)LITENPU_DESC_OP_NOP_FENCE) {
        diag_puts(&w, "OP_NOP_FENCE fence=");
        diag_put_u32(&w, fence);
        diag_finish(&w);
        return w.len;
    }

    if (opcode != (uint8_t)LITENPU_DESC_OP_TILE) {
        diag_puts(&w, "INVALID_DESC opcode=");
        diag_put_hex32(&w, opcode, 1u);
        diag_puts(&w, " w15=");
        diag_put_hex32(&w, w15, 8u);
        diag_finish(&w);
        return w.len;
    }

    {
        uint32_t fl      = desc->flags;
        uint8_t  op_mode = (uint8_t)((fl >> LITENPU_FLAG_OP_MODE_SHIFT)   & LITENPU_FLAG_OP_MODE_MASK);
        uint8_t  in_dt   = (uint8_t)((fl >> LITENPU_FLAG_IN_DTYPE_SHIFT)  & LITENPU_FLAG_IN_DTYPE_MASK);
        uint8_t  w_dt    = (uint8_t)((fl >> LITENPU_FLAG_W_DTYPE_SHIFT)   & LITENPU_FLAG_W_DTYPE_MASK);
        uint8_t  out_dt  = (uint8_t)((fl >> LITENPU_FLAG_OUT_DTYPE_SHIFT) & LITENPU_FLAG_OUT_DTYPE_MASK);
        uint32_t m_valid = (fl >> LITENPU_FLAG_M_VALID_SHIFT) & LITENPU_FLAG_M_VALID_MASK;
        uint32_t in_sp   = (w15 >> LITENPU_W15_IN_SPACE_SHIFT)     & LITENPU_W15_SPACE_MASK;
        uint32_t w_sp    = (w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
        uint32_t epi_sp  = (w15 >> LITENPU_W15_EPI_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK;
        uint32_t out_sp  = (w15 >> LITENPU_W15_OUT_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK;
        uint32_t in2_sp  = (w15 >> LITENPU_W15_IN2_SPACE_SHIFT)    & LITENPU_W15_SPACE_MASK;

        diag_puts(&w, "TILE op=");
        diag_puts(&w, diag_hw_op_name(op_mode));
        diag_puts(&w, " dt=(");
        diag_puts(&w, diag_dtype_name(in_dt));
        diag_putc(&w, ',');
        diag_puts(&w, diag_dtype_name(w_dt));
        diag_puts(&w, "->");
        diag_puts(&w, diag_dtype_name(out_dt));
        diag_puts(&w, ") m=");
        diag_put_u32(&w, m_valid);
        diag_puts(&w, " k=");
        diag_put_u32(&w, desc->k_len);
        diag_puts(&w, " in=s");
        diag_put_u32(&w, in_sp);
        diag_putc(&w, ':');
        diag_put_hex32(&w, desc->in_base, 1u);
        diag_puts(&w, " w=s");
        diag_put_u32(&w, w_sp);
        diag_putc(&w, ':');
        diag_put_hex32(&w, desc->weight_base, 1u);
        diag_puts(&w, " epi=s");
        diag_put_u32(&w, epi_sp);
        diag_putc(&w, ':');
        diag_put_hex32(&w, desc->epi_base, 1u);
        diag_puts(&w, " out=s");
        diag_put_u32(&w, out_sp);
        diag_putc(&w, ':');
        diag_put_hex32(&w, desc->out_base, 1u);
        diag_puts(&w, " in2=s");
        diag_put_u32(&w, in2_sp);
        diag_putc(&w, ':');
        diag_put_hex32(&w, desc->in2_base, 1u);
        diag_puts(&w, " flags=");
        diag_put_hex32(&w, fl, 8u);
        diag_puts(&w, " fence=");
        diag_put_u32(&w, fence);
    }

    diag_finish(&w);
    return w.len;
}

size_t litenpu_diag_format_snapshot(
    const litenpu_core_snapshot_t *snap,
    char                          *buf,
    size_t                         buf_cap)
{
    litenpu_diag_buf_t w;
    uint32_t s;

    w.buf = buf;
    w.cap = buf_cap;
    w.len = 0u;

    if (snap == NULL) {
        diag_puts(&w, "<null snapshot>");
        diag_finish(&w);
        return w.len;
    }

    diag_puts(&w, "core=");
    diag_put_u32(&w, snap->core_id);
    diag_puts(&w, " status=");
    diag_put_hex32(&w, snap->status, 2u);
    diag_puts(&w, " cmdq_status=");
    diag_put_hex32(&w, snap->cmdq_status, 8u);
    diag_puts(&w, " irq=(st=");
    diag_put_hex32(&w, snap->irq_status, 1u);
    diag_puts(&w, ",en=");
    diag_put_hex32(&w, snap->irq_enable, 1u);
    diag_puts(&w, ") ring=(base=");
    diag_put_hex64(&w, snap->cmdq_ring_base);
    diag_puts(&w, ",ord=");
    diag_put_u32(&w, snap->cmdq_ring_order);
    diag_puts(&w, ",wptr=");
    diag_put_u32(&w, snap->cmdq_wptr);
    diag_puts(&w, ",rptr=");
    diag_put_u32(&w, snap->cmdq_rptr);
    diag_puts(&w, ",seq=");
    diag_put_u32(&w, snap->cmdq_completed_seq);
    diag_puts(&w, ",err_idx=");
    diag_put_u32(&w, snap->cmdq_err_idx);
    diag_puts(&w, ") perf=(cyc=");
    diag_put_u32(&w, snap->perf_cycles);
    diag_puts(&w, ",stall=");
    diag_put_u32(&w, snap->perf_stall_cycles);
    diag_puts(&w, ",tmo=");
    diag_put_hex32(&w, snap->dma_timeout_cycles, 1u);
    diag_puts(&w, ") bases=[");
    for (s = 0u; s < 8u; ++s) {
        if (s > 0u) {
            diag_putc(&w, ',');
        }
        diag_put_hex64(&w, snap->base_regs[s]);
    }
    diag_putc(&w, ']');

    diag_finish(&w);
    return w.len;
}
