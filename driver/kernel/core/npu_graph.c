// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Immutable kernel command graph validation, conservative/exact address-space
 * span calculation, and zero-TOCTOU descriptor storage (`NPU_IOC_GRAPH_CREATE`).
 */

#include <linux/errno.h>
#include <linux/mm.h>
#include <linux/overflow.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

static bool npu_dtype_is_8bit(u32 dt)
{
	return (dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8);
}

static bool npu_dtype_is_out8_or_zero(u32 dt)
{
	return (dt == 0u || dt == LITENPU_DTYPE_INT8 || dt == LITENPU_DTYPE_UINT8);
}

static bool npu_dtype_is_4bit(u32 dt)
{
	return (dt == LITENPU_DTYPE_INT4 || dt == LITENPU_DTYPE_UINT4);
}

/*
 * Round `v` up to the DMA beat size. The RTL epilogue / index / parameter loaders always issue
 * whole-beat bursts (`align_up(n, dma_bytes)` in `core/buffers.py`, `core/dma_ops.py`,
 * `core/norm_reduce.py`), so the span a descriptor may touch is the *aligned* byte count.
 */
static u64 npu_align_span(u64 v, u32 beat)
{
	if (beat <= 1u || v == 0ULL)
		return v;
	if ((beat & (beat - 1u)) == 0u)
		return (v + (u64)(beat - 1u)) & ~((u64)(beat - 1u));
	if (v <= (u64)U32_MAX) {
		u32 q = (((u32)v - 1u) / beat) + 1u;

		return (u64)q * (u64)beat;
	}
	/* Fallback 64-bit / 32-bit binary long division avoids RV32 `__udivdi3`/`__umoddi3`. */
	{
		u64 n = v - 1ULL;
		u64 d = (u64)beat;
		u64 q = 0ULL;
		u64 rem = 0ULL;
		int bit;

		for (bit = 63; bit >= 0; --bit) {
			rem = (rem << 1) | ((n >> (unsigned)bit) & 1ULL);
			if (rem >= d) {
				rem -= d;
				q |= (1ULL << (unsigned)bit);
			}
		}
		return (q + 1ULL) * d;
	}
}

static int npu_account_ptr(struct npu_dev *nd, struct npu_graph *g,
			   u32 space_id, u32 off32, u64 span)
{
	u64 end;

	if (space_id == LITENPU_SPACE_RAW)
		return -EINVAL;

	if (check_add_overflow((u64)off32, span, &end))
		return -EINVAL;

	if (space_id == LITENPU_SPACE_ONCHIP) {
		if (nd->onchip_per_core_bytes == 0 || end > nd->onchip_per_core_bytes)
			return -EACCES;
		return 0;
	}

	if (space_id >= LITENPU_NUM_BINDABLE_SPACES)
		return -EINVAL;

	g->used_space_mask |= (1u << space_id);
	if (end > g->min_space_bytes[space_id])
		g->min_space_bytes[space_id] = end;

	return 0;
}

static int npu_validate_and_account_desc(struct npu_dev *nd, struct npu_graph *g,
					 const litenpu_hw_tile_desc_t *d,
					 u32 *feats_out)
{
	u32 tm = nd->tile_m ? nd->tile_m : LITENPU_DEFAULT_TILE_M;
	u32 tn = nd->tile_n ? nd->tile_n : LITENPU_DEFAULT_TILE_N;
	u32 tk = nd->tile_k ? nd->tile_k : LITENPU_DEFAULT_TILE_K;
	u32 dma_b = nd->dma_bytes ? nd->dma_bytes : LITENPU_DEFAULT_DMA_BYTES;

	u32 w15 = d->addr_space_cfg;
	u32 opcode = (w15 >> LITENPU_W15_DESC_OPCODE_SHIFT) & LITENPU_W15_DESC_OPCODE_MASK;
	u32 in_sp = (w15 >> LITENPU_W15_IN_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
	u32 w_sp = (w15 >> LITENPU_W15_WEIGHT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
	u32 epi_sp = (w15 >> LITENPU_W15_EPI_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
	u32 out_sp = (w15 >> LITENPU_W15_OUT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
	u32 in2_sp = (w15 >> LITENPU_W15_IN2_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;
	u32 lut_sp = (w15 >> LITENPU_W15_LUT_SPACE_SHIFT) & LITENPU_W15_SPACE_MASK;

	u32 flags = d->flags;
	bool accum_out = (flags & LITENPU_FLAG_ACCUM_OUT) != 0u;
	bool per_channel = (flags & LITENPU_FLAG_PER_CHANNEL) != 0u;
	u32 op_mode = (flags >> LITENPU_FLAG_OP_MODE_SHIFT) & LITENPU_FLAG_OP_MODE_MASK;
	u32 in_dt = (flags >> LITENPU_FLAG_IN_DTYPE_SHIFT) & LITENPU_FLAG_IN_DTYPE_MASK;
	u32 w_dt = (flags >> LITENPU_FLAG_W_DTYPE_SHIFT) & LITENPU_FLAG_W_DTYPE_MASK;
	u32 m_valid = (flags >> LITENPU_FLAG_M_VALID_SHIFT) & LITENPU_FLAG_M_VALID_MASK;
	u32 out_dt = (flags >> LITENPU_FLAG_OUT_DTYPE_SHIFT) & LITENPU_FLAG_OUT_DTYPE_MASK;
	bool fused_lut = (flags & LITENPU_FLAG_FUSED_LUT) != 0u;
	bool asym_w_zp = (flags & LITENPU_FLAG_ASYM_W_ZP) != 0u;
	bool modifier = (flags & LITENPU_FLAG_MODIFIER) != 0u;
	bool spatial_im2col = (flags & LITENPU_FLAG_SPATIAL_IM2COL) != 0u;
	bool tile_blocked_in = (d->quant_cfg & LITENPU_QUANT_TILE_BLOCKED_IN) != 0u;
	bool has_u8 = (in_dt == LITENPU_DTYPE_UINT8 ||
		       w_dt == LITENPU_DTYPE_UINT8 ||
		       out_dt == LITENPU_DTYPE_UINT8);
	u32 eff_m;
	u32 desc_feats = 0u;

	bool in_used = false, w_used = false, epi_used = false;
	bool out_used = false, in2_used = false, lut_used = false;
	u64 in_span = 0, w_span = 0, epi_span = 0;
	u64 out_span = 0, in2_span = 0, lut_span = 0;
	int rc;

	/* Reject OP_SET_BASE, OP_NOP_FENCE, and all non-TILE opcodes. */
	if (opcode == LITENPU_DESC_OP_SET_BASE || opcode != LITENPU_DESC_OP_TILE)
		return -EINVAL;

	if (m_valid > tm)
		return -EINVAL;
	eff_m = (m_valid == 0u) ? tm : m_valid;

	switch (op_mode) {
	case LITENPU_HW_OP_GEMM: {
		bool is_w4 = npu_dtype_is_4bit(w_dt);
		u32 k_len = d->k_len;

		if (k_len == 0u || k_len < tk)
			return -EINVAL;
		if ((tk & (tk - 1u)) == 0u && (k_len & (tk - 1u)) != 0u)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;
		if (!npu_dtype_is_8bit(w_dt) && !is_w4)
			return -EINVAL;

		desc_feats = LITENPU_FEAT_CORE_BASE;
		if (is_w4 || modifier)
			desc_feats |= LITENPU_FEAT_LOWBIT;
		if (fused_lut || asym_w_zp || has_u8)
			desc_feats |= LITENPU_FEAT_POINTWISE;

		in_used = true;
		if (spatial_im2col) {
			u32 in_h = (d->spatial_cfg >> 16) & 0xFFFFu;
			u32 in_w = d->spatial_cfg & 0xFFFFu;
			u32 c_blks = d->in2_base & 0xFFFFu;

			desc_feats |= LITENPU_FEAT_SPATIAL2D;
			if (in_h == 0u || in_w == 0u || d->in_row_stride < tk || c_blks == 0u)
				return -EINVAL;
			/*
			 * The RTL walks `c_blks` channel tiles of `tk` bytes inside each pixel row; if
			 * they do not fit in `in_row_stride` the DMA reads far past the accounted span.
			 */
			if ((u64)c_blks * (u64)tk > (u64)d->in_row_stride)
				return -EINVAL;
			in_span = (u64)in_h * (u64)in_w * (u64)d->in_row_stride;
		} else if (tile_blocked_in) {
			in_span = (u64)tm * (u64)k_len;
		} else {
			in_span = ((u64)(eff_m - 1u) * (u64)d->in_row_stride) + (u64)k_len;
		}

		w_used = true;
		if (!is_w4) {
			if (modifier)
				return -EINVAL;
			w_span = (u64)k_len * (u64)tn;
		} else {
			u32 num_kt = k_len / tk;
			u64 ktile_b = ((u64)tn * (u64)tk) >> 1;

			if (!modifier) {
				w_span = (u64)num_kt * ktile_b;
			} else {
				u32 grp_kt_sh = (d->window_cfg >> LITENPU_WIN_GRP_KT_SHIFT_OFF) &
						LITENPU_WIN_GRP_KT_SHIFT_MASK;
				u64 group_size;
				u64 num_grps;
				u64 hdr_b;

				if (grp_kt_sh > 4u)
					return -EINVAL;
				group_size = (u64)tk << grp_kt_sh;
				if (group_size == 0ULL)
					return -EINVAL;
				/* 32-bit div avoids RV32 `__udivdi3`/`__umoddi3` when `group_size < k_len`. */
				if ((u64)k_len <= group_size)
					num_grps = 1ULL;
				else
					num_grps = (u64)(1u + ((k_len - 1u) / (u32)group_size));
				hdr_b = npu_align_span(2ULL * (u64)tn, dma_b);
				w_span = (num_grps * hdr_b) + ((u64)num_kt * ktile_b);
			}
		}

		if (accum_out) {
			epi_used = true;
			/* RTL always loads ALIGN(12*tn, dma_b) bytes, also when per_channel == 0. */
			epi_span = npu_align_span((u64)tn * (u64)LITENPU_CHANNEL_EPILOGUE_BYTES,
						  dma_b);
			out_used = true;
			out_span = ((u64)(eff_m - 1u) * (u64)d->out_row_stride) + (u64)tn;
			if (fused_lut) {
				lut_used = true;
				lut_span = (u64)LITENPU_LUT_BYTES;
			}
		}
		break;
	}

	case LITENPU_HW_OP_DW_CONV:
	case LITENPU_HW_OP_MAXPOOL:
	case LITENPU_HW_OP_AVGPOOL: {
		u32 in_h = (d->spatial_cfg >> 16) & 0xFFFFu;
		u32 in_w = d->spatial_cfg & 0xFFFFu;
		u32 aux = d->window_cfg & 0xFFu;
		bool pool_bypass = (op_mode == LITENPU_HW_OP_MAXPOOL) &&
				   ((aux & LITENPU_SPATIAL_AUX_POOL_BYPASS) != 0u);

		if (spatial_im2col || modifier)
			return -EINVAL;
		if (in_h == 0u || in_w == 0u || d->in_row_stride < tn)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;

		desc_feats = LITENPU_FEAT_SPATIAL2D;
		if (fused_lut || asym_w_zp || has_u8)
			desc_feats |= LITENPU_FEAT_POINTWISE;

		in_used = true;
		in_span = (((u64)in_h * (u64)in_w - 1ULL) * (u64)d->in_row_stride) + (u64)tn;

		if (op_mode == LITENPU_HW_OP_DW_CONV) {
			u32 kh = ((d->window_cfg >> 28) & 0xFu) |
				 ((d->quant_cfg & LITENPU_QUANT_WIN_KH_HI) ? 16u : 0u);
			u32 kw = ((d->window_cfg >> 24) & 0xFu) |
				 ((d->quant_cfg & LITENPU_QUANT_WIN_KW_HI) ? 16u : 0u);

			if (kh == 0u || kw == 0u || !npu_dtype_is_8bit(w_dt))
				return -EINVAL;
			w_used = true;
			w_span = (u64)kh * (u64)kw * (u64)tn;
		}

		if (accum_out) {
			if (!pool_bypass) {
				epi_used = true;
				/* Same whole-table burst as GEMM (not gated on per_channel). */
				epi_span = npu_align_span((u64)tn * (u64)LITENPU_CHANNEL_EPILOGUE_BYTES,
							  dma_b);
			}
			out_used = true;
			out_span = ((u64)(eff_m - 1u) * (u64)d->out_row_stride) + (u64)tn;
			if (fused_lut) {
				lut_used = true;
				lut_span = (u64)LITENPU_LUT_BYTES;
			}
		}
		break;
	}

	case LITENPU_HW_OP_ELEMWISE_ADD:
	case LITENPU_HW_OP_ELEMWISE_MUL: {
		u32 r_chunk = d->spatial_cfg & 0xFFFFu;
		u32 row_bytes = d->k_len;

		if (spatial_im2col || row_bytes == 0u)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_8bit(w_dt) ||
		    !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;
		if (r_chunk == 0u)
			r_chunk = eff_m;

		desc_feats = LITENPU_FEAT_POINTWISE;
		in_used  = true;
		in_span  = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->in_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		in2_used = true;
		in2_span = modifier ?
			   (u64)row_bytes :
			   ((r_chunk > 1u) ?
			    (((u64)(r_chunk - 1u) * (u64)d->in2_stride) + (u64)row_bytes) :
			    (u64)row_bytes);
		epi_used = true;
		/* RTL (`is_pw_epi`) loads ALIGN(24, dma_b) for both ADD and MUL (MUL used to be 12). */
		epi_span = npu_align_span(2ULL * (u64)LITENPU_CHANNEL_EPILOGUE_BYTES, dma_b);
		if (fused_lut && epi_span < (64ULL + (u64)LITENPU_LUT_BYTES))
			epi_span = 64ULL + (u64)LITENPU_LUT_BYTES;
		out_used = true;
		out_span = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		break;
	}

	case LITENPU_HW_OP_LUT_ACT: {
		u32 r_chunk = d->spatial_cfg & 0xFFFFu;
		u32 row_bytes = d->k_len;

		if (spatial_im2col || row_bytes == 0u)
			return -EINVAL;
		if (r_chunk == 0u)
			r_chunk = eff_m;

		desc_feats = LITENPU_FEAT_POINTWISE;
		in_used  = true;
		in_span  = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->in_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		out_used = true;
		out_span = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		lut_used = true;
		lut_span = (u64)LITENPU_LUT_BYTES;
		break;
	}

	case LITENPU_HW_OP_DMA_2D_OP: {
		u32 submode = d->window_cfg & 0xFFu;
		u32 row_bytes = d->k_len;

		if (spatial_im2col || row_bytes == 0u)
			return -EINVAL;

		desc_feats = LITENPU_FEAT_POINTWISE;
		if (submode == LITENPU_DMA_OP_COPY_2D) {
			u32 r_chunk = d->spatial_cfg & 0xFFFFu;

			if (r_chunk == 0u)
				r_chunk = eff_m;
			in_used  = true;
			in_span  = (r_chunk > 1u) ?
				   (((u64)(r_chunk - 1u) * (u64)d->in_row_stride) + (u64)row_bytes) :
				   (u64)row_bytes;
			out_used = true;
			out_span = (r_chunk > 1u) ?
				   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
				   (u64)row_bytes;
		} else if (submode == LITENPU_DMA_OP_FILL_CONST) {
			u32 r_chunk = d->spatial_cfg & 0xFFFFu;

			if (r_chunk == 0u)
				r_chunk = eff_m;
			out_used = true;
			out_span = (r_chunk > 1u) ?
				   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
				   (u64)row_bytes;
		} else if (submode == LITENPU_DMA_OP_RESIZE_NN) {
			u32 in_h = (d->spatial_cfg >> 16) & 0xFFFFu;
			u32 in_w = d->spatial_cfg & 0xFFFFu;
			u32 sh = (d->window_cfg >> 20) & 0xFu;
			u32 sw = (d->window_cfg >> 16) & 0xFu;

			if (in_h == 0u || in_w == 0u || sh == 0u || sw == 0u)
				return -EINVAL;
			in_used  = true;
			in_span  = (((u64)in_h - 1ULL) * (u64)d->in_row_stride) +
				   ((u64)in_w * (u64)row_bytes);
			out_used = true;
			out_span = ((((u64)in_h * (u64)sh) - 1ULL) * (u64)d->out_row_stride) +
				   ((u64)in_w * (u64)sw * (u64)row_bytes);
		} else if (submode == LITENPU_DMA_OP_GATHER_ROWS) {
			u32 r_chunk = d->spatial_cfg & 0xFFFFu;
			u32 vocab_rows = d->tile_coord;

			if (r_chunk == 0u)
				r_chunk = eff_m;
			/* Require explicit vocab_rows so hardware bounds-checks every index. */
			if (vocab_rows == 0u)
				return -EINVAL;

			in_used  = true;
			in_span  = ((u64)(vocab_rows - 1u) * (u64)d->in_row_stride) + (u64)row_bytes;
			in2_used = true;
			/* Index words are fetched in whole `dma_b` beats (`GATH_IDX_CMD`). */
			in2_span = npu_align_span((u64)r_chunk * 4ULL, dma_b);
			out_used = true;
			out_span = (r_chunk > 1u) ?
				   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
				   (u64)row_bytes;
		} else {
			return -EINVAL;
		}
		break;
	}

	case LITENPU_HW_OP_TRANSPOSE_2D: {
		u32 n_valid = d->tile_coord & 0xFFu;
		u32 eff_n;

		if (spatial_im2col || fused_lut || n_valid > tn)
			return -EINVAL;
		if (d->in_row_stride < tn || d->out_row_stride < tm)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;

		eff_n = (n_valid == 0u) ? tn : n_valid;
		desc_feats = LITENPU_FEAT_TRANSFORMER | (has_u8 ? LITENPU_FEAT_POINTWISE : 0u);

		in_used  = true;
		in_span  = ((u64)(eff_m - 1u) * (u64)d->in_row_stride) + (u64)tn;
		out_used = true;
		out_span = ((u64)(eff_n - 1u) * (u64)d->out_row_stride) + (u64)tm;
		break;
	}

	case LITENPU_HW_OP_BMM_DYN: {
		u32 k_len = d->k_len;
		u32 n_valid = d->tile_coord & 0xFFu;
		u32 eff_n;
		u32 min_b_str = modifier ? tk : tn;

		if (spatial_im2col || k_len == 0u || k_len < tk || n_valid > tn)
			return -EINVAL;
		if ((tk & (tk - 1u)) == 0u && (k_len & (tk - 1u)) != 0u)
			return -EINVAL;
		if (d->in2_stride < min_b_str)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_8bit(w_dt) ||
		    !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;

		eff_n = (n_valid == 0u) ? tn : n_valid;
		desc_feats = LITENPU_FEAT_TRANSFORMER |
			     ((fused_lut || has_u8) ? LITENPU_FEAT_POINTWISE : 0u);

		in_used  = true;
		in_span  = ((u64)(eff_m - 1u) * (u64)d->in_row_stride) + (u64)k_len;
		in2_used = true;
		in2_span = modifier ?
			   (((u64)(eff_n - 1u) * (u64)d->in2_stride) + (u64)k_len) :
			   (((u64)(k_len - 1u) * (u64)d->in2_stride) + (u64)tn);

		if (accum_out) {
			epi_used = true;
			/* per_channel: ALIGN(12*tn); scalar BMM (`is_bmm_scalar`): ALIGN(16). */
			epi_span = per_channel ?
				   npu_align_span((u64)tn * (u64)LITENPU_CHANNEL_EPILOGUE_BYTES, dma_b) :
				   npu_align_span(16ULL, dma_b);
			out_used = true;
			out_span = ((u64)(eff_m - 1u) * (u64)d->out_row_stride) + (u64)tn;
			if (fused_lut) {
				w_used = true;
				w_span = (u64)LITENPU_LUT_BYTES;
			}
		}
		break;
	}

	case LITENPU_HW_OP_LAYERNORM:
	case LITENPU_HW_OP_RMSNORM:
	case LITENPU_HW_OP_ROW_SOFTMAX: {
		u32 r_chunk = d->spatial_cfg & 0xFFFFu;
		u32 c_valid = (d->spatial_cfg >> 16) & 0xFFFFu;
		u32 row_bytes = d->k_len;

		if (spatial_im2col || fused_lut || row_bytes == 0u ||
		    row_bytes > LITENPU_DEFAULT_NORM_MAX_ROW_BYTES)
			return -EINVAL;
		if (!npu_dtype_is_8bit(in_dt) || !npu_dtype_is_out8_or_zero(out_dt))
			return -EINVAL;
		if (r_chunk == 0u)
			r_chunk = eff_m;
		if (c_valid == 0u)
			c_valid = row_bytes;

		desc_feats = LITENPU_FEAT_TRANSFORMER | (has_u8 ? LITENPU_FEAT_POINTWISE : 0u);

		in_used  = true;
		in_span  = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->in_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		epi_used = true;
		/* `NormReduceEngine` loads ALIGN(start_recs * 12, dma_b) parameter bytes. */
		if (op_mode == LITENPU_HW_OP_ROW_SOFTMAX) {
			epi_span = npu_align_span((u64)LITENPU_CHANNEL_EPILOGUE_BYTES, dma_b);
		} else {
			epi_span = npu_align_span((1ULL + (per_channel ? (u64)c_valid : 1ULL)) *
						  (u64)LITENPU_CHANNEL_EPILOGUE_BYTES, dma_b);
		}
		out_used = true;
		out_span = (r_chunk > 1u) ?
			   (((u64)(r_chunk - 1u) * (u64)d->out_row_stride) + (u64)row_bytes) :
			   (u64)row_bytes;
		break;
	}

	default:
		return -EINVAL;
	}

	if ((desc_feats & nd->feature_mask_any) != desc_feats)
		return -EINVAL;

	if (in_used) {
		rc = npu_account_ptr(nd, g, in_sp, d->in_base, in_span);
		if (rc)
			return rc;
	}
	if (w_used) {
		rc = npu_account_ptr(nd, g, w_sp, d->weight_base, w_span);
		if (rc)
			return rc;
	}
	if (epi_used) {
		rc = npu_account_ptr(nd, g, epi_sp, d->epi_base, epi_span);
		if (rc)
			return rc;
	}
	if (out_used) {
		rc = npu_account_ptr(nd, g, out_sp, d->out_base, out_span);
		if (rc)
			return rc;
	}
	if (in2_used) {
		rc = npu_account_ptr(nd, g, in2_sp, d->in2_base, in2_span);
		if (rc)
			return rc;
	}
	if (lut_used) {
		rc = npu_account_ptr(nd, g, lut_sp, d->in2_stride, lut_span);
		if (rc)
			return rc;
	}

	*feats_out |= desc_feats;
	return 0;
}

static void npu_graph_release(struct kref *ref)
{
	struct npu_graph *g = container_of(ref, struct npu_graph, refcount);
	struct npu_file *nf = g->owner;

	kvfree(g->descs);
	kvfree(g->relocs);
	kfree(g);

	if (nf)
		npu_file_put(nf);
}

void npu_graph_get(struct npu_graph *g)
{
	if (g)
		kref_get(&g->refcount);
}

void npu_graph_put(struct npu_graph *g)
{
	if (g)
		kref_put(&g->refcount, npu_graph_release);
}

struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 handle, int *err_out)
{
	struct npu_dev *nd = nf->nd;
	struct npu_graph *g;

	if (handle == 0) {
		*err_out = -EINVAL;
		return NULL;
	}

	mutex_lock(&nd->obj_lock);
	g = idr_find(&nd->graph_idr, handle);
	if (!g) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -ENOENT;
		return NULL;
	}
	if (g->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -EPERM;
		return NULL;
	}
	kref_get(&g->refcount);
	mutex_unlock(&nd->obj_lock);

	*err_out = 0;
	return g;
}

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_graph_create ioc;
	struct npu_graph *g;
	u32 accum_feats = 0u;
	u32 i;
	int id;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.flags != 0u || ioc.num_descs == 0u || ioc.num_descs > NPU_UAPI_MAX_DESCS)
		return -EINVAL;
	if (ioc.num_relocs > NPU_UAPI_MAX_RELOCS || ioc.num_relocs != 0u)
		return -EINVAL;
	if (ioc.descs_ptr == 0ULL)
		return -EINVAL;
	if ((ioc.required_features & nd->feature_mask_any) != ioc.required_features)
		return -EINVAL;

	g = kzalloc(sizeof(*g), GFP_KERNEL);
	if (!g)
		return -ENOMEM;

	kref_init(&g->refcount);
	g->nd         = nd;
	g->owner      = nf;
	g->num_descs  = ioc.num_descs;
	g->num_relocs = 0u;
	INIT_LIST_HEAD(&g->file_node);

	g->descs = kvcalloc(ioc.num_descs, sizeof(litenpu_hw_tile_desc_t), GFP_KERNEL);
	if (!g->descs) {
		kfree(g);
		return -ENOMEM;
	}

	if (copy_from_user(g->descs, (const void __user *)(uintptr_t)ioc.descs_ptr,
			   (size_t)ioc.num_descs * sizeof(litenpu_hw_tile_desc_t))) {
		kvfree(g->descs);
		kfree(g);
		return -EFAULT;
	}

	for (i = 0u; i < ioc.num_descs; ++i) {
		rc = npu_validate_and_account_desc(nd, g, &g->descs[i], &accum_feats);
		if (rc) {
			kvfree(g->descs);
			kfree(g);
			return rc;
		}
	}

	g->required_features = ioc.required_features | accum_feats;
	if ((g->required_features & nd->feature_mask_any) != g->required_features) {
		kvfree(g->descs);
		kfree(g);
		return -EINVAL;
	}

	g->cmd_graph.descs             = g->descs;
	g->cmd_graph.desc_bo           = NULL;
	g->cmd_graph.num_descs         = g->num_descs;
	g->cmd_graph.max_descs         = g->num_descs;
	g->cmd_graph.relocs            = NULL;
	g->cmd_graph.num_relocs        = 0u;
	g->cmd_graph.max_relocs        = 0u;
	g->cmd_graph.required_features = g->required_features;
	g->cmd_graph.used_space_mask   = g->used_space_mask;
	g->cmd_graph.finalized         = true;

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		kvfree(g->descs);
		kfree(g);
		return -EBADF;
	}
	id = idr_alloc(&nd->graph_idr, g, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		mutex_unlock(&nd->obj_lock);
		kvfree(g->descs);
		kfree(g);
		return id;
	}
	g->handle = (u32)id;
	list_add_tail(&g->file_node, &nf->graph_list);
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	ioc.graph_handle    = g->handle;
	ioc.used_space_mask = g->used_space_mask;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		mutex_lock(&nd->obj_lock);
		if (!list_empty(&g->file_node)) {
			list_del_init(&g->file_node);
			idr_remove(&nd->graph_idr, g->handle);
		}
		mutex_unlock(&nd->obj_lock);
		npu_graph_put(g);
		return -EFAULT;
	}

	return 0;
}

long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_graph_destroy ioc;
	struct npu_graph *g;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.graph_handle == 0)
		return -EINVAL;

	mutex_lock(&nd->obj_lock);
	g = idr_find(&nd->graph_idr, ioc.graph_handle);
	if (!g) {
		mutex_unlock(&nd->obj_lock);
		return -ENOENT;
	}
	if (g->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		return -EPERM;
	}
	idr_remove(&nd->graph_idr, g->handle);
	list_del_init(&g->file_node);
	mutex_unlock(&nd->obj_lock);

	npu_graph_put(g);
	return 0;
}

void npu_graph_release_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;
	struct npu_graph *g;

	for (;;) {
		mutex_lock(&nd->obj_lock);
		g = list_first_entry_or_null(&nf->graph_list, struct npu_graph, file_node);
		if (!g) {
			mutex_unlock(&nd->obj_lock);
			break;
		}
		list_del_init(&g->file_node);
		idr_remove(&nd->graph_idr, g->handle);
		mutex_unlock(&nd->obj_lock);

		npu_graph_put(g);
	}
}
