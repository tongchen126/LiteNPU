#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P7-W2 kernel Graph Create v2 relocation/template validation matrix (ASAN+UBSAN).

Compiles the real ``driver/kernel/core/npu_graph.c`` against the host kernel shim
and exercises the versioned ``NPU_IOC_GRAPH_CREATE_V2`` UAPI:

  * TILE/OP_SET_BASE/OP_NOP_FENCE templates + structural relocation records;
  * width-32 TILE field patches (ABS_BASE=0 / BASE_PLUS_OFFSET=offset), field/
    space consistency, bounds/alignment/cross-template/duplicate/overflow rejects;
  * width-64 OP_SET_BASE base binding conversion into kernel-owned
    ``litenpu_graph_reloc_t`` entries with payload-zero/address-free template
    enforcement and required-reloc rejects;
  * reserved/version/size/header/feature negatives, zero-TOCTOU immutable copies,
    destroy/release cleanup (ASAN leak detection on all error/cleanup paths).
"""

from __future__ import annotations

import unittest

from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase

GRAPH_V2_HARNESS_C = r'''/* Host harness: npu_graph.c Graph Create v2 validation/relocation matrix. */
#include "npu_graph.c"

unsigned long jiffies;

static int g_fail;
static int g_nf_puts;
void npu_file_put(struct npu_file *nf) { if (nf) g_nf_puts++; }

#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

#define ND_DTYPE_MASK ((1u << LITENPU_DTYPE_INT8) | (1u << LITENPU_DTYPE_UINT8) | \
		       (1u << LITENPU_DTYPE_INT4) | (1u << LITENPU_DTYPE_UINT4))

static struct npu_dev *mk_nd(void)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	nd->tile_m = 16u; nd->tile_n = 16u; nd->tile_k = 16u;
	nd->simd_k = 8u; nd->lanes_n = 8u;
	nd->dma_bytes = 16u;
	nd->feature_mask_any = 0xFu;
	nd->dtype_mask = ND_DTYPE_MASK;
	nd->onchip_per_core_bytes = 0x10000ULL;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->graph_idr);
	return nd;
}

static struct npu_file *mk_nf(struct npu_dev *nd)
{
	struct npu_file *nf = calloc(1, sizeof(*nf));
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->graph_list);
	return nf;
}

static void free_env(struct npu_dev *nd, struct npu_file *nf)
{
	npu_graph_release_file(nf);
	idr_destroy(&nd->graph_idr);
	mutex_destroy(&nd->obj_lock);
	free(nf);
	free(nd);
}

static u32 w15_spaces(u32 in, u32 w, u32 epi, u32 out, u32 in2, u32 lut)
{
	return litenpu_pack_addr_space_cfg((u8)in, (u8)w, (u8)epi, (u8)out,
					   (u8)in2, (u8)lut, 0u, 0u, 0u);
}

static void make_fill_desc(litenpu_hw_tile_desc_t *d)
{
	memset(d, 0, sizeof(*d));
	d->flags = ((u32)LITENPU_HW_OP_DMA_2D_OP << LITENPU_FLAG_OP_MODE_SHIFT) |
		   ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_IN_DTYPE_SHIFT) |
		   ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_W_DTYPE_SHIFT) |
		   ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_OUT_DTYPE_SHIFT);
	d->addr_space_cfg = w15_spaces(NPU_SPACE_INPUT, NPU_SPACE_WEIGHTS,
				       NPU_SPACE_AUX_KV, NPU_SPACE_OUTPUT,
				       NPU_SPACE_LUT, NPU_SPACE_LUT);
	d->window_cfg = (u32)LITENPU_DMA_OP_FILL_CONST;
	d->spatial_cfg = 1u;
	d->k_len = 64u;
	d->out_row_stride = 64u;
}

static void make_set_base_desc(litenpu_hw_tile_desc_t *d, u32 space_id, u8 irq_fence)
{
	uint32_t w[16];
	lp_hwd_desc_make_set_base(w, (u8)space_id, 0ULL, irq_fence);
	memcpy(d, w, sizeof(*d));
}

static void make_nop_desc(litenpu_hw_tile_desc_t *d, u8 irq_fence)
{
	uint32_t w[16];
	lp_hwd_desc_make_nop_fence(w, irq_fence);
	memcpy(d, w, sizeof(*d));
}

static void make_base_descs(litenpu_hw_tile_desc_t d[3])
{
	make_fill_desc(&d[0]);
	make_set_base_desc(&d[1], NPU_SPACE_OUTPUT, 0u);
	make_nop_desc(&d[2], 0u);
}

static void make_base_relocs(struct npu_graph_reloc_v2 r[2])
{
	memset(r, 0, 2u * sizeof(*r));
	r[0].template_index = 0u;
	r[0].field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
	r[0].offset = 64ULL;
	r[0].width = NPU_GRAPH_RELOC_WIDTH_32;
	r[0].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
	r[0].space_id = NPU_SPACE_OUTPUT;
	r[1].template_index = 1u;
	r[1].field_offset = LP_HWD_FIELD_IN_BASE_OFFSET;
	r[1].offset = 0ULL;
	r[1].width = NPU_GRAPH_RELOC_WIDTH_64;
	r[1].kind = NPU_GRAPH_RELOC_KIND_ABS_BASE;
	r[1].space_id = NPU_SPACE_OUTPUT;
}

static u32 desc_field(const litenpu_hw_tile_desc_t *d, u32 word_idx)
{
	uint32_t w[16];
	lp_hwd_desc_unpack((const uint8_t *)d, w);
	return lp_hwd_get_field_word(w, word_idx);
}

static u64 desc_payload(const litenpu_hw_tile_desc_t *d)
{
	uint32_t w[16];
	lp_hwd_desc_unpack((const uint8_t *)d, w);
	return ((u64)lp_hwd_get_field_word(w, LP_HWD_FIELD_WEIGHT_BASE_WORD) << 32) |
	       (u64)lp_hwd_get_field_word(w, LP_HWD_FIELD_IN_BASE_WORD);
}

static int v2_create_ex(
	struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
	const struct npu_graph_reloc_v2 *relocs, u32 num_relocs,
	u32 required_features, u32 flags, u32 abi_version, u32 struct_size,
	u32 reserved0, u32 reserved1, u32 *handle_out, u32 *mask_out)
{
	struct npu_ioc_graph_create_v2 ioc;
	int rc;
	memset(&ioc, 0, sizeof(ioc));
	ioc.descs_ptr = (descs != NULL) ? (u64)(uintptr_t)descs : 0ULL;
	ioc.relocs_ptr = (relocs != NULL && num_relocs > 0u)
		? (u64)(uintptr_t)relocs : 0ULL;
	ioc.num_descs = num_descs;
	ioc.num_relocs = num_relocs;
	ioc.required_features = required_features;
	ioc.flags = flags;
	ioc.abi_version = abi_version;
	ioc.struct_size = struct_size;
	ioc.reserved0 = reserved0;
	ioc.reserved1 = reserved1;
	rc = (int)npu_ioctl_graph_create_v2(nf, (unsigned long)&ioc);
	if (rc == 0) {
		if (handle_out != NULL) *handle_out = ioc.graph_handle;
		if (mask_out != NULL) *mask_out = ioc.used_space_mask;
	}
	return rc;
}

static int v2_create(
	struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
	const struct npu_graph_reloc_v2 *relocs, u32 num_relocs,
	u32 *handle_out, u32 *mask_out)
{
	return v2_create_ex(nf, descs, num_descs, relocs, num_relocs, 0u, 0u,
			    NPU_UAPI_ABI_VERSION, (u32)sizeof(struct npu_ioc_graph_create_v2),
			    0u, 0u, handle_out, mask_out);
}

static int v2_try_fail(
	struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
	const struct npu_graph_reloc_v2 *relocs, u32 num_relocs,
	u32 flags, u32 abi_version, u32 struct_size, u32 reserved0, u32 reserved1)
{
	u32 h = 0u;
	u32 mask = 0u;
	int rc = v2_create_ex(nf, descs, num_descs, relocs, num_relocs, 0u, flags,
			      abi_version, struct_size, reserved0, reserved1, &h, &mask);
	if (rc == 0 && h != 0u) {
		struct npu_ioc_graph_destroy d;
		memset(&d, 0, sizeof(d));
		d.graph_handle = h;
		(void)npu_ioctl_graph_destroy(nf, (unsigned long)&d);
	}
	return rc;
}

static int v2_destroy(struct npu_file *nf, u32 handle)
{
	struct npu_ioc_graph_destroy d;
	memset(&d, 0, sizeof(d));
	d.graph_handle = handle;
	return (int)npu_ioctl_graph_destroy(nf, (unsigned long)&d);
}

static int v2_bad_reloc_ok(
	struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
	const struct npu_graph_reloc_v2 *relocs, u32 num_relocs)
{
	return v2_try_fail(nf, descs, num_descs, relocs, num_relocs, 0u,
			   NPU_UAPI_ABI_VERSION,
			   (u32)sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL;
}

int main(void)
{
	struct npu_dev *nd = mk_nd();
	struct npu_file *nf = mk_nf(nd);
	litenpu_hw_tile_desc_t d[3], dbad;
	struct npu_graph_reloc_v2 r[2], rbad[2], rmulti[6];
	struct npu_graph *g;
	struct npu_ioc_graph_create_v2 ioc;
	u32 h = 0u, mask = 0u;
	int rc;

	/* Positive TILE + OP_SET_BASE + NOP_FENCE with width32 + width64 relocs. */
	make_base_descs(d);
	make_base_relocs(r);
	rc = v2_create(nf, d, 3u, r, 2u, &h, &mask);
	CHECK("v2_positive_create_ok", rc == 0 && h != 0u &&
	      mask == (1u << NPU_SPACE_OUTPUT));
	g = (struct npu_graph *)idr_find(&nd->graph_idr, h);
	CHECK("v2_positive_graph_copy_fields",
	      g != NULL && g->num_descs == 3u && g->num_relocs == 1u &&
	      g->relocs != NULL && g->cmd_graph.relocs == g->relocs &&
	      g->relocs[0].desc_index == 1u &&
	      g->relocs[0].space_id == NPU_SPACE_OUTPUT &&
	      g->relocs[0].irq_fence == 0u &&
	      g->relocs[0].base_delta == 0ULL &&
	      g->max_reloc_delta[NPU_SPACE_OUTPUT] == 0ULL);
	{
		/* Independent fixed-role table for the validated filler descriptor:
		 * only its OUT operand is used (WRITE on OUTPUT); OP_SET_BASE/NOP add
		 * no data access. Do not derive this expectation via the helper. */
		static const u8 expected[LP_RELOC_BINDING_SPACE_COUNT] = {
			[NPU_SPACE_OUTPUT] = NPU_BIND_WRITE
		};

		CHECK("v2_positive_space_access_derived",
		      g != NULL && g->space_access_valid == 1u &&
		      memcmp(g->space_access_flags, expected,
			     sizeof(expected)) == 0 &&
		      lp_reloc_binding_binding_flags_for_space(
			      g->space_access_flags, NPU_SPACE_OUTPUT, 0u) ==
			      NPU_BIND_WRITE &&
		      lp_reloc_binding_binding_flags_for_space(
			      g->space_access_flags, NPU_SPACE_OUTPUT, 1u) ==
			      (NPU_BIND_WRITE | NPU_BIND_NO_SYNC) &&
		      lp_reloc_binding_binding_flags_for_space(
			      g->space_access_flags, NPU_SPACE_INPUT, 0u) == 0u &&
		      lp_reloc_binding_binding_flags_for_space(
			      g->space_access_flags, NPU_SPACE_ARENA, 1u) ==
			      NPU_BIND_NO_SYNC);
	}
	CHECK("v2_positive_width32_patch",
	      desc_field(&g->descs[0], LP_HWD_FIELD_OUT_BASE_WORD) == 64u &&
	      g->min_space_bytes[NPU_SPACE_OUTPUT] == 128ULL);
	CHECK("v2_positive_setbase_zero_payload",
	      lp_hwd_get_addr_space_cfg_opcode(
	          desc_field(&g->descs[1], LP_HWD_FIELD_ADDR_SPACE_CFG_WORD)) ==
	          LP_HWD_DESC_OPCODE_OP_SET_BASE &&
	      desc_payload(&g->descs[1]) == 0ULL);
	CHECK("v2_positive_user_template_unchanged",
	      desc_field(&d[0], LP_HWD_FIELD_OUT_BASE_WORD) == 0u);

	/* Zero-TOCTOU: mutate user descriptors/relocs after create. */
	d[0].out_base = 999u;
	d[1].in_base = 0xDEADu;
	r[0].offset = 888ULL;
	r[1].offset = 777ULL;
	CHECK("v2_zero_toctou_kernel_copy_immutable",
	      desc_field(&g->descs[0], LP_HWD_FIELD_OUT_BASE_WORD) == 64u &&
	      desc_payload(&g->descs[1]) == 0ULL &&
	      g->relocs[0].base_delta == 0ULL);
	CHECK("v2_destroy_ok", v2_destroy(nf, h) == 0);
	CHECK("v2_destroy_twice_enoent", v2_destroy(nf, h) == -ENOENT);

	/* Width32 ABS_BASE writes 0 (plan semantics) regardless of template/offset; BASE_PLUS_OFFSET writes offset. */
	make_fill_desc(&d[0]);
	d[0].out_base = 123u;
	memset(rbad, 0, sizeof(rbad));
	rbad[0].template_index = 0u;
	rbad[0].field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
	rbad[0].offset = 999ULL;
	rbad[0].width = NPU_GRAPH_RELOC_WIDTH_32;
	rbad[0].kind = NPU_GRAPH_RELOC_KIND_ABS_BASE;
	rbad[0].space_id = NPU_SPACE_OUTPUT;
	rc = v2_create(nf, d, 1u, rbad, 1u, &h, &mask);
	CHECK("v2_positive_abs_base_writes_zero", rc == 0 && h != 0u);
	g = (struct npu_graph *)idr_find(&nd->graph_idr, h);
	CHECK("v2_positive_abs_base_value",
	      g != NULL &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_OUT_BASE_WORD) == 0u &&
	      g->min_space_bytes[NPU_SPACE_OUTPUT] == 64ULL &&
	      desc_field(&d[0], LP_HWD_FIELD_OUT_BASE_WORD) == 123u);
	(void)v2_destroy(nf, h);

	/* All allowed width32 fields + all bindable spaces 1..6 + LUT space for in2_stride. */
	make_fill_desc(&d[0]);
	d[0].addr_space_cfg = litenpu_pack_addr_space_cfg(
	    NPU_SPACE_WEIGHTS, NPU_SPACE_ARENA, NPU_SPACE_INPUT,
	    NPU_SPACE_OUTPUT, NPU_SPACE_AUX_KV, NPU_SPACE_LUT, 0u, 0u, 0u);
	memset(rmulti, 0, sizeof(rmulti));
	{
		static const struct { u32 off; u32 space; u64 val; } tbl[6] = {
			{ LP_HWD_FIELD_IN_BASE_OFFSET, NPU_SPACE_WEIGHTS, 0ULL },
			{ LP_HWD_FIELD_WEIGHT_BASE_OFFSET, NPU_SPACE_ARENA, 16ULL },
			{ LP_HWD_FIELD_EPI_BASE_OFFSET, NPU_SPACE_INPUT, 32ULL },
			{ LP_HWD_FIELD_OUT_BASE_OFFSET, NPU_SPACE_OUTPUT, 64ULL },
			{ LP_HWD_FIELD_IN2_BASE_OFFSET, NPU_SPACE_AUX_KV, 0ULL },
			{ LP_HWD_FIELD_IN2_STRIDE_OFFSET, NPU_SPACE_LUT, 32ULL },
		};
		u32 i;
		for (i = 0u; i < 6u; ++i) {
			rmulti[i].template_index = 0u;
			rmulti[i].field_offset = tbl[i].off;
			rmulti[i].offset = tbl[i].val;
			rmulti[i].width = NPU_GRAPH_RELOC_WIDTH_32;
			rmulti[i].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
			rmulti[i].space_id = tbl[i].space;
		}
	}
	rc = v2_create(nf, d, 1u, rmulti, 6u, &h, &mask);
	CHECK("v2_positive_all_fields_spaces_create", rc == 0 && h != 0u &&
	      mask == 0x7Eu); /* bits 1..6 */
	g = (struct npu_graph *)idr_find(&nd->graph_idr, h);
	CHECK("v2_positive_all_fields_spaces_patch",
	      g != NULL &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_IN_BASE_WORD) == 0u &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_WEIGHT_BASE_WORD) == 16u &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_EPI_BASE_WORD) == 32u &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_OUT_BASE_WORD) == 64u &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_IN2_BASE_WORD) == 0u &&
	      desc_field(&g->descs[0], LP_HWD_FIELD_IN2_STRIDE_WORD) == 32u &&
	      g->min_space_bytes[NPU_SPACE_OUTPUT] == 128ULL);
	{
		/* Independent fixed-role table: the filler op uses only OUT (WRITE on
		 * OUTPUT) even though all six TILE width32 fields are relocated. */
		static const u8 expected[LP_RELOC_BINDING_SPACE_COUNT] = {
			[NPU_SPACE_OUTPUT] = NPU_BIND_WRITE
		};

		CHECK("v2_positive_all_fields_space_access",
		      g != NULL && g->space_access_valid == 1u &&
		      memcmp(g->space_access_flags, expected,
			     sizeof(expected)) == 0);
	}
	(void)v2_destroy(nf, h);

	/* OP_SET_BASE IRQ_FENCE preserved on width64 reloc; NOP_FENCE irq accepted. */
	make_base_descs(d);
	make_set_base_desc(&d[1], NPU_SPACE_OUTPUT, 1u);
	make_nop_desc(&d[2], 1u);
	make_base_relocs(r);
	rc = v2_create(nf, d, 3u, r, 2u, &h, &mask);
	CHECK("v2_positive_setbase_irq_fence_create", rc == 0 && h != 0u);
	g = (struct npu_graph *)idr_find(&nd->graph_idr, h);
	CHECK("v2_positive_setbase_irq_fence_reloc",
	      g != NULL && g->relocs != NULL && g->relocs[0].irq_fence == 1u);
	(void)v2_destroy(nf, h);

	/* Header / limits negatives. */
	make_base_descs(d);
	make_base_relocs(r);
	CHECK("v2_reject_flags", v2_try_fail(nf, d, 3u, r, 2u, 1u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_bad_abi", v2_try_fail(nf, d, 3u, r, 2u, 0u, 1u,
	      sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_bad_struct_size", v2_try_fail(nf, d, 3u, r, 2u, 0u,
	      NPU_UAPI_ABI_VERSION, 55u, 0u, 0u) == -EINVAL);
	CHECK("v2_reject_reserved0", v2_try_fail(nf, d, 3u, r, 2u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 1u, 0u) == -EINVAL);
	CHECK("v2_reject_reserved1", v2_try_fail(nf, d, 3u, r, 2u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 1u) == -EINVAL);
	CHECK("v2_reject_zero_descs", v2_try_fail(nf, d, 0u, r, 2u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_too_many_descs", v2_try_fail(nf, d, NPU_UAPI_MAX_DESCS + 1u,
	      r, 0u, 0u, NPU_UAPI_ABI_VERSION,
	      sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_too_many_relocs", v2_try_fail(nf, d, 3u, r,
	      NPU_UAPI_MAX_RELOCS + 1u, 0u, NPU_UAPI_ABI_VERSION,
	      sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_null_descs_ptr", v2_try_fail(nf, NULL, 1u, NULL, 0u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	CHECK("v2_reject_relocs_ptr_null_nr", v2_try_fail(nf, d, 3u, NULL, 1u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	memset(&ioc, 0, sizeof(ioc));
	ioc.descs_ptr = (u64)(uintptr_t)d;
	ioc.relocs_ptr = 0x1234ULL;
	ioc.num_descs = 3u;
	ioc.num_relocs = 0u;
	ioc.abi_version = NPU_UAPI_ABI_VERSION;
	ioc.struct_size = sizeof(ioc);
	CHECK("v2_reject_relocs_ptr_nonzero_nr0",
	      npu_ioctl_graph_create_v2(nf, (unsigned long)&ioc) == -EINVAL);
	nd->feature_mask_any = 0u;
	CHECK("v2_reject_required_features", v2_try_fail(nf, d, 3u, r, 2u, 0u,
	      NPU_UAPI_ABI_VERSION, sizeof(struct npu_ioc_graph_create_v2), 0u, 0u) == -EINVAL);
	nd->feature_mask_any = 0xFu;

	/* Reloc record structural negatives. */
	make_base_descs(d);
	make_base_relocs(r);
	rbad[0] = r[0]; rbad[1] = r[0];
	rbad[0].flags = 1u;
	CHECK("v2_reject_reloc_flags", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].reserved = 1u;
	CHECK("v2_reject_reloc_reserved", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].width = 48u;
	CHECK("v2_reject_reloc_width", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].kind = 2u;
	CHECK("v2_reject_reloc_kind", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].space_id = NPU_SPACE_WEIGHTS - 1u; /* RAW 0 */
	CHECK("v2_reject_reloc_space_raw", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].space_id = 7u;
	CHECK("v2_reject_reloc_space_onchip", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].space_id = 8u;
	CHECK("v2_reject_reloc_space_too_big", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].template_index = 3u;
	CHECK("v2_reject_reloc_template_oob", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].field_offset = 62u;
	CHECK("v2_reject_reloc_field_cross_template", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].field_offset = 5u;
	CHECK("v2_reject_reloc_field_unaligned", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].field_offset = LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET;
	CHECK("v2_reject_reloc_field_disallowed", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	rbad[0] = r[0]; rbad[0].offset = 0x100000000ULL;
	CHECK("v2_reject_reloc_width32_offset_overflow", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));

	/* Opcode/width/field/space target rules. */
	/* width32 on OP_SET_BASE */
	rbad[0] = r[0]; rbad[0].template_index = 1u; rbad[0].field_offset = 4u;
	CHECK("v2_reject_width32_on_set_base", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* width64 on TILE */
	rbad[0] = r[0]; rbad[0].width = NPU_GRAPH_RELOC_WIDTH_64;
	rbad[0].field_offset = LP_HWD_FIELD_IN_BASE_OFFSET;
	CHECK("v2_reject_width64_on_tile", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* width64 field_offset must be 4 on OP_SET_BASE */
	rbad[0] = r[1]; rbad[0].field_offset = 8u;
	CHECK("v2_reject_width64_bad_field", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* width32 on NOP_FENCE */
	rbad[0] = r[0]; rbad[0].template_index = 2u; rbad[0].field_offset = 4u;
	CHECK("v2_reject_width32_on_nop", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* width64 on NOP_FENCE */
	rbad[0] = r[1]; rbad[0].template_index = 2u;
	CHECK("v2_reject_width64_on_nop", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* space mismatch width32 out_base (descriptor out_space=OUTPUT, reloc ARENA) */
	rbad[0] = r[0]; rbad[0].space_id = NPU_SPACE_ARENA;
	CHECK("v2_reject_width32_space_mismatch", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* space mismatch width64 OP_SET_BASE (descriptor op_space=OUTPUT, reloc ARENA) */
	rbad[0] = r[1]; rbad[0].space_id = NPU_SPACE_ARENA;
	CHECK("v2_reject_width64_space_mismatch", v2_bad_reloc_ok(nf, d, 3u, rbad, 1u));
	/* in2_stride maps to lut_space: mismatch with OUTPUT fails */
	make_fill_desc(&dbad);
	rbad[0] = r[0];
	rbad[0].field_offset = LP_HWD_FIELD_IN2_STRIDE_OFFSET;
	rbad[0].space_id = NPU_SPACE_OUTPUT;
	CHECK("v2_reject_in2_stride_lut_space_mismatch", v2_bad_reloc_ok(nf, &dbad, 1u, rbad, 1u));
	/* missing width64 reloc for OP_SET_BASE (only width32 reloc supplied) */
	CHECK("v2_reject_missing_width64_set_base_reloc", v2_bad_reloc_ok(nf, d, 3u, r, 1u));
	/* duplicate width32 target */
	rbad[0] = r[0]; rbad[1] = r[0];
	CHECK("v2_reject_duplicate_width32_target", v2_bad_reloc_ok(nf, d, 3u, rbad, 2u));
	/* duplicate width64 target */
	rbad[0] = r[1]; rbad[1] = r[1];
	CHECK("v2_reject_duplicate_width64_target", v2_bad_reloc_ok(nf, d, 3u, rbad, 2u));

	/* OP_SET_BASE address-free payload / required space / ONCHIP rejects. */
	make_base_descs(d);
	make_base_relocs(r);
	{
		uint32_t w[16];
		memcpy(w, &d[1], sizeof(w));
		lp_hwd_set_field_word(w, LP_HWD_FIELD_IN_BASE_WORD, 1u);
		memcpy(&d[1], w, sizeof(d[1]));
	}
	CHECK("v2_reject_set_base_nonzero_payload", v2_bad_reloc_ok(nf, d, 3u, r, 2u));
	make_base_descs(d);
	make_set_base_desc(&d[1], 7u, 0u); /* ONCHIP OP_SET_BASE */
	make_base_relocs(r);
	r[1].space_id = 7u;
	CHECK("v2_reject_set_base_onchip_space", v2_bad_reloc_ok(nf, d, 3u, r, 2u));
	make_set_base_desc(&d[1], 0u, 0u); /* RAW OP_SET_BASE */
	make_base_relocs(r);
	r[1].space_id = 0u;
	CHECK("v2_reject_set_base_raw_space", v2_bad_reloc_ok(nf, d, 3u, r, 2u));
	make_base_descs(d);
	{
		uint32_t w[16];
		memcpy(w, &d[2], sizeof(w));
		lp_hwd_set_field_word(w, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD,
				      lp_hwd_get_field_word(w, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD) |
				      (1u << 18));
		memcpy(&d[2], w, sizeof(d[2]));
	}
	CHECK("v2_reject_nop_reserved_bits", v2_bad_reloc_ok(nf, d, 3u, r, 2u));

	/* Descriptor evaluator negatives: unknown opcode, bad full-config, reserved TILE bits. */
	make_fill_desc(&dbad);
	dbad.addr_space_cfg = (dbad.addr_space_cfg & ~(0xFu << LITENPU_W15_DESC_OPCODE_SHIFT)) |
			      (7u << LITENPU_W15_DESC_OPCODE_SHIFT);
	CHECK("v2_reject_unknown_opcode", v2_bad_reloc_ok(nf, &dbad, 1u, NULL, 0u));
	make_fill_desc(&dbad);
	dbad.k_len = 63u; /* not DMA aligned -> full evaluator config reject */
	CHECK("v2_reject_bad_desc_config", v2_bad_reloc_ok(nf, &dbad, 1u, NULL, 0u));

	/* Error paths did not publish any graph; successful create/destroy/release is leak-free. */
	CHECK("v2_error_paths_idr_empty", idr_find(&nd->graph_idr, 1u) == NULL);
	make_base_descs(d);
	make_base_relocs(r);
	rc = v2_create(nf, d, 3u, r, 2u, &h, &mask);
	CHECK("v2_final_create_ok", rc == 0 && h != 0u);
	CHECK("v2_final_destroy_ok", v2_destroy(nf, h) == 0);

	free_env(nd, nf);
	CHECK("v2_release_balanced_nf_puts", g_nf_puts == 5);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

class TestKernelGraphRelocBinding(KernelHostTestBase):
    def test_graph_v2_validation_and_reloc_matrix_asan_ubsan(self) -> None:
        out = self._build_run("graph_v2_reloc_matrix", GRAPH_V2_HARNESS_C)
        for name in (
            "v2_positive_create_ok", "v2_positive_graph_copy_fields",
            "v2_positive_space_access_derived",
            "v2_positive_width32_patch", "v2_positive_setbase_zero_payload",
            "v2_positive_user_template_unchanged", "v2_zero_toctou_kernel_copy_immutable",
            "v2_positive_abs_base_writes_zero", "v2_positive_abs_base_value",
            "v2_positive_all_fields_spaces_create", "v2_positive_all_fields_spaces_patch",
            "v2_positive_all_fields_space_access",
            "v2_positive_setbase_irq_fence_create", "v2_positive_setbase_irq_fence_reloc",
            "v2_reject_flags", "v2_reject_bad_abi", "v2_reject_bad_struct_size",
            "v2_reject_reserved0", "v2_reject_reserved1", "v2_reject_zero_descs",
            "v2_reject_too_many_descs", "v2_reject_too_many_relocs",
            "v2_reject_null_descs_ptr", "v2_reject_relocs_ptr_null_nr",
            "v2_reject_relocs_ptr_nonzero_nr0", "v2_reject_required_features",
            "v2_reject_reloc_flags", "v2_reject_reloc_reserved",
            "v2_reject_reloc_width", "v2_reject_reloc_kind",
            "v2_reject_reloc_space_raw", "v2_reject_reloc_space_onchip",
            "v2_reject_reloc_space_too_big", "v2_reject_reloc_template_oob",
            "v2_reject_reloc_field_cross_template", "v2_reject_reloc_field_unaligned",
            "v2_reject_reloc_field_disallowed",
            "v2_reject_reloc_width32_offset_overflow",
            "v2_reject_width32_on_set_base", "v2_reject_width64_on_tile",
            "v2_reject_width64_bad_field", "v2_reject_width32_on_nop",
            "v2_reject_width64_on_nop", "v2_reject_width32_space_mismatch",
            "v2_reject_width64_space_mismatch",
            "v2_reject_in2_stride_lut_space_mismatch",
            "v2_reject_missing_width64_set_base_reloc",
            "v2_reject_duplicate_width32_target",
            "v2_reject_duplicate_width64_target",
            "v2_reject_set_base_nonzero_payload",
            "v2_reject_set_base_onchip_space",
            "v2_reject_set_base_raw_space",
            "v2_reject_nop_reserved_bits", "v2_reject_unknown_opcode",
            "v2_reject_bad_desc_config", "v2_final_create_ok", "v2_final_destroy_ok",
            "v2_release_balanced_nf_puts",
        ):
            self.assertIn(f"PASS {name}", out)


if __name__ == "__main__":
    unittest.main()
