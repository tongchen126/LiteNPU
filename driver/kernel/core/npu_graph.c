// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Immutable kernel command graph validation, conservative/exact address-space
 * span calculation, versioned structural relocation validation, and
 * zero-TOCTOU descriptor storage (`NPU_IOC_GRAPH_CREATE` v1 and
 * `NPU_IOC_GRAPH_CREATE_V2`).
 */

#include <linux/errno.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

/* Relocation/Binding Contract Layout & Flag Parity ------------------------------------------- */

LITENPU_STATIC_ASSERT(LITENPU_NUM_BINDABLE_SPACES == LP_RELOC_BINDING_SPACE_COUNT,
		      npu_binding_space_count);
LITENPU_STATIC_ASSERT(sizeof(lp_reloc_binding_reloc_t) == sizeof(struct npu_graph_reloc_v2),
		      npu_reloc_v2_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, template_index) ==
		      offsetof(struct npu_graph_reloc_v2, template_index),
		      npu_reloc_v2_template);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, field_offset) ==
		      offsetof(struct npu_graph_reloc_v2, field_offset),
		      npu_reloc_v2_field);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, offset) ==
		      offsetof(struct npu_graph_reloc_v2, offset),
		      npu_reloc_v2_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, width) ==
		      offsetof(struct npu_graph_reloc_v2, width),
		      npu_reloc_v2_width);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, kind) ==
		      offsetof(struct npu_graph_reloc_v2, kind),
		      npu_reloc_v2_kind);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, space_id) ==
		      offsetof(struct npu_graph_reloc_v2, space_id),
		      npu_reloc_v2_space);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, flags) ==
		      offsetof(struct npu_graph_reloc_v2, flags),
		      npu_reloc_v2_flags);
LITENPU_STATIC_ASSERT(offsetof(lp_reloc_binding_reloc_t, reserved) ==
		      offsetof(struct npu_graph_reloc_v2, reserved),
		      npu_reloc_v2_reserved);
LITENPU_STATIC_ASSERT(LP_RELOC_BINDING_FLAG_READ == NPU_BIND_READ,
		      npu_bind_read_parity);
LITENPU_STATIC_ASSERT(LP_RELOC_BINDING_FLAG_WRITE == NPU_BIND_WRITE,
		      npu_bind_write_parity);
LITENPU_STATIC_ASSERT(LP_RELOC_BINDING_FLAG_NO_SYNC == NPU_BIND_NO_SYNC,
		      npu_bind_nosync_parity);
LITENPU_STATIC_ASSERT(LP_RELOC_BINDING_FLAG_MASK == NPU_BIND_FLAG_MASK,
		      npu_bind_mask_parity);

/* Generic Generated-Contract Descriptor Evaluation & Accounting -------------------------------- */

/*
 * Generic table-driven `HWTileDesc` validation/feature/span/accounting wrapper:
 * all field decoding, structural/config checks, feature requirements, spans, and
 * address-space accounting come from the generated descriptor contract evaluator.
 */
static int npu_eval_desc_words(struct npu_dev *nd, struct npu_graph *g,
			       const uint32_t words[LP_HWD_FIELD_COUNT],
			       u32 *feats_out)
{
	lp_hwd_eval_inputs_t in;
	lp_hwd_eval_result_t res;
	uint32_t sp;
	int rc;

	memset(&in, 0, sizeof(in));
	in.tile_m       = nd->tile_m ? nd->tile_m : (u32)LITENPU_DEFAULT_TILE_M;
	in.tile_n       = nd->tile_n ? nd->tile_n : (u32)LITENPU_DEFAULT_TILE_N;
	in.tile_k       = nd->tile_k ? nd->tile_k : (u32)LITENPU_DEFAULT_TILE_K;
	in.simd_k       = nd->simd_k ? nd->simd_k : (u32)LITENPU_DEFAULT_SIMD_K;
	in.lanes_n      = nd->lanes_n ? nd->lanes_n : (u32)LITENPU_DEFAULT_LANES_N;
	in.dma_bytes    = nd->dma_bytes ? nd->dma_bytes : (u32)LITENPU_DEFAULT_DMA_BYTES;
	in.feature_mask = nd->feature_mask_any;
	in.dtype_mask   = nd->dtype_mask;
	in.onchip_bytes = nd->onchip_per_core_bytes;

	rc = lp_hwd_eval_desc_ex(words, &in, &res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);
	if (rc != LP_HWD_RULE_OK)
		return (rc == LP_HWD_RULE_ERR_EACCES) ? -EACCES : -EINVAL;

	*feats_out |= res.required_features;
	g->used_space_mask |= res.used_space_mask;
	lp_reloc_binding_note_descriptor_access(g->space_access_flags, &res);
	for (sp = 1u; sp <= (u32)LP_HWD_ACCOUNT_BINDABLE_SPACE_MAX; ++sp) {
		if (res.min_space_bytes[sp] > g->min_space_bytes[sp])
			g->min_space_bytes[sp] = res.min_space_bytes[sp];
	}

	return 0;
}

static int npu_validate_and_account_desc(struct npu_dev *nd, struct npu_graph *g,
					 const litenpu_hw_tile_desc_t *d,
					 u32 *feats_out)
{
	uint32_t words[LP_HWD_FIELD_COUNT];

	/* The descriptor struct layout is static-asserted against generated offsets. */
	memcpy(words, d, sizeof(words));
	return npu_eval_desc_words(nd, g, words, feats_out);
}

/* Versioned Graph Create v2 Relocation / Template Validation ----------------------------------- */

static int npu_graph_apply_relocs_v2(struct npu_graph *g,
				     const struct npu_graph_reloc_v2 *urelocs,
				     u32 num_relocs, u8 *set_base_seen)
{
	u32 i;

	for (i = 0u; i < num_relocs; ++i) {
		lp_reloc_binding_reloc_t r;
		lp_reloc_binding_target_t target;
		uint32_t words[LP_HWD_FIELD_COUNT];
		uint32_t nbytes;
		u32 j;
		int hrc;

		memcpy(&r, &urelocs[i], sizeof(r));
		hrc = lp_reloc_binding_validate_fields(r.width, r.kind,
						      r.flags, r.reserved);
		if (hrc != LP_RELOC_BINDING_OK)
			return -EINVAL;
		if (!lp_reloc_binding_space_bindable((u32)r.space_id))
			return -EINVAL;
		if (r.template_index >= g->num_descs)
			return -EINVAL;
		if (lp_reloc_binding_width_bytes(r.width, &nbytes) !=
		    LP_RELOC_BINDING_OK)
			return -EINVAL;
		if (!lp_reloc_binding_target_fits(r.field_offset, r.width))
			return -EINVAL;
		if (!lp_reloc_binding_field_offset_aligned(r.width,
							   r.field_offset))
			return -EINVAL;

		/* Reject duplicate/overlapping byte targets within the same template. */
		for (j = 0u; j < i; ++j) {
			uint32_t pbytes;

			if (urelocs[j].template_index != r.template_index)
				continue;
			if (lp_reloc_binding_width_bytes(urelocs[j].width,
							 &pbytes) !=
			    LP_RELOC_BINDING_OK)
				return -EINVAL;
			if (lp_reloc_binding_ranges_overlap(
				    (uint64_t)urelocs[j].field_offset, pbytes,
				    (uint64_t)r.field_offset, nbytes))
				return -EINVAL;
		}

		memcpy(words, &g->descs[r.template_index], sizeof(words));
		hrc = lp_reloc_binding_resolve_target(
			words, &r,
			LP_RELOC_BINDING_CHECK_SPACE_BINDABLE |
			LP_RELOC_BINDING_CHECK_SET_BASE_ZERO_PAYLOAD,
			&target);
		if (hrc != LP_RELOC_BINDING_OK)
			return -EINVAL;

		if (r.width == NPU_GRAPH_RELOC_WIDTH_32) {
			hrc = lp_reloc_binding_patch_words(words, &target);
			if (hrc != LP_RELOC_BINDING_OK)
				return -EINVAL;
			memcpy(&g->descs[r.template_index], words, sizeof(words));
		} else {
			litenpu_graph_reloc_t *kr;

			if (g->relocs == NULL)
				return -ENOMEM;
			kr = &g->relocs[g->num_relocs];
			kr->desc_index = r.template_index;
			kr->space_id   = r.space_id;
			kr->irq_fence  = target.irq_fence;
			kr->reserved   = 0u;
			kr->base_delta = target.value;
			g->num_relocs++;
			if (kr->base_delta > g->max_reloc_delta[kr->space_id])
				g->max_reloc_delta[kr->space_id] = kr->base_delta;
			if (set_base_seen != NULL)
				set_base_seen[r.template_index] = 1u;
		}

		g->used_space_mask |= (1u << r.space_id);
	}

	return 0;
}

static int npu_validate_v2_descs(struct npu_dev *nd, struct npu_graph *g,
				 const u8 *set_base_seen, u32 *feats_out)
{
	u32 i;

	for (i = 0u; i < g->num_descs; ++i) {
		uint32_t words[LP_HWD_FIELD_COUNT];
		uint32_t w15;
		uint32_t opcode;
		int rc;

		memcpy(words, &g->descs[i], sizeof(words));
		w15 = lp_hwd_get_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
		opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
		if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
			if (lp_hwd_get_field_word(words, LP_HWD_FIELD_IN_BASE_WORD) != 0u ||
			    lp_hwd_get_field_word(words, LP_HWD_FIELD_WEIGHT_BASE_WORD) != 0u)
				return -EINVAL;
			if (set_base_seen == NULL || set_base_seen[i] == 0u)
				return -EINVAL;
		}
		rc = npu_eval_desc_words(nd, g, words, feats_out);
		if (rc != 0)
			return rc;
	}
	return 0;
}

/* Graph Storage, Reference Counting & IOCTL Publication --------------------------------------- */

static void npu_graph_free_storage(struct npu_graph *g)
{
	kvfree(g->descs);
	kvfree(g->relocs);
	g->descs = NULL;
	g->relocs = NULL;
}

static void npu_graph_release(struct kref *ref)
{
	struct npu_graph *g = container_of(ref, struct npu_graph, refcount);
	struct npu_file *nf = g->owner;

	npu_graph_free_storage(g);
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

static int npu_graph_publish(struct npu_file *nf, struct npu_graph *g, u32 *handle_out)
{
	struct npu_dev *nd = nf->nd;
	int id;

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		return -EBADF;
	}
	id = idr_alloc(&nd->graph_idr, g, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		mutex_unlock(&nd->obj_lock);
		return id;
	}
	g->handle = (u32)id;
	list_add_tail(&g->file_node, &nf->graph_list);
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	*handle_out = g->handle;
	return 0;
}

static void npu_graph_unpublish_on_fault(struct npu_dev *nd, struct npu_graph *g)
{
	mutex_lock(&nd->obj_lock);
	if (!list_empty(&g->file_node)) {
		list_del_init(&g->file_node);
		idr_remove(&nd->graph_idr, g->handle);
	}
	mutex_unlock(&nd->obj_lock);
	npu_graph_put(g);
}

/* Immutable Graph Create v1 (Zero-Reloc TILE-Only Policy) -------------------------------------- */

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_graph_create ioc;
	struct npu_graph *g;
	u32 accum_feats = 0u;
	u32 i;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.flags != 0u || ioc.num_descs == 0u || ioc.num_descs > NPU_UAPI_MAX_DESCS)
		return -EINVAL;
	/* v1 remains deterministic: explicit reject of relocations (no reinterpretation). */
	if (ioc.num_relocs != 0u || ioc.relocs_ptr != 0ULL)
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
		npu_graph_free_storage(g);
		kfree(g);
		return -EFAULT;
	}

	for (i = 0u; i < ioc.num_descs; ++i) {
		uint32_t words[LP_HWD_FIELD_COUNT];
		uint32_t w15;
		uint32_t opcode;

		memcpy(words, &g->descs[i], sizeof(words));
		w15 = lp_hwd_get_field_word(words, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD);
		opcode = lp_hwd_get_addr_space_cfg_opcode(w15);
		if (opcode != (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
			rc = -EINVAL;
			goto err;
		}
		rc = npu_eval_desc_words(nd, g, words, &accum_feats);
		if (rc != 0)
			goto err;
	}

	g->required_features = ioc.required_features | accum_feats;
	if ((g->required_features & nd->feature_mask_any) != g->required_features) {
		rc = -EINVAL;
		goto err;
	}
	g->space_access_valid = 1u;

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

	rc = npu_graph_publish(nf, g, &ioc.graph_handle);
	if (rc != 0) {
		npu_graph_free_storage(g);
		kfree(g);
		return rc;
	}

	ioc.used_space_mask = g->used_space_mask;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		npu_graph_unpublish_on_fault(nd, g);
		return -EFAULT;
	}

	return 0;

err:
	npu_graph_free_storage(g);
	kfree(g);
	return rc;
}

/* Immutable Graph Create v2 (TILE / OP_SET_BASE / OP_NOP_FENCE + Structural Relocs) ------------ */

long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_graph_create_v2 ioc;
	struct npu_graph_reloc_v2 *urelocs = NULL;
	struct npu_graph *g;
	u8 *set_base_seen = NULL;
	u32 accum_feats = 0u;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (uint32_t)sizeof(ioc) ||
	    ioc.flags != 0u || ioc.reserved0 != 0u || ioc.reserved1 != 0u)
		return -EINVAL;
	if (ioc.num_descs == 0u || ioc.num_descs > NPU_UAPI_MAX_DESCS)
		return -EINVAL;
	if (ioc.num_relocs > NPU_UAPI_MAX_RELOCS)
		return -EINVAL;
	if (ioc.descs_ptr == 0ULL)
		return -EINVAL;
	if ((ioc.num_relocs == 0u) != (ioc.relocs_ptr == 0ULL))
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
		npu_graph_free_storage(g);
		kfree(g);
		return -EFAULT;
	}

	if (ioc.num_relocs > 0u) {
		urelocs = kvcalloc(ioc.num_relocs, sizeof(*urelocs), GFP_KERNEL);
		g->relocs = kvcalloc(ioc.num_relocs, sizeof(*g->relocs), GFP_KERNEL);
		if (!urelocs || !g->relocs) {
			rc = -ENOMEM;
			goto err;
		}
		if (copy_from_user(urelocs,
				   (const void __user *)(uintptr_t)ioc.relocs_ptr,
				   (size_t)ioc.num_relocs * sizeof(*urelocs))) {
			rc = -EFAULT;
			goto err;
		}
	}

	set_base_seen = kvcalloc(ioc.num_descs, sizeof(*set_base_seen), GFP_KERNEL);
	if (!set_base_seen) {
		rc = -ENOMEM;
		goto err;
	}

	rc = npu_graph_apply_relocs_v2(g, urelocs, ioc.num_relocs, set_base_seen);
	if (rc != 0)
		goto err;

	rc = npu_validate_v2_descs(nd, g, set_base_seen, &accum_feats);
	if (rc != 0)
		goto err;

	kvfree(urelocs);
	urelocs = NULL;
	kvfree(set_base_seen);
	set_base_seen = NULL;

	g->required_features = ioc.required_features | accum_feats;
	if ((g->required_features & nd->feature_mask_any) != g->required_features) {
		rc = -EINVAL;
		goto err;
	}
	g->space_access_valid = 1u;

	g->cmd_graph.descs             = g->descs;
	g->cmd_graph.desc_bo           = NULL;
	g->cmd_graph.num_descs         = g->num_descs;
	g->cmd_graph.max_descs         = g->num_descs;
	g->cmd_graph.relocs            = (g->num_relocs > 0u) ? g->relocs : NULL;
	g->cmd_graph.num_relocs        = g->num_relocs;
	g->cmd_graph.max_relocs        = g->num_relocs;
	g->cmd_graph.required_features = g->required_features;
	g->cmd_graph.used_space_mask   = g->used_space_mask;
	g->cmd_graph.finalized         = true;

	rc = npu_graph_publish(nf, g, &ioc.graph_handle);
	if (rc != 0) {
		npu_graph_free_storage(g);
		kfree(g);
		return rc;
	}

	ioc.used_space_mask = g->used_space_mask;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		npu_graph_unpublish_on_fault(nd, g);
		return -EFAULT;
	}

	return 0;

err:
	kvfree(urelocs);
	kvfree(set_base_seen);
	npu_graph_free_storage(g);
	kfree(g);
	return rc;
}

/* Graph Destroy & File-Release Cleanup --------------------------------------------------------- */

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
