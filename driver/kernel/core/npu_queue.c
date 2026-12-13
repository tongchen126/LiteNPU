// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Kernel job submission, batching, fence lifecycle, edge-PLIC IRQ handling,
 * progress watchdog, `poll()`, and selective per-core cleanup on `release()`.
 */

#include <linux/errno.h>
#include <linux/jiffies.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/poll.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "npu_drv.h"
#include "litenpu_internal.h"

int npu_errno_from_litenpu(int rc)
{
	switch (rc) {
	case LITENPU_OK:
	case LITENPU_POLL_DONE:
		return 0;
	case LITENPU_ERR_NULL_PTR:
	case LITENPU_ERR_ALIGNMENT:
	case LITENPU_ERR_INVALID_ARG:
	case LITENPU_ERR_HW_CAPS_MISMATCH:
	case LITENPU_ERR_UNSUPPORTED_OP:
	case LITENPU_ERR_UNSUPPORTED_DTYPE:
	case LITENPU_ERR_BOUNDS:
		return -EINVAL;
	case LITENPU_ERR_BAD_ABI:
		return -EPROTO;
	case LITENPU_ERR_NO_MEM:
	case LITENPU_ERR_POOL_EXHAUSTED:
		return -ENOMEM;
	case LITENPU_ERR_NOT_FOUND:
	case LITENPU_ERR_JOB_NOT_FOUND:
		return -ENOENT;
	case LITENPU_ERR_BUSY:
	case LITENPU_ERR_JOB_BUSY:
	case LITENPU_ERR_JOB_TABLE_FULL:
		return -EBUSY;
	case LITENPU_ERR_HAL_TIMEOUT:
		return -ETIMEDOUT;
	case LITENPU_ERR_HAL_DMA:
	case LITENPU_ERR_HAL_CFG:
	case LITENPU_ERR_IO:
	case LITENPU_ERR_CORE_RESET:
	case LITENPU_ERR_BACKEND:
	default:
		return -EIO;
	}
}

/* Cumulative Core Cycle Tracking & IRQ Handling ------------------------------------------------ */

/*
 * Fold the current HW cycle counters into the cumulative per-core totals.
 * Caller holds `nd->irq_lock`; the CSR reads are inside the lock so a concurrent baseline reset
 * (`npu_prepare_core_cycle_baseline`) can never be interleaved between read and delta update.
 */
static void npu_sample_core_cycles_locked(struct npu_dev *nd, u32 core_id,
					  u64 *total_hw_out, u64 *total_stall_out)
{
	struct npu_core_hw *chw = &nd->cores[core_id];
	u32 cur_perf;
	u32 cur_stall;
	u32 delta_perf;
	u32 delta_stall;

	cur_perf  = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_CYCLES);
	cur_stall = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_STALL_CYCLES);

	delta_perf  = (cur_perf >= chw->last_perf_cyc) ?
		      (cur_perf - chw->last_perf_cyc) : cur_perf;
	delta_stall = (cur_stall >= chw->last_stall_cyc) ?
		      (cur_stall - chw->last_stall_cyc) : cur_stall;
	chw->last_perf_cyc       = cur_perf;
	chw->last_stall_cyc      = cur_stall;
	chw->total_hw_cycles    += (u64)delta_perf;
	chw->total_stall_cycles += (u64)delta_stall;
	if (total_hw_out)
		*total_hw_out = chw->total_hw_cycles;
	if (total_stall_out)
		*total_stall_out = chw->total_stall_cycles;
}

static void npu_sample_core_cycles(struct npu_dev *nd, u32 core_id,
				   u64 *total_hw_out, u64 *total_stall_out)
{
	unsigned long flags;

	spin_lock_irqsave(&nd->irq_lock, flags);
	npu_sample_core_cycles_locked(nd, core_id, total_hw_out, total_stall_out);
	spin_unlock_irqrestore(&nd->irq_lock, flags);
}

void npu_core_handle_irq(struct npu_dev *nd, u32 core_id)
{
	u32 status;
	u32 iter;
	bool handled = false;
	unsigned long flags;

	if (!nd || core_id >= nd->num_cores)
		return;

	/* Loop reading & W1C-writing IRQ_STATUS until 0 for edge-triggered PLIC safety. */
	spin_lock_irqsave(&nd->irq_lock, flags);
	for (iter = 0u; iter < 16u; ++iter) {
		status = nd->transport->reg_read32(nd, core_id, LITENPU_REG_IRQ_STATUS);
		if (status == 0xFFFFFFFFu || (status & LITENPU_IRQ_ALL_MASK) == 0u)
			break;
		nd->transport->reg_write32(nd, core_id, LITENPU_REG_IRQ_STATUS,
					   status & LITENPU_IRQ_ALL_MASK);
		handled = true;
		atomic_or((int)(1u << core_id), &nd->irq_pending_mask);
	}
	spin_unlock_irqrestore(&nd->irq_lock, flags);

	if (handled) {
		atomic_inc(&nd->irq_seq);
		wake_up_interruptible_all(&nd->irq_wq);
	}
}

/* Initialization & Shutdown -------------------------------------------------------------------- */

int npu_queue_init(struct npu_dev *nd)
{
	litenpu_device_cfg_t cfg;
	litenpu_device_info_t info;
	u32 c;
	int rc;

	npu_init_backend_ops(nd);
	litenpu_device_cfg_init_default(&cfg);
	npu_init_platform_hooks(&cfg.platform_hooks);
	cfg.enable_irqs        = (nd->num_irqs > 0u);
	cfg.default_timeout_ms = 5000u;

	rc = litenpu_open_with_backend(&nd->backend_ops, nd, false, &cfg, &nd->ldev);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	rc = litenpu_get_device_info(nd->ldev, &info);
	if (rc != LITENPU_OK) {
		litenpu_close(nd->ldev);
		nd->ldev = NULL;
		return npu_errno_from_litenpu(rc);
	}

	nd->hw_abi_version      = info.abi_version;
	nd->tile_m              = info.tile_m;
	nd->tile_n              = info.tile_n;
	nd->tile_k              = info.tile_k;
	nd->simd_k              = info.simd_k;
	nd->lanes_n             = info.lanes_n;
	nd->dma_bytes           = info.dma_bytes;
	nd->feature_mask        = info.feature_mask;
	nd->feature_mask_any    = info.feature_mask_any;
	nd->dtype_mask          = info.dtype_mask;
	nd->mem_total_bytes     = nd->pool_size ? nd->pool_size : info.mem_total_bytes;
	nd->onchip_total_bytes  = info.onchip_total_bytes;
	nd->onchip_per_core_bytes = nd->ldev->cores[0].caps.onchip_bytes;
	for (c = 1u; c < nd->num_cores; ++c) {
		u64 oc = nd->ldev->cores[c].caps.onchip_bytes;
		if (oc < nd->onchip_per_core_bytes)
			nd->onchip_per_core_bytes = oc;
	}

	return 0;
}

void npu_queue_shutdown(struct npu_dev *nd)
{
	if (nd->ldev) {
		litenpu_close(nd->ldev);
		nd->ldev = NULL;
	}
}

/* Fence Helpers -------------------------------------------------------------------------------- */

/*
 * Lifetime: `npu_fence_entry_alloc()` returns the *creator* reference. `npu_register_fence_entry()`
 * adds the *registration* reference (idr + `nf->fence_list`, which also pins `nf`). Every waiter
 * takes its own reference via `npu_fence_lookup_get()`. Whoever removes the entry from the idr
 * (`npu_fence_unregister()` == true) owns dropping the registration reference, so concurrent
 * waiters / release can never double-free or double-`npu_file_put()`.
 */

static void npu_fence_free_bo_refs(struct npu_fence_entry *fe)
{
	u32 i;

	if (!fe->bo_refs)
		return;

	for (i = 0u; i < fe->num_bo_refs; ++i) {
		if (fe->bo_refs[i].bo)
			npu_bo_put(fe->bo_refs[i].bo);
	}
	kvfree(fe->bo_refs);
	fe->bo_refs     = NULL;
	fe->num_bo_refs = 0u;
}

static void npu_fence_release(struct kref *ref)
{
	struct npu_fence_entry *fe = container_of(ref, struct npu_fence_entry, refcount);
	struct npu_file *nf = fe->owner;

	npu_fence_free_bo_refs(fe);
	if (fe->hw_fences && fe->hw_fences != &fe->inline_fence)
		kvfree(fe->hw_fences);
	mutex_destroy(&fe->lock);
	kfree(fe);
	if (nf)
		npu_file_put(nf);
}

static void npu_fence_put(struct npu_fence_entry *fe)
{
	if (fe)
		kref_put(&fe->refcount, npu_fence_release);
}

static struct npu_fence_entry *npu_fence_entry_alloc(struct npu_dev *nd)
{
	struct npu_fence_entry *fe;

	fe = kzalloc(sizeof(*fe), GFP_KERNEL);
	if (!fe)
		return NULL;

	kref_init(&fe->refcount);
	mutex_init(&fe->lock);
	INIT_LIST_HEAD(&fe->file_node);
	fe->nd = nd;
	return fe;
}

/* HW fence item array: inline for a single item, else `kvcalloc` (may exceed KMALLOC_MAX_SIZE). */
static int npu_fence_alloc_items(struct npu_fence_entry *fe, u32 count)
{
	if (count == 1u) {
		fe->hw_fences = &fe->inline_fence;
	} else {
		fe->hw_fences = kvcalloc(count, sizeof(*fe->hw_fences), GFP_KERNEL);
		if (!fe->hw_fences)
			return -ENOMEM;
	}
	fe->num_hw_fences = count;
	return 0;
}

/* Returns a referenced entry (caller must `npu_fence_put()`), or NULL with `*err_out` set. */
static struct npu_fence_entry *npu_fence_lookup_get(struct npu_file *nf, u32 fence_id,
						    int *err_out)
{
	struct npu_dev *nd = nf->nd;
	struct npu_fence_entry *fe;

	if (fence_id == 0u) {
		*err_out = -EINVAL;
		return NULL;
	}

	mutex_lock(&nd->obj_lock);
	fe = idr_find(&nd->fence_idr, fence_id);
	if (!fe) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -ENOENT;
		return NULL;
	}
	if (fe->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -EPERM;
		return NULL;
	}
	/* Registration reference is still held while the entry is in the idr. */
	kref_get(&fe->refcount);
	mutex_unlock(&nd->obj_lock);

	*err_out = 0;
	return fe;
}

/*
 * Remove `fe` from the idr / file list. Returns true for exactly one caller, which then owns the
 * registration reference and must `npu_fence_put()` it.
 */
static bool npu_fence_unregister(struct npu_file *nf, struct npu_fence_entry *fe)
{
	struct npu_dev *nd = nf->nd;
	bool removed = false;

	mutex_lock(&nd->obj_lock);
	if (!list_empty(&fe->file_node)) {
		idr_remove(&nd->fence_idr, fe->fence_id);
		list_del_init(&fe->file_node);
		removed = true;
	}
	mutex_unlock(&nd->obj_lock);
	return removed;
}

/* Wait for (and consume) every still-pending HW fence so no job can touch `fe`'s BOs afterwards. */
static void npu_fence_drain_hw(struct npu_dev *nd, struct npu_fence_entry *fe)
{
	u32 k;

	mutex_lock(&fe->lock);
	for (k = 0u; k < fe->num_hw_fences; ++k) {
		struct npu_hw_fence_item *item = &fe->hw_fences[k];

		if (item->done)
			continue;
		(void)litenpu_wait(nd->ldev, item->fence, 5000u);
		item->done = true;
	}
	mutex_unlock(&fe->lock);
}

/* Progress Watchdog Check (Only resets core if HW truly stalled with active jobs) ------------- */

static void npu_check_progress_watchdog(struct npu_dev *nd, u32 core_id)
{
	litenpu_device_t *ldev = nd->ldev;
	litenpu_core_state_t *core;
	u64 now_us;
	u64 stall_thresh_us;
	u32 cur_rptr;
	u32 cur_perf;

	if (!ldev || core_id >= ldev->num_cores)
		return;

	litenpu_dev_lock(ldev);
	core = &ldev->cores[core_id];
	if (core->active_jobs == 0u) {
		litenpu_dev_unlock(ldev);
		return;
	}

	cur_rptr = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CMDQ_RPTR);
	cur_perf = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_CYCLES);
	now_us   = (u64)ktime_to_us(ktime_get());

	if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
		core->wd_last_rptr        = cur_rptr;
		core->wd_last_perf_cyc    = cur_perf;
		core->wd_last_progress_us = now_us;
		litenpu_dev_unlock(ldev);
		return;
	}

	stall_thresh_us = (ldev->watchdog_stall_ms > 0u) ?
			  ((u64)ldev->watchdog_stall_ms * 1000ULL) :
			  ((u64)ldev->default_timeout_ms * 1000ULL);
	if (stall_thresh_us == 0ULL)
		stall_thresh_us = 5000000ULL;

	if (now_us > core->wd_last_progress_us &&
	    (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
		core->stats.dma_timeout_count += 1u;
		core->stats.last_err_idx       = cur_rptr;
		core->stats.last_cmdq_status   = nd->transport->reg_read32(
			nd, core_id, LITENPU_REG_CMDQ_STATUS);
		(void)litenpu_sched_reset_core_locked(
			ldev, core_id, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
		wake_up_interruptible_all(&nd->irq_wq);
	}
	litenpu_dev_unlock(ldev);
}

static bool npu_poll_fence_entry(struct npu_dev *nd, struct npu_fence_entry *fe,
				 u32 *core_mask_out, u64 *hw_cyc_out,
				 u64 *stall_cyc_out, int *first_err_out)
{
	bool all_done = true;
	u32 core_mask = 0u;
	u64 hw_cyc = 0ULL;
	u64 stall_cyc = 0ULL;
	u64 min_start_hw[NPU_UAPI_MAX_CORES];
	u64 max_end_hw[NPU_UAPI_MAX_CORES];
	u64 min_start_st[NPU_UAPI_MAX_CORES];
	u64 max_end_st[NPU_UAPI_MAX_CORES];
	bool core_has_item[NPU_UAPI_MAX_CORES];
	int first_err = 0;
	u32 i;
	u32 c;

	for (c = 0u; c < NPU_UAPI_MAX_CORES; ++c) {
		min_start_hw[c]  = ~0ULL;
		max_end_hw[c]    = 0ULL;
		min_start_st[c]  = ~0ULL;
		max_end_st[c]    = 0ULL;
		core_has_item[c] = false;
	}

	for (i = 0u; i < fe->num_hw_fences; ++i) {
		struct npu_hw_fence_item *item = &fe->hw_fences[i];
		u32 cid = item->fence.core_id;

		if (cid < nd->num_cores)
			core_mask |= (1u << cid);

		if (!item->done) {
			int prc = litenpu_poll(nd->ldev, item->fence);

			if (prc == LITENPU_POLL_DONE || prc < 0) {
				u64 cur_hw = 0ULL, cur_st = 0ULL;

				item->done   = true;
				item->status = (prc == LITENPU_POLL_DONE) ?
					       0 : npu_errno_from_litenpu(prc);
				if (cid < nd->num_cores) {
					npu_sample_core_cycles(nd, cid, &cur_hw, &cur_st);
					item->end_hw_cycles    = cur_hw;
					item->end_stall_cycles = cur_st;
					item->hw_cycles        = (cur_hw >= item->start_hw_cycles) ?
								 (cur_hw - item->start_hw_cycles) : 0ULL;
					item->stall_cycles     = (cur_st >= item->start_stall_cycles) ?
								 (cur_st - item->start_stall_cycles) : 0ULL;
				}
			} else {
				all_done = false;
			}
		}

		if (item->done && cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) {
			if (!core_has_item[cid] || item->start_hw_cycles < min_start_hw[cid])
				min_start_hw[cid] = item->start_hw_cycles;
			if (item->end_hw_cycles > max_end_hw[cid])
				max_end_hw[cid] = item->end_hw_cycles;
			if (!core_has_item[cid] || item->start_stall_cycles < min_start_st[cid])
				min_start_st[cid] = item->start_stall_cycles;
			if (item->end_stall_cycles > max_end_st[cid])
				max_end_st[cid] = item->end_stall_cycles;
			core_has_item[cid] = true;
		} else if (item->done) {
			hw_cyc    += item->hw_cycles;
			stall_cyc += item->stall_cycles;
		}
		if (item->done && item->status != 0 && first_err == 0)
			first_err = item->status;
	}

	for (c = 0u; c < nd->num_cores && c < NPU_UAPI_MAX_CORES; ++c) {
		if (core_has_item[c]) {
			if (max_end_hw[c] >= min_start_hw[c])
				hw_cyc += max_end_hw[c] - min_start_hw[c];
			if (max_end_st[c] >= min_start_st[c])
				stall_cyc += max_end_st[c] - min_start_st[c];
		}
	}

	if (core_mask_out)
		*core_mask_out = core_mask;
	if (hw_cyc_out)
		*hw_cyc_out = hw_cyc;
	if (stall_cyc_out)
		*stall_cyc_out = stall_cyc;
	if (first_err_out)
		*first_err_out = first_err;

	return all_done;
}

/* Query Device & Query Stats IOCTLs ------------------------------------------------------------ */

long npu_ioctl_query_device(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_device_info ioc;
	litenpu_device_info_t info;
	int rc;

	rc = litenpu_get_device_info(nd->ldev, &info);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version         = NPU_UAPI_ABI_VERSION;
	ioc.drv_version         = info.drv_version;
	ioc.hw_abi_version      = info.abi_version;
	ioc.num_cores           = info.num_cores;
	ioc.tile_m              = info.tile_m;
	ioc.tile_n              = info.tile_n;
	ioc.tile_k              = info.tile_k;
	ioc.simd_k              = info.simd_k;
	ioc.lanes_n             = info.lanes_n;
	ioc.dma_bytes           = info.dma_bytes;
	ioc.feature_mask        = info.feature_mask;
	ioc.feature_mask_any    = info.feature_mask_any;
	ioc.dtype_mask          = info.dtype_mask;
	ioc.mem_is_device_local = info.mem_is_device_local;
	ioc.phys_addr_bits      = info.phys_addr_bits;
	ioc.mem_total_bytes     = nd->pool_size ? nd->pool_size : info.mem_total_bytes;
	ioc.mem_free_bytes      = nd->has_reserved_pool ?
				  READ_ONCE(nd->mem_free_bytes) : info.mem_free_bytes;
	ioc.onchip_total_bytes  = info.onchip_total_bytes;
	strscpy(ioc.name, info.name, sizeof(ioc.name));

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

long npu_ioctl_query_stats(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_device_stats ioc;
	litenpu_device_stats_t st;
	u64 total_hw = 0ULL;
	u64 total_st = 0ULL;
	u32 c;
	int rc;

	rc = litenpu_get_device_stats(nd->ldev, &st);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	for (c = 0u; c < nd->num_cores; ++c) {
		u64 chw = 0ULL, cst = 0ULL;

		npu_sample_core_cycles(nd, c, &chw, &cst);
		total_hw += chw;
		total_st += cst;
	}

	memset(&ioc, 0, sizeof(ioc));
	ioc.num_cores          = st.num_cores;
	ioc.watchdog_resets    = st.watchdog_resets;
	ioc.active_jobs        = st.active_jobs;
	ioc.peak_qdepth        = st.peak_qdepth;
	ioc.submitted_jobs     = st.submitted_jobs;
	ioc.completed_jobs     = st.completed_jobs;
	ioc.failed_jobs        = st.failed_jobs;
	ioc.total_hw_cycles    = (total_hw > st.total_hw_cycles) ? total_hw : st.total_hw_cycles;
	ioc.total_stall_cycles = (total_st > st.total_stall_cycles) ? total_st : st.total_stall_cycles;
	for (c = 0u; c < NPU_UAPI_MAX_CORES && c < LITENPU_MAX_CORES; ++c)
		ioc.per_core_completed[c] = st.per_core_completed[c];

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

/* Submission Path (`NPU_IOC_SUBMIT` & `NPU_IOC_SUBMIT_BATCH`) ---------------------------------- */

static int npu_prepare_one_submit(struct npu_file *nf,
				  const struct npu_ioc_submit *sub,
				  struct npu_graph **graph_out,
				  litenpu_binding_table_t *bt_out,
				  struct npu_fence_bo_ref **refs_out,
				  u32 *num_refs_out,
				  u32 *repeat_out)
{
	struct npu_dev *nd = nf->nd;
	struct npu_space_binding bindings[NPU_UAPI_MAX_BINDINGS];
	struct npu_fence_bo_ref *refs = NULL;
	struct npu_graph *g = NULL;
	u32 bound_mask = 0u;
	u32 repeat;
	u32 i;
	int err = 0;

	if (sub->priority > NPU_PRIO_HIGH)
		return -EINVAL;
	if ((sub->flags & ~NPU_SUBMIT_FLAG_MASK) != 0u)
		return -EINVAL;
	if (sub->num_bindings > NPU_UAPI_MAX_BINDINGS)
		return -EINVAL;

	repeat = (sub->repeat == 0u) ? 1u : sub->repeat;
	if (repeat > NPU_UAPI_MAX_REPEAT)
		return -EINVAL;

	g = npu_graph_lookup_get(nf, sub->graph_handle, &err);
	if (!g)
		return err;

	if (sub->num_bindings > 0u) {
		if (sub->bindings_ptr == 0ULL) {
			npu_graph_put(g);
			return -EINVAL;
		}
		if (copy_from_user(bindings,
				   (const void __user *)(uintptr_t)sub->bindings_ptr,
				   (size_t)sub->num_bindings * sizeof(struct npu_space_binding))) {
			npu_graph_put(g);
			return -EFAULT;
		}

		refs = kcalloc(sub->num_bindings, sizeof(*refs), GFP_KERNEL);
		if (!refs) {
			npu_graph_put(g);
			return -ENOMEM;
		}
	}

	litenpu_binding_init(bt_out);

	for (i = 0u; i < sub->num_bindings; ++i) {
		const struct npu_space_binding *b = &bindings[i];
		struct npu_bo *bo;
		u64 min_bytes;
		u32 sp_bit;

		if (b->space_id == 0u || b->space_id >= LITENPU_NUM_BINDABLE_SPACES) {
			err = -EINVAL;
			goto err_refs;
		}
		if ((b->flags & ~NPU_BIND_FLAG_MASK) != 0u) {
			err = -EINVAL;
			goto err_refs;
		}
		sp_bit = 1u << b->space_id;
		if ((bound_mask & sp_bit) != 0u) {
			err = -EINVAL;
			goto err_refs;
		}
		if ((b->offset & 63ULL) != 0ULL) {
			err = -EINVAL;
			goto err_refs;
		}

		bo = npu_bo_lookup_get(nf, b->bo_handle, &err);
		if (!bo)
			goto err_refs;

		min_bytes = g->min_space_bytes[b->space_id];
		if (b->offset > bo->size || min_bytes > (bo->size - b->offset)) {
			npu_bo_put(bo);
			err = -EACCES;
			goto err_refs;
		}

		refs[i].bo         = bo;
		refs[i].offset     = b->offset;
		refs[i].len        = min_bytes ? min_bytes : (bo->size - b->offset);
		refs[i].bind_flags = b->flags;

		litenpu_binding_set_addr(bt_out, (uint8_t)b->space_id,
					 bo->dev_addr + b->offset);
		bound_mask |= sp_bit;
	}

	if ((g->used_space_mask & ~bound_mask) != 0u) {
		err = -EINVAL;
		goto err_refs;
	}

	/* Synchronize host caches / H2C DMA for bound buffers before ringing CommandRing doorbell. */
	for (i = 0u; i < sub->num_bindings; ++i) {
		if (refs[i].bind_flags & NPU_BIND_NO_SYNC)
			continue;
		if ((refs[i].bind_flags & (NPU_BIND_READ | NPU_BIND_WRITE)) == 0u ||
		    (refs[i].bind_flags & NPU_BIND_READ)) {
			if (nd->transport->prep_for_device) {
				err = nd->transport->prep_for_device(
					nd, refs[i].bo, refs[i].offset,
					refs[i].len, LITENPU_SYNC_TO_DEV);
				if (err)
					goto err_refs;
#ifdef NPU_USE_VEXRISCV_FLUSH
				/* On shared non-coherent VexRiscv, one full D-Cache flush covers all BOs. */
				if (!nd->mem_is_device_local && nd->has_reserved_pool)
					break;
#endif
			}
		}
	}

	*graph_out    = g;
	*refs_out     = refs;
	*num_refs_out = sub->num_bindings;
	*repeat_out   = repeat;
	return 0;

err_refs:
	for (i = 0u; i < sub->num_bindings; ++i) {
		if (refs && refs[i].bo)
			npu_bo_put(refs[i].bo);
	}
	kfree(refs);
	npu_graph_put(g);
	return err;
}

static void npu_prepare_core_cycle_baseline(struct npu_dev *nd,
					      u64 pre_hw[NPU_UAPI_MAX_CORES],
					      u64 pre_st[NPU_UAPI_MAX_CORES])
{
	u32 c;

	for (c = 0u; c < nd->num_cores && c < NPU_UAPI_MAX_CORES; ++c) {
		unsigned long flags;
		u32 cmdq_st;

		/* Sample + idle-reset under one `irq_lock` hold: serialized vs `npu_sample_core_cycles`. */
		spin_lock_irqsave(&nd->irq_lock, flags);
		npu_sample_core_cycles_locked(nd, c, &pre_hw[c], &pre_st[c]);
		cmdq_st = nd->transport->reg_read32(nd, c, LITENPU_REG_CMDQ_STATUS);
		if ((cmdq_st & LITENPU_CMDQ_STATUS_IDLE) != 0u) {
			/* CommandRing resets batch_cycles to 0 on IDLE -> ACTIVE transition. */
			nd->cores[c].last_perf_cyc  = 0u;
			nd->cores[c].last_stall_cyc = 0u;
		}
		spin_unlock_irqrestore(&nd->irq_lock, flags);
	}
}

static int npu_submit_graph_repeat(struct npu_dev *nd,
				   struct npu_graph *g,
				   const litenpu_binding_table_t *bt,
				   const struct npu_ioc_submit *sub,
				   u32 repeat,
				   struct npu_hw_fence_item *items)
{
	litenpu_submit_opts_t opts;
	u64 pre_hw[NPU_UAPI_MAX_CORES];
	u64 pre_st[NPU_UAPI_MAX_CORES];
	u32 r;
	int rc;

	litenpu_submit_opts_init_default(&opts);
	opts.preferred_core = LITENPU_CORE_ANY;
	opts.priority       = (litenpu_sched_prio_t)sub->priority;
	if (sub->flags & NPU_SUBMIT_FLAG_SINGLE_TILE)
		opts.flags |= LITENPU_SUBMIT_FLAG_SINGLE_TILE;
	if (sub->flags & NPU_SUBMIT_FLAG_KEEP_BASES)
		opts.flags |= LITENPU_SUBMIT_FLAG_KEEP_BASES;

	for (r = 0u; r < repeat; ++r) {
		litenpu_fence_t hwf;
		u32 cid;

		npu_prepare_core_cycle_baseline(nd, pre_hw, pre_st);

		rc = litenpu_submit_graph(nd->ldev, &g->cmd_graph, bt, &opts, &hwf);
		if (rc != LITENPU_OK) {
			u32 k;

			for (k = 0u; k < r; ++k)
				(void)litenpu_wait(nd->ldev, items[k].fence, 5000u);
			return npu_errno_from_litenpu(rc);
		}

		cid = hwf.core_id;
		items[r].fence              = hwf;
		items[r].done               = false;
		items[r].status             = 0;
		items[r].end_hw_cycles      = 0ULL;
		items[r].end_stall_cycles   = 0ULL;
		items[r].hw_cycles          = 0ULL;
		items[r].stall_cycles       = 0ULL;
		items[r].start_hw_cycles    = (cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) ?
					      pre_hw[cid] : 0ULL;
		items[r].start_stall_cycles = (cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) ?
					      pre_st[cid] : 0ULL;
	}

	return 0;
}

static int npu_register_fence_entry(struct npu_file *nf, struct npu_fence_entry *fe)
{
	struct npu_dev *nd = nf->nd;
	int id;

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		return -EBADF;
	}
	id = idr_alloc_cyclic(&nd->fence_idr, fe, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		mutex_unlock(&nd->obj_lock);
		return id;
	}
	fe->fence_id = (u32)id;
	fe->owner    = nf;
	list_add_tail(&fe->file_node, &nf->fence_list);
	kref_get(&nf->refcount);   /* dropped by `npu_fence_release()` via `fe->owner` */
	kref_get(&fe->refcount);   /* registration reference */
	mutex_unlock(&nd->obj_lock);
	return 0;
}

long npu_ioctl_submit(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_submit ioc;
	struct npu_graph *g = NULL;
	litenpu_binding_table_t bt;
	struct npu_fence_bo_ref *refs = NULL;
	struct npu_fence_entry *fe = NULL;
	u32 num_refs = 0u;
	u32 repeat = 1u;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	rc = npu_prepare_one_submit(nf, &ioc, &g, &bt, &refs, &num_refs, &repeat);
	if (rc)
		return rc;

	fe = npu_fence_entry_alloc(nd);
	if (!fe) {
		rc = -ENOMEM;
		goto err_unprepare;
	}

	/* From here on `fe` owns the BO references. */
	fe->num_bo_refs = num_refs;
	fe->bo_refs     = refs;
	refs            = NULL;

	rc = npu_fence_alloc_items(fe, repeat);
	if (rc) {
		npu_graph_put(g);
		npu_fence_put(fe);
		return rc;
	}

	rc = npu_submit_graph_repeat(nd, g, &bt, &ioc, repeat, fe->hw_fences);
	npu_graph_put(g);
	g = NULL;
	if (rc) {
		npu_fence_put(fe);
		return rc;
	}

	rc = npu_register_fence_entry(nf, fe);
	if (rc) {
		/* Jobs are live: consume them before the BO references are dropped. */
		npu_fence_drain_hw(nd, fe);
		npu_fence_put(fe);
		return rc;
	}

	/* We still hold the creator reference, so `fe` cannot vanish under concurrent waiters. */
	ioc.fence_id = fe->fence_id;
	npu_fence_put(fe);
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;

err_unprepare:
	if (refs) {
		u32 i;

		for (i = 0u; i < num_refs; ++i) {
			if (refs[i].bo)
				npu_bo_put(refs[i].bo);
		}
		kvfree(refs);
	}
	if (g)
		npu_graph_put(g);
	return rc;
}

long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_submit_batch ioc;
	struct npu_ioc_submit *subs = NULL;
	u32 *fences_out = NULL;
	struct npu_fence_entry *group_fe = NULL;
	struct npu_fence_entry **sub_fes = NULL;
	u32 total_hw_fences = 0u;
	u32 total_bo_refs = 0u;
	u32 num_sub_registered = 0u;
	bool group_registered = false;
	bool want_sub;
	bool want_group;
	u32 i;
	int rc = 0;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.num_submits == 0u || ioc.num_submits > NPU_UAPI_MAX_BATCH)
		return -EINVAL;
	if ((ioc.flags & ~NPU_BATCH_FLAG_MASK) != 0u || ioc.submits_ptr == 0ULL)
		return -EINVAL;

	/* Per-submit fences only when userspace gave an output array; the group fence is built only
	 * on request (or as the sole handle when no per-submit array exists). */
	want_sub   = (ioc.fences_out_ptr != 0ULL);
	want_group = !want_sub || (ioc.flags & NPU_BATCH_GROUP_FENCE) != 0u;

	subs = kcalloc(ioc.num_submits, sizeof(*subs), GFP_KERNEL);
	if (!subs)
		return -ENOMEM;

	if (copy_from_user(subs, (const void __user *)(uintptr_t)ioc.submits_ptr,
			   (size_t)ioc.num_submits * sizeof(*subs))) {
		kfree(subs);
		return -EFAULT;
	}

	if (want_sub) {
		fences_out = kcalloc(ioc.num_submits, sizeof(u32), GFP_KERNEL);
		if (!fences_out) {
			kfree(subs);
			return -ENOMEM;
		}
	}

	sub_fes = kcalloc(ioc.num_submits, sizeof(*sub_fes), GFP_KERNEL);
	if (!sub_fes) {
		kfree(fences_out);
		kfree(subs);
		return -ENOMEM;
	}

	for (i = 0u; i < ioc.num_submits; ++i) {
		struct npu_graph *g = NULL;
		litenpu_binding_table_t bt;
		struct npu_fence_bo_ref *refs = NULL;
		struct npu_fence_entry *fe = NULL;
		u32 num_refs = 0u;
		u32 repeat = 1u;

		rc = npu_prepare_one_submit(nf, &subs[i], &g, &bt, &refs, &num_refs, &repeat);
		if (rc)
			goto err_unwind;

		fe = npu_fence_entry_alloc(nd);
		if (!fe) {
			u32 j;

			for (j = 0u; j < num_refs; ++j)
				npu_bo_put(refs[j].bo);
			kvfree(refs);
			npu_graph_put(g);
			rc = -ENOMEM;
			goto err_unwind;
		}

		fe->num_bo_refs = num_refs;
		fe->bo_refs     = refs;

		rc = npu_fence_alloc_items(fe, repeat);
		if (rc) {
			npu_graph_put(g);
			npu_fence_put(fe);
			goto err_unwind;
		}

		rc = npu_submit_graph_repeat(nd, g, &bt, &subs[i], repeat, fe->hw_fences);
		npu_graph_put(g);
		if (rc) {
			npu_fence_put(fe);
			goto err_unwind;
		}

		sub_fes[i]       = fe;
		total_hw_fences += repeat;
		total_bo_refs   += num_refs;
	}

	if (want_group) {
		u32 hf_pos = 0u;
		u32 bo_pos = 0u;

		group_fe = npu_fence_entry_alloc(nd);
		if (!group_fe) {
			rc = -ENOMEM;
			goto err_unwind;
		}
		/* Group-wide item array can exceed KMALLOC_MAX_SIZE (up to 1024*4096 items). */
		rc = npu_fence_alloc_items(group_fe, total_hw_fences);
		if (rc)
			goto err_unwind;

		if (total_bo_refs > 0u) {
			group_fe->bo_refs = kvcalloc(total_bo_refs, sizeof(*group_fe->bo_refs),
						     GFP_KERNEL);
			if (!group_fe->bo_refs) {
				rc = -ENOMEM;
				goto err_unwind;
			}
			group_fe->num_bo_refs = total_bo_refs;
		}

		for (i = 0u; i < ioc.num_submits; ++i) {
			struct npu_fence_entry *fe = sub_fes[i];
			u32 k;

			for (k = 0u; k < fe->num_hw_fences; ++k)
				group_fe->hw_fences[hf_pos++] = fe->hw_fences[k];
			/* The group fence keeps its own BO references alive until it is waited. */
			for (k = 0u; k < fe->num_bo_refs; ++k) {
				group_fe->bo_refs[bo_pos] = fe->bo_refs[k];
				npu_bo_get(group_fe->bo_refs[bo_pos].bo);
				bo_pos++;
			}
		}
	}

	if (want_sub) {
		for (i = 0u; i < ioc.num_submits; ++i) {
			rc = npu_register_fence_entry(nf, sub_fes[i]);
			if (rc)
				goto err_unwind;
			num_sub_registered++;
			fences_out[i] = sub_fes[i]->fence_id;
		}
	}

	if (want_group) {
		rc = npu_register_fence_entry(nf, group_fe);
		if (rc)
			goto err_unwind;
		group_registered = true;
		ioc.group_fence = group_fe->fence_id;
	} else {
		ioc.group_fence = 0u;
	}

	if (fences_out) {
		if (copy_to_user((void __user *)(uintptr_t)ioc.fences_out_ptr,
				 fences_out, (size_t)ioc.num_submits * sizeof(u32))) {
			rc = -EFAULT;
			goto err_unwind;
		}
	}

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		rc = -EFAULT;
		goto err_unwind;
	}

	rc = 0;
	goto out_free;

err_unwind:
	/*
	 * 1. Make every partially registered fence unreachable so userspace never sees stale ids.
	 * 2. Wait for / consume ALL submitted HW fences (they all live in `sub_fes[]`).
	 * 3. Only then drop the BO references (done by the final `npu_fence_put()`s in `out_free`).
	 */
	for (i = 0u; i < num_sub_registered; ++i) {
		if (npu_fence_unregister(nf, sub_fes[i]))
			npu_fence_put(sub_fes[i]);
	}
	if (group_registered && npu_fence_unregister(nf, group_fe))
		npu_fence_put(group_fe);

	for (i = 0u; i < ioc.num_submits; ++i) {
		if (sub_fes[i])
			npu_fence_drain_hw(nd, sub_fes[i]);
	}

out_free:
	for (i = 0u; i < ioc.num_submits; ++i)
		npu_fence_put(sub_fes[i]);
	npu_fence_put(group_fe);
	kfree(sub_fes);
	kfree(fences_out);
	kfree(subs);
	return rc;
}

/* Fence Wait (`NPU_IOC_WAIT`) & `poll()` ------------------------------------------------------- */

/* Caller holds `fe->lock`. */
static int npu_finish_fence_cpu_sync(struct npu_dev *nd, struct npu_fence_entry *fe)
{
	u32 i;
	int first_err = 0;
#ifdef NPU_USE_VEXRISCV_FLUSH
	bool did_flush = false;
#endif

	if (!nd->transport->finish_for_cpu)
		return 0;

	for (i = 0u; i < fe->num_bo_refs; ++i) {
		struct npu_fence_bo_ref *r = &fe->bo_refs[i];
		int rc;

		if (r->bind_flags & NPU_BIND_NO_SYNC)
			continue;
		if ((r->bind_flags & (NPU_BIND_READ | NPU_BIND_WRITE)) == 0u ||
		    (r->bind_flags & NPU_BIND_WRITE)) {
#ifdef NPU_USE_VEXRISCV_FLUSH
			/* One full VexRiscv D-Cache flush already covered every BO. */
			if (!nd->mem_is_device_local && nd->has_reserved_pool && did_flush)
				continue;
#endif
			rc = nd->transport->finish_for_cpu(nd, r->bo, r->offset,
							   r->len, LITENPU_SYNC_FROM_DEV);
			if (rc != 0 && first_err == 0)
				first_err = rc;
#ifdef NPU_USE_VEXRISCV_FLUSH
			did_flush = true;
#endif
		}
	}

	return first_err;
}

long npu_ioctl_wait(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_wait ioc;
	struct npu_fence_entry *fe;
	unsigned long deadline;
	unsigned long slice;
	u32 eff_timeout_ms;
	u32 core_mask = 0u;
	u64 hw_cyc = 0ULL;
	u64 stall_cyc = 0ULL;
	int first_err = 0;
	int err = 0;
	long ret;
	bool done;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	/* Takes a waiter reference: `fe` stays valid however many threads wait on this id. */
	fe = npu_fence_lookup_get(nf, ioc.fence_id, &err);
	if (!fe)
		return err;

	eff_timeout_ms = ioc.timeout_ms ? ioc.timeout_ms : nd->ldev->default_timeout_ms;
	if (eff_timeout_ms == 0u)
		eff_timeout_ms = 5000u;

	deadline = jiffies + msecs_to_jiffies(eff_timeout_ms);
	slice    = msecs_to_jiffies(10);
	if (slice == 0)
		slice = 1;

	for (;;) {
		int seq = atomic_read(&nd->irq_seq);

		if (READ_ONCE(nd->unregistered)) {
			ret = -ENODEV;
			goto out_put;
		}

		/* Polling mutates the shared per-item `done`/cycle state: serialize waiters. */
		mutex_lock(&fe->lock);
		done = npu_poll_fence_entry(nd, fe, &core_mask, &hw_cyc, &stall_cyc, &first_err);
		mutex_unlock(&fe->lock);
		if (done)
			break;

		if (time_after_eq(jiffies, deadline)) {
			ioc.status       = -ETIMEDOUT;
			ioc.core_mask    = core_mask;
			ioc.hw_cycles    = hw_cyc;
			ioc.stall_cycles = stall_cyc;
			ret = copy_to_user((void __user *)arg, &ioc, sizeof(ioc)) ?
			      -EFAULT : -ETIMEDOUT;
			goto out_put;
		}

		{
			unsigned long rem = deadline - jiffies;
			unsigned long wait_j = (rem < slice) ? rem : slice;
			long wrc;
			u32 c;

			if (wait_j == 0)
				wait_j = 1;

			wrc = wait_event_interruptible_timeout(
				nd->irq_wq,
				atomic_read(&nd->irq_seq) != seq ||
				READ_ONCE(nd->unregistered),
				wait_j);
			if (wrc < 0) {
				ret = -ERESTARTSYS;
				goto out_put;
			}

			for (c = 0u; c < nd->num_cores; ++c) {
				if ((core_mask & (1u << c)) != 0u)
					npu_check_progress_watchdog(nd, c);
			}
		}
	}

	/* CPU cache sync exactly once, before *any* waiter reports completion. */
	mutex_lock(&fe->lock);
	if (!fe->cpu_synced && first_err == 0) {
		fe->cpu_sync_err = npu_finish_fence_cpu_sync(nd, fe);
		fe->cpu_synced   = true;
	}
	if (first_err == 0)
		first_err = fe->cpu_sync_err;
	mutex_unlock(&fe->lock);

	/* Exactly one waiter wins the unregister and drops the registration reference. */
	if (npu_fence_unregister(nf, fe))
		npu_fence_put(fe);

	ioc.status       = first_err;
	ioc.core_mask    = core_mask;
	ioc.hw_cycles    = hw_cyc;
	ioc.stall_cycles = stall_cyc;

	ret = copy_to_user((void __user *)arg, &ioc, sizeof(ioc)) ? -EFAULT : first_err;

out_put:
	npu_fence_put(fe);
	return ret;
}

__poll_t npu_queue_poll(struct file *filp, struct poll_table_struct *wait)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd = nf->nd;
	struct npu_fence_entry *fe;
	litenpu_fence_t snap[32];
	u32 count = 0u;
	u32 i;
	__poll_t mask = 0;

	poll_wait(filp, &nd->irq_wq, wait);

	/* Snapshot fences under `obj_lock` before calling `litenpu_poll` to avoid lock nesting. */
	mutex_lock(&nd->obj_lock);
	list_for_each_entry(fe, &nf->fence_list, file_node) {
		for (i = 0u; i < fe->num_hw_fences; ++i) {
			if (fe->hw_fences[i].done) {
				mask = EPOLLIN | EPOLLRDNORM;
				break;
			}
			if (count < ARRAY_SIZE(snap))
				snap[count++] = fe->hw_fences[i].fence;
		}
		if (mask)
			break;
	}
	mutex_unlock(&nd->obj_lock);

	if (mask)
		return mask;

	for (i = 0u; i < count; ++i) {
		if (litenpu_poll(nd->ldev, snap[i]) != LITENPU_POLL_PENDING)
			return EPOLLIN | EPOLLRDNORM;
	}

	return 0;
}

/* Selective Per-Core Cleanup on `release()` / `kill -9` ---------------------------------------- */

static void npu_cancel_deferred_job_locked(litenpu_device_t *ldev,
					   u32 core_id, u64 job_id)
{
	litenpu_core_state_t *core = &ldev->cores[core_id];
	u32 i;

	if (!ldev->deferred_queue)
		return;

	for (i = 0u; i < ldev->deferred_queue_cap; ++i) {
		litenpu_deferred_job_t *dj = &ldev->deferred_queue[i];

		if (dj->in_use == 1u && dj->job_id == job_id) {
			if (core->queued_descs >= dj->desc_count)
				core->queued_descs -= dj->desc_count;
			else
				core->queued_descs = 0u;

			if (dj->dyn_descs && ldev->hooks.host_free) {
				ldev->hooks.host_free(ldev->hooks.user_ctx, dj->dyn_descs);
				dj->dyn_descs = NULL;
			}
			memset(dj, 0, sizeof(*dj));
			if (ldev->deferred_job_count > 0u)
				ldev->deferred_job_count -= 1u;
			break;
		}
	}
}

void npu_queue_release_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;
	litenpu_device_t *ldev = nd->ldev;
	struct npu_fence_entry *fe;
	u32 dirty_core_mask = 0u;
	bool live;
	int idx = 0;
	u32 c;

	/* After unbind the HW scheduler is gone: skip straight to freeing the bookkeeping. */
	live = (npu_dev_enter(nd, &idx) == 0);
	ldev = live ? nd->ldev : NULL;

	/* Note: `nf->closing` is already true, so no concurrent thread can mutate `nf->fence_list`. */
	if (ldev) {
		/*
		 * Refresh completion first: a job that already finished still has a PENDING slot until
		 * somebody polls it, and treating it as in-flight would reset the core (killing other
		 * clients' jobs). `litenpu_poll()` retires finished slots; it takes the device lock itself.
		 */
		list_for_each_entry(fe, &nf->fence_list, file_node) {
			u32 i;

			for (i = 0u; i < fe->num_hw_fences; ++i) {
				struct npu_hw_fence_item *item = &fe->hw_fences[i];

				if (item->done || item->fence.core_id >= ldev->num_cores)
					continue;
				if (litenpu_poll(ldev, item->fence) != LITENPU_POLL_PENDING)
					item->done = true;
			}
		}

		litenpu_dev_lock(ldev);

		list_for_each_entry(fe, &nf->fence_list, file_node) {
			u32 i;

			for (i = 0u; i < fe->num_hw_fences; ++i) {
				struct npu_hw_fence_item *item = &fe->hw_fences[i];
				litenpu_core_state_t *core;
				litenpu_sched_job_slot_t *slot = NULL;
				u32 sidx;

				if (item->done || item->fence.core_id >= ldev->num_cores)
					continue;

				core = &ldev->cores[item->fence.core_id];
				for (sidx = 0u; sidx < ldev->job_slot_cap; ++sidx) {
					if (ldev->job_slots[sidx].in_use != 0u &&
					    ldev->job_slots[sidx].job_id == item->fence.job_id) {
						slot = &ldev->job_slots[sidx];
						break;
					}
				}
				if (!slot || slot->status_rc != LITENPU_POLL_PENDING)
					continue;

				if (slot->reserved[0] == LITENPU_JOB_SLOT_QUEUED) {
					npu_cancel_deferred_job_locked(
						ldev, item->fence.core_id, item->fence.job_id);
					slot->status_rc   = LITENPU_ERR_CORE_RESET;
					slot->reserved[0] = LITENPU_JOB_SLOT_DISPATCHED;
					litenpu_job_slot_set_next(slot, -1);
					if (core->active_jobs > 0u)
						core->active_jobs -= 1u;
					core->stats.failed_jobs += 1ULL;
					ldev->total_failed_jobs += 1ULL;
					if (ldev->retired_job_tail >= 0 &&
					    (u32)ldev->retired_job_tail < ldev->job_slot_cap) {
						litenpu_job_slot_set_next(
							&ldev->job_slots[(u32)ldev->retired_job_tail],
							(int32_t)sidx);
					} else {
						ldev->retired_job_head = (int32_t)sidx;
					}
					ldev->retired_job_tail = (int32_t)sidx;
				} else {
					dirty_core_mask |= (1u << item->fence.core_id);
				}
			}
		}

		for (c = 0u; c < ldev->num_cores; ++c) {
			if ((dirty_core_mask & (1u << c)) != 0u) {
				(void)litenpu_sched_reset_core_locked(
					ldev, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
			}
		}

		litenpu_dev_unlock(ldev);

		if (dirty_core_mask != 0u)
			wake_up_interruptible_all(&nd->irq_wq);
	}
	if (live)
		npu_dev_exit(nd, idx);

	for (;;) {
		mutex_lock(&nd->obj_lock);
		fe = list_first_entry_or_null(&nf->fence_list, struct npu_fence_entry, file_node);
		if (!fe) {
			mutex_unlock(&nd->obj_lock);
			break;
		}
		list_del_init(&fe->file_node);
		idr_remove(&nd->fence_idr, fe->fence_id);
		mutex_unlock(&nd->obj_lock);

		/* Drop the registration reference (no waiter can exist: the file is being released). */
		npu_fence_put(fe);
	}
}
