// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Kernel glue implementing `litenpu_backend_ops_t` and `litenpu_platform_hooks_t`
 * so `driver/common/litenpu_scheduler.c` and `litenpu_bo.c` run unmodified inside
 * the Linux kernel module.
 */

#include <linux/errno.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/overflow.h>
#include <linux/slab.h>

#include "npu_drv.h"

/* Kernel `litenpu_platform_hooks_t` Implementation ---------------------------------------------- */

static void *npu_hook_alloc(void *user_ctx, size_t size, size_t align)
{
	size_t eff_align = (align < sizeof(void *)) ? sizeof(void *) : align;
	size_t total;
	void *raw;
	uintptr_t aligned;

	(void)user_ctx;
	if (size == 0)
		size = 1;
	if ((eff_align & (eff_align - 1u)) != 0u)
		eff_align = LITENPU_ALIGN_BYTES;

	/* `size`/`align` come from firmware-style callers; never let the sum wrap. */
	if (check_add_overflow(size, eff_align, &total) ||
	    check_add_overflow(total, sizeof(void *), &total))
		return NULL;
	/* May exceed KMALLOC_MAX_SIZE (e.g. big deferred descriptor copies): fall back to vmalloc. */
	raw = kvzalloc(total, GFP_KERNEL);
	if (!raw)
		return NULL;

	aligned = ((uintptr_t)raw + sizeof(void *) + (uintptr_t)eff_align - 1u) &
		  ~((uintptr_t)eff_align - 1u);
	((void **)aligned)[-1] = raw;
	return (void *)aligned;
}

static void npu_hook_free(void *user_ctx, void *ptr)
{
	(void)user_ctx;
	if (ptr) {
		void *raw = ((void **)ptr)[-1];
		kvfree(raw);
	}
}

static int npu_hook_mutex_init(void *user_ctx, void **mtx_out)
{
	struct mutex *m;

	(void)user_ctx;
	m = kmalloc(sizeof(*m), GFP_KERNEL);
	if (!m)
		return LITENPU_ERR_NO_MEM;
	mutex_init(m);
	*mtx_out = m;
	return LITENPU_OK;
}

static void npu_hook_mutex_lock(void *user_ctx, void *mtx)
{
	(void)user_ctx;
	mutex_lock((struct mutex *)mtx);
}

static void npu_hook_mutex_unlock(void *user_ctx, void *mtx)
{
	(void)user_ctx;
	mutex_unlock((struct mutex *)mtx);
}

static void npu_hook_mutex_destroy(void *user_ctx, void *mtx)
{
	(void)user_ctx;
	if (mtx) {
		mutex_destroy((struct mutex *)mtx);
		kfree(mtx);
	}
}

void npu_init_platform_hooks(litenpu_platform_hooks_t *hooks)
{
	memset(hooks, 0, sizeof(*hooks));
	hooks->user_ctx      = NULL;
	hooks->host_alloc    = npu_hook_alloc;
	hooks->host_free     = npu_hook_free;
	hooks->mutex_init    = npu_hook_mutex_init;
	hooks->mutex_lock    = npu_hook_mutex_lock;
	hooks->mutex_unlock  = npu_hook_mutex_unlock;
	hooks->mutex_destroy = npu_hook_mutex_destroy;
}

int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out)
{
	if (!out)
		return LITENPU_ERR_NULL_PTR;
	npu_init_platform_hooks(out);
	return LITENPU_OK;
}

const litenpu_backend_ops_t *litenpu_backend_mock_ops(void)
{
	return NULL;
}

const litenpu_backend_ops_t *litenpu_backend_baremetal_ops(void)
{
	return NULL;
}

/* Kernel `litenpu_backend_ops_t` Implementation ------------------------------------------------ */

static uint32_t npu_bops_get_num_cores(void *bctx)
{
	struct npu_dev *nd = bctx;

	return nd ? nd->num_cores : 0u;
}

static int npu_bops_get_core_topology(void *bctx, uint32_t core_id,
				      litenpu_core_caps_t *out)
{
	struct npu_dev *nd = bctx;
	u32 caps0, caps1, dt_mask, feat_mask, topo, cmdq_st, vram_lo, vram_hi;
	u64 dma_off;

	if (!nd || !out || core_id >= nd->num_cores)
		return LITENPU_ERR_INVALID_ARG;

	caps0     = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CAPS0);
	caps1     = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CAPS1);
	dt_mask   = nd->transport->reg_read32(nd, core_id, LITENPU_REG_DTYPE_MASK);
	feat_mask = nd->transport->reg_read32(nd, core_id, LITENPU_REG_FEATURE_MASK);
	topo      = nd->transport->reg_read32(nd, core_id, LITENPU_REG_TOPOLOGY_INFO);
	cmdq_st   = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CMDQ_STATUS);
	vram_lo   = nd->transport->reg_read32(nd, core_id, LITENPU_REG_VRAM_BYTES_LO);
	vram_hi   = nd->transport->reg_read32(nd, core_id, LITENPU_REG_VRAM_BYTES_HI);
	dma_off   = nd->transport->get_dma_phys_offset ?
		    nd->transport->get_dma_phys_offset(nd, core_id) : 0ULL;

	litenpu_decode_core_caps_csrs(core_id, caps0, caps1, dt_mask, feat_mask,
				      topo, cmdq_st, vram_lo, vram_hi, dma_off, out);
	{
		u32 info_hw, npu_clk, sys_clk, config_id;

		info_hw   = nd->transport->reg_read32(nd, core_id,
						      LITENPU_REG_INFO_HW_INFO);
		npu_clk   = nd->transport->reg_read32(nd, core_id,
						      LITENPU_REG_INFO_NPU_CLK_HZ);
		sys_clk   = nd->transport->reg_read32(nd, core_id,
						      LITENPU_REG_INFO_SYS_CLK_HZ);
		config_id = nd->transport->reg_read32(nd, core_id,
						      LITENPU_REG_INFO_HW_CONFIG_ID);
		litenpu_decode_hw_info_csrs(info_hw, npu_clk, sys_clk,
					    config_id, out);
	}

	if (out->vram_bytes == 0ULL && nd->pool_size > 0ULL)
		out->vram_bytes = nd->pool_size;

	return LITENPU_OK;
}

static uint32_t npu_bops_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
	struct npu_dev *nd = bctx;

	return nd->transport->reg_read32(nd, core_id, reg_offset);
}

static void npu_bops_reg_write32(void *bctx, uint32_t core_id,
				 uint32_t reg_offset, uint32_t val)
{
	struct npu_dev *nd = bctx;

	/* Preserve hardware cycle accounting across CommandRing start/reset writes. */
	if (npu_core_cycles_guarded_reg_write(nd, core_id, reg_offset, val))
		return;
	nd->transport->reg_write32(nd, core_id, reg_offset, val);
}

static int npu_bops_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
				litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
	struct npu_dev *nd = bctx;
	int rc;

	rc = npu_kmem_alloc(nd, size, align, dev_addr_out, host_ptr_out);
	if (rc == -ENOMEM)
		return LITENPU_ERR_NO_MEM;
	if (rc)
		return LITENPU_ERR_BACKEND;
	return LITENPU_OK;
}

static void npu_bops_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
				void *host_ptr, uint64_t size)
{
	struct npu_dev *nd = bctx;

	npu_kmem_free(nd, dev_addr, host_ptr, size);
}

static int npu_bops_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
			       void *host_ptr, uint64_t size, uint32_t dir)
{
	struct npu_dev *nd = bctx;
	struct npu_kmem_alloc *ka;
	struct npu_bo bo_snap;
	u64 off = 0ULL;
	bool found = false;
	int rc = 0;

	if (!nd || !nd->transport)
		return LITENPU_ERR_INVALID_ARG;
	if (size == 0ULL)
		return LITENPU_OK;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry(ka, &nd->kmem_allocs, list) {
		if (dev_addr >= ka->bo.dev_addr &&
		    size <= ka->bo.alloc_size &&
		    (dev_addr - ka->bo.dev_addr) <= (ka->bo.alloc_size - size)) {
			bo_snap = ka->bo;
			off     = dev_addr - ka->bo.dev_addr;
			found   = true;
			break;
		}
	}
	mutex_unlock(&nd->pool_lock);

	if (!found) {
		memset(&bo_snap, 0, sizeof(bo_snap));
		bo_snap.nd         = nd;
		bo_snap.dev_addr   = dev_addr;
		bo_snap.phys_addr  = dev_addr + nd->dma_phys_offset;
		bo_snap.kvaddr     = host_ptr;
		bo_snap.size       = size;
		bo_snap.alloc_size = size;
	}

	if ((dir & LITENPU_SYNC_TO_DEV) && nd->transport->prep_for_device)
		rc = nd->transport->prep_for_device(nd, &bo_snap, off, size, dir);
	if (!rc && (dir & LITENPU_SYNC_FROM_DEV) && nd->transport->finish_for_cpu)
		rc = nd->transport->finish_for_cpu(nd, &bo_snap, off, size, dir);

	return rc ? LITENPU_ERR_IO : LITENPU_OK;
}

static int npu_bops_wait_irq(void *bctx, uint32_t core_mask,
			     uint32_t *ready_mask_out, uint32_t timeout_ms)
{
	struct npu_dev *nd = bctx;
	unsigned long slice = msecs_to_jiffies(timeout_ms ? min_t(u32, timeout_ms, 10u) : 10u);
	int seq;
	int mask;
	long wrc;

	if (!ready_mask_out)
		return LITENPU_ERR_NULL_PTR;

	if (slice == 0)
		slice = 1;

	seq = atomic_read(&nd->irq_seq);
	mask = atomic_read(&nd->irq_pending_mask) & (int)core_mask;
	if (mask != 0) {
		atomic_andnot((int)core_mask, &nd->irq_pending_mask);
		*ready_mask_out = (uint32_t)mask;
		return LITENPU_OK;
	}

	wrc = wait_event_interruptible_timeout(
		nd->irq_wq,
		(atomic_read(&nd->irq_seq) != seq) ||
		((atomic_read(&nd->irq_pending_mask) & (int)core_mask) != 0),
		slice);

	if (wrc < 0)
		return LITENPU_ERR_HAL_TIMEOUT;

	mask = atomic_read(&nd->irq_pending_mask) & (int)core_mask;
	if (mask != 0) {
		atomic_andnot((int)core_mask, &nd->irq_pending_mask);
		*ready_mask_out = (uint32_t)mask;
		return LITENPU_OK;
	}

	*ready_mask_out = 0u;
	return LITENPU_ERR_HAL_TIMEOUT;
}

static uint64_t npu_bops_now_us(void *bctx)
{
	(void)bctx;
	return (uint64_t)ktime_to_us(ktime_get());
}

void npu_init_backend_ops(struct npu_dev *nd)
{
	memset(&nd->backend_ops, 0, sizeof(nd->backend_ops));
	nd->backend_ops.name              = nd->transport ? nd->transport->name : "npu";
	nd->backend_ops.get_num_cores     = npu_bops_get_num_cores;
	nd->backend_ops.get_core_topology = npu_bops_get_core_topology;
	nd->backend_ops.reg_read32        = npu_bops_reg_read32;
	nd->backend_ops.reg_write32       = npu_bops_reg_write32;
	nd->backend_ops.mem_alloc64       = npu_bops_mem_alloc64;
	nd->backend_ops.mem_free64        = npu_bops_mem_free64;
	nd->backend_ops.mem_sync64        = npu_bops_mem_sync64;
	nd->backend_ops.wait_irq          = npu_bops_wait_irq;
	nd->backend_ops.now_us            = npu_bops_now_us;
}
