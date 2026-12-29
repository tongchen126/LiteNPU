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
#include <linux/uaccess.h>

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

	{
		u64 cap_total = 0ULL;

		(void)npu_mem_query_capacity(nd, &cap_total, NULL);
		if (out->vram_bytes == 0ULL && cap_total > 0ULL)
			out->vram_bytes = cap_total;
	}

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

	if (!nd || (!nd->transport && !nd->mem_backend.ops))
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
		bo_snap.nd           = nd;
		bo_snap.dev_addr     = dev_addr;
		bo_snap.phys_addr    = dev_addr + nd->dma_phys_offset;
		bo_snap.kvaddr       = host_ptr;
		bo_snap.size         = size;
		bo_snap.alloc_size   = size;
		bo_snap.mem_kind     = NPU_BO_MEM_KIND_HOST_VISIBLE;
		bo_snap.backing_kind = npu_dev_mem_kind(nd);
		bo_snap.sync_model   = npu_dev_sync_model(nd);
		bo_snap.mem_ops      = nd->mem_backend.ops;
	}

	if (dir & LITENPU_SYNC_TO_DEV) {
		rc = npu_mem_prep_for_device(nd, &bo_snap, off, size, dir);
		if (!rc) {
			enum npu_sync_model sm = npu_bo_effective_sync_model(nd, &bo_snap);

			nd->mem_backend.sync_stats.mem_sync64_calls += 1ULL;
			nd->mem_backend.sync_stats.mem_sync64_bytes += size;
			nd->mem_backend.sync_stats.ring_sync_seq    += 1ULL;
			if (sm == NPU_SYNC_MODEL_WHOLE_CACHE) {
				nd->mem_backend.sync_stats.whole_cache_flush_to_dev          += 1ULL;
				nd->mem_backend.sync_stats.point1_ring_inputs_to_dev_flushes += 1ULL;
			} else if (npu_dev_is_device_local(nd)) {
				nd->mem_backend.sync_stats.h2c_staging_bytes += size;
			}
		}
	}
	if (!rc && (dir & LITENPU_SYNC_FROM_DEV)) {
		rc = npu_mem_finish_for_cpu(nd, &bo_snap, off, size, dir);
		if (!rc) {
			enum npu_sync_model sm = npu_bo_effective_sync_model(nd, &bo_snap);

			nd->mem_backend.sync_stats.mem_sync64_calls += 1ULL;
			nd->mem_backend.sync_stats.mem_sync64_bytes += size;
			if (sm == NPU_SYNC_MODEL_WHOLE_CACHE)
				nd->mem_backend.sync_stats.whole_cache_flush_from_dev += 1ULL;
			else if (npu_dev_is_device_local(nd))
				nd->mem_backend.sync_stats.c2h_staging_bytes += size;
		}
	}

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

/* UAPI v4 BO Validation, Metadata Query, Transfer & USERPTR Dispatch --------------------------- */

long npu_ioctl_bo_create_v4(struct npu_file *nf, unsigned long arg)
{
	if (!nf || !nf->nd)
		return -ENODEV;
	return npu_ioctl_bo_create(nf, arg);
}

long npu_ioctl_bo_sync_v4(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_bo_sync ioc;
	struct npu_bo *bo;
	u64 sync_len;
	int err = 0;
	int rc = 0;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.dir == 0u ||
	    (ioc.dir & ~(NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE)) != 0u)
		return -EINVAL;

	bo = npu_bo_lookup_get(nf, ioc.handle, &err);
	if (!bo)
		return err;

	/* UAPI v4: BO_SYNC on DEVICE_ONLY BOs returns explicit -EOPNOTSUPP. */
	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u ||
	    bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY) {
		npu_bo_put(bo);
		return -EOPNOTSUPP;
	}

	if (ioc.offset > bo->size) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	sync_len = (ioc.size == 0ULL) ? (bo->size - ioc.offset) : ioc.size;
	if (sync_len > (bo->size - ioc.offset)) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	if (sync_len > 0ULL && (nd->transport || nd->mem_backend.ops)) {
		enum npu_sync_model sm = npu_bo_effective_sync_model(nd, bo);

		if (ioc.dir & NPU_BO_SYNC_TO_DEVICE) {
			rc = npu_mem_prep_for_device(nd, bo, ioc.offset, sync_len,
						     LITENPU_SYNC_TO_DEV);
			if (!rc) {
				nd->mem_backend.sync_stats.bo_sync_calls        += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_to_dev_calls += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_bytes        += sync_len;
				if (sm == NPU_SYNC_MODEL_WHOLE_CACHE) {
					nd->mem_backend.sync_stats.whole_cache_flush_to_dev  += 1ULL;
					nd->mem_backend.sync_stats.standalone_bo_sync_flushes += 1ULL;
				} else if (npu_dev_is_device_local(nd)) {
					nd->mem_backend.sync_stats.h2c_staging_bytes += sync_len;
				}
			}
		}
		if (!rc && (ioc.dir & NPU_BO_SYNC_FROM_DEVICE)) {
			rc = npu_mem_finish_for_cpu(nd, bo, ioc.offset, sync_len,
						    LITENPU_SYNC_FROM_DEV);
			if (!rc) {
				nd->mem_backend.sync_stats.bo_sync_calls          += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_from_dev_calls += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_bytes          += sync_len;
				if (sm == NPU_SYNC_MODEL_WHOLE_CACHE) {
					nd->mem_backend.sync_stats.whole_cache_flush_from_dev += 1ULL;
					nd->mem_backend.sync_stats.standalone_bo_sync_flushes += 1ULL;
				} else if (npu_dev_is_device_local(nd)) {
					nd->mem_backend.sync_stats.c2h_staging_bytes += sync_len;
				}
			}
		}
	}

	npu_bo_put(bo);
	return rc;
}

long npu_ioctl_bo_query(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_bo_query ioc;
	struct npu_ioc_bo_query out;
	struct npu_bo *bo;
	u32 mem_kind;
	u64 align;
	int err = 0;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (u32)sizeof(ioc))
		return -EINVAL;
	if ((ioc.flags & ~NPU_BO_QUERY_FLAG_MASK) != 0u)
		return -EINVAL;
	if (ioc.reserved[0] != 0u || ioc.reserved[1] != 0u)
		return -EINVAL;

	bo = npu_bo_lookup_get(nf, ioc.bo_handle, &err);
	if (!bo)
		return err;

	mem_kind = bo->mem_kind;
	if (mem_kind == NPU_BO_MEM_KIND_UNKNOWN) {
		mem_kind = (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) ?
			   NPU_BO_MEM_KIND_DEVICE_ONLY :
			   NPU_BO_MEM_KIND_HOST_VISIBLE;
	}
	align = bo->align;
	if (align == 0ULL) {
		align = (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) ?
			(u64)LITENPU_ALIGN_BYTES : (u64)PAGE_SIZE;
	}

	memset(&out, 0, sizeof(out));
	out.abi_version = NPU_UAPI_ABI_VERSION;
	out.struct_size = (u32)sizeof(out);
	out.bo_handle   = bo->handle;
	out.flags       = bo->flags;
	out.size        = bo->size;
	out.alloc_size  = bo->alloc_size;
	out.align       = align;
	out.memory_kind = mem_kind;
	out.usage       = bo->space_hint;
	out.can_mmap    = (mem_kind == NPU_BO_MEM_KIND_HOST_VISIBLE &&
			   (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) == 0u) ? 1u : 0u;
	out.can_sync    = ((mem_kind == NPU_BO_MEM_KIND_HOST_VISIBLE ||
			    mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
			    mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF) &&
			   (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) == 0u) ? 1u : 0u;

	npu_bo_put(bo);

	if (copy_to_user((void __user *)arg, &out, sizeof(out)))
		return -EFAULT;
	return 0;
}

static bool npu_bo_can_use_host_rw(const struct npu_bo *bo)
{
	if (!bo || !bo->kvaddr)
		return false;
	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u)
		return false;
	if (bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF)
		return false;
	return true;
}

static long npu_ops_bo_rw(struct npu_file *nf, unsigned long arg, bool is_write)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_bo_rw ioc;
	struct npu_bo *bo;
	u64 bo_end;
	uintptr_t u_base;
	uintptr_t u_end;
	size_t u_size;
	int err = 0;
	int rc;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (u32)sizeof(ioc))
		return -EINVAL;
	if ((ioc.flags & ~NPU_BO_RW_FLAG_MASK) != 0u)
		return -EINVAL;
	if (ioc.reserved[0] != 0u || ioc.reserved[1] != 0u)
		return -EINVAL;
	if (ioc.user_ptr == 0ULL || ioc.size == 0ULL)
		return -EINVAL;
	if (ioc.size > (u64)(~(size_t)0))
		return -EINVAL;
	u_base = (uintptr_t)ioc.user_ptr;
	u_size = (size_t)ioc.size;
	if ((u64)u_base != ioc.user_ptr)
		return -EINVAL;
	if (check_add_overflow(ioc.bo_offset, ioc.size, &bo_end) ||
	    check_add_overflow(u_base, u_size, &u_end))
		return -EINVAL;

	bo = npu_bo_lookup_get(nf, ioc.bo_handle, &err);
	if (!bo)
		return err;

	if (ioc.bo_offset > bo->size || ioc.size > (bo->size - ioc.bo_offset)) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	rc = npu_bo_dma_pin_try(nf, bo);
	if (rc != 0) {
		npu_bo_put(bo);
		return rc;
	}

	if (is_write) {
		if (nd->transport && nd->transport->bo_write_from_user) {
			rc = nd->transport->bo_write_from_user(
				nd, bo, ioc.bo_offset,
				(const void __user *)u_base, ioc.size);
		} else if (npu_bo_can_use_host_rw(bo)) {
			rc = npu_bo_host_write_from_user(
				nd, bo, ioc.bo_offset,
				(const void __user *)u_base, ioc.size);
		} else {
			rc = -EOPNOTSUPP;
		}
	} else {
		if (nd->transport && nd->transport->bo_read_to_user) {
			rc = nd->transport->bo_read_to_user(
				nd, bo, ioc.bo_offset,
				(void __user *)u_base, ioc.size);
		} else if (npu_bo_can_use_host_rw(bo)) {
			rc = npu_bo_host_read_to_user(
				nd, bo, ioc.bo_offset,
				(void __user *)u_base, ioc.size);
		} else {
			rc = -EOPNOTSUPP;
		}
	}

	if (rc == 0) {
		if (is_write)
			nd->mem_backend.sync_stats.h2c_staging_bytes += ioc.size;
		else
			nd->mem_backend.sync_stats.c2h_staging_bytes += ioc.size;
	}

	npu_bo_dma_unpin(bo);
	npu_bo_put(bo);
	return rc;
}

long npu_ioctl_bo_write(struct npu_file *nf, unsigned long arg)
{
	return npu_ops_bo_rw(nf, arg, true);
}

long npu_ioctl_bo_read(struct npu_file *nf, unsigned long arg)
{
	return npu_ops_bo_rw(nf, arg, false);
}

long npu_ioctl_bo_import_userptr(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_bo_import_userptr ioc;
	uintptr_t u_base;
	uintptr_t u_end;
	size_t u_size;
	u32 handle = 0u;
	int rc;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (u32)sizeof(ioc))
		return -EINVAL;
	if (ioc.reserved != 0u)
		return -EINVAL;
	if ((ioc.flags & ~NPU_BO_USERPTR_FLAG_MASK) != 0u)
		return -EINVAL;
	if (ioc.usage >= LITENPU_NUM_BASE_REG_SPACES)
		return -EINVAL;
	if (ioc.user_ptr == 0ULL || ioc.size == 0ULL)
		return -EINVAL;
	if ((ioc.user_ptr & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)
		return -EINVAL;
	if (ioc.size > (u64)(~(size_t)0))
		return -EINVAL;
	u_base = (uintptr_t)ioc.user_ptr;
	u_size = (size_t)ioc.size;
	if ((u64)u_base != ioc.user_ptr)
		return -EINVAL;
	if (check_add_overflow(u_base, u_size, &u_end))
		return -EINVAL;

	/* ADR-0017 §5: USERPTR import is supported on shared-memory platforms only. */
	if (npu_dev_is_device_local(nd))
		return -EOPNOTSUPP;
	if (!nd->transport || !nd->transport->bo_import_userptr)
		return -EOPNOTSUPP;

	rc = nd->transport->bo_import_userptr(nd, nf, &ioc, &handle);
	if (rc != 0)
		return rc;

	ioc.bo_handle = handle;
	ioc.reserved  = 0u;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		struct npu_bo *bo;

		mutex_lock(&nd->obj_lock);
		bo = idr_find(&nd->bo_idr, handle);
		if (bo && bo->owner == nf) {
			bo->userptr_flags = 0u;
			list_del_init(&bo->file_node);
			idr_remove(&nd->bo_idr, handle);
		} else {
			bo = NULL;
		}
		mutex_unlock(&nd->obj_lock);
		if (bo)
			npu_bo_put(bo);
		return -EFAULT;
	}
	return 0;
}
