// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Coalescing 64B-aligned memory pool, per-fd BO ownership/quota accounting,
 * and VMA-refcounted mmap support.
 */

#include <linux/errno.h>
#include <linux/mm.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

/* Coalescing 64B-Aligned Reserved Memory Pool -------------------------------------------------- */

int npu_pool_init(struct npu_dev *nd)
{
	struct npu_mem_block *blk;

	mutex_init(&nd->pool_lock);
	INIT_LIST_HEAD(&nd->pool_blocks);
	INIT_LIST_HEAD(&nd->kmem_allocs);

	if (!nd->has_reserved_pool || nd->pool_size == 0) {
		nd->mem_free_bytes = 0;
		return 0;
	}

	blk = kzalloc(sizeof(*blk), GFP_KERNEL);
	if (!blk)
		return -ENOMEM;

	blk->offset = 0;
	blk->size   = nd->pool_size;
	blk->used   = false;
	list_add(&blk->list, &nd->pool_blocks);
	nd->mem_free_bytes = nd->pool_size;

	return 0;
}

void npu_pool_destroy(struct npu_dev *nd)
{
	struct npu_mem_block *blk, *tmp_blk;
	struct npu_kmem_alloc *ka, *tmp_ka;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry_safe(ka, tmp_ka, &nd->kmem_allocs, list) {
		list_del(&ka->list);
		kfree(ka);
	}
	list_for_each_entry_safe(blk, tmp_blk, &nd->pool_blocks, list) {
		list_del(&blk->list);
		kfree(blk);
	}
	nd->mem_free_bytes = 0;
	mutex_unlock(&nd->pool_lock);
	mutex_destroy(&nd->pool_lock);
}

int npu_pool_alloc_region(struct npu_dev *nd, u64 size, u64 align,
			  u64 *off_out, u64 *phys_out, u64 *dev_out,
			  void **kvaddr_out)
{
	struct npu_mem_block *blk;
	struct npu_mem_block *pre = NULL;
	struct npu_mem_block *post = NULL;
	u64 eff_align;
	u64 eff_size;
	u64 aligned_off;
	u64 blk_end;
	u64 alloc_end;

	if (!nd->has_reserved_pool || size == 0)
		return -EINVAL;

	eff_align = (align < LITENPU_ALIGN_BYTES) ? LITENPU_ALIGN_BYTES : align;
	if ((eff_align & (eff_align - 1ULL)) != 0ULL)
		return -EINVAL;

	eff_size = ALIGN(size, LITENPU_ALIGN_BYTES);
	if (eff_size < size)
		return -EINVAL;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry(blk, &nd->pool_blocks, list) {
		if (blk->used)
			continue;

		blk_end = blk->offset + blk->size;
		aligned_off = ALIGN(blk->offset, eff_align);
		if (aligned_off < blk->offset || aligned_off > blk_end)
			continue;
		if (eff_size > (blk_end - aligned_off))
			continue;

		alloc_end = aligned_off + eff_size;

		if (aligned_off > blk->offset) {
			pre = kzalloc(sizeof(*pre), GFP_KERNEL);
			if (!pre) {
				mutex_unlock(&nd->pool_lock);
				return -ENOMEM;
			}
		}
		if (alloc_end < blk_end) {
			post = kzalloc(sizeof(*post), GFP_KERNEL);
			if (!post) {
				kfree(pre);
				mutex_unlock(&nd->pool_lock);
				return -ENOMEM;
			}
		}

		if (pre) {
			pre->offset = blk->offset;
			pre->size   = aligned_off - blk->offset;
			pre->used   = false;
			list_add_tail(&pre->list, &blk->list);
		}
		if (post) {
			post->offset = alloc_end;
			post->size   = blk_end - alloc_end;
			post->used   = false;
			list_add(&post->list, &blk->list);
		}

		blk->offset = aligned_off;
		blk->size   = eff_size;
		blk->used   = true;
		if (nd->mem_free_bytes >= eff_size)
			nd->mem_free_bytes -= eff_size;
		else
			nd->mem_free_bytes = 0;

		*off_out  = aligned_off;
		*phys_out = nd->pool_phys_base + aligned_off;
		*dev_out  = (*phys_out >= nd->dma_phys_offset) ?
			    (*phys_out - nd->dma_phys_offset) : *phys_out;
		*kvaddr_out = nd->pool_vaddr ?
			      ((u8 *)nd->pool_vaddr + (size_t)aligned_off) : NULL;

		mutex_unlock(&nd->pool_lock);

		/*
		 * Recycled pool memory still holds the previous owner's data: scrub it before handing
		 * it out (the block is already marked `used`, so nobody else can claim it), then push
		 * the zeros to DRAM so a non-coherent NPU DMA read cannot observe stale bytes either.
		 */
		if (*kvaddr_out) {
			size_t zeroed = 0;

			/* Chunked so multi-GiB BOs do not hog the CPU (process context, no locks held). */
			while (zeroed < (size_t)eff_size) {
				size_t chunk = min_t(size_t, (size_t)eff_size - zeroed, 1UL << 20);

				memset((u8 *)*kvaddr_out + zeroed, 0, chunk);
				zeroed += chunk;
				cond_resched();
			}
			if (nd->transport && nd->transport->prep_for_device) {
				struct npu_bo scrub_bo;

				memset(&scrub_bo, 0, sizeof(scrub_bo));
				scrub_bo.nd        = nd;
				scrub_bo.dev_addr  = *dev_out;
				scrub_bo.phys_addr = *phys_out;
				scrub_bo.kvaddr    = *kvaddr_out;
				scrub_bo.size      = eff_size;
				scrub_bo.alloc_size = eff_size;
				(void)nd->transport->prep_for_device(nd, &scrub_bo, 0ULL, eff_size,
								     LITENPU_SYNC_TO_DEV);
			}
		}
		return 0;
	}
	mutex_unlock(&nd->pool_lock);

	return -ENOMEM;
}

void npu_pool_free_region(struct npu_dev *nd, u64 off)
{
	struct npu_mem_block *blk, *prev, *next;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry(blk, &nd->pool_blocks, list) {
		if (!blk->used || blk->offset != off)
			continue;

		blk->used = false;
		nd->mem_free_bytes += blk->size;

		if (!list_is_last(&blk->list, &nd->pool_blocks)) {
			next = list_next_entry(blk, list);
			if (!next->used) {
				blk->size += next->size;
				list_del(&next->list);
				kfree(next);
			}
		}
		if (!list_is_first(&blk->list, &nd->pool_blocks)) {
			prev = list_prev_entry(blk, list);
			if (!prev->used) {
				prev->size += blk->size;
				list_del(&blk->list);
				kfree(blk);
			}
		}
		break;
	}
	mutex_unlock(&nd->pool_lock);
}

/* Kernel-Internal Allocations (e.g., CommandRing v2 Buffers) ----------------------------------- */

int npu_kmem_alloc(struct npu_dev *nd, u64 size, u64 align,
		   litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
	struct npu_kmem_alloc *ka;
	struct npu_bo tmp_bo;
	int rc;

	if (!nd || !dev_addr_out || !host_ptr_out || size == 0)
		return -EINVAL;

	ka = kzalloc(sizeof(*ka), GFP_KERNEL);
	if (!ka)
		return -ENOMEM;

	memset(&tmp_bo, 0, sizeof(tmp_bo));
	tmp_bo.nd         = nd;
	tmp_bo.size       = size;
	tmp_bo.alloc_size = ALIGN(size, max_t(u64, align, LITENPU_ALIGN_BYTES));
	tmp_bo.flags      = NPU_BO_FLAG_DEVICE_ONLY;

	if (nd->has_reserved_pool) {
		rc = npu_pool_alloc_region(nd, tmp_bo.alloc_size, align,
					   &tmp_bo.pool_off, &tmp_bo.phys_addr,
					   &tmp_bo.dev_addr, &tmp_bo.kvaddr);
	} else if (nd->transport->bo_alloc) {
		rc = nd->transport->bo_alloc(nd, &tmp_bo);
	} else {
		rc = -ENODEV;
	}

	if (rc) {
		kfree(ka);
		return rc;
	}

	ka->dev_addr  = tmp_bo.dev_addr;
	ka->phys_addr = tmp_bo.phys_addr;
	ka->size      = tmp_bo.alloc_size;
	ka->kvaddr    = tmp_bo.kvaddr;

	mutex_lock(&nd->pool_lock);
	list_add(&ka->list, &nd->kmem_allocs);
	mutex_unlock(&nd->pool_lock);

	*dev_addr_out = tmp_bo.dev_addr;
	*host_ptr_out = tmp_bo.kvaddr;
	return 0;
}

void npu_kmem_free(struct npu_dev *nd, litenpu_dev_addr_t dev_addr,
		   void *host_ptr, u64 size)
{
	struct npu_kmem_alloc *ka, *tmp;
	u64 pool_off;
	bool found = false;

	if (!nd || dev_addr == LITENPU_DEV_ADDR_INVALID)
		return;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry_safe(ka, tmp, &nd->kmem_allocs, list) {
		if (ka->dev_addr == dev_addr) {
			list_del(&ka->list);
			found = true;
			break;
		}
	}
	mutex_unlock(&nd->pool_lock);

	if (!found)
		return;

	if (nd->has_reserved_pool) {
		if (ka->phys_addr >= nd->pool_phys_base) {
			pool_off = ka->phys_addr - nd->pool_phys_base;
			npu_pool_free_region(nd, pool_off);
		}
	} else if (nd->transport->bo_free) {
		struct npu_bo tmp_bo;

		memset(&tmp_bo, 0, sizeof(tmp_bo));
		tmp_bo.nd         = nd;
		tmp_bo.dev_addr   = ka->dev_addr;
		tmp_bo.phys_addr  = ka->phys_addr;
		tmp_bo.alloc_size = ka->size;
		tmp_bo.kvaddr     = ka->kvaddr;
		tmp_bo.dma_handle = (dma_addr_t)ka->dev_addr;
		tmp_bo.is_dma_alloc = true;
		nd->transport->bo_free(nd, &tmp_bo);
	}

	kfree(ka);
}

/* User Buffer Object Lifecycle, Quota & Reference Counting ------------------------------------- */

static void npu_bo_release(struct kref *ref)
{
	struct npu_bo *bo = container_of(ref, struct npu_bo, refcount);
	struct npu_dev *nd = bo->nd;
	struct npu_file *nf = bo->owner;

	if (nd->transport && nd->transport->bo_free)
		nd->transport->bo_free(nd, bo);

	if (nf) {
		mutex_lock(&nd->obj_lock);
		if (nf->mem_bytes >= bo->alloc_size)
			nf->mem_bytes -= bo->alloc_size;
		else
			nf->mem_bytes = 0;
		mutex_unlock(&nd->obj_lock);
		npu_file_put(nf);
	}

	kfree(bo);
}

void npu_bo_get(struct npu_bo *bo)
{
	if (bo)
		kref_get(&bo->refcount);
}

void npu_bo_put(struct npu_bo *bo)
{
	if (bo)
		kref_put(&bo->refcount, npu_bo_release);
}

struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 handle, int *err_out)
{
	struct npu_dev *nd = nf->nd;
	struct npu_bo *bo;

	if (handle == 0) {
		*err_out = -EINVAL;
		return NULL;
	}

	mutex_lock(&nd->obj_lock);
	bo = idr_find(&nd->bo_idr, handle);
	if (!bo) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -ENOENT;
		return NULL;
	}
	if (bo->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -EPERM;
		return NULL;
	}
	kref_get(&bo->refcount);
	mutex_unlock(&nd->obj_lock);

	*err_out = 0;
	return bo;
}

long npu_ioctl_bo_create(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_bo_create ioc;
	struct npu_bo *bo;
	u64 min_align;
	u64 eff_align;
	u64 alloc_sz;
	u64 quota;
	int id;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.size == 0 || (ioc.flags & ~NPU_BO_FLAG_MASK) != 0)
		return -EINVAL;
	if (ioc.space_hint >= LITENPU_NUM_BINDABLE_SPACES)
		return -EINVAL;

	eff_align = (ioc.align == 0) ? LITENPU_ALIGN_BYTES : ioc.align;
	if ((eff_align & (eff_align - 1ULL)) != 0ULL)
		return -EINVAL;

	if (ioc.flags & NPU_BO_FLAG_DEVICE_ONLY) {
		min_align = LITENPU_ALIGN_BYTES;
		eff_align = max_t(u64, eff_align, min_align);
		alloc_sz  = ALIGN(ioc.size, LITENPU_ALIGN_BYTES);
	} else {
		/* Mappable BOs are isolated at PAGE_SIZE granularity so VMA mappings never overlap fds. */
		min_align = PAGE_SIZE;
		eff_align = max_t(u64, eff_align, min_align);
		alloc_sz  = PAGE_ALIGN(ioc.size);
	}
	if (alloc_sz < ioc.size)
		return -EINVAL;

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return -ENOMEM;

	kref_init(&bo->refcount);
	bo->nd         = nd;
	bo->owner      = nf;
	bo->flags      = ioc.flags;
	bo->space_hint = ioc.space_hint;
	bo->size       = ioc.size;
	bo->alloc_size = alloc_sz;
	INIT_LIST_HEAD(&bo->file_node);

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		kfree(bo);
		return -EBADF;
	}
	quota = READ_ONCE(nd->per_fd_quota_bytes);
	if (quota > 0 && (nf->mem_bytes + alloc_sz < nf->mem_bytes ||
			  nf->mem_bytes + alloc_sz > quota)) {
		mutex_unlock(&nd->obj_lock);
		kfree(bo);
		return -ENOSPC;
	}
	nf->mem_bytes += alloc_sz;
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	/* Temporarily store requested alignment in pool_off for transport->bo_alloc. */
	bo->pool_off = eff_align;
	rc = nd->transport->bo_alloc(nd, bo);
	if (rc) {
		mutex_lock(&nd->obj_lock);
		if (nf->mem_bytes >= alloc_sz)
			nf->mem_bytes -= alloc_sz;
		else
			nf->mem_bytes = 0;
		mutex_unlock(&nd->obj_lock);
		npu_file_put(nf);
		kfree(bo);
		return rc;
	}

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		npu_bo_put(bo);
		return -EBADF;
	}
	id = idr_alloc(&nd->bo_idr, bo, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		mutex_unlock(&nd->obj_lock);
		npu_bo_put(bo);
		return id;
	}
	bo->handle = (u32)id;
	list_add_tail(&bo->file_node, &nf->bo_list);
	mutex_unlock(&nd->obj_lock);

	ioc.handle = bo->handle;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		mutex_lock(&nd->obj_lock);
		if (!list_empty(&bo->file_node)) {
			list_del_init(&bo->file_node);
			idr_remove(&nd->bo_idr, bo->handle);
		}
		mutex_unlock(&nd->obj_lock);
		npu_bo_put(bo);
		return -EFAULT;
	}

	return 0;
}

long npu_ioctl_bo_destroy(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_bo_destroy ioc;
	struct npu_bo *bo;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.handle == 0)
		return -EINVAL;

	mutex_lock(&nd->obj_lock);
	bo = idr_find(&nd->bo_idr, ioc.handle);
	if (!bo) {
		mutex_unlock(&nd->obj_lock);
		return -ENOENT;
	}
	if (bo->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		return -EPERM;
	}
	idr_remove(&nd->bo_idr, bo->handle);
	list_del_init(&bo->file_node);
	mutex_unlock(&nd->obj_lock);

	npu_bo_put(bo);
	return 0;
}

long npu_ioctl_bo_map(struct npu_file *nf, unsigned long arg)
{
	struct npu_ioc_bo_map ioc;
	struct npu_bo *bo;
	int err = 0;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	bo = npu_bo_lookup_get(nf, ioc.handle, &err);
	if (!bo)
		return err;

	if (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	ioc.mmap_offset = ((u64)bo->handle) << PAGE_SHIFT;
	ioc.size        = bo->alloc_size;
	npu_bo_put(bo);

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

long npu_ioctl_bo_sync(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_bo_sync ioc;
	struct npu_bo *bo;
	u64 sync_len;
	int err = 0;
	int rc = 0;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.dir == 0 || (ioc.dir & ~(NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE)) != 0)
		return -EINVAL;

	bo = npu_bo_lookup_get(nf, ioc.handle, &err);
	if (!bo)
		return err;

	if (ioc.offset > bo->size) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	sync_len = (ioc.size == 0) ? (bo->size - ioc.offset) : ioc.size;
	if (sync_len > (bo->size - ioc.offset)) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	if (sync_len > 0) {
		if ((ioc.dir & NPU_BO_SYNC_TO_DEVICE) && nd->transport->prep_for_device) {
			rc = nd->transport->prep_for_device(nd, bo, ioc.offset, sync_len,
							    LITENPU_SYNC_TO_DEV);
		}
		if (!rc && (ioc.dir & NPU_BO_SYNC_FROM_DEVICE) && nd->transport->finish_for_cpu) {
			rc = nd->transport->finish_for_cpu(nd, bo, ioc.offset, sync_len,
							   LITENPU_SYNC_FROM_DEV);
		}
	}

	npu_bo_put(bo);
	return rc;
}

/* VMA Refcounted mmap() Support ---------------------------------------------------------------- */

static void npu_bo_vm_open(struct vm_area_struct *vma)
{
	struct npu_bo *bo = vma->vm_private_data;

	npu_bo_get(bo);
}

static void npu_bo_vm_close(struct vm_area_struct *vma)
{
	struct npu_bo *bo = vma->vm_private_data;

	npu_bo_put(bo);
}

static const struct vm_operations_struct npu_bo_vm_ops = {
	.open  = npu_bo_vm_open,
	.close = npu_bo_vm_close,
};

int npu_bo_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd = nf->nd;
	struct npu_bo *bo;
	unsigned long map_size;
	u32 handle;
	int err = 0;
	int rc;

	if (vma->vm_pgoff == 0 || vma->vm_pgoff > (unsigned long)U32_MAX)
		return -EINVAL;

	handle = (u32)vma->vm_pgoff;
	bo = npu_bo_lookup_get(nf, handle, &err);
	if (!bo)
		return err;

	if (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	map_size = vma->vm_end - vma->vm_start;
	if (map_size == 0 || (u64)map_size > bo->alloc_size) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	rc = nd->transport->bo_mmap(nd, bo, vma);
	if (rc) {
		npu_bo_put(bo);
		return rc;
	}

	vma->vm_private_data = bo;
	vma->vm_ops          = &npu_bo_vm_ops;
	/* Keep the initial `bo` refcount held until `vm_ops->close()` runs. */
	return 0;
}

void npu_mem_release_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;
	struct npu_bo *bo, *tmp;

	for (;;) {
		mutex_lock(&nd->obj_lock);
		bo = list_first_entry_or_null(&nf->bo_list, struct npu_bo, file_node);
		if (!bo) {
			mutex_unlock(&nd->obj_lock);
			break;
		}
		list_del_init(&bo->file_node);
		idr_remove(&nd->bo_idr, bo->handle);
		mutex_unlock(&nd->obj_lock);

		npu_bo_put(bo);
	}
	(void)tmp;
}
