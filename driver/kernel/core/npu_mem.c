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
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/overflow.h>
#include <linux/scatterlist.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#include "npu_drv.h"

#ifndef KSHIM_H
#include <linux/dma-buf.h>
#include <linux/dma-resv.h>
#include <linux/fcntl.h>
#if defined(MODULE_IMPORT_NS)
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
MODULE_IMPORT_NS(DMA_BUF);
#endif
#endif
#endif /* !KSHIM_H */

#ifndef KBUILD_MODNAME
#define KBUILD_MODNAME "litenpu_npu"
#endif

#if defined(KSHIM_H) && !defined(KSHIM_HAS_DMABUF_API)
/*
 * Legacy host-shim compatibility for pre-D2B.4a/4b test harnesses that compile
 * `npu_mem.c` against `KSHIM_H` without defining the dma-buf / dma-resv API.
 * Real Linux kernel builds never define `KSHIM_H`, and D2B.4a/4b+ host tests
 * define `KSHIM_HAS_DMABUF_API` with full in-memory dma-buf/dma-resv mocks.
 */
#ifndef O_RDWR
#define O_RDWR    00000002
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 02000000
#endif

struct dma_resv {
	int initialized;
};

struct dma_buf_ops {
	int (*attach)(struct dma_buf *, struct dma_buf_attachment *);
	void (*detach)(struct dma_buf *, struct dma_buf_attachment *);
	struct sg_table *(*map_dma_buf)(struct dma_buf_attachment *,
					enum dma_data_direction);
	void (*unmap_dma_buf)(struct dma_buf_attachment *,
			      struct sg_table *,
			      enum dma_data_direction);
	void (*release)(struct dma_buf *);
	int (*begin_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*end_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*mmap)(struct dma_buf *, struct vm_area_struct *vma);
};

struct dma_buf {
	size_t                    size;
	const struct dma_buf_ops *ops;
	const char               *exp_name;
	void                     *owner;
	void                     *priv;
	struct dma_resv          *resv;
};

struct dma_buf_attachment {
	struct dma_buf *dmabuf;
	struct device  *dev;
	void           *priv;
};

struct dma_buf_export_info {
	const char               *exp_name;
	void                     *owner;
	const struct dma_buf_ops *ops;
	size_t                    size;
	int                       flags;
	struct dma_resv          *resv;
	void                     *priv;
};

#define DEFINE_DMA_BUF_EXPORT_INFO(name) \
	struct dma_buf_export_info name = { .exp_name = KBUILD_MODNAME, \
					    .owner = THIS_MODULE }

__attribute__((weak)) void dma_resv_init(struct dma_resv *obj)
{
	if (obj)
		obj->initialized = 1;
}

__attribute__((weak)) void dma_resv_fini(struct dma_resv *obj)
{
	if (obj)
		obj->initialized = 0;
}

__attribute__((weak)) struct dma_buf *
dma_buf_export(const struct dma_buf_export_info *exp_info)
{
	(void)exp_info;
	return ERR_PTR(-EOPNOTSUPP);
}

__attribute__((weak)) int dma_buf_fd(struct dma_buf *dmabuf, int flags)
{
	(void)dmabuf;
	(void)flags;
	return -EOPNOTSUPP;
}

__attribute__((weak)) struct dma_buf *dma_buf_get(int fd)
{
	(void)fd;
	return ERR_PTR(-EOPNOTSUPP);
}

__attribute__((weak)) void dma_buf_put(struct dma_buf *dmabuf)
{
	(void)dmabuf;
}

__attribute__((weak)) struct dma_buf_attachment *
dma_buf_attach(struct dma_buf *dmabuf, struct device *dev)
{
	(void)dmabuf;
	(void)dev;
	return ERR_PTR(-EOPNOTSUPP);
}

__attribute__((weak)) void dma_buf_detach(struct dma_buf *dmabuf,
					  struct dma_buf_attachment *attach)
{
	(void)dmabuf;
	(void)attach;
}

__attribute__((weak)) struct sg_table *
dma_buf_map_attachment(struct dma_buf_attachment *attach,
		       enum dma_data_direction dir)
{
	(void)attach;
	(void)dir;
	return ERR_PTR(-EOPNOTSUPP);
}

__attribute__((weak)) void
dma_buf_unmap_attachment(struct dma_buf_attachment *attach,
			 struct sg_table *sgt,
			 enum dma_data_direction dir)
{
	(void)attach;
	(void)sgt;
	(void)dir;
}
#endif /* KSHIM_H && !KSHIM_HAS_DMABUF_API */

#if defined(KSHIM_H) && !defined(KSHIM_HAS_USER_PAGES_API)
/*
 * Legacy host-shim compatibility for pre-D1.4b-1 test harnesses that compile
 * `npu_mem.c` against `KSHIM_H` without defining the user-page pinning / SG /
 * kmap symbols. Real Linux kernel builds never define `KSHIM_H`, and the
 * D1.4b-1+ host tests define `KSHIM_HAS_USER_PAGES_API` with full mock
 * implementations exercising the real code paths below.
 */
#ifndef FOLL_WRITE
#define FOLL_WRITE (1u << 0)
#endif
#ifndef access_ok
static inline bool access_ok(const void __user *addr, unsigned long size)
{
	return addr != NULL && size > 0UL;
}
#endif
static inline int pin_user_pages_fast(unsigned long start, int nr_pages,
				      unsigned int gup_flags, struct page **pages)
{
	(void)start;
	(void)nr_pages;
	(void)gup_flags;
	(void)pages;
	return -EOPNOTSUPP;
}
static inline void unpin_user_pages(struct page **pages, unsigned long npages)
{
	(void)pages;
	(void)npages;
}
static inline void unpin_user_pages_dirty_lock(struct page **pages,
					       unsigned long npages,
					       bool make_dirty)
{
	(void)pages;
	(void)npages;
	(void)make_dirty;
}
__attribute__((weak)) int sg_alloc_table_from_pages(struct sg_table *sgt,
						    struct page **pages,
						    unsigned int n_pages,
						    unsigned int offset,
						    unsigned long size,
						    gfp_t gfp_mask)
{
	(void)sgt;
	(void)pages;
	(void)n_pages;
	(void)offset;
	(void)size;
	(void)gfp_mask;
	return -EOPNOTSUPP;
}
__attribute__((weak)) void sg_free_table(struct sg_table *sgt)
{
	(void)sgt;
}
__attribute__((weak)) int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
					  enum dma_data_direction dir,
					  unsigned long attrs)
{
	(void)dev;
	(void)sgt;
	(void)dir;
	(void)attrs;
	return -EOPNOTSUPP;
}
__attribute__((weak)) void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
					     enum dma_data_direction dir,
					     unsigned long attrs)
{
	(void)dev;
	(void)sgt;
	(void)dir;
	(void)attrs;
}
__attribute__((weak)) void *kmap_local_page(struct page *page)
{
	return page ? page->data : NULL;
}
__attribute__((weak)) void kunmap_local(const void *addr)
{
	(void)addr;
}
__attribute__((weak)) void flush_dcache_page(struct page *page)
{
	(void)page;
}
#endif /* KSHIM_H && !KSHIM_HAS_USER_PAGES_API */

/* Mandatory 1 MiB Chunked Zeroing & Device Visibility Scrub (D2B.3 / ADR-0019 §3) -------------- */

int npu_mem_zero_kvaddr_chunked(void *kvaddr, u64 size)
{
	size_t total;
	size_t zeroed = 0;

	if (size == 0ULL)
		return 0;
	if (!kvaddr || size > (u64)(~(size_t)0))
		return -EINVAL;

	total = (size_t)size;
	/*
	 * Mandatory chunked zeroing in 1 MiB slices with cond_resched() between
	 * chunks so multi-MiB allocations never monopolize the CPU (process
	 * context, no locks held) and stale bytes are never exposed across fds.
	 */
	while (zeroed < total) {
		size_t chunk = min_t(size_t, total - zeroed,
				     (size_t)NPU_ZERO_CHUNK_BYTES);

		memset((u8 *)kvaddr + zeroed, 0, chunk);
		zeroed += chunk;
		cond_resched();
	}
	return 0;
}

int npu_mem_zero_and_sync_bo(struct npu_dev *nd, struct npu_bo *bo)
{
	enum npu_sync_model model;
	u64 zero_len;
	int rc;

	if (!nd || !bo)
		return -EINVAL;
	if (!bo->kvaddr)
		return 0;

	zero_len = (bo->dma_size > bo->alloc_size) ? bo->dma_size : bo->alloc_size;
	if (zero_len == 0ULL)
		return 0;

	rc = npu_mem_zero_kvaddr_chunked(bo->kvaddr, zero_len);
	if (rc != 0)
		return rc;

	model = npu_bo_effective_sync_model(nd, bo);
	if (model == NPU_SYNC_MODEL_UNCACHED) {
		dma_wmb();
		return 0;
	}
	if (npu_sync_model_needs_maintenance(model) &&
	    ((nd->transport && nd->transport->prep_for_device) ||
	     (bo->mem_ops && bo->mem_ops->prep_for_device) ||
	     (nd->mem_backend.ops && nd->mem_backend.ops->prep_for_device))) {
		return npu_mem_prep_for_device(nd, bo, 0ULL, zero_len,
					       LITENPU_SYNC_TO_DEV);
	}
	if (model == NPU_SYNC_MODEL_COHERENT)
		dma_wmb();
	return 0;
}

/* Coalescing 64B-Aligned Reserved Memory Pool -------------------------------------------------- */

int npu_pool_init(struct npu_dev *nd)
{
	struct npu_mem_block *blk;

	mutex_init(&nd->pool_lock);
	INIT_LIST_HEAD(&nd->pool_blocks);
	INIT_LIST_HEAD(&nd->kmem_allocs);

	if (!npu_dev_uses_pool_allocator(nd) || nd->pool_size == 0) {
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

	if (!npu_dev_uses_pool_allocator(nd) || size == 0)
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
		 * Recycled pool memory still holds the previous owner's data: scrub it in
		 * mandatory 1 MiB cond_resched() chunks before handing it out (the block is
		 * already marked `used`, so nobody else can claim it), then push the zeros
		 * to DRAM so a non-coherent NPU DMA read cannot observe stale bytes either.
		 */
		if (*kvaddr_out) {
			struct npu_bo scrub_bo;
			int sync_rc;

			memset(&scrub_bo, 0, sizeof(scrub_bo));
			scrub_bo.nd           = nd;
			scrub_bo.dev_addr     = *dev_out;
			scrub_bo.phys_addr    = *phys_out;
			scrub_bo.kvaddr       = *kvaddr_out;
			scrub_bo.size         = eff_size;
			scrub_bo.alloc_size   = eff_size;
			scrub_bo.mem_kind     = NPU_BO_MEM_KIND_HOST_VISIBLE;
			scrub_bo.backing_kind = npu_dev_mem_kind(nd);
			scrub_bo.sync_model   = npu_dev_sync_model(nd);
			scrub_bo.mem_ops      = nd->mem_backend.ops;
			sync_rc = npu_mem_zero_and_sync_bo(nd, &scrub_bo);
			if (sync_rc != 0) {
				/* Roll back the reservation and propagate scrub failure. */
				npu_pool_free_region(nd, aligned_off);
				return sync_rc;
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
	u64 eff_align;
	u64 alloc_sz;
	int rc;

	if (!nd || !dev_addr_out || !host_ptr_out || size == 0)
		return -EINVAL;
	if ((!nd->transport || !nd->transport->bo_alloc) &&
	    (!nd->mem_backend.ops || !nd->mem_backend.ops->alloc))
		return -ENODEV;

	eff_align = max_t(u64, align, LITENPU_ALIGN_BYTES);
	if ((eff_align & (eff_align - 1ULL)) != 0ULL)
		return -EINVAL;

	alloc_sz = ALIGN(size, eff_align);
	if (alloc_sz < size)
		return -EINVAL;

	ka = kzalloc(sizeof(*ka), GFP_KERNEL);
	if (!ka)
		return -ENOMEM;

	ka->bo.nd           = nd;
	ka->bo.size         = size;
	ka->bo.alloc_size   = alloc_sz;
	ka->bo.pool_off     = eff_align;
	ka->bo.flags        = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT;
	ka->bo.mem_kind     = NPU_BO_MEM_KIND_HOST_VISIBLE;
	ka->bo.backing_kind = npu_dev_mem_kind(nd);
	ka->bo.sync_model   = npu_dev_sync_model(nd);
	ka->bo.mem_ops      = nd->mem_backend.ops;

	rc = npu_mem_bo_alloc(nd, &ka->bo);
	if (rc) {
		kfree(ka);
		return rc;
	}

	mutex_lock(&nd->pool_lock);
	list_add(&ka->list, &nd->kmem_allocs);
	mutex_unlock(&nd->pool_lock);

	*dev_addr_out = ka->bo.dev_addr;
	*host_ptr_out = ka->bo.kvaddr;
	return 0;
}

void npu_kmem_free(struct npu_dev *nd, litenpu_dev_addr_t dev_addr,
		   void *host_ptr, u64 size)
{
	struct npu_kmem_alloc *ka, *tmp;
	bool found = false;

	(void)host_ptr;
	(void)size;
	if (!nd || dev_addr == LITENPU_DEV_ADDR_INVALID)
		return;

	mutex_lock(&nd->pool_lock);
	list_for_each_entry_safe(ka, tmp, &nd->kmem_allocs, list) {
		if (ka->bo.dev_addr == dev_addr) {
			list_del(&ka->list);
			found = true;
			break;
		}
	}
	mutex_unlock(&nd->pool_lock);

	if (!found)
		return;

	npu_mem_bo_free(nd, &ka->bo);

	kfree(ka);
}

/* User Buffer Object Lifecycle, Quota & Reference Counting ------------------------------------- */

/*
 * Per-fd quota tracking is strictly separated from backend physical pool capacity:
 * both native and imported BOs are charged against `per_fd_quota_bytes`, while
 * imported BOs are additionally tracked in dedicated per-fd and per-device stats.
 * Caller holds `nd->obj_lock`.
 */
static int npu_file_quota_charge_locked(struct npu_file *nf, u64 alloc_sz,
					bool is_imported)
{
	struct npu_dev *nd = nf->nd;
	u64 quota;

	if (nf->closing)
		return -EBADF;

	quota = READ_ONCE(nd->per_fd_quota_bytes);
	if (quota > 0ULL && (nf->mem_bytes + alloc_sz < nf->mem_bytes ||
			     nf->mem_bytes + alloc_sz > quota))
		return -ENOSPC;

	nf->mem_bytes += alloc_sz;
	nf->bo_count  += 1ULL;
	if (is_imported) {
		nf->imported_mem_bytes += alloc_sz;
		nf->imported_bo_count  += 1ULL;
		atomic64_add((s64)alloc_sz, &nd->imported_mem_bytes);
		atomic64_inc(&nd->imported_bo_count);
	}
	return 0;
}

static void npu_file_quota_uncharge_locked(struct npu_file *nf, u64 alloc_sz,
					   bool is_imported)
{
	struct npu_dev *nd = nf->nd;

	if (nf->mem_bytes >= alloc_sz)
		nf->mem_bytes -= alloc_sz;
	else
		nf->mem_bytes = 0ULL;
	if (nf->bo_count > 0ULL)
		nf->bo_count -= 1ULL;

	if (is_imported) {
		if (nf->imported_mem_bytes >= alloc_sz)
			nf->imported_mem_bytes -= alloc_sz;
		else
			nf->imported_mem_bytes = 0ULL;
		if (nf->imported_bo_count > 0ULL)
			nf->imported_bo_count -= 1ULL;
		if (nd) {
			s64 cur_bytes = atomic64_read(&nd->imported_mem_bytes);
			s64 cur_cnt = atomic64_read(&nd->imported_bo_count);

			if (cur_bytes > 0 && (u64)cur_bytes >= alloc_sz)
				atomic64_set(&nd->imported_mem_bytes,
					     cur_bytes - (s64)alloc_sz);
			else
				atomic64_set(&nd->imported_mem_bytes, 0);
			if (cur_cnt > 0)
				atomic64_set(&nd->imported_bo_count, cur_cnt - 1);
		}
	}
}

static void npu_bo_release(struct kref *ref)
{
	struct npu_bo *bo = container_of(ref, struct npu_bo, refcount);
	struct npu_dev *nd = bo->nd;
	struct npu_file *nf = bo->owner;
	bool is_imported = npu_bo_is_imported(bo);

	if (bo->backing_kind == NPU_MEM_KIND_IMPORTED_USERPTR ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
	    bo->is_userptr)
		npu_bo_unpin_userptr_safe(nd, bo);
	else if (bo->backing_kind == NPU_MEM_KIND_IMPORTED_DMABUF ||
		 bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF ||
		 bo->is_dmabuf)
		npu_bo_release_dmabuf_safe(nd, bo);
	else
		npu_mem_bo_free(nd, bo);

	if (nf) {
		mutex_lock(&nd->obj_lock);
		npu_file_quota_uncharge_locked(nf, bo->alloc_size, is_imported);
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
	u32 access;
	u64 min_align;
	u64 eff_align;
	u64 alloc_sz;
	int id;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.size == 0ULL || (ioc.flags & ~NPU_BO_FLAG_MASK) != 0u ||
	    ioc.reserved != 0u)
		return -EINVAL;

	/* UAPI v4: enforce strict mutual exclusion HOST_RW XOR DEVICE_ONLY. */
	access = ioc.flags & NPU_BO_FLAG_ACCESS_MASK;
	if (access != NPU_BO_FLAG_HOST_RW && access != NPU_BO_FLAG_DEVICE_ONLY)
		return -EINVAL;

	if (ioc.space_hint >= LITENPU_NUM_BINDABLE_SPACES)
		return -EINVAL;

	eff_align = (ioc.align == 0ULL) ? (u64)LITENPU_ALIGN_BYTES : ioc.align;
	if ((eff_align & (eff_align - 1ULL)) != 0ULL)
		return -EINVAL;

	if (ioc.flags & NPU_BO_FLAG_DEVICE_ONLY) {
		min_align = (u64)LITENPU_ALIGN_BYTES;
		eff_align = max_t(u64, eff_align, min_align);
		alloc_sz  = ALIGN(ioc.size, (u64)LITENPU_ALIGN_BYTES);
	} else {
		/* Mappable BOs are isolated at PAGE_SIZE granularity so VMA mappings never overlap fds. */
		min_align = (u64)PAGE_SIZE;
		eff_align = max_t(u64, eff_align, min_align);
		alloc_sz  = PAGE_ALIGN(ioc.size);
	}
	if (alloc_sz < ioc.size)
		return -EINVAL;

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return -ENOMEM;

	kref_init(&bo->refcount);
	bo->nd           = nd;
	bo->owner        = nf;
	bo->flags        = ioc.flags;
	bo->space_hint   = ioc.space_hint;
	bo->size         = ioc.size;
	bo->alloc_size   = alloc_sz;
	bo->align        = eff_align;
	bo->mem_kind     = (ioc.flags & NPU_BO_FLAG_DEVICE_ONLY) ?
			   NPU_BO_MEM_KIND_DEVICE_ONLY :
			   NPU_BO_MEM_KIND_HOST_VISIBLE;
	bo->backing_kind = npu_dev_mem_kind(nd);
	bo->sync_model   = npu_dev_sync_model(nd);
	bo->mem_ops      = nd->mem_backend.ops;
	INIT_LIST_HEAD(&bo->file_node);

	mutex_lock(&nd->obj_lock);
	rc = npu_file_quota_charge_locked(nf, alloc_sz, false);
	if (rc) {
		mutex_unlock(&nd->obj_lock);
		kfree(bo);
		return rc;
	}
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	/* Temporarily store requested alignment in pool_off for backend/transport alloc. */
	bo->pool_off = eff_align;
	rc = npu_mem_bo_alloc(nd, bo);
	if (rc) {
		mutex_lock(&nd->obj_lock);
		npu_file_quota_uncharge_locked(nf, alloc_sz, false);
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
	if (bo->dma_pin_count > 0u) {
		mutex_unlock(&nd->obj_lock);
		return -EBUSY;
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

	if (bo->is_dmabuf ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF ||
	    bo->backing_kind == NPU_MEM_KIND_IMPORTED_DMABUF) {
		npu_bo_put(bo);
		return -EOPNOTSUPP;
	}

	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u ||
	    bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY ||
	    npu_bo_is_imported(bo)) {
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
		if (ioc.dir & NPU_BO_SYNC_TO_DEVICE) {
			rc = npu_mem_prep_for_device(nd, bo, ioc.offset, sync_len,
						     LITENPU_SYNC_TO_DEV);
		}
		if (!rc && (ioc.dir & NPU_BO_SYNC_FROM_DEVICE)) {
			rc = npu_mem_finish_for_cpu(nd, bo, ioc.offset, sync_len,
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

	if (bo->is_dmabuf ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF ||
	    bo->backing_kind == NPU_MEM_KIND_IMPORTED_DMABUF) {
		npu_bo_put(bo);
		return -EOPNOTSUPP;
	}

	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u ||
	    bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY ||
	    npu_bo_is_imported(bo)) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	map_size = vma->vm_end - vma->vm_start;
	if (map_size == 0 || (u64)map_size > bo->alloc_size) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	rc = npu_mem_bo_mmap(nd, bo, vma);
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

/* BO In-Flight Pin / Fence Tracking Helpers ---------------------------------------------------- */

bool npu_bo_has_inflight_fence_locked(struct npu_file *nf, const struct npu_bo *bo)
{
	struct npu_fence_entry *fe;
	u32 i;

	if (!nf || !bo)
		return false;

	list_for_each_entry(fe, &nf->fence_list, file_node) {
		if (!fe->bo_refs)
			continue;
		for (i = 0u; i < fe->num_bo_refs; ++i) {
			if (fe->bo_refs[i].bo == bo)
				return true;
		}
	}
	return false;
}

int npu_bo_dma_pin_try(struct npu_file *nf, struct npu_bo *bo)
{
	struct npu_dev *nd;

	if (!nf || !bo || !bo->nd)
		return -EINVAL;

	nd = bo->nd;
	mutex_lock(&nd->obj_lock);
	if (bo->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		return -EPERM;
	}
	if (bo->dma_pin_count > 0u ||
	    npu_bo_has_inflight_fence_locked(nf, bo) ||
	    bo->dma_pin_count == U32_MAX) {
		mutex_unlock(&nd->obj_lock);
		return -EBUSY;
	}
	bo->dma_pin_count++;
	mutex_unlock(&nd->obj_lock);
	return 0;
}

void npu_bo_dma_unpin(struct npu_bo *bo)
{
	struct npu_dev *nd;

	if (!bo || !bo->nd)
		return;

	nd = bo->nd;
	mutex_lock(&nd->obj_lock);
	if (bo->dma_pin_count > 0u)
		bo->dma_pin_count--;
	mutex_unlock(&nd->obj_lock);
}

/* Shared User-Page Pin, SG Mapping & Partial-Beat Copy Helpers --------------------------------- */

int npu_sgtable_check_dma_mask(const struct sg_table *sgt, u8 addr_bits)
{
	struct scatterlist *sg;
	unsigned int i;
	u64 mask;

	if (!sgt || !sgt->sgl || sgt->nents == 0u ||
	    addr_bits == 0u || addr_bits > 64u)
		return -EINVAL;

	if (addr_bits == 64u) {
		for_each_sgtable_dma_sg(sgt, sg, i) {
			u64 daddr = (u64)sg_dma_address(sg);
			u64 dlen  = (u64)sg_dma_len(sg);
			u64 end;

			if (dlen == 0ULL)
				continue;
			if (check_add_overflow(daddr, dlen - 1ULL, &end))
				return -EOVERFLOW;
		}
		return 0;
	}

	mask = DMA_BIT_MASK(addr_bits);
	for_each_sgtable_dma_sg(sgt, sg, i) {
		u64 daddr = (u64)sg_dma_address(sg);
		u64 dlen  = (u64)sg_dma_len(sg);
		u64 end;

		if (dlen == 0ULL)
			continue;
		if (check_add_overflow(daddr, dlen - 1ULL, &end) || end > mask)
			return -EOVERFLOW;
	}
	return 0;
}

int npu_sgtable_validate_phys_contiguous(const struct sg_table *sgt,
					 u64 expected_size,
					 u64 *phys_addr_out)
{
	struct scatterlist *sg;
	unsigned int i;
	bool have_first = false;
	u64 base_phys = 0ULL;
	u64 expected_next = 0ULL;
	u64 total_len = 0ULL;

	if (!sgt || !sgt->sgl || sgt->orig_nents == 0u ||
	    expected_size == 0ULL || !phys_addr_out)
		return -EINVAL;

	for_each_sgtable_sg(sgt, sg, i) {
		u64 seg_phys;
		u64 seg_len  = (u64)sg->length;
		u64 seg_end;

		if (seg_len == 0ULL)
			continue;
#ifndef KSHIM_H
		if (!sg_page(sg))
			return -EOPNOTSUPP;
#endif
		seg_phys = (u64)sg_phys(sg);
		if (check_add_overflow(seg_phys, seg_len, &seg_end))
			return -EOVERFLOW;

		if (!have_first) {
			base_phys     = seg_phys;
			expected_next = seg_end;
			total_len     = seg_len;
			have_first    = true;
		} else {
			/* Reject holes, overlaps, and non-contiguous physical segments. */
			if (seg_phys != expected_next)
				return -EOPNOTSUPP;
			if (check_add_overflow(total_len, seg_len, &total_len))
				return -EOVERFLOW;
			expected_next = seg_end;
		}
	}

	if (!have_first || total_len != expected_size)
		return -EIO;

	*phys_addr_out = base_phys;
	return 0;
}

static int npu_user_pages_pin_impl(struct device *dev, unsigned long user_addr,
				   u64 size, bool write_to_user,
				   bool check_32bit_dma_mask,
				   enum dma_data_direction dma_dir,
				   struct npu_pinned_user_buf *out)
{
	unsigned long u_size;
	unsigned long u_end;
	unsigned long start_aligned;
	unsigned int page_off;
	unsigned int nr_pages;
	unsigned int pinned = 0u;
	unsigned int gup_flags;
	u64 span;
	u64 nr_pages64;
	struct page **pages = NULL;
	int rc;

	if (!out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));

	if (!dev && check_32bit_dma_mask)
		return -EINVAL;
	if (user_addr == 0UL || size == 0ULL)
		return -EINVAL;
	if (size > (u64)ULONG_MAX)
		return -EINVAL;

	u_size = (unsigned long)size;
	if (check_add_overflow(user_addr, u_size, &u_end))
		return -EINVAL;
	if (!access_ok((const void __user *)user_addr, u_size))
		return -EFAULT;

	page_off      = (unsigned int)(user_addr & ((unsigned long)PAGE_SIZE - 1UL));
	start_aligned = user_addr & ~((unsigned long)PAGE_SIZE - 1UL);

	if (check_add_overflow((u64)page_off, size, &span))
		return -EINVAL;
	if (check_add_overflow(span, (u64)PAGE_SIZE - 1ULL, &nr_pages64))
		return -EINVAL;
	nr_pages64 >>= PAGE_SHIFT;
	if (nr_pages64 == 0ULL || nr_pages64 > (u64)NPU_USER_PIN_MAX_PAGES ||
	    nr_pages64 > (u64)INT_MAX)
		return -EINVAL;
	nr_pages = (unsigned int)nr_pages64;

	pages = kvmalloc_array(nr_pages, sizeof(*pages), GFP_KERNEL);
	if (!pages)
		return -ENOMEM;

	/*
	 * Conditional FOLL_WRITE only when writing into user pages (e.g. BO_READ
	 * or writable USERPTR); read-only inputs must NEVER pass FOLL_WRITE, and
	 * FOLL_LONGTERM is intentionally omitted per ADR-0017 §5.
	 */
	gup_flags = write_to_user ? (unsigned int)FOLL_WRITE : 0u;
	while (pinned < nr_pages) {
		unsigned long cur_addr = start_aligned + ((unsigned long)pinned << PAGE_SHIFT);
		int req = (int)(nr_pages - pinned);
		int ret;

		ret = pin_user_pages_fast(cur_addr, req, gup_flags, pages + pinned);
		if (ret < 0) {
			rc = ret;
			goto err_unpin;
		}
		if (ret == 0) {
			rc = -EFAULT;
			goto err_unpin;
		}
		if (ret > req) {
			pinned += (unsigned int)req;
			rc = -EFAULT;
			goto err_unpin;
		}
		pinned += (unsigned int)ret;
	}

	rc = sg_alloc_table_from_pages(&out->sgt, pages, nr_pages,
				       page_off, u_size, GFP_KERNEL);
	if (rc)
		goto err_unpin;
	out->sg_allocated = true;

	if (dev) {
		rc = dma_map_sgtable(dev, &out->sgt, dma_dir, 0);
		if (rc)
			goto err_free_sg;
		out->dma_mapped = true;
		out->dev        = dev;
		out->dma_dir    = dma_dir;

		if (out->sgt.nents == 0u) {
			rc = -EIO;
			goto err_unmap_dma;
		}
		if (check_32bit_dma_mask) {
			rc = npu_sgtable_check_dma_mask(&out->sgt, 32u);
			if (rc)
				goto err_unmap_dma;
		}
	}

	out->pages         = pages;
	out->nr_pages      = nr_pages;
	out->page_off      = page_off;
	out->size          = size;
	out->user_addr     = user_addr;
	out->write_to_user = write_to_user;
	return 0;

err_unmap_dma:
	dma_unmap_sgtable(dev, &out->sgt, dma_dir, 0);
	out->dma_mapped = false;
err_free_sg:
	sg_free_table(&out->sgt);
	out->sg_allocated = false;
err_unpin:
	if (pinned > 0u)
		unpin_user_pages(pages, pinned);
	kvfree(pages);
	memset(out, 0, sizeof(*out));
	return rc;
}

int npu_user_pages_pin(struct device *dev, unsigned long user_addr, u64 size,
		       bool write_to_user, bool check_32bit_dma_mask,
		       struct npu_pinned_user_buf *out)
{
	enum dma_data_direction dma_dir =
		write_to_user ? DMA_FROM_DEVICE : DMA_TO_DEVICE;

	return npu_user_pages_pin_impl(dev, user_addr, size, write_to_user,
				       check_32bit_dma_mask, dma_dir, out);
}

void npu_user_pages_unpin(struct npu_pinned_user_buf *buf, bool mark_dirty)
{
	if (!buf)
		return;

	if (buf->dma_mapped && buf->dev) {
		dma_unmap_sgtable(buf->dev, &buf->sgt, buf->dma_dir, 0);
		buf->dma_mapped = false;
	}
	if (buf->sg_allocated) {
		sg_free_table(&buf->sgt);
		buf->sg_allocated = false;
	}
	if (buf->pages) {
		if (buf->nr_pages > 0u) {
			unpin_user_pages_dirty_lock(buf->pages, buf->nr_pages,
						    mark_dirty && buf->write_to_user);
		}
		kvfree(buf->pages);
		buf->pages = NULL;
	}
	buf->nr_pages      = 0u;
	buf->page_off      = 0u;
	buf->size          = 0ULL;
	buf->user_addr     = 0UL;
	buf->dev           = NULL;
	buf->write_to_user = false;
}

int npu_dma_split_partial_beats(u64 bo_offset, u64 size,
				struct npu_dma_beat_split *out)
{
	u64 end;
	u64 rem = size;
	u64 cur = bo_offset;
	u32 misalign;
	u32 to_beat;

	if (!out || size == 0ULL)
		return -EINVAL;
	if (check_add_overflow(bo_offset, size, &end))
		return -EINVAL;

	memset(out, 0, sizeof(*out));
	misalign = (u32)(cur & ((u64)NPU_DMA_BEAT_BYTES - 1ULL));
	if (misalign != 0u) {
		to_beat = NPU_DMA_BEAT_BYTES - misalign;
		out->head_off = cur;
		out->head_len = (rem < (u64)to_beat) ? (u32)rem : to_beat;
		cur += (u64)out->head_len;
		rem -= (u64)out->head_len;
	}

	out->mid_off = cur;
	out->mid_len = rem & ~((u64)NPU_DMA_BEAT_BYTES - 1ULL);
	cur += out->mid_len;
	rem -= out->mid_len;

	if (rem > 0ULL) {
		out->tail_off = cur;
		out->tail_len = (u32)rem;
	}
	return 0;
}

static int npu_user_pages_copy_pinned_impl(const struct npu_pinned_user_buf *buf,
					   u64 buf_off, void *kbuf,
					   size_t len, bool to_user)
{
	u64 end;
	u64 linear_off;
	size_t copied = 0;

	if (!buf || !buf->pages || buf->nr_pages == 0u)
		return -EINVAL;
	if (to_user && !buf->write_to_user)
		return -EACCES;
	if (check_add_overflow(buf_off, (u64)len, &end) || end > buf->size)
		return -EINVAL;
	if (len == 0)
		return 0;
	if (!kbuf)
		return -EINVAL;
	if (check_add_overflow((u64)buf->page_off, buf_off, &linear_off))
		return -EINVAL;

	while (copied < len) {
		u64 pos = linear_off + (u64)copied;
		u64 pg_idx64 = pos >> PAGE_SHIFT;
		unsigned int pg_off = (unsigned int)(pos & ((u64)PAGE_SIZE - 1ULL));
		size_t chunk = min_t(size_t, len - copied,
				     (size_t)PAGE_SIZE - (size_t)pg_off);
		struct page *pg;
		u8 *kaddr;

		if (pg_idx64 >= (u64)buf->nr_pages)
			return -EFAULT;
		pg = buf->pages[pg_idx64];
		if (!pg)
			return -EFAULT;

		kaddr = (u8 *)kmap_local_page(pg);
		if (!kaddr)
			return -EFAULT;

		if (to_user) {
			memcpy(kaddr + pg_off, (const u8 *)kbuf + copied, chunk);
			flush_dcache_page(pg);
		} else {
			memcpy((u8 *)kbuf + copied, kaddr + pg_off, chunk);
		}
		kunmap_local(kaddr);
		copied += chunk;
	}

	return 0;
}

int npu_user_pages_copy_from_pinned(const struct npu_pinned_user_buf *buf,
				    u64 buf_off, void *dst, size_t len)
{
	return npu_user_pages_copy_pinned_impl(buf, buf_off, dst, len, false);
}

int npu_user_pages_copy_to_pinned(struct npu_pinned_user_buf *buf,
				  u64 buf_off, const void *src, size_t len)
{
	return npu_user_pages_copy_pinned_impl(buf, buf_off, (void *)src, len, true);
}

int npu_user_pages_copy_partial_beat(struct npu_pinned_user_buf *buf,
				     u64 buf_off, void *beat_buf, u32 beat_off,
				     u32 len, bool to_user)
{
	if (!beat_buf || len == 0u || len >= NPU_DMA_BEAT_BYTES)
		return -EINVAL;
	if (beat_off >= NPU_DMA_BEAT_BYTES ||
	    len > (NPU_DMA_BEAT_BYTES - beat_off))
		return -EINVAL;

	return npu_user_pages_copy_pinned_impl(buf, buf_off,
					       (u8 *)beat_buf + beat_off,
					       (size_t)len, to_user);
}

/* Host-Visible BO User-Copy Helpers (BO_WRITE / BO_READ) --------------------------------------- */

static int npu_bo_host_rw_validate(const struct npu_dev *nd,
				   const struct npu_bo *bo,
				   u64 bo_offset, const void __user *user_ptr,
				   u64 size)
{
	u64 end;

	if (!nd || !bo || !user_ptr || size == 0ULL)
		return -EINVAL;
	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u ||
	    bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF ||
	    !bo->kvaddr)
		return -EOPNOTSUPP;
	if (check_add_overflow(bo_offset, size, &end))
		return -EINVAL;
	if (end > bo->size || end > bo->alloc_size)
		return -EINVAL;
	if (bo_offset > (u64)(~(size_t)0) || size > (u64)(~(size_t)0) ||
	    end > (u64)(~(size_t)0))
		return -EINVAL;
	if (!access_ok(user_ptr, (size_t)size))
		return -EFAULT;
	return 0;
}

int npu_bo_host_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
				u64 bo_offset, const void __user *user_ptr,
				u64 size)
{
	size_t off;
	size_t total;
	size_t copied = 0;
	int rc;

	rc = npu_bo_host_rw_validate(nd, bo, bo_offset, user_ptr, size);
	if (rc != 0)
		return rc;

	off   = (size_t)bo_offset;
	total = (size_t)size;
	while (copied < total) {
		size_t chunk = min_t(size_t, total - copied, 1UL << 20);

		if (copy_from_user((u8 *)bo->kvaddr + off + copied,
				   (const u8 __user *)user_ptr + copied,
				   chunk))
			return -EFAULT;
		copied += chunk;
		if (copied < total)
			cond_resched();
	}

	{
		enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

		if (model == NPU_SYNC_MODEL_UNCACHED) {
			dma_wmb();
		} else if (npu_sync_model_needs_maintenance(model)) {
			rc = npu_mem_prep_for_device(nd, bo, bo_offset, size,
						     LITENPU_SYNC_TO_DEV);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}

int npu_bo_host_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
			     u64 bo_offset, void __user *user_ptr,
			     u64 size)
{
	size_t off;
	size_t total;
	size_t copied = 0;
	int rc;

	rc = npu_bo_host_rw_validate(nd, bo, bo_offset, user_ptr, size);
	if (rc != 0)
		return rc;

	{
		enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

		if (model == NPU_SYNC_MODEL_UNCACHED) {
			dma_rmb();
		} else if (npu_sync_model_needs_maintenance(model)) {
			rc = npu_mem_finish_for_cpu(nd, bo, bo_offset, size,
						    LITENPU_SYNC_FROM_DEV);
			if (rc != 0)
				return rc;
		}
	}

	off   = (size_t)bo_offset;
	total = (size_t)size;
	while (copied < total) {
		size_t chunk = min_t(size_t, total - copied, 1UL << 20);

		if (copy_to_user((u8 __user *)user_ptr + copied,
				 (const u8 *)bo->kvaddr + off + copied,
				 chunk))
			return -EFAULT;
		copied += chunk;
		if (copied < total)
			cond_resched();
	}
	return 0;
}

/* Shared-Memory USERPTR Zero-Copy BO Import & Teardown (D1.9 / ADR-0017 §5) -------------------- */

void npu_bo_unpin_userptr_safe(struct npu_dev *nd, struct npu_bo *bo)
{
	struct npu_pinned_user_buf detached;
	bool had_pin = false;
	bool mark_dirty = false;

	if (!bo)
		return;

	if (nd)
		mutex_lock(&nd->obj_lock);
	if (bo->is_userptr) {
		detached = bo->userptr_pin;
		memset(&bo->userptr_pin, 0, sizeof(bo->userptr_pin));
		mark_dirty = (bo->userptr_flags & NPU_BO_USERPTR_FLAG_WRITE) != 0u;
		bo->is_userptr = false;
		had_pin = true;
	}
	if (nd)
		mutex_unlock(&nd->obj_lock);

	if (had_pin)
		npu_user_pages_unpin(&detached, mark_dirty);
}

void npu_mem_unpin_all_userptr(struct npu_dev *nd)
{
	if (!nd)
		return;

	for (;;) {
		struct npu_file *nf;
		struct npu_bo *bo;
		struct npu_pinned_user_buf detached;
		bool found = false;
		bool mark_dirty = false;

		mutex_lock(&nd->obj_lock);
		list_for_each_entry(nf, &nd->file_list, file_node) {
			list_for_each_entry(bo, &nf->bo_list, file_node) {
				if (bo->is_userptr) {
					detached = bo->userptr_pin;
					memset(&bo->userptr_pin, 0,
					       sizeof(bo->userptr_pin));
					mark_dirty =
						(bo->userptr_flags &
						 NPU_BO_USERPTR_FLAG_WRITE) != 0u;
					bo->is_userptr = false;
					found = true;
					break;
				}
			}
			if (found)
				break;
		}
		mutex_unlock(&nd->obj_lock);

		if (!found)
			break;
		npu_user_pages_unpin(&detached, mark_dirty);
	}
}

#if defined(KSHIM_H) && !defined(KSHIM_HAS_USERPTR_VMA_API)
/*
 * Legacy host-shim compatibility for pre-D1.9 tests compiling against `KSHIM_H`
 * without `mm_struct` / `mmap_read_lock` / `find_vma` / `VM_PFNMAP` / `VM_IO`.
 * Real Linux kernel builds never define `KSHIM_H`, and D1.9+ host tests define
 * `KSHIM_HAS_USERPTR_VMA_API` exercising 100% of the real VMA check below.
 */
static int npu_userptr_check_vmas(unsigned long start, unsigned long end)
{
	(void)start;
	(void)end;
	return -EOPNOTSUPP;
}
#else
static int npu_userptr_check_vmas(unsigned long start, unsigned long end)
{
	struct mm_struct *mm = current->mm;
	unsigned long addr = start;

	if (!mm || start == 0UL || end <= start)
		return -EINVAL;

	mmap_read_lock(mm);
	while (addr < end) {
		struct vm_area_struct *vma = find_vma(mm, addr);

		if (!vma || vma->vm_start > addr || vma->vm_end <= addr) {
			mmap_read_unlock(mm);
			return -EFAULT;
		}
		if ((vma->vm_flags & (VM_PFNMAP | VM_IO)) != 0UL) {
			mmap_read_unlock(mm);
			return -EINVAL;
		}
		addr = (vma->vm_end < end) ? vma->vm_end : end;
	}
	mmap_read_unlock(mm);
	return 0;
}
#endif

static int npu_userptr_validate_sg_contiguous(struct npu_dev *nd,
					      const struct sg_table *sgt,
					      u64 expected_size,
					      u64 *phys_addr_out,
					      u64 *dev_addr_out)
{
	struct scatterlist *sg;
	unsigned int i;
	bool have_first = false;
	u64 base_dma = 0ULL;
	u64 expected_next = 0ULL;
	u64 total_len = 0ULL;
	u64 dma_off;
	u64 dev_addr;
	u64 dev_end;
	u8 addr_bits;

	if (!nd || !sgt || !sgt->sgl || sgt->nents == 0u ||
	    expected_size == 0ULL || !phys_addr_out || !dev_addr_out)
		return -EINVAL;

	for_each_sgtable_dma_sg(sgt, sg, i) {
		u64 seg_addr = (u64)sg_dma_address(sg);
		u64 seg_len  = (u64)sg_dma_len(sg);
		u64 seg_end;

		if (seg_len == 0ULL)
			continue;
		if (check_add_overflow(seg_addr, seg_len, &seg_end))
			return -EOVERFLOW;

		if (!have_first) {
			base_dma      = seg_addr;
			expected_next = seg_end;
			total_len     = seg_len;
			have_first    = true;
		} else {
			/*
			 * Deterministic IOMMU-less > 4 KiB fragmentation check:
			 * if multi-page user memory is not physically/DMA
			 * contiguous, reject with -EOPNOTSUPP so userspace
			 * falls back to staging cleanly.
			 */
			if (seg_addr != expected_next)
				return -EOPNOTSUPP;
			if (check_add_overflow(total_len, seg_len, &total_len))
				return -EOVERFLOW;
			expected_next = seg_end;
		}
	}

	if (!have_first || total_len != expected_size)
		return -EIO;

	if ((base_dma & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)
		return -EINVAL;

	dma_off = (nd->transport && nd->transport->get_dma_phys_offset) ?
		  nd->transport->get_dma_phys_offset(nd, 0u) :
		  nd->dma_phys_offset;
	if (base_dma < dma_off)
		return -EOVERFLOW;

	dev_addr = base_dma - dma_off;
	if ((dev_addr & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)
		return -EINVAL;

	if (check_add_overflow(dev_addr, expected_size - 1ULL, &dev_end))
		return -EOVERFLOW;

	addr_bits = nd->phys_addr_bits ? nd->phys_addr_bits : (u8)LITENPU_PHYS_ADDR_BITS;
	if (addr_bits == 0u || addr_bits > 64u)
		return -EINVAL;
	if (addr_bits < 64u) {
		u64 max_addr = DMA_BIT_MASK(addr_bits);

		if (dev_end > max_addr)
			return -EOVERFLOW;
	}

	*phys_addr_out = base_dma;
	*dev_addr_out  = dev_addr;
	return 0;
}

int npu_bo_import_userptr_shared(struct npu_dev *nd, struct npu_file *nf,
				 const struct npu_ioc_bo_import_userptr *req,
				 u32 *handle_out)
{
	struct npu_bo *bo;
	unsigned long u_base;
	unsigned long u_size;
	unsigned long u_end;
	u64 alloc_sz;
	u64 phys_addr = 0ULL;
	u64 dev_addr = 0ULL;
	bool allow_write;
	enum dma_data_direction dma_dir;
	int id;
	int rc;

	if (!nd || !nf || !req || !handle_out)
		return -EINVAL;
	*handle_out = 0u;

	if (!nd->dev)
		return -ENODEV;
	/* Shared-memory platforms only; discrete VRAM strictly returns -EOPNOTSUPP. */
	if (npu_dev_is_device_local(nd))
		return -EOPNOTSUPP;

	if (req->reserved != 0u)
		return -EINVAL;
	if ((req->flags & ~NPU_BO_USERPTR_FLAG_MASK) != 0u)
		return -EINVAL;
	if (req->usage >= LITENPU_NUM_BASE_REG_SPACES)
		return -EINVAL;
	if (req->user_ptr == 0ULL || req->size == 0ULL)
		return -EINVAL;
	if ((req->user_ptr & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)
		return -EINVAL;
	if (req->size > (u64)(~(size_t)0) || req->size > (u64)ULONG_MAX)
		return -EINVAL;

	u_base = (unsigned long)req->user_ptr;
	u_size = (unsigned long)req->size;
	if ((u64)u_base != req->user_ptr)
		return -EINVAL;
	if (check_add_overflow(u_base, u_size, &u_end))
		return -EINVAL;

	alloc_sz = ALIGN(req->size, (u64)LITENPU_ALIGN_BYTES);
	if (alloc_sz < req->size)
		return -EINVAL;

	/* Explicitly reject VM_PFNMAP / VM_IO / unmapped VMAs before pinning. */
	rc = npu_userptr_check_vmas(u_base, u_end);
	if (rc != 0)
		return rc;

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return -ENOMEM;

	kref_init(&bo->refcount);
	bo->nd           = nd;
	bo->owner        = nf;
	bo->flags        = req->flags;
	bo->space_hint   = req->usage;
	bo->size         = req->size;
	bo->alloc_size   = alloc_sz;
	bo->align        = (u64)LITENPU_ALIGN_BYTES;
	bo->mem_kind     = NPU_BO_MEM_KIND_IMPORTED_USERPTR;
	bo->backing_kind = NPU_MEM_KIND_IMPORTED_USERPTR;
	bo->sync_model   = npu_imported_bo_sync_model(nd);
	bo->mem_ops      = nd->mem_backend.ops;
	INIT_LIST_HEAD(&bo->file_node);

	mutex_lock(&nd->obj_lock);
	rc = npu_file_quota_charge_locked(nf, alloc_sz, true);
	if (rc) {
		mutex_unlock(&nd->obj_lock);
		kfree(bo);
		return rc;
	}
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	/*
	 * Conditional FOLL_WRITE only when NPU_BO_USERPTR_FLAG_WRITE is set;
	 * read-only input imports never pass FOLL_WRITE (allows RO/COW pages),
	 * and FOLL_LONGTERM is never passed (preserves CMA migration).
	 */
	allow_write = (req->flags & NPU_BO_USERPTR_FLAG_WRITE) != 0u;
	dma_dir     = allow_write ? DMA_BIDIRECTIONAL : DMA_TO_DEVICE;
	rc = npu_user_pages_pin_impl(nd->dev, u_base, req->size,
				     allow_write, false, dma_dir,
				     &bo->userptr_pin);
	if (rc != 0)
		goto err_rollback_quota;

	rc = npu_userptr_validate_sg_contiguous(nd, &bo->userptr_pin.sgt,
						req->size,
						&phys_addr, &dev_addr);
	if (rc != 0) {
		npu_user_pages_unpin(&bo->userptr_pin, false);
		goto err_rollback_quota;
	}

	bo->phys_addr     = phys_addr;
	bo->dev_addr      = dev_addr;
	bo->kvaddr        = NULL;
	bo->is_dma_alloc  = false;
	bo->is_userptr    = true;
	bo->userptr_flags = req->flags;

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		bo->userptr_flags = 0u;
		mutex_unlock(&nd->obj_lock);
		npu_bo_put(bo);
		return -EBADF;
	}
	id = idr_alloc(&nd->bo_idr, bo, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		bo->userptr_flags = 0u;
		mutex_unlock(&nd->obj_lock);
		npu_bo_put(bo);
		return id;
	}
	bo->handle = (u32)id;
	list_add_tail(&bo->file_node, &nf->bo_list);
	mutex_unlock(&nd->obj_lock);

	*handle_out = bo->handle;
	return 0;

err_rollback_quota:
	mutex_lock(&nd->obj_lock);
	npu_file_quota_uncharge_locked(nf, alloc_sz, true);
	mutex_unlock(&nd->obj_lock);
	npu_file_put(nf);
	kfree(bo);
	return rc;
}

/* Contiguous CMA dma-buf Export & Strict sg_phys() Contiguous Import (D2B.4a / D2B.4b) --------- */

static inline struct sg_table *
npu_dmabuf_map_attachment(struct dma_buf_attachment *attach,
			  enum dma_data_direction dir)
{
#if !defined(KSHIM_H) && LINUX_VERSION_CODE >= KERNEL_VERSION(6, 2, 0)
	return dma_buf_map_attachment_unlocked(attach, dir);
#else
	return dma_buf_map_attachment(attach, dir);
#endif
}

static inline void
npu_dmabuf_unmap_attachment(struct dma_buf_attachment *attach,
			    struct sg_table *sgt,
			    enum dma_data_direction dir)
{
#if !defined(KSHIM_H) && LINUX_VERSION_CODE >= KERNEL_VERSION(6, 2, 0)
	dma_buf_unmap_attachment_unlocked(attach, sgt, dir);
#else
	dma_buf_unmap_attachment(attach, sgt, dir);
#endif
}

struct npu_dmabuf_export {
	struct npu_bo   *bo;
	struct dma_resv  resv;
};

static int npu_dmabuf_attach(struct dma_buf *dmabuf,
			     struct dma_buf_attachment *attach)
{
	struct npu_dmabuf_export *exp = dmabuf ? dmabuf->priv : NULL;
	struct npu_bo *bo = exp ? exp->bo : NULL;
	struct npu_dev *nd = bo ? bo->nd : NULL;

	if (!nd || !bo || !attach || !attach->dev)
		return -EINVAL;
	if (READ_ONCE(nd->unregistered))
		return -ENODEV;
	if (!npu_dev_can_dmabuf_export(nd, bo) ||
	    bo->backing_kind != NPU_MEM_KIND_CMA ||
	    !bo->is_dma_alloc || !bo->contiguous_verified)
		return -EOPNOTSUPP;
	return 0;
}

static void npu_dmabuf_detach(struct dma_buf *dmabuf,
			      struct dma_buf_attachment *attach)
{
	(void)dmabuf;
	(void)attach;
}

static struct sg_table *npu_dmabuf_map_dma_buf(struct dma_buf_attachment *attach,
					       enum dma_data_direction dir)
{
	struct npu_dmabuf_export *exp;
	struct npu_bo *bo;
	struct npu_dev *nd;
	struct sg_table *sgt;
	int rc;

	if (!attach || !attach->dmabuf || !attach->dev)
		return ERR_PTR(-EINVAL);
	if (dir != DMA_BIDIRECTIONAL && dir != DMA_TO_DEVICE &&
	    dir != DMA_FROM_DEVICE)
		return ERR_PTR(-EINVAL);

	exp = attach->dmabuf->priv;
	bo  = exp ? exp->bo : NULL;
	nd  = bo ? bo->nd : NULL;
	if (!nd || !bo)
		return ERR_PTR(-EINVAL);
	if (READ_ONCE(nd->unregistered))
		return ERR_PTR(-ENODEV);
	if (!npu_dev_can_dmabuf_export(nd, bo) ||
	    bo->backing_kind != NPU_MEM_KIND_CMA ||
	    !bo->is_dma_alloc || !bo->contiguous_verified)
		return ERR_PTR(-EOPNOTSUPP);

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);

	rc = npu_mem_get_sgtable(nd, bo, sgt);
	if (rc != 0) {
		kfree(sgt);
		return ERR_PTR(rc);
	}

	rc = dma_map_sgtable(attach->dev, sgt, dir, 0);
	if (rc != 0) {
		sg_free_table(sgt);
		kfree(sgt);
		return ERR_PTR(rc);
	}

	return sgt;
}

static void npu_dmabuf_unmap_dma_buf(struct dma_buf_attachment *attach,
				     struct sg_table *sgt,
				     enum dma_data_direction dir)
{
	if (!sgt)
		return;
	if (attach && attach->dev)
		dma_unmap_sgtable(attach->dev, sgt, dir, 0);
	sg_free_table(sgt);
	kfree(sgt);
}

static void npu_dmabuf_release(struct dma_buf *dmabuf)
{
	struct npu_dmabuf_export *exp;

	if (!dmabuf)
		return;
	exp = dmabuf->priv;
	if (!exp)
		return;

	dmabuf->priv = NULL;
	dmabuf->resv = NULL;
	dma_resv_fini(&exp->resv);
	npu_bo_put(exp->bo);
	kfree(exp);
}

static int npu_dmabuf_begin_cpu_access(struct dma_buf *dmabuf,
				       enum dma_data_direction dir)
{
	struct npu_dmabuf_export *exp = dmabuf ? dmabuf->priv : NULL;
	struct npu_bo *bo = exp ? exp->bo : NULL;
	struct npu_dev *nd = bo ? bo->nd : NULL;

	if (!nd || !bo)
		return -EINVAL;
	if (READ_ONCE(nd->unregistered))
		return -ENODEV;
	if (dir == DMA_FROM_DEVICE || dir == DMA_BIDIRECTIONAL) {
		u64 len = bo->dma_size ? bo->dma_size : bo->alloc_size;

		return npu_mem_finish_for_cpu(nd, bo, 0ULL, len,
					      LITENPU_SYNC_FROM_DEV);
	}
	return 0;
}

static int npu_dmabuf_end_cpu_access(struct dma_buf *dmabuf,
				     enum dma_data_direction dir)
{
	struct npu_dmabuf_export *exp = dmabuf ? dmabuf->priv : NULL;
	struct npu_bo *bo = exp ? exp->bo : NULL;
	struct npu_dev *nd = bo ? bo->nd : NULL;

	if (!nd || !bo)
		return -EINVAL;
	if (READ_ONCE(nd->unregistered))
		return -ENODEV;
	if (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL) {
		u64 len = bo->dma_size ? bo->dma_size : bo->alloc_size;

		return npu_mem_prep_for_device(nd, bo, 0ULL, len,
					       LITENPU_SYNC_TO_DEV);
	}
	return 0;
}

static int npu_dmabuf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
	struct npu_dmabuf_export *exp = dmabuf ? dmabuf->priv : NULL;
	struct npu_bo *bo = exp ? exp->bo : NULL;
	struct npu_dev *nd = bo ? bo->nd : NULL;
	unsigned long map_size;

	if (!nd || !bo || !vma)
		return -EINVAL;
	if (READ_ONCE(nd->unregistered))
		return -ENODEV;
	if ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u ||
	    bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY ||
	    npu_bo_is_imported(bo))
		return -EOPNOTSUPP;
	if (vma->vm_pgoff != 0UL)
		return -EINVAL;

	map_size = vma->vm_end - vma->vm_start;
	if (map_size == 0UL || (u64)map_size > bo->alloc_size ||
	    (bo->dma_size > 0ULL && (u64)map_size > bo->dma_size))
		return -EINVAL;

	/* Delegate to CMA `dma_mmap_attrs()` so VMA/sync_model parity is enforced. */
	return npu_mem_bo_mmap(nd, bo, vma);
}

static const struct dma_buf_ops npu_dmabuf_ops = {
	.attach           = npu_dmabuf_attach,
	.detach           = npu_dmabuf_detach,
	.map_dma_buf      = npu_dmabuf_map_dma_buf,
	.unmap_dma_buf    = npu_dmabuf_unmap_dma_buf,
	.release          = npu_dmabuf_release,
	.begin_cpu_access = npu_dmabuf_begin_cpu_access,
	.end_cpu_access   = npu_dmabuf_end_cpu_access,
	.mmap             = npu_dmabuf_mmap,
};

int npu_bo_export_dmabuf(struct npu_file *nf, u32 handle, u32 flags, int *fd_out)
{
	struct npu_dev *nd;
	struct npu_bo *bo;
	struct npu_dmabuf_export *exp;
	struct dma_buf *dmabuf;
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	u64 export_size;
	int err = 0;
	int fd;

	if (!nf || !nf->nd || !fd_out)
		return -EINVAL;
	*fd_out = -1;
	nd = nf->nd;

	if (flags != 0u)
		return -EINVAL;
	if (!npu_dev_can_dmabuf_export(nd, NULL))
		return -EOPNOTSUPP;
	if (handle == 0u)
		return -EINVAL;

	bo = npu_bo_lookup_get(nf, handle, &err);
	if (!bo)
		return err;

	/*
	 * Export ONLY validated contiguous non-imported CMA BOs with a working
	 * `get_sgtable` backend op; deterministically reject PCIe VRAM, no-map
	 * carveout, DMA_COHERENT, unverified, and already-imported BOs.
	 */
	if (!npu_dev_can_dmabuf_export(nd, bo) ||
	    npu_bo_is_imported(bo) ||
	    bo->backing_kind != NPU_MEM_KIND_CMA ||
	    !bo->is_dma_alloc ||
	    !bo->contiguous_verified ||
	    !bo->kvaddr ||
	    bo->dma_size == 0ULL ||
	    ((!bo->mem_ops || !bo->mem_ops->get_sgtable) &&
	     (!nd->mem_backend.ops || !nd->mem_backend.ops->get_sgtable))) {
		npu_bo_put(bo);
		return -EOPNOTSUPP;
	}

	export_size = bo->dma_size ? bo->dma_size : bo->alloc_size;
	if (export_size == 0ULL || export_size > (u64)(~(size_t)0)) {
		npu_bo_put(bo);
		return -EINVAL;
	}

	exp = kzalloc(sizeof(*exp), GFP_KERNEL);
	if (!exp) {
		npu_bo_put(bo);
		return -ENOMEM;
	}

	dma_resv_init(&exp->resv);
	/* Transfer the `npu_bo_lookup_get` kref to the exported dma-buf wrapper. */
	exp->bo = bo;

	exp_info.ops   = &npu_dmabuf_ops;
	exp_info.size  = (size_t)export_size;
	exp_info.flags = O_CLOEXEC | O_RDWR;
	exp_info.resv  = &exp->resv;
	exp_info.priv  = exp;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR_OR_NULL(dmabuf)) {
		int rc = dmabuf ? (int)PTR_ERR(dmabuf) : -ENOMEM;

		dma_resv_fini(&exp->resv);
		npu_bo_put(exp->bo);
		kfree(exp);
		return rc;
	}

	fd = dma_buf_fd(dmabuf, O_CLOEXEC | O_RDWR);
	if (fd < 0) {
		/* Drops the sole dma-buf ref -> invokes `npu_dmabuf_release()`. */
		dma_buf_put(dmabuf);
		return fd;
	}

	*fd_out = fd;
	return 0;
}

static int npu_dmabuf_validate_sg_contiguous(struct npu_dev *nd,
					     const struct sg_table *sgt,
					     u64 expected_size,
					     u64 *phys_addr_out,
					     u64 *dev_addr_out)
{
	u64 base_phys = 0ULL;
	u64 dma_off;
	u64 dev_addr;
	u64 dev_end;
	u64 phys_end;
	u8 addr_bits;
	int rc;

	if (!nd || !sgt || !sgt->sgl || sgt->orig_nents == 0u ||
	    sgt->nents == 0u || expected_size == 0ULL ||
	    !phys_addr_out || !dev_addr_out)
		return -EINVAL;

	/*
	 * Validate strict physical contiguity via `sg_phys()`:
	 * - total length matches `dmabuf->size` (no holes, overlaps, or truncation),
	 * - adjacent SG segments satisfy `sg_phys(prev) + prev->length == sg_phys(curr)`.
	 */
	rc = npu_sgtable_validate_phys_contiguous(sgt, expected_size, &base_phys);
	if (rc != 0) {
		if (rc == -EIO)
			return -EINVAL;
		if (rc == -EOVERFLOW)
			return -EOPNOTSUPP;
		return rc;
	}

	/* Base physical address must be at least 64 B and PAGE_SIZE aligned. */
	if (((base_phys & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
	    ((base_phys & ((u64)PAGE_SIZE - 1ULL)) != 0ULL))
		return -EINVAL;

	if (check_add_overflow(base_phys, expected_size - 1ULL, &phys_end))
		return -EOPNOTSUPP;

	dma_off = (nd->transport && nd->transport->get_dma_phys_offset) ?
		  nd->transport->get_dma_phys_offset(nd, 0u) :
		  nd->dma_phys_offset;
	if (base_phys < dma_off)
		return -EOPNOTSUPP;

	dev_addr = base_phys - dma_off;
	if ((dev_addr & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)
		return -EINVAL;

	if (check_add_overflow(dev_addr, expected_size - 1ULL, &dev_end))
		return -EOPNOTSUPP;

	addr_bits = nd->phys_addr_bits ? nd->phys_addr_bits : (u8)LITENPU_PHYS_ADDR_BITS;
	if (addr_bits == 0u || addr_bits > 64u)
		return -EINVAL;
	if (addr_bits < 64u) {
		u64 max_addr = DMA_BIT_MASK(addr_bits);

		if (dev_end > max_addr)
			return -EOPNOTSUPP;
	}

	*phys_addr_out = base_phys;
	*dev_addr_out  = dev_addr;
	return 0;
}

void npu_bo_release_dmabuf_safe(struct npu_dev *nd, struct npu_bo *bo)
{
	struct dma_buf *dmabuf = NULL;
	struct dma_buf_attachment *attach = NULL;
	struct sg_table *sgt = NULL;
	enum dma_data_direction dir = DMA_BIDIRECTIONAL;

	if (!bo)
		return;

	if (nd)
		mutex_lock(&nd->obj_lock);
	if (bo->is_dmabuf) {
		dmabuf            = bo->dmabuf;
		attach            = bo->dmabuf_attach;
		sgt               = bo->dmabuf_sgt;
		dir               = bo->dmabuf_dir;
		bo->dmabuf        = NULL;
		bo->dmabuf_attach = NULL;
		bo->dmabuf_sgt    = NULL;
		bo->is_dmabuf     = false;
	}
	if (nd)
		mutex_unlock(&nd->obj_lock);

	/* Strict reverse-order teardown outside `obj_lock`: unmap -> detach -> put. */
	if (attach && sgt)
		npu_dmabuf_unmap_attachment(attach, sgt, dir);
	if (dmabuf && attach)
		dma_buf_detach(dmabuf, attach);
	if (dmabuf)
		dma_buf_put(dmabuf);
}

int npu_bo_import_dmabuf(struct npu_file *nf, int dmabuf_fd, u32 flags,
			 u32 *handle_out)
{
	struct npu_dev *nd;
	struct npu_bo *bo;
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
	u64 size;
	u64 alloc_sz;
	u64 phys_addr = 0ULL;
	u64 dev_addr = 0ULL;
	int id;
	int rc;

	if (!nf || !nf->nd || !handle_out)
		return -EINVAL;
	*handle_out = 0u;
	nd = nf->nd;

	if (flags != 0u)
		return -EINVAL;
	/* PCIe discrete VRAM and unsupported backends deterministically return -EOPNOTSUPP. */
	if (!npu_dev_can_dmabuf_import(nd))
		return -EOPNOTSUPP;
	if (dmabuf_fd < 0)
		return -EINVAL;
	if (!nd->dev)
		return -ENODEV;

	dmabuf = dma_buf_get(dmabuf_fd);
	if (IS_ERR_OR_NULL(dmabuf))
		return dmabuf ? (int)PTR_ERR(dmabuf) : -EBADF;

	size = (u64)dmabuf->size;
	if (size == 0ULL) {
		rc = -EINVAL;
		goto err_put_dmabuf;
	}
	alloc_sz = ALIGN(size, (u64)LITENPU_ALIGN_BYTES);
	if (alloc_sz < size) {
		rc = -EINVAL;
		goto err_put_dmabuf;
	}

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo) {
		rc = -ENOMEM;
		goto err_put_dmabuf;
	}

	kref_init(&bo->refcount);
	bo->nd           = nd;
	bo->owner        = nf;
	bo->flags        = 0u;
	bo->space_hint   = 0u;
	bo->size         = size;
	bo->alloc_size   = alloc_sz;
	bo->align        = (u64)PAGE_SIZE;
	bo->kvaddr       = NULL;
	bo->is_dma_alloc = false;
	bo->mem_kind     = NPU_BO_MEM_KIND_IMPORTED_DMABUF;
	bo->backing_kind = NPU_MEM_KIND_IMPORTED_DMABUF;
	bo->sync_model   = npu_imported_bo_sync_model(nd);
	bo->mem_ops      = nd->mem_backend.ops;
	INIT_LIST_HEAD(&bo->file_node);

	mutex_lock(&nd->obj_lock);
	rc = npu_file_quota_charge_locked(nf, alloc_sz, true);
	if (rc != 0) {
		mutex_unlock(&nd->obj_lock);
		kfree(bo);
		goto err_put_dmabuf;
	}
	kref_get(&nf->refcount);
	mutex_unlock(&nd->obj_lock);

	attach = dma_buf_attach(dmabuf, nd->dev);
	if (IS_ERR_OR_NULL(attach)) {
		rc = attach ? (int)PTR_ERR(attach) : -ENOMEM;
		goto err_rollback_quota;
	}

	sgt = npu_dmabuf_map_attachment(attach, DMA_BIDIRECTIONAL);
	if (IS_ERR_OR_NULL(sgt)) {
		rc = sgt ? (int)PTR_ERR(sgt) : -ENOMEM;
		goto err_detach;
	}

	rc = npu_dmabuf_validate_sg_contiguous(nd, sgt, size,
					       &phys_addr, &dev_addr);
	if (rc != 0)
		goto err_unmap;

	bo->phys_addr           = phys_addr;
	bo->dev_addr            = dev_addr;
	bo->contiguous_verified = true;
	bo->is_dmabuf           = true;
	bo->dmabuf              = dmabuf;
	bo->dmabuf_attach       = attach;
	bo->dmabuf_sgt          = sgt;
	bo->dmabuf_dir          = DMA_BIDIRECTIONAL;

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

	*handle_out = bo->handle;
	return 0;

err_unmap:
	npu_dmabuf_unmap_attachment(attach, sgt, DMA_BIDIRECTIONAL);
err_detach:
	dma_buf_detach(dmabuf, attach);
err_rollback_quota:
	mutex_lock(&nd->obj_lock);
	npu_file_quota_uncharge_locked(nf, alloc_sz, true);
	mutex_unlock(&nd->obj_lock);
	npu_file_put(nf);
	kfree(bo);
err_put_dmabuf:
	dma_buf_put(dmabuf);
	return rc;
}

long npu_ioctl_bo_export_dmabuf(struct npu_file *nf, unsigned long arg)
{
	struct npu_ioc_bo_dmabuf ioc;
	int fd = -1;
	int rc;

	if (!nf || !nf->nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.reserved != 0u || ioc.flags != 0u)
		return -EINVAL;
	if (!npu_dev_can_dmabuf_export(nf->nd, NULL))
		return -EOPNOTSUPP;
	if (!access_ok((void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	rc = npu_bo_export_dmabuf(nf, ioc.handle, ioc.flags, &fd);
	if (rc != 0)
		return rc;

	ioc.dmabuf_fd = (s32)fd;
	ioc.reserved  = 0u;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;
	return 0;
}

long npu_ioctl_bo_import_dmabuf(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd;
	struct npu_ioc_bo_dmabuf ioc;
	u32 handle = 0u;
	int rc;

	if (!nf || !nf->nd)
		return -ENODEV;
	nd = nf->nd;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.reserved != 0u || ioc.flags != 0u)
		return -EINVAL;
	if (!npu_dev_can_dmabuf_import(nd))
		return -EOPNOTSUPP;

	rc = npu_bo_import_dmabuf(nf, (int)ioc.dmabuf_fd, ioc.flags, &handle);
	if (rc != 0)
		return rc;

	ioc.handle   = handle;
	ioc.reserved = 0u;
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		struct npu_bo *bo;

		mutex_lock(&nd->obj_lock);
		bo = idr_find(&nd->bo_idr, handle);
		if (bo && bo->owner == nf) {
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
