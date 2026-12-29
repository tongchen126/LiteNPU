// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Platform / OpenFirmware bus transport plugin supporting:
 *   - RISC-V Linux (`compatible = "litex,npu"`) with VexRiscv D-Cache flush
 *   - Zynq / ZynqMP PS-PL (`compatible = "litex,npu-axi"`) with `dma_sync_*` /
 *     `dma-coherent` support.
 */

#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/highmem.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/of_irq.h>
#include <linux/of_reserved_mem.h>
#include <linux/overflow.h>
#include <linux/platform_device.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/smp.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#include "npu_drv.h"

/*
 * Bounded per-window size for synchronous kernel-bounce BO_WRITE / BO_READ
 * transfers (1 MiB -> <= 257 pinned user pages on 4 KiB PAGE_SIZE).
 */
#define NPU_PLAT_BOUNCE_CHUNK_BYTES (1UL << 20)

#if defined(KSHIM_H) && !defined(KSHIM_HAS_PLAT_PFN_API)
/*
 * Legacy host-shim compatibility for pre-D1.4b-2 harnesses that compile
 * `npu_platform.c` against unmodified `KSHIM_H`. Real Linux kernel builds
 * never define `KSHIM_H`, and D1.4b-2+ tests define `KSHIM_HAS_PLAT_PFN_API`
 * with full mock implementations of `access_ok()`, `pfn_valid()`, and
 * `pfn_to_page()`.
 */
static inline bool npu_plat_access_ok(const void __user *addr, size_t size)
{
	return addr != NULL && size > 0;
}

static inline int npu_plat_pfn_valid(unsigned long pfn)
{
	(void)pfn;
	return 0;
}

static inline struct page *npu_plat_pfn_to_page(unsigned long pfn)
{
	(void)pfn;
	return NULL;
}
#else
static inline bool npu_plat_access_ok(const void __user *addr, size_t size)
{
	return access_ok(addr, size);
}

static inline int npu_plat_pfn_valid(unsigned long pfn)
{
	return pfn_valid(pfn);
}

static inline struct page *npu_plat_pfn_to_page(unsigned long pfn)
{
	return pfn_to_page(pfn);
}
#endif

#if defined(KSHIM_H) && !defined(KSHIM_HAS_USERPTR_VMA_API)
/*
 * Legacy host-shim weak fallbacks so pre-D1.9 tests compiling `npu_platform.c`
 * without `dma_sync_sg_for_*` definitions link cleanly. Real Linux kernel
 * builds never define `KSHIM_H`, and D1.9+ harnesses define
 * `KSHIM_HAS_USERPTR_VMA_API` with full SG sync implementations.
 */
__attribute__((weak)) void dma_sync_sg_for_device(struct device *dev,
						  struct scatterlist *sg,
						  int nents,
						  enum dma_data_direction dir)
{
	(void)dev;
	(void)sg;
	(void)nents;
	(void)dir;
}

__attribute__((weak)) void dma_sync_sg_for_cpu(struct device *dev,
					       struct scatterlist *sg,
					       int nents,
					       enum dma_data_direction dir)
{
	(void)dev;
	(void)sg;
	(void)nents;
	(void)dir;
}
#endif

#if defined(KSHIM_H) && !defined(KSHIM_HAS_CMA_DMA_API)
/*
 * Legacy host-shim weak fallbacks so pre-D2B.2b tests compiling `npu_platform.c`
 * against unmodified `KSHIM_H` compile and link cleanly. Real Linux kernel
 * builds never define `KSHIM_H`, and D2B.2b+ harnesses define
 * `KSHIM_HAS_CMA_DMA_API` with full implementations exercising all exported
 * reserved-memory and DMA-attrs APIs.
 */
static inline bool of_property_read_bool(const struct device_node *np,
					 const char *propname)
{
	return of_get_property(np, propname, NULL) != NULL;
}

__attribute__((weak)) int of_reserved_mem_device_init(struct device *dev)
{
	(void)dev;
	return -ENOSYS;
}

__attribute__((weak)) void of_reserved_mem_device_release(struct device *dev)
{
	(void)dev;
}

__attribute__((weak)) void *dma_alloc_attrs(struct device *dev, size_t size,
					    dma_addr_t *dma_handle, gfp_t flag,
					    unsigned long attrs)
{
	(void)attrs;
	return dma_alloc_coherent(dev, size, dma_handle, flag);
}

__attribute__((weak)) void dma_free_attrs(struct device *dev, size_t size,
					  void *cpu_addr, dma_addr_t dma_handle,
					  unsigned long attrs)
{
	(void)attrs;
	dma_free_coherent(dev, size, cpu_addr, dma_handle);
}

__attribute__((weak)) int dma_mmap_attrs(struct device *dev,
					 struct vm_area_struct *vma,
					 void *cpu_addr, dma_addr_t dma_addr,
					 size_t size, unsigned long attrs)
{
	(void)attrs;
	return dma_mmap_coherent(dev, vma, cpu_addr, dma_addr, size);
}

__attribute__((weak)) int dma_get_sgtable_attrs(struct device *dev,
						struct sg_table *sgt,
						void *cpu_addr,
						dma_addr_t dma_addr,
						size_t size,
						unsigned long attrs)
{
	(void)dev;
	(void)sgt;
	(void)cpu_addr;
	(void)dma_addr;
	(void)size;
	(void)attrs;
	return -EOPNOTSUPP;
}
#endif /* KSHIM_H && !KSHIM_HAS_CMA_DMA_API */

/* Register Accessors --------------------------------------------------------------------------- */

static u32 npu_plat_reg_read32(struct npu_dev *nd, u32 core_id, u32 offset)
{
	return readl(nd->cores[core_id].csr_base + offset);
}

static void npu_plat_reg_write32(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
	writel(val, nd->cores[core_id].csr_base + offset);
}

/* Memory Backend Operations (Carveout, CMA via Exported DMA-Attrs APIs, DMA-Coherent) ---------- */

static int npu_plat_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
				    u64 off, u64 len, u32 dir);
static int npu_plat_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				   u64 off, u64 len, u32 dir);

static int npu_plat_carveout_bo_alloc(struct npu_dev *nd, struct npu_bo *bo);
static void npu_plat_carveout_bo_free(struct npu_dev *nd, struct npu_bo *bo);
static int npu_plat_carveout_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
				     struct vm_area_struct *vma);
static void npu_plat_carveout_query_capacity(const struct npu_dev *nd,
					     u64 *total_out, u64 *free_out);

static int npu_plat_cma_bo_alloc(struct npu_dev *nd, struct npu_bo *bo);
static void npu_plat_cma_bo_free(struct npu_dev *nd, struct npu_bo *bo);
static int npu_plat_cma_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
				struct vm_area_struct *vma);
static void npu_plat_cma_query_capacity(const struct npu_dev *nd,
					u64 *total_out, u64 *free_out);
static int npu_plat_cma_get_sgtable(struct npu_dev *nd, struct npu_bo *bo,
				    struct sg_table *sgt);

static int npu_plat_dma_coherent_bo_alloc(struct npu_dev *nd, struct npu_bo *bo);
static void npu_plat_dma_coherent_bo_free(struct npu_dev *nd, struct npu_bo *bo);
static int npu_plat_dma_coherent_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
					 struct vm_area_struct *vma);
static void npu_plat_dma_coherent_query_capacity(const struct npu_dev *nd,
						 u64 *total_out, u64 *free_out);

static const struct npu_mem_backend_ops npu_plat_carveout_mem_ops = {
	.name            = "carveout",
	.alloc           = npu_plat_carveout_bo_alloc,
	.free            = npu_plat_carveout_bo_free,
	.mmap            = npu_plat_carveout_bo_mmap,
	.prep_for_device = npu_plat_prep_for_device,
	.finish_for_cpu  = npu_plat_finish_for_cpu,
	.query_capacity  = npu_plat_carveout_query_capacity,
};

static const struct npu_mem_backend_ops npu_plat_cma_mem_ops = {
	.name            = "cma",
	.alloc           = npu_plat_cma_bo_alloc,
	.free            = npu_plat_cma_bo_free,
	.mmap            = npu_plat_cma_bo_mmap,
	.prep_for_device = npu_plat_prep_for_device,
	.finish_for_cpu  = npu_plat_finish_for_cpu,
	.query_capacity  = npu_plat_cma_query_capacity,
	.get_sgtable     = npu_plat_cma_get_sgtable,
};

static const struct npu_mem_backend_ops npu_plat_dma_coherent_mem_ops = {
	.name            = "dma-coherent",
	.alloc           = npu_plat_dma_coherent_bo_alloc,
	.free            = npu_plat_dma_coherent_bo_free,
	.mmap            = npu_plat_dma_coherent_bo_mmap,
	.prep_for_device = npu_plat_prep_for_device,
	.finish_for_cpu  = npu_plat_finish_for_cpu,
	.query_capacity  = npu_plat_dma_coherent_query_capacity,
};

static void npu_plat_configure_mem_backend(struct npu_dev *nd,
					   enum npu_mem_kind kind)
{
	const struct npu_mem_backend_ops *ops = NULL;
	bool rmem_bound = nd->mem_backend.reserved_mem_bound;
	bool has_dma_ranges = nd->mem_backend.has_dt_dma_ranges;
	u64 cma_base = nd->mem_backend.cma_pool_base;
	u64 cma_size = nd->mem_backend.cma_pool_size;
	u64 cma_used = nd->mem_backend.cma_used_bytes;

	if (kind == NPU_MEM_KIND_CARVEOUT)
		ops = &npu_plat_carveout_mem_ops;
	else if (kind == NPU_MEM_KIND_CMA)
		ops = &npu_plat_cma_mem_ops;
	else if (kind == NPU_MEM_KIND_DMA_COHERENT)
		ops = &npu_plat_dma_coherent_mem_ops;

	npu_mem_backend_init_kind(nd, kind, nd->dma_coherent,
				  nd->mem_is_device_local != 0u, ops);
	nd->mem_backend.reserved_mem_bound = rmem_bound;
	nd->mem_backend.has_dt_dma_ranges  = has_dma_ranges;
	nd->mem_backend.cma_pool_base      = cma_base;
	nd->mem_backend.cma_pool_size      = cma_size;
	nd->mem_backend.cma_used_bytes     = cma_used;
}

static int npu_plat_carveout_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	u64 req_align = bo->pool_off ? bo->pool_off : LITENPU_ALIGN_BYTES;
	int rc;

	rc = npu_pool_alloc_region(nd, bo->alloc_size, req_align,
				   &bo->pool_off, &bo->phys_addr,
				   &bo->dev_addr, &bo->kvaddr);
	if (rc)
		return rc;
	bo->is_dma_alloc = false;
	bo->backing_kind = NPU_MEM_KIND_CARVEOUT;
	bo->sync_model   = npu_dev_sync_model(nd);
	bo->mem_ops      = &npu_plat_carveout_mem_ops;
	return 0;
}

static void npu_plat_carveout_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	if (npu_bo_is_imported(bo)) {
		npu_bo_unpin_userptr_safe(nd, bo);
		return;
	}
	npu_pool_free_region(nd, bo->pool_off);
}

static int npu_plat_carveout_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
				     struct vm_area_struct *vma)
{
	unsigned long map_len = vma->vm_end - vma->vm_start;

	(void)nd;
	if (npu_bo_is_imported(bo))
		return -EINVAL;

	/*
	 * On RV32 Sv32 (_PAGE_MTMASK == 0), pgprot_noncached() is a no-op; keep
	 * standard cached mapping and perform explicit D-Cache flushes on
	 * SUBMIT/WAIT/BO_SYNC boundaries.
	 */
	return remap_pfn_range(vma, vma->vm_start,
			       (unsigned long)(bo->phys_addr >> PAGE_SHIFT),
			       map_len, vma->vm_page_prot);
}

static void npu_plat_carveout_query_capacity(const struct npu_dev *nd,
					     u64 *total_out, u64 *free_out)
{
	npu_mem_pool_query_capacity(nd, total_out, free_out);
}

/*
 * Enforce strict parity between CMA VMA cacheability (`dma_attrs`) and backend
 * `sync_model` so non-coherent RV32 cannot suffer cache-aliasing corruption.
 */
static int npu_plat_cma_check_vma_sync_parity(const struct npu_dev *nd,
					      const struct npu_bo *bo)
{
	enum npu_sync_model eff_model;
	bool dev_coherent;

	if (!nd || !bo)
		return -EINVAL;
	if (npu_dev_is_device_local(nd))
		return -EINVAL;
	if (bo->backing_kind != NPU_MEM_KIND_CMA)
		return -EINVAL;
	if (nd->mem_backend.configured &&
	    bo->dma_attrs != nd->mem_backend.dma_attrs)
		return -EINVAL;

	eff_model    = npu_bo_effective_sync_model(nd, bo);
	dev_coherent = nd->dma_coherent && !npu_dev_is_device_local(nd);

	if (dev_coherent) {
		if (eff_model != NPU_SYNC_MODEL_COHERENT)
			return -EINVAL;
		if ((bo->dma_attrs & DMA_ATTR_WRITE_COMBINE) != 0UL)
			return -EINVAL;
		return 0;
	}

#ifdef NPU_USE_VEXRISCV_FLUSH
	/* Non-coherent RV32 VexRiscv VMA is cacheable -> WHOLE_CACHE mandatory. */
	if (eff_model != NPU_SYNC_MODEL_WHOLE_CACHE)
		return -EINVAL;
	if ((bo->dma_attrs & DMA_ATTR_WRITE_COMBINE) != 0UL)
		return -EINVAL;
	return 0;
#else
	/* Non-coherent DMA-API WC/uncached VMA -> UNCACHED sync model mandatory. */
	if (eff_model != NPU_SYNC_MODEL_UNCACHED)
		return -EINVAL;
	return 0;
#endif
}

static int npu_plat_cma_get_sgtable(struct npu_dev *nd, struct npu_bo *bo,
				    struct sg_table *sgt)
{
	u64 base_phys = 0ULL;
	int rc;

	if (!nd || !nd->dev || !bo || !sgt)
		return -EINVAL;
	if (npu_bo_is_imported(bo) || !bo->is_dma_alloc ||
	    bo->backing_kind != NPU_MEM_KIND_CMA ||
	    !bo->kvaddr || bo->dma_size == 0ULL)
		return -EINVAL;
	if (bo->dma_size > (u64)(~(size_t)0))
		return -EINVAL;

	memset(sgt, 0, sizeof(*sgt));
	rc = dma_get_sgtable_attrs(nd->dev, sgt, bo->kvaddr, bo->dma_handle,
				   (size_t)bo->dma_size, bo->dma_attrs);
	if (rc != 0)
		return rc;

	rc = npu_sgtable_validate_phys_contiguous(sgt, bo->dma_size, &base_phys);
	if (rc != 0) {
		sg_free_table(sgt);
		return rc;
	}
	if (((base_phys & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
	    ((base_phys & ((u64)PAGE_SIZE - 1ULL)) != 0ULL)) {
		sg_free_table(sgt);
		return -EINVAL;
	}
	return 0;
}

static int npu_plat_cma_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	struct sg_table sgt;
	void *kvaddr;
	dma_addr_t dma_handle = 0;
	unsigned long dma_attrs;
	u64 req_align;
	u64 dma_alloc_sz;
	u64 dev_addr;
	u64 phys_addr;
	u64 dev_end;
	u64 phys_end;
	u64 sg_base_phys = 0ULL;
	u64 sg_phys_end;
	u8 addr_bits;
	int rc;

	if (!nd || !nd->dev || !bo || bo->alloc_size == 0ULL)
		return -EINVAL;
	if (npu_dev_is_device_local(nd))
		return -EOPNOTSUPP;

	req_align = bo->align ? bo->align :
		    (bo->pool_off ? bo->pool_off : (u64)LITENPU_ALIGN_BYTES);
	if (req_align < (u64)LITENPU_ALIGN_BYTES ||
	    (req_align & (req_align - 1ULL)) != 0ULL)
		return -EINVAL;

	dma_alloc_sz = PAGE_ALIGN(bo->alloc_size);
	if (dma_alloc_sz < bo->alloc_size || dma_alloc_sz > (u64)(~(size_t)0))
		return -EINVAL;
	if (nd->mem_backend.cma_pool_size > 0ULL &&
	    dma_alloc_sz > nd->mem_backend.cma_pool_size)
		return -ENOMEM;

	addr_bits = nd->phys_addr_bits ? nd->phys_addr_bits : (u8)LITENPU_PHYS_ADDR_BITS;
	if (addr_bits == 0u || addr_bits > 64u)
		return -EINVAL;

	dma_attrs = nd->mem_backend.dma_attrs;
	kvaddr = dma_alloc_attrs(nd->dev, (size_t)dma_alloc_sz,
				 &dma_handle, GFP_KERNEL, dma_attrs);
	if (!kvaddr)
		return -ENOMEM;

	if (nd->mem_backend.has_dt_dma_ranges) {
		dev_addr = (u64)dma_handle;
		if (check_add_overflow(dev_addr, nd->dma_phys_offset, &phys_addr)) {
			rc = -EOVERFLOW;
			goto err_free;
		}
	} else if (nd->dma_phys_offset == 0ULL) {
		dev_addr  = (u64)dma_handle;
		phys_addr = dev_addr;
	} else {
		if ((u64)dma_handle < nd->dma_phys_offset) {
			rc = -EOVERFLOW;
			goto err_free;
		}
		phys_addr = (u64)dma_handle;
		dev_addr  = phys_addr - nd->dma_phys_offset;
	}

	if (((dev_addr & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
	    ((dev_addr & ((u64)PAGE_SIZE - 1ULL)) != 0ULL) ||
	    ((phys_addr & ((u64)PAGE_SIZE - 1ULL)) != 0ULL) ||
	    ((dev_addr & (req_align - 1ULL)) != 0ULL)) {
		rc = -EINVAL;
		goto err_free;
	}

	if (check_add_overflow(dev_addr, dma_alloc_sz - 1ULL, &dev_end) ||
	    check_add_overflow(phys_addr, dma_alloc_sz - 1ULL, &phys_end)) {
		rc = -EOVERFLOW;
		goto err_free;
	}
	if (addr_bits < 64u && dev_end > DMA_BIT_MASK(addr_bits)) {
		rc = -EOVERFLOW;
		goto err_free;
	}

	/*
	 * Validate true physical contiguity via exported `dma_get_sgtable_attrs()`
	 * (catches IOMMU discontiguous stitch and proves SG export readiness for D2B.4b).
	 */
	memset(&sgt, 0, sizeof(sgt));
	rc = dma_get_sgtable_attrs(nd->dev, &sgt, kvaddr, dma_handle,
				   (size_t)dma_alloc_sz, dma_attrs);
	if (rc != 0)
		goto err_free;
	rc = npu_sgtable_validate_phys_contiguous(&sgt, dma_alloc_sz, &sg_base_phys);
	sg_free_table(&sgt);
	if (rc != 0)
		goto err_free;

	if (((sg_base_phys & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL) ||
	    ((sg_base_phys & ((u64)PAGE_SIZE - 1ULL)) != 0ULL)) {
		rc = -EINVAL;
		goto err_free;
	}
	if (check_add_overflow(sg_base_phys, dma_alloc_sz - 1ULL, &sg_phys_end)) {
		rc = -EOVERFLOW;
		goto err_free;
	}

	bo->kvaddr              = kvaddr;
	bo->dma_handle          = dma_handle;
	bo->dma_size            = dma_alloc_sz;
	bo->dma_attrs           = dma_attrs;
	bo->dev_addr            = dev_addr;
	bo->phys_addr           = sg_base_phys;
	bo->pool_off            = 0ULL;
	bo->is_dma_alloc        = true;
	bo->contiguous_verified = true;
	bo->backing_kind        = NPU_MEM_KIND_CMA;
	bo->sync_model          = npu_dev_sync_model(nd);
	bo->mem_ops             = &npu_plat_cma_mem_ops;

	rc = npu_plat_cma_check_vma_sync_parity(nd, bo);
	if (rc != 0)
		goto err_free;

	/* Mandatory 1 MiB chunked zeroing + device visibility sync before user/submit access. */
	rc = npu_mem_zero_and_sync_bo(nd, bo);
	if (rc != 0)
		goto err_free;

	mutex_lock(&nd->pool_lock);
	nd->mem_backend.cma_used_bytes += dma_alloc_sz;
	mutex_unlock(&nd->pool_lock);
	return 0;

err_free:
	dma_free_attrs(nd->dev, (size_t)dma_alloc_sz, kvaddr, dma_handle, dma_attrs);
	bo->kvaddr              = NULL;
	bo->dma_handle          = 0;
	bo->dma_size            = 0ULL;
	bo->dma_attrs           = 0UL;
	bo->dev_addr            = 0ULL;
	bo->phys_addr           = 0ULL;
	bo->is_dma_alloc        = false;
	bo->contiguous_verified = false;
	return rc;
}

static void npu_plat_cma_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	u64 sz;

	if (npu_bo_is_imported(bo)) {
		npu_bo_unpin_userptr_safe(nd, bo);
		return;
	}
	if (bo->is_dma_alloc && bo->kvaddr) {
		sz = bo->dma_size ? bo->dma_size : bo->alloc_size;
		dma_free_attrs(nd->dev, (size_t)sz, bo->kvaddr,
			       bo->dma_handle, bo->dma_attrs);
		bo->kvaddr              = NULL;
		bo->dma_handle          = 0;
		bo->is_dma_alloc        = false;
		bo->contiguous_verified = false;
		mutex_lock(&nd->pool_lock);
		if (nd->mem_backend.cma_used_bytes >= sz)
			nd->mem_backend.cma_used_bytes -= sz;
		else
			nd->mem_backend.cma_used_bytes = 0ULL;
		mutex_unlock(&nd->pool_lock);
		bo->dma_size  = 0ULL;
		bo->dma_attrs = 0UL;
	}
}

static int npu_plat_cma_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
				struct vm_area_struct *vma)
{
	unsigned long map_len = vma->vm_end - vma->vm_start;
	unsigned long saved_pgoff;
	int rc;

	if (!nd || !nd->dev || !bo || !vma)
		return -EINVAL;
	if (npu_bo_is_imported(bo) || !bo->is_dma_alloc || !bo->kvaddr)
		return -EINVAL;
	if (map_len == 0UL || (u64)map_len > bo->alloc_size ||
	    (bo->dma_size > 0ULL && (u64)map_len > bo->dma_size))
		return -EINVAL;

	rc = npu_plat_cma_check_vma_sync_parity(nd, bo);
	if (rc != 0)
		return rc;

	/*
	 * `npu_bo_mmap()` encodes the BO handle in `vm_pgoff`; `dma_mmap_attrs()` treats
	 * it as a page offset into the allocation and fails with -ENXIO for handle > 0.
	 */
	saved_pgoff = vma->vm_pgoff;
	vma->vm_pgoff = 0;
	rc = dma_mmap_attrs(nd->dev, vma, bo->kvaddr, bo->dma_handle,
			    map_len, bo->dma_attrs);
	vma->vm_pgoff = saved_pgoff;
	return rc;
}

static void npu_plat_cma_query_capacity(const struct npu_dev *nd,
					u64 *total_out, u64 *free_out)
{
	u64 total = nd ? nd->mem_backend.cma_pool_size : 0ULL;
	u64 used  = nd ? READ_ONCE(nd->mem_backend.cma_used_bytes) : 0ULL;

	if (total_out)
		*total_out = total;
	if (free_out)
		*free_out = (total > used) ? (total - used) : 0ULL;
}

static int npu_plat_dma_coherent_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	u64 dev_end;
	u64 phys_addr;
	u64 phys_end;
	u8 addr_bits;
	int rc;

	if (!nd || !nd->dev || !bo || bo->alloc_size == 0ULL ||
	    bo->alloc_size > (u64)(~(size_t)0))
		return -EINVAL;

	bo->kvaddr = dma_alloc_coherent(nd->dev, (size_t)bo->alloc_size,
					&bo->dma_handle, GFP_KERNEL);
	if (!bo->kvaddr)
		return -ENOMEM;

	bo->dev_addr = (u64)bo->dma_handle;
	if (check_add_overflow(bo->dev_addr, nd->dma_phys_offset, &phys_addr) ||
	    check_add_overflow(bo->dev_addr, bo->alloc_size - 1ULL, &dev_end) ||
	    check_add_overflow(phys_addr, bo->alloc_size - 1ULL, &phys_end)) {
		rc = -EOVERFLOW;
		goto err_free;
	}
	addr_bits = nd->phys_addr_bits ? nd->phys_addr_bits : (u8)LITENPU_PHYS_ADDR_BITS;
	if (addr_bits > 0u && addr_bits < 64u && dev_end > DMA_BIT_MASK(addr_bits)) {
		rc = -EOVERFLOW;
		goto err_free;
	}

	bo->phys_addr    = phys_addr;
	bo->dma_size     = bo->alloc_size;
	bo->dma_attrs    = 0UL;
	bo->is_dma_alloc = true;
	bo->backing_kind = NPU_MEM_KIND_DMA_COHERENT;
	bo->sync_model   = npu_dev_sync_model(nd);
	bo->mem_ops      = &npu_plat_dma_coherent_mem_ops;

	rc = npu_mem_zero_and_sync_bo(nd, bo);
	if (rc != 0)
		goto err_free;
	return 0;

err_free:
	dma_free_coherent(nd->dev, (size_t)bo->alloc_size,
			  bo->kvaddr, bo->dma_handle);
	bo->kvaddr       = NULL;
	bo->dma_handle   = 0;
	bo->dma_size     = 0ULL;
	bo->is_dma_alloc = false;
	return rc;
}

static void npu_plat_dma_coherent_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	if (npu_bo_is_imported(bo)) {
		npu_bo_unpin_userptr_safe(nd, bo);
		return;
	}
	if (bo->is_dma_alloc && bo->kvaddr) {
		dma_free_coherent(nd->dev, (size_t)bo->alloc_size,
				  bo->kvaddr, bo->dma_handle);
		bo->kvaddr = NULL;
	}
}

static int npu_plat_dma_coherent_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
					 struct vm_area_struct *vma)
{
	unsigned long map_len = vma->vm_end - vma->vm_start;
	unsigned long saved_pgoff;
	int rc;

	if (npu_bo_is_imported(bo))
		return -EINVAL;

	/*
	 * `npu_bo_mmap()` encodes the BO handle in `vm_pgoff`; `dma_mmap_coherent()` treats
	 * it as a page offset into the allocation and fails with -ENXIO for handle > 0.
	 */
	saved_pgoff = vma->vm_pgoff;
	vma->vm_pgoff = 0;
	rc = dma_mmap_coherent(nd->dev, vma, bo->kvaddr,
			       bo->dma_handle, map_len);
	vma->vm_pgoff = saved_pgoff;
	return rc;
}

static void npu_plat_dma_coherent_query_capacity(const struct npu_dev *nd,
						 u64 *total_out, u64 *free_out)
{
	npu_mem_unmanaged_query_capacity(nd, total_out, free_out);
}

static int npu_plat_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	if (nd->mem_backend.configured && nd->mem_backend.ops &&
	    nd->mem_backend.ops->alloc)
		return nd->mem_backend.ops->alloc(nd, bo);
	if (nd->mem_backend.configured &&
	    nd->mem_backend.kind == NPU_MEM_KIND_CMA)
		return npu_plat_cma_bo_alloc(nd, bo);
	if (npu_dev_uses_pool_allocator(nd))
		return npu_plat_carveout_bo_alloc(nd, bo);
	return npu_plat_dma_coherent_bo_alloc(nd, bo);
}

static void npu_plat_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	if (npu_bo_is_imported(bo)) {
		npu_bo_unpin_userptr_safe(nd, bo);
		return;
	}
	if (bo->mem_ops && bo->mem_ops->free) {
		bo->mem_ops->free(nd, bo);
		return;
	}
	if (nd->mem_backend.configured && nd->mem_backend.ops &&
	    nd->mem_backend.ops->free) {
		nd->mem_backend.ops->free(nd, bo);
		return;
	}
	if (bo->backing_kind == NPU_MEM_KIND_CMA ||
	    (nd->mem_backend.configured &&
	     nd->mem_backend.kind == NPU_MEM_KIND_CMA)) {
		npu_plat_cma_bo_free(nd, bo);
		return;
	}
	if (npu_dev_uses_pool_allocator(nd)) {
		npu_plat_carveout_bo_free(nd, bo);
		return;
	}
	npu_plat_dma_coherent_bo_free(nd, bo);
}

static int npu_plat_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
			    struct vm_area_struct *vma)
{
	if (npu_bo_is_imported(bo))
		return -EINVAL;
	if (bo->mem_ops && bo->mem_ops->mmap)
		return bo->mem_ops->mmap(nd, bo, vma);
	if (nd->mem_backend.configured && nd->mem_backend.ops &&
	    nd->mem_backend.ops->mmap)
		return nd->mem_backend.ops->mmap(nd, bo, vma);
	if (bo->backing_kind == NPU_MEM_KIND_CMA ||
	    (nd->mem_backend.configured &&
	     nd->mem_backend.kind == NPU_MEM_KIND_CMA))
		return npu_plat_cma_bo_mmap(nd, bo, vma);
	if (npu_dev_uses_pool_allocator(nd))
		return npu_plat_carveout_bo_mmap(nd, bo, vma);
	return npu_plat_dma_coherent_bo_mmap(nd, bo, vma);
}

/* Cache Coherency Synchronization ---------------------------------------------------------------- */

/*
 * The VexRiscv custom D-Cache flush opcode (`.word 0x0000500f`, MISC-MEM funct3=5) is reserved
 * on every other RISC-V core and traps there. Only use it on non-coherent RISC-V kernels that
 * do not provide the standard Zicbom/T-Head non-coherent DMA ops (`CONFIG_RISCV_DMA_NONCOHERENT`)
 * and whose DT does not declare the device `dma-coherent`. (`NPU_USE_VEXRISCV_FLUSH` is defined
 * in `npu_drv.h`.)
 */
#ifdef NPU_USE_VEXRISCV_FLUSH
#if defined(KSHIM_H) && defined(KSHIM_HOOK_VEXRISCV_FLUSH)
static void npu_riscv_dcache_flush(void)
{
	kshim_vexriscv_dcache_flush();
}
#else
static void npu_vexriscv_dcache_flush_cpu(void *info)
{
	(void)info;
	__asm__ __volatile__(".word 0x0000500f\n\tfence iorw, iorw" ::: "memory");
}

static void npu_riscv_dcache_flush(void)
{
#ifdef CONFIG_SMP
	on_each_cpu(npu_vexriscv_dcache_flush_cpu, NULL, 1);
#else
	npu_vexriscv_dcache_flush_cpu(NULL);
#endif
}
#endif
#endif

static int npu_plat_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
				    u64 off, u64 len, u32 dir)
{
	enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

	(void)dir;
	if (model == NPU_SYNC_MODEL_UNCACHED) {
		dma_wmb();
		return 0;
	}
	if (!npu_sync_model_needs_maintenance(model))
		return 0;

#ifdef NPU_USE_VEXRISCV_FLUSH
	if (model == NPU_SYNC_MODEL_WHOLE_CACHE) {
		(void)off;
		(void)len;
		npu_riscv_dcache_flush();
		return 0;
	}
#endif
	if (bo && npu_bo_is_imported(bo)) {
		if (len > 0ULL && bo->is_userptr &&
		    bo->userptr_pin.dma_mapped && bo->userptr_pin.dev) {
			dma_sync_sgtable_for_device(bo->userptr_pin.dev,
						    &bo->userptr_pin.sgt,
						    DMA_TO_DEVICE);
		}
		return 0;
	}
	/* `dma_alloc_attrs()`/`dma_alloc_coherent()` buffers must not get streaming syncs. */
	if (bo && len > 0ULL && !bo->is_dma_alloc &&
	    bo->backing_kind != NPU_MEM_KIND_DMA_COHERENT &&
	    bo->backing_kind != NPU_MEM_KIND_CMA) {
		dma_addr_t daddr = (dma_addr_t)(bo->dev_addr + off);

		dma_sync_single_for_device(nd->dev, daddr, (size_t)len, DMA_TO_DEVICE);
	}
	return 0;
}

static int npu_plat_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				   u64 off, u64 len, u32 dir)
{
	enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

	(void)dir;
	if (model == NPU_SYNC_MODEL_UNCACHED) {
		dma_rmb();
		return 0;
	}
	if (!npu_sync_model_needs_maintenance(model))
		return 0;

#ifdef NPU_USE_VEXRISCV_FLUSH
	if (model == NPU_SYNC_MODEL_WHOLE_CACHE) {
		(void)off;
		(void)len;
		npu_riscv_dcache_flush();
		return 0;
	}
#endif
	if (bo && npu_bo_is_imported(bo)) {
		if (len > 0ULL && bo->is_userptr &&
		    bo->userptr_pin.dma_mapped && bo->userptr_pin.dev) {
			enum dma_data_direction sync_dir =
				(bo->userptr_pin.dma_dir == DMA_TO_DEVICE) ?
				DMA_TO_DEVICE : DMA_FROM_DEVICE;

			dma_sync_sgtable_for_cpu(bo->userptr_pin.dev,
						 &bo->userptr_pin.sgt,
						 sync_dir);
		}
		return 0;
	}
	if (bo && len > 0ULL && !bo->is_dma_alloc &&
	    bo->backing_kind != NPU_MEM_KIND_DMA_COHERENT &&
	    bo->backing_kind != NPU_MEM_KIND_CMA) {
		dma_addr_t daddr = (dma_addr_t)(bo->dev_addr + off);

		dma_sync_single_for_cpu(nd->dev, daddr, (size_t)len, DMA_FROM_DEVICE);
	}
	return 0;
}

/*
 * Synchronous Kernel-Bounce BO_WRITE / BO_READ Transfers ---------------------------------------
 *
 * NOTE (ADR-0017 §4): Platform BO_WRITE / BO_READ is an explicit synchronous
 * kernel-bounce copy (NOT zero-copy). It serves both HOST_VISIBLE and
 * DEVICE_ONLY platform BOs:
 *   - When `bo->kvaddr` is present, HOST_VISIBLE BOs reuse the core
 *     `npu_bo_host_{write_from_user,read_to_user}()` helpers and DEVICE_ONLY
 *     BOs copy in bounded `NPU_PLAT_BOUNCE_CHUNK_BYTES` chunks via
 *     `copy_from_user()` / `copy_to_user()`.
 *   - When a platform DEVICE_ONLY BO has physical backing pages without a
 *     permanent `kvaddr`, transfer bounces page-by-page via bounded
 *     `npu_user_pages_pin()` + `kmap_local_page()` + `npu_user_pages_copy_*()`.
 *   - Non-coherent cache maintenance is strictly enforced: `prep_for_device`
 *     (TO_DEV) after writes and `finish_for_cpu` (FROM_DEV) before reads,
 *     governed by the explicit `npu_mem_backend` / `npu_sync_model`.
 */

static int npu_plat_sync_for_device(struct npu_dev *nd, struct npu_bo *bo,
				    u64 bo_offset, u64 size)
{
	enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

	if (model == NPU_SYNC_MODEL_UNCACHED) {
		dma_wmb();
		return 0;
	}
	if (npu_sync_model_needs_maintenance(model)) {
		if (nd->transport && nd->transport->prep_for_device) {
			return nd->transport->prep_for_device(
				nd, bo, bo_offset, size, LITENPU_SYNC_TO_DEV);
		}
		return npu_plat_prep_for_device(nd, bo, bo_offset, size,
						LITENPU_SYNC_TO_DEV);
	}
	return 0;
}

static int npu_plat_sync_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				 u64 bo_offset, u64 size)
{
	enum npu_sync_model model = npu_bo_effective_sync_model(nd, bo);

	if (model == NPU_SYNC_MODEL_UNCACHED) {
		dma_rmb();
		return 0;
	}
	if (npu_sync_model_needs_maintenance(model)) {
		if (nd->transport && nd->transport->finish_for_cpu) {
			return nd->transport->finish_for_cpu(
				nd, bo, bo_offset, size, LITENPU_SYNC_FROM_DEV);
		}
		return npu_plat_finish_for_cpu(nd, bo, bo_offset, size,
					       LITENPU_SYNC_FROM_DEV);
	}
	return 0;
}

static int npu_plat_bo_rw_validate(const struct npu_dev *nd,
				   const struct npu_bo *bo,
				   u64 bo_offset, const void __user *user_ptr,
				   u64 size)
{
	u32 access;
	u64 end;
	unsigned long u_base;
	unsigned long u_end;

	if (!nd || !bo || !user_ptr || size == 0ULL)
		return -EINVAL;

	if (bo->mem_kind != NPU_BO_MEM_KIND_HOST_VISIBLE &&
	    bo->mem_kind != NPU_BO_MEM_KIND_DEVICE_ONLY)
		return -EOPNOTSUPP;

	access = bo->flags & NPU_BO_FLAG_ACCESS_MASK;
	if (access != NPU_BO_FLAG_HOST_RW && access != NPU_BO_FLAG_DEVICE_ONLY)
		return -EINVAL;
	if (bo->mem_kind == NPU_BO_MEM_KIND_HOST_VISIBLE &&
	    access != NPU_BO_FLAG_HOST_RW)
		return -EINVAL;
	if (bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
	    access != NPU_BO_FLAG_DEVICE_ONLY)
		return -EINVAL;

	if (check_add_overflow(bo_offset, size, &end))
		return -EINVAL;
	if (end > bo->size || end > bo->alloc_size)
		return -EINVAL;
	if (bo_offset > (u64)(~(size_t)0) || size > (u64)(~(size_t)0) ||
	    end > (u64)(~(size_t)0))
		return -EINVAL;

	u_base = (unsigned long)(__force uintptr_t)user_ptr;
	if (check_add_overflow(u_base, (unsigned long)size, &u_end))
		return -EINVAL;

	if (!bo->kvaddr) {
		u64 phys_start;
		u64 phys_end;
		u64 first_pfn64;
		u64 last_pfn64;
		unsigned long pfn;
		unsigned long last_pfn;

		/*
		 * Only DEVICE_ONLY BOs may bounce through physical backing pages
		 * when no permanent kvaddr exists.
		 */
		if (bo->mem_kind != NPU_BO_MEM_KIND_DEVICE_ONLY ||
		    bo->phys_addr == 0ULL)
			return -EOPNOTSUPP;
		if (check_add_overflow(bo->phys_addr, bo_offset, &phys_start) ||
		    check_add_overflow(phys_start, size, &phys_end))
			return -EINVAL;
		first_pfn64 = phys_start >> PAGE_SHIFT;
		last_pfn64  = (phys_end - 1ULL) >> PAGE_SHIFT;
		if (last_pfn64 > (u64)ULONG_MAX)
			return -EINVAL;

		/*
		 * Pre-validate all backing PFNs before copying any bytes so
		 * invalid/unbacked physical ranges never cause partial corruption.
		 */
		last_pfn = (unsigned long)last_pfn64;
		for (pfn = (unsigned long)first_pfn64; ; ++pfn) {
			if (!npu_plat_pfn_valid(pfn))
				return -EOPNOTSUPP;
			if (pfn == last_pfn)
				break;
		}
	}

	if (!npu_plat_access_ok(user_ptr, (size_t)size))
		return -EFAULT;

	return 0;
}

static int npu_plat_bo_write_kvaddr(struct npu_dev *nd, struct npu_bo *bo,
				    u64 bo_offset, const void __user *user_ptr,
				    u64 size)
{
	size_t off = (size_t)bo_offset;
	size_t total = (size_t)size;
	size_t copied = 0;

	while (copied < total) {
		size_t chunk = min_t(size_t, total - copied,
				     (size_t)NPU_PLAT_BOUNCE_CHUNK_BYTES);

		if (copy_from_user((u8 *)bo->kvaddr + off + copied,
				   (const u8 __user *)user_ptr + copied,
				   chunk))
			return -EFAULT;
		copied += chunk;
		if (copied < total)
			cond_resched();
	}

	return npu_plat_sync_for_device(nd, bo, bo_offset, size);
}

static int npu_plat_bo_read_kvaddr(struct npu_dev *nd, struct npu_bo *bo,
				   u64 bo_offset, void __user *user_ptr,
				   u64 size)
{
	size_t off = (size_t)bo_offset;
	size_t total = (size_t)size;
	size_t copied = 0;
	int rc;

	rc = npu_plat_sync_for_cpu(nd, bo, bo_offset, size);
	if (rc != 0)
		return rc;

	while (copied < total) {
		size_t chunk = min_t(size_t, total - copied,
				     (size_t)NPU_PLAT_BOUNCE_CHUNK_BYTES);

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

/*
 * Bounded synchronous kernel-bounce path for platform DEVICE_ONLY BOs whose
 * backing pages do not have a permanent `kvaddr`. Pins user pages in bounded
 * `NPU_PLAT_BOUNCE_CHUNK_BYTES` windows via `npu_user_pages_pin()` and maps
 * one BO backing page at a time via `kmap_local_page()` (strict LIFO nesting
 * depth <= 2 with `npu_user_pages_copy_*()`).
 */
static int npu_plat_bo_rw_pages(struct npu_dev *nd, struct npu_bo *bo,
				u64 bo_offset, unsigned long user_addr,
				u64 size, bool is_write)
{
	size_t total = (size_t)size;
	size_t done = 0;
	bool cpu_synced = false;
	int rc = 0;

	while (done < total) {
		struct npu_pinned_user_buf pbuf;
		size_t win_len = min_t(size_t, total - done,
				       (size_t)NPU_PLAT_BOUNCE_CHUNK_BYTES);
		size_t win_copied = 0;
		unsigned long u_cur = user_addr + (unsigned long)done;

		rc = npu_user_pages_pin(NULL, u_cur, (u64)win_len,
					!is_write, false, &pbuf);
		if (rc != 0)
			return rc;

		if (!is_write && !cpu_synced) {
			rc = npu_plat_sync_for_cpu(nd, bo, bo_offset, size);
			if (rc != 0) {
				npu_user_pages_unpin(&pbuf, false);
				return rc;
			}
			cpu_synced = true;
		}

		while (win_copied < win_len) {
			u64 phys_pos = bo->phys_addr + bo_offset +
				       (u64)done + (u64)win_copied;
			unsigned long pfn = (unsigned long)(phys_pos >> PAGE_SHIFT);
			unsigned int pg_off = (unsigned int)(phys_pos &
							     ((u64)PAGE_SIZE - 1ULL));
			size_t chunk = min_t(size_t, win_len - win_copied,
					     (size_t)PAGE_SIZE - (size_t)pg_off);
			struct page *bo_pg = npu_plat_pfn_to_page(pfn);
			u8 *bo_kaddr;

			if (!bo_pg) {
				rc = -EFAULT;
				break;
			}
			bo_kaddr = (u8 *)kmap_local_page(bo_pg);
			if (!bo_kaddr) {
				rc = -EFAULT;
				break;
			}

			if (is_write) {
				rc = npu_user_pages_copy_from_pinned(
					&pbuf, (u64)win_copied,
					bo_kaddr + pg_off, chunk);
				if (rc == 0)
					flush_dcache_page(bo_pg);
			} else {
				rc = npu_user_pages_copy_to_pinned(
					&pbuf, (u64)win_copied,
					bo_kaddr + pg_off, chunk);
			}
			kunmap_local(bo_kaddr);
			if (rc != 0)
				break;
			win_copied += chunk;
		}

		npu_user_pages_unpin(&pbuf, !is_write && win_copied > 0);
		if (rc != 0)
			return rc;

		done += win_len;
		if (done < total)
			cond_resched();
	}

	if (is_write)
		return npu_plat_sync_for_device(nd, bo, bo_offset, size);
	return 0;
}

static int npu_plat_bo_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
				       u64 bo_offset,
				       const void __user *user_ptr, u64 size)
{
	int rc;

	rc = npu_plat_bo_rw_validate(nd, bo, bo_offset, user_ptr, size);
	if (rc != 0)
		return rc;

	if (bo->kvaddr) {
		if (bo->mem_kind == NPU_BO_MEM_KIND_HOST_VISIBLE)
			return npu_bo_host_write_from_user(nd, bo, bo_offset,
							   user_ptr, size);
		return npu_plat_bo_write_kvaddr(nd, bo, bo_offset,
						user_ptr, size);
	}

	return npu_plat_bo_rw_pages(nd, bo, bo_offset,
				    (unsigned long)(__force uintptr_t)user_ptr,
				    size, true);
}

static int npu_plat_bo_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
				    u64 bo_offset, void __user *user_ptr,
				    u64 size)
{
	int rc;

	rc = npu_plat_bo_rw_validate(nd, bo, bo_offset, user_ptr, size);
	if (rc != 0)
		return rc;

	if (bo->kvaddr) {
		if (bo->mem_kind == NPU_BO_MEM_KIND_HOST_VISIBLE)
			return npu_bo_host_read_to_user(nd, bo, bo_offset,
							user_ptr, size);
		return npu_plat_bo_read_kvaddr(nd, bo, bo_offset,
					       user_ptr, size);
	}

	return npu_plat_bo_rw_pages(nd, bo, bo_offset,
				    (unsigned long)(__force uintptr_t)user_ptr,
				    size, false);
}

static int npu_plat_bo_import_userptr(struct npu_dev *nd, struct npu_file *nf,
				      const struct npu_ioc_bo_import_userptr *req,
				      u32 *handle_out)
{
	return npu_bo_import_userptr_shared(nd, nf, req, handle_out);
}

static u64 npu_plat_get_dma_phys_offset(struct npu_dev *nd, u32 core_id)
{
	(void)core_id;
	return nd->dma_phys_offset;
}

static void npu_plat_get_bus_telemetry(struct npu_dev *nd, struct npu_bus_telemetry *out)
{
	(void)nd;
	if (!out)
		return;
	out->h2c_bytes = 0ULL;
	out->c2h_bytes = 0ULL;
}

static bool npu_plat_can_dmabuf_export(const struct npu_dev *nd,
				       const struct npu_bo *bo)
{
	if (!nd || npu_dev_is_device_local(nd))
		return false;
	if (!nd->mem_backend.configured || !nd->mem_backend.can_export_dmabuf)
		return false;
	if (bo)
		return !npu_bo_is_imported(bo) &&
		       bo->backing_kind == NPU_MEM_KIND_CMA &&
		       (!bo->is_dma_alloc || bo->contiguous_verified);
	return nd->mem_backend.kind == NPU_MEM_KIND_CMA;
}

static bool npu_plat_can_dmabuf_import(const struct npu_dev *nd)
{
	if (!nd || npu_dev_is_device_local(nd))
		return false;
	if (nd->mem_backend.configured)
		return nd->mem_backend.can_import_dmabuf;
	return true;
}

static void npu_plat_query_transport_caps(const struct npu_dev *nd,
					  struct npu_transport_caps *out)
{
	bool dev_local = npu_dev_is_device_local(nd);

	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	out->default_mem_kind      = nd ? npu_dev_mem_kind(nd) : NPU_MEM_KIND_CARVEOUT;
	out->device_local          = dev_local;
	out->supports_carveout     = true;
	out->supports_cma          = true;
	out->supports_dma_coherent = true;
	out->supports_vram         = false;
	out->can_import_userptr    = !dev_local;
	out->can_dmabuf_export     = npu_plat_can_dmabuf_export(nd, NULL);
	out->can_dmabuf_import     = npu_plat_can_dmabuf_import(nd);
}

static const struct npu_transport_ops npu_plat_transport_ops = {
	.name                 = "npu-platform",
	.reg_read32           = npu_plat_reg_read32,
	.reg_write32          = npu_plat_reg_write32,
	.bo_alloc             = npu_plat_bo_alloc,
	.bo_free              = npu_plat_bo_free,
	.bo_mmap              = npu_plat_bo_mmap,
	.prep_for_device      = npu_plat_prep_for_device,
	.finish_for_cpu       = npu_plat_finish_for_cpu,
	.get_dma_phys_offset  = npu_plat_get_dma_phys_offset,
	.bus_type             = NPU_BUS_TYPE_PLATFORM,
	.get_bus_telemetry    = npu_plat_get_bus_telemetry,
	.bo_write_from_user   = npu_plat_bo_write_from_user,
	.bo_read_to_user      = npu_plat_bo_read_to_user,
	.bo_import_userptr    = npu_plat_bo_import_userptr,
	.can_dmabuf_export    = npu_plat_can_dmabuf_export,
	.can_dmabuf_import    = npu_plat_can_dmabuf_import,
	.query_transport_caps = npu_plat_query_transport_caps,
};

/* Device-Tree Helpers -------------------------------------------------------------------------- */

static u64 npu_read_be_cells(const __be32 *p, int cells)
{
	u64 val = 0ULL;
	int i;

	for (i = 0; i < cells; ++i)
		val = (val << 32) | (u64)be32_to_cpu(p[i]);
	return val;
}

static u64 npu_parse_dma_phys_offset(struct device *dev, bool *has_dma_ranges_out)
{
	struct device_node *np = dev->of_node;
	struct device_node *parent;
	struct device_node *grandparent;
	const __be32 *ranges;
	int len = 0;
	u64 off = 0ULL;
	u64 ranges_off = 0ULL;
	bool has_prop_off = false;
	bool has_ranges = false;

	if (has_dma_ranges_out)
		*has_dma_ranges_out = false;
	if (!np)
		return 0ULL;

	if (of_property_read_u64(np, "litex,dma-phys-offset", &off) == 0)
		has_prop_off = true;

	parent = of_get_parent(np);
	if (parent) {
		ranges = of_get_property(parent, "dma-ranges", &len);
		if (ranges && len > 0) {
			int child_ac = of_n_addr_cells(np);
			int parent_ac;
			int sc = of_n_size_cells(np);
			int stride;

			grandparent = of_get_parent(parent);
			parent_ac = grandparent ? of_n_addr_cells(parent) : child_ac;
			if (grandparent)
				of_node_put(grandparent);

			stride = child_ac + parent_ac + sc;
			if (stride > 0 && len >= stride * (int)sizeof(__be32)) {
				u64 child_addr = npu_read_be_cells(ranges, child_ac);
				u64 cpu_addr   = npu_read_be_cells(ranges + child_ac, parent_ac);

				if (cpu_addr >= child_addr) {
					ranges_off = cpu_addr - child_addr;
					has_ranges = true;
				}
			}
		}
		of_node_put(parent);
	}

	if (has_dma_ranges_out)
		*has_dma_ranges_out = has_ranges;

	return has_prop_off ? off : ranges_off;
}

/* Interrupt Handler & Platform Probe / Remove -------------------------------------------------- */

static irqreturn_t npu_plat_irq_handler(int irq, void *dev_id)
{
	struct npu_core_hw *chw = dev_id;

	(void)irq;
	npu_core_handle_irq(chw->nd, chw->core_id);
	return IRQ_HANDLED;
}

static int npu_plat_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct npu_dev *nd;
	struct device_node *rmem_np;
	struct reserved_mem *rmem;
	enum npu_mem_kind mem_kind = NPU_MEM_KIND_DMA_COHERENT;
	bool has_dt_dma_ranges = false;
	u32 topo0;
	u32 i;
	int rc;

	/*
	 * Not devm: open files / VMAs may outlive `remove()`; the object is refcounted and freed
	 * on the last `npu_dev_put()` (see `npu_core_unregister()`).
	 */
	nd = npu_dev_alloc(dev);
	if (!nd)
		return -ENOMEM;

	nd->transport = &npu_plat_transport_ops;
	spin_lock_init(&nd->irq_lock);
	init_waitqueue_head(&nd->irq_wq);
	atomic_set(&nd->irq_seq, 0);
	atomic_set(&nd->irq_pending_mask, 0);
	platform_set_drvdata(pdev, nd);

	for (i = 0u; i < LITENPU_MAX_CORES; ++i) {
		struct resource *res;
		void __iomem *base;
		int irq;

		res = platform_get_resource(pdev, IORESOURCE_MEM, i);
		if (!res)
			break;

		base = devm_ioremap_resource(dev, res);
		if (IS_ERR(base)) {
			rc = PTR_ERR(base);
			goto err_irqs;
		}

		nd->cores[i].csr_base = base;
		nd->cores[i].nd       = nd;
		nd->cores[i].core_id  = i;

		irq = platform_get_irq_optional(pdev, i);
		if (irq > 0) {
			nd->cores[i].irq = irq;
			nd->num_irqs++;
		}
		nd->num_cores++;
	}

	if (nd->num_cores == 0u) {
		dev_err(dev, "no CSR register banks found in device tree\n");
		rc = -ENODEV;
		goto err_irqs;
	}

	nd->dma_phys_offset               = npu_parse_dma_phys_offset(dev, &has_dt_dma_ranges);
	nd->mem_backend.has_dt_dma_ranges = has_dt_dma_ranges;
	nd->dma_coherent                  = of_dma_is_coherent(dev->of_node);

	topo0 = readl(nd->cores[0].csr_base + LITENPU_REG_TOPOLOGY_INFO);
	nd->mem_is_device_local = (topo0 & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u;
	nd->phys_addr_bits      = (u8)((topo0 >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
				       LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK);
	if (nd->phys_addr_bits == 0u)
		nd->phys_addr_bits = (u8)LITENPU_PHYS_ADDR_BITS;
	if (nd->phys_addr_bits > 64u) {
		dev_err(dev, "invalid phys_addr_bits=%u\n", nd->phys_addr_bits);
		rc = -EINVAL;
		goto err_irqs;
	}

	rmem_np = of_parse_phandle(dev->of_node, "memory-region", 0);
	if (rmem_np) {
		bool is_shared_dma_pool =
			of_device_is_compatible(rmem_np, "shared-dma-pool") != 0;
		bool has_reusable = of_property_read_bool(rmem_np, "reusable");
		bool has_nomap    = of_property_read_bool(rmem_np, "no-map");

		if (is_shared_dma_pool && has_reusable) {
			u64 pool_base;
			u64 pool_size;
			u64 pool_end;
			u64 dev_base;
			u64 dev_end;

			if (has_nomap) {
				of_node_put(rmem_np);
				dev_err(dev, "CMA memory-region must not specify no-map\n");
				rc = -EINVAL;
				goto err_irqs;
			}
			if (nd->mem_is_device_local != 0u) {
				of_node_put(rmem_np);
				dev_err(dev, "CMA memory-region incompatible with device-local memory\n");
				rc = -EINVAL;
				goto err_irqs;
			}
			rmem = of_reserved_mem_lookup(rmem_np);
			of_node_put(rmem_np);
			if (!rmem || rmem->size == 0) {
				dev_err(dev, "CMA of_reserved_mem_lookup failed\n");
				rc = -ENODEV;
				goto err_irqs;
			}
			pool_base = (u64)rmem->base;
			pool_size = (u64)rmem->size;
			if (((pool_base & ((u64)PAGE_SIZE - 1ULL)) != 0ULL) ||
			    ((pool_size & ((u64)PAGE_SIZE - 1ULL)) != 0ULL) ||
			    ((pool_base & ((u64)LITENPU_ALIGN_BYTES - 1ULL)) != 0ULL)) {
				dev_err(dev, "CMA memory-region misaligned\n");
				rc = -EINVAL;
				goto err_irqs;
			}
			if (check_add_overflow(pool_base, pool_size - 1ULL, &pool_end)) {
				dev_err(dev, "CMA memory-region address overflow\n");
				rc = -EOVERFLOW;
				goto err_irqs;
			}
			if (pool_base < nd->dma_phys_offset) {
				dev_err(dev, "CMA memory-region below dma_phys_offset\n");
				rc = -EINVAL;
				goto err_irqs;
			}
			dev_base = pool_base - nd->dma_phys_offset;
			if (check_add_overflow(dev_base, pool_size - 1ULL, &dev_end) ||
			    (nd->phys_addr_bits < 64u &&
			     dev_end > DMA_BIT_MASK(nd->phys_addr_bits))) {
				dev_err(dev, "CMA memory-region exceeds %u-bit DMA mask\n",
					nd->phys_addr_bits);
				rc = -EOVERFLOW;
				goto err_irqs;
			}

			/* Bind per-device CMA via exported OF API; never memremap CMA. */
			rc = of_reserved_mem_device_init(dev);
			if (rc) {
				dev_err(dev, "of_reserved_mem_device_init failed: %d\n", rc);
				goto err_irqs;
			}
			nd->mem_backend.reserved_mem_bound = true;
			nd->mem_backend.cma_pool_base      = pool_base;
			nd->mem_backend.cma_pool_size      = pool_size;
			nd->mem_backend.cma_used_bytes     = 0ULL;
			mem_kind = NPU_MEM_KIND_CMA;
		} else if (is_shared_dma_pool || has_reusable) {
			of_node_put(rmem_np);
			dev_err(dev, "invalid CMA memory-region (require shared-dma-pool + reusable without no-map)\n");
			rc = -EINVAL;
			goto err_irqs;
		} else {
			/* Carveout (`litex,litenpu-dma` / `no-map`): preserve exact memremap path. */
			rmem = of_reserved_mem_lookup(rmem_np);
			of_node_put(rmem_np);
			if (!rmem || rmem->size == 0) {
				dev_err(dev, "of_reserved_mem_lookup failed\n");
				rc = -ENODEV;
				goto err_irqs;
			}
			mem_kind           = NPU_MEM_KIND_CARVEOUT;
			nd->pool_phys_base = (u64)rmem->base;
			nd->pool_size      = (u64)rmem->size;
			nd->pool_vaddr     = memremap(rmem->base, rmem->size, MEMREMAP_WB);
			if (!nd->pool_vaddr) {
				dev_err(dev, "memremap(%pa, %pa) failed\n",
					&rmem->base, &rmem->size);
				rc = -ENOMEM;
				goto err_irqs;
			}
		}
	} else if (!of_device_is_compatible(dev->of_node, "litex,npu-axi")) {
		dev_err(dev, "missing memory-region property\n");
		rc = -ENODEV;
		goto err_irqs;
	}
#ifdef NPU_USE_VEXRISCV_FLUSH
	else if (!nd->dma_coherent) {
		dev_err(dev, "non-coherent VexRiscv requires a valid carveout or CMA memory-region pool\n");
		rc = -ENODEV;
		goto err_irqs;
	}
#endif

	npu_plat_configure_mem_backend(nd, mem_kind);

	rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(nd->phys_addr_bits));
	if (rc) {
		dev_err(dev, "dma_set_mask_and_coherent(%u bits) failed: %d\n",
			nd->phys_addr_bits, rc);
		goto err_irqs;
	}

	/* Ensure all core IRQs are masked & cleared before registering IRQ handlers. */
	for (i = 0u; i < nd->num_cores; ++i) {
		writel(0u, nd->cores[i].csr_base + LITENPU_REG_IRQ_ENABLE);
		writel(LITENPU_IRQ_ALL_MASK, nd->cores[i].csr_base + LITENPU_REG_IRQ_STATUS);
		if (nd->cores[i].irq > 0) {
			rc = request_irq(nd->cores[i].irq, npu_plat_irq_handler,
					 0, dev_name(dev), &nd->cores[i]);
			if (rc) {
				dev_err(dev, "request_irq(%d) failed for core %u: %d\n",
					nd->cores[i].irq, i, rc);
				goto err_irqs;
			}
			nd->cores[i].irq_requested = true;
		}
	}

	rc = npu_core_register(nd);
	if (rc)
		goto err_irqs;

	return 0;

err_irqs:
	for (i = 0u; i < nd->num_cores; ++i) {
		if (nd->cores[i].irq_requested) {
			writel(0u, nd->cores[i].csr_base + LITENPU_REG_IRQ_ENABLE);
			free_irq(nd->cores[i].irq, &nd->cores[i]);
			nd->cores[i].irq_requested = false;
		}
	}
	if (nd->pool_vaddr) {
		memunmap(nd->pool_vaddr);
		nd->pool_vaddr = NULL;
	}
	if (nd->mem_backend.reserved_mem_bound) {
		of_reserved_mem_device_release(dev);
		nd->mem_backend.reserved_mem_bound = false;
	}
	platform_set_drvdata(pdev, NULL);
	npu_dev_put(nd);
	return rc;
}

/* `platform_driver::remove` returns `void` from v6.11 on. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
static void npu_plat_remove(struct platform_device *pdev)
#else
static int npu_plat_remove(struct platform_device *pdev)
#endif
{
	struct npu_dev *nd = platform_get_drvdata(pdev);
	u32 i;

	if (!nd)
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
		return;
#else
		return 0;
#endif

	/* Fail new/in-flight user entry points with -ENODEV before the HW goes away. */
	npu_core_unregister(nd);

	/* Unmap & unpin any live IMPORTED_USERPTR BOs before detaching platform device. */
	npu_mem_unpin_all_userptr(nd);

	for (i = 0u; i < nd->num_cores; ++i) {
		if (nd->cores[i].irq_requested) {
			free_irq(nd->cores[i].irq, &nd->cores[i]);
			nd->cores[i].irq_requested = false;
		}
	}
	if (nd->pool_vaddr) {
		memunmap(nd->pool_vaddr);
		nd->pool_vaddr = NULL;
	}
	if (nd->mem_backend.reserved_mem_bound) {
		of_reserved_mem_device_release(&pdev->dev);
		nd->mem_backend.reserved_mem_bound = false;
	}
	platform_set_drvdata(pdev, NULL);
	/* Drop the platform reference; open files keep `nd` alive until their last close. */
	npu_dev_put(nd);
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
	return 0;
#endif
}

static const struct of_device_id npu_of_match[] = {
	{ .compatible = "litex,npu" },
	{ .compatible = "litex,npu-axi" },
	{ /* sentinel */ }
};
MODULE_DEVICE_TABLE(of, npu_of_match);

struct platform_driver npu_platform_driver = {
	.probe  = npu_plat_probe,
	.remove = npu_plat_remove,
	.driver = {
		.name           = "litenpu",
		.of_match_table = npu_of_match,
	},
};
