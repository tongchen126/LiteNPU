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

/* Register Accessors --------------------------------------------------------------------------- */

static u32 npu_plat_reg_read32(struct npu_dev *nd, u32 core_id, u32 offset)
{
	return readl(nd->cores[core_id].csr_base + offset);
}

static void npu_plat_reg_write32(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
	writel(val, nd->cores[core_id].csr_base + offset);
}

/* Memory Allocation, Free & mmap --------------------------------------------------------------- */

static int npu_plat_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	u64 req_align = bo->pool_off ? bo->pool_off : LITENPU_ALIGN_BYTES;
	int rc;

	if (nd->has_reserved_pool) {
		rc = npu_pool_alloc_region(nd, bo->alloc_size, req_align,
					   &bo->pool_off, &bo->phys_addr,
					   &bo->dev_addr, &bo->kvaddr);
		bo->is_dma_alloc = false;
		return rc;
	}

	bo->kvaddr = dma_alloc_coherent(nd->dev, (size_t)bo->alloc_size,
					&bo->dma_handle, GFP_KERNEL);
	if (!bo->kvaddr)
		return -ENOMEM;

	bo->dev_addr     = (u64)bo->dma_handle;
	bo->phys_addr    = bo->dev_addr + nd->dma_phys_offset;
	bo->is_dma_alloc = true;
	return 0;
}

static void npu_plat_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	if (bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR || bo->is_userptr) {
		npu_bo_unpin_userptr_safe(nd, bo);
		return;
	}
	if (nd->has_reserved_pool) {
		npu_pool_free_region(nd, bo->pool_off);
		return;
	}
	if (bo->is_dma_alloc && bo->kvaddr) {
		dma_free_coherent(nd->dev, (size_t)bo->alloc_size,
				  bo->kvaddr, bo->dma_handle);
		bo->kvaddr = NULL;
	}
}

static int npu_plat_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
			    struct vm_area_struct *vma)
{
	unsigned long map_len = vma->vm_end - vma->vm_start;

	if (bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR || bo->is_userptr)
		return -EINVAL;

	if (!nd->has_reserved_pool) {
		unsigned long saved_pgoff = vma->vm_pgoff;
		int rc;

		/*
		 * `npu_bo_mmap()` encodes the BO handle in `vm_pgoff`; `dma_mmap_coherent()` treats
		 * it as a page offset into the allocation and fails with -ENXIO for handle > 0.
		 */
		vma->vm_pgoff = 0;
		rc = dma_mmap_coherent(nd->dev, vma, bo->kvaddr,
				       bo->dma_handle, map_len);
		vma->vm_pgoff = saved_pgoff;
		return rc;
	}

	/*
	 * On RV32 Sv32 (_PAGE_MTMASK == 0), pgprot_noncached() is a no-op; keep
	 * standard cached mapping and perform explicit D-Cache flushes on
	 * SUBMIT/WAIT/BO_SYNC boundaries.
	 */
	return remap_pfn_range(vma, vma->vm_start,
			       (unsigned long)(bo->phys_addr >> PAGE_SHIFT),
			       map_len, vma->vm_page_prot);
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

static int npu_plat_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
				    u64 off, u64 len, u32 dir)
{
	(void)dir;
#ifdef NPU_USE_VEXRISCV_FLUSH
	(void)bo;
	(void)off;
	(void)len;
	if (!nd->dma_coherent)
		npu_riscv_dcache_flush();
	return 0;
#else
	if (bo && (bo->is_userptr ||
		   bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR)) {
		if (!nd->dma_coherent && len > 0ULL && bo->is_userptr &&
		    bo->userptr_pin.dma_mapped && bo->userptr_pin.dev) {
			dma_sync_sgtable_for_device(bo->userptr_pin.dev,
						    &bo->userptr_pin.sgt,
						    DMA_TO_DEVICE);
		}
		return 0;
	}
	/* `dma_alloc_coherent()` buffers never need (and must not get) streaming syncs. */
	if (nd->has_reserved_pool && !nd->dma_coherent && bo && len > 0ULL) {
		dma_addr_t daddr = (dma_addr_t)(bo->dev_addr + off);

		dma_sync_single_for_device(nd->dev, daddr, (size_t)len, DMA_TO_DEVICE);
	}
	return 0;
#endif
}

static int npu_plat_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				   u64 off, u64 len, u32 dir)
{
	(void)dir;
#ifdef NPU_USE_VEXRISCV_FLUSH
	(void)bo;
	(void)off;
	(void)len;
	if (!nd->dma_coherent)
		npu_riscv_dcache_flush();
	return 0;
#else
	if (bo && (bo->is_userptr ||
		   bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR)) {
		if (!nd->dma_coherent && len > 0ULL && bo->is_userptr &&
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
	if (nd->has_reserved_pool && !nd->dma_coherent && bo && len > 0ULL) {
		dma_addr_t daddr = (dma_addr_t)(bo->dev_addr + off);

		dma_sync_single_for_cpu(nd->dev, daddr, (size_t)len, DMA_FROM_DEVICE);
	}
	return 0;
#endif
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
 *     preserving existing `has_reserved_pool` / `dma-coherent` semantics.
 */

static int npu_plat_sync_for_device(struct npu_dev *nd, struct npu_bo *bo,
				    u64 bo_offset, u64 size)
{
	if (!nd->dma_coherent || nd->mem_is_device_local != 0u) {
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
	if (!nd->dma_coherent || nd->mem_is_device_local != 0u) {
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

static const struct npu_transport_ops npu_plat_transport_ops = {
	.name                = "npu-platform",
	.reg_read32          = npu_plat_reg_read32,
	.reg_write32         = npu_plat_reg_write32,
	.bo_alloc            = npu_plat_bo_alloc,
	.bo_free             = npu_plat_bo_free,
	.bo_mmap             = npu_plat_bo_mmap,
	.prep_for_device     = npu_plat_prep_for_device,
	.finish_for_cpu      = npu_plat_finish_for_cpu,
	.get_dma_phys_offset = npu_plat_get_dma_phys_offset,
	.bus_type            = NPU_BUS_TYPE_PLATFORM,
	.get_bus_telemetry   = npu_plat_get_bus_telemetry,
	.bo_write_from_user  = npu_plat_bo_write_from_user,
	.bo_read_to_user     = npu_plat_bo_read_to_user,
	.bo_import_userptr   = npu_plat_bo_import_userptr,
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

static u64 npu_parse_dma_phys_offset(struct device *dev)
{
	struct device_node *np = dev->of_node;
	struct device_node *parent;
	struct device_node *grandparent;
	const __be32 *ranges;
	int len = 0;
	u64 off = 0ULL;

	if (!np)
		return 0ULL;

	if (of_property_read_u64(np, "litex,dma-phys-offset", &off) == 0)
		return off;

	parent = of_get_parent(np);
	if (!parent)
		return 0ULL;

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

			if (cpu_addr >= child_addr)
				off = cpu_addr - child_addr;
		}
	}
	of_node_put(parent);
	return off;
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

	rmem_np = of_parse_phandle(dev->of_node, "memory-region", 0);
	if (rmem_np) {
		rmem = of_reserved_mem_lookup(rmem_np);
		of_node_put(rmem_np);
		if (!rmem) {
			dev_err(dev, "of_reserved_mem_lookup failed\n");
			rc = -ENODEV;
			goto err_irqs;
		}
		nd->has_reserved_pool = true;
		nd->pool_phys_base    = (u64)rmem->base;
		nd->pool_size         = (u64)rmem->size;
		nd->pool_vaddr        = memremap(rmem->base, rmem->size, MEMREMAP_WB);
		if (!nd->pool_vaddr) {
			dev_err(dev, "memremap(%pa, %pa) failed\n",
				&rmem->base, &rmem->size);
			rc = -ENOMEM;
			goto err_irqs;
		}
	} else if (!of_device_is_compatible(dev->of_node, "litex,npu-axi")) {
		dev_err(dev, "missing memory-region property\n");
		rc = -ENODEV;
		goto err_irqs;
	}

	nd->dma_phys_offset = npu_parse_dma_phys_offset(dev);
	nd->dma_coherent    = of_dma_is_coherent(dev->of_node);

	topo0 = readl(nd->cores[0].csr_base + LITENPU_REG_TOPOLOGY_INFO);
	nd->mem_is_device_local = (topo0 & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u;
	nd->phys_addr_bits      = (u8)((topo0 >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
				       LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK);
	if (nd->phys_addr_bits == 0u)
		nd->phys_addr_bits = (u8)LITENPU_PHYS_ADDR_BITS;

	(void)dma_set_mask_and_coherent(dev, DMA_BIT_MASK(nd->phys_addr_bits));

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
