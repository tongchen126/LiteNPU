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
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/of_irq.h>
#include <linux/of_reserved_mem.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/smp.h>
#include <linux/version.h>

#include "npu_drv.h"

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
	if (nd->has_reserved_pool && !nd->dma_coherent && bo && len > 0ULL) {
		dma_addr_t daddr = (dma_addr_t)(bo->dev_addr + off);

		dma_sync_single_for_cpu(nd->dev, daddr, (size_t)len, DMA_FROM_DEVICE);
	}
	return 0;
#endif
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
