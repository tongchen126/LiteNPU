// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * PCIe Endpoint bus transport plugin for LiteNPU (board-agnostic: any LitePCIe
 * 7-Series / UltraScale / UltraScale+ PHY exposing `LitePCIeDMA` + 64-bit
 * `VRAMDMABridge` + `LitePCIeMSI` behind the pinned 64 KiB BAR0 map).
 *
 * Manages:
 *   - Strictly 64 KiB BAR0 MMIO window (`0x0000..0xFFFF`) covering Boot ROM
 *     handoff (`ctrl_scratch`), LiteNPU core banks (`0x2000`, `0x8000+`),
 *     `pcie_dma0` (`0x2800`), `pcie_msi` (`0x3000`), `pcie_phy` (`0x3800`),
 *     and `vram_dma` (`0x5800`).
 *   - Device-local VRAM allocation via `npu_pool_alloc_region` paired with
 *     page-backed host staging BOs (`vmap` + `sg_table` + `xarray`).
 *   - MSI-driven 64-bit batched H2C and C2H DMA (`4 KiB`-split, `16B`-aligned,
 *     up to `256` SG chunks per transaction matching `LitePCIeDMA` `table_depth=256`).
 */

#include <linux/bitops.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/highmem.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/overflow.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/types.h>
#include <linux/vmalloc.h>
#include <linux/xarray.h>

#include "npu_drv.h"

#if defined(KSHIM_H) && !defined(KSHIM_HAS_USER_PAGES_API)
/*
 * Legacy host-shim compatibility for standalone `bus/npu_pci.c` harnesses
 * (pre-D1.4c tests compiled without `core/npu_mem.c`). Real Linux kernel builds
 * never define `KSHIM_H`, and D1.4c+ host tests define `KSHIM_HAS_USER_PAGES_API`
 * and compile with the real `core/npu_mem.c`.
 */
__attribute__((weak)) int npu_sgtable_check_dma_mask(const struct sg_table *sgt, u8 addr_bits)
{
	(void)sgt;
	(void)addr_bits;
	return -EOPNOTSUPP;
}
__attribute__((weak)) int npu_user_pages_pin(struct device *dev, unsigned long user_addr,
					     u64 size, bool write_to_user,
					     bool check_32bit_dma_mask,
					     struct npu_pinned_user_buf *out)
{
	(void)dev;
	(void)user_addr;
	(void)size;
	(void)write_to_user;
	(void)check_32bit_dma_mask;
	(void)out;
	return -EOPNOTSUPP;
}
__attribute__((weak)) void npu_user_pages_unpin(struct npu_pinned_user_buf *buf, bool mark_dirty)
{
	(void)buf;
	(void)mark_dirty;
}
__attribute__((weak)) int npu_dma_split_partial_beats(u64 bo_offset, u64 size,
						      struct npu_dma_beat_split *out)
{
	(void)bo_offset;
	(void)size;
	(void)out;
	return -EOPNOTSUPP;
}
__attribute__((weak)) int npu_user_pages_copy_from_pinned(const struct npu_pinned_user_buf *buf,
							  u64 buf_off, void *dst, size_t len)
{
	(void)buf;
	(void)buf_off;
	(void)dst;
	(void)len;
	return -EOPNOTSUPP;
}
__attribute__((weak)) int npu_user_pages_copy_to_pinned(struct npu_pinned_user_buf *buf,
							u64 buf_off, const void *src, size_t len)
{
	(void)buf;
	(void)buf_off;
	(void)src;
	(void)len;
	return -EOPNOTSUPP;
}
__attribute__((weak)) int npu_user_pages_copy_partial_beat(struct npu_pinned_user_buf *buf,
							   u64 buf_off, void *beat_buf,
							   u32 beat_off, u32 len, bool to_user)
{
	(void)buf;
	(void)buf_off;
	(void)beat_buf;
	(void)beat_off;
	(void)len;
	(void)to_user;
	return -EOPNOTSUPP;
}
#endif /* KSHIM_H && !KSHIM_HAS_USER_PAGES_API */

/* Module Parameters ---------------------------------------------------------------------------- */

static unsigned int dma_addr_bits = 64u;
module_param(dma_addr_bits, uint, 0444);
MODULE_PARM_DESC(dma_addr_bits,
		 "PCIe endpoint host DMA physical address width in bits (32 or 64, default 64)");

/* PCI IDs & Pinned BAR0 CSR Map (strictly < 64 KiB) ------------------------------------------- */

/*
 * Every Xilinx device ID the upstream LitePCIe PHYs can generate (mirrors the `PCIE_XILINX_DEVICE_ID_*`
 * table of `litepcie/software/kernel/config.h`). The PHYs compute `<family base> + nlanes` as a
 * *decimal* number (e.g. `9030 + 4`) that Vivado then interprets as hex digits, so Gen3 x4 is `0x9034`
 * and x16 is `0x9046`. Gen2 UltraScale+ x16 is `0x9036` for the same reason.
 */
#define NPU_PCI_DEV_S7_GEN2_X1         0x7021u
#define NPU_PCI_DEV_S7_GEN2_X2         0x7022u
#define NPU_PCI_DEV_S7_GEN2_X4         0x7024u
#define NPU_PCI_DEV_S7_GEN2_X8         0x7028u

#define NPU_PCI_DEV_US_GEN2_X1         0x8021u
#define NPU_PCI_DEV_US_GEN2_X2         0x8022u
#define NPU_PCI_DEV_US_GEN2_X4         0x8024u
#define NPU_PCI_DEV_US_GEN2_X8         0x8028u
#define NPU_PCI_DEV_US_GEN3_X1         0x8031u
#define NPU_PCI_DEV_US_GEN3_X2         0x8032u
#define NPU_PCI_DEV_US_GEN3_X4         0x8034u
#define NPU_PCI_DEV_US_GEN3_X8         0x8038u

#define NPU_PCI_DEV_USP_GEN2_X1        0x9021u
#define NPU_PCI_DEV_USP_GEN2_X2        0x9022u
#define NPU_PCI_DEV_USP_GEN2_X4        0x9024u
#define NPU_PCI_DEV_USP_GEN2_X8        0x9028u
#define NPU_PCI_DEV_USP_GEN2_X16       0x9036u
#define NPU_PCI_DEV_USP_GEN3_X1        0x9031u
#define NPU_PCI_DEV_USP_GEN3_X2        0x9032u
#define NPU_PCI_DEV_USP_GEN3_X4        0x9034u
#define NPU_PCI_DEV_USP_GEN3_X8        0x9038u
#define NPU_PCI_DEV_USP_GEN3_X16       0x9046u
#define NPU_PCI_DEV_USP_GEN4_X1        0x9041u
#define NPU_PCI_DEV_USP_GEN4_X2        0x9042u
#define NPU_PCI_DEV_USP_GEN4_X4        0x9044u
#define NPU_PCI_DEV_USP_GEN4_X8        0x9048u
#define NPU_PCI_DEV_USP_GEN4_X16       0x9056u

#define NPU_PCI_BAR0_MAP_SIZE          0x10000UL

#define NPU_PCI_CTRL_SCRATCH           0x0004u

#define NPU_PCI_CORE0_BASE             0x2000u
#define NPU_PCI_CORE1_BASE             0x8000u
#define NPU_PCI_CORE_STRIDE            0x0800u

#define NPU_PCI_DMA0_WRITER_BASE       0x2800u
#define NPU_PCI_DMA0_READER_BASE       0x2820u

/* Relative offsets shared by `pcie_dma0` writer (`0x2800`) and reader (`0x2820`). */
#define NPU_PCI_DMA0_OFF_ENABLE        0x00u
#define NPU_PCI_DMA0_OFF_VALUE_HI      0x04u /* {last_dis[25], irq_dis[24], len[23:0]} */
#define NPU_PCI_DMA0_OFF_VALUE_LO      0x08u /* addr[31:0] */
#define NPU_PCI_DMA0_OFF_TABLE_WE      0x0Cu /* addr[63:32] */
#define NPU_PCI_DMA0_OFF_LOOP_PROG_N   0x10u
#define NPU_PCI_DMA0_OFF_LOOP_STATUS   0x14u
#define NPU_PCI_DMA0_OFF_TABLE_LEVEL   0x18u
#define NPU_PCI_DMA0_OFF_TABLE_RESET   0x1Cu

#define NPU_PCI_DMA0_ENABLE_EN         BIT(0)
#define NPU_PCI_DMA0_ENABLE_IDLE       BIT(1)

#define NPU_PCI_DMA0_WRITER_ENABLE     (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_ENABLE)
#define NPU_PCI_DMA0_WRITER_LEVEL      (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_LEVEL)
#define NPU_PCI_DMA0_READER_ENABLE     (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_ENABLE)
#define NPU_PCI_DMA0_READER_LEVEL      (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_LEVEL)

#define NPU_PCI_MSI_ENABLE             0x3000u
#define NPU_PCI_MSI_CLEAR              0x3004u
#define NPU_PCI_MSI_VECTOR             0x3008u

#define NPU_PCI_PHY_LINK_STATUS        0x3800u
#define NPU_PCI_PHY_MSI_ENABLE         0x3804u
/* `bus_master_enable` follows PHY-specific registers (0x380C on S7PCIEPHY, 0x3808 on USPPCIEPHY);
 * read it from csr.csv rather than pinning an offset here. */

#define NPU_PCI_VDMA_H2C_BASE_LO       0x5800u
#define NPU_PCI_VDMA_H2C_BASE_HI       0x5804u
#define NPU_PCI_VDMA_H2C_LEN           0x5808u
#define NPU_PCI_VDMA_H2C_CTRL          0x580Cu
#define NPU_PCI_VDMA_H2C_STATUS        0x5810u
#define NPU_PCI_VDMA_C2H_BASE_LO       0x5814u
#define NPU_PCI_VDMA_C2H_BASE_HI       0x5818u
#define NPU_PCI_VDMA_C2H_LEN           0x581Cu
#define NPU_PCI_VDMA_C2H_CTRL          0x5820u
#define NPU_PCI_VDMA_C2H_STATUS        0x5824u

#define NPU_PCI_VDMA_CTRL_START        BIT(0)
#define NPU_PCI_VDMA_CTRL_ABORT        BIT(1)
#define NPU_PCI_VDMA_ST_BUSY           BIT(0)
#define NPU_PCI_VDMA_ST_DONE           BIT(1)
#define NPU_PCI_VDMA_ST_ERR            BIT(2)

#define NPU_PCI_BOOT_MAGIC_BOOTING     0x4C4E4230u /* "LNB0" */
#define NPU_PCI_BOOT_MAGIC_READY       0x4C4E5052u /* "LNPR" */
#define NPU_PCI_BOOT_MAGIC_DDR_ERR     0x4C4E4544u /* "LNED" */
#define NPU_PCI_BOOT_MAGIC_ST_ERR      0x4C4E4553u /* "LNES" */

#define NPU_PCI_BOOT_TIMEOUT_MS        5000u
#define NPU_PCI_BOOT_POLL_MS           20u
#define NPU_PCI_DMA_MAX_CHUNKS         256u
#define NPU_PCI_DMA_4K_BOUNDARY        4096u
#define NPU_PCI_DMA_TIMEOUT_MS         2000u
#define NPU_PCI_VDMA_TIMEOUT_MS        500u
#define NPU_PCI_DMA0_IDLE_POLL_US      50000u
/*
 * Single order-0 coherent zero page (`PAGE_SIZE`) repeated across up to
 * `NPU_PCI_DMA_MAX_CHUNKS` read-only H2C SG entries per scrub batch (`1 MiB`
 * per batch on 4 KiB-split PCIe DMA without order-8 contiguous allocations).
 */
#define NPU_PCI_ZERO_PAGE_SIZE         PAGE_SIZE
#define NPU_PCI_BOUNCE_BUF_SIZE        PAGE_SIZE
#define NPU_PCI_USER_RW_WINDOW_BYTES   (256ULL * 1024ULL * 1024ULL)
#define NPU_PCI_MSI_ISR_MAX_ITERS      8u

struct npu_pci_dma_chunk {
	u64 dma_addr;
	u32 len;
};

struct npu_pci_bo_ext {
	struct page    **pages;
	unsigned int     n_pages;
	void            *kvaddr;
	struct sg_table  sgt;
	bool             dma_mapped;
	bool             is_ring_hint;
	bool             staging_used; /* protected by `sync_lock` */
	/*
	 * Serializes every CPU<->device ownership hand-off on this BO: pre-sync, transfer and
	 * post-sync of one op form a single critical section (`sync_lock` is taken BEFORE
	 * `h2c_lock`/`c2h_lock`). SWIOTLB / non-coherent syncs copy or flush whole SG entries, so
	 * two ops on disjoint ranges of one entry must not interleave their syncs.
	 */
	struct mutex     sync_lock;
};

struct npu_pci_priv {
	struct pci_dev           *pdev;
	void __iomem             *bar0;
	int                       irq;
	char                      irq_name[32];
	bool                      msi_allocated;
	bool                      irq_requested;
	u32                       msi_enable_mask;
	u32                       dma_addr_bits;
	void                     *bounce_cpu;
	dma_addr_t                bounce_dma;
	void                     *zero_cpu;
	dma_addr_t                zero_dma;
	bool                      hw_wedged;
	struct mutex              bo_lock;
	struct xarray             bo_xa;
	struct mutex              h2c_lock;
	struct mutex              c2h_lock;
	struct completion         h2c_done;
	struct completion         c2h_done;
	struct npu_pci_dma_chunk  h2c_chunks[NPU_PCI_DMA_MAX_CHUNKS];
	struct npu_pci_dma_chunk  c2h_chunks[NPU_PCI_DMA_MAX_CHUNKS];
	atomic64_t                h2c_bytes;
	atomic64_t                c2h_bytes;
	/* Internal/debug DMA batching & staging instrumentation (not exposed via public UAPI). */
	atomic64_t                scrub_batches;
	atomic64_t                dma_table_reloads;
	atomic64_t                ring_h2c_bytes;
	atomic64_t                staging_reuse_hits;
	atomic64_t                staging_bytes;
	spinlock_t                stats_lock;
	u64                       dma_max_transfer_bytes;
};

#if defined(__GNUC__) || defined(__clang__)
#define NPU_PCI_MAYBE_UNUSED __attribute__((unused))
#else
#define NPU_PCI_MAYBE_UNUSED
#endif

struct npu_pci_staging_stats {
	u64 ring_h2c_bytes;
	u64 staging_reuse_hits;
	u64 staging_bytes;
	u64 scrub_batches;
	u64 dma_table_reloads;
	u64 dma_max_transfer_bytes;
};

static NPU_PCI_MAYBE_UNUSED void npu_pci_get_staging_stats(
	const struct npu_dev *nd, struct npu_pci_staging_stats *out)
{
	struct npu_pci_priv *priv = nd ? nd->bus_priv : NULL;
	unsigned long flags;

	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	if (!priv)
		return;

	out->ring_h2c_bytes     = (u64)atomic64_read(&priv->ring_h2c_bytes);
	out->staging_reuse_hits = (u64)atomic64_read(&priv->staging_reuse_hits);
	out->staging_bytes      = (u64)atomic64_read(&priv->staging_bytes);
	out->scrub_batches      = (u64)atomic64_read(&priv->scrub_batches);
	out->dma_table_reloads  = (u64)atomic64_read(&priv->dma_table_reloads);
	spin_lock_irqsave(&priv->stats_lock, flags);
	out->dma_max_transfer_bytes = priv->dma_max_transfer_bytes;
	spin_unlock_irqrestore(&priv->stats_lock, flags);
}

static void npu_pci_record_max_xfer(struct npu_pci_priv *priv, u64 bytes)
{
	unsigned long flags;

	spin_lock_irqsave(&priv->stats_lock, flags);
	if (bytes > priv->dma_max_transfer_bytes)
		priv->dma_max_transfer_bytes = bytes;
	spin_unlock_irqrestore(&priv->stats_lock, flags);
}

/* BAR0 MMIO Accessors -------------------------------------------------------------------------- */

static inline u32 npu_pci_rd(struct npu_pci_priv *priv, u32 off)
{
	if (WARN_ON_ONCE(!priv || !priv->bar0 || (unsigned long)off + 4UL > NPU_PCI_BAR0_MAP_SIZE))
		return 0xFFFFFFFFu;
	return ioread32(priv->bar0 + off);
}

static inline void npu_pci_wr(struct npu_pci_priv *priv, u32 off, u32 val)
{
	if (WARN_ON_ONCE(!priv || !priv->bar0 || (unsigned long)off + 4UL > NPU_PCI_BAR0_MAP_SIZE))
		return;
	iowrite32(val, priv->bar0 + off);
}

static u32 npu_pci_reg_read32(struct npu_dev *nd, u32 core_id, u32 offset)
{
	if (!nd || core_id >= nd->num_cores || !nd->cores[core_id].csr_base)
		return 0xFFFFFFFFu;
	if (offset >= LITENPU_CORE_CSR_STRIDE_DEFAULT || (offset & 3u) != 0u)
		return 0xFFFFFFFFu;
	return ioread32(nd->cores[core_id].csr_base + offset);
}

static void npu_pci_reg_write32(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
	if (!nd || core_id >= nd->num_cores || !nd->cores[core_id].csr_base)
		return;
	if (offset >= LITENPU_CORE_CSR_STRIDE_DEFAULT || (offset & 3u) != 0u)
		return;
	iowrite32(val, nd->cores[core_id].csr_base + offset);
}

static u64 npu_pci_get_dma_phys_offset(struct npu_dev *nd, u32 core_id)
{
	(void)core_id;
	return nd->dma_phys_offset;
}

/* Buffer Object Lifecycle & mmap (Device-Local VRAM Memory Backend) ---------------------------- */

static int npu_pci_scrub_vram(struct npu_dev *nd, struct npu_pci_priv *priv,
			      u64 vram_addr, u64 total_bytes);
static int npu_pci_bo_alloc(struct npu_dev *nd, struct npu_bo *bo);
static void npu_pci_bo_free(struct npu_dev *nd, struct npu_bo *bo);
static int npu_pci_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
			   struct vm_area_struct *vma);
static int npu_pci_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
				   u64 off, u64 len, u32 dir);
static int npu_pci_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				  u64 off, u64 len, u32 dir);

static void npu_pci_vram_query_capacity(const struct npu_dev *nd,
					u64 *total_out, u64 *free_out)
{
	npu_mem_pool_query_capacity(nd, total_out, free_out);
}

static const struct npu_mem_backend_ops npu_pci_vram_mem_ops = {
	.name            = "vram",
	.alloc           = npu_pci_bo_alloc,
	.free            = npu_pci_bo_free,
	.mmap            = npu_pci_bo_mmap,
	.prep_for_device = npu_pci_prep_for_device,
	.finish_for_cpu  = npu_pci_finish_for_cpu,
	.query_capacity  = npu_pci_vram_query_capacity,
};

static void npu_pci_configure_mem_backend(struct npu_dev *nd)
{
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_VRAM, false, true,
				  &npu_pci_vram_mem_ops);
}

static unsigned long npu_pci_bo_key(const struct npu_bo *bo)
{
	return (unsigned long)(bo->dev_addr >> 6);
}

static void npu_pci_bo_ext_free(struct npu_dev *nd, struct npu_pci_bo_ext *ext)
{
	unsigned int i;

	if (!ext)
		return;

	if (ext->dma_mapped) {
		dma_unmap_sgtable(nd->dev, &ext->sgt, DMA_BIDIRECTIONAL, 0);
		ext->dma_mapped = false;
	}
	if (ext->sgt.sgl)
		sg_free_table(&ext->sgt);
	if (ext->kvaddr) {
		vunmap(ext->kvaddr);
		ext->kvaddr = NULL;
	}
	if (ext->pages) {
		for (i = 0u; i < ext->n_pages; ++i) {
			if (ext->pages[i])
				__free_page(ext->pages[i]);
		}
		kvfree(ext->pages);
		ext->pages = NULL;
	}
	mutex_destroy(&ext->sync_lock);
	kfree(ext);
}

static int npu_pci_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	struct npu_pci_priv *priv = nd->bus_priv;
	u64 req_align = bo->pool_off ? bo->pool_off : LITENPU_ALIGN_BYTES;
	void *dummy = NULL;
	struct npu_pci_bo_ext *ext;
	u64 aligned_pages;
	unsigned int n_pages;
	unsigned int i;
	void *xret;
	int rc;

	if (!priv || READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev))
		return -ENODEV;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;

	rc = npu_pool_alloc_region(nd, bo->alloc_size, req_align,
				   &bo->pool_off, &bo->phys_addr,
				   &bo->dev_addr, &dummy);
	if (rc)
		return rc;

	bo->is_dma_alloc = false;
	bo->backing_kind = NPU_MEM_KIND_VRAM;
	bo->sync_model   = NPU_SYNC_MODEL_PER_BO;
	bo->mem_ops      = &npu_pci_vram_mem_ops;

	/* Scrub newly claimed device-local VRAM before exposing it to any process/FD. */
	rc = npu_pci_scrub_vram(nd, priv, bo->dev_addr,
				ALIGN(bo->alloc_size, LITENPU_ALIGN_BYTES));
	if (rc)
		goto err_pool;

	if (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) {
		bo->kvaddr = NULL;
		return 0;
	}

	aligned_pages = PAGE_ALIGN(bo->alloc_size) >> PAGE_SHIFT;
	if (aligned_pages == 0ULL || aligned_pages > (u64)UINT_MAX) {
		rc = -EINVAL;
		goto err_pool;
	}
	n_pages = (unsigned int)aligned_pages;

	ext = kzalloc(sizeof(*ext), GFP_KERNEL);
	if (!ext) {
		rc = -ENOMEM;
		goto err_pool;
	}
	mutex_init(&ext->sync_lock);

	ext->pages = kvcalloc(n_pages, sizeof(*ext->pages), GFP_KERNEL);
	if (!ext->pages) {
		rc = -ENOMEM;
		goto err_ext;
	}

	for (i = 0u; i < n_pages; ++i) {
		ext->pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
		if (!ext->pages[i]) {
			rc = -ENOMEM;
			goto err_ext;
		}
		ext->n_pages = i + 1u;
	}

	if (bo->flags & NPU_BO_FLAG_RING_HINT) {
		ext->is_ring_hint = true;
		ext->kvaddr = vmap(ext->pages, ext->n_pages, VM_MAP, PAGE_KERNEL);
		if (!ext->kvaddr) {
			rc = -ENOMEM;
			goto err_ext;
		}
	}

	rc = sg_alloc_table_from_pages(&ext->sgt, ext->pages, ext->n_pages,
				       0u, (unsigned long)ext->n_pages << PAGE_SHIFT,
				       GFP_KERNEL);
	if (rc)
		goto err_ext;

	rc = dma_map_sgtable(nd->dev, &ext->sgt, DMA_BIDIRECTIONAL, 0);
	if (rc)
		goto err_ext;
	ext->dma_mapped = true;

	/* Hand CPU ownership back after initial mapping so subsequent CPU/mmap writes are valid. */
	dma_sync_sgtable_for_cpu(nd->dev, &ext->sgt, DMA_BIDIRECTIONAL);

	mutex_lock(&priv->bo_lock);
	if (READ_ONCE(nd->unregistered)) {
		mutex_unlock(&priv->bo_lock);
		rc = -ENODEV;
		goto err_ext;
	}
	xret = xa_store(&priv->bo_xa, npu_pci_bo_key(bo), ext, GFP_KERNEL);
	mutex_unlock(&priv->bo_lock);
	if (xa_is_err(xret)) {
		rc = xa_err(xret);
		goto err_ext;
	}

	bo->kvaddr = ext->kvaddr;
	return 0;

err_ext:
	npu_pci_bo_ext_free(nd, ext);
err_pool:
	npu_pool_free_region(nd, bo->pool_off);
	bo->kvaddr = NULL;
	return rc;
}

static void npu_pci_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	struct npu_pci_priv *priv = nd->bus_priv;

	if (npu_bo_is_imported(bo))
		return;

	if (priv && !(bo->flags & NPU_BO_FLAG_DEVICE_ONLY) &&
	    bo->dev_addr != LITENPU_DEV_ADDR_INVALID) {
		struct npu_pci_bo_ext *ext;

		mutex_lock(&priv->bo_lock);
		ext = xa_erase(&priv->bo_xa, npu_pci_bo_key(bo));
		if (ext && ext->dma_mapped) {
			dma_unmap_sgtable(nd->dev, &ext->sgt, DMA_BIDIRECTIONAL, 0);
			ext->dma_mapped = false;
		}
		mutex_unlock(&priv->bo_lock);

		npu_pci_bo_ext_free(nd, ext);
		bo->kvaddr = NULL;
	}
	if (npu_dev_uses_pool_allocator(nd))
		npu_pool_free_region(nd, bo->pool_off);
}

static int npu_pci_bo_mmap(struct npu_dev *nd, struct npu_bo *bo,
			   struct vm_area_struct *vma)
{
	struct npu_pci_priv *priv = nd->bus_priv;
	struct npu_pci_bo_ext *ext;
	unsigned long saved_pgoff;
	int rc;

	if (!priv || (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) ||
	    npu_bo_is_imported(bo))
		return -EINVAL;

	mutex_lock(&priv->bo_lock);
	ext = xa_load(&priv->bo_xa, npu_pci_bo_key(bo));
	if (!ext || !ext->pages || ext->n_pages == 0u) {
		mutex_unlock(&priv->bo_lock);
		return -EINVAL;
	}
	mutex_unlock(&priv->bo_lock);

	/* `npu_bo_mmap()` encodes the BO handle in `vm_pgoff`; map starting at BO page 0. */
	saved_pgoff = vma->vm_pgoff;
	vma->vm_pgoff = 0;
	rc = vm_map_pages(vma, ext->pages, ext->n_pages);
	vma->vm_pgoff = saved_pgoff;
	return rc;
}

static void npu_pci_dev_release(struct npu_dev *nd)
{
	struct npu_pci_priv *priv = nd->bus_priv;

	if (!priv)
		return;

	xa_destroy(&priv->bo_xa);
	mutex_destroy(&priv->bo_lock);
	mutex_destroy(&priv->c2h_lock);
	mutex_destroy(&priv->h2c_lock);
	kfree(priv);
	nd->bus_priv = NULL;
}

/* 64-Bit Batched PCIe <-> VRAM DMA Engine ------------------------------------------------------ */

static int npu_pci_dma_align_bounds(const struct npu_bo *bo, u64 off, u64 len,
				    u64 *aligned_off_out, u64 *aligned_len_out)
{
	u64 end;
	u64 aligned_off;
	u64 aligned_end;

	if (check_add_overflow(off, len, &end))
		return -EINVAL;

	aligned_off = off & ~15ULL;
	aligned_end = ALIGN(end, 16ULL);
	if (aligned_end < end || aligned_end > bo->alloc_size)
		return -EINVAL;

	*aligned_off_out = aligned_off;
	*aligned_len_out = aligned_end - aligned_off;
	return 0;
}

static int npu_pci_collect_sg_batch(struct scatterlist **sg_cur,
				    unsigned int *sg_idx,
				    unsigned int sg_nents,
				    u64 *sg_off,
				    u64 *rem,
				    bool enforce_32bit,
				    struct npu_pci_dma_chunk *chunks,
				    u32 *n_chunks_out,
				    u64 *batch_bytes_out)
{
	u32 n_chunks = 0u;
	u64 batch_bytes = 0ULL;

	while (*rem > 0ULL && n_chunks < NPU_PCI_DMA_MAX_CHUNKS) {
		struct scatterlist *sg = *sg_cur;
		u64 sg_len;
		u64 sg_rem;
		u64 daddr;
		u64 chunk;

		if (!sg || *sg_idx >= sg_nents)
			return -EIO;

		sg_len = (u64)sg_dma_len(sg);
		if (*sg_off >= sg_len) {
			*sg_cur = sg_next(sg);
			(*sg_idx)++;
			*sg_off = 0ULL;
			continue;
		}

		sg_rem = sg_len - *sg_off;
		daddr  = (u64)sg_dma_address(sg) + *sg_off;
		chunk  = npu_dma_4k_chunk_len(daddr, min_t(u64, *rem, sg_rem));

		if (chunk == 0ULL || ((daddr | chunk) & 15ULL) != 0ULL)
			return -EINVAL;
		if (enforce_32bit &&
		    (upper_32_bits(daddr) != 0u ||
		     upper_32_bits(daddr + chunk - 1ULL) != 0u))
			return -EOVERFLOW;

		chunks[n_chunks].dma_addr = daddr;
		chunks[n_chunks].len      = (u32)chunk;
		n_chunks++;
		batch_bytes += chunk;
		*rem        -= chunk;
		*sg_off     += chunk;

		if (*sg_off >= sg_len) {
			*sg_cur = sg_next(sg);
			(*sg_idx)++;
			*sg_off = 0ULL;
		}
	}

	*n_chunks_out    = n_chunks;
	*batch_bytes_out = batch_bytes;
	return 0;
}

static void npu_pci_dma0_push_table(struct npu_pci_priv *priv, u32 dma_base,
				    const struct npu_pci_dma_chunk *chunks,
				    u32 n_chunks)
{
	u32 i;

	npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_ENABLE, 0u);
	npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_LOOP_PROG_N, 0u);
	npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_TABLE_RESET, 1u);

	for (i = 0u; i < n_chunks; ++i) {
		u64 daddr = chunks[i].dma_addr;
		u32 clen  = chunks[i].len;
		u32 last_dis = (i + 1u < n_chunks) ? 1u : 0u;
		u32 irq_dis  = (i + 1u < n_chunks) ? 1u : 0u;
		u32 val_hi   = (last_dis << 25) | (irq_dis << 24) | (clen & 0x00FFFFFFu);

		npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_VALUE_HI, val_hi);
		npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_VALUE_LO, lower_32_bits(daddr));
		npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_TABLE_WE, upper_32_bits(daddr));
	}
	if (n_chunks > 0u)
		atomic64_inc(&priv->dma_table_reloads);
}

/*
 * Stop all PCIe bus-master activity. The config-space read is non-posted, so it also flushes the posted
 * `PCI_COMMAND` write and guarantees no further endpoint-initiated TLP is accepted by the root complex
 * once this returns (callers may then unmap / free host DMA buffers).
 */
static void npu_pci_stop_bus_master(struct pci_dev *pdev)
{
	u16 cmd;

	pci_clear_master(pdev);
	(void)pci_read_config_word(pdev, PCI_COMMAND, &cmd);
}

/*
 * A LitePCIe DMA engine that never reaches idle may still own host buffers (in-flight MRd/MWr). Fence the
 * device off from host memory (bus mastering off) and refuse further DMA until unbind / reload.
 */
static void npu_pci_hw_wedge(struct npu_pci_priv *priv, const char *tag)
{
	if (!READ_ONCE(priv->hw_wedged))
		dev_err(&priv->pdev->dev,
			"%s: DMA engine stuck, bus mastering disabled until unbind/reload\n", tag);
	WRITE_ONCE(priv->hw_wedged, true);
	npu_pci_stop_bus_master(priv->pdev);
}

static int npu_pci_dma0_wait_idle(struct npu_pci_priv *priv, u32 dma_base, const char *tag)
{
	u32 poll;
	u32 val = 0u;

	if (!pci_device_is_present(priv->pdev))
		return -ENODEV;

	npu_pci_wr(priv, dma_base + NPU_PCI_DMA0_OFF_ENABLE, 0u);
	for (poll = 0u; poll < NPU_PCI_DMA0_IDLE_POLL_US; ++poll) {
		if (!pci_device_is_present(priv->pdev))
			return -ENODEV;
		val = npu_pci_rd(priv, dma_base + NPU_PCI_DMA0_OFF_ENABLE);
		if (val == 0xFFFFFFFFu)
			return -ENODEV;
		if ((val & NPU_PCI_DMA0_ENABLE_IDLE) != 0u)
			return 0;
		udelay(1);
	}

	dev_err(&priv->pdev->dev, "%s dma0 idle drain timeout enable=0x%x\n", tag, val);
	npu_pci_hw_wedge(priv, tag);
	return -ETIMEDOUT;
}

static int npu_pci_vdma_wait_done(struct npu_pci_priv *priv, u32 status_reg, const char *dir)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(NPU_PCI_VDMA_TIMEOUT_MS);
	u32 iter = 0u;
	u32 st = 0u;

	for (;;) {
		if (!pci_device_is_present(priv->pdev))
			return -ENODEV;
		st = npu_pci_rd(priv, status_reg);
		if (st == 0xFFFFFFFFu)
			return -ENODEV;
		if (st & NPU_PCI_VDMA_ST_ERR) {
			dev_err(&priv->pdev->dev, "%s vram_dma error status=0x%x\n", dir, st);
			return -EIO;
		}
		if ((st & NPU_PCI_VDMA_ST_BUSY) == 0u &&
		    (st & NPU_PCI_VDMA_ST_DONE) != 0u)
			return 0;
		if (time_after_eq(jiffies, deadline))
			break;
		if (iter < 50u) {
			udelay(1);
			iter++;
		} else {
			usleep_range(10, 50);
		}
	}

	dev_err(&priv->pdev->dev, "%s vram_dma drain timeout status=0x%x\n", dir, st);
	return -ETIMEDOUT;
}

static void npu_pci_vdma_abort_drain(struct npu_pci_priv *priv, u32 ctrl_reg, u32 status_reg)
{
	u32 poll;

	if (!pci_device_is_present(priv->pdev))
		return;

	npu_pci_wr(priv, ctrl_reg, NPU_PCI_VDMA_CTRL_ABORT);
	for (poll = 0u; poll < 10000u; ++poll) {
		u32 st = npu_pci_rd(priv, status_reg);

		if (st == 0xFFFFFFFFu || (st & NPU_PCI_VDMA_ST_BUSY) == 0u)
			break;
		udelay(1);
	}
}

static int npu_pci_xfer_h2c_batch(struct npu_pci_priv *priv, u64 vram_addr,
				  const struct npu_pci_dma_chunk *chunks,
				  u32 n_chunks, u64 batch_bytes)
{
	unsigned long tmo;
	u32 st;
	int rc;

	if (n_chunks == 0u || n_chunks > NPU_PCI_DMA_MAX_CHUNKS ||
	    batch_bytes == 0ULL || batch_bytes > (u64)U32_MAX)
		return -EINVAL;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;
	if (!pci_device_is_present(priv->pdev))
		return -ENODEV;

	reinit_completion(&priv->h2c_done);

	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_LO, lower_32_bits(vram_addr));
	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_HI, upper_32_bits(vram_addr));
	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_LEN, (u32)batch_bytes);
	wmb();
	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_CTRL, NPU_PCI_VDMA_CTRL_START);

	st = npu_pci_rd(priv, NPU_PCI_VDMA_H2C_STATUS);
	if (st == 0xFFFFFFFFu)
		return -ENODEV;
	if (st & NPU_PCI_VDMA_ST_ERR) {
		dev_err(&priv->pdev->dev,
			"H2C vram_dma rejected vram=0x%llx len=%llu st=0x%x\n",
			vram_addr, batch_bytes, st);
		npu_pci_vdma_abort_drain(priv, NPU_PCI_VDMA_H2C_CTRL, NPU_PCI_VDMA_H2C_STATUS);
		return -EIO;
	}

	npu_pci_dma0_push_table(priv, NPU_PCI_DMA0_READER_BASE, chunks, n_chunks);
	wmb();
	npu_pci_wr(priv, NPU_PCI_DMA0_READER_ENABLE, NPU_PCI_DMA0_ENABLE_EN);

	tmo = wait_for_completion_timeout(&priv->h2c_done,
					  msecs_to_jiffies(NPU_PCI_DMA_TIMEOUT_MS));
	if (tmo == 0) {
		rc = pci_device_is_present(priv->pdev) ? -ETIMEDOUT : -ENODEV;
		if (rc == -ETIMEDOUT) {
			dev_err(&priv->pdev->dev,
				"H2C DMA timeout vram=0x%llx len=%llu chunks=%u lvl=%u vdma_st=0x%x\n",
				vram_addr, batch_bytes, n_chunks,
				npu_pci_rd(priv, NPU_PCI_DMA0_READER_LEVEL),
				npu_pci_rd(priv, NPU_PCI_VDMA_H2C_STATUS));
		}
		goto err_abort;
	}

	/* Wait for `vram_dma` to drain the buffering FIFO before clearing `reader_enable`. */
	rc = npu_pci_vdma_wait_done(priv, NPU_PCI_VDMA_H2C_STATUS, "H2C");
	if (rc)
		goto err_abort;

	/* A reader that never drains is wedged (`npu_pci_dma0_wait_idle()` already fenced the device). */
	rc = npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_READER_BASE, "H2C");
	if (rc == 0) {
		atomic64_add((s64)batch_bytes, &priv->h2c_bytes);
		npu_pci_record_max_xfer(priv, batch_bytes);
	}
	return rc;

err_abort:
	if (pci_device_is_present(priv->pdev)) {
		/* Wait for LitePCIe DMAReader to drain all in-flight PCIe MRd completions first. */
		(void)npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_READER_BASE, "H2C-abort");
		npu_pci_wr(priv, NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET, 1u);
		npu_pci_vdma_abort_drain(priv, NPU_PCI_VDMA_H2C_CTRL, NPU_PCI_VDMA_H2C_STATUS);
	}
	return rc;
}

static int npu_pci_xfer_c2h_batch(struct npu_pci_priv *priv, u64 vram_addr,
				  const struct npu_pci_dma_chunk *chunks,
				  u32 n_chunks, u64 batch_bytes)
{
	unsigned long tmo;
	u32 st;
	int rc;

	if (n_chunks == 0u || n_chunks > NPU_PCI_DMA_MAX_CHUNKS ||
	    batch_bytes == 0ULL || batch_bytes > (u64)U32_MAX)
		return -EINVAL;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;
	if (!pci_device_is_present(priv->pdev))
		return -ENODEV;

	reinit_completion(&priv->c2h_done);

	/* Arm PCIe writer BEFORE starting `vram_dma` C2H so no stream beats drop in reset. */
	npu_pci_dma0_push_table(priv, NPU_PCI_DMA0_WRITER_BASE, chunks, n_chunks);
	wmb();
	npu_pci_wr(priv, NPU_PCI_DMA0_WRITER_ENABLE, NPU_PCI_DMA0_ENABLE_EN);
	(void)npu_pci_rd(priv, NPU_PCI_DMA0_WRITER_ENABLE);

	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_LO, lower_32_bits(vram_addr));
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_HI, upper_32_bits(vram_addr));
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_LEN, (u32)batch_bytes);
	wmb();
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_CTRL, NPU_PCI_VDMA_CTRL_START);

	st = npu_pci_rd(priv, NPU_PCI_VDMA_C2H_STATUS);
	if (st == 0xFFFFFFFFu) {
		rc = -ENODEV;
		goto err_abort;
	}
	if (st & NPU_PCI_VDMA_ST_ERR) {
		dev_err(&priv->pdev->dev,
			"C2H vram_dma rejected vram=0x%llx len=%llu st=0x%x\n",
			vram_addr, batch_bytes, st);
		rc = -EIO;
		goto err_abort;
	}

	tmo = wait_for_completion_timeout(&priv->c2h_done,
					  msecs_to_jiffies(NPU_PCI_DMA_TIMEOUT_MS));
	if (tmo == 0) {
		rc = pci_device_is_present(priv->pdev) ? -ETIMEDOUT : -ENODEV;
		if (rc == -ETIMEDOUT) {
			dev_err(&priv->pdev->dev,
				"C2H DMA timeout vram=0x%llx len=%llu chunks=%u lvl=%u vdma_st=0x%x\n",
				vram_addr, batch_bytes, n_chunks,
				npu_pci_rd(priv, NPU_PCI_DMA0_WRITER_LEVEL),
				npu_pci_rd(priv, NPU_PCI_VDMA_C2H_STATUS));
		}
		goto err_abort;
	}

	/* Non-posted MMIO read flushes posted C2H MWr TLPs before CPU reads host RAM. */
	rc = npu_pci_vdma_wait_done(priv, NPU_PCI_VDMA_C2H_STATUS, "C2H");
	if (rc)
		goto err_abort;

	/* A writer that never drains may still own host buffers: fail the transfer (device already fenced). */
	rc = npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_WRITER_BASE, "C2H");
	if (rc == 0) {
		atomic64_add((s64)batch_bytes, &priv->c2h_bytes);
		npu_pci_record_max_xfer(priv, batch_bytes);
	}
	return rc;

err_abort:
	if (pci_device_is_present(priv->pdev)) {
		npu_pci_vdma_abort_drain(priv, NPU_PCI_VDMA_C2H_CTRL, NPU_PCI_VDMA_C2H_STATUS);
		/* Drain any in-flight MWr TLP and flush posted writes with a non-posted MMIO read. */
		(void)npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_WRITER_BASE, "C2H-abort");
		(void)npu_pci_rd(priv, NPU_PCI_DMA0_WRITER_ENABLE);
		npu_pci_wr(priv, NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET, 1u);
	}
	return rc;
}

static int npu_pci_scrub_vram(struct npu_dev *nd, struct npu_pci_priv *priv,
			      u64 vram_addr, u64 total_bytes)
{
	u64 rem;
	u64 vpos = vram_addr;
	u64 zero_daddr;
	u64 to_4k;
	u64 chunk_cap;
	int rc = 0;

	if (total_bytes == 0ULL)
		return 0;
	rem = ALIGN(total_bytes, 16ULL);
	if (rem < total_bytes)
		return -EINVAL;
	if (!priv->zero_cpu)
		return -ENODEV;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;

	zero_daddr = (u64)priv->zero_dma;
	if ((zero_daddr & 15ULL) != 0ULL)
		return -EINVAL;
	if (priv->dma_addr_bits == 32u &&
	    (upper_32_bits(zero_daddr) != 0u ||
	     upper_32_bits(zero_daddr + NPU_PCI_ZERO_PAGE_SIZE - 1ULL) != 0u))
		return -EOVERFLOW;

	to_4k = (u64)NPU_PCI_DMA_4K_BOUNDARY -
		(zero_daddr & ((u64)NPU_PCI_DMA_4K_BOUNDARY - 1ULL));
	chunk_cap = min_t(u64, (u64)NPU_PCI_ZERO_PAGE_SIZE, to_4k);
	if (chunk_cap == 0ULL || (chunk_cap & 15ULL) != 0ULL)
		return -EINVAL;

	/*
	 * H2C SG entries are read-only on the host side, so every slot in the
	 * 256-entry descriptor table safely aliases the single 4 KiB coherent
	 * zero page (`priv->zero_dma`), scrubbing up to `256 * 4 KiB = 1 MiB`
	 * per batch while keeping the zero page L1/L2 cache-hot.
	 */
	mutex_lock(&priv->h2c_lock);
	while (rem > 0ULL) {
		u64 batch = 0ULL;
		u32 n_chunks = 0u;

		if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
			rc = -ENODEV;
			break;
		}
		while (rem > 0ULL && n_chunks < NPU_PCI_DMA_MAX_CHUNKS) {
			u64 clen = min_t(u64, rem, chunk_cap);

			if (clen == 0ULL || ((zero_daddr | clen) & 15ULL) != 0ULL) {
				rc = -EINVAL;
				break;
			}
			priv->h2c_chunks[n_chunks].dma_addr = zero_daddr;
			priv->h2c_chunks[n_chunks].len      = (u32)clen;
			n_chunks++;
			batch += clen;
			rem   -= clen;
		}
		if (rc)
			break;

		rc = npu_pci_xfer_h2c_batch(priv, vpos, priv->h2c_chunks, n_chunks, batch);
		if (rc)
			break;

		atomic64_inc(&priv->scrub_batches);
		vpos += batch;
	}
	mutex_unlock(&priv->h2c_lock);
	return rc;
}

static void npu_pci_find_sg_subrange(struct sg_table *sgt, u64 off, u64 len,
				     struct scatterlist **sub_sg_out,
				     unsigned int *sub_nents_out)
{
	struct scatterlist *sg;
	struct scatterlist *sub_sg = NULL;
	unsigned int sub_nents = 0u;
	unsigned int i;
	u64 cur = 0ULL;
	u64 end = off + len;

	/*
	 * When an IOMMU coalesces SG entries (`nents < orig_nents`), `sg[k]` DMA segments no
	 * longer correspond 1:1 to `sg[k]` CPU pages (`sg_phys`), so `dma_sync_sg_for_*` must
	 * span the full `orig_nents` table just as `dma_sync_sgtable_for_*` does.
	 */
	if (!sgt || !sgt->sgl || len == 0ULL || sgt->nents != sgt->orig_nents) {
		*sub_sg_out    = sgt ? sgt->sgl : NULL;
		*sub_nents_out = sgt ? sgt->orig_nents : 0u;
		return;
	}

	for_each_sgtable_dma_sg(sgt, sg, i) {
		u64 slen = (u64)sg_dma_len(sg);
		u64 send = cur + slen;

		if (send > off && cur < end) {
			if (!sub_sg)
				sub_sg = sg;
			sub_nents++;
		} else if (cur >= end) {
			break;
		}
		cur = send;
	}

	if (!sub_sg || sub_nents == 0u) {
		*sub_sg_out    = sgt->sgl;
		*sub_nents_out = sgt->orig_nents;
		return;
	}

	*sub_sg_out    = sub_sg;
	*sub_nents_out = sub_nents;
}

/* Caller holds `ext->sync_lock` for the whole pre-sync -> transfer -> post-sync sequence. */
static int npu_pci_run_dma_aligned_sg(struct npu_dev *nd, struct npu_pci_priv *priv,
				      struct npu_bo *bo, struct npu_pci_bo_ext *ext,
				      u64 off, u64 len, bool is_h2c)
{
	struct scatterlist *sg;
	struct scatterlist *sub_sg = NULL;
	unsigned int sub_nents = 0u;
	unsigned int sg_idx = 0u;
	u64 aligned_off = 0ULL;
	u64 aligned_len = 0ULL;
	u64 sg_off;
	u64 rem;
	u64 vram_pos;
	struct mutex *lock;
	struct npu_pci_dma_chunk *chunks;
	bool enforce_32bit = (priv->dma_addr_bits == 32u);
	int rc = 0;

	lockdep_assert_held(&ext->sync_lock);

	rc = npu_pci_dma_align_bounds(bo, off, len, &aligned_off, &aligned_len);
	if (rc)
		return rc;
	if (aligned_len == 0ULL)
		return 0;

	npu_pci_find_sg_subrange(&ext->sgt, aligned_off, aligned_len, &sub_sg, &sub_nents);

	/*
	 * Pre-C2H sync uses `DMA_BIDIRECTIONAL` so dirty CPU cache lines and neighboring bytes
	 * inside a multi-byte SG/SWIOTLB segment are flushed/preserved before device writes.
	 */
	dma_sync_sg_for_device(nd->dev, sub_sg, sub_nents,
			       is_h2c ? DMA_TO_DEVICE : DMA_BIDIRECTIONAL);

	sg       = ext->sgt.sgl;
	sg_off   = aligned_off;
	rem      = aligned_len;
	vram_pos = bo->dev_addr + aligned_off;
	lock     = is_h2c ? &priv->h2c_lock : &priv->c2h_lock;
	chunks   = is_h2c ? priv->h2c_chunks : priv->c2h_chunks;

	while (sg && sg_idx < ext->sgt.nents && sg_off >= (u64)sg_dma_len(sg)) {
		sg_off -= (u64)sg_dma_len(sg);
		sg = sg_next(sg);
		sg_idx++;
	}

	mutex_lock(lock);
	while (rem > 0ULL) {
		u32 n_chunks = 0u;
		u64 batch_bytes = 0ULL;

		if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
			rc = -ENODEV;
			break;
		}

		rc = npu_pci_collect_sg_batch(&sg, &sg_idx, ext->sgt.nents,
					      &sg_off, &rem, enforce_32bit,
					      chunks, &n_chunks, &batch_bytes);
		if (rc)
			break;

		if (is_h2c)
			rc = npu_pci_xfer_h2c_batch(priv, vram_pos, chunks,
						    n_chunks, batch_bytes);
		else
			rc = npu_pci_xfer_c2h_batch(priv, vram_pos, chunks,
						    n_chunks, batch_bytes);
		if (rc)
			break;

		vram_pos += batch_bytes;
	}
	mutex_unlock(lock);

	/* Always return DMA ownership to CPU, even after H2C or a failed C2H transfer. */
	dma_sync_sg_for_cpu(nd->dev, sub_sg, sub_nents,
			    is_h2c ? DMA_TO_DEVICE : DMA_FROM_DEVICE);

	return rc;
}

static int npu_pci_rw_page_slice(struct npu_pci_bo_ext *ext, u64 bo_off,
				 void *buf, u32 len, bool to_pages)
{
	unsigned int page_idx = (unsigned int)(bo_off >> PAGE_SHIFT);
	unsigned int page_off = (unsigned int)(bo_off & (PAGE_SIZE - 1ULL));
	u8 *kaddr;

	if (!ext || !ext->pages || page_idx >= ext->n_pages ||
	    page_off + len > PAGE_SIZE)
		return -EINVAL;

	kaddr = kmap_local_page(ext->pages[page_idx]);
	if (to_pages)
		memcpy(kaddr + page_off, buf, len);
	else
		memcpy(buf, kaddr + page_off, len);
	kunmap_local(kaddr);
	if (to_pages)
		flush_dcache_page(ext->pages[page_idx]);
	return 0;
}

static int npu_pci_xfer_partial_beat(struct npu_dev *nd, struct npu_pci_priv *priv,
				     struct npu_bo *bo, struct npu_pci_bo_ext *ext,
				     u64 beat_base, u32 in_beat_off, u32 slice_len,
				     bool is_h2c)
{
	struct npu_pci_dma_chunk chunk;
	u8 tmp[16];
	u64 vram_beat;
	int rc;

	/*
	 * CPU page reads/writes below race with SWIOTLB bounce<->page copies of the same SG entry done by
	 * a concurrent `npu_pci_run_dma_aligned_sg()` on this BO, so `ext->sync_lock` must be held.
	 */
	lockdep_assert_held(&ext->sync_lock);

	if (!priv->bounce_cpu)
		return -ENODEV;
	if (slice_len == 0u || in_beat_off >= 16u || slice_len > (16u - in_beat_off))
		return -EINVAL;
	if (beat_base + 16ULL > bo->alloc_size)
		return -EINVAL;
	if (priv->dma_addr_bits == 32u &&
	    (upper_32_bits((u64)priv->bounce_dma) != 0u ||
	     upper_32_bits((u64)priv->bounce_dma + 15ULL) != 0u))
		return -EOVERFLOW;

	chunk.dma_addr = (u64)priv->bounce_dma;
	chunk.len      = 16u;
	vram_beat      = bo->dev_addr + beat_base;

	if (!is_h2c) {
		mutex_lock(&priv->c2h_lock);
		if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
			mutex_unlock(&priv->c2h_lock);
			return -ENODEV;
		}
		rc = npu_pci_xfer_c2h_batch(priv, vram_beat, &chunk, 1u, 16ULL);
		if (rc == 0) {
			dma_rmb();
			memcpy(tmp, (const u8 *)priv->bounce_cpu + in_beat_off, slice_len);
		}
		mutex_unlock(&priv->c2h_lock);
		if (rc)
			return rc;
		return npu_pci_rw_page_slice(ext, beat_base + in_beat_off, tmp, slice_len, true);
	}

	rc = npu_pci_rw_page_slice(ext, beat_base + in_beat_off, tmp, slice_len, false);
	if (rc)
		return rc;

	/* Strict lock order: `h2c_lock` before `c2h_lock` across the entire driver. */
	mutex_lock(&priv->h2c_lock);
	mutex_lock(&priv->c2h_lock);
	if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
		rc = -ENODEV;
		goto out_unlock;
	}
	rc = npu_pci_xfer_c2h_batch(priv, vram_beat, &chunk, 1u, 16ULL);
	if (rc == 0) {
		dma_rmb();
		memcpy((u8 *)priv->bounce_cpu + in_beat_off, tmp, slice_len);
		dma_wmb();
		rc = npu_pci_xfer_h2c_batch(priv, vram_beat, &chunk, 1u, 16ULL);
	}
out_unlock:
	mutex_unlock(&priv->c2h_lock);
	mutex_unlock(&priv->h2c_lock);
	return rc;
}

/* Caller holds `ext->sync_lock` (serializes every CPU<->device ownership hand-off on this BO). */
static int npu_pci_run_dma_locked(struct npu_dev *nd, struct npu_pci_priv *priv,
				  struct npu_bo *bo, struct npu_pci_bo_ext *ext,
				  u64 off, u64 len, bool is_h2c)
{
	u64 cur;
	u64 rem;
	int rc = 0;

	lockdep_assert_held(&ext->sync_lock);

	/* `npu_pci_remove()` may have unmapped this BO, or another op may have wedged the engine, meanwhile. */
	if (!ext->dma_mapped)
		return -ENODEV;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;

	cur = off;
	rem = len;

	/* Unaligned interior head beat (1..15B): preserve preceding bytes in enclosing 16B beat. */
	if ((cur & 15ULL) != 0ULL) {
		u64 beat_base   = cur & ~15ULL;
		u32 in_beat_off = (u32)(cur & 15ULL);
		u32 slice_len   = (u32)min_t(u64, rem, 16ULL - in_beat_off);

		rc = npu_pci_xfer_partial_beat(nd, priv, bo, ext, beat_base,
					       in_beat_off, slice_len, is_h2c);
		if (rc)
			return rc;
		cur += slice_len;
		rem -= slice_len;
	}

	/* 16B-aligned middle span (preserving intentional tail rounding when `end >= bo->size`). */
	if (rem > 0ULL) {
		u64 mid_len;

		if (((cur + rem) & 15ULL) == 0ULL || (cur + rem) >= bo->size)
			mid_len = rem;
		else
			mid_len = rem & ~15ULL;

		if (mid_len > 0ULL) {
			rc = npu_pci_run_dma_aligned_sg(nd, priv, bo, ext,
							cur, mid_len, is_h2c);
			if (rc)
				return rc;
			cur += mid_len;
			rem -= mid_len;
		}
	}

	/* Unaligned interior tail beat (1..15B strictly < bo->size): preserve trailing bytes. */
	if (rem > 0ULL) {
		rc = npu_pci_xfer_partial_beat(nd, priv, bo, ext, cur,
					       0u, (u32)rem, is_h2c);
		if (rc)
			return rc;
	}

	if (is_h2c && ext->is_ring_hint)
		atomic64_add((s64)len, &priv->ring_h2c_bytes);
	atomic64_add((s64)len, &priv->staging_bytes);
	if (ext->staging_used)
		atomic64_inc(&priv->staging_reuse_hits);
	else
		ext->staging_used = true;

	return 0;
}

static int npu_pci_run_dma(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len,
			   bool is_h2c)
{
	struct npu_pci_priv *priv = nd->bus_priv;
	struct npu_pci_bo_ext *ext;
	u64 end;
	int rc;

	if (!bo || len == 0ULL)
		return 0;
	if (bo->flags & NPU_BO_FLAG_DEVICE_ONLY)
		return 0;
	if (!priv || READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev))
		return -ENODEV;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;

	if (check_add_overflow(off, len, &end) || end > bo->alloc_size)
		return -EINVAL;

	mutex_lock(&priv->bo_lock);
	ext = xa_load(&priv->bo_xa, npu_pci_bo_key(bo));
	if (!ext || !ext->dma_mapped || !ext->sgt.sgl) {
		mutex_unlock(&priv->bo_lock);
		return -EINVAL;
	}
	mutex_unlock(&priv->bo_lock);

	/*
	 * Lock order: `sync_lock` (per BO) -> `h2c_lock` -> `c2h_lock`. `bo_lock` is never held while
	 * waiting for `sync_lock` here (only `npu_pci_remove()` nests `bo_lock` -> `sync_lock`, and no
	 * `sync_lock` holder ever takes `bo_lock`).
	 */
	mutex_lock(&ext->sync_lock);
	rc = npu_pci_run_dma_locked(nd, priv, bo, ext, off, len, is_h2c);
	mutex_unlock(&ext->sync_lock);
	return rc;
}

static int npu_pci_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
				   u64 off, u64 len, u32 dir)
{
	(void)dir;
	return npu_pci_run_dma(nd, bo, off, len, true);
}

static int npu_pci_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
				  u64 off, u64 len, u32 dir)
{
	(void)dir;
	return npu_pci_run_dma(nd, bo, off, len, false);
}

static void npu_pci_get_bus_telemetry(struct npu_dev *nd, struct npu_bus_telemetry *out)
{
	struct npu_pci_priv *priv = nd ? nd->bus_priv : NULL;

	if (!out)
		return;
	out->h2c_bytes = priv ? (u64)atomic64_read(&priv->h2c_bytes) : 0ULL;
	out->c2h_bytes = priv ? (u64)atomic64_read(&priv->c2h_bytes) : 0ULL;
}

/* UAPI v4 PCIe BO_WRITE / BO_READ (Pinned User Pages <-> VRAM DMA) ----------------------------- */

static bool npu_pci_sgt_range_is_16b_aligned(const struct sg_table *sgt,
					     u64 start_off, u64 len)
{
	struct scatterlist *sg;
	unsigned int sg_idx = 0u;
	u64 sg_off = start_off;
	u64 rem = len;

	if (!sgt || !sgt->sgl || sgt->nents == 0u)
		return false;
	if (len == 0ULL)
		return true;
	if ((len & 15ULL) != 0ULL)
		return false;

	sg = sgt->sgl;
	while (sg && sg_idx < sgt->nents && sg_off >= (u64)sg_dma_len(sg)) {
		sg_off -= (u64)sg_dma_len(sg);
		sg = sg_next(sg);
		sg_idx++;
	}

	while (rem > 0ULL) {
		u64 sg_len;
		u64 sg_rem;
		u64 daddr;
		u64 chunk;

		if (!sg || sg_idx >= sgt->nents)
			return false;
		sg_len = (u64)sg_dma_len(sg);
		if (sg_off >= sg_len) {
			sg = sg_next(sg);
			sg_idx++;
			sg_off = 0ULL;
			continue;
		}

		sg_rem = sg_len - sg_off;
		daddr  = (u64)sg_dma_address(sg) + sg_off;
		chunk  = npu_dma_4k_chunk_len(daddr, min_t(u64, rem, sg_rem));
		if (chunk == 0ULL || ((daddr | chunk) & 15ULL) != 0ULL)
			return false;

		rem    -= chunk;
		sg_off += chunk;
		if (sg_off >= sg_len) {
			sg = sg_next(sg);
			sg_idx++;
			sg_off = 0ULL;
		}
	}

	return true;
}

static int npu_pci_run_dma_user_sg(struct npu_dev *nd, struct npu_pci_priv *priv,
				   struct sg_table *sgt, u64 sgt_start_off,
				   u64 vram_addr, u64 len, bool is_h2c)
{
	struct scatterlist *sg;
	unsigned int sg_idx = 0u;
	u64 sg_off = sgt_start_off;
	u64 rem = len;
	u64 vram_pos = vram_addr;
	struct mutex *lock;
	struct npu_pci_dma_chunk *chunks;
	bool enforce_32bit = (priv->dma_addr_bits == 32u);
	int rc = 0;

	if (len == 0ULL)
		return 0;
	if (!sgt || !sgt->sgl || sgt->nents == 0u)
		return -EINVAL;
	if ((vram_addr & 15ULL) != 0ULL || (len & 15ULL) != 0ULL)
		return -EINVAL;

	sg = sgt->sgl;
	while (sg && sg_idx < sgt->nents && sg_off >= (u64)sg_dma_len(sg)) {
		sg_off -= (u64)sg_dma_len(sg);
		sg = sg_next(sg);
		sg_idx++;
	}

	lock   = is_h2c ? &priv->h2c_lock : &priv->c2h_lock;
	chunks = is_h2c ? priv->h2c_chunks : priv->c2h_chunks;

	mutex_lock(lock);
	while (rem > 0ULL) {
		u32 n_chunks = 0u;
		u64 batch_bytes = 0ULL;

		if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
			rc = -ENODEV;
			break;
		}
		if (READ_ONCE(priv->hw_wedged)) {
			rc = -EIO;
			break;
		}

		rc = npu_pci_collect_sg_batch(&sg, &sg_idx, sgt->nents,
					      &sg_off, &rem, enforce_32bit,
					      chunks, &n_chunks, &batch_bytes);
		if (rc)
			break;

		if (is_h2c)
			rc = npu_pci_xfer_h2c_batch(priv, vram_pos, chunks,
						    n_chunks, batch_bytes);
		else
			rc = npu_pci_xfer_c2h_batch(priv, vram_pos, chunks,
						    n_chunks, batch_bytes);
		if (rc)
			break;

		vram_pos += batch_bytes;
	}
	mutex_unlock(lock);

	return rc;
}

static int npu_pci_run_dma_user_bounce(struct npu_dev *nd,
				       struct npu_pci_priv *priv,
				       struct npu_pinned_user_buf *pinned,
				       u64 buf_off, u64 vram_addr, u64 len,
				       bool is_h2c, bool *touched_out)
{
	u64 bounce_daddr;
	u64 bounce_cap;
	u64 copied = 0ULL;
	int rc = 0;

	if (len == 0ULL)
		return 0;
	if ((vram_addr & 15ULL) != 0ULL || (len & 15ULL) != 0ULL)
		return -EINVAL;
	if (!priv->bounce_cpu)
		return -ENODEV;

	bounce_daddr = (u64)priv->bounce_dma;
	if ((bounce_daddr & 15ULL) != 0ULL)
		return -EINVAL;
	bounce_cap = npu_dma_4k_chunk_len(bounce_daddr,
					  (u64)NPU_PCI_BOUNCE_BUF_SIZE) & ~15ULL;
	if (bounce_cap == 0ULL)
		return -EINVAL;
	if (priv->dma_addr_bits == 32u &&
	    (upper_32_bits(bounce_daddr) != 0u ||
	     upper_32_bits(bounce_daddr + bounce_cap - 1ULL) != 0u))
		return -EOVERFLOW;

	while (copied < len) {
		struct npu_pci_dma_chunk chunk;
		u32 clen = (u32)min_t(u64, len - copied, bounce_cap);

		chunk.dma_addr = bounce_daddr;
		chunk.len      = clen;

		if (is_h2c) {
			/* Strict lock order: `h2c_lock` before `c2h_lock` protects `bounce_cpu`. */
			mutex_lock(&priv->h2c_lock);
			mutex_lock(&priv->c2h_lock);
			if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
				rc = -ENODEV;
			} else if (READ_ONCE(priv->hw_wedged)) {
				rc = -EIO;
			} else {
				rc = npu_user_pages_copy_from_pinned(
					pinned, buf_off + copied,
					priv->bounce_cpu, (size_t)clen);
				if (rc == 0) {
					dma_wmb();
					rc = npu_pci_xfer_h2c_batch(
						priv, vram_addr + copied,
						&chunk, 1u, (u64)clen);
				}
			}
			mutex_unlock(&priv->c2h_lock);
			mutex_unlock(&priv->h2c_lock);
		} else {
			mutex_lock(&priv->c2h_lock);
			if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
				rc = -ENODEV;
			} else if (READ_ONCE(priv->hw_wedged)) {
				rc = -EIO;
			} else {
				rc = npu_pci_xfer_c2h_batch(
					priv, vram_addr + copied,
					&chunk, 1u, (u64)clen);
				if (rc == 0) {
					dma_rmb();
					if (touched_out)
						*touched_out = true;
					rc = npu_user_pages_copy_to_pinned(
						pinned, buf_off + copied,
						priv->bounce_cpu, (size_t)clen);
				}
			}
			mutex_unlock(&priv->c2h_lock);
		}
		if (rc)
			return rc;

		copied += (u64)clen;
		if (copied < len)
			cond_resched();
	}

	return 0;
}

static int npu_pci_xfer_user_partial_beat(struct npu_dev *nd,
					  struct npu_pci_priv *priv,
					  struct npu_bo *bo,
					  struct npu_pinned_user_buf *pinned,
					  u64 buf_off, u64 beat_base,
					  u32 in_beat_off, u32 slice_len,
					  bool is_h2c, bool *touched_out)
{
	struct npu_pci_dma_chunk chunk;
	u8 tmp[NPU_DMA_BEAT_BYTES];
	u64 bounce_daddr;
	u64 vram_beat;
	int rc;

	if (!priv->bounce_cpu)
		return -ENODEV;
	if (slice_len == 0u || slice_len >= NPU_DMA_BEAT_BYTES ||
	    in_beat_off >= NPU_DMA_BEAT_BYTES ||
	    slice_len > (NPU_DMA_BEAT_BYTES - in_beat_off))
		return -EINVAL;
	if ((beat_base & 15ULL) != 0ULL)
		return -EINVAL;
	if (beat_base > bo->alloc_size ||
	    (bo->alloc_size - beat_base) < (u64)NPU_DMA_BEAT_BYTES)
		return -EINVAL;

	bounce_daddr = (u64)priv->bounce_dma;
	if ((bounce_daddr & 15ULL) != 0ULL ||
	    npu_dma_4k_chunk_len(bounce_daddr, (u64)NPU_DMA_BEAT_BYTES) <
	    (u64)NPU_DMA_BEAT_BYTES)
		return -EINVAL;
	if (priv->dma_addr_bits == 32u &&
	    (upper_32_bits(bounce_daddr) != 0u ||
	     upper_32_bits(bounce_daddr + (u64)NPU_DMA_BEAT_BYTES - 1ULL) != 0u))
		return -EOVERFLOW;

	chunk.dma_addr = bounce_daddr;
	chunk.len      = NPU_DMA_BEAT_BYTES;
	vram_beat      = bo->dev_addr + beat_base;

	if (!is_h2c) {
		mutex_lock(&priv->c2h_lock);
		if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
			rc = -ENODEV;
		} else if (READ_ONCE(priv->hw_wedged)) {
			rc = -EIO;
		} else {
			rc = npu_pci_xfer_c2h_batch(priv, vram_beat, &chunk, 1u,
						    (u64)NPU_DMA_BEAT_BYTES);
			if (rc == 0) {
				dma_rmb();
				memcpy(tmp, priv->bounce_cpu, NPU_DMA_BEAT_BYTES);
			}
		}
		mutex_unlock(&priv->c2h_lock);
		if (rc)
			return rc;
		if (touched_out)
			*touched_out = true;
		return npu_user_pages_copy_partial_beat(pinned, buf_off, tmp,
							in_beat_off, slice_len, true);
	}

	memset(tmp, 0, sizeof(tmp));
	rc = npu_user_pages_copy_partial_beat(pinned, buf_off, tmp,
					      in_beat_off, slice_len, false);
	if (rc)
		return rc;

	/* Strict lock order: `h2c_lock` before `c2h_lock` across the entire driver. */
	mutex_lock(&priv->h2c_lock);
	mutex_lock(&priv->c2h_lock);
	if (READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev)) {
		rc = -ENODEV;
	} else if (READ_ONCE(priv->hw_wedged)) {
		rc = -EIO;
	} else {
		rc = npu_pci_xfer_c2h_batch(priv, vram_beat, &chunk, 1u,
					    (u64)NPU_DMA_BEAT_BYTES);
		if (rc == 0) {
			dma_rmb();
			memcpy((u8 *)priv->bounce_cpu + in_beat_off,
			       tmp + in_beat_off, slice_len);
			dma_wmb();
			rc = npu_pci_xfer_h2c_batch(priv, vram_beat, &chunk, 1u,
						    (u64)NPU_DMA_BEAT_BYTES);
		}
	}
	mutex_unlock(&priv->c2h_lock);
	mutex_unlock(&priv->h2c_lock);
	return rc;
}

static int npu_pci_bo_rw_device_only_window(struct npu_dev *nd,
					    struct npu_pci_priv *priv,
					    struct npu_bo *bo,
					    u64 bo_offset,
					    unsigned long user_addr,
					    u64 size,
					    bool is_h2c)
{
	struct npu_pinned_user_buf pinned;
	struct npu_dma_beat_split split;
	bool enforce_32bit = (priv->dma_addr_bits == 32u);
	bool touched_user_pages = false;
	int rc;

	rc = npu_dma_split_partial_beats(bo_offset, size, &split);
	if (rc)
		return rc;

	/*
	 * Conditional FOLL_WRITE: `write_to_user` is false for H2C (`bo_write_from_user`)
	 * and true for C2H (`bo_read_to_user`). Enforce 32-bit DMA mask when configured.
	 */
	rc = npu_user_pages_pin(nd->dev, user_addr, size, !is_h2c,
				enforce_32bit, &pinned);
	if (rc)
		return rc;

	if (!enforce_32bit) {
		rc = npu_sgtable_check_dma_mask(&pinned.sgt, 64u);
		if (rc)
			goto out_unpin;
	}

	if (is_h2c) {
		if (split.head_len > 0u) {
			rc = npu_pci_xfer_user_partial_beat(
				nd, priv, bo, &pinned, 0ULL,
				split.head_off & ~15ULL,
				(u32)(split.head_off & 15ULL),
				split.head_len, true, NULL);
			if (rc)
				goto out_unpin;
		}

		if (split.mid_len > 0ULL) {
			u64 mid_buf_off = (u64)split.head_len;
			u64 mid_vram = bo->dev_addr + split.mid_off;

			if (npu_pci_sgt_range_is_16b_aligned(&pinned.sgt,
							     mid_buf_off,
							     split.mid_len)) {
				rc = npu_pci_run_dma_user_sg(
					nd, priv, &pinned.sgt, mid_buf_off,
					mid_vram, split.mid_len, true);
			} else {
				rc = npu_pci_run_dma_user_bounce(
					nd, priv, &pinned, mid_buf_off,
					mid_vram, split.mid_len, true, NULL);
			}
			if (rc)
				goto out_unpin;
		}

		if (split.tail_len > 0u) {
			rc = npu_pci_xfer_user_partial_beat(
				nd, priv, bo, &pinned,
				(u64)split.head_len + split.mid_len,
				split.tail_off, 0u, split.tail_len, true, NULL);
			if (rc)
				goto out_unpin;
		}
	} else {
		bool direct_mid = (split.mid_len > 0ULL) &&
				  npu_pci_sgt_range_is_16b_aligned(
					  &pinned.sgt, (u64)split.head_len,
					  split.mid_len);
		unsigned long unmap_attrs = direct_mid ? 0UL : DMA_ATTR_SKIP_CPU_SYNC;

		/*
		 * For C2H (`DMA_FROM_DEVICE`), execute direct SG DMA for the aligned
		 * middle body before unmapping `pinned.sgt`, then unmap `pinned.sgt`
		 * BEFORE any CPU `kmap_local_page()` writes so SWIOTLB / non-coherent
		 * `dma_unmap_sgtable()` never overwrites CPU-copied partial/staged bytes.
		 */
		rc = 0;
		if (direct_mid) {
			touched_user_pages = true;
			rc = npu_pci_run_dma_user_sg(
				nd, priv, &pinned.sgt, (u64)split.head_len,
				bo->dev_addr + split.mid_off, split.mid_len, false);
		}

		if (pinned.dma_mapped && pinned.dev) {
			dma_unmap_sgtable(pinned.dev, &pinned.sgt,
					  pinned.dma_dir, unmap_attrs);
			pinned.dma_mapped = false;
		}
		if (rc)
			goto out_unpin;

		if (split.head_len > 0u) {
			rc = npu_pci_xfer_user_partial_beat(
				nd, priv, bo, &pinned, 0ULL,
				split.head_off & ~15ULL,
				(u32)(split.head_off & 15ULL),
				split.head_len, false, &touched_user_pages);
			if (rc)
				goto out_unpin;
		}

		if (split.mid_len > 0ULL && !direct_mid) {
			rc = npu_pci_run_dma_user_bounce(
				nd, priv, &pinned, (u64)split.head_len,
				bo->dev_addr + split.mid_off, split.mid_len,
				false, &touched_user_pages);
			if (rc)
				goto out_unpin;
		}

		if (split.tail_len > 0u) {
			rc = npu_pci_xfer_user_partial_beat(
				nd, priv, bo, &pinned,
				(u64)split.head_len + split.mid_len,
				split.tail_off, 0u, split.tail_len,
				false, &touched_user_pages);
			if (rc)
				goto out_unpin;
		}
	}

out_unpin:
	npu_user_pages_unpin(&pinned, touched_user_pages);
	return rc;
}

static int npu_pci_copy_pinned_ext_pages(struct npu_pci_bo_ext *ext,
					 u64 bo_offset,
					 struct npu_pinned_user_buf *pinned,
					 u64 size, bool to_ext)
{
	u64 copied = 0ULL;

	while (copied < size) {
		u64 pos = bo_offset + copied;
		u64 pg_idx64 = pos >> PAGE_SHIFT;
		unsigned int pg_off = (unsigned int)(pos & ((u64)PAGE_SIZE - 1ULL));
		size_t chunk = (size_t)min_t(u64, size - copied,
					     (u64)PAGE_SIZE - (u64)pg_off);
		struct page *pg;
		u8 *kaddr;
		int rc;

		if (pg_idx64 >= (u64)ext->n_pages)
			return -EINVAL;
		pg = ext->pages[pg_idx64];
		if (!pg)
			return -EINVAL;

		kaddr = (u8 *)kmap_local_page(pg);
		if (!kaddr)
			return -EFAULT;

		if (to_ext) {
			rc = npu_user_pages_copy_from_pinned(pinned, copied,
							     kaddr + pg_off, chunk);
			if (rc == 0)
				flush_dcache_page(pg);
		} else {
			rc = npu_user_pages_copy_to_pinned(pinned, copied,
							   kaddr + pg_off, chunk);
		}
		kunmap_local(kaddr);
		if (rc)
			return rc;
		copied += (u64)chunk;
	}

	return 0;
}

static int npu_pci_bo_rw_host_visible_window(struct npu_dev *nd,
					     struct npu_pci_priv *priv,
					     struct npu_bo *bo,
					     struct npu_pci_bo_ext *ext,
					     u64 bo_offset,
					     unsigned long user_addr,
					     u64 size,
					     bool is_h2c)
{
	struct npu_pinned_user_buf pinned;
	bool touched_user_pages = false;
	int rc;

	/*
	 * Pin user pages with conditional FOLL_WRITE (`!is_h2c`); DMA uses `ext->sgt`
	 * (already DMA-mapped and 32-bit-checked inside `npu_pci_run_dma_locked`),
	 * keeping host staging pages and device VRAM mutually consistent.
	 */
	rc = npu_user_pages_pin(NULL, user_addr, size, !is_h2c, false, &pinned);
	if (rc)
		return rc;

	mutex_lock(&ext->sync_lock);
	if (!ext->dma_mapped) {
		rc = -ENODEV;
	} else if (READ_ONCE(priv->hw_wedged)) {
		rc = -EIO;
	} else if (is_h2c) {
		rc = npu_pci_copy_pinned_ext_pages(ext, bo_offset, &pinned, size, true);
		if (rc == 0)
			rc = npu_pci_run_dma_locked(nd, priv, bo, ext, bo_offset, size, true);
	} else {
		rc = npu_pci_run_dma_locked(nd, priv, bo, ext, bo_offset, size, false);
		if (rc == 0) {
			touched_user_pages = true;
			rc = npu_pci_copy_pinned_ext_pages(ext, bo_offset, &pinned, size, false);
		}
	}
	mutex_unlock(&ext->sync_lock);

	npu_user_pages_unpin(&pinned, touched_user_pages);
	return rc;
}

static int npu_pci_bo_rw_common(struct npu_dev *nd, struct npu_bo *bo,
				u64 bo_offset, unsigned long user_addr,
				u64 size, bool is_h2c)
{
	struct npu_pci_priv *priv = nd ? nd->bus_priv : NULL;
	struct npu_pci_bo_ext *ext = NULL;
	bool is_device_only;
	u64 bo_end;
	unsigned long u_end;
	u64 done = 0ULL;
	int rc = 0;

	if (!nd || !bo || user_addr == 0UL || size == 0ULL)
		return -EINVAL;
	if (!priv || READ_ONCE(nd->unregistered) || !pci_device_is_present(priv->pdev))
		return -ENODEV;
	if (READ_ONCE(priv->hw_wedged))
		return -EIO;
	if (bo->dev_addr == LITENPU_DEV_ADDR_INVALID)
		return -EINVAL;
	if (bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR ||
	    bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF)
		return -EOPNOTSUPP;
	if (check_add_overflow(bo_offset, size, &bo_end) ||
	    bo_end > bo->size || bo_end > bo->alloc_size)
		return -EINVAL;
	if (size > (u64)ULONG_MAX ||
	    check_add_overflow(user_addr, (unsigned long)size, &u_end))
		return -EINVAL;

	is_device_only = ((bo->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u) ||
			 (bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY);

	if (!is_device_only) {
		mutex_lock(&priv->bo_lock);
		ext = xa_load(&priv->bo_xa, npu_pci_bo_key(bo));
		mutex_unlock(&priv->bo_lock);
		if (!ext || !ext->pages || ext->n_pages == 0u)
			return -EINVAL;
	}

	while (done < size) {
		u64 cur_bo_off = bo_offset + done;
		u64 rem = size - done;
		u64 win_len = rem;

		if (win_len > NPU_PCI_USER_RW_WINDOW_BYTES)
			win_len = NPU_PCI_USER_RW_WINDOW_BYTES - (cur_bo_off & 15ULL);

		if (is_device_only) {
			rc = npu_pci_bo_rw_device_only_window(
				nd, priv, bo, cur_bo_off,
				user_addr + (unsigned long)done, win_len, is_h2c);
		} else {
			rc = npu_pci_bo_rw_host_visible_window(
				nd, priv, bo, ext, cur_bo_off,
				user_addr + (unsigned long)done, win_len, is_h2c);
		}
		if (rc)
			return rc;

		done += win_len;
		if (done < size)
			cond_resched();
	}

	return 0;
}

static int npu_pci_bo_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
				      u64 bo_offset, const void __user *user_ptr,
				      u64 size)
{
	return npu_pci_bo_rw_common(nd, bo, bo_offset, (unsigned long)user_ptr,
				    size, true);
}

static int npu_pci_bo_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
				   u64 bo_offset, void __user *user_ptr,
				   u64 size)
{
	return npu_pci_bo_rw_common(nd, bo, bo_offset, (unsigned long)user_ptr,
				    size, false);
}

static bool npu_pci_can_dmabuf_export(const struct npu_dev *nd,
				      const struct npu_bo *bo)
{
	(void)nd;
	(void)bo;
	/* ADR-0019 §4: discrete PCIe VRAM export is strictly forbidden. */
	return false;
}

static bool npu_pci_can_dmabuf_import(const struct npu_dev *nd)
{
	(void)nd;
	/* ADR-0019 §4: discrete PCIe VRAM dma-buf import is unsupported. */
	return false;
}

static void npu_pci_query_transport_caps(const struct npu_dev *nd,
					 struct npu_transport_caps *out)
{
	(void)nd;
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	out->default_mem_kind      = NPU_MEM_KIND_VRAM;
	out->device_local          = true;
	out->supports_carveout     = false;
	out->supports_cma          = false;
	out->supports_dma_coherent = false;
	out->supports_vram         = true;
	out->can_import_userptr    = false;
	out->can_dmabuf_export     = false;
	out->can_dmabuf_import     = false;
}

static const struct npu_transport_ops npu_pci_transport_ops = {
	.name                 = "npu-pci",
	.reg_read32           = npu_pci_reg_read32,
	.reg_write32          = npu_pci_reg_write32,
	.bo_alloc             = npu_pci_bo_alloc,
	.bo_free              = npu_pci_bo_free,
	.bo_mmap              = npu_pci_bo_mmap,
	.prep_for_device      = npu_pci_prep_for_device,
	.finish_for_cpu       = npu_pci_finish_for_cpu,
	.get_dma_phys_offset  = npu_pci_get_dma_phys_offset,
	.dev_release          = npu_pci_dev_release,
	.bus_type             = NPU_BUS_TYPE_PCI,
	.get_bus_telemetry    = npu_pci_get_bus_telemetry,
	.bo_write_from_user   = npu_pci_bo_write_from_user,
	.bo_read_to_user      = npu_pci_bo_read_to_user,
	.can_dmabuf_export    = npu_pci_can_dmabuf_export,
	.can_dmabuf_import    = npu_pci_can_dmabuf_import,
	.query_transport_caps = npu_pci_query_transport_caps,
};

/* MSI Interrupt Handler ------------------------------------------------------------------------ */

static irqreturn_t npu_pci_irq_handler(int irq, void *dev_id)
{
	struct npu_dev *nd = dev_id;
	struct npu_pci_priv *priv = nd ? nd->bus_priv : NULL;
	bool any_handled = false;
	u32 iter;

	(void)irq;
	if (!priv || !priv->bar0)
		return IRQ_NONE;

	for (iter = 0u; iter < NPU_PCI_MSI_ISR_MAX_ITERS; ++iter) {
		u32 vec = npu_pci_rd(priv, NPU_PCI_MSI_VECTOR);
		u32 c;

		if (vec == 0u || vec == 0xFFFFFFFFu)
			break;

		npu_pci_wr(priv, NPU_PCI_MSI_CLEAR, vec);
		any_handled = true;

		for (c = 0u; c < nd->num_cores; ++c) {
			if (vec & BIT(c))
				npu_core_handle_irq(nd, c);
		}
		if (vec & BIT(nd->num_cores))
			complete(&priv->h2c_done);
		if (vec & BIT(nd->num_cores + 1u))
			complete(&priv->c2h_done);
	}

	return any_handled ? IRQ_HANDLED : IRQ_NONE;
}

/* Hardware Probe, Boot ROM Handoff & Clean Reset ----------------------------------------------- */

static u32 npu_pci_core_bar_off(u32 core_id)
{
	return (core_id == 0u) ?
	       NPU_PCI_CORE0_BASE :
	       (NPU_PCI_CORE1_BASE + ((core_id - 1u) * NPU_PCI_CORE_STRIDE));
}

static bool npu_pci_bank_valid(void __iomem *base, bool require_local)
{
	u32 caps0 = ioread32(base + LITENPU_REG_CAPS0);
	u32 caps1 = ioread32(base + LITENPU_REG_CAPS1);
	u32 topo  = ioread32(base + LITENPU_REG_TOPOLOGY_INFO);
	u32 abi;
	u32 simd_k;
	u32 lanes_n;
	u32 dma_b;
	u32 tm;
	u32 tn;
	u32 tk;

	if (caps0 == 0u || caps0 == 0xFFFFFFFFu)
		return false;

	abi     = (caps0 >> LITENPU_CAPS0_ABI_VERSION_SHIFT) & LITENPU_CAPS0_FIELD_MASK;
	simd_k  = (caps0 >> LITENPU_CAPS0_SIMD_K_SHIFT)      & LITENPU_CAPS0_FIELD_MASK;
	lanes_n = (caps0 >> LITENPU_CAPS0_LANES_N_SHIFT)     & LITENPU_CAPS0_FIELD_MASK;
	dma_b   = (caps0 >> LITENPU_CAPS0_DMA_BYTES_SHIFT)   & LITENPU_CAPS0_FIELD_MASK;

	tm = (caps1 >> LITENPU_CAPS1_TILE_M_SHIFT) & LITENPU_CAPS1_FIELD_MASK;
	tn = (caps1 >> LITENPU_CAPS1_TILE_N_SHIFT) & LITENPU_CAPS1_FIELD_MASK;
	tk = (caps1 >> LITENPU_CAPS1_TILE_K_SHIFT) & LITENPU_CAPS1_FIELD_MASK;

	if (abi != LITENPU_ABI_VERSION)
		return false;
	if (dma_b < 4u || dma_b > 64u || !is_power_of_2(dma_b))
		return false;
	if (simd_k == 0u || lanes_n == 0u || tm == 0u || tn == 0u || tk == 0u)
		return false;
	if (require_local && (topo & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) == 0u)
		return false;

	return true;
}

static int npu_pci_wait_boot_rom(struct npu_pci_priv *priv)
{
	struct device *dev = &priv->pdev->dev;
	u32 waited_ms = 0u;
	u32 magic;

	for (;;) {
		magic = npu_pci_rd(priv, NPU_PCI_CTRL_SCRATCH);
		if (magic != NPU_PCI_BOOT_MAGIC_BOOTING)
			break;
		if (waited_ms >= NPU_PCI_BOOT_TIMEOUT_MS) {
			dev_err(dev, "Boot ROM timed out still reporting LNB0 (0x%08x)\n", magic);
			return -ETIMEDOUT;
		}
		msleep(NPU_PCI_BOOT_POLL_MS);
		waited_ms += NPU_PCI_BOOT_POLL_MS;
	}

	if (magic == 0xFFFFFFFFu) {
		dev_err(dev, "BAR0 MMIO unresponsive (ctrl_scratch=0xffffffff)\n");
		return -ENODEV;
	}

	if (magic == NPU_PCI_BOOT_MAGIC_DDR_ERR || magic == NPU_PCI_BOOT_MAGIC_ST_ERR) {
		dev_err(dev, "Boot ROM reported hardware self-test failure magic=0x%08x\n", magic);
		return -EIO;
	}

	if (magic == NPU_PCI_BOOT_MAGIC_READY)
		dev_info(dev, "Boot ROM ready magic=0x%08x\n", magic);
	else
		dev_warn(dev, "unrecognized ctrl_scratch magic=0x%08x, verifying CAPS0\n", magic);

	return 0;
}

/* Returns `-ETIMEDOUT` when a LitePCIe DMA engine never drains (device then fenced via `hw_wedged`). */
static int npu_pci_reset_hw(struct npu_dev *nd, struct npu_pci_priv *priv)
{
	int rc = 0;
	int ret;
	u32 c;

	if (!pci_device_is_present(priv->pdev))
		return 0;

	npu_pci_wr(priv, NPU_PCI_MSI_ENABLE, 0u);
	npu_pci_wr(priv, NPU_PCI_MSI_CLEAR, 0xFFFFFFFFu);

	for (c = 0u; c < nd->num_cores; ++c) {
		u32 poll;

		npu_pci_reg_write32(nd, c, LITENPU_REG_IRQ_ENABLE, 0u);
		if (!npu_core_cycles_guarded_reg_write(
			    nd, c, LITENPU_REG_CMDQ_CTRL, LITENPU_CMDQ_CTRL_ABORT))
			npu_pci_reg_write32(nd, c, LITENPU_REG_CMDQ_CTRL,
					    LITENPU_CMDQ_CTRL_ABORT);
		if (!npu_core_cycles_guarded_reg_write(
			    nd, c, LITENPU_REG_CTRL, LITENPU_CTRL_SOFT_RESET))
			npu_pci_reg_write32(nd, c, LITENPU_REG_CTRL,
					    LITENPU_CTRL_SOFT_RESET);

		for (poll = 0u; poll < 1000u; ++poll) {
			u32 st  = npu_pci_reg_read32(nd, c, LITENPU_REG_STATUS);
			u32 qst = npu_pci_reg_read32(nd, c, LITENPU_REG_CMDQ_STATUS);

			if ((st & LITENPU_STATUS_BUSY) == 0u &&
			    (qst & LITENPU_CMDQ_STATUS_BUSY) == 0u &&
			    (qst & LITENPU_CMDQ_STATUS_IDLE) != 0u)
				break;
			udelay(10);
		}
		npu_pci_reg_write32(nd, c, LITENPU_REG_IRQ_STATUS, LITENPU_IRQ_ALL_MASK);
	}

	npu_pci_vdma_abort_drain(priv, NPU_PCI_VDMA_H2C_CTRL, NPU_PCI_VDMA_H2C_STATUS);
	npu_pci_vdma_abort_drain(priv, NPU_PCI_VDMA_C2H_CTRL, NPU_PCI_VDMA_C2H_STATUS);

	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_LO, 0u);
	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_HI, 0u);
	npu_pci_wr(priv, NPU_PCI_VDMA_H2C_LEN, 0u);
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_LO, 0u);
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_HI, 0u);
	npu_pci_wr(priv, NPU_PCI_VDMA_C2H_LEN, 0u);

	ret = npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_WRITER_BASE, "reset-C2H");
	if (ret == -ETIMEDOUT)
		rc = ret;
	npu_pci_wr(priv, NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_LOOP_PROG_N, 0u);
	npu_pci_wr(priv, NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET, 1u);

	ret = npu_pci_dma0_wait_idle(priv, NPU_PCI_DMA0_READER_BASE, "reset-H2C");
	if (ret == -ETIMEDOUT)
		rc = ret;
	npu_pci_wr(priv, NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_LOOP_PROG_N, 0u);
	npu_pci_wr(priv, NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET, 1u);

	npu_pci_wr(priv, NPU_PCI_MSI_CLEAR, 0xFFFFFFFFu);
	return rc;
}

static void npu_pci_free_dma_bufs(struct device *dev, struct npu_pci_priv *priv)
{
	if (!priv)
		return;
	if (priv->zero_cpu) {
		dma_free_coherent(dev, NPU_PCI_ZERO_PAGE_SIZE, priv->zero_cpu, priv->zero_dma);
		priv->zero_cpu = NULL;
		priv->zero_dma = 0;
	}
	if (priv->bounce_cpu) {
		dma_free_coherent(dev, NPU_PCI_BOUNCE_BUF_SIZE, priv->bounce_cpu, priv->bounce_dma);
		priv->bounce_cpu = NULL;
		priv->bounce_dma = 0;
	}
}

static int npu_pci_probe(struct pci_dev *pdev, const struct pci_device_id *ent)
{
	struct device *dev = &pdev->dev;
	struct npu_pci_priv *priv;
	struct npu_dev *nd;
	void __iomem *core0_base;
	u32 topo0;
	u32 vram_lo;
	u32 vram_hi;
	u64 vram_bytes;
	u32 c;
	int rc;

	(void)ent;

	if (dma_addr_bits != 32u && dma_addr_bits != 64u) {
		dev_err(dev, "invalid dma_addr_bits=%u (must be 32 or 64)\n", dma_addr_bits);
		return -EINVAL;
	}

	rc = pci_enable_device(pdev);
	if (rc) {
		dev_err(dev, "pci_enable_device failed: %d\n", rc);
		return rc;
	}

	if (!(pci_resource_flags(pdev, 0) & IORESOURCE_MEM) ||
	    pci_resource_len(pdev, 0) < NPU_PCI_BAR0_MAP_SIZE) {
		dev_err(dev, "invalid BAR0 resource (flags=0x%lx len=0x%llx)\n",
			pci_resource_flags(pdev, 0),
			(unsigned long long)pci_resource_len(pdev, 0));
		rc = -ENODEV;
		goto err_disable;
	}

	rc = pci_request_region(pdev, 0, "litenpu");
	if (rc) {
		dev_err(dev, "pci_request_region(BAR0) failed: %d\n", rc);
		goto err_disable;
	}

	if (dma_addr_bits == 32u) {
		rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
		if (rc) {
			dev_err(dev, "dma_set_mask_and_coherent(32) failed: %d\n", rc);
			goto err_region;
		}
	} else {
		rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(64));
		if (rc) {
			rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
			if (rc) {
				dev_err(dev, "dma_set_mask_and_coherent failed: %d\n", rc);
				goto err_region;
			}
		}
	}

	pci_set_master(pdev);

	priv = kzalloc(sizeof(*priv), GFP_KERNEL);
	if (!priv) {
		rc = -ENOMEM;
		goto err_region;
	}
	priv->pdev          = pdev;
	priv->dma_addr_bits = dma_addr_bits;
	atomic64_set(&priv->h2c_bytes, 0);
	atomic64_set(&priv->c2h_bytes, 0);
	atomic64_set(&priv->scrub_batches, 0);
	atomic64_set(&priv->dma_table_reloads, 0);
	atomic64_set(&priv->ring_h2c_bytes, 0);
	atomic64_set(&priv->staging_reuse_hits, 0);
	atomic64_set(&priv->staging_bytes, 0);
	spin_lock_init(&priv->stats_lock);
	priv->dma_max_transfer_bytes = 0ULL;
	xa_init(&priv->bo_xa);
	mutex_init(&priv->bo_lock);
	mutex_init(&priv->h2c_lock);
	mutex_init(&priv->c2h_lock);
	init_completion(&priv->h2c_done);
	init_completion(&priv->c2h_done);

	priv->bar0 = pci_iomap(pdev, 0, NPU_PCI_BAR0_MAP_SIZE);
	if (!priv->bar0) {
		dev_err(dev, "pci_iomap(BAR0, 0x%lx) failed\n", NPU_PCI_BAR0_MAP_SIZE);
		rc = -ENOMEM;
		goto err_free_priv;
	}

	nd = npu_dev_alloc(dev);
	if (!nd) {
		rc = -ENOMEM;
		goto err_iounmap;
	}

	nd->transport = &npu_pci_transport_ops;
	nd->bus_priv  = priv;
	spin_lock_init(&nd->irq_lock);
	init_waitqueue_head(&nd->irq_wq);
	atomic_set(&nd->irq_seq, 0);
	atomic_set(&nd->irq_pending_mask, 0);
	pci_set_drvdata(pdev, nd);

	rc = npu_pci_wait_boot_rom(priv);
	if (rc)
		goto err_put_nd;

	core0_base = priv->bar0 + NPU_PCI_CORE0_BASE;
	if (!npu_pci_bank_valid(core0_base, true)) {
		dev_err(dev, "core0 CAPS0/TOPOLOGY_INFO validation failed (caps0=0x%08x topo=0x%08x)\n",
			ioread32(core0_base + LITENPU_REG_CAPS0),
			ioread32(core0_base + LITENPU_REG_TOPOLOGY_INFO));
		rc = -ENODEV;
		goto err_put_nd;
	}

	nd->cores[0].csr_base = core0_base;
	nd->cores[0].nd       = nd;
	nd->cores[0].core_id  = 0u;
	nd->num_cores         = 1u;

	for (c = 1u; c < LITENPU_MAX_CORES; ++c) {
		u32 off = npu_pci_core_bar_off(c);
		void __iomem *base;

		if ((unsigned long)off + LITENPU_REG_BANK_BYTES > NPU_PCI_BAR0_MAP_SIZE)
			break;
		base = priv->bar0 + off;
		if (!npu_pci_bank_valid(base, false))
			break;

		nd->cores[c].csr_base = base;
		nd->cores[c].nd       = nd;
		nd->cores[c].core_id  = c;
		nd->num_cores++;
	}

	topo0      = npu_pci_reg_read32(nd, 0u, LITENPU_REG_TOPOLOGY_INFO);
	vram_lo    = npu_pci_reg_read32(nd, 0u, LITENPU_REG_VRAM_BYTES_LO);
	vram_hi    = npu_pci_reg_read32(nd, 0u, LITENPU_REG_VRAM_BYTES_HI);
	vram_bytes = ((u64)vram_hi << 32) | (u64)vram_lo;
	if (vram_bytes == 0ULL) {
		dev_err(dev, "core0 reported zero device-local VRAM capacity\n");
		rc = -ENODEV;
		goto err_put_nd;
	}

	nd->pool_phys_base      = 0ULL;
	nd->pool_size           = vram_bytes;
	nd->pool_vaddr          = NULL;
	nd->dma_phys_offset     = 0ULL;
	npu_pci_configure_mem_backend(nd);
	nd->phys_addr_bits      = (u8)((topo0 >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) &
				       LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK);
	if (nd->phys_addr_bits == 0u)
		nd->phys_addr_bits = (u8)LITENPU_PHYS_ADDR_BITS;

	priv->bounce_cpu = dma_alloc_coherent(dev, NPU_PCI_BOUNCE_BUF_SIZE,
					      &priv->bounce_dma, GFP_KERNEL);
	if (!priv->bounce_cpu) {
		rc = -ENOMEM;
		goto err_put_nd;
	}
	priv->zero_cpu = dma_alloc_coherent(dev, NPU_PCI_ZERO_PAGE_SIZE,
					    &priv->zero_dma, GFP_KERNEL);
	if (!priv->zero_cpu) {
		rc = -ENOMEM;
		goto err_free_dma;
	}
	memset(priv->bounce_cpu, 0, NPU_PCI_BOUNCE_BUF_SIZE);
	memset(priv->zero_cpu, 0, NPU_PCI_ZERO_PAGE_SIZE);
	dma_wmb();

	if (priv->dma_addr_bits == 32u &&
	    (upper_32_bits((u64)priv->bounce_dma) != 0u ||
	     upper_32_bits((u64)priv->bounce_dma + NPU_PCI_BOUNCE_BUF_SIZE - 1ULL) != 0u ||
	     upper_32_bits((u64)priv->zero_dma) != 0u ||
	     upper_32_bits((u64)priv->zero_dma + NPU_PCI_ZERO_PAGE_SIZE - 1ULL) != 0u)) {
		dev_err(dev, "coherent DMA bounce/zero buffer exceeds 32-bit PCIe DMA mask\n");
		rc = -EOVERFLOW;
		goto err_free_dma;
	}

	rc = npu_pci_reset_hw(nd, priv);
	if (rc) {
		dev_err(dev, "DMA engines did not drain on probe reset: %d\n", rc);
		goto err_free_dma;
	}

	rc = pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSI);
	if (rc < 0) {
		dev_err(dev, "pci_alloc_irq_vectors(MSI) failed: %d\n", rc);
		goto err_free_dma;
	}
	priv->msi_allocated = true;
	priv->irq = pci_irq_vector(pdev, 0);
	snprintf(priv->irq_name, sizeof(priv->irq_name), "litenpu-%s", pci_name(pdev));

	rc = request_irq(priv->irq, npu_pci_irq_handler, 0, priv->irq_name, nd);
	if (rc) {
		dev_err(dev, "request_irq(%d) failed: %d\n", priv->irq, rc);
		goto err_irq_vec;
	}
	priv->irq_requested = true;
	nd->num_irqs = nd->num_cores;

	/* Enable core + H2C + C2H MSI bits before `npu_core_register()` runs CommandRing init DMA. */
	priv->msi_enable_mask = (1u << (nd->num_cores + 2u)) - 1u;
	npu_pci_wr(priv, NPU_PCI_MSI_CLEAR, 0xFFFFFFFFu);
	npu_pci_wr(priv, NPU_PCI_MSI_ENABLE, priv->msi_enable_mask);
	(void)npu_pci_rd(priv, NPU_PCI_MSI_ENABLE);

	rc = npu_core_register(nd);
	if (rc)
		goto err_irq_disable;

	return 0;

err_irq_disable:
	(void)npu_pci_reset_hw(nd, priv);
	/* Fence the endpoint off from host memory BEFORE the bounce/zero buffers are freed. */
	npu_pci_stop_bus_master(pdev);
	free_irq(priv->irq, nd);
	priv->irq_requested = false;
err_irq_vec:
	pci_free_irq_vectors(pdev);
	priv->msi_allocated = false;
err_free_dma:
	/* Idempotent: also covers error paths that reach here without passing `err_irq_disable`. */
	npu_pci_stop_bus_master(pdev);
	npu_pci_free_dma_bufs(dev, priv);
err_put_nd:
	pci_iounmap(pdev, priv->bar0);
	priv->bar0 = NULL;
	pci_set_drvdata(pdev, NULL);
	npu_dev_put(nd);
	pci_release_region(pdev, 0);
	pci_disable_device(pdev);
	return rc;

err_iounmap:
	pci_iounmap(pdev, priv->bar0);
	priv->bar0 = NULL;
err_free_priv:
	xa_destroy(&priv->bo_xa);
	mutex_destroy(&priv->bo_lock);
	mutex_destroy(&priv->c2h_lock);
	mutex_destroy(&priv->h2c_lock);
	kfree(priv);
err_region:
	pci_release_region(pdev, 0);
err_disable:
	pci_disable_device(pdev);
	return rc;
}

static void npu_pci_remove(struct pci_dev *pdev)
{
	struct npu_dev *nd = pci_get_drvdata(pdev);
	struct npu_pci_priv *priv;

	if (!nd)
		return;

	priv = nd->bus_priv;

	/* Quiesce/fail user entry points and drain scheduler before disabling HW/IRQs. */
	npu_core_unregister(nd);

	if (priv) {
		struct npu_pci_bo_ext *ext;
		unsigned long idx;

		if (pci_device_is_present(pdev) && priv->bar0)
			(void)npu_pci_reset_hw(nd, priv);

		/*
		 * Stop all bus-master DMA before any host DMA buffer is unmapped or freed: a stuck engine
		 * must not keep reading/writing pages after they return to the allocator / IOMMU.
		 */
		npu_pci_stop_bus_master(pdev);

		if (priv->irq_requested) {
			free_irq(priv->irq, nd);
			priv->irq_requested = false;
		}
		if (priv->msi_allocated) {
			pci_free_irq_vectors(pdev);
			priv->msi_allocated = false;
		}

		/*
		 * Unmap any live user BOs before `pci_disable_device()` detaches `pdev` from
		 * its IOMMU domain; late fd/VMA closes still free pages/sgt in `bo_free()`.
		 * The device is gone, so skip the CPU sync: with SWIOTLB it would copy stale bounce data
		 * over pages that user space may still have mmapped.
		 */
		mutex_lock(&priv->bo_lock);
		xa_for_each(&priv->bo_xa, idx, ext) {
			if (!ext)
				continue;
			mutex_lock(&ext->sync_lock);
			if (ext->dma_mapped) {
				dma_unmap_sgtable(nd->dev, &ext->sgt, DMA_BIDIRECTIONAL,
						  DMA_ATTR_SKIP_CPU_SYNC);
				ext->dma_mapped = false;
			}
			mutex_unlock(&ext->sync_lock);
		}
		mutex_unlock(&priv->bo_lock);

		npu_pci_free_dma_bufs(&pdev->dev, priv);

		if (priv->bar0) {
			pci_iounmap(pdev, priv->bar0);
			priv->bar0 = NULL;
		}
	}

	pci_release_region(pdev, 0);
	pci_disable_device(pdev);
	pci_set_drvdata(pdev, NULL);
	npu_dev_put(nd);
}

static void npu_pci_shutdown(struct pci_dev *pdev)
{
	struct npu_dev *nd = pci_get_drvdata(pdev);
	struct npu_pci_priv *priv;

	if (!nd)
		return;

	priv = nd->bus_priv;
	WRITE_ONCE(nd->unregistered, true);
	if (priv) {
		if (pci_device_is_present(pdev) && priv->bar0)
			(void)npu_pci_reset_hw(nd, priv);
		if (priv->irq_requested) {
			free_irq(priv->irq, nd);
			priv->irq_requested = false;
		}
		if (priv->msi_allocated) {
			pci_free_irq_vectors(pdev);
			priv->msi_allocated = false;
		}
	}
	npu_pci_stop_bus_master(pdev);
}

static const struct pci_device_id npu_pci_ids[] = {
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X8) },

	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN2_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN2_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN2_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN2_X8) },

	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN3_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN3_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN3_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_US_GEN3_X8) },

	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN2_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN2_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN2_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN2_X8) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN2_X16) },

	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN3_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN3_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN3_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN3_X8) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN3_X16) },

	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN4_X1) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN4_X2) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN4_X4) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN4_X8) },
	{ PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_USP_GEN4_X16) },
	{ 0, }
};
MODULE_DEVICE_TABLE(pci, npu_pci_ids);

struct pci_driver npu_pci_driver = {
	.name     = "litenpu",
	.id_table = npu_pci_ids,
	.probe    = npu_pci_probe,
	.remove   = npu_pci_remove,
	.shutdown = npu_pci_shutdown,
};
