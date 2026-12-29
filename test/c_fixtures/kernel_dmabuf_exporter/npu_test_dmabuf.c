// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Standalone out-of-tree Linux test dma-buf exporter module for real-kernel
 * Stage 2B integration testing (D2B.4b-3). Placed strictly under
 * `test/c_fixtures/kernel_dmabuf_exporter/` (never under `driver/`).
 *
 * Exposes a misc character device (`npu_test_dmabuf`) with two ioctls:
 *   - NPU_TEST_DMABUF_IOC_ALLOC_CONTIG:    exports a physically contiguous
 *     page-backed dma_buf (single-segment or multi-segment adjacent).
 *   - NPU_TEST_DMABUF_IOC_ALLOC_NONCONTIG: exports an intentionally physically
 *     non-contiguous page-backed dma_buf (>= 2 pages, guaranteed non-adjacent
 *     physical segments) to verify strict `sg_phys()` rejection without
 *     implicit bounce copy.
 */

#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/dma-resv.h>
#include <linux/errno.h>
#include <linux/fcntl.h>
#include <linux/fs.h>
#include <linux/ioctl.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/overflow.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/types.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#if defined(MODULE_IMPORT_NS)
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
MODULE_IMPORT_NS(DMA_BUF);
#endif
#endif

#define NPU_TEST_DMABUF_IOC_MAGIC       'T'
#define NPU_TEST_DMABUF_FLAG_MULTI_SEG  (1u << 0)
#define NPU_TEST_DMABUF_FLAG_MASK       (NPU_TEST_DMABUF_FLAG_MULTI_SEG)
#define NPU_TEST_DMABUF_MAX_BYTES       (16UL << 20)

struct npu_test_dmabuf_alloc {
	__u64 size;
	__u32 flags;
	__s32 dmabuf_fd;
};

#define NPU_TEST_DMABUF_IOC_ALLOC_CONTIG \
	_IOWR(NPU_TEST_DMABUF_IOC_MAGIC, 0x01, struct npu_test_dmabuf_alloc)
#define NPU_TEST_DMABUF_IOC_ALLOC_NONCONTIG \
	_IOWR(NPU_TEST_DMABUF_IOC_MAGIC, 0x02, struct npu_test_dmabuf_alloc)

struct npu_test_buf {
	size_t            size;
	unsigned int      nr_pages;
	unsigned int      order;
	bool              is_contiguous;
	bool              multi_seg;
	struct page      *head_page;
	struct page     **pages;
	struct dma_resv   resv;
};

static void npu_test_buf_free_pages(struct npu_test_buf *buf)
{
	unsigned int i;

	if (!buf)
		return;
	if (buf->is_contiguous) {
		if (buf->head_page) {
			__free_pages(buf->head_page, buf->order);
			buf->head_page = NULL;
		}
	} else if (buf->pages) {
		for (i = 0u; i < buf->nr_pages; ++i) {
			if (buf->pages[i]) {
				__free_page(buf->pages[i]);
				buf->pages[i] = NULL;
			}
		}
	}
	kvfree(buf->pages);
	buf->pages = NULL;
}

static int npu_test_dmabuf_attach(struct dma_buf *dmabuf,
				  struct dma_buf_attachment *attach)
{
	if (!dmabuf || !dmabuf->priv || !attach || !attach->dev)
		return -EINVAL;
	return 0;
}

static void npu_test_dmabuf_detach(struct dma_buf *dmabuf,
				   struct dma_buf_attachment *attach)
{
	(void)dmabuf;
	(void)attach;
}

static struct sg_table *
npu_test_dmabuf_map(struct dma_buf_attachment *attach,
		    enum dma_data_direction dir)
{
	struct npu_test_buf *buf;
	struct sg_table *sgt;
	struct scatterlist *sg;
	unsigned int i;
	int rc;

	if (!attach || !attach->dmabuf || !attach->dev)
		return ERR_PTR(-EINVAL);
	buf = attach->dmabuf->priv;
	if (!buf || !buf->pages || buf->nr_pages == 0u)
		return ERR_PTR(-EINVAL);

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);

	if (buf->is_contiguous && !buf->multi_seg) {
		rc = sg_alloc_table(sgt, 1u, GFP_KERNEL);
		if (rc != 0) {
			kfree(sgt);
			return ERR_PTR(rc);
		}
		sg_set_page(sgt->sgl, buf->head_page,
			    (unsigned int)buf->size, 0u);
	} else {
		rc = sg_alloc_table(sgt, buf->nr_pages, GFP_KERNEL);
		if (rc != 0) {
			kfree(sgt);
			return ERR_PTR(rc);
		}
		for_each_sgtable_sg(sgt, sg, i)
			sg_set_page(sg, buf->pages[i], PAGE_SIZE, 0u);
	}

	rc = dma_map_sgtable(attach->dev, sgt, dir, 0);
	if (rc != 0) {
		sg_free_table(sgt);
		kfree(sgt);
		return ERR_PTR(rc);
	}
	return sgt;
}

static void npu_test_dmabuf_unmap(struct dma_buf_attachment *attach,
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

static void npu_test_dmabuf_release(struct dma_buf *dmabuf)
{
	struct npu_test_buf *buf;

	if (!dmabuf)
		return;
	buf = dmabuf->priv;
	if (!buf)
		return;

	dmabuf->priv = NULL;
	dmabuf->resv = NULL;
	dma_resv_fini(&buf->resv);
	npu_test_buf_free_pages(buf);
	kfree(buf);
}

static int npu_test_dmabuf_mmap(struct dma_buf *dmabuf,
				struct vm_area_struct *vma)
{
	struct npu_test_buf *buf = dmabuf ? dmabuf->priv : NULL;
	unsigned long map_size;
	unsigned long addr;
	unsigned int i;
	unsigned int map_pages;
	int rc;

	if (!buf || !buf->pages || !vma)
		return -EINVAL;
	if (vma->vm_pgoff != 0UL)
		return -EINVAL;

	map_size = vma->vm_end - vma->vm_start;
	if (map_size == 0UL || map_size > buf->size ||
	    (map_size & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;

	map_pages = (unsigned int)(map_size >> PAGE_SHIFT);
	if (map_pages > buf->nr_pages)
		return -EINVAL;

	addr = vma->vm_start;
	for (i = 0u; i < map_pages; ++i) {
		rc = remap_pfn_range(vma, addr, page_to_pfn(buf->pages[i]),
				     PAGE_SIZE, vma->vm_page_prot);
		if (rc != 0)
			return rc;
		addr += PAGE_SIZE;
	}
	return 0;
}

static const struct dma_buf_ops npu_test_dmabuf_ops = {
	.attach        = npu_test_dmabuf_attach,
	.detach        = npu_test_dmabuf_detach,
	.map_dma_buf   = npu_test_dmabuf_map,
	.unmap_dma_buf = npu_test_dmabuf_unmap,
	.release       = npu_test_dmabuf_release,
	.mmap          = npu_test_dmabuf_mmap,
};

static int npu_test_export_alloc(u64 req_size, u32 flags, bool contiguous,
				 int *fd_out)
{
	struct npu_test_buf *buf;
	struct dma_buf *dmabuf;
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	u64 aligned_size;
	unsigned int nr_pages;
	unsigned int i;
	int fd;
	int rc;

	if (!fd_out || req_size == 0ULL || req_size > (u64)NPU_TEST_DMABUF_MAX_BYTES)
		return -EINVAL;
	if ((flags & ~NPU_TEST_DMABUF_FLAG_MASK) != 0u)
		return -EINVAL;

	aligned_size = PAGE_ALIGN(req_size);
	if (aligned_size < req_size || aligned_size > (u64)NPU_TEST_DMABUF_MAX_BYTES)
		return -EINVAL;

	nr_pages = (unsigned int)(aligned_size >> PAGE_SHIFT);
	if (nr_pages == 0u)
		return -EINVAL;
	if (!contiguous && nr_pages < 2u)
		return -EINVAL;

	buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return -ENOMEM;

	buf->size          = (size_t)aligned_size;
	buf->nr_pages      = nr_pages;
	buf->is_contiguous = contiguous;
	buf->multi_seg     = (flags & NPU_TEST_DMABUF_FLAG_MULTI_SEG) != 0u;

	buf->pages = kvcalloc(nr_pages, sizeof(*buf->pages), GFP_KERNEL);
	if (!buf->pages) {
		kfree(buf);
		return -ENOMEM;
	}

	if (contiguous) {
		buf->order = (unsigned int)get_order(buf->size);
		buf->head_page = alloc_pages(GFP_KERNEL | __GFP_ZERO, buf->order);
		if (!buf->head_page) {
			rc = -ENOMEM;
			goto err_free_buf;
		}
		for (i = 0u; i < nr_pages; ++i)
			buf->pages[i] = buf->head_page + i;
	} else {
		for (i = 0u; i < nr_pages; ++i) {
			buf->pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
			if (!buf->pages[i]) {
				rc = -ENOMEM;
				goto err_free_buf;
			}
		}
		/*
		 * Guarantee a deterministic physical discontinuity between
		 * page 0 and page 1 regardless of buddy-allocator adjacency:
		 * if pfn(0) + 1 == pfn(1), swap them so pfn(1) + 1 != pfn(0).
		 */
		if (page_to_pfn(buf->pages[0]) + 1UL == page_to_pfn(buf->pages[1])) {
			struct page *tmp = buf->pages[0];

			buf->pages[0] = buf->pages[1];
			buf->pages[1] = tmp;
		}
	}

	dma_resv_init(&buf->resv);

	exp_info.ops   = &npu_test_dmabuf_ops;
	exp_info.size  = buf->size;
	exp_info.flags = O_CLOEXEC | O_RDWR;
	exp_info.resv  = &buf->resv;
	exp_info.priv  = buf;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		rc = (int)PTR_ERR(dmabuf);
		dma_resv_fini(&buf->resv);
		goto err_free_buf;
	}

	fd = dma_buf_fd(dmabuf, O_CLOEXEC | O_RDWR);
	if (fd < 0) {
		dma_buf_put(dmabuf);
		return fd;
	}

	*fd_out = fd;
	return 0;

err_free_buf:
	npu_test_buf_free_pages(buf);
	kfree(buf);
	return rc;
}

static long npu_test_dmabuf_ioctl(struct file *filp, unsigned int cmd,
				  unsigned long arg)
{
	struct npu_test_dmabuf_alloc req;
	bool contiguous;
	int fd = -1;
	int rc;

	(void)filp;
	switch (cmd) {
	case NPU_TEST_DMABUF_IOC_ALLOC_CONTIG:
		contiguous = true;
		break;
	case NPU_TEST_DMABUF_IOC_ALLOC_NONCONTIG:
		contiguous = false;
		break;
	default:
		return -ENOTTY;
	}

	if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
		return -EFAULT;
	if (!access_ok((void __user *)arg, sizeof(req)))
		return -EFAULT;

	rc = npu_test_export_alloc(req.size, req.flags, contiguous, &fd);
	if (rc != 0)
		return rc;

	req.dmabuf_fd = fd;
	if (copy_to_user((void __user *)arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static const struct file_operations npu_test_dmabuf_fops = {
	.owner          = THIS_MODULE,
	.unlocked_ioctl = npu_test_dmabuf_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl   = compat_ptr_ioctl,
#endif
	.llseek         = noop_llseek,
};

static struct miscdevice npu_test_dmabuf_miscdev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = "npu_test_dmabuf",
	.fops  = &npu_test_dmabuf_fops,
};

static int __init npu_test_dmabuf_init(void)
{
	return misc_register(&npu_test_dmabuf_miscdev);
}

static void __exit npu_test_dmabuf_exit(void)
{
	misc_deregister(&npu_test_dmabuf_miscdev);
}

module_init(npu_test_dmabuf_init);
module_exit(npu_test_dmabuf_exit);

MODULE_LICENSE("Dual BSD/GPL");
MODULE_AUTHOR("LiteNPU Contributors");
MODULE_DESCRIPTION("LiteNPU Out-of-Tree Test dma-buf Exporter (Contiguous & Non-Contiguous)");
