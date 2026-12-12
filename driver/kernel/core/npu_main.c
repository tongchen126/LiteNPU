// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Character device (`/dev/npu`), sysfs attributes (`/sys/class/npu/npu/`),
 * optional debugfs hooks, and module lifecycle management.
 */

#include <linux/atomic.h>
#include <linux/bitops.h>
#include <linux/errno.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#ifdef CONFIG_DEBUG_FS
#include <linux/debugfs.h>
#include <linux/seq_file.h>
#endif

#include "npu_drv.h"

static ulong per_fd_quota_bytes;
module_param(per_fd_quota_bytes, ulong, 0644);
MODULE_PARM_DESC(per_fd_quota_bytes,
		 "Per-fd BO allocation quota in bytes (0 = device pool size)");

static dev_t npu_devt_base;
static struct class *npu_class;
static DECLARE_BITMAP(npu_dev_bitmap, NPU_MAX_DEVICES);
static DEFINE_MUTEX(npu_dev_bitmap_lock);

#ifdef CONFIG_DEBUG_FS
static struct dentry *npu_debugfs_root;

static int npu_debugfs_info_show(struct seq_file *m, void *v)
{
	struct npu_dev *nd = m->private;
	litenpu_device_stats_t st;
	u32 c;

	(void)v;
	seq_printf(m, "name: %s\n", nd->transport ? nd->transport->name : "npu");
	seq_printf(m, "num_cores: %u\n", nd->num_cores);
	seq_printf(m, "feature_mask: 0x%08x\n", nd->feature_mask);
	seq_printf(m, "feature_mask_any: 0x%08x\n", nd->feature_mask_any);
	seq_printf(m, "mem_total_bytes: %llu\n", nd->pool_size);
	seq_printf(m, "mem_free_bytes: %llu\n", READ_ONCE(nd->mem_free_bytes));
	seq_printf(m, "onchip_total_bytes: %llu\n", nd->onchip_total_bytes);

	if (nd->ldev && litenpu_get_device_stats(nd->ldev, &st) == LITENPU_OK) {
		seq_printf(m, "submitted_jobs: %llu\n", st.submitted_jobs);
		seq_printf(m, "completed_jobs: %llu\n", st.completed_jobs);
		seq_printf(m, "failed_jobs: %llu\n", st.failed_jobs);
		seq_printf(m, "watchdog_resets: %u\n", st.watchdog_resets);
		for (c = 0u; c < st.num_cores; ++c) {
			seq_printf(m, "core%u_completed: %llu\n",
				   c, st.per_core_completed[c]);
		}
	}
	return 0;
}

DEFINE_SHOW_ATTRIBUTE(npu_debugfs_info);
#endif /* CONFIG_DEBUG_FS */

/* Sysfs Attributes (`/sys/class/npu/npu/...`) ------------------------------------------------- */

static ssize_t num_cores_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%u\n", nd->num_cores);
}
static DEVICE_ATTR_RO(num_cores);

static ssize_t feature_mask_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "0x%08x\n", nd->feature_mask);
}
static DEVICE_ATTR_RO(feature_mask);

static ssize_t feature_mask_any_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "0x%08x\n", nd->feature_mask_any);
}
static DEVICE_ATTR_RO(feature_mask_any);

static ssize_t tile_shape_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%ux%ux%u\n", nd->tile_m, nd->tile_n, nd->tile_k);
}
static DEVICE_ATTR_RO(tile_shape);

static ssize_t mem_total_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%llu\n", nd->mem_total_bytes);
}
static DEVICE_ATTR_RO(mem_total_bytes);

static ssize_t mem_free_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%llu\n", READ_ONCE(nd->mem_free_bytes));
}
static DEVICE_ATTR_RO(mem_free_bytes);

static ssize_t onchip_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%llu\n", nd->onchip_total_bytes);
}
static DEVICE_ATTR_RO(onchip_bytes);

static ssize_t submitted_jobs_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);
	litenpu_device_stats_t st;

	(void)attr;
	if (!nd->ldev || litenpu_get_device_stats(nd->ldev, &st) != LITENPU_OK)
		return sysfs_emit(buf, "0\n");
	return sysfs_emit(buf, "%llu\n", st.submitted_jobs);
}
static DEVICE_ATTR_RO(submitted_jobs);

static ssize_t completed_jobs_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);
	litenpu_device_stats_t st;

	(void)attr;
	if (!nd->ldev || litenpu_get_device_stats(nd->ldev, &st) != LITENPU_OK)
		return sysfs_emit(buf, "0\n");
	return sysfs_emit(buf, "%llu\n", st.completed_jobs);
}
static DEVICE_ATTR_RO(completed_jobs);

static ssize_t watchdog_resets_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);
	litenpu_device_stats_t st;

	(void)attr;
	if (!nd->ldev || litenpu_get_device_stats(nd->ldev, &st) != LITENPU_OK)
		return sysfs_emit(buf, "0\n");
	return sysfs_emit(buf, "%u\n", st.watchdog_resets);
}
static DEVICE_ATTR_RO(watchdog_resets);

static ssize_t per_fd_quota_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);

	(void)attr;
	return sysfs_emit(buf, "%llu\n", READ_ONCE(nd->per_fd_quota_bytes));
}

static ssize_t per_fd_quota_bytes_store(struct device *dev, struct device_attribute *attr,
					const char *buf, size_t count)
{
	struct npu_dev *nd = dev_get_drvdata(dev);
	u64 val;
	int rc;

	(void)attr;
	rc = kstrtou64(buf, 0, &val);
	if (rc)
		return rc;

	WRITE_ONCE(nd->per_fd_quota_bytes, val);
	return count;
}
static DEVICE_ATTR_RW(per_fd_quota_bytes);

static struct attribute *npu_dev_attrs[] = {
	&dev_attr_num_cores.attr,
	&dev_attr_feature_mask.attr,
	&dev_attr_feature_mask_any.attr,
	&dev_attr_tile_shape.attr,
	&dev_attr_mem_total_bytes.attr,
	&dev_attr_mem_free_bytes.attr,
	&dev_attr_onchip_bytes.attr,
	&dev_attr_submitted_jobs.attr,
	&dev_attr_completed_jobs.attr,
	&dev_attr_watchdog_resets.attr,
	&dev_attr_per_fd_quota_bytes.attr,
	NULL,
};
ATTRIBUTE_GROUPS(npu_dev);

/* File Operations ------------------------------------------------------------------------------ */

static void npu_file_release(struct kref *ref)
{
	struct npu_file *nf = container_of(ref, struct npu_file, refcount);

	kfree(nf);
}

void npu_file_put(struct npu_file *nf)
{
	if (nf)
		kref_put(&nf->refcount, npu_file_release);
}

static int npu_open(struct inode *inode, struct file *filp)
{
	struct npu_dev *nd = container_of(inode->i_cdev, struct npu_dev, cdev);
	struct npu_file *nf;

	nf = kzalloc(sizeof(*nf), GFP_KERNEL);
	if (!nf)
		return -ENOMEM;

	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);

	filp->private_data = nf;
	return 0;
}

static int npu_release(struct inode *inode, struct file *filp)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd;

	(void)inode;
	if (!nf)
		return 0;

	nd = nf->nd;
	mutex_lock(&nd->obj_lock);
	nf->closing = true;
	mutex_unlock(&nd->obj_lock);

	npu_queue_release_file(nf);
	npu_graph_release_file(nf);
	npu_mem_release_file(nf);

	filp->private_data = NULL;
	npu_file_put(nf);
	return 0;
}

static long npu_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct npu_file *nf = filp->private_data;

	if (!nf || !nf->nd || !nf->nd->ldev)
		return -ENODEV;

	switch (cmd) {
	case NPU_IOC_QUERY_DEVICE:
		return npu_ioctl_query_device(nf, arg);
	case NPU_IOC_QUERY_STATS:
		return npu_ioctl_query_stats(nf, arg);
	case NPU_IOC_BO_CREATE:
		return npu_ioctl_bo_create(nf, arg);
	case NPU_IOC_BO_DESTROY:
		return npu_ioctl_bo_destroy(nf, arg);
	case NPU_IOC_BO_MAP:
		return npu_ioctl_bo_map(nf, arg);
	case NPU_IOC_BO_SYNC:
		return npu_ioctl_bo_sync(nf, arg);
	case NPU_IOC_BO_IMPORT_DMABUF:
	case NPU_IOC_BO_EXPORT_DMABUF:
		return -EOPNOTSUPP;
	case NPU_IOC_GRAPH_CREATE:
		return npu_ioctl_graph_create(nf, arg);
	case NPU_IOC_GRAPH_DESTROY:
		return npu_ioctl_graph_destroy(nf, arg);
	case NPU_IOC_SUBMIT:
		return npu_ioctl_submit(nf, arg);
	case NPU_IOC_SUBMIT_BATCH:
		return npu_ioctl_submit_batch(nf, arg);
	case NPU_IOC_WAIT:
		return npu_ioctl_wait(nf, arg);
	default:
		return -ENOTTY;
	}
}

static const struct file_operations npu_fops = {
	.owner          = THIS_MODULE,
	.open           = npu_open,
	.release        = npu_release,
	.unlocked_ioctl = npu_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl   = compat_ptr_ioctl,
#endif
	.mmap           = npu_bo_mmap,
	.poll           = npu_queue_poll,
	.llseek         = noop_llseek,
};

/* Core Registration & Unregistration ----------------------------------------------------------- */

int npu_core_register(struct npu_dev *nd)
{
	int idx;
	int rc;

	mutex_lock(&npu_dev_bitmap_lock);
	idx = find_first_zero_bit(npu_dev_bitmap, NPU_MAX_DEVICES);
	if (idx >= NPU_MAX_DEVICES) {
		mutex_unlock(&npu_dev_bitmap_lock);
		return -ENOSPC;
	}
	set_bit(idx, npu_dev_bitmap);
	mutex_unlock(&npu_dev_bitmap_lock);

	nd->dev_index = idx;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);

	rc = npu_pool_init(nd);
	if (rc)
		goto err_idr;

	rc = npu_queue_init(nd);
	if (rc)
		goto err_pool;

	if (per_fd_quota_bytes > 0)
		nd->per_fd_quota_bytes = (u64)per_fd_quota_bytes;
	else
		nd->per_fd_quota_bytes = nd->mem_total_bytes;

	cdev_init(&nd->cdev, &npu_fops);
	nd->cdev.owner = THIS_MODULE;
	nd->devt = MKDEV(MAJOR(npu_devt_base), nd->dev_index);

	rc = cdev_add(&nd->cdev, nd->devt, 1);
	if (rc)
		goto err_queue;
	nd->cdev_added = true;

	nd->chrdev = device_create(npu_class, nd->dev, nd->devt, nd,
				   (nd->dev_index == 0) ? "npu" : "npu%d",
				   nd->dev_index);
	if (IS_ERR(nd->chrdev)) {
		rc = PTR_ERR(nd->chrdev);
		nd->chrdev = NULL;
		goto err_cdev;
	}
	nd->chrdev_created = true;

#ifdef CONFIG_DEBUG_FS
	if (npu_debugfs_root) {
		char dname[16];

		snprintf(dname, sizeof(dname), (nd->dev_index == 0) ? "npu" : "npu%d",
			 nd->dev_index);
		nd->debugfs_dir = debugfs_create_dir(dname, npu_debugfs_root);
		if (!IS_ERR_OR_NULL(nd->debugfs_dir)) {
			debugfs_create_file("info", 0444, nd->debugfs_dir,
					    nd, &npu_debugfs_info_fops);
		}
	}
#endif

	dev_info(nd->dev,
		 "registered /dev/%s (%u cores, feat=0x%x/0x%x, tile=%ux%ux%u, pool=%lluB)\n",
		 (nd->dev_index == 0) ? "npu" : "npuN",
		 nd->num_cores, nd->feature_mask, nd->feature_mask_any,
		 nd->tile_m, nd->tile_n, nd->tile_k, nd->pool_size);
	return 0;

err_cdev:
	cdev_del(&nd->cdev);
	nd->cdev_added = false;
err_queue:
	npu_queue_shutdown(nd);
err_pool:
	npu_pool_destroy(nd);
err_idr:
	idr_destroy(&nd->fence_idr);
	idr_destroy(&nd->graph_idr);
	idr_destroy(&nd->bo_idr);
	mutex_destroy(&nd->obj_lock);
	mutex_lock(&npu_dev_bitmap_lock);
	clear_bit(nd->dev_index, npu_dev_bitmap);
	mutex_unlock(&npu_dev_bitmap_lock);
	return rc;
}

void npu_core_unregister(struct npu_dev *nd)
{
	if (!nd)
		return;

#ifdef CONFIG_DEBUG_FS
	debugfs_remove_recursive(nd->debugfs_dir);
	nd->debugfs_dir = NULL;
#endif

	if (nd->chrdev_created) {
		device_destroy(npu_class, nd->devt);
		nd->chrdev = NULL;
		nd->chrdev_created = false;
	}
	if (nd->cdev_added) {
		cdev_del(&nd->cdev);
		nd->cdev_added = false;
	}

	npu_queue_shutdown(nd);
	npu_pool_destroy(nd);

	idr_destroy(&nd->fence_idr);
	idr_destroy(&nd->graph_idr);
	idr_destroy(&nd->bo_idr);
	mutex_destroy(&nd->obj_lock);

	mutex_lock(&npu_dev_bitmap_lock);
	clear_bit(nd->dev_index, npu_dev_bitmap);
	mutex_unlock(&npu_dev_bitmap_lock);
}

/* Module Init & Exit --------------------------------------------------------------------------- */

static int __init npu_module_init(void)
{
	int rc;

	rc = alloc_chrdev_region(&npu_devt_base, 0, NPU_MAX_DEVICES, "npu");
	if (rc)
		return rc;

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
	npu_class = class_create("npu");
#else
	npu_class = class_create(THIS_MODULE, "npu");
#endif
	if (IS_ERR(npu_class)) {
		rc = PTR_ERR(npu_class);
		unregister_chrdev_region(npu_devt_base, NPU_MAX_DEVICES);
		return rc;
	}
	npu_class->dev_groups = npu_dev_groups;

#ifdef CONFIG_DEBUG_FS
	npu_debugfs_root = debugfs_create_dir("litenpu", NULL);
#endif

	rc = platform_driver_register(&npu_platform_driver);
	if (rc) {
#ifdef CONFIG_DEBUG_FS
		debugfs_remove_recursive(npu_debugfs_root);
#endif
		class_destroy(npu_class);
		unregister_chrdev_region(npu_devt_base, NPU_MAX_DEVICES);
		return rc;
	}

	return 0;
}

static void __exit npu_module_exit(void)
{
	platform_driver_unregister(&npu_platform_driver);
#ifdef CONFIG_DEBUG_FS
	debugfs_remove_recursive(npu_debugfs_root);
#endif
	class_destroy(npu_class);
	unregister_chrdev_region(npu_devt_base, NPU_MAX_DEVICES);
}

module_init(npu_module_init);
module_exit(npu_module_exit);

MODULE_LICENSE("Dual BSD/GPL");
MODULE_AUTHOR("LiteNPU Contributors");
MODULE_DESCRIPTION("LiteNPU Resident Kernel Driver (/dev/npu)");
