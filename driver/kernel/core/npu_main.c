// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * NPU character device, sysfs attributes,
 * optional debugfs hooks, and module lifecycle management.
 */

#include <linux/atomic.h>
#include <linux/bitops.h>
#include <linux/errno.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/module.h>
#ifdef CONFIG_OF
#include <linux/platform_device.h>
#endif
#if defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS)
#include <linux/pci.h>
#endif
#include <linux/poll.h>
#include <linux/sched.h>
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
/* Minor -> device table; protected by `npu_dev_bitmap_lock`. NULL once unregistered. */
static struct npu_dev *npu_devs[NPU_MAX_DEVICES];
static DEFINE_MUTEX(npu_dev_bitmap_lock);

/* Device Lifetime (`kref`) ---------------------------------------------------------------------- */

struct npu_dev *npu_dev_alloc(struct device *dev)
{
	struct npu_dev *nd;

	nd = kzalloc(sizeof(*nd), GFP_KERNEL);
	if (!nd)
		return NULL;

	if (init_srcu_struct(&nd->unplug_srcu)) {
		kfree(nd);
		return NULL;
	}
	kref_init(&nd->refcount);
	INIT_LIST_HEAD(&nd->file_list);
	atomic64_set(&nd->imported_bo_count, 0);
	atomic64_set(&nd->imported_mem_bytes, 0);
	nd->dev = get_device(dev);
	return nd;
}

static void npu_dev_release(struct kref *ref)
{
	struct npu_dev *nd = container_of(ref, struct npu_dev, refcount);

	/* Last reference: no file, VMA, fence, graph or BO can reference `nd` any more. */
	if (nd->core_inited) {
		npu_pool_destroy(nd);
		idr_destroy(&nd->fence_idr);
		idr_destroy(&nd->graph_idr);
		idr_destroy(&nd->bo_idr);
		mutex_destroy(&nd->obj_lock);
		nd->core_inited = false;
	}
	if (nd->transport && nd->transport->dev_release)
		nd->transport->dev_release(nd);
	cleanup_srcu_struct(&nd->unplug_srcu);
	put_device(nd->dev);
	kfree(nd);
}

void npu_dev_put(struct npu_dev *nd)
{
	if (nd)
		kref_put(&nd->refcount, npu_dev_release);
}

static void npu_dev_name(const struct npu_dev *nd, char *buf, size_t len)
{
	if (nd->dev_index == 0)
		strscpy(buf, "npu", len);
	else
		snprintf(buf, len, "npu%d", nd->dev_index);
}

#ifdef CONFIG_DEBUG_FS
static struct dentry *npu_debugfs_root;

static int npu_debugfs_info_show(struct seq_file *m, void *v)
{
	struct npu_dev *nd = m->private;
	litenpu_device_stats_t st;
	u32 c;

	u64 cap_total = 0ULL;
	u64 cap_free = 0ULL;
	bool managed = npu_mem_query_capacity(nd, &cap_total, &cap_free);

	(void)v;
	seq_printf(m, "name: %s\n", nd->transport ? nd->transport->name : "npu");
	seq_printf(m, "num_cores: %u\n", nd->num_cores);
	seq_printf(m, "feature_mask: 0x%08x\n", nd->feature_mask);
	seq_printf(m, "feature_mask_any: 0x%08x\n", nd->feature_mask_any);
	seq_printf(m, "mem_backend: %s\n", npu_mem_kind_name(npu_dev_mem_kind(nd)));
	seq_printf(m, "sync_model: %s\n", npu_sync_model_name(npu_dev_sync_model(nd)));
	seq_printf(m, "mem_total_bytes: %llu\n", cap_total ? cap_total : nd->mem_total_bytes);
	seq_printf(m, "mem_free_bytes: %llu\n", managed ? cap_free : READ_ONCE(nd->mem_free_bytes));
	seq_printf(m, "imported_bo_count: %lld\n", (long long)atomic64_read(&nd->imported_bo_count));
	seq_printf(m, "imported_mem_bytes: %lld\n", (long long)atomic64_read(&nd->imported_mem_bytes));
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

/* Sysfs Attributes ----------------------------------------------------------------------------- */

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
	u64 cap_total = 0ULL;

	(void)attr;
	(void)npu_mem_query_capacity(nd, &cap_total, NULL);
	return sysfs_emit(buf, "%llu\n", cap_total ? cap_total : nd->mem_total_bytes);
}
static DEVICE_ATTR_RO(mem_total_bytes);

static ssize_t mem_free_bytes_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct npu_dev *nd = dev_get_drvdata(dev);
	u64 cap_free = 0ULL;
	bool managed;

	(void)attr;
	managed = npu_mem_query_capacity(nd, NULL, &cap_free);
	return sysfs_emit(buf, "%llu\n", managed ? cap_free : READ_ONCE(nd->mem_free_bytes));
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
	struct npu_dev *nd = nf->nd;

	kfree(nf);
	npu_dev_put(nd);
}

void npu_file_put(struct npu_file *nf)
{
	if (nf)
		kref_put(&nf->refcount, npu_file_release);
}

static int npu_open(struct inode *inode, struct file *filp)
{
	struct npu_dev *nd = NULL;
	struct npu_file *nf;
	u32 c;
	int idx = (int)iminor(inode) - (int)MINOR(npu_devt_base);

	/* Look the device up by minor under the registry lock so open() cannot race unbind. */
	mutex_lock(&npu_dev_bitmap_lock);
	if (idx >= 0 && idx < NPU_MAX_DEVICES && npu_devs[idx] &&
	    !READ_ONCE(npu_devs[idx]->unregistered)) {
		nd = npu_devs[idx];
		kref_get(&nd->refcount);
	}
	mutex_unlock(&npu_dev_bitmap_lock);
	if (!nd)
		return -ENODEV;

	nf = kzalloc(sizeof(*nf), GFP_KERNEL);
	if (!nf) {
		npu_dev_put(nd);
		return -ENOMEM;
	}

	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	nf->tgid = (u32)current->tgid;
	nf->pid  = (u32)current->pid;
	get_task_comm(nf->comm, current);
	atomic64_set(&nf->submitted_jobs, 0);
	atomic64_set(&nf->completed_jobs, 0);
	atomic64_set(&nf->failed_jobs, 0);
	for (c = 0u; c < LITENPU_MAX_CORES; ++c)
		atomic64_set(&nf->per_core_busy_cycles[c], 0);

	mutex_lock(&nd->obj_lock);
	list_add_tail(&nf->file_node, &nd->file_list);
	mutex_unlock(&nd->obj_lock);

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
	if (!list_empty(&nf->file_node))
		list_del_init(&nf->file_node);
	mutex_unlock(&nd->obj_lock);

	npu_queue_release_file(nf);
	npu_graph_release_file(nf);
	npu_mem_release_file(nf);

	filp->private_data = NULL;
	npu_file_put(nf);
	return 0;
}

static long npu_ioctl_dispatch(struct npu_file *nf, unsigned int cmd, unsigned long arg)
{
	switch (cmd) {
	case NPU_IOC_QUERY_DEVICE:
		return npu_ioctl_query_device(nf, arg);
	case NPU_IOC_QUERY_HW_INFO:
		return npu_ioctl_query_hw_info(nf, arg);
	case NPU_IOC_QUERY_STATS:
		return npu_ioctl_query_stats(nf, arg);
	case NPU_IOC_QUERY_TELEMETRY:
		return npu_ioctl_query_telemetry(nf, arg);
	case NPU_IOC_QUERY_CLIENTS:
		return npu_ioctl_query_clients(nf, arg);
	case NPU_IOC_BO_CREATE:
		return npu_ioctl_bo_create_v4(nf, arg);
	case NPU_IOC_BO_DESTROY:
		return npu_ioctl_bo_destroy(nf, arg);
	case NPU_IOC_BO_MAP:
		return npu_ioctl_bo_map(nf, arg);
	case NPU_IOC_BO_SYNC:
		return npu_ioctl_bo_sync_v4(nf, arg);
	case NPU_IOC_BO_IMPORT_DMABUF:
		return npu_ioctl_bo_import_dmabuf(nf, arg);
	case NPU_IOC_BO_EXPORT_DMABUF:
		return npu_ioctl_bo_export_dmabuf(nf, arg);
	case NPU_IOC_BO_WRITE:
		return npu_ioctl_bo_write(nf, arg);
	case NPU_IOC_BO_READ:
		return npu_ioctl_bo_read(nf, arg);
	case NPU_IOC_BO_QUERY:
		return npu_ioctl_bo_query(nf, arg);
	case NPU_IOC_BO_IMPORT_USERPTR:
		return npu_ioctl_bo_import_userptr(nf, arg);
	case NPU_IOC_GRAPH_CREATE:
		return npu_ioctl_graph_create(nf, arg);
	case NPU_IOC_GRAPH_CREATE_V2:
		return npu_ioctl_graph_create_v2(nf, arg);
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

static long npu_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd;
	long rc;
	int idx;

	if (!nf || !nf->nd)
		return -ENODEV;
	nd = nf->nd;

	if (npu_dev_enter(nd, &idx))
		return -ENODEV;
	if (!nd->ldev)
		rc = -ENODEV;
	else
		rc = npu_ioctl_dispatch(nf, cmd, arg);
	npu_dev_exit(nd, idx);
	return rc;
}

static int npu_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd;
	int idx;
	int rc;

	if (!nf || !nf->nd)
		return -ENODEV;
	nd = nf->nd;

	if (npu_dev_enter(nd, &idx))
		return -ENODEV;
	rc = npu_bo_mmap(filp, vma);
	npu_dev_exit(nd, idx);
	return rc;
}

static __poll_t npu_poll(struct file *filp, struct poll_table_struct *wait)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd;
	__poll_t mask;
	int idx;

	if (!nf || !nf->nd)
		return EPOLLERR;
	nd = nf->nd;

	if (npu_dev_enter(nd, &idx))
		return EPOLLERR | EPOLLHUP;
	mask = nd->ldev ? npu_queue_poll(filp, wait) : (EPOLLERR | EPOLLHUP);
	npu_dev_exit(nd, idx);
	return mask;
}

static const struct file_operations npu_fops = {
	.owner          = THIS_MODULE,
	.open           = npu_open,
	.release        = npu_release,
	.unlocked_ioctl = npu_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl   = compat_ptr_ioctl,
#endif
	.mmap           = npu_mmap,
	.poll           = npu_poll,
	.llseek         = noop_llseek,
};

/* Core Registration & Unregistration ----------------------------------------------------------- */

int npu_core_register(struct npu_dev *nd)
{
	char name[16];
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
	npu_dev_name(nd, name, sizeof(name));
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

	nd->per_fd_quota_bytes = npu_mem_default_fd_quota(nd, (u64)per_fd_quota_bytes);

	nd->cdev = cdev_alloc();
	if (!nd->cdev) {
		rc = -ENOMEM;
		goto err_queue;
	}
	nd->cdev->ops   = &npu_fops;
	nd->cdev->owner = THIS_MODULE;
	nd->devt = MKDEV(MAJOR(npu_devt_base), MINOR(npu_devt_base) + nd->dev_index);

	/* Publish before cdev_add() so a racing open() finds the device in the table. */
	mutex_lock(&npu_dev_bitmap_lock);
	npu_devs[idx] = nd;
	mutex_unlock(&npu_dev_bitmap_lock);

	rc = cdev_add(nd->cdev, nd->devt, 1);
	if (rc) {
		kobject_put(&nd->cdev->kobj);
		nd->cdev = NULL;
		goto err_table;
	}
	nd->cdev_added = true;

	nd->chrdev = device_create(npu_class, nd->dev, nd->devt, nd, "%s", name);
	if (IS_ERR(nd->chrdev)) {
		rc = PTR_ERR(nd->chrdev);
		nd->chrdev = NULL;
		goto err_cdev;
	}
	nd->chrdev_created = true;

#ifdef CONFIG_DEBUG_FS
	if (npu_debugfs_root) {
		nd->debugfs_dir = debugfs_create_dir(name, npu_debugfs_root);
		if (!IS_ERR_OR_NULL(nd->debugfs_dir)) {
			debugfs_create_file("info", 0444, nd->debugfs_dir,
					    nd, &npu_debugfs_info_fops);
		}
	}
#endif

	nd->core_inited = true;
	{
		u64 cap_total = 0ULL;

		(void)npu_mem_query_capacity(nd, &cap_total, NULL);
		dev_info(nd->dev,
			 "registered NPU device %s (%u cores, feat=0x%x/0x%x, tile=%ux%ux%u, backend=%s, sync=%s, cap=%lluB)\n",
			 name,
			 nd->num_cores, nd->feature_mask, nd->feature_mask_any,
			 nd->tile_m, nd->tile_n, nd->tile_k,
			 npu_mem_kind_name(npu_dev_mem_kind(nd)),
			 npu_sync_model_name(npu_dev_sync_model(nd)),
			 cap_total ? cap_total : nd->mem_total_bytes);
	}
	return 0;

err_cdev:
	cdev_del(nd->cdev);
	nd->cdev = NULL;
	nd->cdev_added = false;
err_table:
	mutex_lock(&npu_dev_bitmap_lock);
	npu_devs[idx] = NULL;
	mutex_unlock(&npu_dev_bitmap_lock);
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

/*
 * Unbind: stop new opens, fail/drain every in-flight user entry point (`-ENODEV`), tear down the
 * char device + HW scheduler. The `npu_dev` object itself (pool bookkeeping, idrs, `obj_lock`) is
 * kept until the last open file / VMA / fence / BO reference is dropped (`npu_dev_put()`).
 */
void npu_core_unregister(struct npu_dev *nd)
{
	if (!nd || !nd->core_inited)
		return;

	mutex_lock(&npu_dev_bitmap_lock);
	if (npu_devs[nd->dev_index] == nd)
		npu_devs[nd->dev_index] = NULL;
	WRITE_ONCE(nd->unregistered, true);
	mutex_unlock(&npu_dev_bitmap_lock);

	/* Kick sleeping waiters/pollers, then wait for every in-flight ioctl/mmap/poll to leave. */
	wake_up_interruptible_all(&nd->irq_wq);
	synchronize_srcu(&nd->unplug_srcu);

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
		cdev_del(nd->cdev);
		nd->cdev = NULL;
		nd->cdev_added = false;
	}

	npu_queue_shutdown(nd);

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

#ifdef CONFIG_OF
	rc = platform_driver_register(&npu_platform_driver);
	if (rc)
		goto err_debugfs;
#endif

#if defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS)
	rc = pci_register_driver(&npu_pci_driver);
	if (rc)
		goto err_platform;
#endif

	return 0;

#if defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS)
err_platform:
#ifdef CONFIG_OF
	platform_driver_unregister(&npu_platform_driver);
#endif
#endif
#ifdef CONFIG_OF
err_debugfs:
#endif
#if defined(CONFIG_OF) || (defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS))
#ifdef CONFIG_DEBUG_FS
	debugfs_remove_recursive(npu_debugfs_root);
#endif
	class_destroy(npu_class);
	unregister_chrdev_region(npu_devt_base, NPU_MAX_DEVICES);
	return rc;
#endif
}

static void __exit npu_module_exit(void)
{
#if defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS)
	pci_unregister_driver(&npu_pci_driver);
#endif
#ifdef CONFIG_OF
	platform_driver_unregister(&npu_platform_driver);
#endif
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
MODULE_DESCRIPTION("LiteNPU Resident NPU Character-Device Kernel Driver");
