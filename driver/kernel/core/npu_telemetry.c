// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Raw kernel telemetry snapshot (`NPU_IOC_QUERY_TELEMETRY`), per-open-file client
 * listing (`NPU_IOC_QUERY_CLIENTS`), and sampled per-core busy-cycle attribution.
 */

#include <linux/errno.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

/*
 * Sampled per-core busy-cycle attribution.
 *
 * `npu_kernel_sample_core_cycles()` folds each core's monotonic hardware cycle
 * counter into its cumulative total under `nd->irq_lock`; the per-core delta
 * since the previous telemetry/clients query is then attributed under
 * `nd->obj_lock` to the owning open file of the oldest pending in-flight client
 * job (lowest `job_id`) on that core. If several clients have pending jobs on
 * the same core, the oldest one receives the sampled delta; if no client has a
 * pending job on that core, the delta is discarded. The first query establishes
 * the baseline and attributes zero cycles. A negative/backward delta resets the
 * baseline and attributes zero cycles. Sampling always happens before taking
 * `obj_lock`, so `irq_lock` and `obj_lock` are never nested.
 *
 * Pending fence items are read as a lock-free snapshot using `READ_ONCE()`;
 * this is best-effort telemetry, not a job-accounting synchronization point.
 */
static void npu_telemetry_update_attribution(struct npu_dev *nd)
{
	u64 cur_hw[NPU_UAPI_MAX_CORES];
	u32 ncores;
	u32 c;

	if (!nd)
		return;

	memset(cur_hw, 0, sizeof(cur_hw));
	ncores = nd->num_cores;
	if (ncores > NPU_UAPI_MAX_CORES)
		ncores = NPU_UAPI_MAX_CORES;

	for (c = 0u; c < ncores; ++c)
		npu_kernel_sample_core_cycles(nd, c, &cur_hw[c], NULL);

	mutex_lock(&nd->obj_lock);
	if (!nd->telemetry_attr_valid) {
		for (c = 0u; c < LITENPU_MAX_CORES; ++c)
			nd->telemetry_attr_hw_cycles[c] = (c < ncores) ? cur_hw[c] : 0ULL;
		nd->telemetry_attr_valid = true;
		mutex_unlock(&nd->obj_lock);
		return;
	}

	for (c = 0u; c < ncores; ++c) {
		u64 prev = nd->telemetry_attr_hw_cycles[c];
		u64 cur  = cur_hw[c];
		u64 delta = 0ULL;
		struct npu_file *fp;
		struct npu_file *owner = NULL;
		struct npu_fence_entry *fe;
		u64 best_job_id = 0ULL;
		u32 i;

		nd->telemetry_attr_hw_cycles[c] = cur;
		if (cur >= prev)
			delta = cur - prev;
		if (delta == 0ULL)
			continue;

		list_for_each_entry(fp, &nd->file_list, file_node) {
			if (READ_ONCE(fp->closing))
				continue;
			list_for_each_entry(fe, &fp->fence_list, file_node) {
				if (!fe->hw_fences)
					continue;
				for (i = 0u; i < fe->num_hw_fences; ++i) {
					struct npu_hw_fence_item *item = &fe->hw_fences[i];

					if (READ_ONCE(item->done))
						continue;
					if (item->fence.core_id != c)
						continue;
					if (!owner || item->fence.job_id < best_job_id) {
						owner = fp;
						best_job_id = item->fence.job_id;
					}
				}
			}
		}
		if (owner)
			atomic64_add((s64)delta, &owner->per_core_busy_cycles[c]);
	}
	mutex_unlock(&nd->obj_lock);
}

long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_telemetry ioc;
	litenpu_device_info_t info;
	litenpu_device_stats_t st;
	struct npu_bus_telemetry bus;
	u32 num_cores;
	u32 c;
	int rc;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (u32)sizeof(ioc))
		return -EINVAL;

	rc = litenpu_get_device_info(nd->ldev, &info);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);
	rc = litenpu_get_device_stats(nd->ldev, &st);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	npu_telemetry_update_attribution(nd);

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version = NPU_UAPI_ABI_VERSION;
	ioc.struct_size = (u32)sizeof(ioc);
	ioc.num_cores = info.num_cores;
	ioc.bus_type = (nd->transport && nd->transport->bus_type) ?
		       nd->transport->bus_type : NPU_BUS_TYPE_UNKNOWN;
	ioc.mem_total_bytes = nd->pool_size ? nd->pool_size : info.mem_total_bytes;
	ioc.mem_free_bytes = nd->has_reserved_pool ?
			     READ_ONCE(nd->mem_free_bytes) : info.mem_free_bytes;
	memset(&bus, 0, sizeof(bus));
	if (nd->transport && nd->transport->get_bus_telemetry)
		nd->transport->get_bus_telemetry(nd, &bus);
	ioc.h2c_bytes = bus.h2c_bytes;
	ioc.c2h_bytes = bus.c2h_bytes;
	ioc.submitted_jobs = st.submitted_jobs;
	ioc.completed_jobs = st.completed_jobs;
	ioc.failed_jobs = st.failed_jobs;
	ioc.active_jobs = st.active_jobs;
	ioc.peak_qdepth = st.peak_qdepth;
	ioc.watchdog_resets = st.watchdog_resets;

	num_cores = nd->num_cores;
	if (num_cores > NPU_UAPI_MAX_CORES)
		num_cores = NPU_UAPI_MAX_CORES;
	for (c = 0u; c < num_cores; ++c) {
		litenpu_sched_core_telemetry_t ct;
		u64 hw_cycles = 0ULL;
		u64 stall_cycles = 0ULL;

		memset(&ct, 0, sizeof(ct));
		npu_kernel_sample_core_cycles(nd, c, &hw_cycles, &stall_cycles);
		rc = litenpu_sched_core_telemetry(nd->ldev, c, &ct);
		if (rc != LITENPU_OK)
			return npu_errno_from_litenpu(rc);
		ioc.cores[c].busy_cycles = hw_cycles;
		ioc.cores[c].stall_cycles = stall_cycles;
		ioc.cores[c].completed_jobs = ct.completed_jobs;
		ioc.cores[c].active_jobs = ct.active_jobs;
		ioc.cores[c].in_flight_descs = ct.in_flight_descs;
		ioc.cores[c].queued_descs = ct.queued_descs;
		ioc.cores[c].watchdog_resets = ct.watchdog_resets;
		ioc.cores[c].reset_epoch = ct.reset_epoch;
	}
	ioc.timestamp_ns = (u64)ktime_get_ns();

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;
	return 0;
}

long npu_ioctl_query_clients(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_clients_query q;
	struct npu_ioc_client_telemetry *recs = NULL;
	struct npu_file *fp;
	u32 total = 0u;
	u32 filled = 0u;

	if (!nd)
		return -ENODEV;
	if (copy_from_user(&q, (void __user *)arg, sizeof(q)))
		return -EFAULT;
	if (q.abi_version != NPU_UAPI_ABI_VERSION ||
	    q.struct_size != (u32)sizeof(q))
		return -EINVAL;
	if (q.max_clients > NPU_UAPI_MAX_CLIENTS)
		return -EINVAL;
	if (q.max_clients > 0u && q.clients_ptr == 0ULL)
		return -EINVAL;

	npu_telemetry_update_attribution(nd);

	if (q.max_clients > 0u) {
		recs = kvmalloc_array(q.max_clients, sizeof(*recs), GFP_KERNEL);
		if (!recs)
			return -ENOMEM;
	}

	mutex_lock(&nd->obj_lock);
	list_for_each_entry(fp, &nd->file_list, file_node) {
		struct npu_ioc_client_telemetry *rec;
		struct npu_fence_entry *fe;
		u32 c;

		if (READ_ONCE(fp->closing))
			continue;
		total++;
		if (filled >= q.max_clients)
			continue;

		rec = &recs[filled];
		memset(rec, 0, sizeof(*rec));
		rec->tgid = fp->tgid;
		rec->pid = fp->pid;
		strscpy(rec->comm, fp->comm, sizeof(rec->comm));
		rec->memory_bytes = fp->mem_bytes;
		rec->bo_count = fp->bo_count;
		rec->submitted_jobs = (u64)atomic64_read(&fp->submitted_jobs);
		rec->completed_jobs = (u64)atomic64_read(&fp->completed_jobs);
		rec->failed_jobs = (u64)atomic64_read(&fp->failed_jobs);
		for (c = 0u; c < NPU_UAPI_MAX_CORES && c < LITENPU_MAX_CORES; ++c)
			rec->per_core_busy_cycles[c] =
				(u64)atomic64_read(&fp->per_core_busy_cycles[c]);

		list_for_each_entry(fe, &fp->fence_list, file_node) {
			u32 n;

			if (!fe->hw_fences)
				continue;
			for (n = 0u; n < fe->num_hw_fences; ++n) {
				struct npu_hw_fence_item *item = &fe->hw_fences[n];
				u32 cid;

				if (READ_ONCE(item->done))
					continue;
				rec->active_jobs++;
				cid = item->fence.core_id;
				if (cid < NPU_UAPI_MAX_CORES)
					rec->per_core_active_jobs[cid]++;
			}
		}
		filled++;
	}
	mutex_unlock(&nd->obj_lock);

	if (filled > 0u) {
		if (copy_to_user((void __user *)(uintptr_t)q.clients_ptr, recs,
				 (size_t)filled * sizeof(*recs))) {
			if (recs)
				kvfree(recs);
			return -EFAULT;
		}
	}
	if (recs)
		kvfree(recs);
	q.num_clients = total;
	if (copy_to_user((void __user *)arg, &q, sizeof(q)))
		return -EFAULT;
	return 0;
}
