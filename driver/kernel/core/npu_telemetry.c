// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Raw kernel telemetry snapshot (`NPU_IOC_QUERY_TELEMETRY`), per-open-file client
 * listing (`NPU_IOC_QUERY_CLIENTS`), and hot-path per-core busy-cycle attribution.
 */

#include <linux/errno.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

/*
 * Hot-path per-core busy-cycle attribution watermark.
 *
 * `npu_sample_core_cycles()` folds each core's counters into its cumulative
 * software-lifetime total under `nd->irq_lock`. With `INFO_HW_INFO` monotonic
 * telemetry the returned value is the monotonic accumulated lifetime total over
 * the hardware `TOTAL_BUSY_CYCLES` counters; legacy bitstreams accumulate the
 * 32-bit per-activation `PERF_CYCLES` deltas instead. Either way the value passed
 * here is cumulative and non-decreasing across activations/resets.
 *
 * Fence wait/poll, drain, and closing-file release advance the core's cursor
 * (`nd->telemetry_attr_hw_cycles[core_id]`) under `nd->obj_lock` when the sampled
 * cumulative total is strictly greater than the previous cursor. The delta since
 * the previous cursor is credited to the open file owning the oldest pending
 * (not-done, lowest `job_id`) HW fence item on that core, unless `allow_credit` is
 * false or no non-closing owner exists. With no owner, or when discarding, the
 * cursor still advances so old cycles can never be credited to a future client.
 * A non-increasing (equal or stale/out-of-order) sample leaves the cursor unchanged
 * and credits no cycles, so a stale sample can never rewind the watermark and
 * cause later deltas to be double-credited.
 *
 * Sampling happens before taking `obj_lock`, so `irq_lock` and `obj_lock` are never
 * nested. Query ioctls are pure reads and never call this helper or mutate cursors
 * or client counters.
 */
void npu_telemetry_sync_core(struct npu_dev *nd, u32 core_id, u64 cur_total_hw,
			     bool allow_credit)
{
	struct npu_file *fp;
	struct npu_file *owner = NULL;
	struct npu_fence_entry *fe;
	u64 best_job_id = 0ULL;
	u64 prev;
	u64 delta;
	u32 i;

	if (!nd || core_id >= LITENPU_MAX_CORES || core_id >= nd->num_cores)
		return;

	mutex_lock(&nd->obj_lock);
	prev = nd->telemetry_attr_hw_cycles[core_id];
	if (cur_total_hw <= prev) {
		/* Stale/equal sample: never rewind the watermark or credit cycles. */
		mutex_unlock(&nd->obj_lock);
		return;
	}
	nd->telemetry_attr_hw_cycles[core_id] = cur_total_hw;
	if (!allow_credit) {
		mutex_unlock(&nd->obj_lock);
		return;
	}
	delta = cur_total_hw - prev;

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
				if (item->fence.core_id != core_id)
					continue;
				if (!owner || item->fence.job_id < best_job_id) {
					owner = fp;
					best_job_id = item->fence.job_id;
				}
			}
		}
	}
	if (owner)
		atomic64_add((s64)delta, &owner->per_core_busy_cycles[core_id]);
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

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version = NPU_UAPI_ABI_VERSION;
	ioc.struct_size = (u32)sizeof(ioc);
	ioc.num_cores = info.num_cores;
	ioc.bus_type = (nd->transport && nd->transport->bus_type) ?
		       nd->transport->bus_type : NPU_BUS_TYPE_UNKNOWN;
	{
		u64 cap_total = 0ULL;
		u64 cap_free = 0ULL;
		bool managed = npu_mem_query_capacity(nd, &cap_total, &cap_free);

		ioc.mem_total_bytes = cap_total ? cap_total : info.mem_total_bytes;
		ioc.mem_free_bytes  = managed ? cap_free : info.mem_free_bytes;
	}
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
