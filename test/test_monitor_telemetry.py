#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 1 monitor kernel telemetry host-shim tests.

Compiles the real ``driver/kernel/core/npu_telemetry.c`` + ``npu_queue.c`` +
``npu_mem.c`` and ``npu_main.c`` against the kernel API shim to verify:

* UAPI validation for the additive v3 telemetry/clients ioctls (bad ABI/size,
  bad clients pointer, count-only query, short-write count);
* device/per-core telemetry field population, memory/DMA/job counters;
* BO/memory/``bo_count`` accounting including allocation-failure rollback;
* per-open-file identity capture and file-list lifecycle in ``npu_main.c``;
* per-repeat submit/completion/failure job counters without double counting;
* hot-path watermark busy-cycle attribution on wait/poll, drain, and release
  (queries are pure reads), including sequential/segmented/repeat/group/legacy
  cases and clients <= core cumulative busy invariant;
* multi-fd client listing including ``closing`` fd filtering.

All artifacts stay under the repository build directory; no absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")


MONITOR_TELEMETRY_HARNESS_C = r'''/* Host harness: kernel telemetry snapshot, clients query, attribution, accounting. */
#include "npu_telemetry.c"
#include "npu_mem.c"
#include "npu_queue.c"
#include "litenpu_internal.h"

unsigned long jiffies;

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Controlled backend / transport state -------------------------------------------------- */
static u32 g_perf[LITENPU_MAX_CORES];
static u32 g_stall[LITENPU_MAX_CORES];
static u64 g_total_busy[LITENPU_MAX_CORES];
static u64 g_total_stall[LITENPU_MAX_CORES];
static litenpu_hw_info_t g_hw_info;
static u64 g_bus_h2c;
static u64 g_bus_c2h;
static int g_bo_alloc_fail;
static int g_bo_alloc_calls;
static int g_bo_free_calls;
static u64 g_next_dev_addr = 0x100000ULL;
static int g_prep_calls;
static int g_finish_calls;
static int g_poll_mode; /* 0=DONE, 2=error */
static int g_poll_calls;
static int g_submit_budget = 100000;
static int g_submit_calls;
static u64 g_next_job_id = 1;
static u32 g_submit_core_id;
static int g_file_frees;
static int g_release_checks;
static int g_poll_pending_left;
static u64 g_poll_pending_cycles;
static int g_wait_calls;

static litenpu_device_info_t g_info;
static litenpu_device_stats_t g_stats;
static struct npu_dev g_nd;
static litenpu_device_t g_ldev;
static struct npu_file g_nf1;
static struct npu_file g_nf2;
static struct npu_file g_nf3;

static u32 mono_reg_read32(struct npu_dev *nd, u32 core_id, u32 offset)
{
	(void)nd;
	if (core_id >= LITENPU_MAX_CORES)
		return 0u;
	if (offset == LITENPU_REG_PERF_CYCLES)
		return g_perf[core_id];
	if (offset == LITENPU_REG_PERF_STALL_CYCLES)
		return g_stall[core_id];
	if (offset == LITENPU_REG_TOTAL_BUSY_CYCLES_LO)
		return (u32)(g_total_busy[core_id] & 0xFFFFFFFFULL);
	if (offset == LITENPU_REG_TOTAL_BUSY_CYCLES_HI)
		return (u32)(g_total_busy[core_id] >> 32);
	if (offset == LITENPU_REG_TOTAL_STALL_CYCLES_LO)
		return (u32)(g_total_stall[core_id] & 0xFFFFFFFFULL);
	if (offset == LITENPU_REG_TOTAL_STALL_CYCLES_HI)
		return (u32)(g_total_stall[core_id] >> 32);
	return 0u;
}

static void mono_reg_write32(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
	(void)nd; (void)core_id; (void)offset; (void)val;
}

static int mono_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	g_bo_alloc_calls++;
	if (g_bo_alloc_fail)
		return -EIO;
	bo->dev_addr = g_next_dev_addr;
	bo->phys_addr = g_next_dev_addr;
	g_next_dev_addr += bo->alloc_size;
	bo->kvaddr = NULL;
	bo->dma_handle = (dma_addr_t)bo->dev_addr;
	bo->is_dma_alloc = true;
	return 0;
}

static void mono_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd; (void)bo;
	g_bo_free_calls++;
}

static int mono_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_prep_calls++;
	return 0;
}

static int mono_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_finish_calls++;
	return 0;
}

static void mono_bus_telemetry(struct npu_dev *nd, struct npu_bus_telemetry *out)
{
	(void)nd;
	out->h2c_bytes = g_bus_h2c;
	out->c2h_bytes = g_bus_c2h;
}

static const struct npu_transport_ops g_tr = {
	.name              = "mono-pci",
	.reg_read32        = mono_reg_read32,
	.reg_write32       = mono_reg_write32,
	.bo_alloc          = mono_bo_alloc,
	.bo_free           = mono_bo_free,
	.prep_for_device   = mono_prep,
	.finish_for_cpu    = mono_finish,
	.bus_type          = NPU_BUS_TYPE_PCI,
	.get_bus_telemetry = mono_bus_telemetry,
};

static const struct npu_transport_ops g_tr_no_bus = {
	.name        = "mono-unknown",
	.reg_read32  = mono_reg_read32,
	.reg_write32 = mono_reg_write32,
};

/* ---- Minimal kernel-core sibling stubs ----------------------------------------------------- */
static void file_release(struct kref *ref)
{
	(void)ref;
	g_file_frees++;
}

void npu_file_put(struct npu_file *nf)
{
	if (nf)
		kref_put(&nf->refcount, file_release);
}

static struct npu_graph g_graph;
void npu_graph_put(struct npu_graph *g) { (void)g; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *err_out)
{
	(void)nf;
	if (h == 0u) {
		*err_out = -EINVAL;
		return NULL;
	}
	*err_out = 0;
	return &g_graph;
}

int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g,
			 const litenpu_binding_table_t *bt,
			 const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
	(void)d; (void)g; (void)bt; (void)o;
	if (g_submit_budget-- <= 0)
		return LITENPU_ERR_BUSY;
	memset(out, 0, sizeof(*out));
	out->core_id = g_submit_core_id;
	out->job_id = g_next_job_id++;
	out->target_seq = (u32)out->job_id;
	g_submit_calls++;
	return LITENPU_OK;
}

int litenpu_poll(litenpu_device_t *d, litenpu_fence_t fence)
{
	(void)d;
	g_poll_calls++;
	if (g_poll_mode == 2)
		return LITENPU_ERR_HAL_TIMEOUT;
	if (g_poll_pending_left > 0) {
		g_poll_pending_left--;
		if (fence.core_id < LITENPU_MAX_CORES &&
		    g_poll_pending_cycles > 0ULL) {
			if (g_nd.cores[fence.core_id].monotonic_telemetry)
				g_total_busy[fence.core_id] += g_poll_pending_cycles;
			else
				g_perf[fence.core_id] += (u32)g_poll_pending_cycles;
		}
		return LITENPU_POLL_PENDING;
	}
	return LITENPU_POLL_DONE;
}

int litenpu_wait(litenpu_device_t *d, litenpu_fence_t fence, uint32_t timeout_ms)
{
	(void)d; (void)fence; (void)timeout_ms;
	g_wait_calls++;
	return LITENPU_OK;
}

void npu_init_backend_ops(struct npu_dev *nd) { (void)nd; }
void npu_init_platform_hooks(litenpu_platform_hooks_t *h) { (void)h; }
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t,
			      const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }

int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *info)
{
	(void)d;
	if (!info)
		return LITENPU_ERR_NULL_PTR;
	*info = g_info;
	return LITENPU_OK;
}

int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *stats)
{
	(void)d;
	if (!stats)
		return LITENPU_ERR_NULL_PTR;
	*stats = g_stats;
	return LITENPU_OK;
}

int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *out)
{
	(void)d;
	if (!out)
		return LITENPU_ERR_NULL_PTR;
	*out = g_hw_info;
	return LITENPU_OK;
}

uint32_t litenpu_get_num_cores(const litenpu_device_t *d) { return d ? d->num_cores : 0u; }
int litenpu_get_core_caps(const litenpu_device_t *d, uint32_t c, litenpu_core_caps_t *o)
{
	if (!d || !o || c >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	*o = d->cores[c].caps;
	return LITENPU_OK;
}
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *d)
{
	return d ? d->default_timeout_ms : 0u;
}
int litenpu_sched_watchdog_poll(litenpu_device_t *d, uint32_t cid, bool *reset_out)
{
	(void)d; (void)cid;
	if (reset_out)
		*reset_out = false;
	return LITENPU_OK;
}
int litenpu_sched_release_begin(litenpu_device_t *d)
{
	if (!d)
		return LITENPU_ERR_NULL_PTR;
	litenpu_dev_lock(d);
	return LITENPU_OK;
}
void litenpu_sched_release_fence_locked(litenpu_device_t *d, const litenpu_fence_t *f,
					uint32_t *dirty_core_mask)
{
	(void)d; (void)f; (void)dirty_core_mask;
}
void litenpu_sched_release_finish(litenpu_device_t *d, uint32_t dirty_core_mask)
{
	(void)dirty_core_mask;
	if (d)
		litenpu_dev_unlock(d);
}
int litenpu_sched_reset_core_locked(litenpu_device_t *d, uint32_t c, bool w,
				    int32_t e, uint32_t f, bool h)
{
	(void)d; (void)c; (void)w; (void)e; (void)f; (void)h;
	return 0;
}

/* Stub mirroring the scheduler-wide narrow accessor (real accessor is compiled/used in
 * test_kernel_profile_consistency via the kernel-shared scheduler subset). */
int litenpu_sched_core_telemetry(litenpu_device_t *dev, uint32_t core_id,
				 litenpu_sched_core_telemetry_t *out)
{
	if (!dev || !out)
		return LITENPU_ERR_NULL_PTR;
	if (core_id >= dev->num_cores || core_id >= LITENPU_MAX_CORES)
		return LITENPU_ERR_INVALID_ARG;
	memset(out, 0, sizeof(*out));
	out->active_jobs = dev->cores[core_id].active_jobs;
	out->in_flight_descs = dev->cores[core_id].sw_wptr - dev->cores[core_id].hw_rptr;
	out->queued_descs = dev->cores[core_id].queued_descs;
	out->watchdog_resets = dev->cores[core_id].stats.watchdog_resets;
	out->reset_epoch = dev->cores[core_id].reset_epoch;
	out->completed_jobs = dev->cores[core_id].stats.completed_jobs;
	return LITENPU_OK;
}

/* ---- Environment --------------------------------------------------------------------------- */

static void init_file(struct npu_file *nf, struct npu_dev *nd,
		      u32 tgid, u32 pid, const char *comm)
{
	u32 c;

	memset(nf, 0, sizeof(*nf));
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	nf->tgid = tgid;
	nf->pid = pid;
	strscpy(nf->comm, comm, sizeof(nf->comm));
	atomic64_set(&nf->submitted_jobs, 0);
	atomic64_set(&nf->completed_jobs, 0);
	atomic64_set(&nf->failed_jobs, 0);
	for (c = 0u; c < LITENPU_MAX_CORES; ++c)
		atomic64_set(&nf->per_core_busy_cycles[c], 0);
}

static void env_init(void)
{
	memset(&g_nd, 0, sizeof(g_nd));
	memset(&g_ldev, 0, sizeof(g_ldev));
	memset(&g_info, 0, sizeof(g_info));
	memset(&g_stats, 0, sizeof(g_stats));
	memset(g_perf, 0, sizeof(g_perf));
	memset(g_stall, 0, sizeof(g_stall));
	memset(g_total_busy, 0, sizeof(g_total_busy));
	memset(g_total_stall, 0, sizeof(g_total_stall));
	memset(&g_hw_info, 0, sizeof(g_hw_info));
	g_hw_info.abi_version = LITENPU_HW_INFO_ABI_VERSION;
	g_hw_info.struct_size = (u32)sizeof(g_hw_info);
	g_hw_info.info_flags = LITENPU_HW_INFO_FLAG_CLOCKS_VALID |
			       LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY |
			       LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID;
	g_hw_info.num_cores = 2u;
	g_hw_info.hw_abi_version = 3u;
	g_hw_info.drv_version = 0x00040000u;
	g_hw_info.tile_m = 16u;
	g_hw_info.tile_n = 16u;
	g_hw_info.tile_k = 16u;
	g_hw_info.simd_k = 8u;
	g_hw_info.lanes_n = 8u;
	g_hw_info.dma_bytes = 16u;
	g_hw_info.feature_mask = 0xFu;
	g_hw_info.feature_mask_any = 0xFu;
	g_hw_info.dtype_mask = 0x76u;
	g_hw_info.cmdq_fifo_depth = 32u;
	g_hw_info.max_ring_order = 16u;
	g_hw_info.mem_is_device_local = 1u;
	g_hw_info.phys_addr_bits = 48u;
	g_hw_info.hw_config_id = 0x1234ABCDu;
	g_hw_info.sys_clk_hz = 100000000ULL;
	g_hw_info.npu_clk_hz = 200000000ULL;
	g_hw_info.vram_bytes = 128ULL * 1024ULL * 1024ULL;
	g_hw_info.onchip_per_core_bytes = 65536ULL;
	g_hw_info.onchip_total_bytes = 131072ULL;
	g_hw_info.mem_total_bytes = 128ULL * 1024ULL * 1024ULL;

	g_nd.transport = &g_tr;
	g_nd.ldev = &g_ldev;
	g_nd.num_cores = 2u;
	npu_mem_backend_init_kind(&g_nd, NPU_MEM_KIND_CARVEOUT, false, false, NULL);
	g_nd.pool_size = 0x20000000ULL;
	g_nd.mem_free_bytes = 0x1F000000ULL;
	mutex_init(&g_nd.obj_lock);
	idr_init(&g_nd.bo_idr);
	idr_init(&g_nd.graph_idr);
	idr_init(&g_nd.fence_idr);
	spin_lock_init(&g_nd.irq_lock);
	INIT_LIST_HEAD(&g_nd.file_list);

	g_ldev.num_cores = 2u;
	g_ldev.default_timeout_ms = 100u;
	g_ldev.cores[0].active_jobs = 2u;
	g_ldev.cores[0].sw_wptr = 5u;
	g_ldev.cores[0].hw_rptr = 2u;
	g_ldev.cores[0].queued_descs = 1u;
	g_ldev.cores[0].stats.watchdog_resets = 4u;
	g_ldev.cores[0].stats.completed_jobs = 99u;
	g_ldev.cores[0].reset_epoch = 7u;
	g_ldev.cores[1].active_jobs = 1u;
	g_ldev.cores[1].sw_wptr = 3u;
	g_ldev.cores[1].hw_rptr = 1u;
	g_ldev.cores[1].queued_descs = 2u;
	g_ldev.cores[1].stats.watchdog_resets = 6u;
	g_ldev.cores[1].stats.completed_jobs = 101u;
	g_ldev.cores[1].reset_epoch = 9u;

	g_info.num_cores = 2u;
	g_info.mem_total_bytes = 111ULL;
	g_info.mem_free_bytes = 222ULL;
	g_info.drv_version = 0x00040000u;
	g_info.name[0] = 'm';
	g_info.name[1] = '\0';

	g_stats.num_cores = 2u;
	g_stats.watchdog_resets = 11u;
	g_stats.active_jobs = 3u;
	g_stats.peak_qdepth = 17u;
	g_stats.submitted_jobs = 1000ULL;
	g_stats.completed_jobs = 900ULL;
	g_stats.failed_jobs = 5ULL;

	g_bus_h2c = 0x112233445566ULL;
	g_bus_c2h = 0x665544332211ULL;
	g_next_dev_addr = 0x100000ULL;
	g_bo_alloc_fail = 0;
	g_bo_alloc_calls = 0;
	g_bo_free_calls = 0;
	g_prep_calls = 0;
	g_finish_calls = 0;
	g_poll_mode = 0;
	g_poll_calls = 0;
	g_submit_budget = 100000;
	g_submit_calls = 0;
	g_next_job_id = 1;
	g_submit_core_id = 0u;
	g_file_frees = 0;
	g_release_checks = 0;
	g_poll_pending_left = 0;
	g_poll_pending_cycles = 0ULL;
	g_wait_calls = 0;

	init_file(&g_nf1, &g_nd, 1001u, 1002u, "procA");
	init_file(&g_nf2, &g_nd, 2001u, 2002u, "procB");
	init_file(&g_nf3, &g_nd, 3001u, 3002u, "closing");
	list_add_tail(&g_nf1.file_node, &g_nd.file_list);
	list_add_tail(&g_nf2.file_node, &g_nd.file_list);
	list_add_tail(&g_nf3.file_node, &g_nd.file_list);
	g_nf3.closing = true;
}

static void reset_attribution_state(void)
{
	u32 c;

	g_nd.telemetry_attr_valid = false;
	for (c = 0u; c < LITENPU_MAX_CORES; ++c) {
		g_nd.telemetry_attr_hw_cycles[c] = 0ULL;
		g_nd.cores[c].last_perf_cyc = 0u;
		g_nd.cores[c].last_stall_cyc = 0u;
		g_nd.cores[c].total_hw_cycles = 0ULL;
		g_nd.cores[c].total_stall_cycles = 0ULL;
		g_nd.cores[c].monotonic_telemetry = false;
		g_nd.cores[c].last_total_hw_cycles = 0ULL;
		g_nd.cores[c].last_total_stall_cycles = 0ULL;
		g_perf[c] = 0u;
		g_stall[c] = 0u;
		g_total_busy[c] = 0ULL;
		g_total_stall[c] = 0ULL;
		atomic64_set(&g_nf1.per_core_busy_cycles[c], 0);
		atomic64_set(&g_nf2.per_core_busy_cycles[c], 0);
		atomic64_set(&g_nf3.per_core_busy_cycles[c], 0);
	}
}

static long bo_create(struct npu_file *nf, u64 size, u32 *handle_out)
{
	struct npu_ioc_bo_create ioc;
	long rc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.size = size;
	ioc.flags = NPU_BO_FLAG_HOST_RW;
	ioc.space_hint = NPU_SPACE_OUTPUT;
	rc = npu_ioctl_bo_create(nf, (unsigned long)&ioc);
	if (rc == 0 && handle_out)
		*handle_out = ioc.handle;
	return rc;
}

static long bo_destroy(struct npu_file *nf, u32 handle)
{
	struct npu_ioc_bo_destroy ioc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.handle = handle;
	return npu_ioctl_bo_destroy(nf, (unsigned long)&ioc);
}

static void fill_binding(struct npu_space_binding *b, u32 handle)
{
	memset(b, 0, sizeof(*b));
	b->space_id = NPU_SPACE_OUTPUT;
	b->bo_handle = handle;
	b->offset = 0ULL;
	b->flags = NPU_BIND_READ | NPU_BIND_WRITE;
}

static long submit_repeat(struct npu_file *nf, const struct npu_space_binding *b,
			  u32 num_bindings, u32 repeat, u32 *fence_out)
{
	struct npu_ioc_submit ioc;
	long rc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.graph_handle = 1u;
	ioc.num_bindings = num_bindings;
	ioc.bindings_ptr = num_bindings ? (u64)(uintptr_t)b : 0ULL;
	ioc.priority = NPU_PRIO_NORMAL;
	ioc.repeat = repeat;
	rc = npu_ioctl_submit(nf, (unsigned long)&ioc);
	if (rc == 0 && fence_out)
		*fence_out = ioc.fence_id;
	return rc;
}

static long wait_fence_mode(struct npu_file *nf, u32 fid, int mode)
{
	struct npu_ioc_wait w;
	long rc;

	g_poll_mode = mode;
	memset(&w, 0, sizeof(w));
	w.fence_id = fid;
	w.timeout_ms = 50u;
	rc = npu_ioctl_wait(nf, (unsigned long)&w);
	g_poll_mode = 0;
	return rc;
}

int main(void)
{
	struct npu_ioc_telemetry t;
	struct npu_ioc_clients_query q;
	struct npu_ioc_client_telemetry recs[4];
	u32 bo1 = 0u, bo2 = 0u, fid1 = 0u, fid2 = 0u, fid3 = 0u;
	u32 bo_ok = 0u;
	long rc;

	env_init();
	kshim_time_ns = 1234567890123ULL;

	/* 1. UAPI validation + telemetry population. */
	t.abi_version = 2u;
	t.struct_size = (u32)sizeof(t);
	rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
	CHECK("telemetry_reject_bad_abi", rc == -EINVAL);
	memset(&t, 0, sizeof(t));
	t.abi_version = NPU_UAPI_ABI_VERSION;
	t.struct_size = (u32)sizeof(t) - 1u;
	rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
	CHECK("telemetry_reject_bad_size", rc == -EINVAL);

	g_perf[0] = 1000u; g_stall[0] = 10u;
	g_perf[1] = 2000u; g_stall[1] = 20u;
	memset(&t, 0, sizeof(t));
	t.abi_version = NPU_UAPI_ABI_VERSION;
	t.struct_size = (u32)sizeof(t);
	rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
	CHECK("telemetry_query_ok", rc == 0);
	CHECK("telemetry_header",
	      t.abi_version == NPU_UAPI_ABI_VERSION &&
	      t.struct_size == (u32)sizeof(t) &&
	      t.timestamp_ns == 1234567890123ULL &&
	      t.num_cores == 2u && t.bus_type == NPU_BUS_TYPE_PCI);
	CHECK("telemetry_mem_reserved_pool",
	      t.mem_total_bytes == 0x20000000ULL &&
	      t.mem_free_bytes == 0x1F000000ULL);
	CHECK("telemetry_bus_bytes",
	      t.h2c_bytes == 0x112233445566ULL &&
	      t.c2h_bytes == 0x665544332211ULL);
	CHECK("telemetry_global_stats",
	      t.submitted_jobs == 1000ULL && t.completed_jobs == 900ULL &&
	      t.failed_jobs == 5ULL && t.active_jobs == 3u &&
	      t.peak_qdepth == 17u && t.watchdog_resets == 11u);
	CHECK("telemetry_core0",
	      t.cores[0].busy_cycles == 1000ULL &&
	      t.cores[0].stall_cycles == 10ULL &&
	      t.cores[0].completed_jobs == 99ULL &&
	      t.cores[0].active_jobs == 2u &&
	      t.cores[0].in_flight_descs == 3u &&
	      t.cores[0].queued_descs == 1u &&
	      t.cores[0].watchdog_resets == 4u &&
	      t.cores[0].reset_epoch == 7u &&
	      t.cores[0].reserved0 == 0u && t.cores[0].reserved1 == 0u &&
	      t.cores[0].reserved2 == 0u);
	CHECK("telemetry_core1",
	      t.cores[1].busy_cycles == 2000ULL &&
	      t.cores[1].stall_cycles == 20ULL &&
	      t.cores[1].completed_jobs == 101ULL &&
	      t.cores[1].active_jobs == 1u &&
	      t.cores[1].in_flight_descs == 2u &&
	      t.cores[1].queued_descs == 2u &&
	      t.cores[1].watchdog_resets == 6u &&
	      t.cores[1].reset_epoch == 9u);
	CHECK("telemetry_unused_cores_zero",
	      t.cores[2].busy_cycles == 0ULL && t.cores[7].completed_jobs == 0ULL);

	npu_mem_backend_init_kind(&g_nd, NPU_MEM_KIND_DMA_COHERENT, false, false, NULL);
	{
		u64 saved_pool = g_nd.pool_size;
		g_nd.pool_size = 0ULL;
		t.abi_version = NPU_UAPI_ABI_VERSION;
		t.struct_size = (u32)sizeof(t);
		rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
		CHECK("telemetry_mem_info_fallback",
		      rc == 0 && t.mem_total_bytes == 111ULL && t.mem_free_bytes == 222ULL);
		g_nd.pool_size = saved_pool;
	}
	npu_mem_backend_init_kind(&g_nd, NPU_MEM_KIND_CARVEOUT, false, false, NULL);

	g_nd.transport = &g_tr_no_bus;
	t.abi_version = NPU_UAPI_ABI_VERSION;
	t.struct_size = (u32)sizeof(t);
	rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
	CHECK("telemetry_bus_unknown_default",
	      rc == 0 && t.bus_type == NPU_BUS_TYPE_UNKNOWN &&
	      t.h2c_bytes == 0ULL && t.c2h_bytes == 0ULL);
	g_nd.transport = &g_tr;

	/* 2. Clients query validation and multi-fd listing. */
	memset(&q, 0, sizeof(q));
	q.abi_version = 2u;
	q.struct_size = (u32)sizeof(q);
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_reject_bad_abi", rc == -EINVAL);
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = (u32)sizeof(q) - 1u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_reject_bad_size", rc == -EINVAL);
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = (u32)sizeof(q);
	q.max_clients = NPU_UAPI_MAX_CLIENTS + 1u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_reject_too_many", rc == -EINVAL);
	q.max_clients = 1u;
	q.clients_ptr = 0ULL;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_reject_null_ptr", rc == -EINVAL);

	/* Count-only query: closing nf3 skipped, 2 active fds. */
	q.max_clients = 0u;
	q.clients_ptr = 0ULL;
	q.num_clients = 0u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_count_only_ok", rc == 0 && q.num_clients == 2u);

	/* Create one BO on nf2 to verify per-fd memory/bo_count fields. */
	CHECK("clients_nf2_bo_create", bo_create(&g_nf2, 4096ULL, &bo2) == 0 && bo2 != 0u);
	memset(recs, 0, sizeof(recs));
	q.max_clients = 1u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	q.num_clients = 0u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_short_write_count", rc == 0 && q.num_clients == 2u);
	CHECK("clients_short_write_nf1",
	      recs[0].tgid == 1001u && recs[0].pid == 1002u &&
	      strcmp(recs[0].comm, "procA") == 0 &&
	      recs[0].memory_bytes == 0ULL && recs[0].bo_count == 0ULL &&
	      recs[0].submitted_jobs == 0ULL && recs[0].active_jobs == 0u &&
	      recs[0].reserved0 == 0u);

	memset(recs, 0, sizeof(recs));
	q.max_clients = 4u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	q.num_clients = 0u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_full_query_ok", rc == 0 && q.num_clients == 2u);
	CHECK("clients_rec0_nf1",
	      recs[0].tgid == 1001u && recs[0].pid == 1002u &&
	      strcmp(recs[0].comm, "procA") == 0);
	CHECK("clients_rec1_nf2",
	      recs[1].tgid == 2001u && recs[1].pid == 2002u &&
	      strcmp(recs[1].comm, "procB") == 0 &&
	      recs[1].memory_bytes == 4096ULL && recs[1].bo_count == 1ULL);
	CHECK("clients_closing_fd_skipped",
	      recs[2].tgid == 0u && recs[2].pid == 0u && recs[2].comm[0] == '\0');

	/* 3. BO count/memory accounting + allocation failure rollback. */
	{
		u32 bo_a = 0u, bo_b = 0u;

		CHECK("bo_initial_zero",
		      g_nf1.bo_count == 0ULL && g_nf1.mem_bytes == 0ULL);
		CHECK("bo_create_1", bo_create(&g_nf1, 4096ULL, &bo_a) == 0 && bo_a != 0u);
		CHECK("bo_account_1",
		      g_nf1.bo_count == 1ULL && g_nf1.mem_bytes == 4096ULL);
		CHECK("bo_create_2", bo_create(&g_nf1, 8192ULL, &bo_b) == 0 && bo_b != 0u);
		CHECK("bo_account_2",
		      g_nf1.bo_count == 2ULL && g_nf1.mem_bytes == 12288ULL);

		memset(recs, 0, sizeof(recs));
		q.max_clients = 4u;
		q.clients_ptr = (u64)(uintptr_t)recs;
		rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
		CHECK("clients_mem_bo_fields",
		      rc == 0 && recs[0].memory_bytes == 12288ULL &&
		      recs[0].bo_count == 2ULL);

		g_bo_alloc_fail = 1;
		rc = bo_create(&g_nf1, 4096ULL, &bo_ok);
		g_bo_alloc_fail = 0;
		CHECK("bo_create_fail_rollback",
		      rc == -EIO && g_nf1.bo_count == 2ULL && g_nf1.mem_bytes == 12288ULL);
		CHECK("bo_destroy_1", bo_destroy(&g_nf1, bo_a) == 0 &&
		      g_nf1.bo_count == 1ULL && g_nf1.mem_bytes == 8192ULL);
		CHECK("bo_destroy_2", bo_destroy(&g_nf1, bo_b) == 0);
		CHECK("bo_account_zero",
		      g_nf1.bo_count == 0ULL && g_nf1.mem_bytes == 0ULL);
	}
	CHECK("bo_destroy_nf2", bo_destroy(&g_nf2, bo2) == 0);
	CHECK("bo_nf2_account_zero",
	      g_nf2.bo_count == 0ULL && g_nf2.mem_bytes == 0ULL);

	/* 4. Submit/completion/failure counters per repeat item. */
	memset(&g_graph, 0, sizeof(g_graph));
	g_graph.used_space_mask = 1u << NPU_SPACE_OUTPUT;
	g_graph.min_space_bytes[NPU_SPACE_OUTPUT] = 64ULL;
	CHECK("job_setup_bo", bo_create(&g_nf1, 4096ULL, &bo1) == 0 && bo1 != 0u);
	{
		struct npu_space_binding bind;

		fill_binding(&bind, bo1);
		fid1 = 0u;
		rc = submit_repeat(&g_nf1, &bind, 1u, 3u, &fid1);
		CHECK("job_submit_repeat3_ok", rc == 0 && fid1 != 0u);
		CHECK("job_submitted_counts_repeat",
		      (u64)atomic64_read(&g_nf1.submitted_jobs) == 3ULL &&
		      (u64)atomic64_read(&g_nf1.completed_jobs) == 0ULL);

		memset(recs, 0, sizeof(recs));
		q.max_clients = 4u;
		q.clients_ptr = (u64)(uintptr_t)recs;
		rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
		CHECK("clients_pending_active_fields",
		      rc == 0 && recs[0].submitted_jobs == 3ULL &&
		      recs[0].completed_jobs == 0ULL &&
		      recs[0].active_jobs == 3u &&
		      recs[0].per_core_active_jobs[0] == 3u &&
		      recs[0].per_core_active_jobs[1] == 0u);

		rc = wait_fence_mode(&g_nf1, fid1, 0);
		CHECK("job_wait_repeat3_ok", rc == 0);
		CHECK("job_completed_counts_once",
		      (u64)atomic64_read(&g_nf1.completed_jobs) == 3ULL &&
		      (u64)atomic64_read(&g_nf1.failed_jobs) == 0ULL);

		fid2 = 0u;
		rc = submit_repeat(&g_nf1, &bind, 1u, 2u, &fid2);
		CHECK("job_submit_fail_repeat2_ok", rc == 0 && fid2 != 0u);
		rc = wait_fence_mode(&g_nf1, fid2, 2);
		CHECK("job_wait_fail_etimedout", rc == -ETIMEDOUT);
		CHECK("job_failed_counts_repeat",
		      (u64)atomic64_read(&g_nf1.submitted_jobs) == 5ULL &&
		      (u64)atomic64_read(&g_nf1.completed_jobs) == 3ULL &&
		      (u64)atomic64_read(&g_nf1.failed_jobs) == 2ULL);
	}
	memset(recs, 0, sizeof(recs));
	q.max_clients = 4u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("clients_job_stats_fields",
	      rc == 0 && recs[0].submitted_jobs == 5ULL &&
	      recs[0].completed_jobs == 3ULL && recs[0].failed_jobs == 2ULL &&
	      recs[0].active_jobs == 0u &&
	      recs[0].per_core_active_jobs[0] == 0u);
	CHECK("job_cleanup_bo", bo_destroy(&g_nf1, bo1) == 0);

	/* 5. Hot-path watermark busy-cycle attribution. */
	memset(&g_graph, 0, sizeof(g_graph));
	reset_attribution_state();
	atomic64_set(&g_nf1.submitted_jobs, 0);
	atomic64_set(&g_nf1.completed_jobs, 0);
	atomic64_set(&g_nf1.failed_jobs, 0);
	atomic64_set(&g_nf2.submitted_jobs, 0);
	atomic64_set(&g_nf2.completed_jobs, 0);
	atomic64_set(&g_nf2.failed_jobs, 0);
	atomic64_set(&g_nf3.submitted_jobs, 0);
	atomic64_set(&g_nf3.completed_jobs, 0);
	atomic64_set(&g_nf3.failed_jobs, 0);
	g_next_job_id = 100ULL;
	g_submit_core_id = 0u;

	/* 5a. Count-only/full telemetry queries are pure reads; wait credits owner. */
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_submit_nf1_core0", rc == 0 && fid1 != 0u);
	g_perf[0] = 100u; g_stall[0] = 5u;
	memset(recs, 0, sizeof(recs));
	q.max_clients = 0u;
	q.clients_ptr = 0ULL;
	q.num_clients = 0u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("attr_count_query_no_side_effect",
	      rc == 0 && q.num_clients == 2u &&
	      g_nd.telemetry_attr_hw_cycles[0] == 0ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 0ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL);
	memset(recs, 0, sizeof(recs));
	q.max_clients = 4u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	q.num_clients = 0u;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("attr_full_query_no_side_effect",
	      rc == 0 && q.num_clients == 2u &&
	      g_nd.telemetry_attr_hw_cycles[0] == 0ULL &&
	      recs[0].per_core_busy_cycles[0] == 0ULL &&
	      recs[1].per_core_busy_cycles[0] == 0ULL);
	t.abi_version = NPU_UAPI_ABI_VERSION;
	t.struct_size = (u32)sizeof(t);
	rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
	CHECK("attr_telemetry_query_no_side_effect",
	      rc == 0 && t.cores[0].busy_cycles == 100ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 0ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 0ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL);
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_wait_credits_owner",
	      rc == 0 &&
	      g_nd.telemetry_attr_hw_cycles[0] == 100ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 100ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL);
	memset(recs, 0, sizeof(recs));
	q.max_clients = 4u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("attr_query_after_wait_idempotent",
	      rc == 0 && recs[0].per_core_busy_cycles[0] == 100ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 100ULL);
	{
		struct npu_ioc_wait wioc;

		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = fid1;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(&g_nf1, (unsigned long)&wioc);
		CHECK("attr_repeat_wait_enoent_no_credit",
		      rc == -ENOENT &&
		      g_nd.telemetry_attr_hw_cycles[0] == 100ULL &&
		      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 100ULL);
	}

	/* 5b. Two clients sequential on same core get exact deltas, no cross-credit. */
	g_submit_core_id = 0u;
	g_next_job_id = 101ULL;
	rc = submit_repeat(&g_nf2, NULL, 0u, 1u, &fid2);
	CHECK("attr_sequential_submit_nf2", rc == 0 && fid2 != 0u);
	g_perf[0] = 250u;
	rc = wait_fence_mode(&g_nf2, fid2, 0);
	CHECK("attr_sequential_nf2_delta",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 100ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 150ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 250ULL);
	g_next_job_id = 102ULL;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_sequential_submit_nf1", rc == 0 && fid1 != 0u);
	g_perf[0] = 400u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_sequential_nf1_delta",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 250ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 150ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 400ULL);

	/* 5c. Legacy per-activation reset heuristic still advances watermark once. */
	g_next_job_id = 103ULL;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_legacy_reset_submit", rc == 0 && fid1 != 0u);
	g_perf[0] = 100u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_legacy_reset_delta",
	      rc == 0 &&
	      g_nd.cores[0].total_hw_cycles == 500ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 500ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 350ULL);

	/* 5d. Pending poll segmented sampling credits each delta exactly once. */
	reset_attribution_state();
	g_next_job_id = 200ULL;
	g_submit_core_id = 0u;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_pending_submit", rc == 0 && fid1 != 0u);
	g_poll_calls = 0;
	g_poll_pending_left = 3;
	g_poll_pending_cycles = 100ULL;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	g_poll_pending_left = 0;
	g_poll_pending_cycles = 0ULL;
	CHECK("attr_pending_wait_ok", rc == 0 && g_poll_calls == 4);
	CHECK("attr_pending_segmented_credit_once",
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 300ULL &&
	      g_nd.cores[0].total_hw_cycles == 300ULL);
	memset(recs, 0, sizeof(recs));
	q.max_clients = 4u;
	q.clients_ptr = (u64)(uintptr_t)recs;
	rc = npu_ioctl_query_clients(&g_nf1, (unsigned long)&q);
	CHECK("attr_pending_query_idempotent",
	      rc == 0 && recs[0].per_core_busy_cycles[0] == 300ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 300ULL);
	{
		struct npu_ioc_wait wioc;

		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = fid1;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(&g_nf1, (unsigned long)&wioc);
		CHECK("attr_pending_repeat_wait_no_change",
		      rc == -ENOENT &&
		      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL &&
		      g_nd.telemetry_attr_hw_cycles[0] == 300ULL);
	}

	/* 5e. Repeat HW fence items share owner and credit the watermark once. */
	reset_attribution_state();
	g_next_job_id = 300ULL;
	g_submit_core_id = 0u;
	rc = submit_repeat(&g_nf1, NULL, 0u, 4u, &fid1);
	CHECK("attr_repeat_submit", rc == 0 && fid1 != 0u);
	{
		struct npu_fence_entry *fe = idr_find(&g_nd.fence_idr, fid1);

		CHECK("attr_repeat_items_present",
		      fe != NULL && fe->num_hw_fences == 4u);
	}
	g_perf[0] = 500u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_repeat_credit_once",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 500ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 500ULL);
	CHECK("attr_repeat_no_cross_credit",
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[1]) == 0ULL);

	/* 5f. Group fence copies share owner; sub then group wait never double-credits. */
	reset_attribution_state();
	g_next_job_id = 400ULL;
	g_submit_core_id = 0u;
	{
		struct npu_ioc_submit subs[2];
		struct npu_ioc_submit_batch bioc;
		u32 sub_fences[2] = { 0u, 0u };
		u32 i;

		for (i = 0u; i < 2u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].priority = NPU_PRIO_NORMAL;
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (u64)(uintptr_t)subs;
		bioc.fences_out_ptr = (u64)(uintptr_t)sub_fences;
		bioc.num_submits = 2u;
		bioc.flags = NPU_BATCH_GROUP_FENCE;
		rc = npu_ioctl_submit_batch(&g_nf1, (unsigned long)&bioc);
		CHECK("attr_batch_submit_ok",
		      rc == 0 && bioc.group_fence != 0u &&
		      sub_fences[0] != 0u && sub_fences[1] != 0u);
		g_perf[0] = 200u;
		rc = wait_fence_mode(&g_nf1, sub_fences[0], 0);
		CHECK("attr_batch_sub1_credit",
		      rc == 0 &&
		      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 200ULL &&
		      g_nd.telemetry_attr_hw_cycles[0] == 200ULL);
		g_perf[0] = 260u;
		rc = wait_fence_mode(&g_nf1, sub_fences[1], 0);
		CHECK("attr_batch_sub2_credit",
		      rc == 0 &&
		      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 260ULL &&
		      g_nd.telemetry_attr_hw_cycles[0] == 260ULL);
		g_perf[0] = 300u;
		rc = wait_fence_mode(&g_nf1, bioc.group_fence, 0);
		CHECK("attr_batch_group_copy_no_double",
		      rc == 0 &&
		      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL &&
		      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL &&
		      g_nd.telemetry_attr_hw_cycles[0] == 300ULL);
	}

	/* 5g. Submit failure/register-fail drain advances watermark without credit. */
	reset_attribution_state();
	g_next_job_id = 500ULL;
	g_submit_core_id = 0u;
	g_perf[0] = 700u;
	g_submit_budget = 1;
	rc = submit_repeat(&g_nf1, NULL, 0u, 2u, &fid1);
	g_submit_budget = 100000;
	CHECK("attr_submit_fail_busy", rc == -EBUSY);
	CHECK("attr_submit_fail_discard_cursor",
	      g_nd.telemetry_attr_hw_cycles[0] == 700ULL &&
	      g_nd.cores[0].total_hw_cycles == 700ULL &&
	      g_wait_calls >= 1);
	CHECK("attr_submit_fail_no_credit",
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 0ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL);
	g_next_job_id = 501ULL;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_after_fail_submit", rc == 0 && fid1 != 0u);
	g_perf[0] = 900u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_after_fail_credits_only_delta",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 200ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 900ULL);

	g_perf[0] = 1200u;
	g_next_job_id = 502ULL;
	g_nf1.closing = true;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	g_nf1.closing = false;
	CHECK("attr_register_fail_ebadf", rc == -EBADF);
	CHECK("attr_register_fail_discard_cursor",
	      g_nd.telemetry_attr_hw_cycles[0] == 1200ULL &&
	      g_nd.cores[0].total_hw_cycles == 1200ULL);
	CHECK("attr_register_fail_no_credit",
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 200ULL);
	g_next_job_id = 503ULL;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_after_register_fail_submit", rc == 0 && fid1 != 0u);
	g_perf[0] = 1500u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_after_register_fail_credits_only_delta",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 500ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 1500ULL);

	/* 5h. Closing-file release discards only touched cores; others survive. */
	reset_attribution_state();
	atomic64_set(&g_nf3.submitted_jobs, 0);
	atomic64_set(&g_nf3.completed_jobs, 0);
	atomic64_set(&g_nf3.failed_jobs, 0);
	g_next_job_id = 700ULL;
	g_submit_core_id = 0u;
	g_nf3.closing = false;
	rc = submit_repeat(&g_nf3, NULL, 0u, 1u, &fid3);
	CHECK("attr_release_submit_nf3_core0", rc == 0 && fid3 != 0u);
	g_submit_core_id = 1u;
	g_next_job_id = 701ULL;
	rc = submit_repeat(&g_nf2, NULL, 0u, 1u, &fid2);
	CHECK("attr_release_submit_nf2_core1", rc == 0 && fid2 != 0u);
	g_perf[0] = 250u; g_stall[0] = 5u;
	g_perf[1] = 400u; g_stall[1] = 2u;
	g_nf3.closing = true;
	npu_queue_release_file(&g_nf3);
	CHECK("attr_release_discards_touched_core",
	      g_nd.telemetry_attr_hw_cycles[0] == 250ULL &&
	      g_nd.cores[0].total_hw_cycles == 250ULL &&
	      (u64)atomic64_read(&g_nf3.per_core_busy_cycles[0]) == 0ULL);
	CHECK("attr_release_preserves_untouched_cursor",
	      g_nd.telemetry_attr_hw_cycles[1] == 0ULL &&
	      g_nd.cores[1].total_hw_cycles == 0ULL);
	CHECK("attr_release_removed_fences",
	      list_empty(&g_nf3.fence_list) &&
	      idr_find(&g_nd.fence_idr, fid3) == NULL &&
	      g_nf3.refcount.refcount == 1 &&
	      g_nf2.refcount.refcount == 2);
	g_perf[1] = 550u;
	rc = wait_fence_mode(&g_nf2, fid2, 0);
	CHECK("attr_release_preserves_other_client_core1",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[1]) == 550ULL &&
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) == 0ULL &&
	      g_nd.telemetry_attr_hw_cycles[1] == 550ULL);
	g_submit_core_id = 0u;
	g_next_job_id = 702ULL;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_release_future_submit_core0", rc == 0 && fid1 != 0u);
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_release_closing_cycles_not_credited",
	      rc == 0 &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 0ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 250ULL);
	{
		u64 core_hw = 0ULL;
		u64 sum_c0;
		u64 sum_c1;
		u32 c;

		for (c = 0u; c < 2u; ++c)
			npu_kernel_sample_core_cycles(&g_nd, c, &core_hw, NULL);
		sum_c0 = (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) +
			 (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) +
			 (u64)atomic64_read(&g_nf3.per_core_busy_cycles[0]);
		sum_c1 = (u64)atomic64_read(&g_nf1.per_core_busy_cycles[1]) +
			 (u64)atomic64_read(&g_nf2.per_core_busy_cycles[1]) +
			 (u64)atomic64_read(&g_nf3.per_core_busy_cycles[1]);
		CHECK("attr_invariant_clients_le_core_total",
		      sum_c0 <= g_nd.cores[0].total_hw_cycles &&
		      sum_c1 <= g_nd.cores[1].total_hw_cycles);
		(void)core_hw;
	}

	/* 5i. Out-of-order samples never rewind the watermark or double-credit. */
	reset_attribution_state();
	g_next_job_id = 800ULL;
	g_submit_core_id = 0u;
	rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &fid1);
	CHECK("attr_watermark_submit", rc == 0 && fid1 != 0u);
	npu_telemetry_sync_core(&g_nd, 0u, 200ULL, true);
	CHECK("attr_watermark_forward_credit",
	      g_nd.telemetry_attr_hw_cycles[0] == 200ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 200ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 100ULL, true);
	CHECK("attr_watermark_stale_no_rewind",
	      g_nd.telemetry_attr_hw_cycles[0] == 200ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 200ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 300ULL, true);
	CHECK("attr_watermark_next_credits_only_delta",
	      g_nd.telemetry_attr_hw_cycles[0] == 300ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 250ULL, false);
	CHECK("attr_watermark_stale_discard_no_rewind",
	      g_nd.telemetry_attr_hw_cycles[0] == 300ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 400ULL, false);
	CHECK("attr_watermark_discard_advances",
	      g_nd.telemetry_attr_hw_cycles[0] == 400ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 350ULL, true);
	CHECK("attr_watermark_stale_after_discard",
	      g_nd.telemetry_attr_hw_cycles[0] == 400ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 300ULL);
	npu_telemetry_sync_core(&g_nd, 0u, 450ULL, true);
	CHECK("attr_watermark_tail_delta",
	      g_nd.telemetry_attr_hw_cycles[0] == 450ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 350ULL);
	g_perf[0] = 450u;
	rc = wait_fence_mode(&g_nf1, fid1, 0);
	CHECK("attr_watermark_wait_cleanup_no_double",
	      rc == 0 &&
	      g_nd.cores[0].total_hw_cycles == 450ULL &&
	      g_nd.telemetry_attr_hw_cycles[0] == 450ULL &&
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) == 350ULL);
	CHECK("attr_watermark_invariant",
	      (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) +
	      (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) +
	      (u64)atomic64_read(&g_nf3.per_core_busy_cycles[0]) <=
	      g_nd.cores[0].total_hw_cycles);

	/* 6. Hardware info UAPI + monotonic lifetime telemetry counters. */
	memset(&g_graph, 0, sizeof(g_graph));
	reset_attribution_state();
	{
		struct npu_ioc_hw_info hi;
		struct npu_ioc_device_stats dstats;
		struct npu_ioc_wait wioc;
		u64 s_hw = 0ULL, s_st = 0ULL;
		u32 c;
		u32 mfid = 0u;

		memset(&hi, 0, sizeof(hi));
		hi.abi_version = 2u;
		hi.struct_size = (u32)sizeof(hi);
		rc = npu_ioctl_query_hw_info(&g_nf1, (unsigned long)&hi);
		CHECK("hw_info_reject_bad_abi", rc == -EINVAL);
		memset(&hi, 0, sizeof(hi));
		hi.abi_version = NPU_UAPI_ABI_VERSION;
		hi.struct_size = (u32)sizeof(hi) - 1u;
		rc = npu_ioctl_query_hw_info(&g_nf1, (unsigned long)&hi);
		CHECK("hw_info_reject_bad_size", rc == -EINVAL);

		memset(&hi, 0, sizeof(hi));
		hi.abi_version = NPU_UAPI_ABI_VERSION;
		hi.struct_size = (u32)sizeof(hi);
		rc = npu_ioctl_query_hw_info(&g_nf1, (unsigned long)&hi);
		CHECK("hw_info_query_ok", rc == 0);
		CHECK("hw_info_header",
		      hi.abi_version == NPU_UAPI_ABI_VERSION &&
		      hi.struct_size == (u32)sizeof(hi) &&
		      hi.num_cores == 2u && hi.hw_abi_version == 3u);
		CHECK("hw_info_fields",
		      hi.info_flags == g_hw_info.info_flags &&
		      hi.sys_clk_hz == 100000000ULL &&
		      hi.npu_clk_hz == 200000000ULL &&
		      hi.hw_config_id == 0x1234ABCDu &&
		      hi.tile_m == 16u && hi.tile_n == 16u && hi.tile_k == 16u &&
		      hi.simd_k == 8u && hi.lanes_n == 8u && hi.dma_bytes == 16u &&
		      hi.dtype_mask == 0x76u && hi.cmdq_fifo_depth == 32u &&
		      hi.max_ring_order == 16u && hi.phys_addr_bits == 48u &&
		      hi.vram_bytes == g_hw_info.vram_bytes &&
		      hi.onchip_per_core_bytes == 65536ULL &&
		      hi.onchip_total_bytes == 131072ULL &&
		      hi.mem_total_bytes == g_nd.pool_size);

		/* Legacy bitstream info: flags/clocks/config_id all zero. */
		{
			u32 saved_flags = g_hw_info.info_flags;
			u32 saved_cfg = g_hw_info.hw_config_id;
			u64 saved_sys = g_hw_info.sys_clk_hz;
			u64 saved_npu = g_hw_info.npu_clk_hz;

			g_hw_info.info_flags = 0u;
			g_hw_info.hw_config_id = 0u;
			g_hw_info.sys_clk_hz = 0ULL;
			g_hw_info.npu_clk_hz = 0ULL;
			memset(&hi, 0, sizeof(hi));
			hi.abi_version = NPU_UAPI_ABI_VERSION;
			hi.struct_size = (u32)sizeof(hi);
			rc = npu_ioctl_query_hw_info(&g_nf1, (unsigned long)&hi);
			CHECK("hw_info_legacy_flags_zero",
			      rc == 0 && hi.info_flags == 0u &&
			      hi.sys_clk_hz == 0ULL && hi.npu_clk_hz == 0ULL &&
			      hi.hw_config_id == 0u);
			g_hw_info.info_flags = saved_flags;
			g_hw_info.hw_config_id = saved_cfg;
			g_hw_info.sys_clk_hz = saved_sys;
			g_hw_info.npu_clk_hz = saved_npu;
		}

		/* Enable monotonic lifetime counters on both cores; baseline at raw
		 * totals so software totals start at zero and survive soft resets. */
		for (c = 0u; c < 2u; ++c) {
			g_nd.cores[c].monotonic_telemetry = true;
			g_nd.cores[c].last_total_hw_cycles = 1000ULL * (u64)(c + 1u);
			g_nd.cores[c].last_total_stall_cycles = 100ULL * (u64)(c + 1u);
			g_nd.cores[c].total_hw_cycles = 0ULL;
			g_nd.cores[c].total_stall_cycles = 0ULL;
			g_nd.cores[c].last_perf_cyc = 0u;
			g_nd.cores[c].last_stall_cyc = 0u;
			g_total_busy[c] = 1000ULL * (u64)(c + 1u);
			g_total_stall[c] = 100ULL * (u64)(c + 1u);
		}
		npu_kernel_sample_core_cycles(&g_nd, 0u, &s_hw, &s_st);
		CHECK("mono_baseline_zero", s_hw == 0ULL && s_st == 0ULL);

		/* Guarded doorbell/abort/soft-reset writes must not reset the baseline. */
		g_nd.ldev = &g_ldev;
		CHECK("mono_guarded_wptr_write",
		      npu_core_cycles_guarded_reg_write(&g_nd, 0u,
							LITENPU_REG_CMDQ_WPTR,
							1u));
		g_total_busy[0] = 1500ULL;
		g_total_stall[0] = 130ULL;
		npu_kernel_sample_core_cycles(&g_nd, 0u, &s_hw, &s_st);
		CHECK("mono_cross_activation_no_drop",
		      s_hw == 500ULL && s_st == 30ULL);

		CHECK("mono_guarded_soft_reset_write",
		      npu_core_cycles_guarded_reg_write(&g_nd, 0u,
							LITENPU_REG_CTRL,
							LITENPU_CTRL_SOFT_RESET));
		g_total_busy[0] = 1800ULL;
		g_total_stall[0] = 160ULL;
		npu_kernel_sample_core_cycles(&g_nd, 0u, &s_hw, &s_st);
		CHECK("mono_cross_soft_reset_no_drop",
		      s_hw == 800ULL && s_st == 60ULL);

		/* Hardware hard reset (raw < last) adds the new raw progress. */
		g_total_busy[0] = 100ULL;
		g_total_stall[0] = 10ULL;
		npu_kernel_sample_core_cycles(&g_nd, 0u, &s_hw, &s_st);
		CHECK("mono_hard_reset_delta_is_raw",
		      s_hw == 900ULL && s_st == 70ULL);
		g_total_busy[0] = 300ULL;
		g_total_stall[0] = 30ULL;
		npu_kernel_sample_core_cycles(&g_nd, 0u, &s_hw, &s_st);
		CHECK("mono_after_hard_reset_continues",
		      s_hw == 1100ULL && s_st == 90ULL);

		/* Core 1 progress toward query stats / telemetry sums. */
		g_total_busy[1] = 3500ULL;
		g_total_stall[1] = 500ULL;
		npu_kernel_sample_core_cycles(&g_nd, 1u, &s_hw, &s_st);
		CHECK("mono_core1_total", s_hw == 1500ULL && s_st == 300ULL);

		memset(&dstats, 0, sizeof(dstats));
		rc = npu_ioctl_query_stats(&g_nf1, (unsigned long)&dstats);
		CHECK("mono_query_stats_sum_ok",
		      rc == 0 &&
		      dstats.total_hw_cycles == 2600ULL &&
		      dstats.total_stall_cycles == 390ULL);
		g_total_busy[0] = 400ULL;
		g_total_stall[0] = 40ULL;
		memset(&dstats, 0, sizeof(dstats));
		rc = npu_ioctl_query_stats(&g_nf1, (unsigned long)&dstats);
		CHECK("mono_query_stats_no_drop",
		      rc == 0 &&
		      dstats.total_hw_cycles == 2700ULL &&
		      dstats.total_stall_cycles == 400ULL);

		/* Telemetry snapshot per-core busy/stall reflect cumulative totals. */
		memset(&t, 0, sizeof(t));
		t.abi_version = NPU_UAPI_ABI_VERSION;
		t.struct_size = (u32)sizeof(t);
		rc = npu_ioctl_query_telemetry(&g_nf1, (unsigned long)&t);
		CHECK("mono_telemetry_cumulative",
		      rc == 0 &&
		      t.cores[0].busy_cycles == 1200ULL &&
		      t.cores[0].stall_cycles == 100ULL &&
		      t.cores[1].busy_cycles == 1500ULL &&
		      t.cores[1].stall_cycles == 300ULL);

		/* Wait fence cycles use cumulative totals across activation/reset. */
		memset(&g_graph, 0, sizeof(g_graph));
		g_next_job_id = 500ULL;
		g_submit_core_id = 0u;
		rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &mfid);
		CHECK("mono_wait_submit_ok", rc == 0 && mfid != 0u);
		g_total_busy[0] = 700ULL;
		g_total_stall[0] = 70ULL;
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = mfid;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(&g_nf1, (unsigned long)&wioc);
		CHECK("mono_wait_cycles_ok",
		      rc == 0 && wioc.status == 0 &&
		      wioc.hw_cycles == 300ULL && wioc.stall_cycles == 30ULL);

		CHECK("mono_guarded_soft_reset_second",
		      npu_core_cycles_guarded_reg_write(&g_nd, 0u,
							LITENPU_REG_CTRL,
							LITENPU_CTRL_SOFT_RESET));
		g_total_busy[0] = 1000ULL;
		g_total_stall[0] = 100ULL;
		rc = submit_repeat(&g_nf1, NULL, 0u, 1u, &mfid);
		CHECK("mono_wait_second_submit_ok", rc == 0 && mfid != 0u);
		g_total_busy[0] = 1300ULL;
		g_total_stall[0] = 130ULL;
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = mfid;
		wioc.timeout_ms = 50u;
		rc = npu_ioctl_wait(&g_nf1, (unsigned long)&wioc);
		CHECK("mono_wait_cycles_after_soft_reset",
		      rc == 0 && wioc.status == 0 &&
		      wioc.hw_cycles == 300ULL && wioc.stall_cycles == 30ULL);
		{
			u64 sum_c0;
			u64 sum_c1;

			npu_kernel_sample_core_cycles(&g_nd, 0u, NULL, NULL);
			npu_kernel_sample_core_cycles(&g_nd, 1u, NULL, NULL);
			sum_c0 = (u64)atomic64_read(&g_nf1.per_core_busy_cycles[0]) +
				 (u64)atomic64_read(&g_nf2.per_core_busy_cycles[0]) +
				 (u64)atomic64_read(&g_nf3.per_core_busy_cycles[0]);
			sum_c1 = (u64)atomic64_read(&g_nf1.per_core_busy_cycles[1]) +
				 (u64)atomic64_read(&g_nf2.per_core_busy_cycles[1]) +
				 (u64)atomic64_read(&g_nf3.per_core_busy_cycles[1]);
			CHECK("mono_invariant_clients_le_core_total",
			      sum_c0 <= g_nd.cores[0].total_hw_cycles &&
			      sum_c1 <= g_nd.cores[1].total_hw_cycles);
		}
	}

	CHECK("final_nf_closing_flag", !g_nf1.closing && !g_nf2.closing);
	CHECK("final_file_refs_balanced",
	      g_nf1.refcount.refcount == 1 && g_nf2.refcount.refcount == 1 &&
	      g_nf3.refcount.refcount == 1);
	(void)g_finish_calls;
	(void)g_prep_calls;
	(void)g_release_checks;
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

MONITOR_MAIN_HARNESS_C = r'''/* Host harness: npu_open/npu_release identity capture, file_list, ioctl dispatch. */
#include "npu_main.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return NULL; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
static int g_put_device_calls;
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; g_put_device_calls++; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct cdev *cdev_alloc(void) { return NULL; }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { (void)c; }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n) { (void)d; (void)f; (void)c; (void)n; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p, void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }

int npu_pool_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_pool_destroy(struct npu_dev *nd) { (void)nd; }
long npu_ioctl_bo_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_create_v4(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x410; }
long npu_ioctl_bo_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_map(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_sync(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_sync_v4(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x413; }
long npu_ioctl_bo_import_dmabuf(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x414; }
long npu_ioctl_bo_export_dmabuf(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x415; }
long npu_ioctl_bo_write(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x416; }
long npu_ioctl_bo_read(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x417; }
long npu_ioctl_bo_query(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x418; }
long npu_ioctl_bo_import_userptr(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x419; }
int npu_bo_mmap(struct file *f, struct vm_area_struct *v) { (void)f; (void)v; return 0; }
static int g_release_order_ok;
void npu_mem_release_file(struct npu_file *nf)
{
	if (nf->closing && list_empty(&nf->file_node))
		g_release_order_ok++;
}
long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { (void)nd; }
long npu_ioctl_query_device(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_stats(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long a)
{ (void)nf; (void)a; return 0x601; }
long npu_ioctl_query_clients(struct npu_file *nf, unsigned long a)
{ (void)nf; (void)a; return 0x602; }
long npu_ioctl_submit(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_wait(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
__poll_t npu_queue_poll(struct file *f, struct poll_table_struct *w) { (void)f; (void)w; return 0; }
void npu_queue_release_file(struct npu_file *nf)
{
	if (nf->closing && list_empty(&nf->file_node))
		g_release_order_ok++;
}
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }

int main(void)
{
	struct device parent_dev;
	struct inode inode;
	struct file filp;
	struct npu_dev *nd;
	struct npu_file *nf1;
	struct npu_file *nf2;
	unsigned long long hw = 0ULL;
	unsigned long long st = 0ULL;
	int rc;

	memset(&parent_dev, 0, sizeof(parent_dev));
	memset(&inode, 0, sizeof(inode));
	memset(&filp, 0, sizeof(filp));

	nd = npu_dev_alloc(&parent_dev);
	CHECK("main_dev_alloc_ok", nd != NULL);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	npu_devt_base = MKDEV(242, 0);
	npu_devs[0] = nd;
	inode.minor = 0u;

	kshim_current_task.tgid = 1234;
	kshim_current_task.pid = 5678;
	strscpy(kshim_current_task.comm, "proc-one", sizeof(kshim_current_task.comm));
	rc = npu_open(&inode, &filp);
	CHECK("main_open_first_ok", rc == 0 && filp.private_data != NULL);
	nf1 = filp.private_data;
	CHECK("main_first_identity",
	      nf1->tgid == 1234u && nf1->pid == 5678u &&
	      strcmp(nf1->comm, "proc-one") == 0);
	CHECK("main_first_linked",
	      !list_empty(&nf1->file_node) &&
	      nd->file_list.next == &nf1->file_node &&
	      !list_empty(&nd->file_list));
	CHECK("main_first_counters_zero",
	      nf1->mem_bytes == 0ULL && nf1->bo_count == 0ULL &&
	      atomic64_read(&nf1->submitted_jobs) == 0 &&
	      atomic64_read(&nf1->completed_jobs) == 0 &&
	      atomic64_read(&nf1->failed_jobs) == 0 &&
	      atomic64_read(&nf1->per_core_busy_cycles[0]) == 0);

	CHECK("main_dispatch_telemetry", npu_ioctl_dispatch(nf1, NPU_IOC_QUERY_TELEMETRY, 0UL) == 0x601);
	CHECK("main_dispatch_clients", npu_ioctl_dispatch(nf1, NPU_IOC_QUERY_CLIENTS, 0UL) == 0x602);

	kshim_current_task.tgid = 2222;
	kshim_current_task.pid = 3333;
	strscpy(kshim_current_task.comm, "proc-two", sizeof(kshim_current_task.comm));
	{
		struct file filp2;
		memset(&filp2, 0, sizeof(filp2));
		rc = npu_open(&inode, &filp2);
		CHECK("main_open_second_ok", rc == 0 && filp2.private_data != NULL);
		nf2 = filp2.private_data;
		CHECK("main_second_identity_distinct",
		      nf2 != nf1 && nf2->tgid == 2222u && nf2->pid == 3333u &&
		      strcmp(nf2->comm, "proc-two") == 0 &&
		      nf2->file_node.prev == &nf1->file_node &&
		      nf1->file_node.next == &nf2->file_node);
		CHECK("main_release_second_ok", npu_release(&inode, &filp2) == 0);
	}
	CHECK("main_release_removes_and_marks_closing",
	      g_release_order_ok == 2 && list_empty(&nd->file_list) == 0 &&
	      nd->file_list.next == &nf1->file_node &&
	      nd->file_list.prev == &nf1->file_node);

	/* Keep an extra nf ref so we can inspect it after npu_release drops the file ref. */
	kref_get(&nf1->refcount);
	rc = npu_release(&inode, &filp);
	CHECK("main_release_first_ok", rc == 0 && filp.private_data == NULL);
	CHECK("main_release_first_state",
	      nf1->closing && list_empty(&nf1->file_node) &&
	      list_empty(&nd->file_list) && g_release_order_ok == 4);
	npu_file_put(nf1);
	CHECK("main_file_freed", g_put_device_calls == 0);

	npu_dev_put(nd);
	CHECK("main_dev_release_put_device", g_put_device_calls == 1);
	(void)hw; (void)st;
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestMonitorTelemetry(KernelHostTestBase):
    def test_telemetry_clients_accounting_and_attribution_asan(self) -> None:
        out = self._build_run("monitor_telemetry_harness", MONITOR_TELEMETRY_HARNESS_C)
        for name in (
            "telemetry_reject_bad_abi", "telemetry_reject_bad_size",
            "telemetry_query_ok", "telemetry_header",
            "telemetry_mem_reserved_pool", "telemetry_bus_bytes",
            "telemetry_global_stats", "telemetry_core0", "telemetry_core1",
            "telemetry_unused_cores_zero", "telemetry_mem_info_fallback",
            "telemetry_bus_unknown_default",
            "clients_reject_bad_abi", "clients_reject_bad_size",
            "clients_reject_too_many", "clients_reject_null_ptr",
            "clients_count_only_ok", "clients_short_write_count",
            "clients_short_write_nf1", "clients_full_query_ok",
            "clients_rec0_nf1", "clients_rec1_nf2", "clients_closing_fd_skipped",
            "bo_initial_zero", "bo_create_1", "bo_account_1",
            "bo_create_2", "bo_account_2", "clients_mem_bo_fields",
            "bo_create_fail_rollback", "bo_destroy_1", "bo_destroy_2",
            "bo_account_zero", "bo_destroy_nf2", "bo_nf2_account_zero",
            "job_submit_repeat3_ok", "job_submitted_counts_repeat",
            "clients_pending_active_fields", "job_wait_repeat3_ok",
            "job_completed_counts_once", "job_submit_fail_repeat2_ok",
            "job_wait_fail_etimedout", "job_failed_counts_repeat",
            "clients_job_stats_fields", "job_cleanup_bo",
            "attr_submit_nf1_core0",
            "attr_count_query_no_side_effect", "attr_full_query_no_side_effect",
            "attr_telemetry_query_no_side_effect", "attr_wait_credits_owner",
            "attr_query_after_wait_idempotent",
            "attr_repeat_wait_enoent_no_credit",
            "attr_sequential_submit_nf2", "attr_sequential_nf2_delta",
            "attr_sequential_submit_nf1", "attr_sequential_nf1_delta",
            "attr_legacy_reset_submit", "attr_legacy_reset_delta",
            "attr_pending_submit", "attr_pending_wait_ok",
            "attr_pending_segmented_credit_once",
            "attr_pending_query_idempotent",
            "attr_pending_repeat_wait_no_change",
            "attr_repeat_submit", "attr_repeat_items_present",
            "attr_repeat_credit_once", "attr_repeat_no_cross_credit",
            "attr_batch_submit_ok", "attr_batch_sub1_credit",
            "attr_batch_sub2_credit", "attr_batch_group_copy_no_double",
            "attr_submit_fail_busy", "attr_submit_fail_discard_cursor",
            "attr_submit_fail_no_credit", "attr_after_fail_submit",
            "attr_after_fail_credits_only_delta",
            "attr_register_fail_ebadf", "attr_register_fail_discard_cursor",
            "attr_register_fail_no_credit", "attr_after_register_fail_submit",
            "attr_after_register_fail_credits_only_delta",
            "attr_release_submit_nf3_core0",
            "attr_release_submit_nf2_core1",
            "attr_release_discards_touched_core",
            "attr_release_preserves_untouched_cursor",
            "attr_release_removed_fences",
            "attr_release_preserves_other_client_core1",
            "attr_release_future_submit_core0",
            "attr_release_closing_cycles_not_credited",
            "attr_invariant_clients_le_core_total",
            "attr_watermark_submit", "attr_watermark_forward_credit",
            "attr_watermark_stale_no_rewind",
            "attr_watermark_next_credits_only_delta",
            "attr_watermark_stale_discard_no_rewind",
            "attr_watermark_discard_advances",
            "attr_watermark_stale_after_discard",
            "attr_watermark_tail_delta",
            "attr_watermark_wait_cleanup_no_double",
            "attr_watermark_invariant",
            "hw_info_reject_bad_abi", "hw_info_reject_bad_size",
            "hw_info_query_ok", "hw_info_header", "hw_info_fields",
            "hw_info_legacy_flags_zero",
            "mono_baseline_zero", "mono_guarded_wptr_write",
            "mono_cross_activation_no_drop", "mono_guarded_soft_reset_write",
            "mono_cross_soft_reset_no_drop", "mono_hard_reset_delta_is_raw",
            "mono_after_hard_reset_continues", "mono_core1_total",
            "mono_query_stats_sum_ok", "mono_query_stats_no_drop",
            "mono_telemetry_cumulative", "mono_wait_submit_ok",
            "mono_wait_cycles_ok", "mono_guarded_soft_reset_second",
            "mono_wait_second_submit_ok", "mono_wait_cycles_after_soft_reset",
            "mono_invariant_clients_le_core_total",
            "final_file_refs_balanced",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)

    def test_open_release_identity_and_dispatch_asan(self) -> None:
        out = self._build_run("monitor_main_harness", MONITOR_MAIN_HARNESS_C)
        for name in (
            "main_dev_alloc_ok", "main_open_first_ok", "main_first_identity",
            "main_first_linked", "main_first_counters_zero",
            "main_dispatch_telemetry", "main_dispatch_clients",
            "main_open_second_ok", "main_second_identity_distinct",
            "main_release_second_ok", "main_release_removes_and_marks_closing",
            "main_release_first_ok", "main_release_first_state",
            "main_file_freed", "main_dev_release_put_device",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)


if __name__ == "__main__":
    unittest.main()
