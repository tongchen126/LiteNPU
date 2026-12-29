#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 7 P7-W5a-I (MF-22) kernel queue/submit/wait/fence/range BO_SYNC tests.

Host harnesses compile the real ``driver/kernel/core/npu_queue.c`` against the
kernel API shim under ASAN+UBSAN and check:

  * allocation-count reduction with the shim allocation counters:
    - single SUBMIT (1 binding, repeat 1) = 1 kernel allocation (fence entry
      with embedded ``bo_refs[]`` / ``hw_fences[]``; no refs/items arrays);
    - 6 bindings x repeat 8 = 1 allocation (inline capacity);
    - repeat 9 = 2 allocations (heap HW-fence fallback) and balanced frees;
    - 3-item group-only kernel batch = 1 allocation total for the group fence
      (0 per-item allocations), 10-item large batch = 4 allocations (heap
      sub/batch and group-array fallbacks), per-submit fence batch = 3 fence
      allocations, per-submit + group = 3 allocations;
    - injected allocation failures (-ENOMEM), mid-loop submit failure, group
      registration failure, timeout retention, release-file cleanup all stay
      leak-free/balanced and never drop a pinned BO before HW drain;
  * exact minimal range syncs through ``prep_for_device``/``finish_for_cpu``:
    - ``min_space_bytes + max_reloc_delta`` exact offsets/lengths/directions;
    - TO_DEV only for read/RW binds, FROM_DEV only for write/RW binds;
    - ``NPU_BIND_NO_SYNC`` and non-access flags skip both directions;
    - same-BO overlapping/adjacent bindings coalesce into one exact sync
      (transitive merge included); distinct BOs stay separate;
    - shared DRAM VexRiscv single-flush fast path emits one prep/finish call
      when ``NPU_USE_VEXRISCV_FLUSH`` is compiled in, while device-local memory
      still emits per-range calls;
    - sync failure propagation and BO balance;
  * deterministic wait/wake behavior with a controlled wait hook:
    - 10 ms wait-slice fallback preserved (25 ms timeout = 10 + 10 + 5 ms
      slices, 3 hook calls, 4 polls, bounded/no busy-wait, timeout retains
      fence/BO pin, later wait completes and releases);
    - simulated IRQ before timeout wakes in one hook call / two polls with
      first slice exactly 10 ms;
    - reset/completion wake generation (``wait_seq``) and unregister wake
      predicate;
    - progress watchdog cooperative core reset + wake promptness, HW error
      skips CPU finish sync.

Artifacts stay under the repository build directory; no absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase

# Make nested ASAN leak checks deterministic when the harness itself exits.
os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")


class _Mf22KernelBase(KernelHostTestBase):
    """KernelHostTestBase with a hookable wait_event + controllable ktime shim."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        kshim = cls.shim / "kshim.h"
        text = kshim.read_text(encoding="utf-8")
        old_wait = (
            "#define wait_event_interruptible_timeout(wq, cond, to) "
            "({ (void)&(wq); (void)(to); (long)((cond) ? 1 : 0); })"
        )
        if old_wait not in text:
            raise AssertionError("KSHIM_H wait_event macro not found for MF-22 patch")
        new_wait = (
            "long kshim_wait_hook(long);\n"
            "#define wait_event_interruptible_timeout(wq, cond, to) ({ \\\n"
            "\t(void)&(wq); unsigned long _kshim_to = (to); \\\n"
            "\tlong _kshim_r = (cond) ? 1 : kshim_wait_hook((long)_kshim_to); \\\n"
            "\t_kshim_r; })"
        )
        text = text.replace(old_wait, new_wait)
        old_kt = (
            "static inline ktime_t ktime_get(void) { return 0; }\n"
            "static inline long long ktime_to_us(ktime_t t) { return t; }"
        )
        if old_kt not in text:
            raise AssertionError("KSHIM_H ktime helpers not found for MF-22 patch")
        new_kt = (
            "static long long kshim_ktime_now __attribute__((unused));\n"
            "static inline ktime_t ktime_get(void) { return (ktime_t)kshim_ktime_now; }\n"
            "static inline long long ktime_to_us(ktime_t t) { return (long long)t; }"
        )
        text = text.replace(old_kt, new_kt)
        kshim.write_text(text, encoding="utf-8")


MF22_QUEUE_HARNESS_C = r'''/* Host harness: W5a-I kernel queue allocation/range-sync/group-batch matrix. */
#define KSHIM_ALLOC_COUNTERS 1
#include "npu_queue.c"
#include "litenpu_internal.h"

unsigned long jiffies;

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

/* Shared wait hook (advances jiffies like the timeout fallback when poll stays pending). */
static int g_hook_calls;
static unsigned long g_hook_to[8];
long kshim_wait_hook(long to)
{
	if (g_hook_calls < 8)
		g_hook_to[g_hook_calls] = (unsigned long)to;
	g_hook_calls++;
	jiffies += (unsigned long)to;
	return 0;
}

/* Event log ordering (HW waits vs BO ref drops). */
enum { EV_WAIT = 1, EV_BO_PUT = 2, EV_SUBMIT = 3 };
static int g_ev[8192];
static int g_nev;
static void ev(int e) { if (g_nev < 8192) g_ev[g_nev++] = e; }
static int bo_puts_before_first_wait(void)
{
	int i, n = 0;
	for (i = 0; i < g_nev; ++i) {
		if (g_ev[i] == EV_WAIT)
			break;
		if (g_ev[i] == EV_BO_PUT)
			n++;
	}
	return n;
}

static int g_files_released;
static void file_release(struct kref *r) { (void)r; g_files_released++; }
void npu_file_put(struct npu_file *nf) { if (nf) kref_put(&nf->refcount, file_release); }

static int g_bo_live;
static struct npu_bo g_bos[16];
static int g_bos_init;
static void bo_rel(struct kref *r) { (void)r; }
static void init_bos(void)
{
	int i;
	if (g_bos_init)
		return;
	for (i = 0; i < 16; ++i) {
		memset(&g_bos[i], 0, sizeof(g_bos[i]));
		kref_init(&g_bos[i].refcount);
		g_bos[i].size = 4096ULL;
		g_bos[i].dev_addr = 0x2000ULL + (u64)i * 0x1000ULL;
	}
	g_bos_init = 1;
}
static void set_bo(u32 handle, u64 size, u64 dev_addr)
{
	init_bos();
	if (handle >= 1u && handle <= 16u) {
		g_bos[handle - 1u].size = size;
		g_bos[handle - 1u].dev_addr = dev_addr;
	}
}
void npu_bo_get(struct npu_bo *bo)
{
	if (bo) {
		kref_get(&bo->refcount);
		g_bo_live++;
	}
}
void npu_bo_put(struct npu_bo *bo)
{
	if (bo) {
		ev(EV_BO_PUT);
		g_bo_live--;
		kref_put(&bo->refcount, bo_rel);
	}
}
struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 handle, int *err_out)
{
	struct npu_bo *bo;
	(void)nf;
	init_bos();
	if (handle == 0u || handle > 16u) {
		*err_out = -ENOENT;
		return NULL;
	}
	bo = &g_bos[handle - 1u];
	kref_get(&bo->refcount);
	g_bo_live++;
	*err_out = 0;
	return bo;
}

static struct npu_graph g_graph;
static int g_graph_puts;
void npu_graph_put(struct npu_graph *g)
{
	if (g)
		g_graph_puts++;
}
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *e)
{
	(void)nf;
	if (h == 0u) {
		*e = -EINVAL;
		return NULL;
	}
	*e = 0;
	return &g_graph;
}

/* Sync transport log. */
struct sync_rec {
	u64 dev;
	u64 off;
	u64 len;
	u32 dir;
};
static struct sync_rec g_sync[128];
static int g_nsync;
static int g_prep_calls;
static int g_finish_calls;
static int g_prep_fail_at;
static int g_finish_fail_at;

static void reset_sync(void)
{
	g_nsync = 0;
	g_prep_calls = 0;
	g_finish_calls = 0;
	g_prep_fail_at = 0;
	g_finish_fail_at = 0;
}
static void record_sync(struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	if (g_nsync < 128) {
		g_sync[g_nsync].dev = bo ? bo->dev_addr : 0ULL;
		g_sync[g_nsync].off = off;
		g_sync[g_nsync].len = len;
		g_sync[g_nsync].dir = dir;
		g_nsync++;
	}
}
static int mock_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	record_sync(bo, off, len, dir);
	g_prep_calls++;
	if (g_prep_fail_at > 0 && g_prep_calls == g_prep_fail_at)
		return -EIO;
	return 0;
}
static int mock_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	record_sync(bo, off, len, dir);
	g_finish_calls++;
	if (g_finish_fail_at > 0 && g_finish_calls == g_finish_fail_at)
		return -EIO;
	return 0;
}
static int sync_is(int idx, u64 dev, u64 off, u64 len, u32 dir)
{
	if (idx < 0 || idx >= g_nsync)
		return 0;
	return g_sync[idx].dev == dev && g_sync[idx].off == off &&
	       g_sync[idx].len == len && g_sync[idx].dir == dir;
}

/* Submit / poll / wait stubs. */
static int g_submit_budget;
static int g_submit_calls;
static u64 g_next_job = 1;
static int g_poll_calls;
static int g_poll_done = 1;
static int g_poll_rc = LITENPU_POLL_DONE;
static int g_wait_calls;
int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g,
			 const litenpu_binding_table_t *bt,
			 const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
	(void)d; (void)g; (void)bt; (void)o;
	if (g_submit_budget-- <= 0)
		return LITENPU_ERR_BUSY;
	memset(out, 0, sizeof(*out));
	out->core_id = 0u;
	out->job_id = g_next_job++;
	out->target_seq = (u32)out->job_id;
	g_submit_calls++;
	ev(EV_SUBMIT);
	return LITENPU_OK;
}
int litenpu_poll(litenpu_device_t *d, litenpu_fence_t f)
{
	(void)d; (void)f;
	g_poll_calls++;
	if (!g_poll_done)
		return LITENPU_POLL_PENDING;
	return g_poll_rc;
}
int litenpu_wait(litenpu_device_t *d, litenpu_fence_t f, uint32_t t)
{
	(void)d; (void)f; (void)t;
	g_wait_calls++;
	ev(EV_WAIT);
	return LITENPU_OK;
}

void npu_init_backend_ops(struct npu_dev *nd) { (void)nd; }
void npu_init_platform_hooks(litenpu_platform_hooks_t *h) { (void)h; }
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t,
			      const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }
int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *i)
{ (void)d; (void)i; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *o)
{ (void)d; (void)o; return LITENPU_ERR_BACKEND; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }
int litenpu_sched_reset_core_locked(litenpu_device_t *d, uint32_t c, bool w,
				    int32_t e, uint32_t f, bool h)
{ (void)d; (void)c; (void)w; (void)e; (void)f; (void)h; return 0; }

/* P7.S2 narrow scheduler lifecycle API stubs (harness has no scheduler job slots/backend ops). */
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
	litenpu_core_state_t *core;
	u64 now_us;
	u64 stall_thresh_us;
	u32 cur_rptr;
	u32 cur_perf;

	if (!d || !reset_out)
		return LITENPU_ERR_NULL_PTR;
	*reset_out = false;
	if (cid >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	if (!d->ops || !d->ops->reg_read32 || !d->ops->now_us)
		return LITENPU_ERR_BACKEND;
	litenpu_dev_lock(d);
	core = &d->cores[cid];
	if (core->active_jobs == 0u) {
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	cur_rptr = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_CMDQ_RPTR);
	cur_perf = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_PERF_CYCLES);
	now_us = d->ops->now_us(d->bctx);
	if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
		core->wd_last_rptr = cur_rptr;
		core->wd_last_perf_cyc = cur_perf;
		core->wd_last_progress_us = now_us;
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	stall_thresh_us = (d->watchdog_stall_ms > 0u) ?
		((u64)d->watchdog_stall_ms * 1000ULL) :
		((u64)d->default_timeout_ms * 1000ULL);
	if (stall_thresh_us == 0ULL)
		stall_thresh_us = 5000000ULL;
	if (now_us > core->wd_last_progress_us &&
	    (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
		core->stats.dma_timeout_count += 1u;
		core->stats.last_err_idx = cur_rptr;
		core->stats.last_cmdq_status = d->ops->reg_read32(
			d->bctx, cid, LITENPU_REG_CMDQ_STATUS);
		(void)litenpu_sched_reset_core_locked(
			d, cid, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
		*reset_out = true;
	}
	litenpu_dev_unlock(d);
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
					uint32_t *dirty_mask)
{
	(void)d; (void)f; (void)dirty_mask;
	/* No scheduler job slots exist in this harness: unknown pending fences are ignored. */
}
void litenpu_sched_release_finish(litenpu_device_t *d, uint32_t dirty_mask)
{
	u32 c;

	if (!d)
		return;
	for (c = 0u; c < d->num_cores; ++c) {
		if (dirty_mask & (1u << c))
			(void)litenpu_sched_reset_core_locked(
				d, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
	}
	litenpu_dev_unlock(d);
}

static int g_irq_pending;
static int g_irq_reg_reads;
static int g_irq_reg_writes;
static u32 reg_read(struct npu_dev *nd, u32 c, u32 o)
{
	(void)nd; (void)c;
	if (o == LITENPU_REG_IRQ_STATUS) {
		g_irq_reg_reads++;
		if (g_irq_pending)
			return LITENPU_IRQ_FENCE_DONE;
	}
	return 0u;
}
static void reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{
	(void)nd; (void)c; (void)v;
	if (o == LITENPU_REG_IRQ_STATUS)
		g_irq_reg_writes++;
}
static const struct npu_transport_ops g_tr = {
	.name            = "mf22",
	.reg_read32      = reg_read,
	.reg_write32     = reg_write,
	.prep_for_device = mock_prep,
	.finish_for_cpu  = mock_finish,
};

static struct npu_dev *mk_nd(struct npu_file **nf_out)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	struct npu_file *nf = calloc(1, sizeof(*nf));
	litenpu_device_t *ldev = calloc(1, sizeof(*ldev));
	nd->transport = &g_tr;
	nd->num_cores = 1u;
	nd->ldev = ldev;
	ldev->default_timeout_ms = 100u;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->fence_idr);
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	*nf_out = nf;
	return nd;
}

static int idr_count(struct npu_dev *nd)
{
	int i, n = 0;
	for (i = 0; i < 64; ++i)
		if (nd->fence_idr.slots[i])
			n++;
	return n;
}

static void reset_graph(void)
{
	memset(&g_graph, 0, sizeof(g_graph));
}

static void all_reset(struct npu_dev *nd)
{
	g_submit_budget = 100000;
	g_submit_calls = 0;
	g_poll_calls = 0;
	g_wait_calls = 0;
	g_poll_done = 1;
	g_poll_rc = LITENPU_POLL_DONE;
	g_nev = 0;
	g_hook_calls = 0;
	jiffies = 0u;
	g_graph_puts = 0;
	(void)nd;
}

static long submit_single(struct npu_file *nf,
			  const struct npu_space_binding *binds, u32 nb,
			  u32 repeat, u32 *fence_out)
{
	struct npu_ioc_submit ioc;
	long rc;
	memset(&ioc, 0, sizeof(ioc));
	ioc.graph_handle = 1u;
	ioc.num_bindings = nb;
	ioc.bindings_ptr = nb ? (uintptr_t)binds : 0ULL;
	ioc.priority = NPU_PRIO_NORMAL;
	ioc.repeat = repeat;
	rc = npu_ioctl_submit(nf, (unsigned long)&ioc);
	if (rc == 0 && fence_out)
		*fence_out = ioc.fence_id;
	return rc;
}

static long wait_fid(struct npu_file *nf, u32 fid, u32 timeout_ms,
		     struct npu_ioc_wait *out)
{
	struct npu_ioc_wait w;
	long rc;
	memset(&w, 0, sizeof(w));
	w.fence_id = fid;
	w.timeout_ms = timeout_ms;
	rc = npu_ioctl_wait(nf, (unsigned long)&w);
	if (out)
		*out = w;
	return rc;
}

static void alloc_balance(const char *name)
{
	if (kshim_alloc_calls != kshim_free_calls) {
		printf("FAIL alloc_balance_%s calls=%lu frees=%lu\n",
		       name, kshim_alloc_calls, kshim_free_calls);
		g_fail++;
	} else {
		printf("PASS alloc_balance_%s\n", name);
	}
}

static void fill_binding(struct npu_space_binding *b, u32 space, u32 handle,
			 u64 off, u32 flags)
{
	memset(b, 0, sizeof(*b));
	b->space_id = space;
	b->bo_handle = handle;
	b->offset = off;
	b->flags = flags;
}

/* Allocation budget / lifetime scenarios. */
static void test_alloc_scenarios(struct npu_dev *nd, struct npu_file *nf)
{
	struct npu_space_binding binds[6];
	struct npu_ioc_wait wioc;
	struct npu_fence_entry *fe;
	u32 fid = 0, i;
	unsigned long a0, a1, f1;
	long rc;

	/* 1. Single SUBMIT 1 binding, repeat 1: 1 allocation, inline arrays. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 32u;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	kshim_alloc_reset();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	a0 = kshim_alloc_calls;
	a1 = kshim_alloc_attempts;
	CHECK("alloc_single_submit_ok", rc == 0 && fid != 0u);
	CHECK("alloc_single_one_alloc", a0 == 1u && a1 == 1u);
	fe = idr_find(&nd->fence_idr, fid);
	CHECK("alloc_single_inline_bo_refs",
	      fe != NULL && fe->bo_refs == fe->inline_bo_refs && fe->num_bo_refs == 1u);
	CHECK("alloc_single_inline_hw_fences",
	      fe != NULL && fe->hw_fences == fe->inline_hw_fences &&
	      fe->num_hw_fences == 1u);
	CHECK("alloc_single_bo_pinned", g_bo_live == 1);
	rc = wait_fid(nf, fid, 50u, &wioc);
	f1 = kshim_free_calls;
	CHECK("alloc_single_wait_ok", rc == 0 && wioc.status == 0);
	CHECK("alloc_single_wait_no_alloc", kshim_alloc_calls == 1u && f1 == 1u);
	CHECK("alloc_single_freed", g_bo_live == 0 && idr_count(nd) == 0);
	alloc_balance("single");

	/* 2. Single SUBMIT 6 bindings x repeat 8: still 1 allocation (inline). */
	reset_graph();
	for (i = 1u; i <= 6u; ++i) {
		g_graph.used_space_mask |= (1u << i);
		g_graph.min_space_bytes[i] = 64u;
		fill_binding(&binds[i - 1u], i, i, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	}
	all_reset(nd);
	kshim_alloc_reset();
	rc = submit_single(nf, binds, 6u, 8u, &fid);
	a0 = kshim_alloc_calls;
	CHECK("alloc_6b8r_submit_ok", rc == 0 && fid != 0u);
	CHECK("alloc_6b8r_one_alloc", a0 == 1u);
	fe = idr_find(&nd->fence_idr, fid);
	CHECK("alloc_6b8r_inline", fe != NULL &&
	      fe->bo_refs == fe->inline_bo_refs && fe->hw_fences == fe->inline_hw_fences &&
	      fe->num_bo_refs == 6u && fe->num_hw_fences == 8u);
	rc = wait_fid(nf, fid, 50u, &wioc);
	f1 = kshim_free_calls;
	CHECK("alloc_6b8r_wait_ok", rc == 0 && f1 == 1u);
	CHECK("alloc_6b8r_freed", g_bo_live == 0 && idr_count(nd) == 0);
	alloc_balance("6b8r");

	/* 3. Single SUBMIT repeat 9: inline BO refs + heap HW-fence fallback (2 allocs). */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 64u;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	kshim_alloc_reset();
	rc = submit_single(nf, binds, 1u, 9u, &fid);
	a0 = kshim_alloc_calls;
	CHECK("alloc_r9_submit_ok", rc == 0 && fid != 0u && a0 == 2u);
	fe = idr_find(&nd->fence_idr, fid);
	CHECK("alloc_r9_heap_hw_fences", fe != NULL &&
	      fe->hw_fences != NULL && fe->hw_fences != fe->inline_hw_fences &&
	      fe->bo_refs == fe->inline_bo_refs && fe->num_hw_fences == 9u);
	rc = wait_fid(nf, fid, 50u, &wioc);
	f1 = kshim_free_calls;
	CHECK("alloc_r9_wait_ok", rc == 0 && f1 == 2u);
	CHECK("alloc_r9_freed", g_bo_live == 0 && idr_count(nd) == 0);
	alloc_balance("r9");

	/* 4. 3-item group-only kernel batch: 1 allocation total, group fence once. */
	{
		struct npu_ioc_submit subs[3];
		struct npu_ioc_submit_batch bioc;
		u32 outs[3];

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 3u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].priority = NPU_PRIO_NORMAL;
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 3u;
		bioc.fences_out_ptr = 0ULL;
		bioc.flags = NPU_BATCH_GROUP_FENCE;
		all_reset(nd);
		reset_sync();
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		a0 = kshim_alloc_calls;
		CHECK("alloc_batch3_group_ok",
		      rc == 0 && bioc.group_fence != 0u && g_submit_calls == 3);
		CHECK("alloc_batch3_one_alloc_zero_per_item", a0 == 1u);
		CHECK("alloc_batch3_group_pinned_once",
		      idr_count(nd) == 1 && g_bo_live == 3);
		fe = idr_find(&nd->fence_idr, bioc.group_fence);
		CHECK("alloc_batch3_group_inline",
		      fe != NULL && fe->bo_refs == fe->inline_bo_refs &&
		      fe->hw_fences == fe->inline_hw_fences &&
		      fe->num_bo_refs == 3u && fe->num_hw_fences == 3u);
		CHECK("alloc_batch3_group_prep_coalesced",
		      g_prep_calls == 1 && sync_is(0, g_bos[0].dev_addr, 0ULL, 64ULL,
						   LITENPU_SYNC_TO_DEV));
		/* Group finish coalesces all 3 refs into one exact sync too. */
		reset_sync();
		rc = wait_fid(nf, bioc.group_fence, 50u, &wioc);
		CHECK("alloc_batch3_group_wait_once_ok", rc == 0 && wioc.status == 0);
		CHECK("alloc_batch3_group_finish_coalesced",
		      g_finish_calls == 1 && sync_is(0, g_bos[0].dev_addr, 0ULL, 64ULL,
						     LITENPU_SYNC_FROM_DEV));
		f1 = kshim_free_calls;
		CHECK("alloc_batch3_group_freed", f1 == 1u && g_bo_live == 0 &&
		      idr_count(nd) == 0);
		alloc_balance("batch3_group");
		(void)outs;
	}

	/* 5. 10-item large group-only batch: batch-level heap fallbacks = 6 allocs (0 per-item). */
	{
		struct npu_ioc_submit subs[10];
		struct npu_ioc_submit_batch bioc;

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 10u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 10u;
		all_reset(nd);
		reset_sync();
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		a0 = kshim_alloc_calls;
		CHECK("alloc_batch10_group_ok", rc == 0 && bioc.group_fence != 0u);
		CHECK("alloc_batch10_six_allocs", a0 == 6u);
		fe = idr_find(&nd->fence_idr, bioc.group_fence);
		CHECK("alloc_batch10_heap_arrays",
		      fe != NULL && fe->hw_fences != fe->inline_hw_fences &&
		      fe->bo_refs != fe->inline_bo_refs &&
		      fe->num_hw_fences == 10u && fe->num_bo_refs == 10u);
		CHECK("alloc_batch10_prep_coalesced", g_prep_calls == 1);
		reset_sync();
		rc = wait_fid(nf, bioc.group_fence, 50u, &wioc);
		f1 = kshim_free_calls;
		CHECK("alloc_batch10_wait_ok", rc == 0 && f1 == 6u);
		CHECK("alloc_batch10_finish_coalesced", g_finish_calls == 1);
		CHECK("alloc_batch10_freed", g_bo_live == 0 && idr_count(nd) == 0);
		alloc_balance("batch10_group");
	}

	/* 6. 3-item per-submit fences batch: 3 allocations (one inline fence per item). */
	{
		struct npu_ioc_submit subs[3];
		struct npu_ioc_submit_batch bioc;
		u32 outs[3] = { 0u, 0u, 0u };

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 3u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 3u;
		bioc.fences_out_ptr = (uintptr_t)outs;
		all_reset(nd);
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		a0 = kshim_alloc_calls;
		CHECK("alloc_batch3_sub_ok",
		      rc == 0 && bioc.group_fence == 0u && g_submit_calls == 3);
		CHECK("alloc_batch3_sub_three_allocs", a0 == 3u && idr_count(nd) == 3);
		for (i = 0u; i < 3u; ++i) {
			rc = wait_fid(nf, outs[i], 50u, &wioc);
			CHECK("alloc_batch3_sub_wait_ok", rc == 0 && wioc.status == 0);
		}
		f1 = kshim_free_calls;
		CHECK("alloc_batch3_sub_freed", f1 == 3u && g_bo_live == 0 &&
		      idr_count(nd) == 0);
		alloc_balance("batch3_sub");
	}

	/* 7. Per-submit + explicit group fence (2 items x repeat 2): 3 allocations. */
	{
		struct npu_ioc_submit subs[2];
		struct npu_ioc_submit_batch bioc;
		u32 sub_fences[2] = { 0u, 0u };

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 2u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].repeat = 2u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 2u;
		bioc.fences_out_ptr = (uintptr_t)sub_fences;
		bioc.flags = NPU_BATCH_GROUP_FENCE;
		all_reset(nd);
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		a0 = kshim_alloc_calls;
		CHECK("alloc_batch_sub_group_ok",
		      rc == 0 && bioc.group_fence != 0u &&
		      sub_fences[0] != 0u && sub_fences[1] != 0u);
		CHECK("alloc_batch_sub_group_three_allocs", a0 == 3u && idr_count(nd) == 3);
		for (i = 0u; i < 2u; ++i)
			(void)wait_fid(nf, sub_fences[i], 50u, &wioc);
		reset_sync();
		rc = wait_fid(nf, bioc.group_fence, 50u, &wioc);
		CHECK("alloc_batch_sub_group_wait_ok", rc == 0 && wioc.status == 0);
		CHECK("alloc_batch_sub_group_finish_coalesced", g_finish_calls == 1);
		f1 = kshim_free_calls;
		CHECK("alloc_batch_sub_group_freed", f1 == 3u && g_bo_live == 0 &&
		      idr_count(nd) == 0);
		alloc_balance("batch_sub_group");
	}

	/* 8. Allocation failures: no leaks, no partial submissions. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 64u;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	kshim_alloc_reset();
	kshim_alloc_fail_at = 2; /* fe kzalloc succeeds, repeat-9 hw kvcalloc fails */
	rc = submit_single(nf, binds, 1u, 9u, &fid);
	a0 = kshim_alloc_calls;
	f1 = kshim_free_calls;
	CHECK("alloc_fail_hw_items_enomem", rc == -ENOMEM && a0 == 1u && f1 == 1u);
	CHECK("alloc_fail_hw_items_cleanup",
	      g_bo_live == 0 && idr_count(nd) == 0 && g_submit_calls == 0);
	alloc_balance("fail_hw_items");

	{
		struct npu_ioc_submit subs[10];
		struct npu_ioc_submit_batch bioc;

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 10u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].repeat = 1u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 10u;
		all_reset(nd);
		kshim_alloc_reset();
		kshim_alloc_fail_at = 1; /* group_fe alloc fails */
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("alloc_fail_batch_fe_enomem",
		      rc == -ENOMEM && kshim_alloc_calls == 0u &&
		      kshim_free_calls == 0u && g_submit_calls == 0);
		all_reset(nd);
		kshim_alloc_reset();
		kshim_alloc_fail_at = 3; /* group_fe + heap hw ok, heap bo fails */
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("alloc_fail_batch_bo_enomem",
		      rc == -ENOMEM && kshim_alloc_calls == 2u &&
		      kshim_free_calls == 2u && g_submit_calls == 0);
		CHECK("alloc_fail_batch_cleanup",
		      g_bo_live == 0 && idr_count(nd) == 0);
		alloc_balance("fail_batch_bo");
	}

	/* 9. Mid-loop submit failure and group registration failure ordering/leaks. */
	{
		struct npu_ioc_submit subs[3];
		struct npu_ioc_submit_batch bioc;
		struct npu_space_binding bad;

		reset_graph();
		g_graph.used_space_mask = 1u << 1;
		g_graph.min_space_bytes[1] = 64u;
		fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
		for (i = 0u; i < 3u; ++i) {
			memset(&subs[i], 0, sizeof(subs[i]));
			subs[i].graph_handle = 1u;
			subs[i].num_bindings = 1u;
			subs[i].bindings_ptr = (uintptr_t)&binds[0];
			subs[i].repeat = 2u;
		}
		memset(&bioc, 0, sizeof(bioc));
		bioc.submits_ptr = (uintptr_t)subs;
		bioc.num_submits = 3u;

		/* Phase-1 prepare failure on a later item releases earlier refs/graphs. */
		fill_binding(&bad, 0u, 1u, 0ULL, NPU_BIND_READ);
		subs[2].bindings_ptr = (uintptr_t)&bad;
		all_reset(nd);
		reset_sync();
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("alloc_phase1_prepare_fail_cleanup",
		      rc == -EINVAL && g_submit_calls == 0 && g_bo_live == 0 &&
		      idr_count(nd) == 0 && g_prep_calls == 0 &&
		      g_graph_puts == 3 && kshim_alloc_calls == 1u &&
		      kshim_free_calls == 1u);
		alloc_balance("phase1_prepare_fail");
		subs[2].bindings_ptr = (uintptr_t)&binds[0];

		/* Coalesced batch prep sync failure (after all items prepared) unwinds. */
		all_reset(nd);
		reset_sync();
		kshim_alloc_reset();
		g_prep_fail_at = 1;
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("alloc_batch_prep_sync_fail_cleanup",
		      rc == -EIO && g_prep_calls == 1 && g_submit_calls == 0 &&
		      g_bo_live == 0 && idr_count(nd) == 0 && g_graph_puts == 3 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
		alloc_balance("batch_prep_sync_fail");

		all_reset(nd);
		g_submit_budget = 4; /* 2 items x repeat 2, third fails */
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		CHECK("alloc_midloop_ebusy", rc == -EBUSY && g_wait_calls == 4);
		CHECK("alloc_midloop_wait_before_bo_put",
		      bo_puts_before_first_wait() == 0);
		CHECK("alloc_midloop_cleanup",
		      g_bo_live == 0 && idr_count(nd) == 0 &&
		      g_graph_puts == 3 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
		alloc_balance("midloop");

		nf->closing = true;
		all_reset(nd);
		kshim_alloc_reset();
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&bioc);
		nf->closing = false;
		CHECK("alloc_reg_fail_ebadf", rc == -EBADF && g_wait_calls == 6);
		CHECK("alloc_reg_fail_wait_before_bo_put",
		      bo_puts_before_first_wait() == 0);
		CHECK("alloc_reg_fail_cleanup",
		      g_bo_live == 0 && idr_count(nd) == 0 &&
		      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
		alloc_balance("reg_fail");
	}

	/* 10. Timeout retains fence/BO pin; retry wait completes; no allocations in wait. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 64u;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	g_poll_done = 0;
	kshim_alloc_reset();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("alloc_timeout_submit_ok", rc == 0 && kshim_alloc_calls == 1u);
	rc = wait_fid(nf, fid, 25u, &wioc);
	CHECK("alloc_timeout_etimedout", rc == -ETIMEDOUT && wioc.status == -ETIMEDOUT);
	CHECK("alloc_timeout_slices_10_10_5",
	      g_hook_calls == 3 && g_hook_to[0] == 10u && g_hook_to[1] == 10u &&
	      g_hook_to[2] == 5u && g_poll_calls == 4);
	CHECK("alloc_timeout_retains_pin_and_fence",
	      g_bo_live == 1 && idr_count(nd) == 1 && kshim_alloc_calls == 1u);
	g_poll_done = 1;
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("alloc_timeout_retry_wait_ok", rc == 0 && wioc.status == 0);
	CHECK("alloc_timeout_retry_freed",
	      g_bo_live == 0 && idr_count(nd) == 0 &&
	      kshim_alloc_calls == 1u && kshim_free_calls == 1u);
	alloc_balance("timeout");
}

/* Range sync exact/coalescing scenarios. */
static void test_range_sync_scenarios(struct npu_dev *nd, struct npu_file *nf)
{
	struct npu_space_binding binds[4];
	struct npu_ioc_wait wioc;
	u32 fid = 0;
	long rc;

	set_bo(1u, 4096ULL, 0x2000ULL);
	set_bo(2u, 4096ULL, 0x3000ULL);
	set_bo(3u, 0x100ULL, 0x4000ULL);

	/* Read-only: TO_DEV exact minimal range; no FROM_DEV. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 256u;
	fill_binding(&binds[0], 1u, 2u, 64ULL, NPU_BIND_READ);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_ro_submit_ok", rc == 0 && g_prep_calls == 1 &&
	      sync_is(0, 0x3000ULL, 64ULL, 256ULL, LITENPU_SYNC_TO_DEV));
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_ro_wait_ok", rc == 0 && g_finish_calls == 0);
	CHECK("range_ro_freed", g_bo_live == 0);

	/* Write-only: no prep, one exact FROM_DEV on wait. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 256u;
	fill_binding(&binds[0], 1u, 2u, 64ULL, NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_wo_submit_no_prep", rc == 0 && g_prep_calls == 0 && g_nsync == 0);
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_wo_finish_exact", rc == 0 && g_finish_calls == 1 &&
	      sync_is(0, 0x3000ULL, 64ULL, 256ULL, LITENPU_SYNC_FROM_DEV));

	/* RW: both directions exact. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 256u;
	fill_binding(&binds[0], 1u, 2u, 64ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_rw_prep_exact", rc == 0 && g_prep_calls == 1 &&
	      sync_is(0, 0x3000ULL, 64ULL, 256ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_rw_finish_exact", rc == 0 && g_finish_calls == 1 &&
	      sync_is(0, 0x3000ULL, 64ULL, 256ULL, LITENPU_SYNC_FROM_DEV));

	/* NO_SYNC skips both; non-access flags (neither READ nor WRITE) skip both. */
	reset_graph();
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 256u;
	fill_binding(&binds[0], 1u, 2u, 64ULL,
		     NPU_BIND_READ | NPU_BIND_WRITE | NPU_BIND_NO_SYNC);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_nosync_submit_ok", rc == 0 && g_prep_calls == 0);
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_nosync_finish_skip", rc == 0 && g_finish_calls == 0);

	fill_binding(&binds[0], 1u, 2u, 64ULL, 0u);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_nonaccess_submit_ok", rc == 0 && g_prep_calls == 0);
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_nonaccess_finish_skip", rc == 0 && g_finish_calls == 0);

	/* Reloc delta: exact min + max_reloc_delta range and bounds rejection. */
	reset_graph();
	g_graph.used_space_mask = 1u << 2;
	g_graph.min_space_bytes[2] = 0x80ULL;
	g_graph.max_reloc_delta[2] = 0x80ULL;
	fill_binding(&binds[0], 2u, 1u, 0x100ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_reloc_prep_exact", rc == 0 && g_prep_calls == 1 &&
	      sync_is(0, 0x2000ULL, 0x100ULL, 0x100ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_reloc_finish_exact", rc == 0 && g_finish_calls == 1 &&
	      sync_is(0, 0x2000ULL, 0x100ULL, 0x100ULL, LITENPU_SYNC_FROM_DEV));

	reset_graph();
	g_graph.used_space_mask = 1u << 2;
	g_graph.min_space_bytes[2] = 0x80ULL;
	g_graph.max_reloc_delta[2] = 0x80ULL;
	fill_binding(&binds[0], 2u, 3u, 0x80ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 1u, 1u, &fid);
	CHECK("range_reloc_bounds_rejected",
	      rc == -EACCES && g_prep_calls == 0 && g_nsync == 0 &&
	      g_bo_live == 0 && idr_count(nd) == 0);

	/* Same-BO adjacent/overlapping binding ranges coalesce; distinct BOs stay separate. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2) | (1u << 3);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	g_graph.min_space_bytes[3] = 0x40ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 1u, 0x40ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[2], 3u, 1u, 0x100ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 3u, 1u, &fid);
	CHECK("range_coalesce_prep_count", rc == 0 && g_prep_calls == 2 && g_nsync == 2);
	CHECK("range_coalesce_prep_ranges",
	      sync_is(0, 0x2000ULL, 0ULL, 0xC0ULL, LITENPU_SYNC_TO_DEV) &&
	      sync_is(1, 0x2000ULL, 0x100ULL, 0x40ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_coalesce_finish_ranges", rc == 0 && g_finish_calls == 2 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0xC0ULL, LITENPU_SYNC_FROM_DEV) &&
	      sync_is(1, 0x2000ULL, 0x100ULL, 0x40ULL, LITENPU_SYNC_FROM_DEV));

	/* Transitive adjacency merge: [0,80)+[40,80)=[0,C0), [100,40) separate;
	 * then [C0,40)? use [0,128)+[256,64)+[128,128) -> single [0,320). */
	reset_graph();
	g_graph.used_space_mask = 7u << 1;
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x40ULL;
	g_graph.min_space_bytes[3] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ);
	fill_binding(&binds[1], 2u, 1u, 0x100ULL, NPU_BIND_READ);
	fill_binding(&binds[2], 3u, 1u, 0x80ULL, NPU_BIND_READ);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 3u, 1u, &fid);
	CHECK("range_transitive_prep_merge",
	      rc == 0 && g_prep_calls == 1 && g_nsync == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0x140ULL, LITENPU_SYNC_TO_DEV));
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_transitive_wait_ok", rc == 0 && g_finish_calls == 0);

	/* Distinct BOs are not coalesced; read/write directions separate on same BO. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_distinct_bo_prep_count", rc == 0 && g_prep_calls == 2);
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_distinct_bo_finish_count", rc == 0 && g_finish_calls == 2);

	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ);
	fill_binding(&binds[1], 2u, 1u, 0ULL, NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_dir_sep_prep", rc == 0 && g_prep_calls == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0x80ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_dir_sep_finish", rc == 0 && g_finish_calls == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0x80ULL, LITENPU_SYNC_FROM_DEV));

	/* Sync error propagation + balance. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	g_prep_fail_at = 2;
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_prep_err_propagated", rc == -EIO && g_prep_calls == 2 &&
	      g_bo_live == 0 && idr_count(nd) == 0 && g_submit_calls == 0);

	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_finish_setup_ok", rc == 0);
	reset_sync();
	g_finish_fail_at = 2;
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_finish_err_propagated",
	      rc == -EIO && wioc.status == -EIO && g_finish_calls == 2);
	CHECK("range_finish_err_freed", g_bo_live == 0 && idr_count(nd) == 0);

	/* Shared DRAM VexRiscv fast path (compile-time) vs device-local per-range calls. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CARVEOUT, false, false, NULL);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
#ifdef NPU_USE_VEXRISCV_FLUSH
	CHECK("range_vex_shared_one_prep",
	      rc == 0 && g_prep_calls == 1 && g_nsync == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0x80ULL, LITENPU_SYNC_TO_DEV));
#else
	CHECK("range_shared_nonvex_two_prep", rc == 0 && g_prep_calls == 2);
#endif
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
#ifdef NPU_USE_VEXRISCV_FLUSH
	CHECK("range_vex_shared_one_finish",
	      rc == 0 && g_finish_calls == 1 && g_nsync == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 0x80ULL, LITENPU_SYNC_FROM_DEV));
#else
	CHECK("range_shared_nonvex_two_finish", rc == 0 && g_finish_calls == 2);
#endif

	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 0x80ULL;
	g_graph.min_space_bytes[2] = 0x80ULL;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_READ | NPU_BIND_WRITE);
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_VRAM, false, true, NULL);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_devlocal_two_prep", rc == 0 && g_prep_calls == 2);
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_devlocal_two_finish", rc == 0 && g_finish_calls == 2);
	memset(&nd->mem_backend, 0, sizeof(nd->mem_backend));
	nd->mem_is_device_local = 0u;

	/* Validated graph (space_access_valid!=0): kernel derives READ/WRITE/NO_SYNC
	 * from space_access_flags and ignores contradictory user binding flags. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 64u;
	g_graph.min_space_bytes[2] = 64u;
	g_graph.space_access_valid = 1u;
	g_graph.space_access_flags[1] = (u8)NPU_BIND_READ;
	g_graph.space_access_flags[2] = (u8)NPU_BIND_WRITE;
	fill_binding(&binds[0], 1u, 1u, 0ULL, 0u);
	fill_binding(&binds[1], 2u, 2u, 0ULL,
		     NPU_BIND_READ | NPU_BIND_WRITE | NPU_BIND_NO_SYNC);
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_validated_derived_prep",
	      rc == 0 && g_prep_calls == 1 && g_nsync == 1 &&
	      sync_is(0, 0x2000ULL, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV));
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_validated_derived_finish",
	      rc == 0 && g_finish_calls == 1 && g_nsync == 1 &&
	      sync_is(0, 0x3000ULL, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV));

	/* Device-local memory adds NO_SYNC to the derived access flags. */
	reset_graph();
	g_graph.used_space_mask = (1u << 1) | (1u << 2);
	g_graph.min_space_bytes[1] = 64u;
	g_graph.min_space_bytes[2] = 64u;
	g_graph.space_access_valid = 1u;
	g_graph.space_access_flags[1] = (u8)NPU_BIND_READ;
	g_graph.space_access_flags[2] = (u8)NPU_BIND_WRITE;
	fill_binding(&binds[0], 1u, 1u, 0ULL, NPU_BIND_READ);
	fill_binding(&binds[1], 2u, 2u, 0ULL, NPU_BIND_WRITE);
	nd->mem_is_device_local = 1u;
	all_reset(nd);
	reset_sync();
	rc = submit_single(nf, binds, 2u, 1u, &fid);
	CHECK("range_validated_devlocal_prep_skip",
	      rc == 0 && g_prep_calls == 0 && g_nsync == 0);
	reset_sync();
	rc = wait_fid(nf, fid, 50u, &wioc);
	CHECK("range_validated_devlocal_finish_skip",
	      rc == 0 && g_finish_calls == 0 && g_nsync == 0);
	nd->mem_is_device_local = 0u;
	reset_graph();
}

int main(void)
{
	struct npu_file *nf;
	struct npu_dev *nd = mk_nd(&nf);

	test_alloc_scenarios(nd, nf);
	test_range_sync_scenarios(nd, nf);

	CHECK("queue_final_bo_balance", g_bo_live == 0);
	CHECK("queue_final_idr_empty", idr_count(nd) == 0);
	CHECK("queue_final_file_ref", nf->refcount.refcount == 1);
	free(nd->ldev); free(nd); free(nf);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

MF22_WAIT_HARNESS_C = r'''/* Host harness: W5a-I wait-slice/IRQ/wake/watchdog deterministic semantics. */
#include "npu_queue.c"
#include "litenpu_internal.h"

unsigned long jiffies;

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

static struct npu_dev *g_nd;
static int g_bo_live;
static struct npu_bo g_bo;
static void bo_rel(struct kref *r) { (void)r; }
static void file_rel(struct kref *r) { (void)r; }
void npu_file_put(struct npu_file *nf) { if (nf) kref_put(&nf->refcount, file_rel); }
void npu_bo_get(struct npu_bo *bo) { if (bo) { kref_get(&bo->refcount); g_bo_live++; } }
void npu_bo_put(struct npu_bo *bo) { if (bo) { g_bo_live--; kref_put(&bo->refcount, bo_rel); } }
struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 handle, int *err_out)
{
	(void)nf; (void)handle;
	kref_get(&g_bo.refcount);
	g_bo_live++;
	*err_out = 0;
	return &g_bo;
}
static struct npu_graph g_graph;
void npu_graph_put(struct npu_graph *g) { (void)g; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *e)
{
	(void)nf; (void)h; *e = 0; return &g_graph;
}

static int g_submit_calls;
static u64 g_next_job = 1;
int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g,
			 const litenpu_binding_table_t *bt,
			 const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
	(void)d; (void)g; (void)bt; (void)o;
	memset(out, 0, sizeof(*out));
	out->core_id = 0u;
	out->job_id = g_next_job++;
	out->target_seq = (u32)out->job_id;
	g_submit_calls++;
	return LITENPU_OK;
}
static int g_poll_done;
static int g_poll_rc = LITENPU_POLL_DONE;
static int g_poll_calls;
static u32 g_perf_cycles;
static u32 g_perf_stall;
static int g_poll_reset_perf;
static u32 g_poll_reset_perf_to;
static u32 g_poll_reset_stall_to;
static u64 g_total_busy;
static u64 g_total_stall;
static int g_reg_write_calls;
int litenpu_poll(litenpu_device_t *d, litenpu_fence_t f)
{
	(void)d; (void)f;
	g_poll_calls++;
	if (!g_poll_done)
		return LITENPU_POLL_PENDING;
	if (g_poll_reset_perf) {
		/* Simulate scheduler starting the next deferred activation inside poll. */
		g_perf_cycles = g_poll_reset_perf_to;
		g_perf_stall  = g_poll_reset_stall_to;
		g_poll_reset_perf = 0;
	}
	return g_poll_rc;
}
static int g_wait_calls;
int litenpu_wait(litenpu_device_t *d, litenpu_fence_t f, uint32_t t)
{
	(void)d; (void)f; (void)t;
	g_wait_calls++;
	return LITENPU_OK;
}

static int g_prep_calls;
static int g_finish_calls;
static int mock_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_prep_calls++;
	return 0;
}
static int mock_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_finish_calls++;
	return 0;
}
static int g_irq_pending;
static u32 reg_read(struct npu_dev *nd, u32 c, u32 o)
{
	(void)nd; (void)c;
	if (o == LITENPU_REG_IRQ_STATUS)
		return g_irq_pending ? LITENPU_IRQ_FENCE_DONE : 0u;
	if (o == LITENPU_REG_PERF_CYCLES)
		return g_perf_cycles;
	if (o == LITENPU_REG_PERF_STALL_CYCLES)
		return g_perf_stall;
	if (o == LITENPU_REG_TOTAL_BUSY_CYCLES_LO)
		return (u32)(g_total_busy & 0xFFFFFFFFULL);
	if (o == LITENPU_REG_TOTAL_BUSY_CYCLES_HI)
		return (u32)(g_total_busy >> 32);
	if (o == LITENPU_REG_TOTAL_STALL_CYCLES_LO)
		return (u32)(g_total_stall & 0xFFFFFFFFULL);
	if (o == LITENPU_REG_TOTAL_STALL_CYCLES_HI)
		return (u32)(g_total_stall >> 32);
	return 0u;
}
static void reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{
	(void)nd; (void)c; (void)o; (void)v;
	g_reg_write_calls++;
}
static const struct npu_transport_ops g_tr = {
	.name            = "mf22-wait",
	.reg_read32      = reg_read,
	.reg_write32     = reg_write,
	.prep_for_device = mock_prep,
	.finish_for_cpu  = mock_finish,
};

/* Production-like ldev backend ops feeding the scheduler watchdog stub from transport/ktime. */
static uint32_t bops_reg_read32(void *bctx, u32 core_id, u32 reg_offset)
{
	struct npu_dev *nd = (struct npu_dev *)bctx;
	return (nd && nd->transport && nd->transport->reg_read32) ?
	       nd->transport->reg_read32(nd, core_id, reg_offset) : 0u;
}
static uint64_t bops_now_us(void *bctx)
{
	(void)bctx;
	return (uint64_t)ktime_to_us(ktime_get());
}
static const litenpu_backend_ops_t g_ldev_ops = {
	.reg_read32 = bops_reg_read32,
	.now_us     = bops_now_us,
};

void npu_init_backend_ops(struct npu_dev *nd) { (void)nd; }
void npu_init_platform_hooks(litenpu_platform_hooks_t *h) { (void)h; }
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t,
			      const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }
int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *i)
{ (void)d; (void)i; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *o)
{ (void)d; (void)o; return LITENPU_ERR_BACKEND; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }

static int g_reset_calls;
static int g_reset_held;
static int32_t g_reset_err;
static int g_reset_trigger_poll_err;
int litenpu_sched_reset_core_locked(litenpu_device_t *d, uint32_t c, bool w,
				    int32_t e, uint32_t f, bool h)
{
	(void)d; (void)c; (void)f; (void)h;
	g_reset_calls++;
	g_reset_held = w ? 1 : 0;
	g_reset_err = e;
	if (g_reset_trigger_poll_err) {
		g_poll_done = 1;
		g_poll_rc = LITENPU_ERR_CORE_RESET;
	}
	return 0;
}

/* P7.S2 narrow scheduler lifecycle API stubs (harness has no scheduler job slots). */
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
	litenpu_core_state_t *core;
	u64 now_us;
	u64 stall_thresh_us;
	u32 cur_rptr;
	u32 cur_perf;

	if (!d || !reset_out)
		return LITENPU_ERR_NULL_PTR;
	*reset_out = false;
	if (cid >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	if (!d->ops || !d->ops->reg_read32 || !d->ops->now_us)
		return LITENPU_ERR_BACKEND;
	litenpu_dev_lock(d);
	core = &d->cores[cid];
	if (core->active_jobs == 0u) {
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	cur_rptr = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_CMDQ_RPTR);
	cur_perf = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_PERF_CYCLES);
	now_us = d->ops->now_us(d->bctx);
	if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
		core->wd_last_rptr = cur_rptr;
		core->wd_last_perf_cyc = cur_perf;
		core->wd_last_progress_us = now_us;
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	stall_thresh_us = (d->watchdog_stall_ms > 0u) ?
		((u64)d->watchdog_stall_ms * 1000ULL) :
		((u64)d->default_timeout_ms * 1000ULL);
	if (stall_thresh_us == 0ULL)
		stall_thresh_us = 5000000ULL;
	if (now_us > core->wd_last_progress_us &&
	    (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
		core->stats.dma_timeout_count += 1u;
		core->stats.last_err_idx = cur_rptr;
		core->stats.last_cmdq_status = d->ops->reg_read32(
			d->bctx, cid, LITENPU_REG_CMDQ_STATUS);
		(void)litenpu_sched_reset_core_locked(
			d, cid, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
		*reset_out = true;
	}
	litenpu_dev_unlock(d);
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
					uint32_t *dirty_mask)
{
	(void)d; (void)f; (void)dirty_mask;
	/* No scheduler job slots exist in this harness: unknown pending fences are ignored. */
}
void litenpu_sched_release_finish(litenpu_device_t *d, uint32_t dirty_mask)
{
	u32 c;

	if (!d)
		return;
	for (c = 0u; c < d->num_cores; ++c) {
		if (dirty_mask & (1u << c))
			(void)litenpu_sched_reset_core_locked(
				d, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
	}
	litenpu_dev_unlock(d);
}

/* Wait-event hook simulation knobs. */
enum {
	HOOK_TIMEOUT = 0,
	HOOK_IRQ = 1,
	HOOK_WAIT_SEQ = 2,
	HOOK_UNREG = 3,
	HOOK_WATCHDOG = 4,
	HOOK_WRAP = 5,
};
static int g_hook_mode;
static int g_hook_calls;
static unsigned long g_hook_to[16];
long kshim_wait_hook(long to)
{
	if (g_hook_calls < 16)
		g_hook_to[g_hook_calls] = (unsigned long)to;
	g_hook_calls++;
	switch (g_hook_mode) {
	case HOOK_IRQ:
		g_irq_pending = 1;
		npu_core_handle_irq(g_nd, 0u);
		g_poll_done = 1;
		g_poll_rc = LITENPU_POLL_DONE;
		return 1;
	case HOOK_WAIT_SEQ:
		atomic_inc(&g_nd->wait_seq);
		g_poll_done = 1;
		g_poll_rc = LITENPU_POLL_DONE;
		return 1;
	case HOOK_UNREG:
		WRITE_ONCE(g_nd->unregistered, true);
		return 1;
	case HOOK_WATCHDOG:
		jiffies += (unsigned long)to;
		kshim_ktime_now = 30000LL;
		g_reset_trigger_poll_err = 1;
		return 0;
	case HOOK_WRAP:
		/* First slice advanced the 32-bit hardware counters across wrap. */
		g_perf_cycles = 0x00000100u;
		g_perf_stall  = 0x00000010u;
		g_poll_done   = 1;
		g_poll_rc     = LITENPU_POLL_DONE;
		return 1;
	case HOOK_TIMEOUT:
	default:
		jiffies += (unsigned long)to;
		return 0;
	}
}

static struct npu_file *mk_env(struct npu_dev **nd_out)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	struct npu_file *nf = calloc(1, sizeof(*nf));
	litenpu_device_t *ldev = calloc(1, sizeof(*ldev));
	nd->transport = &g_tr;
	nd->num_cores = 1u;
	nd->ldev = ldev;
	ldev->ops = &g_ldev_ops;
	ldev->bctx = nd;
	ldev->num_cores = 1u;
	ldev->default_timeout_ms = 100u;
	ldev->watchdog_stall_ms = 25u;
	ldev->cores[0].active_jobs = 1u;
	ldev->cores[0].wd_last_progress_us = 0ULL;
	ldev->cores[0].wd_last_rptr = 0u;
	ldev->cores[0].wd_last_perf_cyc = 0u;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->fence_idr);
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	kref_init(&g_bo.refcount);
	g_bo.size = 4096ULL;
	g_bo.dev_addr = 0x9000ULL;
	g_nd = nd;
	*nd_out = nd;
	return nf;
}

static int idr_count(struct npu_dev *nd)
{
	int i, n = 0;
	for (i = 0; i < 64; ++i)
		if (nd->fence_idr.slots[i])
			n++;
	return n;
}

static u32 submit_one(struct npu_file *nf)
{
	struct npu_space_binding bind;
	struct npu_ioc_submit ioc;
	long rc;
	memset(&bind, 0, sizeof(bind));
	bind.space_id = 1u;
	bind.bo_handle = 1u;
	bind.offset = 0ULL;
	bind.flags = NPU_BIND_READ | NPU_BIND_WRITE;
	memset(&g_graph, 0, sizeof(g_graph));
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 64u;
	memset(&ioc, 0, sizeof(ioc));
	ioc.graph_handle = 1u;
	ioc.num_bindings = 1u;
	ioc.bindings_ptr = (uintptr_t)&bind;
	ioc.priority = NPU_PRIO_NORMAL;
	ioc.repeat = 1u;
	rc = npu_ioctl_submit(nf, (unsigned long)&ioc);
	CHECK("wait_setup_submit", rc == 0 && ioc.fence_id != 0u);
	return ioc.fence_id;
}

static long wait_one(struct npu_file *nf, u32 fid, u32 timeout_ms,
		     struct npu_ioc_wait *out)
{
	struct npu_ioc_wait w;
	long rc;
	memset(&w, 0, sizeof(w));
	w.fence_id = fid;
	w.timeout_ms = timeout_ms;
	rc = npu_ioctl_wait(nf, (unsigned long)&w);
	if (out)
		*out = w;
	return rc;
}

static void reset_run(int mode)
{
	g_hook_mode = mode;
	g_hook_calls = 0;
	memset(g_hook_to, 0, sizeof(g_hook_to));
	jiffies = 0u;
	g_poll_calls = 0;
	g_wait_calls = 0;
	g_poll_done = 0;
	g_poll_rc = LITENPU_POLL_DONE;
	g_perf_cycles = 0u;
	g_perf_stall = 0u;
	g_poll_reset_perf = 0;
	g_poll_reset_perf_to = 0u;
	g_poll_reset_stall_to = 0u;
	g_prep_calls = 0;
	g_finish_calls = 0;
	g_reset_calls = 0;
	g_irq_pending = 0;
	kshim_ktime_now = 0LL;
	g_reset_trigger_poll_err = 0;
	atomic_set(&g_nd->irq_seq, 0);
	atomic_set(&g_nd->wait_seq, 0);
	WRITE_ONCE(g_nd->unregistered, false);
}

int main(void)
{
	struct npu_dev *nd;
	struct npu_file *nf = mk_env(&nd);
	struct npu_ioc_wait wioc;
	u32 fid;
	long rc;

	/* 1. Timeout fallback: preserved 10 ms slice (25 ms = 10 + 10 + 5), no busy-wait. */
	reset_run(HOOK_TIMEOUT);
	fid = submit_one(nf);
	rc = wait_one(nf, fid, 25u, &wioc);
	CHECK("wait_timeout_returns_etimedout", rc == -ETIMEDOUT && wioc.status == -ETIMEDOUT);
	CHECK("wait_timeout_slices_10_10_5",
	      g_hook_calls == 3 && g_hook_to[0] == 10u && g_hook_to[1] == 10u &&
	      g_hook_to[2] == 5u);
	CHECK("wait_timeout_bounded_polls", g_poll_calls == 4 && g_wait_calls == 0);
	CHECK("wait_timeout_jiffies_elapsed", jiffies == 25u);
	CHECK("wait_timeout_retains_fence_and_pin",
	      idr_count(nd) == 1 && g_bo_live == 1);
	reset_run(HOOK_TIMEOUT);
	g_poll_done = 1;
	g_poll_rc = LITENPU_POLL_DONE;
	rc = wait_one(nf, fid, 50u, &wioc);
	CHECK("wait_timeout_retry_ok", rc == 0 && wioc.status == 0 &&
	      g_finish_calls == 1 && g_bo_live == 0 && idr_count(nd) == 0);

	/* 2. Simulated IRQ before timeout: one wake, first slice 10 ms, two polls. */
	reset_run(HOOK_IRQ);
	fid = submit_one(nf);
	rc = wait_one(nf, fid, 100u, &wioc);
	CHECK("wait_irq_before_timeout_ok", rc == 0 && wioc.status == 0);
	CHECK("wait_irq_wake_once_slice_10ms",
	      g_hook_calls == 1 && g_hook_to[0] == 10u && jiffies == 0u);
	CHECK("wait_irq_two_polls_no_spin", g_poll_calls == 2 && g_wait_calls == 0);
	CHECK("wait_irq_irq_seq_inc", atomic_read(&nd->irq_seq) == 1);
	CHECK("wait_irq_finish_once", g_finish_calls == 1 && g_bo_live == 0 &&
	      idr_count(nd) == 0);

	/* 3. Reset/completion wake generation (wait_seq) wakes predicate without IRQ. */
	reset_run(HOOK_WAIT_SEQ);
	fid = submit_one(nf);
	rc = wait_one(nf, fid, 100u, &wioc);
	CHECK("wait_seq_wake_ok", rc == 0 && wioc.status == 0);
	CHECK("wait_seq_wake_once_slice_10ms",
	      g_hook_calls == 1 && g_hook_to[0] == 10u && g_poll_calls == 2);
	CHECK("wait_seq_irq_seq_unchanged", atomic_read(&nd->irq_seq) == 0);
	CHECK("wait_seq_inc_by_wake", atomic_read(&nd->wait_seq) == 2);
	CHECK("wait_seq_finish_once", g_finish_calls == 1 && g_bo_live == 0);

	/* 4. Unregister wake predicate returns -ENODEV promptly and retains bookkeeping. */
	reset_run(HOOK_UNREG);
	fid = submit_one(nf);
	rc = wait_one(nf, fid, 100u, &wioc);
	CHECK("wait_unregister_enodev", rc == -ENODEV);
	CHECK("wait_unregister_one_wake", g_hook_calls == 1 && g_hook_to[0] == 10u &&
	      g_poll_calls == 1 && jiffies == 0u);
	CHECK("wait_unregister_retains_entry", idr_count(nd) == 1 && g_bo_live == 1);
	WRITE_ONCE(nd->unregistered, false);
	npu_queue_release_file(nf);
	CHECK("wait_unregister_release_cleanup", g_bo_live == 0 && idr_count(nd) == 0);

	/* 5. Progress watchdog cooperative core reset wakes promptly; HW error skips finish. */
	reset_run(HOOK_WATCHDOG);
	fid = submit_one(nf);
	rc = wait_one(nf, fid, 500u, &wioc);
	CHECK("wait_watchdog_reset_prompt_eio", rc == -EIO && wioc.status == -EIO);
	CHECK("wait_watchdog_single_hook_no_timeout",
	      g_hook_calls == 1 && g_hook_to[0] == 10u && jiffies == 10u);
	CHECK("wait_watchdog_reset_called_once",
	      g_reset_calls == 1 && g_reset_held == 1 &&
	      g_reset_err == LITENPU_ERR_HAL_TIMEOUT);
	CHECK("wait_watchdog_stats",
	      nd->ldev->cores[0].stats.dma_timeout_count == 1u);
	CHECK("wait_watchdog_hw_err_skips_finish", g_finish_calls == 0);
	CHECK("wait_watchdog_wake_seq_inc", atomic_read(&nd->wait_seq) >= 1);
	CHECK("wait_watchdog_fence_released", g_bo_live == 0 && idr_count(nd) == 0);

	/*
	 * 6. Cycle accounting across activation reset inside poll:
	 *    litenpu_poll() retires the fence and rings the next deferred activation, resetting
	 *    PERF_CYCLES from 1000 -> 0. Sampling before poll captures the completed activation;
	 *    sampling after poll would report 0 cycles.
	 */
	reset_run(HOOK_TIMEOUT);
	g_poll_done = 1;
	g_poll_rc = LITENPU_POLL_DONE;
	g_poll_reset_perf = 1;
	g_poll_reset_perf_to = 0u;
	g_poll_reset_stall_to = 0u;
	fid = submit_one(nf);
	g_perf_cycles = 1000u;
	g_perf_stall  = 200u;
	rc = wait_one(nf, fid, 100u, &wioc);
	CHECK("cycles_activation_reset_in_poll_ok", rc == 0 && wioc.status == 0);
	CHECK("cycles_activation_reset_in_poll_hw", wioc.hw_cycles == 1000ULL);
	CHECK("cycles_activation_reset_in_poll_stall", wioc.stall_cycles == 200ULL);
	CHECK("cycles_activation_reset_in_poll_cleanup",
	      g_bo_live == 0 && idr_count(nd) == 0);

	/*
	 * 7. 32-bit counter wrap across incremental wait-poll samples:
	 *    pending poll samples 0xFFFFFF00 / 0xFFFFFFF0, next poll sees wrapped
	 *    0x100 / 0x10; the packed 64-bit totals must include the wrapped phase once.
	 */
	reset_run(HOOK_WRAP);
	g_poll_done = 0;
	fid = submit_one(nf);
	g_perf_cycles = 0xFFFFFF00u;
	g_perf_stall  = 0xFFFFFFF0u;
	rc = wait_one(nf, fid, 100u, &wioc);
	CHECK("cycles_u32_wrap_wait_ok", rc == 0 && wioc.status == 0);
	CHECK("cycles_u32_wrap_hw", wioc.hw_cycles == ((u64)0xFFFFFF00u + 0x200ULL));
	CHECK("cycles_u32_wrap_stall", wioc.stall_cycles == ((u64)0xFFFFFFF0u + 0x20ULL));
	CHECK("cycles_u32_wrap_polls", g_poll_calls == 2 && g_hook_calls == 1);

	/*
	 * 8. Monotonic lifetime telemetry: guarded WPTR/abort/soft-reset writes
	 *    must not sample or reset the 64-bit TOTAL_* baseline; sampling uses
	 *    raw total deltas with hi-lo-hi retry.
	 */
	nd->cores[0].monotonic_telemetry = true;
	nd->cores[0].last_total_hw_cycles = 1000ULL;
	nd->cores[0].last_total_stall_cycles = 100ULL;
	nd->cores[0].total_hw_cycles = 0ULL;
	nd->cores[0].total_stall_cycles = 0ULL;
	g_total_busy = 1500ULL;
	g_total_stall = 150ULL;
	g_reg_write_calls = 0;
	CHECK("cycles_mono_guarded_wptr_ok",
	      npu_core_cycles_guarded_reg_write(nd, 0u, LITENPU_REG_CMDQ_WPTR, 1u) &&
	      nd->cores[0].last_total_hw_cycles == 1000ULL &&
	      nd->cores[0].last_total_stall_cycles == 100ULL &&
	      nd->cores[0].total_hw_cycles == 0ULL &&
	      nd->cores[0].total_stall_cycles == 0ULL &&
	      g_reg_write_calls == 1);
	CHECK("cycles_mono_guarded_abort_ok",
	      npu_core_cycles_guarded_reg_write(nd, 0u, LITENPU_REG_CMDQ_CTRL,
						LITENPU_CMDQ_CTRL_ABORT) &&
	      nd->cores[0].last_total_hw_cycles == 1000ULL &&
	      nd->cores[0].total_hw_cycles == 0ULL &&
	      g_reg_write_calls == 2);
	CHECK("cycles_mono_guarded_soft_reset_ok",
	      npu_core_cycles_guarded_reg_write(nd, 0u, LITENPU_REG_CTRL,
						LITENPU_CTRL_SOFT_RESET) &&
	      nd->cores[0].last_total_hw_cycles == 1000ULL &&
	      nd->cores[0].total_hw_cycles == 0ULL &&
	      g_reg_write_calls == 3);
	{
		u64 mono_hw = 0ULL, mono_st = 0ULL;

		npu_kernel_sample_core_cycles(nd, 0u, &mono_hw, &mono_st);
		CHECK("cycles_mono_sample_delta",
		      mono_hw == 500ULL && mono_st == 50ULL &&
		      nd->cores[0].last_total_hw_cycles == 1500ULL);
		g_total_busy = 2000ULL;
		g_total_stall = 200ULL;
		npu_kernel_sample_core_cycles(nd, 0u, &mono_hw, &mono_st);
		CHECK("cycles_mono_sample_continues",
		      mono_hw == 1000ULL && mono_st == 100ULL);
		g_total_busy = 100ULL;
		g_total_stall = 10ULL;
		npu_kernel_sample_core_cycles(nd, 0u, &mono_hw, &mono_st);
		CHECK("cycles_mono_hard_reset_raw_delta",
		      mono_hw == 1100ULL && mono_st == 110ULL);
	}

	npu_queue_release_file(nf);
	CHECK("wait_final_file_ref", nf->refcount.refcount == 1);
	free(nd->ldev); free(nd); free(nf);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestMf22KernelQueue(_Mf22KernelBase):
    def test_queue_allocation_range_batch_and_leaks_asan_ubsan(self) -> None:
        out = self._build_run("mf22_queue", MF22_QUEUE_HARNESS_C)
        for name in (
            "alloc_single_one_alloc",
            "alloc_single_inline_bo_refs",
            "alloc_single_inline_hw_fences",
            "alloc_single_wait_no_alloc",
            "alloc_6b8r_one_alloc",
            "alloc_6b8r_inline",
            "alloc_r9_heap_hw_fences",
            "alloc_batch3_one_alloc_zero_per_item",
            "alloc_batch3_group_inline",
            "alloc_batch3_group_prep_coalesced",
            "alloc_batch3_group_finish_coalesced",
            "alloc_batch10_six_allocs",
            "alloc_batch10_heap_arrays",
            "alloc_batch10_prep_coalesced",
            "alloc_batch10_finish_coalesced",
            "alloc_batch3_sub_three_allocs",
            "alloc_batch_sub_group_three_allocs",
            "alloc_fail_hw_items_enomem",
            "alloc_fail_batch_fe_enomem",
            "alloc_fail_batch_bo_enomem",
            "alloc_phase1_prepare_fail_cleanup",
            "alloc_batch_prep_sync_fail_cleanup",
            "alloc_midloop_ebusy",
            "alloc_midloop_wait_before_bo_put",
            "alloc_midloop_cleanup",
            "alloc_reg_fail_ebadf",
            "alloc_reg_fail_wait_before_bo_put",
            "alloc_timeout_slices_10_10_5",
            "range_ro_submit_ok",
            "range_wo_finish_exact",
            "range_rw_finish_exact",
            "range_nosync_finish_skip",
            "range_nonaccess_finish_skip",
            "range_reloc_prep_exact",
            "range_reloc_bounds_rejected",
            "range_coalesce_prep_ranges",
            "range_coalesce_finish_ranges",
            "range_transitive_prep_merge",
            "range_distinct_bo_prep_count",
            "range_dir_sep_finish",
            "range_prep_err_propagated",
            "range_finish_err_propagated",
            "range_shared_nonvex_two_prep",
            "range_devlocal_two_prep",
            "range_validated_derived_prep",
            "range_validated_derived_finish",
            "range_validated_devlocal_prep_skip",
            "range_validated_devlocal_finish_skip",
        ):
            self.assertIn(f"PASS {name}", out)

    def test_range_sync_vexriscv_shared_flush_fast_path(self) -> None:
        out = self._build_run(
            "mf22_queue_vex",
            MF22_QUEUE_HARNESS_C,
            extra_flags=["-DNPU_USE_VEXRISCV_FLUSH=1"],
        )
        for name in (
            "range_vex_shared_one_prep",
            "range_vex_shared_one_finish",
            "range_devlocal_two_prep",
            "range_devlocal_two_finish",
            "alloc_single_one_alloc",
            "alloc_batch3_one_alloc_zero_per_item",
        ):
            self.assertIn(f"PASS {name}", out)

    def test_wait_irq_timeout_watchdog_semantics_asan_ubsan(self) -> None:
        out = self._build_run("mf22_wait", MF22_WAIT_HARNESS_C)
        for name in (
            "wait_timeout_returns_etimedout",
            "wait_timeout_slices_10_10_5",
            "wait_timeout_bounded_polls",
            "wait_timeout_retains_fence_and_pin",
            "wait_timeout_retry_ok",
            "wait_irq_before_timeout_ok",
            "wait_irq_wake_once_slice_10ms",
            "wait_irq_two_polls_no_spin",
            "wait_irq_finish_once",
            "wait_seq_wake_ok",
            "wait_seq_wake_once_slice_10ms",
            "wait_seq_inc_by_wake",
            "wait_unregister_enodev",
            "wait_unregister_one_wake",
            "wait_unregister_release_cleanup",
            "wait_watchdog_reset_prompt_eio",
            "wait_watchdog_single_hook_no_timeout",
            "wait_watchdog_reset_called_once",
            "wait_watchdog_hw_err_skips_finish",
            "wait_watchdog_fence_released",
            "cycles_activation_reset_in_poll_ok",
            "cycles_activation_reset_in_poll_hw",
            "cycles_activation_reset_in_poll_stall",
            "cycles_activation_reset_in_poll_cleanup",
            "cycles_u32_wrap_wait_ok",
            "cycles_u32_wrap_hw",
            "cycles_u32_wrap_stall",
            "cycles_u32_wrap_polls",
            "cycles_mono_guarded_wptr_ok",
            "cycles_mono_guarded_abort_ok",
            "cycles_mono_guarded_soft_reset_ok",
            "cycles_mono_sample_delta",
            "cycles_mono_sample_continues",
            "cycles_mono_hard_reset_raw_delta",
        ):
            self.assertIn(f"PASS {name}", out)


if __name__ == "__main__":
    unittest.main()
