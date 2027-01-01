// SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Kernel job submission, batching, fence lifecycle, edge-PLIC IRQ handling,
 * progress watchdog, `poll()`, and selective per-core cleanup on `release()`.
 */

#include <linux/errno.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/poll.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "npu_drv.h"

#if defined(__GNUC__) || defined(__clang__)
#define NPU_QUEUE_MAYBE_UNUSED __attribute__((unused))
#else
#define NPU_QUEUE_MAYBE_UNUSED
#endif

/*
 * Kernel-level CommandRing Descriptor Reuse Key Validator & Host Staging
 * Instrumentation (Stage 1 WP D1.11 + L1.5; internal/debug counters only, zero
 * public UAPI layout changes, zero access to private userspace scheduler state).
 */
#define NPU_QUEUE_FNV1A_64_OFFSET 14695981039346656037ULL
#define NPU_QUEUE_FNV1A_64_PRIME  1099511628211ULL

struct npu_queue_ring_reuse_key {
	u64 graph_id;      /* 1. graph handle + identity + plan_generation */
	u64 bindings_hash; /* 2. (bo_handle, offset, dev_addr, size, bind_flags) fingerprint */
	u32 flags;         /* 3. submit flags (KEEP_BASES / SINGLE_TILE) */
	u32 reset_epoch;   /* 4. monotonic per-core reset counter (watchdog/soft_reset/abort) */
	u8  ring_order;    /* 5. ring_order (default unchanged) */
	u8  reserved[7];
	u64 payload_hash;  /* 6. FNV-1a 64-bit hash of descriptor payload template + relocs */
};

struct npu_queue_ring_reuse_stats {
	u64 ring_rebuilds;
	u64 ring_desc_reused;
	u64 ring_relocs_applied;
	u64 ring_h2c_bytes;
	u64 staging_reuse_hits;
	u64 staging_bytes;
};

struct npu_queue_ring_reuse_core_state {
	struct npu_queue_ring_reuse_key key;
	u64  last_job_id;
	u32  reset_epoch;
	u8   ring_order;
	bool valid;
	bool inflight;
};

struct npu_queue_ring_reuse_dev_slot {
	const struct npu_dev                  *nd;
	bool                                   in_use;
	struct npu_queue_ring_reuse_stats      stats;
	const struct npu_bo                   *last_staging_bo;
	u64                                    last_staging_off;
	u64                                    last_staging_len;
	struct npu_queue_ring_reuse_core_state cores[LITENPU_MAX_CORES];
};

static struct npu_queue_ring_reuse_dev_slot npu_queue_reuse_devs[NPU_MAX_DEVICES];
#ifdef DEFINE_SPINLOCK
static DEFINE_SPINLOCK(npu_queue_reuse_tbl_lock);
#else
static spinlock_t npu_queue_reuse_tbl_lock;
#endif

static u64 npu_queue_fnv1a_bytes(u64 h, const void *data, size_t len)
{
	const u8 *p = (const u8 *)data;
	size_t i;

	for (i = 0u; i < len; ++i) {
		h ^= (u64)p[i];
		h *= NPU_QUEUE_FNV1A_64_PRIME;
	}
	return h;
}

static u64 npu_queue_fnv1a_u32(u64 h, u32 v)
{
	u8 b[4];

	b[0] = (u8)(v & 0xFFu);
	b[1] = (u8)((v >> 8) & 0xFFu);
	b[2] = (u8)((v >> 16) & 0xFFu);
	b[3] = (u8)((v >> 24) & 0xFFu);
	return npu_queue_fnv1a_bytes(h, b, sizeof(b));
}

static u64 npu_queue_fnv1a_u64(u64 h, u64 v)
{
	h = npu_queue_fnv1a_u32(h, (u32)(v & 0xFFFFFFFFULL));
	h = npu_queue_fnv1a_u32(h, (u32)(v >> 32));
	return h;
}

static void npu_queue_reuse_init_cores(struct npu_queue_ring_reuse_dev_slot *slot)
{
	u32 c;

	for (c = 0u; c < (u32)LITENPU_MAX_CORES; ++c)
		slot->cores[c].ring_order = (u8)LITENPU_CMDQ_DEFAULT_RING_ORDER;
}

static struct npu_queue_ring_reuse_dev_slot *
npu_queue_reuse_slot_locked(const struct npu_dev *nd, bool create, bool reset_existing)
{
	u32 i;
	int free_idx = -1;

	if (!nd)
		return NULL;
	for (i = 0u; i < (u32)NPU_MAX_DEVICES; ++i) {
		if (npu_queue_reuse_devs[i].in_use &&
		    npu_queue_reuse_devs[i].nd == nd) {
			if (reset_existing) {
				memset(&npu_queue_reuse_devs[i], 0,
				       sizeof(npu_queue_reuse_devs[i]));
				npu_queue_reuse_devs[i].nd     = nd;
				npu_queue_reuse_devs[i].in_use = true;
				npu_queue_reuse_init_cores(&npu_queue_reuse_devs[i]);
			}
			return &npu_queue_reuse_devs[i];
		}
		if (free_idx < 0 && !npu_queue_reuse_devs[i].in_use)
			free_idx = (int)i;
	}
	if (create && free_idx >= 0) {
		struct npu_queue_ring_reuse_dev_slot *slot =
			&npu_queue_reuse_devs[free_idx];

		memset(slot, 0, sizeof(*slot));
		slot->nd     = nd;
		slot->in_use = true;
		npu_queue_reuse_init_cores(slot);
		return slot;
	}
	return NULL;
}

static void npu_queue_reuse_reset_device(const struct npu_dev *nd, bool release)
{
	unsigned long flags;
	u32 i;

	if (!nd)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	if (release) {
		for (i = 0u; i < (u32)NPU_MAX_DEVICES; ++i) {
			if (npu_queue_reuse_devs[i].in_use &&
			    npu_queue_reuse_devs[i].nd == nd) {
				memset(&npu_queue_reuse_devs[i], 0,
				       sizeof(npu_queue_reuse_devs[i]));
				break;
			}
		}
	} else {
		(void)npu_queue_reuse_slot_locked(nd, true, true);
	}
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static void npu_queue_ring_reuse_note_core_reset(const struct npu_dev *nd, u32 core_id)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	unsigned long flags;

	if (!nd || core_id >= (u32)LITENPU_MAX_CORES)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, false, false);
	if (slot) {
		struct npu_queue_ring_reuse_core_state *cs = &slot->cores[core_id];

		cs->reset_epoch += 1u;
		cs->valid        = false;
		cs->inflight     = false;
		cs->last_job_id  = 0ULL;
		memset(&cs->key, 0, sizeof(cs->key));
	}
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static void npu_queue_ring_reuse_note_fence_retired(const struct npu_dev *nd,
						    u32 core_id, u64 job_id)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	unsigned long flags;

	if (!nd || core_id >= (u32)LITENPU_MAX_CORES)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, false, false);
	if (slot) {
		struct npu_queue_ring_reuse_core_state *cs = &slot->cores[core_id];

		if (cs->inflight && (job_id == 0ULL || cs->last_job_id == job_id))
			cs->inflight = false;
	}
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static void npu_queue_ring_reuse_note_staging_sync(const struct npu_dev *nd,
						   const struct npu_bo *bo,
						   u64 offset, u64 len)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	unsigned long flags;

	if (!nd || len == 0ULL)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, true, false);
	if (slot) {
		slot->stats.staging_bytes += len;
		if (bo != NULL && slot->last_staging_bo == bo &&
		    slot->last_staging_off == offset &&
		    slot->last_staging_len == len)
			slot->stats.staging_reuse_hits += 1ULL;
		slot->last_staging_bo  = bo;
		slot->last_staging_off = offset;
		slot->last_staging_len = len;
	}
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static void npu_queue_ring_reuse_build_key(
	const struct npu_graph *g,
	const struct npu_fence_bo_ref *refs,
	u32 num_refs,
	const litenpu_binding_table_t *bt,
	u32 submit_flags,
	u32 reset_epoch,
	u8 ring_order,
	u64 plan_generation,
	struct npu_queue_ring_reuse_key *out)
{
	u64 gh = NPU_QUEUE_FNV1A_64_OFFSET;
	u64 bh = NPU_QUEUE_FNV1A_64_OFFSET;
	u64 ph = NPU_QUEUE_FNV1A_64_OFFSET;
	u32 i;

	memset(out, 0, sizeof(*out));
	gh = npu_queue_fnv1a_u64(gh, plan_generation);
	if (g) {
		gh = npu_queue_fnv1a_u32(gh, g->handle);
		gh = npu_queue_fnv1a_u64(gh, (u64)(uintptr_t)g);
		gh = npu_queue_fnv1a_u32(gh, g->num_descs);
		gh = npu_queue_fnv1a_u32(gh, g->num_relocs);
		gh = npu_queue_fnv1a_u32(gh, g->required_features);
		gh = npu_queue_fnv1a_u32(gh, g->used_space_mask);

		ph = npu_queue_fnv1a_u32(ph, g->num_descs);
		if (g->descs && g->num_descs > 0u) {
			ph = npu_queue_fnv1a_bytes(
				ph, g->descs,
				(size_t)g->num_descs * sizeof(litenpu_hw_tile_desc_t));
		}
		ph = npu_queue_fnv1a_u32(ph, g->num_relocs);
		if (g->relocs && g->num_relocs > 0u) {
			for (i = 0u; i < g->num_relocs; ++i) {
				ph = npu_queue_fnv1a_u32(ph, g->relocs[i].desc_index);
				ph = npu_queue_fnv1a_u32(
					ph, ((u32)g->relocs[i].space_id) |
					    (((u32)g->relocs[i].irq_fence) << 8));
				ph = npu_queue_fnv1a_u64(ph, g->relocs[i].base_delta);
			}
		}
	}

	bh = npu_queue_fnv1a_u32(bh, num_refs);
	if (refs && num_refs > 0u) {
		for (i = 0u; i < num_refs; ++i) {
			const struct npu_bo *bo = refs[i].bo;

			bh = npu_queue_fnv1a_u32(bh, bo ? bo->handle : 0u);
			bh = npu_queue_fnv1a_u64(bh, bo ? bo->dev_addr : 0ULL);
			bh = npu_queue_fnv1a_u64(bh, bo ? bo->size : 0ULL);
			bh = npu_queue_fnv1a_u64(bh, refs[i].offset);
			bh = npu_queue_fnv1a_u64(bh, refs[i].len);
			bh = npu_queue_fnv1a_u32(bh, refs[i].bind_flags);
		}
	}
	if (bt) {
		bh = npu_queue_fnv1a_u32(bh, (u32)bt->valid_mask);
		for (i = 0u; i < (u32)LITENPU_NUM_BASE_REG_SPACES; ++i) {
			if ((bt->valid_mask & (u8)(1u << i)) != 0u) {
				bh = npu_queue_fnv1a_u32(bh, i);
				bh = npu_queue_fnv1a_u64(bh, bt->base_addrs[i]);
			}
		}
	}

	out->graph_id      = gh;
	out->bindings_hash = bh;
	out->flags         = submit_flags;
	out->reset_epoch   = reset_epoch;
	out->ring_order    = ring_order;
	out->payload_hash  = ph;
}

static bool npu_queue_ring_reuse_keys_equal(
	const struct npu_queue_ring_reuse_key *a,
	const struct npu_queue_ring_reuse_key *b)
{
	if (!a || !b)
		return false;
	return (a->graph_id      == b->graph_id &&
		a->bindings_hash == b->bindings_hash &&
		a->flags         == b->flags &&
		a->reset_epoch   == b->reset_epoch &&
		a->ring_order    == b->ring_order &&
		a->payload_hash  == b->payload_hash);
}

static NPU_QUEUE_MAYBE_UNUSED bool npu_queue_ring_reuse_can_reuse(
	const struct npu_queue_ring_reuse_core_state *cs,
	const struct npu_queue_ring_reuse_key *key)
{
	if (!cs || !key || !cs->valid || cs->inflight)
		return false;
	return npu_queue_ring_reuse_keys_equal(&cs->key, key);
}

static void npu_queue_ring_reuse_note_submit(
	const struct npu_dev *nd,
	const struct npu_graph *g,
	const struct npu_fence_bo_ref *refs,
	u32 num_refs,
	const litenpu_binding_table_t *bt,
	u32 submit_flags,
	const litenpu_fence_t *hwf)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	struct npu_queue_ring_reuse_core_state *cs;
	struct npu_queue_ring_reuse_key key;
	unsigned long flags;
	u64 ring_bytes;
	u32 eff_epoch;

	if (!nd || !g || !hwf || hwf->core_id >= (u32)LITENPU_MAX_CORES)
		return;

	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, true, false);
	if (!slot) {
		spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
		return;
	}
	cs = &slot->cores[hwf->core_id];
	if (hwf->reset_epoch > cs->reset_epoch) {
		cs->reset_epoch = hwf->reset_epoch;
		cs->valid       = false;
		cs->inflight    = false;
	}
	eff_epoch = cs->reset_epoch;
	npu_queue_ring_reuse_build_key(
		g, refs, num_refs, bt, submit_flags,
		eff_epoch, cs->ring_order, 0ULL, &key);

	ring_bytes = (u64)g->num_descs * (u64)LP_HWD_BYTES;
	slot->stats.ring_h2c_bytes += ring_bytes;

	if (npu_queue_ring_reuse_can_reuse(cs, &key)) {
		slot->stats.ring_desc_reused   += (u64)g->num_descs;
		slot->stats.staging_reuse_hits += 1ULL;
		cs->last_job_id                 = hwf->job_id;
		cs->inflight                    = true;
	} else {
		slot->stats.ring_rebuilds       += 1ULL;
		slot->stats.ring_relocs_applied += (u64)g->num_relocs;
		cs->key                          = key;
		cs->last_job_id                  = hwf->job_id;
		cs->valid                        = true;
		cs->inflight                     = true;
	}
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static NPU_QUEUE_MAYBE_UNUSED void npu_queue_get_ring_reuse_stats(
	const struct npu_dev *nd, struct npu_queue_ring_reuse_stats *out)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	unsigned long flags;

	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	if (!nd)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, false, false);
	if (slot)
		*out = slot->stats;
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

static NPU_QUEUE_MAYBE_UNUSED void npu_queue_reset_ring_reuse_stats(
	const struct npu_dev *nd)
{
	struct npu_queue_ring_reuse_dev_slot *slot;
	unsigned long flags;

	if (!nd)
		return;
	spin_lock_irqsave(&npu_queue_reuse_tbl_lock, flags);
	slot = npu_queue_reuse_slot_locked(nd, false, false);
	if (slot)
		memset(&slot->stats, 0, sizeof(slot->stats));
	spin_unlock_irqrestore(&npu_queue_reuse_tbl_lock, flags);
}

/*
 * Standalone host harnesses that compile only `npu_queue.c` do not link
 * `npu_telemetry.c`; keep the reference weak and skip the call when unresolved.
 * The kernel module and combined harnesses resolve the strong definition.
 */
extern void npu_telemetry_sync_core(struct npu_dev *nd, u32 core_id,
				    u64 cur_total_hw, bool allow_credit)
	__attribute__((weak));

extern void litenpu_sched_set_device_sync_caps(const litenpu_device_t *dev,
					       uint32_t sync_caps)
	__attribute__((weak));

extern int litenpu_sched_core_telemetry(litenpu_device_t *dev,
					uint32_t core_id,
					litenpu_sched_core_telemetry_t *out)
	__attribute__((weak));

static inline void npu_queue_sync_telemetry(struct npu_dev *nd, u32 core_id,
					    u64 cur_total_hw, bool allow_credit)
{
	void (*sync_fn)(struct npu_dev *, u32, u64, bool) =
		npu_telemetry_sync_core;

	if (sync_fn)
		sync_fn(nd, core_id, cur_total_hw, allow_credit);
}

static inline void npu_queue_configure_sched_sync_caps(struct npu_dev *nd)
{
	void (*set_fn)(const litenpu_device_t *, uint32_t) =
		litenpu_sched_set_device_sync_caps;
	enum npu_sync_model sm;
	u32 caps = 0u;

	if (!set_fn || !nd || !nd->ldev)
		return;
	sm = npu_dev_sync_model(nd);
	if (sm == NPU_SYNC_MODEL_WHOLE_CACHE)
		caps = (u32)(LITENPU_SYNC_CAP_TO_FULL_CACHE |
			     LITENPU_SYNC_CAP_FROM_FULL_CACHE);
	else if (sm == NPU_SYNC_MODEL_UNCACHED)
		caps = (u32)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH;
	else if (sm == NPU_SYNC_MODEL_COHERENT)
		caps = (u32)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH;
	set_fn(nd->ldev, caps);
}

static inline bool npu_queue_core_has_queued_descs(struct npu_dev *nd, u32 core_id)
{
	int (*tel_fn)(litenpu_device_t *, uint32_t,
		      litenpu_sched_core_telemetry_t *) =
		litenpu_sched_core_telemetry;
	litenpu_sched_core_telemetry_t ct;

	if (!tel_fn || !nd || !nd->ldev || core_id >= nd->num_cores)
		return false;
	memset(&ct, 0, sizeof(ct));
	if (tel_fn(nd->ldev, core_id, &ct) != LITENPU_OK)
		return false;
	return ct.queued_descs > 0u;
}

int npu_errno_from_litenpu(int rc)
{
	switch (rc) {
	case LITENPU_OK:
	case LITENPU_POLL_DONE:
		return 0;
	case LITENPU_ERR_NULL_PTR:
	case LITENPU_ERR_ALIGNMENT:
	case LITENPU_ERR_INVALID_ARG:
	case LITENPU_ERR_HW_CAPS_MISMATCH:
	case LITENPU_ERR_UNSUPPORTED_OP:
	case LITENPU_ERR_UNSUPPORTED_DTYPE:
	case LITENPU_ERR_BOUNDS:
		return -EINVAL;
	case LITENPU_ERR_BAD_ABI:
		return -EPROTO;
	case LITENPU_ERR_NO_MEM:
	case LITENPU_ERR_POOL_EXHAUSTED:
		return -ENOMEM;
	case LITENPU_ERR_NOT_FOUND:
	case LITENPU_ERR_JOB_NOT_FOUND:
		return -ENOENT;
	case LITENPU_ERR_BUSY:
	case LITENPU_ERR_JOB_BUSY:
	case LITENPU_ERR_JOB_TABLE_FULL:
		return -EBUSY;
	case LITENPU_ERR_HAL_TIMEOUT:
		return -ETIMEDOUT;
	case LITENPU_ERR_HAL_DMA:
	case LITENPU_ERR_HAL_CFG:
	case LITENPU_ERR_IO:
	case LITENPU_ERR_CORE_RESET:
	case LITENPU_ERR_BACKEND:
	default:
		return -EIO;
	}
}

/* Cumulative Core Cycle Tracking & IRQ Handling ------------------------------------------------ */

/*
 * Fold the current HW cycle counters into the cumulative per-core totals.
 *
 * Legacy bitstreams (`INFO_HW_INFO` absent/zero) expose `PERF_CYCLES` /
 * `PERF_STALL_CYCLES` as per-CommandRing-activation `batch_cycles` /
 * `batch_stall_cycles` registers: they count from 0 on each IDLE -> ACTIVE
 * activation, stop at the final value when the ring returns to IDLE, and are cleared by
 * `CMDQ_CTRL_ABORT` / `CTRL_SOFT_RESET`. They are therefore *not* monotonic across activations.
 * Within one activation the 32-bit counter may wrap; a modulo-2^32 delta between normal
 * poll-interval samples is exact. Activation starts and resets zero `last_perf_cyc` /
 * `last_stall_cyc` via `npu_core_cycles_guarded_reg_write()` (the kernel MMIO write path used
 * by the scheduler). As a defensive fallback for an activation restart that races a
 * poll/query sample (for example a deferred job started by `litenpu_poll()`), a negative
 * signed difference is treated as a reset-to-zero and only the new activation's progress
 * (`cur`) is accumulated instead of wrapping the software delta by ~2^32. This heuristic
 * assumes a poll interval far below 2^31 cycles (~21 s at 100 MHz).
 *
 * New bitstreams advertising `INFO_HW_INFO.ABI_VERSION == 1` and
 * `INFO_MONOTONIC_TELEMETRY` expose 64-bit monotonic lifetime totals via
 * `TOTAL_BUSY_CYCLES_{LO,HI}` / `TOTAL_STALL_CYCLES_{LO,HI}`. In that mode each sample reads
 * the raw 64-bit counter with a hi-lo-hi retry (`litenpu_read_csr_u64_safe`, max 4 attempts),
 * accumulates `raw - last` (or `raw` after a hardware hard reset where `raw < last`) into the
 * software-lifetime totals, and never resets its baseline on doorbell/abort/soft-reset writes.
 *
 * Caller holds `nd->irq_lock`; the CSR reads are inside the lock so a concurrent sample / reset
 * cannot interleave between read and delta update.
 */
struct npu_csr_read_ctx {
	struct npu_dev *nd;
	u32             core_id;
};

static u32 npu_csr_read_cb(void *ctx, u32 offset)
{
	struct npu_csr_read_ctx *c = (struct npu_csr_read_ctx *)ctx;

	return c->nd->transport->reg_read32(c->nd, c->core_id, offset);
}

static u64 npu_read_total_cycles64(struct npu_dev *nd, u32 core_id,
				   u32 lo_off, u32 hi_off)
{
	struct npu_csr_read_ctx c;

	c.nd = nd;
	c.core_id = core_id;
	return litenpu_read_csr_u64_safe(npu_csr_read_cb, &c, lo_off, hi_off);
}

static void npu_sample_core_cycles_locked(struct npu_dev *nd, u32 core_id,
					  u64 *total_hw_out, u64 *total_stall_out)
{
	struct npu_core_hw *chw = &nd->cores[core_id];
	u32 cur_perf;
	u32 cur_stall;
	u32 delta_perf;
	u32 delta_stall;

	if (chw->monotonic_telemetry) {
		u64 raw_hw;
		u64 raw_stall;
		u64 delta_hw;
		u64 delta_stall;

		raw_hw = npu_read_total_cycles64(
			nd, core_id, LITENPU_REG_TOTAL_BUSY_CYCLES_LO,
			LITENPU_REG_TOTAL_BUSY_CYCLES_HI);
		raw_stall = npu_read_total_cycles64(
			nd, core_id, LITENPU_REG_TOTAL_STALL_CYCLES_LO,
			LITENPU_REG_TOTAL_STALL_CYCLES_HI);
		delta_hw = (raw_hw < chw->last_total_hw_cycles) ?
			   raw_hw : (raw_hw - chw->last_total_hw_cycles);
		delta_stall = (raw_stall < chw->last_total_stall_cycles) ?
			      raw_stall :
			      (raw_stall - chw->last_total_stall_cycles);
		chw->last_total_hw_cycles = raw_hw;
		chw->last_total_stall_cycles = raw_stall;
		chw->total_hw_cycles    += delta_hw;
		chw->total_stall_cycles += delta_stall;
		if (total_hw_out)
			*total_hw_out = chw->total_hw_cycles;
		if (total_stall_out)
			*total_stall_out = chw->total_stall_cycles;
		return;
	}

	cur_perf  = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_CYCLES);
	cur_stall = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_STALL_CYCLES);

	delta_perf  = ((int)(cur_perf - chw->last_perf_cyc) < 0) ?
		      cur_perf : (u32)(cur_perf - chw->last_perf_cyc);
	delta_stall = ((int)(cur_stall - chw->last_stall_cyc) < 0) ?
		      cur_stall : (u32)(cur_stall - chw->last_stall_cyc);
	chw->last_perf_cyc       = cur_perf;
	chw->last_stall_cyc      = cur_stall;
	chw->total_hw_cycles    += (u64)delta_perf;
	chw->total_stall_cycles += (u64)delta_stall;
	if (total_hw_out)
		*total_hw_out = chw->total_hw_cycles;
	if (total_stall_out)
		*total_stall_out = chw->total_stall_cycles;
}

/*
 * Post-doorbell settle sample for an append while the ring was already busy.
 * A normal append leaves the same activation running (monotonic modulo delta). In the tiny race
 * where the ring drained to IDLE between the status read and the doorbell write, the controller
 * starts a fresh activation from 0; a negative signed delta detects that reset and counts the
 * new activation's progressed cycles instead of wrapping the software delta.
 */
static void npu_sample_core_cycles_after_append_locked(struct npu_dev *nd, u32 core_id)
{
	struct npu_core_hw *chw = &nd->cores[core_id];
	u32 cur_perf;
	u32 cur_stall;
	u32 delta_perf;
	u32 delta_stall;

	cur_perf  = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_CYCLES);
	cur_stall = nd->transport->reg_read32(nd, core_id, LITENPU_REG_PERF_STALL_CYCLES);

	delta_perf  = ((int)(cur_perf - chw->last_perf_cyc) < 0) ?
		      cur_perf : (u32)(cur_perf - chw->last_perf_cyc);
	delta_stall = ((int)(cur_stall - chw->last_stall_cyc) < 0) ?
		      cur_stall : (u32)(cur_stall - chw->last_stall_cyc);
	chw->last_perf_cyc       = cur_perf;
	chw->last_stall_cyc      = cur_stall;
	chw->total_hw_cycles    += (u64)delta_perf;
	chw->total_stall_cycles += (u64)delta_stall;
}

static void npu_sample_core_cycles(struct npu_dev *nd, u32 core_id,
				   u64 *total_hw_out, u64 *total_stall_out)
{
	unsigned long flags;

	spin_lock_irqsave(&nd->irq_lock, flags);
	npu_sample_core_cycles_locked(nd, core_id, total_hw_out, total_stall_out);
	spin_unlock_irqrestore(&nd->irq_lock, flags);
}

void npu_kernel_sample_core_cycles(struct npu_dev *nd, u32 core_id,
				   u64 *hw_out, u64 *stall_out)
{
	if (!nd || core_id >= nd->num_cores || core_id >= LITENPU_MAX_CORES) {
		if (hw_out)
			*hw_out = 0ULL;
		if (stall_out)
			*stall_out = 0ULL;
		return;
	}
	npu_sample_core_cycles(nd, core_id, hw_out, stall_out);
}

/*
 * Kernel MMIO write guard for the three register writes that can start or clear a CommandRing
 * activation:
 *   - `CMDQ_WPTR` doorbell written while the ring is idle and the pointer changes;
 *   - `CMDQ_CTRL` abort (`clr_all`);
 *   - `CTRL` soft reset.
 * Fold the old/current cycle counter before the hardware reset and restart accumulation from 0
 * after a new activation/reset begins. Returns true when the write was performed here.
 */
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
				       u32 offset, u32 val)
{
	struct npu_core_hw *chw;
	unsigned long flags;
	u32 cmdq_st = 0u;
	u32 rptr = 0u;
	bool is_wptr;
	bool is_abort;
	bool is_soft_reset;
	bool starts_activation = false;
	bool reset_after;

	if (!nd || !nd->transport ||
	    !nd->transport->reg_read32 || !nd->transport->reg_write32)
		return false;
	if (!nd->ldev || core_id >= nd->num_cores || core_id >= LITENPU_MAX_CORES)
		return false;

	is_wptr       = (offset == LITENPU_REG_CMDQ_WPTR);
	is_abort      = (offset == LITENPU_REG_CMDQ_CTRL &&
			 (val & LITENPU_CMDQ_CTRL_ABORT) != 0u);
	is_soft_reset = (offset == LITENPU_REG_CTRL &&
			 (val & LITENPU_CTRL_SOFT_RESET) != 0u);
	if (!is_wptr && !is_abort && !is_soft_reset)
		return false;

	chw = &nd->cores[core_id];
	spin_lock_irqsave(&nd->irq_lock, flags);
	if (chw->monotonic_telemetry) {
		/*
		 * Lifetime monotonic totals are independent of per-activation resets:
		 * preserve the write path without sampling or resetting the baseline.
		 */
		nd->transport->reg_write32(nd, core_id, offset, val);
		spin_unlock_irqrestore(&nd->irq_lock, flags);
		if (is_abort || is_soft_reset)
			npu_queue_ring_reuse_note_core_reset(nd, core_id);
		return true;
	}
	if (is_wptr) {
		cmdq_st = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CMDQ_STATUS);
		rptr = nd->transport->reg_read32(nd, core_id, LITENPU_REG_CMDQ_RPTR);
		starts_activation = ((cmdq_st & LITENPU_CMDQ_STATUS_IDLE) != 0u) &&
				    (val != rptr);
	}
	/* Sample immediately before the write that may reset the hardware counters. */
	npu_sample_core_cycles_locked(nd, core_id, NULL, NULL);
	nd->transport->reg_write32(nd, core_id, offset, val);

	reset_after = is_abort || is_soft_reset || starts_activation;
	if (reset_after) {
		/* New activation / reset starts the hardware counters again from 0. */
		chw->last_perf_cyc  = 0u;
		chw->last_stall_cyc = 0u;
	} else if (is_wptr) {
		npu_sample_core_cycles_after_append_locked(nd, core_id);
	}
	spin_unlock_irqrestore(&nd->irq_lock, flags);
	if (is_abort || is_soft_reset)
		npu_queue_ring_reuse_note_core_reset(nd, core_id);
	return true;
}

/*
 * Wake every waiter on a queue state transition (IRQ, watchdog/reset, release cleanup,
 * fence completion/unregister). `wait_seq` makes the wake predicate sticky across lost
 * wakeups so a waiter re-polls promptly instead of only on its 10 ms fallback slice.
 */
static void npu_wake_waiters(struct npu_dev *nd)
{
	atomic_inc(&nd->wait_seq);
	wake_up_interruptible_all(&nd->irq_wq);
}

void npu_core_handle_irq(struct npu_dev *nd, u32 core_id)
{
	u32 status;
	u32 iter;
	bool handled = false;
	unsigned long flags;

	if (!nd || core_id >= nd->num_cores)
		return;

	/* Loop reading & W1C-writing IRQ_STATUS until 0 for edge-triggered PLIC safety. */
	spin_lock_irqsave(&nd->irq_lock, flags);
	for (iter = 0u; iter < 16u; ++iter) {
		status = nd->transport->reg_read32(nd, core_id, LITENPU_REG_IRQ_STATUS);
		if (status == 0xFFFFFFFFu || (status & LITENPU_IRQ_ALL_MASK) == 0u)
			break;
		nd->transport->reg_write32(nd, core_id, LITENPU_REG_IRQ_STATUS,
					   status & LITENPU_IRQ_ALL_MASK);
		handled = true;
		atomic_or((int)(1u << core_id), &nd->irq_pending_mask);
	}
	spin_unlock_irqrestore(&nd->irq_lock, flags);

	if (handled) {
		atomic_inc(&nd->irq_seq);
		npu_wake_waiters(nd);
	}
}

/* Initialization & Shutdown -------------------------------------------------------------------- */

int npu_queue_init(struct npu_dev *nd)
{
	litenpu_device_cfg_t cfg;
	litenpu_device_info_t info;
	u32 c;
	int rc;

	npu_init_backend_ops(nd);
	litenpu_device_cfg_init_default(&cfg);
	npu_init_platform_hooks(&cfg.platform_hooks);
	cfg.enable_irqs        = (nd->num_irqs > 0u);
	cfg.default_timeout_ms = 5000u;

	rc = litenpu_open_with_backend(&nd->backend_ops, nd, false, &cfg, &nd->ldev);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	/* Device open soft-resets each core; start cumulative cycle accounting from 0. */
	for (c = 0u; c < nd->num_cores && c < LITENPU_MAX_CORES; ++c) {
		nd->cores[c].last_perf_cyc     = 0u;
		nd->cores[c].last_stall_cyc    = 0u;
		nd->cores[c].total_hw_cycles   = 0ULL;
		nd->cores[c].total_stall_cycles = 0ULL;
	}
	for (c = 0u; c < LITENPU_MAX_CORES; ++c)
		nd->telemetry_attr_hw_cycles[c] = 0ULL;
	nd->telemetry_attr_valid = false;

	rc = litenpu_get_device_info(nd->ldev, &info);
	if (rc != LITENPU_OK) {
		litenpu_close(nd->ldev);
		nd->ldev = NULL;
		return npu_errno_from_litenpu(rc);
	}

	nd->hw_abi_version      = info.abi_version;
	nd->tile_m              = info.tile_m;
	nd->tile_n              = info.tile_n;
	nd->tile_k              = info.tile_k;
	nd->simd_k              = info.simd_k;
	nd->lanes_n             = info.lanes_n;
	nd->dma_bytes           = info.dma_bytes;
	nd->feature_mask        = info.feature_mask;
	nd->feature_mask_any    = info.feature_mask_any;
	nd->dtype_mask          = info.dtype_mask;
	{
		u64 cap_total = 0ULL;

		(void)npu_mem_query_capacity(nd, &cap_total, NULL);
		nd->mem_total_bytes = cap_total ? cap_total : info.mem_total_bytes;
	}
	nd->onchip_total_bytes  = info.onchip_total_bytes;
	{
		litenpu_core_caps_t caps;

		rc = litenpu_get_core_caps(nd->ldev, 0u, &caps);
		if (rc != LITENPU_OK) {
			litenpu_close(nd->ldev);
			nd->ldev = NULL;
			return npu_errno_from_litenpu(rc);
		}
		nd->onchip_per_core_bytes = caps.onchip_bytes;
		for (c = 1u; c < nd->num_cores; ++c) {
			rc = litenpu_get_core_caps(nd->ldev, c, &caps);
			if (rc != LITENPU_OK) {
				litenpu_close(nd->ldev);
				nd->ldev = NULL;
				return npu_errno_from_litenpu(rc);
			}
			if (caps.onchip_bytes < nd->onchip_per_core_bytes)
				nd->onchip_per_core_bytes = caps.onchip_bytes;
		}
	}

	/*
	 * Probe the read-only INFO CSR block per core. All-valid and mutually consistent
	 * cores select monotonic lifetime telemetry; partial/inconsistent INFO data fails
	 * closed; all-invalid INFO (legacy bitstream) keeps the legacy PERF_* heuristic.
	 * Initialize the monotonic baseline from raw TOTAL_* at probe so stats start at 0.
	 */
	{
		bool any_valid = false;
		bool all_valid = true;
		bool mismatch = false;
		u32 ref_flags = 0u;
		u32 ref_npu_clk = 0u;
		u32 ref_sys_clk = 0u;
		u32 ref_config_id = 0u;
		bool monotonic;

		for (c = 0u; c < nd->num_cores && c < LITENPU_MAX_CORES; ++c) {
			u32 raw;
			u32 flags;
			u32 npu_clk;
			u32 sys_clk;
			u32 config_id;
			bool valid;

			if (!nd->transport || !nd->transport->reg_read32) {
				all_valid = false;
				continue;
			}
			raw = nd->transport->reg_read32(
				nd, c, LITENPU_REG_INFO_HW_INFO);
			valid = (((raw >> LITENPU_INFO_ABI_VERSION_SHIFT) &
				  LITENPU_INFO_ABI_VERSION_MASK) ==
				 LITENPU_INFO_ABI_VERSION);
			if (!valid) {
				all_valid = false;
				continue;
			}
			flags = raw & LITENPU_INFO_FLAGS_MASK;
			npu_clk = nd->transport->reg_read32(
				nd, c, LITENPU_REG_INFO_NPU_CLK_HZ);
			sys_clk = nd->transport->reg_read32(
				nd, c, LITENPU_REG_INFO_SYS_CLK_HZ);
			config_id = nd->transport->reg_read32(
				nd, c, LITENPU_REG_INFO_HW_CONFIG_ID);
			if (!any_valid) {
				any_valid = true;
				ref_flags = flags;
				ref_npu_clk = npu_clk;
				ref_sys_clk = sys_clk;
				ref_config_id = config_id;
			} else if (flags != ref_flags ||
				   npu_clk != ref_npu_clk ||
				   sys_clk != ref_sys_clk ||
				   config_id != ref_config_id) {
				mismatch = true;
			}
		}
		if (any_valid && (!all_valid || mismatch)) {
			litenpu_close(nd->ldev);
			nd->ldev = NULL;
			return npu_errno_from_litenpu(
				LITENPU_ERR_HW_CAPS_MISMATCH);
		}
		monotonic = any_valid &&
			    ((ref_flags & LITENPU_INFO_MONOTONIC_TELEMETRY) != 0u);
		for (c = 0u; c < nd->num_cores && c < LITENPU_MAX_CORES; ++c) {
			struct npu_core_hw *chw = &nd->cores[c];

			chw->monotonic_telemetry = monotonic;
			chw->last_perf_cyc = 0u;
			chw->last_stall_cyc = 0u;
			chw->total_hw_cycles = 0ULL;
			chw->total_stall_cycles = 0ULL;
			chw->last_total_hw_cycles = monotonic ?
				npu_read_total_cycles64(
					nd, c, LITENPU_REG_TOTAL_BUSY_CYCLES_LO,
					LITENPU_REG_TOTAL_BUSY_CYCLES_HI) : 0ULL;
			chw->last_total_stall_cycles = monotonic ?
				npu_read_total_cycles64(
					nd, c, LITENPU_REG_TOTAL_STALL_CYCLES_LO,
					LITENPU_REG_TOTAL_STALL_CYCLES_HI) : 0ULL;
		}
	}

	npu_queue_reuse_reset_device(nd, false);
	npu_queue_configure_sched_sync_caps(nd);
	return 0;
}

void npu_queue_shutdown(struct npu_dev *nd)
{
	npu_queue_reuse_reset_device(nd, true);
	if (nd->ldev) {
		litenpu_close(nd->ldev);
		nd->ldev = NULL;
	}
}

/* Fence Helpers -------------------------------------------------------------------------------- */

/*
 * Lifetime: `npu_fence_entry_alloc()` returns the *creator* reference. `npu_register_fence_entry()`
 * adds the *registration* reference (idr + `nf->fence_list`, which also pins `nf`). Every waiter
 * takes its own reference via `npu_fence_lookup_get()`. Whoever removes the entry from the idr
 * (`npu_fence_unregister()` == true) owns dropping the registration reference, so concurrent
 * waiters / release can never double-free or double-`npu_file_put()`.
 */

static void npu_fence_free_bo_refs(struct npu_fence_entry *fe)
{
	u32 i;

	if (!fe->bo_refs)
		return;

	for (i = 0u; i < fe->num_bo_refs; ++i) {
		if (fe->bo_refs[i].bo)
			npu_bo_put(fe->bo_refs[i].bo);
	}
	if (fe->bo_refs != fe->inline_bo_refs)
		kvfree(fe->bo_refs);
	fe->bo_refs     = NULL;
	fe->num_bo_refs = 0u;
}

static void npu_fence_release(struct kref *ref)
{
	struct npu_fence_entry *fe = container_of(ref, struct npu_fence_entry, refcount);
	struct npu_file *nf = fe->owner;

	npu_fence_free_bo_refs(fe);
	if (fe->hw_fences && fe->hw_fences != fe->inline_hw_fences)
		kvfree(fe->hw_fences);
	fe->hw_fences = NULL;
	mutex_destroy(&fe->lock);
	kfree(fe);
	if (nf)
		npu_file_put(nf);
}

static void npu_fence_put(struct npu_fence_entry *fe)
{
	if (fe)
		kref_put(&fe->refcount, npu_fence_release);
}

static struct npu_fence_entry *npu_fence_entry_alloc(struct npu_dev *nd)
{
	struct npu_fence_entry *fe;

	fe = kzalloc(sizeof(*fe), GFP_KERNEL);
	if (!fe)
		return NULL;

	kref_init(&fe->refcount);
	mutex_init(&fe->lock);
	INIT_LIST_HEAD(&fe->file_node);
	fe->nd = nd;
	return fe;
}

/*
 * BO reference array: embedded inline storage for the common <= NPU_UAPI_MAX_BINDINGS
 * case, `kvcalloc` fallback for large batch group fences (may exceed KMALLOC_MAX_SIZE).
 * The caller fills entries and tracks `num_bo_refs` up to `count`.
 */
static int npu_fence_alloc_bo_refs(struct npu_fence_entry *fe, u32 count)
{
	if (fe->bo_refs)
		npu_fence_free_bo_refs(fe);
	if (count == 0u) {
		fe->bo_refs     = NULL;
		fe->num_bo_refs = 0u;
		return 0;
	}
	if (count <= NPU_FENCE_INLINE_BO_REFS) {
		fe->bo_refs = fe->inline_bo_refs;
	} else {
		fe->bo_refs = kvcalloc(count, sizeof(*fe->bo_refs), GFP_KERNEL);
		if (!fe->bo_refs)
			return -ENOMEM;
	}
	fe->num_bo_refs = 0u;
	return 0;
}

/* HW fence item array: inline up to NPU_FENCE_INLINE_HW_FENCES, else `kvcalloc`. */
static int npu_fence_alloc_items(struct npu_fence_entry *fe, u32 count)
{
	if (fe->hw_fences && fe->hw_fences != fe->inline_hw_fences)
		kvfree(fe->hw_fences);
	fe->hw_fences = NULL;
	fe->num_hw_fences = 0u;
	if (count == 0u)
		return 0;
	if (count <= NPU_FENCE_INLINE_HW_FENCES) {
		fe->hw_fences = fe->inline_hw_fences;
	} else {
		fe->hw_fences = kvcalloc(count, sizeof(*fe->hw_fences), GFP_KERNEL);
		if (!fe->hw_fences)
			return -ENOMEM;
	}
	fe->num_hw_fences = count;
	return 0;
}

/* Returns a referenced entry (caller must `npu_fence_put()`), or NULL with `*err_out` set. */
static struct npu_fence_entry *npu_fence_lookup_get(struct npu_file *nf, u32 fence_id,
						    int *err_out)
{
	struct npu_dev *nd = nf->nd;
	struct npu_fence_entry *fe;

	if (fence_id == 0u) {
		*err_out = -EINVAL;
		return NULL;
	}

	mutex_lock(&nd->obj_lock);
	fe = idr_find(&nd->fence_idr, fence_id);
	if (!fe) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -ENOENT;
		return NULL;
	}
	if (fe->owner != nf) {
		mutex_unlock(&nd->obj_lock);
		*err_out = -EPERM;
		return NULL;
	}
	/* Registration reference is still held while the entry is in the idr. */
	kref_get(&fe->refcount);
	mutex_unlock(&nd->obj_lock);

	*err_out = 0;
	return fe;
}

/*
 * Remove `fe` from the idr / file list. Returns true for exactly one caller, which then owns the
 * registration reference and must `npu_fence_put()` it.
 */
static bool npu_fence_unregister(struct npu_file *nf, struct npu_fence_entry *fe)
{
	struct npu_dev *nd = nf->nd;
	bool removed = false;

	mutex_lock(&nd->obj_lock);
	if (!list_empty(&fe->file_node)) {
		idr_remove(&nd->fence_idr, fe->fence_id);
		list_del_init(&fe->file_node);
		removed = true;
	}
	mutex_unlock(&nd->obj_lock);
	return removed;
}

static bool npu_fence_owner_live(struct npu_dev *nd, struct npu_fence_entry *fe)
{
	struct npu_file *owner = READ_ONCE(fe->owner);
	bool live;

	if (!nd || !owner)
		return false;
	mutex_lock(&nd->obj_lock);
	live = !READ_ONCE(owner->closing) && !list_empty(&fe->file_node);
	mutex_unlock(&nd->obj_lock);
	return live;
}

/* Wait for (and consume) every still-pending HW fence so no job can touch `fe`'s BOs afterwards. */
static void npu_fence_drain_hw(struct npu_dev *nd, struct npu_fence_entry *fe)
{
	u32 k;

	mutex_lock(&fe->lock);
	for (k = 0u; k < fe->num_hw_fences; ++k) {
		struct npu_hw_fence_item *item = &fe->hw_fences[k];

		if (item->done)
			continue;
		(void)litenpu_wait(nd->ldev, item->fence, 5000u);
		if (item->fence.core_id < nd->num_cores) {
			u64 cur_hw = 0ULL;
			bool allow_credit;

			npu_sample_core_cycles(nd, item->fence.core_id,
					       &cur_hw, NULL);
			allow_credit = npu_fence_owner_live(nd, fe);
			npu_queue_sync_telemetry(nd, item->fence.core_id, cur_hw,
						 allow_credit);
		}
		item->done = true;
		npu_queue_ring_reuse_note_fence_retired(
			nd, item->fence.core_id, item->fence.job_id);
	}
	mutex_unlock(&fe->lock);
}

/* Range-Coalescing Kernel Cache/DMA Sync Helpers ---------------------------------------------- */

#define NPU_SYNC_COALESCE_MAX NPU_FENCE_INLINE_BO_REFS

struct npu_sync_range {
	struct npu_bo *bo;
	u64            offset;
	u64            len;
};

/*
 * Whole-cache sync backends (e.g. shared non-coherent VexRiscv DRAM) cover every BO
 * in a single D-Cache flush, so the first prepared/finished range lets the loop stop
 * after a single backend sync call.
 */
static bool npu_sync_one_flush_covers_all(const struct npu_dev *nd)
{
	return npu_dev_sync_model(nd) == NPU_SYNC_MODEL_WHOLE_CACHE;
}

/*
 * D2B.5b Point 1 (TO_DEV) ownership check: when `sync_model == WHOLE_CACHE` and
 * the kernel scheduler's CommandRing sync hook (`nd->backend_ops.mem_sync64`) is
 * wired, `litenpu_scheduler.c::sched_sync_ring_range_locked()` executes a single
 * whole-cache TO_DEV flush AFTER both input writes and CommandRing descriptor
 * writes complete and strictly BEFORE ringing `REG_CMDQ_WPTR`. Suppressing the
 * premature pre-ring flush in `npu_sync_prep_refs()` eliminates the duplicate
 * whole-cache flush while keeping a post-submit safety fallback if a path ever
 * bypasses CommandRing sync.
 */
static bool npu_queue_scheduler_owns_point1_to_dev(const struct npu_dev *nd)
{
	return nd != NULL &&
	       npu_sync_one_flush_covers_all(nd) &&
	       nd->backend_ops.mem_sync64 != NULL;
}

static const struct npu_fence_bo_ref *
npu_find_first_sync_ref(const struct npu_fence_bo_ref *refs, u32 count,
			u32 dir_flag, u32 *eligible_count_out,
			u64 *total_bytes_out)
{
	const struct npu_fence_bo_ref *first = NULL;
	u32 eligible = 0u;
	u64 total_bytes = 0ULL;
	u32 i;

	if (refs) {
		for (i = 0u; i < count; ++i) {
			const struct npu_fence_bo_ref *r = &refs[i];

			if (!r->bo || r->len == 0ULL)
				continue;
			if (r->bind_flags & NPU_BIND_NO_SYNC)
				continue;
			if ((r->bind_flags & (NPU_BIND_READ | NPU_BIND_WRITE)) == 0u)
				continue;
			if ((r->bind_flags & dir_flag) == 0u)
				continue;
			if (!first)
				first = r;
			eligible++;
			total_bytes += r->len;
		}
	}
	if (eligible_count_out)
		*eligible_count_out = eligible;
	if (total_bytes_out)
		*total_bytes_out = total_bytes;
	return first;
}

/*
 * Insert/merge `[offset, offset + len)` for `bo` into the coalescing window.
 * Overlapping and exactly adjacent ranges for the same BO and direction merge so
 * duplicate/overlapping bindings emit a single exact sync. Returns false when the
 * window is full and a new disjoint range needs a flush first.
 */
static bool npu_sync_range_try_add(struct npu_sync_range *ranges, u32 *count,
				   struct npu_bo *bo, u64 offset, u64 len)
{
	u32 i;
	u32 j;
	u32 k;
	u64 s = offset;
	u64 e = offset + len;

	for (i = 0u; i < *count; ++i) {
		u64 rs;
		u64 re;

		if (ranges[i].bo != bo)
			continue;
		rs = ranges[i].offset;
		re = rs + ranges[i].len;
		if (e < rs || re < s)
			continue;
		s = (rs < s) ? rs : s;
		e = (re > e) ? re : e;
		ranges[i].offset = s;
		ranges[i].len = e - s;
		/* Absorb any later/earlier ranges made overlapping by this extension. */
		j = 0u;
		while (j < *count) {
			u64 js;
			u64 je;

			if (j == i || ranges[j].bo != bo) {
				j++;
				continue;
			}
			js = ranges[j].offset;
			je = js + ranges[j].len;
			if (e < js || je < s) {
				j++;
				continue;
			}
			s = (js < s) ? js : s;
			e = (je > e) ? je : e;
			ranges[i].offset = s;
			ranges[i].len = e - s;
			if (j < i)
				i--;
			for (k = j; k + 1u < *count; ++k)
				ranges[k] = ranges[k + 1u];
			(*count)--;
		}
		return true;
	}
	if (*count >= NPU_SYNC_COALESCE_MAX)
		return false;
	ranges[*count].bo     = bo;
	ranges[*count].offset = offset;
	ranges[*count].len    = len;
	(*count)++;
	return true;
}

static int npu_sync_prep_refs(struct npu_dev *nd,
			      const struct npu_fence_bo_ref *refs, u32 count)
{
	struct npu_sync_range ranges[NPU_SYNC_COALESCE_MAX];
	u32 nr = 0u;
	u32 i;
	u32 j;
	bool one_flush;
	int err = 0;

	if (!nd || !refs || count == 0u)
		return 0;
	if ((!nd->transport || !nd->transport->prep_for_device) &&
	    (!nd->mem_backend.ops || !nd->mem_backend.ops->prep_for_device))
		return 0;
	one_flush = npu_sync_one_flush_covers_all(nd);

	if (one_flush) {
		u32 eligible = 0u;
		u64 total_bytes = 0ULL;
		const struct npu_fence_bo_ref *first =
			npu_find_first_sync_ref(refs, count, NPU_BIND_READ,
						&eligible, &total_bytes);

		if (eligible == 0u || !first)
			return 0;
		if (npu_queue_scheduler_owns_point1_to_dev(nd)) {
			/*
			 * Coalesced into Point 1 (TO_DEV): deferred to
			 * `litenpu_scheduler.c::sched_sync_ring_range_locked()`
			 * immediately after CommandRing write and before doorbell.
			 */
			nd->mem_backend.sync_stats.coalesced_to_dev_flushes += (u64)eligible;
			return 0;
		}
		err = npu_mem_prep_for_device(nd, first->bo, first->offset,
					      first->len, LITENPU_SYNC_TO_DEV);
		if (err)
			return err;
		npu_queue_ring_reuse_note_staging_sync(
			nd, first->bo, first->offset, first->len);
		nd->mem_backend.sync_stats.whole_cache_flush_to_dev          += 1ULL;
		nd->mem_backend.sync_stats.point1_ring_inputs_to_dev_flushes += 1ULL;
		nd->mem_backend.sync_stats.bo_sync_calls                     += 1ULL;
		nd->mem_backend.sync_stats.bo_sync_to_dev_calls              += 1ULL;
		nd->mem_backend.sync_stats.bo_sync_bytes                     += total_bytes;
		if (eligible > 1u)
			nd->mem_backend.sync_stats.coalesced_to_dev_flushes += (u64)(eligible - 1u);
		return 0;
	}

	for (i = 0u; i < count; ++i) {
		const struct npu_fence_bo_ref *r = &refs[i];

		if (!r->bo || r->len == 0ULL)
			continue;
		if (r->bind_flags & NPU_BIND_NO_SYNC)
			continue;
		/* Only declared device-read bindings require host -> device maintenance. */
		if ((r->bind_flags & (NPU_BIND_READ | NPU_BIND_WRITE)) == 0u)
			continue;
		if ((r->bind_flags & NPU_BIND_READ) == 0u)
			continue;

		while (!npu_sync_range_try_add(ranges, &nr, r->bo,
					       r->offset, r->len)) {
			for (j = 0u; j < nr; ++j) {
				enum npu_sync_model sm =
					npu_bo_effective_sync_model(nd, ranges[j].bo);

				err = npu_mem_prep_for_device(
					nd, ranges[j].bo, ranges[j].offset,
					ranges[j].len, LITENPU_SYNC_TO_DEV);
				if (err)
					return err;
				npu_queue_ring_reuse_note_staging_sync(
					nd, ranges[j].bo, ranges[j].offset,
					ranges[j].len);
				if (npu_sync_model_needs_maintenance(sm)) {
					nd->mem_backend.sync_stats.bo_sync_calls        += 1ULL;
					nd->mem_backend.sync_stats.bo_sync_to_dev_calls += 1ULL;
					nd->mem_backend.sync_stats.bo_sync_bytes        += ranges[j].len;
					if (npu_dev_is_device_local(nd))
						nd->mem_backend.sync_stats.h2c_staging_bytes += ranges[j].len;
				}
			}
			nr = 0u;
		}
	}

	for (j = 0u; j < nr; ++j) {
		enum npu_sync_model sm =
			npu_bo_effective_sync_model(nd, ranges[j].bo);

		err = npu_mem_prep_for_device(
			nd, ranges[j].bo, ranges[j].offset,
			ranges[j].len, LITENPU_SYNC_TO_DEV);
		if (err)
			return err;
		npu_queue_ring_reuse_note_staging_sync(
			nd, ranges[j].bo, ranges[j].offset, ranges[j].len);
		if (npu_sync_model_needs_maintenance(sm)) {
			nd->mem_backend.sync_stats.bo_sync_calls        += 1ULL;
			nd->mem_backend.sync_stats.bo_sync_to_dev_calls += 1ULL;
			nd->mem_backend.sync_stats.bo_sync_bytes        += ranges[j].len;
			if (npu_dev_is_device_local(nd))
				nd->mem_backend.sync_stats.h2c_staging_bytes += ranges[j].len;
		}
	}
	return 0;
}

static void npu_flush_finish_ranges(struct npu_dev *nd,
				    const struct npu_sync_range *ranges,
				    u32 nr, bool one_flush, int *first_err)
{
	u32 j;

	for (j = 0u; j < nr; ++j) {
		enum npu_sync_model sm =
			npu_bo_effective_sync_model(nd, ranges[j].bo);
		int rc = npu_mem_finish_for_cpu(
			nd, ranges[j].bo, ranges[j].offset,
			ranges[j].len, LITENPU_SYNC_FROM_DEV);

		if (rc == 0) {
			npu_queue_ring_reuse_note_staging_sync(
				nd, ranges[j].bo, ranges[j].offset,
				ranges[j].len);
			if (npu_sync_model_needs_maintenance(sm)) {
				nd->mem_backend.sync_stats.bo_sync_calls          += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_from_dev_calls += 1ULL;
				nd->mem_backend.sync_stats.bo_sync_bytes          += ranges[j].len;
				if (npu_dev_is_device_local(nd))
					nd->mem_backend.sync_stats.c2h_staging_bytes += ranges[j].len;
			}
		} else if (*first_err == 0) {
			*first_err = rc;
		}
		if (one_flush)
			return;
	}
}

/* Caller holds `fe->lock`. */
static int npu_finish_fence_cpu_sync(struct npu_dev *nd, struct npu_fence_entry *fe)
{
	struct npu_sync_range ranges[NPU_SYNC_COALESCE_MAX];
	u32 nr = 0u;
	u32 i;
	bool one_flush;
	int first_err = 0;

	if (!nd || !fe)
		return 0;
	if ((!nd->transport || !nd->transport->finish_for_cpu) &&
	    (!nd->mem_backend.ops || !nd->mem_backend.ops->finish_for_cpu))
		return 0;
	if (!fe->bo_refs || fe->num_bo_refs == 0u)
		return 0;
	one_flush = npu_sync_one_flush_covers_all(nd);

	if (one_flush) {
		u32 eligible = 0u;
		u64 total_bytes = 0ULL;
		const struct npu_fence_bo_ref *first =
			npu_find_first_sync_ref(fe->bo_refs, fe->num_bo_refs,
						NPU_BIND_WRITE,
						&eligible, &total_bytes);
		int rc;

		if (eligible == 0u || !first)
			return 0;
		/*
		 * Point 2 (FROM_DEV): single whole-cache flush strictly AFTER HW
		 * fence completion covers every output and STATE_INOUT BO.
		 */
		rc = npu_mem_finish_for_cpu(nd, first->bo, first->offset,
					    first->len, LITENPU_SYNC_FROM_DEV);
		if (rc == 0) {
			npu_queue_ring_reuse_note_staging_sync(
				nd, first->bo, first->offset, first->len);
			nd->mem_backend.sync_stats.whole_cache_flush_from_dev          += 1ULL;
			nd->mem_backend.sync_stats.point2_outputs_state_from_dev_flushes += 1ULL;
			nd->mem_backend.sync_stats.bo_sync_calls                       += 1ULL;
			nd->mem_backend.sync_stats.bo_sync_from_dev_calls              += 1ULL;
			nd->mem_backend.sync_stats.bo_sync_bytes                       += total_bytes;
			if (eligible > 1u) {
				nd->mem_backend.sync_stats.coalesced_from_dev_flushes +=
					(u64)(eligible - 1u);
			}
		}
		return rc;
	}

	for (i = 0u; i < fe->num_bo_refs; ++i) {
		struct npu_fence_bo_ref *r = &fe->bo_refs[i];

		if (!r->bo || r->len == 0ULL)
			continue;
		if (r->bind_flags & NPU_BIND_NO_SYNC)
			continue;
		/* Only declared device-write bindings require device -> host maintenance. */
		if ((r->bind_flags & (NPU_BIND_READ | NPU_BIND_WRITE)) == 0u)
			continue;
		if ((r->bind_flags & NPU_BIND_WRITE) == 0u)
			continue;

		while (!npu_sync_range_try_add(ranges, &nr, r->bo,
					       r->offset, r->len)) {
			npu_flush_finish_ranges(nd, ranges, nr, false,
						&first_err);
			nr = 0u;
		}
	}
	npu_flush_finish_ranges(nd, ranges, nr, false, &first_err);
	return first_err;
}

/* Progress Watchdog Check (Only resets core if HW truly stalled with active jobs) ------------- */

static void npu_check_progress_watchdog(struct npu_dev *nd, u32 core_id)
{
	litenpu_device_t *ldev = nd->ldev;
	bool reset = false;

	if (!ldev)
		return;

	if (litenpu_sched_watchdog_poll(ldev, core_id, &reset) == LITENPU_OK &&
	    reset) {
		npu_queue_ring_reuse_note_core_reset(nd, core_id);
		npu_wake_waiters(nd);
	}
}

static bool npu_poll_fence_entry(struct npu_dev *nd, struct npu_fence_entry *fe,
				 u32 *core_mask_out, u64 *hw_cyc_out,
				 u64 *stall_cyc_out, int *first_err_out)
{
	bool all_done = true;
	u32 core_mask = 0u;
	u64 hw_cyc = 0ULL;
	u64 stall_cyc = 0ULL;
	u64 min_start_hw[NPU_UAPI_MAX_CORES];
	u64 max_end_hw[NPU_UAPI_MAX_CORES];
	u64 min_start_st[NPU_UAPI_MAX_CORES];
	u64 max_end_st[NPU_UAPI_MAX_CORES];
	bool core_has_item[NPU_UAPI_MAX_CORES];
	int first_err = 0;
	u32 i;
	u32 c;

	for (c = 0u; c < NPU_UAPI_MAX_CORES; ++c) {
		min_start_hw[c]  = ~0ULL;
		max_end_hw[c]    = 0ULL;
		min_start_st[c]  = ~0ULL;
		max_end_st[c]    = 0ULL;
		core_has_item[c] = false;
	}

	for (i = 0u; i < fe->num_hw_fences; ++i) {
		struct npu_hw_fence_item *item = &fe->hw_fences[i];
		u32 cid = item->fence.core_id;

		if (cid < nd->num_cores)
			core_mask |= (1u << cid);

		if (!item->done) {
			u64 cur_hw = 0ULL, cur_st = 0ULL;
			int prc;

			/*
			 * Sample before polling: `litenpu_poll()` can retire this fence and
			 * immediately ring the next deferred job, starting a fresh CommandRing
			 * activation that resets hardware `PERF_*_CYCLES` back to 0. Sampling
			 * after poll would then read the next activation's small count and drop
			 * the completed activation's cycles. Sampling every iteration (even when
			 * still pending) also keeps long activations incrementally accumulated
			 * across 32-bit counter wrap.
			 */
			if (cid < nd->num_cores) {
				npu_sample_core_cycles(nd, cid, &cur_hw, &cur_st);
				npu_queue_sync_telemetry(nd, cid, cur_hw, true);
			}
			prc = litenpu_poll(nd->ldev, item->fence);

			if (prc == LITENPU_POLL_DONE || prc < 0) {
				item->done   = true;
				item->status = (prc == LITENPU_POLL_DONE) ?
					       0 : npu_errno_from_litenpu(prc);
				npu_queue_ring_reuse_note_fence_retired(
					nd, cid, item->fence.job_id);
				if (fe->owner) {
					if (item->status == 0)
						atomic64_inc(&fe->owner->completed_jobs);
					else
						atomic64_inc(&fe->owner->failed_jobs);
				}
				if (cid < nd->num_cores) {
					item->end_hw_cycles    = cur_hw;
					item->end_stall_cycles = cur_st;
					item->hw_cycles        = (cur_hw >= item->start_hw_cycles) ?
								 (cur_hw - item->start_hw_cycles) : 0ULL;
					item->stall_cycles     = (cur_st >= item->start_stall_cycles) ?
								 (cur_st - item->start_stall_cycles) : 0ULL;
				}
			} else {
				all_done = false;
			}
		}

		if (item->done && cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) {
			if (!core_has_item[cid] || item->start_hw_cycles < min_start_hw[cid])
				min_start_hw[cid] = item->start_hw_cycles;
			if (item->end_hw_cycles > max_end_hw[cid])
				max_end_hw[cid] = item->end_hw_cycles;
			if (!core_has_item[cid] || item->start_stall_cycles < min_start_st[cid])
				min_start_st[cid] = item->start_stall_cycles;
			if (item->end_stall_cycles > max_end_st[cid])
				max_end_st[cid] = item->end_stall_cycles;
			core_has_item[cid] = true;
		} else if (item->done) {
			hw_cyc    += item->hw_cycles;
			stall_cyc += item->stall_cycles;
		}
		if (item->done && item->status != 0 && first_err == 0)
			first_err = item->status;
	}

	for (c = 0u; c < nd->num_cores && c < NPU_UAPI_MAX_CORES; ++c) {
		if (core_has_item[c]) {
			if (max_end_hw[c] >= min_start_hw[c])
				hw_cyc += max_end_hw[c] - min_start_hw[c];
			if (max_end_st[c] >= min_start_st[c])
				stall_cyc += max_end_st[c] - min_start_st[c];
		}
	}

	if (core_mask_out)
		*core_mask_out = core_mask;
	if (hw_cyc_out)
		*hw_cyc_out = hw_cyc;
	if (stall_cyc_out)
		*stall_cyc_out = stall_cyc;
	if (first_err_out)
		*first_err_out = first_err;

	return all_done;
}

/* Query Device & Query Stats IOCTLs ------------------------------------------------------------ */

long npu_ioctl_query_device(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_device_info ioc;
	litenpu_device_info_t info;
	int rc;

	rc = litenpu_get_device_info(nd->ldev, &info);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version         = NPU_UAPI_ABI_VERSION;
	ioc.drv_version         = info.drv_version;
	ioc.hw_abi_version      = info.abi_version;
	ioc.num_cores           = info.num_cores;
	ioc.tile_m              = info.tile_m;
	ioc.tile_n              = info.tile_n;
	ioc.tile_k              = info.tile_k;
	ioc.simd_k              = info.simd_k;
	ioc.lanes_n             = info.lanes_n;
	ioc.dma_bytes           = info.dma_bytes;
	ioc.feature_mask        = info.feature_mask;
	ioc.feature_mask_any    = info.feature_mask_any;
	ioc.dtype_mask          = info.dtype_mask;
	ioc.mem_is_device_local = info.mem_is_device_local;
	ioc.phys_addr_bits      = info.phys_addr_bits;
	{
		u64 cap_total = 0ULL;
		u64 cap_free = 0ULL;
		bool managed = npu_mem_query_capacity(nd, &cap_total, &cap_free);

		ioc.mem_total_bytes = cap_total ? cap_total : info.mem_total_bytes;
		ioc.mem_free_bytes  = managed ? cap_free : info.mem_free_bytes;
	}
	ioc.onchip_total_bytes  = info.onchip_total_bytes;
	{
		enum npu_sync_model sm = npu_dev_sync_model(nd);
		const char *base_name = info.name[0] ? info.name : "npu";

		if (sm == NPU_SYNC_MODEL_WHOLE_CACHE)
			snprintf(ioc.name, sizeof(ioc.name), "%.26s[wc]", base_name);
		else if (sm == NPU_SYNC_MODEL_UNCACHED)
			snprintf(ioc.name, sizeof(ioc.name), "%.26s[uc]", base_name);
		else if (sm == NPU_SYNC_MODEL_COHERENT)
			snprintf(ioc.name, sizeof(ioc.name), "%.25s[coh]", base_name);
		else
			strscpy(ioc.name, base_name, sizeof(ioc.name));
	}

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf ? nf->nd : NULL;
	struct npu_ioc_hw_info ioc;
	litenpu_hw_info_t hi;
	int rc;

	if (!nd || !nd->ldev)
		return -ENODEV;
	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	if (ioc.abi_version != NPU_UAPI_ABI_VERSION ||
	    ioc.struct_size != (u32)sizeof(ioc))
		return -EINVAL;

	memset(&hi, 0, sizeof(hi));
	rc = litenpu_get_hw_info(nd->ldev, &hi);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version            = NPU_UAPI_ABI_VERSION;
	ioc.struct_size            = (u32)sizeof(ioc);
	ioc.info_flags             = hi.info_flags;
	ioc.num_cores              = hi.num_cores;
	ioc.hw_abi_version         = hi.hw_abi_version;
	ioc.drv_version            = hi.drv_version ? hi.drv_version :
				     LITENPU_DRV_VERSION;
	ioc.tile_m                 = hi.tile_m;
	ioc.tile_n                 = hi.tile_n;
	ioc.tile_k                 = hi.tile_k;
	ioc.simd_k                 = hi.simd_k;
	ioc.lanes_n                = hi.lanes_n;
	ioc.dma_bytes              = hi.dma_bytes;
	ioc.feature_mask           = hi.feature_mask;
	ioc.feature_mask_any       = hi.feature_mask_any;
	ioc.dtype_mask             = hi.dtype_mask;
	ioc.cmdq_fifo_depth        = hi.cmdq_fifo_depth;
	ioc.max_ring_order         = hi.max_ring_order;
	ioc.mem_is_device_local    = hi.mem_is_device_local;
	ioc.phys_addr_bits         = hi.phys_addr_bits;
	ioc.hw_config_id           = hi.hw_config_id;
	ioc.sys_clk_hz             = hi.sys_clk_hz;
	ioc.npu_clk_hz             = hi.npu_clk_hz;
	ioc.vram_bytes             = hi.vram_bytes;
	ioc.onchip_per_core_bytes  = hi.onchip_per_core_bytes;
	ioc.onchip_total_bytes     = hi.onchip_total_bytes;
	{
		u64 cap_total = 0ULL;

		(void)npu_mem_query_capacity(nd, &cap_total, NULL);
		ioc.mem_total_bytes = cap_total ? cap_total : hi.mem_total_bytes;
	}

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

long npu_ioctl_query_stats(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_device_stats ioc;
	litenpu_device_stats_t st;
	u64 total_hw = 0ULL;
	u64 total_st = 0ULL;
	bool monotonic = (nd->num_cores > 0u);
	u32 c;
	int rc;

	rc = litenpu_get_device_stats(nd->ldev, &st);
	if (rc != LITENPU_OK)
		return npu_errno_from_litenpu(rc);

	for (c = 0u; c < nd->num_cores; ++c) {
		u64 chw = 0ULL, cst = 0ULL;

		npu_sample_core_cycles(nd, c, &chw, &cst);
		total_hw += chw;
		total_st += cst;
		if (c < LITENPU_MAX_CORES && !nd->cores[c].monotonic_telemetry)
			monotonic = false;
	}

	memset(&ioc, 0, sizeof(ioc));
	ioc.num_cores          = st.num_cores;
	ioc.watchdog_resets    = st.watchdog_resets;
	ioc.active_jobs        = st.active_jobs;
	ioc.peak_qdepth        = st.peak_qdepth;
	ioc.submitted_jobs     = st.submitted_jobs;
	ioc.completed_jobs     = st.completed_jobs;
	ioc.failed_jobs        = st.failed_jobs;
	if (monotonic) {
		ioc.total_hw_cycles    = total_hw;
		ioc.total_stall_cycles = total_st;
	} else {
		ioc.total_hw_cycles    = (total_hw > st.total_hw_cycles) ?
					 total_hw : st.total_hw_cycles;
		ioc.total_stall_cycles = (total_st > st.total_stall_cycles) ?
					 total_st : st.total_stall_cycles;
	}
	for (c = 0u; c < NPU_UAPI_MAX_CORES && c < LITENPU_MAX_CORES; ++c)
		ioc.per_core_completed[c] = st.per_core_completed[c];

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

/* Submission Path (`NPU_IOC_SUBMIT` & `NPU_IOC_SUBMIT_BATCH`) ---------------------------------- */

static int npu_validate_submit_header(const struct npu_ioc_submit *sub)
{
	if (!sub)
		return -EINVAL;
	if (sub->priority > NPU_PRIO_HIGH)
		return -EINVAL;
	if ((sub->flags & ~NPU_SUBMIT_FLAG_MASK) != 0u)
		return -EINVAL;
	if (sub->num_bindings > NPU_UAPI_MAX_BINDINGS)
		return -EINVAL;
	if (sub->repeat > NPU_UAPI_MAX_REPEAT)
		return -EINVAL;
	return 0;
}

static u32 npu_submit_effective_repeat(const struct npu_ioc_submit *sub)
{
	return (sub->repeat == 0u) ? 1u : sub->repeat;
}

/*
 * Prepare one submit into caller-provided, preallocated `refs` storage
 * (`sub->num_bindings` entries; inline in `npu_fence_entry` for common submits
 * or a slice of a group fence BO-ref array). On failure, any BO references
 * taken by this call are released before returning; the caller owns the storage.
 */
static int npu_prepare_one_submit(struct npu_file *nf,
				  const struct npu_ioc_submit *sub,
				  struct npu_graph **graph_out,
				  litenpu_binding_table_t *bt_out,
				  struct npu_fence_bo_ref *refs,
				  u32 *num_refs_out,
				  u32 *repeat_out,
				  bool prep_sync)
{
	struct npu_dev *nd = nf->nd;
	struct npu_space_binding bindings[NPU_UAPI_MAX_BINDINGS];
	struct npu_graph *g = NULL;
	u32 bound_mask = 0u;
	u32 repeat;
	u32 filled = 0u;
	u32 i;
	int err = 0;

	err = npu_validate_submit_header(sub);
	if (err)
		return err;
	repeat = npu_submit_effective_repeat(sub);
	if (sub->num_bindings > 0u && !refs)
		return -EINVAL;

	g = npu_graph_lookup_get(nf, sub->graph_handle, &err);
	if (!g)
		return err;

	if (sub->num_bindings > 0u) {
		if (sub->bindings_ptr == 0ULL) {
			npu_graph_put(g);
			return -EINVAL;
		}
		if (copy_from_user(bindings,
				   (const void __user *)(uintptr_t)sub->bindings_ptr,
				   (size_t)sub->num_bindings * sizeof(struct npu_space_binding))) {
			npu_graph_put(g);
			return -EFAULT;
		}
	}

	litenpu_binding_init(bt_out);

	for (i = 0u; i < sub->num_bindings; ++i) {
		const struct npu_space_binding *b = &bindings[i];
		struct npu_bo *bo;
		u64 min_bytes;
		u64 max_delta;
		u64 sync_len;
		u32 sp_bit;

		if (b->space_id == 0u || b->space_id >= LITENPU_NUM_BINDABLE_SPACES) {
			err = -EINVAL;
			goto err_refs;
		}
		if ((b->flags & ~NPU_BIND_FLAG_MASK) != 0u) {
			err = -EINVAL;
			goto err_refs;
		}
		sp_bit = 1u << b->space_id;
		if ((bound_mask & sp_bit) != 0u) {
			err = -EINVAL;
			goto err_refs;
		}
		if ((b->offset & 63ULL) != 0ULL) {
			err = -EINVAL;
			goto err_refs;
		}

		bo = npu_bo_lookup_get(nf, b->bo_handle, &err);
		if (!bo)
			goto err_refs;

		min_bytes = g->min_space_bytes[b->space_id];
		max_delta = g->max_reloc_delta[b->space_id];
		if (lp_reloc_binding_bounds_check(b->offset, bo->size,
						  min_bytes, max_delta) !=
		    LP_RELOC_BINDING_OK ||
		    lp_reloc_binding_span_bytes(min_bytes, max_delta,
						&sync_len) !=
		    LP_RELOC_BINDING_OK) {
			npu_bo_put(bo);
			err = -EACCES;
			goto err_refs;
		}
		{
			u8 access_flags = (g->space_access_valid != 0u) ?
					  g->space_access_flags[b->space_id] : 0u;
			u8 req_ro = (b->space_id == NPU_SPACE_WEIGHTS ||
				     b->space_id == NPU_SPACE_LUT) ? 1u : 0u;
			int vrc;

			vrc = lp_reloc_binding_validate_space_override(
				b->space_id, b->offset, bo->size, bo->dev_addr,
				nd->phys_addr_bits, min_bytes, max_delta,
				access_flags, req_ro, &sync_len);
			if (vrc != LP_RELOC_BINDING_OK) {
				npu_bo_put(bo);
				err = (vrc == LP_RELOC_BINDING_ERR_ALIGNMENT ||
				       vrc == LP_RELOC_BINDING_ERR_INVALID)
					? -EINVAL : -EACCES;
				goto err_refs;
			}
		}

		refs[i].bo         = bo;
		refs[i].offset     = b->offset;
		/* Exact minimal range (`min_space_bytes + max_reloc_delta`), never full-BO sync. */
		refs[i].len        = sync_len;
		if (g->space_access_valid != 0u) {
			refs[i].bind_flags = (u32)lp_reloc_binding_binding_flags_for_space(
				g->space_access_flags, b->space_id,
				npu_dev_is_device_local(nd));
		} else {
			refs[i].bind_flags = b->flags;
		}
		filled = i + 1u;

		litenpu_binding_set_addr(bt_out, (uint8_t)b->space_id,
					 bo->dev_addr + b->offset);
		bound_mask |= sp_bit;
	}

	if ((g->used_space_mask & ~bound_mask) != 0u) {
		err = -EINVAL;
		goto err_refs;
	}

	/* Synchronize exact coalesced ranges (skip NO_SYNC/non-access flags) before doorbell. */
	if (prep_sync) {
		err = npu_sync_prep_refs(nd, refs, sub->num_bindings);
		if (err)
			goto err_refs;
	}

	*graph_out    = g;
	*num_refs_out = sub->num_bindings;
	*repeat_out   = repeat;
	return 0;

err_refs:
	for (i = 0u; i < filled; ++i) {
		if (refs[i].bo) {
			npu_bo_put(refs[i].bo);
			refs[i].bo = NULL;
		}
	}
	npu_graph_put(g);
	return err;
}

static void npu_prepare_core_cycle_baseline(struct npu_dev *nd,
					      u64 pre_hw[NPU_UAPI_MAX_CORES],
					      u64 pre_st[NPU_UAPI_MAX_CORES])
{
	u32 c;

	for (c = 0u; c < nd->num_cores && c < NPU_UAPI_MAX_CORES; ++c) {
		unsigned long flags;

		/*
		 * Sample under one `irq_lock` hold (serialized vs IRQ/query/reset paths).
		 * Do not reset `last_*` on idle: the hardware still holds the last
		 * activation's final count, and clearing the baseline here would double-count
		 * it on the next sample. Activation resets are tracked at the exact MMIO
		 * start/reset writes in `npu_core_cycles_guarded_reg_write()`.
		 */
		spin_lock_irqsave(&nd->irq_lock, flags);
		npu_sample_core_cycles_locked(nd, c, &pre_hw[c], &pre_st[c]);
		spin_unlock_irqrestore(&nd->irq_lock, flags);
	}
}

static int npu_submit_graph_repeat(struct npu_dev *nd,
				   struct npu_file *nf,
				   struct npu_graph *g,
				   const litenpu_binding_table_t *bt,
				   const struct npu_fence_bo_ref *refs,
				   u32 num_refs,
				   const struct npu_ioc_submit *sub,
				   u32 repeat,
				   struct npu_hw_fence_item *items)
{
	litenpu_submit_opts_t opts;
	u64 pre_hw[NPU_UAPI_MAX_CORES];
	u64 pre_st[NPU_UAPI_MAX_CORES];
	u32 r;
	int rc;

	litenpu_submit_opts_init_default(&opts);
	opts.preferred_core = LITENPU_CORE_ANY;
	opts.priority       = (litenpu_sched_prio_t)sub->priority;
	if (sub->flags & NPU_SUBMIT_FLAG_SINGLE_TILE)
		opts.flags |= LITENPU_SUBMIT_FLAG_SINGLE_TILE;
	if (sub->flags & NPU_SUBMIT_FLAG_KEEP_BASES)
		opts.flags |= LITENPU_SUBMIT_FLAG_KEEP_BASES;

	npu_queue_configure_sched_sync_caps(nd);

	for (r = 0u; r < repeat; ++r) {
		litenpu_fence_t hwf;
		u64 seq_before = nd->mem_backend.sync_stats.ring_sync_seq;
		bool deferred_point1 = (r == 0u) &&
				       npu_queue_scheduler_owns_point1_to_dev(nd);
		u32 cid;

		npu_prepare_core_cycle_baseline(nd, pre_hw, pre_st);

		rc = litenpu_submit_graph(nd->ldev, &g->cmd_graph, bt, &opts, &hwf);
		if (rc != LITENPU_OK) {
			u32 k;

			for (k = 0u; k < r; ++k) {
				u32 prev_cid = items[k].fence.core_id;

				(void)litenpu_wait(nd->ldev, items[k].fence, 5000u);
				if (prev_cid < nd->num_cores) {
					u64 cur_hw = 0ULL;

					npu_sample_core_cycles(nd, prev_cid,
							       &cur_hw, NULL);
					npu_queue_sync_telemetry(nd, prev_cid,
								 cur_hw, false);
				}
				items[k].done = true;
				npu_queue_ring_reuse_note_fence_retired(
					nd, prev_cid, items[k].fence.job_id);
			}
			return npu_errno_from_litenpu(rc);
		}

		nd->mem_backend.sync_stats.submit_count += 1ULL;
		cid = hwf.core_id;
		/*
		 * Safety fallback: if Point 1 was deferred to CommandRing sync on a
		 * WHOLE_CACHE backend, verify a ring TO_DEV flush ran (or the job was
		 * queued in the deferred queue and will flush before its doorbell).
		 * If a path skipped CommandRing write entirely, fire Point 1 once here.
		 */
		if (deferred_point1 &&
		    nd->mem_backend.sync_stats.ring_sync_seq == seq_before &&
		    !npu_queue_core_has_queued_descs(nd, cid)) {
			u32 eligible = 0u;
			u64 total_bytes = 0ULL;
			const struct npu_fence_bo_ref *first =
				npu_find_first_sync_ref(refs, num_refs,
							NPU_BIND_READ,
							&eligible, &total_bytes);

			if (first && eligible > 0u) {
				int sync_err = npu_mem_prep_for_device(
					nd, first->bo, first->offset,
					first->len, LITENPU_SYNC_TO_DEV);

				if (!sync_err) {
					nd->mem_backend.sync_stats.whole_cache_flush_to_dev          += 1ULL;
					nd->mem_backend.sync_stats.point1_ring_inputs_to_dev_flushes += 1ULL;
					nd->mem_backend.sync_stats.bo_sync_calls                     += 1ULL;
					nd->mem_backend.sync_stats.bo_sync_to_dev_calls              += 1ULL;
					nd->mem_backend.sync_stats.bo_sync_bytes                     += total_bytes;
				}
			}
		}

		npu_queue_ring_reuse_note_submit(
			nd, g, refs, num_refs, bt, sub->flags, &hwf);
		items[r].fence              = hwf;
		items[r].done               = false;
		items[r].status             = 0;
		items[r].end_hw_cycles      = 0ULL;
		items[r].end_stall_cycles   = 0ULL;
		items[r].hw_cycles          = 0ULL;
		items[r].stall_cycles       = 0ULL;
		items[r].start_hw_cycles    = (cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) ?
					      pre_hw[cid] : 0ULL;
		items[r].start_stall_cycles = (cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES) ?
					      pre_st[cid] : 0ULL;
		if (nf)
			atomic64_inc(&nf->submitted_jobs);
	}

	return 0;
}

static int npu_register_fence_entry(struct npu_file *nf, struct npu_fence_entry *fe)
{
	struct npu_dev *nd = nf->nd;
	int id;

	mutex_lock(&nd->obj_lock);
	if (nf->closing) {
		mutex_unlock(&nd->obj_lock);
		return -EBADF;
	}
	id = idr_alloc_cyclic(&nd->fence_idr, fe, 1, INT_MAX, GFP_KERNEL);
	if (id < 0) {
		mutex_unlock(&nd->obj_lock);
		return id;
	}
	fe->fence_id = (u32)id;
	fe->owner    = nf;
	list_add_tail(&fe->file_node, &nf->fence_list);
	kref_get(&nf->refcount);   /* dropped by `npu_fence_release()` via `fe->owner` */
	kref_get(&fe->refcount);   /* registration reference */
	mutex_unlock(&nd->obj_lock);
	return 0;
}

long npu_ioctl_submit(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_submit ioc;
	struct npu_graph *g = NULL;
	litenpu_binding_table_t bt;
	struct npu_fence_entry *fe = NULL;
	u32 num_refs = 0u;
	u32 repeat = 1u;
	int rc;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;
	rc = npu_validate_submit_header(&ioc);
	if (rc)
		return rc;

	fe = npu_fence_entry_alloc(nd);
	if (!fe)
		return -ENOMEM;
	rc = npu_fence_alloc_bo_refs(fe, ioc.num_bindings);
	if (rc) {
		npu_fence_put(fe);
		return rc;
	}

	rc = npu_prepare_one_submit(nf, &ioc, &g, &bt, fe->bo_refs,
				    &num_refs, &repeat, true);
	if (rc) {
		npu_fence_put(fe);
		return rc;
	}

	/* From here on `fe` owns the BO references prepared above. */
	fe->num_bo_refs = num_refs;

	rc = npu_fence_alloc_items(fe, repeat);
	if (rc) {
		npu_graph_put(g);
		npu_fence_put(fe);
		return rc;
	}

	rc = npu_submit_graph_repeat(nd, nf, g, &bt, fe->bo_refs, num_refs,
				     &ioc, repeat, fe->hw_fences);
	npu_graph_put(g);
	g = NULL;
	if (rc) {
		npu_fence_put(fe);
		return rc;
	}

	rc = npu_register_fence_entry(nf, fe);
	if (rc) {
		/* Jobs are live: consume them before the BO references are dropped. */
		npu_fence_drain_hw(nd, fe);
		npu_fence_put(fe);
		return rc;
	}

	/* We still hold the creator reference, so `fe` cannot vanish under concurrent waiters. */
	ioc.fence_id = fe->fence_id;
	npu_fence_put(fe);
	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc)))
		return -EFAULT;

	return 0;
}

#define NPU_BATCH_INLINE_SUBMITS NPU_FENCE_INLINE_HW_FENCES

long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_submit_batch ioc;
	struct npu_ioc_submit subs_inline[NPU_BATCH_INLINE_SUBMITS];
	struct npu_ioc_submit *subs = subs_inline;
	struct npu_fence_entry *sub_fes_inline[NPU_BATCH_INLINE_SUBMITS];
	struct npu_fence_entry **sub_fes = sub_fes_inline;
	u32 fences_out_inline[NPU_BATCH_INLINE_SUBMITS];
	u32 *fences_out = fences_out_inline;
	struct npu_graph *group_graphs_inline[NPU_BATCH_INLINE_SUBMITS];
	litenpu_binding_table_t group_bts_inline[NPU_BATCH_INLINE_SUBMITS];
	struct npu_graph **group_graphs = NULL;
	litenpu_binding_table_t *group_bts = NULL;
	struct npu_fence_entry *group_fe = NULL;
	u32 total_hw_fences = 0u;
	u32 total_bo_refs = 0u;
	u32 num_sub_registered = 0u;
	bool group_registered = false;
	bool subs_heap = false;
	bool want_sub_arrays_heap = false;
	bool group_arrays_heap = false;
	void *sub_arrays_heap = NULL;
	bool want_sub;
	bool want_group;
	bool group_only;
	u32 i;
	int rc = 0;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	if (ioc.num_submits == 0u || ioc.num_submits > NPU_UAPI_MAX_BATCH)
		return -EINVAL;
	if (ioc.submits_ptr == 0ULL)
		return -EINVAL;
	/*
	 * UAPI ABI v3: bit 0 (former `NPU_BATCH_SPREAD`) is removed/reserved-rejected
	 * with `-EOPNOTSUPP`; unknown bits are rejected with `-EINVAL` before any
	 * allocation or submission. Unknown-bit precedence matches user-space flag
	 * validation. `NPU_BATCH_GROUP_FENCE` is the only supported/consumed flag.
	 */
	if ((ioc.flags & ~(NPU_BATCH_FLAG_MASK | NPU_BATCH_SPREAD_REMOVED)) != 0u)
		return -EINVAL;
	if ((ioc.flags & NPU_BATCH_SPREAD_REMOVED) != 0u)
		return -EOPNOTSUPP;

	/* Per-submit fences only when userspace gave an output array; the group fence is built only
	 * on request (`NPU_BATCH_GROUP_FENCE`) or as the sole handle when no per-submit array exists. */
	want_sub   = (ioc.fences_out_ptr != 0ULL);
	want_group = !want_sub || (ioc.flags & NPU_BATCH_GROUP_FENCE) != 0u;
	group_only = !want_sub;

	if (ioc.num_submits <= NPU_BATCH_INLINE_SUBMITS) {
		memset(subs_inline, 0, sizeof(subs_inline));
		subs = subs_inline;
	} else {
		/* Large batches may exceed contiguous kmalloc order: vmalloc fallback safe. */
		subs = kvcalloc(ioc.num_submits, sizeof(*subs), GFP_KERNEL);
		if (!subs)
			return -ENOMEM;
		subs_heap = true;
	}

	if (copy_from_user(subs, (const void __user *)(uintptr_t)ioc.submits_ptr,
			   (size_t)ioc.num_submits * sizeof(*subs))) {
		rc = -EFAULT;
		goto out_free;
	}

	if (want_sub) {
		if (ioc.num_submits <= NPU_BATCH_INLINE_SUBMITS) {
			memset(fences_out_inline, 0, sizeof(fences_out_inline));
			memset(sub_fes_inline, 0, sizeof(sub_fes_inline));
			fences_out = fences_out_inline;
			sub_fes    = sub_fes_inline;
		} else {
			size_t n = (size_t)ioc.num_submits;
			size_t ptr_bytes = n * sizeof(*sub_fes);
			size_t total_bytes = ptr_bytes + n * sizeof(u32);

			/* One batch-level allocation backs both per-submit output arrays. */
			sub_arrays_heap = kvcalloc(total_bytes, 1u, GFP_KERNEL);
			if (!sub_arrays_heap) {
				rc = -ENOMEM;
				goto out_free;
			}
			sub_fes = (struct npu_fence_entry **)sub_arrays_heap;
			fences_out = (u32 *)((uint8_t *)sub_arrays_heap + ptr_bytes);
			want_sub_arrays_heap = true;
		}
	} else {
		fences_out = NULL;
		sub_fes    = NULL;
	}

	if (group_only) {
		/*
		 * Group-only batch (the W5a-II 3-item kernel submit shape): prepare and
		 * submit straight into the group fence so there is one fence entry, one
		 * combined HW-fence/BO-ref set, and zero per-item heap allocations.
		 */
		u32 hf_pos = 0u;
		u32 bo_pos = 0u;

		for (i = 0u; i < ioc.num_submits; ++i) {
			rc = npu_validate_submit_header(&subs[i]);
			if (rc)
				goto err_unwind;
			total_hw_fences += npu_submit_effective_repeat(&subs[i]);
			total_bo_refs   += subs[i].num_bindings;
		}

		group_fe = npu_fence_entry_alloc(nd);
		if (!group_fe) {
			rc = -ENOMEM;
			goto err_unwind;
		}
		rc = npu_fence_alloc_items(group_fe, total_hw_fences);
		if (rc)
			goto err_unwind;
		/* Capacity allocated above; populate entries as each item submits. */
		group_fe->num_hw_fences = 0u;
		rc = npu_fence_alloc_bo_refs(group_fe, total_bo_refs);
		if (rc)
			goto err_unwind;

		if (ioc.num_submits <= NPU_BATCH_INLINE_SUBMITS) {
			memset(group_graphs_inline, 0, sizeof(group_graphs_inline));
			memset(group_bts_inline, 0, sizeof(group_bts_inline));
			group_graphs = group_graphs_inline;
			group_bts    = group_bts_inline;
		} else {
			group_graphs = kvcalloc(ioc.num_submits, sizeof(*group_graphs),
						GFP_KERNEL);
			if (!group_graphs) {
				rc = -ENOMEM;
				goto err_unwind;
			}
			group_bts = kvcalloc(ioc.num_submits, sizeof(*group_bts),
					     GFP_KERNEL);
			if (!group_bts) {
				kvfree(group_graphs);
				group_graphs = NULL;
				rc = -ENOMEM;
				goto err_unwind;
			}
			group_arrays_heap = true;
		}

		/* Phase 1: resolve all bindings/BO refs without ringing any doorbell. */
		for (i = 0u; i < ioc.num_submits; ++i) {
			struct npu_graph *g = NULL;
			litenpu_binding_table_t bt;
			struct npu_fence_bo_ref *refs_slice = NULL;
			u32 num_refs = 0u;
			u32 repeat = 1u;

			if (subs[i].num_bindings > 0u)
				refs_slice = &group_fe->bo_refs[bo_pos];
			rc = npu_prepare_one_submit(nf, &subs[i], &g, &bt,
						    refs_slice, &num_refs, &repeat,
						    false);
			if (rc)
				goto err_unwind;
			group_graphs[i] = g;
			group_bts[i]    = bt;
			bo_pos         += num_refs;
			group_fe->num_bo_refs = bo_pos;
		}

		/* One coalesced prep sync pass covers every item before the first doorbell. */
		rc = npu_sync_prep_refs(nd, group_fe->bo_refs, bo_pos);
		if (rc)
			goto err_unwind;

		/* Phase 2: submit every prepared item into the shared group fence.
		 * Coalesce multi-item repeat=1 batches into 1 CommandRing v2 push
		 * + 1 trailing IRQ_FENCE when all items fit in the ring.
		 * On multi-core devices (`nd->num_cores > 1`), only coalesce homogeneous
		 * same-graph batches (e.g. `litenpu_context_run_batch_ext`); distinct
		 * graph handles (e.g. `litenpu_run_parallel_group` / `TENSOR_SHARD`)
		 * dispatch per item so the scheduler fans them out across cores. */
		{
			bool can_coalesce = (ioc.num_submits > 1u);
			bool coalesced_done = false;
			u32 batch_prio = subs[0].priority;
			u32 batch_flags = subs[0].flags;
			u32 batch_graph_handle = subs[0].graph_handle;

			for (i = 0u; can_coalesce && i < ioc.num_submits; ++i) {
				if (npu_submit_effective_repeat(&subs[i]) != 1u ||
				    subs[i].priority != batch_prio ||
				    (subs[i].flags & NPU_SUBMIT_FLAG_SINGLE_TILE) != 0u)
					can_coalesce = false;
				if (nd->num_cores > 1u &&
				    subs[i].graph_handle != batch_graph_handle)
					can_coalesce = false;
			}

			if (can_coalesce) {
				litenpu_graph_batch_item_t batch_inline[NPU_BATCH_INLINE_SUBMITS];
				litenpu_graph_batch_item_t *batch_items = batch_inline;
				bool batch_heap = false;
				litenpu_submit_opts_t opts;
				litenpu_fence_t hwf;
				u64 pre_hw[NPU_UAPI_MAX_CORES];
				u64 pre_st[NPU_UAPI_MAX_CORES];
				u64 seq_before;
				bool deferred_point1;
				int brc;

				if (ioc.num_submits > NPU_BATCH_INLINE_SUBMITS) {
					batch_items = kvcalloc(ioc.num_submits,
							       sizeof(*batch_items),
							       GFP_KERNEL);
					if (batch_items)
						batch_heap = true;
				}
				if (batch_items) {
					for (i = 0u; i < ioc.num_submits; ++i) {
						batch_items[i].graph    = &group_graphs[i]->cmd_graph;
						batch_items[i].bindings = &group_bts[i];
					}
					litenpu_submit_opts_init_default(&opts);
					opts.preferred_core = LITENPU_CORE_ANY;
					opts.priority       = (litenpu_sched_prio_t)batch_prio;
					if (batch_flags & NPU_SUBMIT_FLAG_KEEP_BASES)
						opts.flags |= LITENPU_SUBMIT_FLAG_KEEP_BASES;

					npu_queue_configure_sched_sync_caps(nd);
					seq_before = nd->mem_backend.sync_stats.ring_sync_seq;
					deferred_point1 = npu_queue_scheduler_owns_point1_to_dev(nd);
					npu_prepare_core_cycle_baseline(nd, pre_hw, pre_st);

					brc = litenpu_submit_graph_batch(
						nd->ldev, batch_items,
						ioc.num_submits, &opts, &hwf);
					if (batch_heap)
						kvfree(batch_items);

					if (brc == LITENPU_OK) {
						u32 cid = hwf.core_id;

						nd->mem_backend.sync_stats.submit_count += 1ULL;
						if (deferred_point1 &&
						    nd->mem_backend.sync_stats.ring_sync_seq == seq_before &&
						    !npu_queue_core_has_queued_descs(nd, cid)) {
							u32 eligible = 0u;
							u64 total_bytes = 0ULL;
							const struct npu_fence_bo_ref *first =
								npu_find_first_sync_ref(
									group_fe->bo_refs, bo_pos,
									NPU_BIND_READ,
									&eligible, &total_bytes);

							if (first && eligible > 0u) {
								int sync_err = npu_mem_prep_for_device(
									nd, first->bo, first->offset,
									first->len, LITENPU_SYNC_TO_DEV);

								if (!sync_err) {
									nd->mem_backend.sync_stats.whole_cache_flush_to_dev          += 1ULL;
									nd->mem_backend.sync_stats.point1_ring_inputs_to_dev_flushes += 1ULL;
									nd->mem_backend.sync_stats.bo_sync_calls                     += 1ULL;
									nd->mem_backend.sync_stats.bo_sync_to_dev_calls              += 1ULL;
									nd->mem_backend.sync_stats.bo_sync_bytes                     += total_bytes;
								}
							}
						}

						group_fe->hw_fences[0].fence              = hwf;
						group_fe->hw_fences[0].done               = false;
						group_fe->hw_fences[0].status             = 0;
						group_fe->hw_fences[0].end_hw_cycles      = 0ULL;
						group_fe->hw_fences[0].end_stall_cycles   = 0ULL;
						group_fe->hw_fences[0].hw_cycles          = 0ULL;
						group_fe->hw_fences[0].stall_cycles       = 0ULL;
						group_fe->hw_fences[0].start_hw_cycles    =
							(cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES)
								? pre_hw[cid] : 0ULL;
						group_fe->hw_fences[0].start_stall_cycles =
							(cid < nd->num_cores && cid < NPU_UAPI_MAX_CORES)
								? pre_st[cid] : 0ULL;
						group_fe->num_hw_fences = 1u;
						if (nf)
							atomic64_inc(&nf->submitted_jobs);
						for (i = 0u; i < ioc.num_submits; ++i) {
							npu_graph_put(group_graphs[i]);
							group_graphs[i] = NULL;
						}
						coalesced_done = true;
					} else if (brc != LITENPU_ERR_BOUNDS &&
						   brc != LITENPU_ERR_BUSY &&
						   brc != LITENPU_ERR_HW_CAPS_MISMATCH &&
						   brc != LITENPU_ERR_INVALID_ARG &&
						   brc != LITENPU_ERR_POOL_EXHAUSTED) {
						rc = npu_errno_from_litenpu(brc);
						goto err_unwind;
					}
				}
			}

			if (!coalesced_done) {
				u32 bo_cursor = 0u;

				for (i = 0u; i < ioc.num_submits; ++i) {
					struct npu_graph *g = group_graphs[i];
					u32 repeat = npu_submit_effective_repeat(&subs[i]);
					const struct npu_fence_bo_ref *refs_slice =
						(subs[i].num_bindings > 0u) ?
						&group_fe->bo_refs[bo_cursor] : NULL;

					group_graphs[i] = NULL;
					rc = npu_submit_graph_repeat(
						nd, nf, g, &group_bts[i], refs_slice,
						subs[i].num_bindings, &subs[i],
						repeat, &group_fe->hw_fences[hf_pos]);
					npu_graph_put(g);
					if (rc)
						goto err_unwind;
					bo_cursor += subs[i].num_bindings;
					hf_pos += repeat;
					group_fe->num_hw_fences = hf_pos;
				}
			}
		}

		rc = npu_register_fence_entry(nf, group_fe);
		if (rc)
			goto err_unwind;
		group_registered = true;
		ioc.group_fence = group_fe->fence_id;
	} else {
		for (i = 0u; i < ioc.num_submits; ++i) {
			struct npu_graph *g = NULL;
			litenpu_binding_table_t bt;
			struct npu_fence_entry *fe = NULL;
			u32 num_refs = 0u;
			u32 repeat = 1u;

			rc = npu_validate_submit_header(&subs[i]);
			if (rc)
				goto err_unwind;

			fe = npu_fence_entry_alloc(nd);
			if (!fe) {
				rc = -ENOMEM;
				goto err_unwind;
			}
			rc = npu_fence_alloc_bo_refs(fe, subs[i].num_bindings);
			if (rc) {
				npu_fence_put(fe);
				goto err_unwind;
			}

			rc = npu_prepare_one_submit(nf, &subs[i], &g, &bt,
						    fe->bo_refs, &num_refs, &repeat,
						    true);
			if (rc) {
				npu_fence_put(fe);
				goto err_unwind;
			}
			fe->num_bo_refs = num_refs;

			rc = npu_fence_alloc_items(fe, repeat);
			if (rc) {
				npu_graph_put(g);
				npu_fence_put(fe);
				goto err_unwind;
			}

			rc = npu_submit_graph_repeat(nd, nf, g, &bt, fe->bo_refs, num_refs,
						     &subs[i], repeat, fe->hw_fences);
			npu_graph_put(g);
			if (rc) {
				npu_fence_put(fe);
				goto err_unwind;
			}

			sub_fes[i]       = fe;
			total_hw_fences += repeat;
			total_bo_refs   += num_refs;
		}

		if (want_group) {
			u32 hf_pos = 0u;
			u32 bo_pos = 0u;

			group_fe = npu_fence_entry_alloc(nd);
			if (!group_fe) {
				rc = -ENOMEM;
				goto err_unwind;
			}
			/* Group-wide item array can exceed KMALLOC_MAX_SIZE (up to 1024*4096 items). */
			rc = npu_fence_alloc_items(group_fe, total_hw_fences);
			if (rc)
				goto err_unwind;
			rc = npu_fence_alloc_bo_refs(group_fe, total_bo_refs);
			if (rc)
				goto err_unwind;

			for (i = 0u; i < ioc.num_submits; ++i) {
				struct npu_fence_entry *fe = sub_fes[i];
				u32 k;

				for (k = 0u; k < fe->num_hw_fences; ++k)
					group_fe->hw_fences[hf_pos++] = fe->hw_fences[k];
				/* The group fence keeps its own BO references alive until it is waited. */
				for (k = 0u; k < fe->num_bo_refs; ++k) {
					group_fe->bo_refs[bo_pos] = fe->bo_refs[k];
					if (group_fe->bo_refs[bo_pos].bo)
						npu_bo_get(group_fe->bo_refs[bo_pos].bo);
					bo_pos++;
					group_fe->num_bo_refs = bo_pos;
				}
			}
		}

		for (i = 0u; i < ioc.num_submits; ++i) {
			rc = npu_register_fence_entry(nf, sub_fes[i]);
			if (rc)
				goto err_unwind;
			num_sub_registered++;
			fences_out[i] = sub_fes[i]->fence_id;
		}

		if (want_group) {
			rc = npu_register_fence_entry(nf, group_fe);
			if (rc)
				goto err_unwind;
			group_registered = true;
			ioc.group_fence = group_fe->fence_id;
		} else {
			ioc.group_fence = 0u;
		}
	}

	if (fences_out) {
		if (copy_to_user((void __user *)(uintptr_t)ioc.fences_out_ptr,
				 fences_out, (size_t)ioc.num_submits * sizeof(u32))) {
			rc = -EFAULT;
			goto err_unwind;
		}
	}

	if (copy_to_user((void __user *)arg, &ioc, sizeof(ioc))) {
		rc = -EFAULT;
		goto err_unwind;
	}

	rc = 0;
	goto out_free;

err_unwind:
	/*
	 * 1. Make every partially registered fence unreachable so userspace never sees stale ids.
	 * 2. Wait for / consume ALL submitted HW fences (`sub_fes[]`, or the direct group fence in
	 *    the group-only shape).
	 * 3. Only then drop the BO references (done by the final `npu_fence_put()`s in `out_free`).
	 */
	for (i = 0u; i < num_sub_registered; ++i) {
		if (npu_fence_unregister(nf, sub_fes[i]))
			npu_fence_put(sub_fes[i]);
	}
	if (group_registered && group_fe && npu_fence_unregister(nf, group_fe))
		npu_fence_put(group_fe);

	if (group_graphs) {
		for (i = 0u; i < ioc.num_submits; ++i) {
			if (group_graphs[i]) {
				npu_graph_put(group_graphs[i]);
				group_graphs[i] = NULL;
			}
		}
	}

	if (sub_fes) {
		for (i = 0u; i < ioc.num_submits; ++i) {
			if (sub_fes[i])
				npu_fence_drain_hw(nd, sub_fes[i]);
		}
	}
	if (group_only && group_fe)
		npu_fence_drain_hw(nd, group_fe);

out_free:
	if (sub_fes) {
		for (i = 0u; i < ioc.num_submits; ++i)
			npu_fence_put(sub_fes[i]);
	}
	npu_fence_put(group_fe);
	if (group_arrays_heap) {
		kvfree(group_graphs);
		kvfree(group_bts);
	}
	if (want_sub_arrays_heap)
		kvfree(sub_arrays_heap);
	if (subs_heap)
		kvfree(subs);
	return rc;
}

/* Fence Wait (`NPU_IOC_WAIT`) & `poll()` ------------------------------------------------------- */

long npu_ioctl_wait(struct npu_file *nf, unsigned long arg)
{
	struct npu_dev *nd = nf->nd;
	struct npu_ioc_wait ioc;
	struct npu_fence_entry *fe;
	unsigned long deadline;
	unsigned long slice;
	u32 eff_timeout_ms;
	u32 core_mask = 0u;
	u64 hw_cyc = 0ULL;
	u64 stall_cyc = 0ULL;
	int first_err = 0;
	int err = 0;
	long ret;
	bool done;

	if (copy_from_user(&ioc, (void __user *)arg, sizeof(ioc)))
		return -EFAULT;

	/* Takes a waiter reference: `fe` stays valid however many threads wait on this id. */
	fe = npu_fence_lookup_get(nf, ioc.fence_id, &err);
	if (!fe)
		return err;

	eff_timeout_ms = ioc.timeout_ms ? ioc.timeout_ms :
			 litenpu_sched_default_timeout_ms(nd->ldev);
	if (eff_timeout_ms == 0u)
		eff_timeout_ms = 5000u;

	deadline = jiffies + msecs_to_jiffies(eff_timeout_ms);
	slice    = msecs_to_jiffies(10);
	if (slice == 0)
		slice = 1;

	for (;;) {
		int seq = atomic_read(&nd->irq_seq);
		int wseq = atomic_read(&nd->wait_seq);

		if (READ_ONCE(nd->unregistered)) {
			ret = -ENODEV;
			goto out_put;
		}

		/* Polling mutates the shared per-item `done`/cycle state: serialize waiters. */
		mutex_lock(&fe->lock);
		done = npu_poll_fence_entry(nd, fe, &core_mask, &hw_cyc, &stall_cyc, &first_err);
		mutex_unlock(&fe->lock);
		if (done)
			break;

		if (time_after_eq(jiffies, deadline)) {
			ioc.status       = -ETIMEDOUT;
			ioc.core_mask    = core_mask;
			ioc.hw_cycles    = hw_cyc;
			ioc.stall_cycles = stall_cyc;
			ret = copy_to_user((void __user *)arg, &ioc, sizeof(ioc)) ?
			      -EFAULT : -ETIMEDOUT;
			goto out_put;
		}

		{
			unsigned long rem = deadline - jiffies;
			unsigned long wait_j = (rem < slice) ? rem : slice;
			long wrc;
			u32 c;

			if (wait_j == 0)
				wait_j = 1;

			wrc = wait_event_interruptible_timeout(
				nd->irq_wq,
				atomic_read(&nd->irq_seq) != seq ||
				atomic_read(&nd->wait_seq) != wseq ||
				READ_ONCE(nd->unregistered),
				wait_j);
			if (wrc < 0) {
				ret = -ERESTARTSYS;
				goto out_put;
			}

			for (c = 0u; c < nd->num_cores; ++c) {
				if ((core_mask & (1u << c)) != 0u)
					npu_check_progress_watchdog(nd, c);
			}
		}
	}

	/* CPU cache sync exactly once, before *any* waiter reports completion. */
	mutex_lock(&fe->lock);
	if (!fe->cpu_synced && first_err == 0) {
		nd->mem_backend.sync_stats.wait_count += 1ULL;
		fe->cpu_sync_err = npu_finish_fence_cpu_sync(nd, fe);
		fe->cpu_synced   = true;
	}
	if (first_err == 0)
		first_err = fe->cpu_sync_err;
	mutex_unlock(&fe->lock);

	/* Exactly one waiter wins the unregister and drops the registration reference. */
	if (npu_fence_unregister(nf, fe)) {
		npu_fence_put(fe);
		npu_wake_waiters(nd);
	}

	ioc.status       = first_err;
	ioc.core_mask    = core_mask;
	ioc.hw_cycles    = hw_cyc;
	ioc.stall_cycles = stall_cyc;

	ret = copy_to_user((void __user *)arg, &ioc, sizeof(ioc)) ? -EFAULT : first_err;

out_put:
	npu_fence_put(fe);
	return ret;
}

__poll_t npu_queue_poll(struct file *filp, struct poll_table_struct *wait)
{
	struct npu_file *nf = filp->private_data;
	struct npu_dev *nd = nf->nd;
	struct npu_fence_entry *fe;
	litenpu_fence_t snap[32];
	u32 count = 0u;
	u32 i;
	__poll_t mask = 0;

	poll_wait(filp, &nd->irq_wq, wait);

	/* Snapshot fences under `obj_lock` before calling `litenpu_poll` to avoid lock nesting. */
	mutex_lock(&nd->obj_lock);
	list_for_each_entry(fe, &nf->fence_list, file_node) {
		for (i = 0u; i < fe->num_hw_fences; ++i) {
			if (fe->hw_fences[i].done) {
				mask = EPOLLIN | EPOLLRDNORM;
				break;
			}
			if (count < ARRAY_SIZE(snap))
				snap[count++] = fe->hw_fences[i].fence;
		}
		if (mask)
			break;
	}
	mutex_unlock(&nd->obj_lock);

	if (mask)
		return mask;

	for (i = 0u; i < count; ++i) {
		if (litenpu_poll(nd->ldev, snap[i]) != LITENPU_POLL_PENDING)
			return EPOLLIN | EPOLLRDNORM;
	}

	return 0;
}

/* Selective Per-Core Cleanup on `release()` / `kill -9` ---------------------------------------- */

void npu_queue_release_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;
	litenpu_device_t *ldev = nd->ldev;
	struct npu_fence_entry *fe;
	u32 dirty_core_mask = 0u;
	u32 touched_core_mask = 0u;
	u32 num_cores = 0u;
	u32 c;
	bool live;
	int idx = 0;

	/* After unbind the HW scheduler is gone: skip straight to freeing the bookkeeping. */
	live = (npu_dev_enter(nd, &idx) == 0);
	ldev = live ? nd->ldev : NULL;

	/* Note: `nf->closing` is already true, so no concurrent thread can mutate `nf->fence_list`. */
	if (ldev) {
		num_cores = litenpu_get_num_cores(ldev);
		if (num_cores > LITENPU_MAX_CORES)
			num_cores = LITENPU_MAX_CORES;
		/*
		 * Refresh completion first: a job that already finished still has a PENDING slot until
		 * somebody polls it, and treating it as in-flight would reset the core (killing other
		 * clients' jobs). `litenpu_poll()` retires finished slots; it takes the device lock itself.
		 */
		list_for_each_entry(fe, &nf->fence_list, file_node) {
			u32 i;

			for (i = 0u; i < fe->num_hw_fences; ++i) {
				struct npu_hw_fence_item *item = &fe->hw_fences[i];
				u32 cid = item->fence.core_id;

				if (item->done || cid >= num_cores)
					continue;
				touched_core_mask |= (1u << cid);
				/* Sample before poll may retire/restart the HW activation. */
				npu_sample_core_cycles(nd, cid, NULL, NULL);
				if (litenpu_poll(ldev, item->fence) != LITENPU_POLL_PENDING) {
					item->done = true;
					npu_queue_ring_reuse_note_fence_retired(
						nd, cid, item->fence.job_id);
				}
			}
		}

		if (litenpu_sched_release_begin(ldev) == LITENPU_OK) {
			list_for_each_entry(fe, &nf->fence_list, file_node) {
				u32 i;

				for (i = 0u; i < fe->num_hw_fences; ++i) {
					struct npu_hw_fence_item *item = &fe->hw_fences[i];

					if (item->done ||
					    item->fence.core_id >= num_cores)
						continue;
					litenpu_sched_release_fence_locked(
						ldev, &item->fence, &dirty_core_mask);
				}
			}

			litenpu_sched_release_finish(ldev, dirty_core_mask);
		}

		/*
		 * Advance/discard the closing file's cycle delta only on cores it touched so
		 * untouched cores keep attributing other clients' in-flight cycles.
		 */
		touched_core_mask |= dirty_core_mask;
		for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
			u64 cur_hw = 0ULL;

			if ((touched_core_mask & (1u << c)) == 0u)
				continue;
			npu_sample_core_cycles(nd, c, &cur_hw, NULL);
			npu_queue_sync_telemetry(nd, c, cur_hw, false);
		}

		if (dirty_core_mask != 0u) {
			for (c = 0u; c < num_cores && c < LITENPU_MAX_CORES; ++c) {
				if ((dirty_core_mask & (1u << c)) != 0u)
					npu_queue_ring_reuse_note_core_reset(nd, c);
			}
			npu_wake_waiters(nd);
		}
	}
	if (live)
		npu_dev_exit(nd, idx);

	for (;;) {
		mutex_lock(&nd->obj_lock);
		fe = list_first_entry_or_null(&nf->fence_list, struct npu_fence_entry, file_node);
		if (!fe) {
			mutex_unlock(&nd->obj_lock);
			break;
		}
		list_del_init(&fe->file_node);
		idr_remove(&nd->fence_idr, fe->fence_id);
		mutex_unlock(&nd->obj_lock);

		/* Drop the registration reference (no waiter can exist: the file is being released). */
		npu_fence_put(fe);
	}
}
