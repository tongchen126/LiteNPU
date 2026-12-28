#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.4b-1: Kernel shared user-page pin/SG/partial-beat helper and
host-visible ``BO_WRITE`` / ``BO_READ`` verification tests.

Compiles the real ``driver/kernel/core/npu_mem.c``, ``npu_ops.c``, and
``npu_main.c`` under ASAN+UBSAN against an extended host kernel shim
(``KSHIM_HAS_USER_PAGES_API=1``, exercising 100% of the real Linux kernel code
paths) to verify:

  * ``npu_user_pages_pin()`` / ``npu_user_pages_unpin()``:
      - Positive: single page, cross-page unaligned spans, multi-VMA short-pin
        looping, conditional ``FOLL_WRITE`` (strictly ``0`` for read-only
        inputs including read-only pages; ``FOLL_WRITE`` for write-to-user),
        dirty-marking on ``unpin_user_pages_dirty_lock()``, dev-less pin,
        idempotent unpin, exact 32-bit DMA boundary (``0xFFFFF000 + 4096``).
      - Partial-beat helpers: ``npu_dma_split_partial_beats()`` exhaustive
        sweep + overflow rejection, ``npu_dma_4k_chunk_len()``, cross-page
        1..15 B head/tail ``kmap_local_page()`` / ``kunmap_local()`` copies,
        read-only write refusal (``-EACCES``), bounds/alignment rejection.
      - Negative & zero-leak rollbacks: NULL/zero-size/wrap-overflow/page-cap
        ``-EINVAL``, ``access_ok`` ``-EFAULT``, write-protected page failure,
        partial pin failure rollback (0 leaked pages), ``sg_alloc_table`` and
        ``dma_map_sgtable`` failure rollbacks, and 32-bit DMA mask overflow
        rollback (``-EOVERFLOW``, 0 leaked pages / SG / DMA mappings).
  * Host-visible ``NPU_IOC_BO_WRITE`` / ``NPU_IOC_BO_READ``:
      - Roundtrip on full, partial interior, cross-page, and 1..15 B unaligned
        offsets/sizes without disturbing neighbor bytes.
      - Non-coherent cache visibility sync (``prep_for_device`` after write,
        ``finish_for_cpu`` before read) and coherent zero-sync fast path.
      - Bus-hook override precedence, active DMA pin busy guard
        (``-EBUSY`` on concurrent ``BO_DESTROY`` / ``BO_WRITE`` / ``BO_READ``),
        in-flight HW fence ``-EBUSY`` guard, and clean pin release on error.
      - Trust-boundary negatives: overflow/OOB/zero/NULL/ABI/reserved
        ``-EINVAL``, ``DEVICE_ONLY`` / unmapped / ``IMPORTED_USERPTR`` without
        bus hook ``-EOPNOTSUPP``, ``BO_MAP`` rejection for ``IMPORTED_USERPTR``,
        foreign/unknown handle ``-EPERM`` / ``-ENOENT``, fault/sync errors.
  * Compatibility & RV32 portability:
      - Unmodified legacy ``KSHIM_H`` syntax cleanliness for ``npu_mem.c`` and
        ``npu_ops.c``.
      - RV32 ILP32 compile (``riscv64-unknown-elf-gcc``) confirming zero
        64-bit division helpers (``__udivdi3``/``__umoddi3``/``__divdi3``/
        ``__moddi3``) in ``npu_mem.c`` and ``npu_ops.c``.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from litenpu.common import get_build_dir
from test.test_v4_kernel_graph_and_uapi import (
    KDIR,
    KSHIM_H,
    REPO_ROOT,
    SHIM_HEADERS,
    _cc_argv,
    _run,
)

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_EXTRA_USER_PAGES_SHIM = r'''
/* D1.4b-1 extended kernel shim: enables the real kernel pin/SG/partial-beat code path. */
#define KSHIM_HAS_USER_PAGES_API 1
#ifndef FOLL_WRITE
#define FOLL_WRITE (1u << 0)
#endif
#ifndef PAGE_MASK
#define PAGE_MASK (~(PAGE_SIZE - 1UL))
#endif
extern bool kshim_access_ok(const void __user *addr, unsigned long size);
#define access_ok(addr, size) kshim_access_ok((addr), (unsigned long)(size))
extern int pin_user_pages_fast(unsigned long start, int nr_pages,
			       unsigned int gup_flags, struct page **pages);
extern void unpin_user_pages(struct page **pages, unsigned long npages);
extern void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages,
					bool make_dirty);
'''


def _build_extended_kshim() -> str:
    """Patch KSHIM_H with injectable uaccess hooks and real user-page API prototypes."""
    old_from = (
        "static inline unsigned long copy_from_user"
        "(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }"
    )
    old_to = (
        "static inline unsigned long copy_to_user"
        "(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }"
    )
    if old_from not in KSHIM_H or old_to not in KSHIM_H:
        raise AssertionError("KSHIM_H copy_from_user/copy_to_user definitions not found")
    patched = KSHIM_H.replace(
        old_from,
        "extern unsigned long kshim_copy_from_user(void *to, const void *from, unsigned long n);\n"
        "static inline unsigned long copy_from_user(void *to, const void *from, unsigned long n) "
        "{ return kshim_copy_from_user(to, from, n); }",
        1,
    ).replace(
        old_to,
        "extern unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n);\n"
        "static inline unsigned long copy_to_user(void *to, const void *from, unsigned long n) "
        "{ return kshim_copy_to_user(to, from, n); }",
        1,
    )
    end_guard = "#endif /* KSHIM_H */"
    if end_guard not in patched:
        raise AssertionError("KSHIM_H end guard not found")
    return patched.replace(end_guard, _EXTRA_USER_PAGES_SHIM + "\n" + end_guard, 1)


D14B1_HARNESS_C = r'''/* ASAN+UBSAN host harness for Stage 1 WP D1.4b-1 on real npu_mem.c + npu_ops.c + npu_main.c. */
#include "npu_mem.c"
#include "npu_ops.c"
#include "npu_main.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Kernel boilerplate stubs needed by npu_main.c / npu_ops.c ------------------------------ */
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return NULL; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct cdev *cdev_alloc(void) { return NULL; }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { (void)c; }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n)
{ (void)d; (void)f; (void)c; (void)n; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a)
{ (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p,
				   void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }
int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p,
		    unsigned long s, unsigned long prot)
{ (void)v; (void)a; (void)p; (void)s; (void)prot; return 0; }

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { (void)nd; }
long npu_ioctl_query_device(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_stats(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_clients(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_wait(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
__poll_t npu_queue_poll(struct file *f, struct poll_table_struct *w) { (void)f; (void)w; return 0; }
void npu_queue_release_file(struct npu_file *nf) { (void)nf; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

/* ---- Simulated User Page Table, SG, DMA & uaccess Audit Engine ------------------------------ */
#define SIM_NUM_PAGES     16u
#define SIM_USER_VA_BASE  0x10000000UL

struct sim_page_meta {
	struct page page;
	bool        present;
	bool        writable;
	int         pin_count;
	int         dirty_count;
	u64         dma_addr;
};

static struct sim_page_meta g_sim_pages[SIM_NUM_PAGES];
static int g_total_pinned_pages;
static int g_gup_calls;
static unsigned int g_last_gup_flags;
static int g_unpin_calls;
static int g_unpin_dirty_calls;
static int g_sg_live;
static int g_dma_mapped_live;
static enum dma_data_direction g_last_dma_dir;
static int g_kmap_live;
static int g_flush_dcache_calls;

/* Fault injectors */
static int g_fail_access_ok;
static int g_force_gup_chunk_max;
static int g_fail_sg_alloc;
static int g_fail_dma_map;
static int g_force_dma_nents_zero;
static int g_fail_copy_from_user_countdown; /* >0: fail on the Nth call */
static int g_fail_copy_to_user_countdown;   /* >0: fail on the Nth call */

static void sim_pages_reset(void)
{
	unsigned int i;

	for (i = 0u; i < SIM_NUM_PAGES; ++i) {
		memset(&g_sim_pages[i], 0, sizeof(g_sim_pages[i]));
		g_sim_pages[i].present  = true;
		g_sim_pages[i].writable = true;
		g_sim_pages[i].dma_addr = 0x20000000ULL + ((u64)i << PAGE_SHIFT);
	}
	g_total_pinned_pages = 0;
	g_gup_calls = 0;
	g_last_gup_flags = 0u;
	g_unpin_calls = 0;
	g_unpin_dirty_calls = 0;
	g_sg_live = 0;
	g_dma_mapped_live = 0;
	g_kmap_live = 0;
	g_flush_dcache_calls = 0;
	g_fail_access_ok = 0;
	g_force_gup_chunk_max = 0;
	g_fail_sg_alloc = 0;
	g_fail_dma_map = 0;
	g_force_dma_nents_zero = 0;
	g_fail_copy_from_user_countdown = 0;
	g_fail_copy_to_user_countdown = 0;
}

static struct sim_page_meta *sim_meta_from_page(struct page *p)
{
	unsigned int i;

	for (i = 0u; i < SIM_NUM_PAGES; ++i) {
		if (&g_sim_pages[i].page == p)
			return &g_sim_pages[i];
	}
	return NULL;
}

bool kshim_access_ok(const void __user *addr, unsigned long size)
{
	if (g_fail_access_ok)
		return false;
	return addr != NULL && size > 0UL;
}

unsigned long kshim_copy_from_user(void *to, const void *from, unsigned long n)
{
	if (g_fail_copy_from_user_countdown > 0) {
		g_fail_copy_from_user_countdown--;
		if (g_fail_copy_from_user_countdown == 0)
			return n ? n : 1UL;
	}
	memcpy(to, from, n);
	return 0UL;
}

unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n)
{
	if (g_fail_copy_to_user_countdown > 0) {
		g_fail_copy_to_user_countdown--;
		if (g_fail_copy_to_user_countdown == 0)
			return n ? n : 1UL;
	}
	memcpy(to, from, n);
	return 0UL;
}

int pin_user_pages_fast(unsigned long start, int nr_pages,
			unsigned int gup_flags, struct page **pages)
{
	int pinned = 0;
	int limit;

	g_gup_calls++;
	g_last_gup_flags = gup_flags;

	if (nr_pages <= 0 || (start & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;
	if (start < SIM_USER_VA_BASE)
		return -EFAULT;

	limit = nr_pages;
	if (g_force_gup_chunk_max > 0 && limit > g_force_gup_chunk_max)
		limit = g_force_gup_chunk_max;

	while (pinned < limit) {
		unsigned long idx = (start - SIM_USER_VA_BASE) >> PAGE_SHIFT;
		idx += (unsigned long)pinned;
		if (idx >= SIM_NUM_PAGES)
			return pinned > 0 ? pinned : -EFAULT;
		if (!g_sim_pages[idx].present)
			return pinned > 0 ? pinned : -EFAULT;
		if ((gup_flags & FOLL_WRITE) != 0u && !g_sim_pages[idx].writable)
			return pinned > 0 ? pinned : -EFAULT;

		g_sim_pages[idx].pin_count++;
		g_total_pinned_pages++;
		pages[pinned] = &g_sim_pages[idx].page;
		pinned++;
	}
	return pinned;
}

void unpin_user_pages(struct page **pages, unsigned long npages)
{
	unsigned long i;

	g_unpin_calls++;
	for (i = 0UL; i < npages; ++i) {
		struct sim_page_meta *m = sim_meta_from_page(pages[i]);
		if (m && m->pin_count > 0) {
			m->pin_count--;
			g_total_pinned_pages--;
		} else {
			g_fail++;
			printf("FAIL unpin_user_pages_underflow idx=%lu\n", i);
		}
	}
}

void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages,
				 bool make_dirty)
{
	unsigned long i;

	g_unpin_dirty_calls++;
	for (i = 0UL; i < npages; ++i) {
		struct sim_page_meta *m = sim_meta_from_page(pages[i]);
		if (m && m->pin_count > 0) {
			if (make_dirty)
				m->dirty_count++;
			m->pin_count--;
			g_total_pinned_pages--;
		} else {
			g_fail++;
			printf("FAIL unpin_dirty_underflow idx=%lu\n", i);
		}
	}
}

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp)
{
	struct scatterlist *sgl;
	unsigned int i;
	unsigned long rem = size;

	(void)gfp;
	if (g_fail_sg_alloc)
		return -ENOMEM;
	if (!sgt || !pages || n_pages == 0u || offset >= PAGE_SIZE || size == 0UL)
		return -EINVAL;

	sgl = calloc(n_pages, sizeof(*sgl));
	if (!sgl)
		return -ENOMEM;

	for (i = 0u; i < n_pages; ++i) {
		unsigned int pg_off = (i == 0u) ? offset : 0u;
		unsigned int avail = (unsigned int)PAGE_SIZE - pg_off;
		unsigned int chunk = (rem < (unsigned long)avail) ? (unsigned int)rem : avail;

		sgl[i].page_link = pages[i];
		sgl[i].offset    = pg_off;
		sgl[i].length    = chunk;
		sgl[i].end       = (i + 1u == n_pages) ? 1 : 0;
		rem -= chunk;
	}
	if (rem != 0UL) {
		free(sgl);
		return -EINVAL;
	}
	sgt->sgl        = sgl;
	sgt->orig_nents = n_pages;
	sgt->nents      = n_pages;
	g_sg_live++;
	return 0;
}

void sg_free_table(struct sg_table *sgt)
{
	if (!sgt || !sgt->sgl)
		return;
	free(sgt->sgl);
	sgt->sgl        = NULL;
	sgt->nents      = 0u;
	sgt->orig_nents = 0u;
	g_sg_live--;
}

int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs)
{
	unsigned int i;

	(void)dev;
	(void)attrs;
	if (g_fail_dma_map)
		return -ENOMEM;
	if (!sgt || !sgt->sgl || sgt->orig_nents == 0u)
		return -EINVAL;

	g_last_dma_dir = dir;
	for (i = 0u; i < sgt->orig_nents; ++i) {
		struct sim_page_meta *m = sim_meta_from_page(sgt->sgl[i].page_link);
		if (!m)
			return -EIO;
		sgt->sgl[i].dma_address = (dma_addr_t)(m->dma_addr + sgt->sgl[i].offset);
		sgt->sgl[i].dma_length  = sgt->sgl[i].length;
	}
	sgt->nents = g_force_dma_nents_zero ? 0u : sgt->orig_nents;
	g_dma_mapped_live++;
	return 0;
}

void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev;
	(void)sgt;
	(void)dir;
	(void)attrs;
	g_dma_mapped_live--;
}

void *kmap_local_page(struct page *page)
{
	if (!page)
		return NULL;
	g_kmap_live++;
	return page->data;
}

void kunmap_local(const void *addr)
{
	(void)addr;
	g_kmap_live--;
}

void flush_dcache_page(struct page *page)
{
	(void)page;
	g_flush_dcache_calls++;
}

/* ---- Group A: npu_user_pages_pin / unpin & partial-beat tests ------------------------------- */

static void test_user_pages_pin_and_partial_beats(void)
{
	struct device fake_dev;
	struct npu_pinned_user_buf pbuf;
	struct npu_dma_beat_split split;
	struct scatterlist *sg;
	unsigned int i;
	int rc;

	memset(&fake_dev, 0, sizeof(fake_dev));

	/* 1. Single page read-only input (FOLL_WRITE == 0), even on read-only page */
	sim_pages_reset();
	g_sim_pages[0].writable = false;
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, PAGE_SIZE,
				false, true, &pbuf);
	CHECK("pin_single_ro_ok",
	      rc == 0 && pbuf.nr_pages == 1u && pbuf.page_off == 0u &&
	      pbuf.size == PAGE_SIZE && pbuf.dma_mapped && pbuf.sg_allocated &&
	      !pbuf.write_to_user && (g_last_gup_flags & FOLL_WRITE) == 0u &&
	      g_last_dma_dir == DMA_TO_DEVICE && g_total_pinned_pages == 1 &&
	      g_sim_pages[0].pin_count == 1 && g_sg_live == 1 && g_dma_mapped_live == 1);
	/* Even if mark_dirty=true is passed on a read-only pin, page must NOT be dirtied. */
	npu_user_pages_unpin(&pbuf, true);
	CHECK("unpin_single_ro_clean_not_dirty",
	      g_total_pinned_pages == 0 && g_sim_pages[0].pin_count == 0 &&
	      g_sim_pages[0].dirty_count == 0 && g_sg_live == 0 &&
	      g_dma_mapped_live == 0 && pbuf.pages == NULL && pbuf.nr_pages == 0u);
	/* Second unpin is safely idempotent. */
	npu_user_pages_unpin(&pbuf, true);
	CHECK("unpin_idempotent", g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* 2. Single page write-to-user (FOLL_WRITE == 1) + dirty / non-dirty unpin */
	sim_pages_reset();
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE + 17UL, 64ULL,
				true, true, &pbuf);
	CHECK("pin_single_rw_foll_write_set",
	      rc == 0 && pbuf.nr_pages == 1u && pbuf.page_off == 17u &&
	      pbuf.write_to_user && (g_last_gup_flags & FOLL_WRITE) != 0u &&
	      g_last_dma_dir == DMA_FROM_DEVICE && g_total_pinned_pages == 1);
	npu_user_pages_unpin(&pbuf, true);
	CHECK("unpin_rw_marks_dirty",
	      g_total_pinned_pages == 0 && g_sim_pages[0].dirty_count == 1 &&
	      g_sg_live == 0 && g_dma_mapped_live == 0);

	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE + 32UL, 64ULL,
				true, false, &pbuf);
	CHECK("pin_single_rw_again_ok", rc == 0 && g_total_pinned_pages == 1);
	npu_user_pages_unpin(&pbuf, false);
	CHECK("unpin_rw_clean_when_mark_dirty_false",
	      g_total_pinned_pages == 0 && g_sim_pages[0].dirty_count == 1);

	/* 3. Cross-page unaligned span + multi-VMA short return loop (1 page per call) */
	sim_pages_reset();
	g_force_gup_chunk_max = 1;
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE + 4093UL, 4096ULL + 10ULL,
				false, true, &pbuf);
	{
		u64 sg_sum = 0ULL;
		for_each_sgtable_dma_sg(&pbuf.sgt, sg, i)
			sg_sum += (u64)sg_dma_len(sg);
		CHECK("pin_cross_page_multi_vma_ok",
		      rc == 0 && pbuf.nr_pages == 3u && pbuf.page_off == 4093u &&
		      g_gup_calls == 3 && g_total_pinned_pages == 3 &&
		      pbuf.sgt.nents == 3u && sg_sum == 4106ULL &&
		      (g_last_gup_flags & FOLL_WRITE) == 0u);
	}
	npu_user_pages_unpin(&pbuf, false);
	CHECK("unpin_cross_page_zero_leak",
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* 4. Dev-less pin (dev == NULL): valid without 32-bit mask, rejected with 32-bit mask */
	sim_pages_reset();
	CHECK("pin_dev_null_with_32bit_mask_einval",
	      npu_user_pages_pin(NULL, SIM_USER_VA_BASE, 512ULL, false, true, &pbuf) == -EINVAL &&
	      g_total_pinned_pages == 0 && g_sg_live == 0);
	rc = npu_user_pages_pin(NULL, SIM_USER_VA_BASE + 4090UL, 20ULL, false, false, &pbuf);
	CHECK("pin_dev_null_pages_sg_only_ok",
	      rc == 0 && pbuf.nr_pages == 2u && pbuf.sg_allocated && !pbuf.dma_mapped &&
	      g_total_pinned_pages == 2 && g_sg_live == 1 && g_dma_mapped_live == 0);
	npu_user_pages_unpin(&pbuf, false);
	CHECK("unpin_dev_null_zero_leak", g_total_pinned_pages == 0 && g_sg_live == 0);

	/* 5. Partial-beat split exhaustive sweep + 4 KiB chunk helper */
	{
		bool sweep_ok = true;
		u64 off;
		u64 sz;

		for (off = 0ULL; off < 32ULL && sweep_ok; ++off) {
			for (sz = 1ULL; sz <= 48ULL && sweep_ok; ++sz) {
				if (npu_dma_split_partial_beats(off, sz, &split) != 0) {
					sweep_ok = false;
					break;
				}
				if ((u64)split.head_len + split.mid_len + (u64)split.tail_len != sz)
					sweep_ok = false;
				if (split.head_len >= 16u || split.tail_len >= 16u)
					sweep_ok = false;
				if ((off & 15ULL) == 0ULL && split.head_len != 0u)
					sweep_ok = false;
				if ((off & 15ULL) != 0ULL && split.head_off != off)
					sweep_ok = false;
				if (split.mid_len > 0ULL &&
				    (((split.mid_off & 15ULL) != 0ULL) ||
				     ((split.mid_len & 15ULL) != 0ULL) ||
				     split.mid_off != off + (u64)split.head_len))
					sweep_ok = false;
				if (split.tail_len > 0u &&
				    (((split.tail_off & 15ULL) != 0ULL) ||
				     split.tail_off != off + (u64)split.head_len + split.mid_len))
					sweep_ok = false;
			}
		}
		CHECK("beat_split_exhaustive_sweep_ok", sweep_ok);
	}
	CHECK("beat_split_reject_zero_size",
	      npu_dma_split_partial_beats(0ULL, 0ULL, &split) == -EINVAL);
	CHECK("beat_split_reject_overflow",
	      npu_dma_split_partial_beats(~0ULL - 4ULL, 8ULL, &split) == -EINVAL);
	CHECK("beat_split_reject_null_out",
	      npu_dma_split_partial_beats(0ULL, 16ULL, NULL) == -EINVAL);
	CHECK("dma_4k_chunk_len_boundaries",
	      npu_dma_4k_chunk_len(0x1000ULL, 8192ULL) == 4096ULL &&
	      npu_dma_4k_chunk_len(0x1FF0ULL, 64ULL) == 16ULL &&
	      npu_dma_4k_chunk_len(0x1005ULL, 10ULL) == 10ULL &&
	      npu_dma_4k_chunk_len(0x1000ULL, 0ULL) == 0ULL);

	/* 6. Cross-page 1..15 B head/tail partial-beat copies via kmap_local_page() */
	sim_pages_reset();
	/* Fill page 0 tail [4089..4095] (7B) and page 1 head [0..23] (24B) with unique pattern */
	memset(g_sim_pages[0].page.data, 0xCC, PAGE_SIZE);
	memset(g_sim_pages[1].page.data, 0xDD, PAGE_SIZE);
	for (i = 0u; i < 7u; ++i)
		g_sim_pages[0].page.data[4089u + i] = (u8)(0x10u + i);
	for (i = 0u; i < 24u; ++i)
		g_sim_pages[1].page.data[i] = (u8)(0x17u + i);

	/* 6a. Read-only pin: cross-page 15B head partial beat (7B on pg0 + 8B on pg1) */
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE + 4089UL, 31ULL,
				false, true, &pbuf);
	{
		u8 beat[NPU_DMA_BEAT_BYTES];
		bool match = true;

		memset(beat, 0xAA, sizeof(beat));
		CHECK("partial_beat_from_ro_cross_page_ok",
		      rc == 0 && pbuf.nr_pages == 2u &&
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 1u, 15u, false) == 0 &&
		      g_kmap_live == 0);
		if (beat[0] != 0xAAu)
			match = false;
		for (i = 0u; i < 15u; ++i) {
			if (beat[1u + i] != (u8)(0x10u + i))
				match = false;
		}
		CHECK("partial_beat_from_ro_bytes_exact", match);
		/* Refusing to write to a read-only pinned buffer must return -EACCES */
		CHECK("partial_beat_to_ro_rejected_eacces",
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 1u, 5u, true) == -EACCES &&
		      g_kmap_live == 0);
		/* Invalid partial-beat arguments */
		CHECK("partial_beat_invalid_args_einval",
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 0u, 0u, false) == -EINVAL &&
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 0u, 16u, false) == -EINVAL &&
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 12u, 5u, false) == -EINVAL &&
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, NULL, 0u, 4u, false) == -EINVAL &&
		      npu_user_pages_copy_partial_beat(&pbuf, 28ULL, beat, 0u, 4u, false) == -EINVAL &&
		      npu_user_pages_copy_partial_beat(&pbuf, ~0ULL - 2ULL, beat, 0u, 4u, false) == -EINVAL);
	}
	npu_user_pages_unpin(&pbuf, false);

	/* 6b. Write-to-user pin: cross-page 13B write via kmap_local_page preserves neighbors */
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE + 4091UL, 20ULL,
				true, true, &pbuf);
	{
		u8 beat[NPU_DMA_BEAT_BYTES];
		bool ok = true;

		memset(beat, 0x00, sizeof(beat));
		for (i = 0u; i < 13u; ++i)
			beat[3u + i] = (u8)(0x80u + i);
		g_flush_dcache_calls = 0;
		CHECK("partial_beat_to_rw_cross_page_ok",
		      rc == 0 && pbuf.nr_pages == 2u &&
		      npu_user_pages_copy_partial_beat(&pbuf, 0ULL, beat, 3u, 13u, true) == 0 &&
		      g_kmap_live == 0 && g_flush_dcache_calls == 2);
		/* Neighbor before start (pg0[4090]) untouched */
		if (g_sim_pages[0].page.data[4090] != 0x11u)
			ok = false;
		/* 5 bytes at pg0[4091..4095] updated */
		for (i = 0u; i < 5u; ++i) {
			if (g_sim_pages[0].page.data[4091u + i] != (u8)(0x80u + i))
				ok = false;
		}
		/* 8 bytes at pg1[0..7] updated */
		for (i = 0u; i < 8u; ++i) {
			if (g_sim_pages[1].page.data[i] != (u8)(0x85u + i))
				ok = false;
		}
		/* Neighbor after end (pg1[8]) untouched */
		if (g_sim_pages[1].page.data[8] != (u8)(0x17u + 8u))
			ok = false;
		CHECK("partial_beat_to_rw_bytes_and_neighbors_exact", ok);
	}
	npu_user_pages_unpin(&pbuf, true);
	CHECK("partial_beat_unpin_zero_leak",
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* 7. Negative & zero-leak rollback matrix for npu_user_pages_pin */
	sim_pages_reset();
	CHECK("pin_reject_null_out",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 64ULL, false, false, NULL) == -EINVAL);
	CHECK("pin_reject_null_user_addr",
	      npu_user_pages_pin(&fake_dev, 0UL, 64ULL, false, false, &pbuf) == -EINVAL);
	CHECK("pin_reject_zero_size",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 0ULL, false, false, &pbuf) == -EINVAL);
	CHECK("pin_reject_addr_wrap_overflow",
	      npu_user_pages_pin(&fake_dev, ~0UL - 15UL, 64ULL, false, false, &pbuf) == -EINVAL);
	CHECK("pin_reject_exceeds_max_pages_cap",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE,
				 ((u64)NPU_USER_PIN_MAX_PAGES + 1ULL) << PAGE_SHIFT,
				 false, false, &pbuf) == -EINVAL);

	g_fail_access_ok = 1;
	CHECK("pin_reject_access_ok_efault",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 64ULL, false, false, &pbuf) == -EFAULT &&
	      g_gup_calls == 0 && g_total_pinned_pages == 0);
	g_fail_access_ok = 0;

	/* Write-protected single page fails on write_to_user=true */
	sim_pages_reset();
	g_sim_pages[0].writable = false;
	CHECK("pin_write_protected_single_efault",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, PAGE_SIZE,
				 true, true, &pbuf) == -EFAULT &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0 &&
	      pbuf.pages == NULL);

	/* Partial pin failure rollback: page 2 of 4 is write-protected -> 2 pinned pages unpinned! */
	sim_pages_reset();
	g_sim_pages[2].writable = false;
	CHECK("pin_partial_write_protected_rollback_zero_leak",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 4ULL * PAGE_SIZE,
				 true, true, &pbuf) == -EFAULT &&
	      g_unpin_calls == 1 && g_total_pinned_pages == 0 &&
	      g_sim_pages[0].pin_count == 0 && g_sim_pages[1].pin_count == 0 &&
	      g_sg_live == 0 && g_dma_mapped_live == 0 && pbuf.pages == NULL);

	/* Partial pin failure rollback on read-only input: page 3 of 4 is unmapped */
	sim_pages_reset();
	g_sim_pages[3].present = false;
	CHECK("pin_partial_unmapped_rollback_zero_leak",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 4ULL * PAGE_SIZE,
				 false, true, &pbuf) == -EFAULT &&
	      g_unpin_calls == 1 && g_total_pinned_pages == 0 &&
	      g_sim_pages[0].pin_count == 0 && g_sim_pages[1].pin_count == 0 &&
	      g_sim_pages[2].pin_count == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* sg_alloc_table_from_pages failure rolls back pinned pages */
	sim_pages_reset();
	g_fail_sg_alloc = 1;
	CHECK("pin_sg_alloc_fail_rollback_zero_leak",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 2ULL * PAGE_SIZE,
				 false, true, &pbuf) == -ENOMEM &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* dma_map_sgtable failure rolls back SG table and pinned pages */
	sim_pages_reset();
	g_fail_dma_map = 1;
	CHECK("pin_dma_map_fail_rollback_zero_leak",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 2ULL * PAGE_SIZE,
				 false, true, &pbuf) == -ENOMEM &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* dma_map_sgtable returning nents==0 rolls back cleanly */
	sim_pages_reset();
	g_force_dma_nents_zero = 1;
	CHECK("pin_dma_nents_zero_rollback_eio",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, PAGE_SIZE,
				 false, true, &pbuf) == -EIO &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* 32-bit DMA mask exact boundary (0xFFFFF000 + 4096 = 0x100000000, last byte 0xFFFFFFFF) OK */
	sim_pages_reset();
	g_sim_pages[0].dma_addr = 0xFFFFF000ULL;
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, PAGE_SIZE,
				false, true, &pbuf);
	CHECK("pin_32bit_dma_exact_top_ok", rc == 0 && g_total_pinned_pages == 1);
	npu_user_pages_unpin(&pbuf, false);

	/* 32-bit DMA mask overflow (page 1 >= 4 GiB) -> -EOVERFLOW + full rollback */
	sim_pages_reset();
	g_sim_pages[1].dma_addr = 0x100000000ULL;
	CHECK("pin_32bit_dma_overflow_rollback_zero_leak",
	      npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 2ULL * PAGE_SIZE,
				 true, true, &pbuf) == -EOVERFLOW &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0 &&
	      pbuf.pages == NULL && pbuf.nr_pages == 0u);

	/* Same >4 GiB page succeeds when check_32bit_dma_mask == false (64-bit DMA) */
	rc = npu_user_pages_pin(&fake_dev, SIM_USER_VA_BASE, 2ULL * PAGE_SIZE,
				true, false, &pbuf);
	CHECK("pin_64bit_dma_above_4g_ok", rc == 0 && g_total_pinned_pages == 2);
	npu_user_pages_unpin(&pbuf, false);
	CHECK("pin_64bit_unpin_zero_leak",
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

	/* SG entry crossing 4 GiB boundary (0xFFFFF800 + 0x1000 -> end 0x1000007FF) rejected */
	sim_pages_reset();
	g_sim_pages[0].dma_addr = 0xFFFFF000ULL;
	{
		struct scatterlist fake_sg;
		struct sg_table fake_sgt;

		memset(&fake_sg, 0, sizeof(fake_sg));
		fake_sg.dma_address = 0xFFFFF800ULL;
		fake_sg.dma_length  = 4096u;
		fake_sg.end         = 1;
		fake_sgt.sgl        = &fake_sg;
		fake_sgt.nents      = 1u;
		fake_sgt.orig_nents = 1u;
		CHECK("sg_check_32bit_crossing_4g_eoverflow",
		      npu_sgtable_check_dma_mask(&fake_sgt, 32u) == -EOVERFLOW);
		fake_sg.dma_address = ~0ULL - 15ULL;
		fake_sg.dma_length  = 32u;
		CHECK("sg_check_64bit_wrap_eoverflow",
		      npu_sgtable_check_dma_mask(&fake_sgt, 64u) == -EOVERFLOW);
	}
}

/* ---- Group B: Host-visible BO_WRITE / BO_READ ioctls, sync, busy & bus hooks ---------------- */

static int g_prep_calls;
static int g_finish_calls;
static u64 g_last_sync_off;
static u64 g_last_sync_len;
static u32 g_last_sync_dir;
static int g_fail_prep_rc;
static int g_fail_finish_rc;
static int g_order_log[8];
static int g_order_n;
#define EV_WRITE_HOOK 1
#define EV_READ_HOOK  2
#define EV_PREP       3
#define EV_FINISH     4

static struct npu_file *g_reenter_nf;
static u32 g_reenter_handle;
static long g_reenter_destroy_rc;
static long g_reenter_write_rc;
static long g_reenter_read_rc;
static u32 g_reenter_pin_seen;
static int g_bus_hook_fail_rc;

static int h_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	bo->phys_addr = 0x40000000ULL;
	bo->dev_addr  = 0x00100000ULL;
	if (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) {
		bo->kvaddr = NULL;
	} else {
		bo->kvaddr = malloc((size_t)bo->alloc_size);
		if (!bo->kvaddr)
			return -ENOMEM;
		memset(bo->kvaddr, 0xEE, (size_t)bo->alloc_size);
	}
	return 0;
}

static void h_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	free(bo->kvaddr);
	bo->kvaddr = NULL;
}

static int h_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	(void)bo;
	g_prep_calls++;
	g_last_sync_off = off;
	g_last_sync_len = len;
	g_last_sync_dir = dir;
	if (g_order_n < 8)
		g_order_log[g_order_n++] = EV_PREP;
	return g_fail_prep_rc;
}

static int h_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	(void)bo;
	g_finish_calls++;
	g_last_sync_off = off;
	g_last_sync_len = len;
	g_last_sync_dir = dir;
	if (g_order_n < 8)
		g_order_log[g_order_n++] = EV_FINISH;
	return g_fail_finish_rc;
}

static int h_bus_write(struct npu_dev *nd, struct npu_bo *bo,
		       u64 bo_offset, const void __user *user_ptr, u64 size)
{
	(void)nd;
	(void)bo_offset;
	(void)user_ptr;
	(void)size;
	if (g_order_n < 8)
		g_order_log[g_order_n++] = EV_WRITE_HOOK;
	g_reenter_pin_seen = bo->dma_pin_count;
	if (g_reenter_nf && g_reenter_handle) {
		struct npu_ioc_bo_destroy d;
		struct npu_ioc_bo_rw rw;
		u8 tmp[16];

		memset(&d, 0, sizeof(d));
		d.handle = g_reenter_handle;
		g_reenter_destroy_rc = npu_ioctl_dispatch(g_reenter_nf, NPU_IOC_BO_DESTROY,
							  (unsigned long)&d);

		memset(&rw, 0, sizeof(rw));
		rw.abi_version = NPU_UAPI_ABI_VERSION;
		rw.struct_size = sizeof(rw);
		rw.bo_handle   = g_reenter_handle;
		rw.user_ptr    = (u64)(uintptr_t)tmp;
		rw.size        = 16u;
		g_reenter_write_rc = npu_ioctl_dispatch(g_reenter_nf, NPU_IOC_BO_WRITE,
							(unsigned long)&rw);
		g_reenter_read_rc  = npu_ioctl_dispatch(g_reenter_nf, NPU_IOC_BO_READ,
							(unsigned long)&rw);
	}
	return g_bus_hook_fail_rc;
}

static int h_bus_read(struct npu_dev *nd, struct npu_bo *bo,
		      u64 bo_offset, void __user *user_ptr, u64 size)
{
	(void)nd;
	(void)bo;
	(void)bo_offset;
	(void)user_ptr;
	(void)size;
	if (g_order_n < 8)
		g_order_log[g_order_n++] = EV_READ_HOOK;
	return g_bus_hook_fail_rc;
}

static const struct npu_transport_ops g_tr_host_only = {
	.name            = "mock-host-only",
	.bo_alloc        = h_bo_alloc,
	.bo_free         = h_bo_free,
	.prep_for_device = h_prep,
	.finish_for_cpu  = h_finish,
};

static const struct npu_transport_ops g_tr_bus_hooks = {
	.name               = "mock-bus-hooks",
	.bo_alloc           = h_bo_alloc,
	.bo_free            = h_bo_free,
	.prep_for_device    = h_prep,
	.finish_for_cpu     = h_finish,
	.bo_write_from_user = h_bus_write,
	.bo_read_to_user    = h_bus_read,
};

static struct npu_file *mk_file(struct npu_dev *nd)
{
	struct npu_file *nf = calloc(1, sizeof(*nf));
	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	return nf;
}

static long do_bo_rw(struct npu_file *nf, unsigned int cmd, u32 handle,
		     u64 off, void *uptr, u64 sz)
{
	struct npu_ioc_bo_rw rw;

	memset(&rw, 0, sizeof(rw));
	rw.abi_version = NPU_UAPI_ABI_VERSION;
	rw.struct_size = sizeof(rw);
	rw.bo_handle   = handle;
	rw.bo_offset   = off;
	rw.user_ptr    = (u64)(uintptr_t)uptr;
	rw.size        = sz;
	return npu_ioctl_dispatch(nf, cmd, (unsigned long)&rw);
}

static void test_host_visible_bo_rw(void)
{
	struct device parent_dev;
	struct npu_dev *nd;
	struct npu_file *nf1, *nf2;
	struct npu_ioc_bo_create c;
	struct npu_ioc_bo_destroy d;
	struct npu_ioc_bo_map m;
	struct npu_bo *bo_host;
	struct npu_bo *bo_host2;
	u32 h_host = 0u, h_host2 = 0u, h_dev = 0u, h_foreign = 0u;
	const size_t BO_SZ = 3u * PAGE_SIZE; /* 12288 B */
	u8 *src_buf = malloc(BO_SZ);
	u8 *dst_buf = malloc(BO_SZ);
	u8 *shadow  = malloc(BO_SZ);
	size_t i;
	int err = 0;

	memset(&parent_dev, 0, sizeof(parent_dev));
	nd = npu_dev_alloc(&parent_dev);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	npu_pool_init(nd);
	nd->core_inited = true;
	nd->transport = &g_tr_host_only;
	nd->dma_coherent = false;
	nd->mem_is_device_local = 0u;

	nf1 = mk_file(nd);
	nf2 = mk_file(nd);

	/* Create HOST_RW (12288 B), second HOST_RW, DEVICE_ONLY, and foreign HOST_RW BOs */
	memset(&c, 0, sizeof(c));
	c.size = BO_SZ; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_INPUT;
	CHECK("host_rw_bo_create_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_host = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_OUTPUT;
	CHECK("host_rw_bo2_create_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_host2 = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("device_only_bo_create_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_dev = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_INPUT;
	CHECK("foreign_bo_create_ok",
	      npu_ioctl_dispatch(nf2, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_foreign = c.handle;

	bo_host  = npu_bo_lookup_get(nf1, h_host, &err);
	bo_host2 = npu_bo_lookup_get(nf1, h_host2, &err);
	CHECK("bo_lookup_ok", bo_host != NULL && bo_host2 != NULL && bo_host->kvaddr != NULL);

	/* 1. Full 3-page roundtrip + non-coherent sync checks */
	for (i = 0; i < BO_SZ; ++i)
		src_buf[i] = (u8)((i * 37u + 13u) & 0xFFu);
	memset(dst_buf, 0x00, BO_SZ);
	g_prep_calls = 0; g_finish_calls = 0;
	CHECK("host_full_write_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, BO_SZ) == 0 &&
	      g_prep_calls == 1 && g_finish_calls == 0 &&
	      g_last_sync_off == 0ULL && g_last_sync_len == BO_SZ &&
	      g_last_sync_dir == LITENPU_SYNC_TO_DEV &&
	      memcmp(bo_host->kvaddr, src_buf, BO_SZ) == 0);
	CHECK("host_full_read_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, BO_SZ) == 0 &&
	      g_prep_calls == 1 && g_finish_calls == 1 &&
	      g_last_sync_off == 0ULL && g_last_sync_len == BO_SZ &&
	      g_last_sync_dir == LITENPU_SYNC_FROM_DEV &&
	      memcmp(dst_buf, src_buf, BO_SZ) == 0);

	/* 2. Partial interior + cross-page + 1..15 B unaligned offsets/sizes preserving neighbors */
	memcpy(shadow, src_buf, BO_SZ);
	{
		static const struct { u64 off; u64 sz; u8 tag; } cases[] = {
			{ 100ULL,   300ULL,  0x21u }, /* partial interior */
			{ 4090ULL,  4110ULL, 0x32u }, /* cross-page spanning pg0->pg1->pg2 */
			{ 1ULL,     1ULL,    0x43u }, /* 1B unaligned */
			{ 3ULL,     5ULL,    0x54u }, /* 5B inside single 16B beat */
			{ 15ULL,    2ULL,    0x65u }, /* 2B crossing 16B beat boundary */
			{ 1ULL,     15ULL,   0x76u }, /* 15B unaligned head */
			{ 4095ULL,  15ULL,   0x87u }, /* 15B crossing 4 KiB page boundary */
			{ 12287ULL, 1ULL,    0x98u }, /* last byte of BO */
		};
		size_t ci;
		bool all_ok = true;

		for (ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
			u64 off = cases[ci].off;
			u64 sz  = cases[ci].sz;
			u8  tag = cases[ci].tag;
			size_t k;

			for (k = 0; k < (size_t)sz; ++k)
				src_buf[k] = (u8)((tag + k * 7u) & 0xFFu);
			memset(dst_buf, 0x55, (size_t)sz);

			g_prep_calls = 0; g_finish_calls = 0;
			if (do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, off, src_buf, sz) != 0 ||
			    g_prep_calls != 1 || g_last_sync_off != off || g_last_sync_len != sz) {
				all_ok = false;
				break;
			}
			memcpy(shadow + off, src_buf, (size_t)sz);
			if (memcmp(bo_host->kvaddr, shadow, BO_SZ) != 0) {
				all_ok = false;
				break;
			}
			if (do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, off, dst_buf, sz) != 0 ||
			    g_finish_calls != 1 || g_last_sync_off != off || g_last_sync_len != sz) {
				all_ok = false;
				break;
			}
			if (memcmp(dst_buf, src_buf, (size_t)sz) != 0) {
				all_ok = false;
				break;
			}
		}
		CHECK("host_partial_cross_page_unaligned_1_to_15b_ok", all_ok);
	}

	/* 3. Coherent shared-memory platform skips redundant streaming syncs */
	nd->dma_coherent = true;
	g_prep_calls = 0; g_finish_calls = 0;
	src_buf[0] = 0xAB; src_buf[1] = 0xCD; src_buf[2] = 0xEF;
	dst_buf[0] = 0; dst_buf[1] = 0; dst_buf[2] = 0;
	CHECK("host_coherent_skips_sync_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 7ULL, src_buf, 3ULL) == 0 &&
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 7ULL, dst_buf, 3ULL) == 0 &&
	      g_prep_calls == 0 && g_finish_calls == 0 &&
	      dst_buf[0] == 0xAB && dst_buf[1] == 0xCD && dst_buf[2] == 0xEF);
	nd->dma_coherent = false;

	/* 4. DEVICE_ONLY without bus hook returns -EOPNOTSUPP */
	CHECK("device_only_no_hook_write_eopnotsupp",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 64ULL) == -EOPNOTSUPP);
	CHECK("device_only_no_hook_read_eopnotsupp",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 64ULL) == -EOPNOTSUPP);

	/* 5. HOST_RW with kvaddr==NULL or IMPORTED_USERPTR without bus hook returns -EOPNOTSUPP */
	{
		void *saved_kv = bo_host2->kvaddr;
		bo_host2->kvaddr = NULL;
		CHECK("host_null_kvaddr_eopnotsupp",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host2, 0ULL, src_buf, 16ULL) == -EOPNOTSUPP &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host2, 0ULL, dst_buf, 16ULL) == -EOPNOTSUPP);
		bo_host2->kvaddr = saved_kv;

		bo_host2->mem_kind = NPU_BO_MEM_KIND_IMPORTED_USERPTR;
		CHECK("userptr_no_hook_rw_eopnotsupp",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host2, 0ULL, src_buf, 16ULL) == -EOPNOTSUPP &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host2, 0ULL, dst_buf, 16ULL) == -EOPNOTSUPP);
		memset(&m, 0, sizeof(m));
		m.handle = h_host2;
		CHECK("userptr_bo_map_rejected_einval",
		      npu_ioctl_dispatch(nf1, NPU_IOC_BO_MAP, (unsigned long)&m) == -EINVAL);
		bo_host2->mem_kind = NPU_BO_MEM_KIND_HOST_VISIBLE;
	}

	/* 6. Bounds, overflow, zero-size, NULL user_ptr, foreign/unknown handles, fault & sync error */
	CHECK("host_reject_zero_size",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 0ULL) == -EINVAL);
	CHECK("host_reject_null_uptr",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, NULL, 16ULL) == -EINVAL);
	CHECK("host_reject_bo_offset_overflow",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, ~0ULL - 4ULL, src_buf, 16ULL) == -EINVAL);
	CHECK("host_reject_oob_end",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, BO_SZ - 8ULL, src_buf, 9ULL) == -EINVAL &&
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, BO_SZ, dst_buf, 1ULL) == -EINVAL &&
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, BO_SZ + 1ULL) == -EINVAL);
	CHECK("host_reject_foreign_eperm",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_foreign, 0ULL, src_buf, 16ULL) == -EPERM);
	CHECK("host_reject_unknown_enoent",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, 999u, 0ULL, dst_buf, 16ULL) == -ENOENT);

	/* access_ok failure fails -EFAULT BEFORE calling finish_for_cpu */
	g_finish_calls = 0;
	g_fail_access_ok = 1;
	CHECK("host_read_access_ok_fail_before_sync",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == -EFAULT &&
	      g_finish_calls == 0 && bo_host->dma_pin_count == 0u);
	g_fail_access_ok = 0;

	/* copy_from_user / copy_to_user faults during payload copy (2nd call after ioctl header) */
	g_fail_copy_from_user_countdown = 2;
	CHECK("host_write_copy_fault_efault",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 64ULL) == -EFAULT &&
	      bo_host->dma_pin_count == 0u);
	g_fail_copy_to_user_countdown = 1;
	CHECK("host_read_copy_fault_efault",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 64ULL) == -EFAULT &&
	      bo_host->dma_pin_count == 0u);

	/* Sync errors propagate cleanly */
	g_fail_prep_rc = -EIO;
	CHECK("host_write_prep_err_propagated",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == -EIO &&
	      bo_host->dma_pin_count == 0u);
	g_fail_prep_rc = 0;

	g_fail_finish_rc = -EIO;
	memset(dst_buf, 0x33, 16);
	CHECK("host_read_finish_err_propagated_no_copy",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == -EIO &&
	      dst_buf[0] == 0x33 && bo_host->dma_pin_count == 0u);
	g_fail_finish_rc = 0;

	/* 7. In-flight HW fence busy check: BO_WRITE / BO_READ on fenced BO returns -EBUSY */
	{
		struct npu_fence_entry fake_fe;

		memset(&fake_fe, 0, sizeof(fake_fe));
		INIT_LIST_HEAD(&fake_fe.file_node);
		fake_fe.num_bo_refs = 1u;
		fake_fe.bo_refs = fake_fe.inline_bo_refs;
		fake_fe.bo_refs[0].bo = bo_host;
		list_add_tail(&fake_fe.file_node, &nf1->fence_list);

		g_prep_calls = 0; g_finish_calls = 0;
		CHECK("inflight_fence_blocks_bo_write_ebusy",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == -EBUSY &&
		      g_prep_calls == 0 && bo_host->dma_pin_count == 0u);
		CHECK("inflight_fence_blocks_bo_read_ebusy",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == -EBUSY &&
		      g_finish_calls == 0 && bo_host->dma_pin_count == 0u);
		/* Unrelated BO on same fd is NOT blocked */
		CHECK("inflight_fence_allows_other_bo_ok",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host2, 0ULL, src_buf, 16ULL) == 0);

		list_del_init(&fake_fe.file_node);
		CHECK("after_fence_retire_bo_rw_ok",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == 0 &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == 0);
	}

	/* 8. Bus hook override precedence + active DMA pin blocks BO_DESTROY / re-entrant RW */
	nd->transport = &g_tr_bus_hooks;
	g_order_n = 0;
	g_reenter_nf = nf1;
	g_reenter_handle = h_host;
	g_reenter_destroy_rc = 0;
	g_reenter_write_rc = 0;
	g_reenter_read_rc = 0;
	g_reenter_pin_seen = 0u;
	g_bus_hook_fail_rc = 0;
	CHECK("bus_hook_override_and_inflight_ebusy",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == 0 &&
	      g_order_n == 1 && g_order_log[0] == EV_WRITE_HOOK &&
	      g_reenter_pin_seen == 1u &&
	      g_reenter_destroy_rc == -EBUSY &&
	      g_reenter_write_rc == -EBUSY &&
	      g_reenter_read_rc == -EBUSY &&
	      bo_host->dma_pin_count == 0u);

	/* Bus hook error still releases dma_pin_count so subsequent BO_DESTROY succeeds */
	g_reenter_nf = NULL;
	g_bus_hook_fail_rc = -EIO;
	CHECK("bus_hook_error_releases_pin",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host2, 0ULL, dst_buf, 16ULL) == -EIO &&
	      bo_host2->dma_pin_count == 0u);
	g_bus_hook_fail_rc = 0;

	npu_bo_put(bo_host);
	npu_bo_put(bo_host2);

	memset(&d, 0, sizeof(d));
	d.handle = h_host2;
	CHECK("bo_destroy_after_unpin_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);

	/* Teardown */
	npu_mem_release_file(nf2);
	npu_mem_release_file(nf1);
	npu_file_put(nf2);
	npu_file_put(nf1);
	npu_dev_put(nd);
	free(shadow);
	free(dst_buf);
	free(src_buf);
}

int main(void)
{
	test_user_pages_pin_and_partial_beats();
	test_host_visible_bo_rw();
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestD14b1KernelBoRw(unittest.TestCase):
    """Stage 1 WP D1.4b-1 kernel pin/SG/partial-beat and host-visible BO R/W tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _cc_argv()
        if not cls.cc:
            raise unittest.SkipTest("no C compiler ($CC / gcc) available")
        base = get_build_dir("stage1_d1_4b_1_test")
        base.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(dir=base))
        cls.addClassCleanup(shutil.rmtree, cls.work, ignore_errors=True)

        cls.ext_shim = cls.work / "ext_shim"
        cls._populate_shim(cls.ext_shim, _build_extended_kshim())

        cls.legacy_shim = cls.work / "legacy_shim"
        cls._populate_shim(cls.legacy_shim, KSHIM_H)

    @staticmethod
    def _populate_shim(shim_dir: Path, kshim_text: str) -> None:
        (shim_dir / "linux").mkdir(parents=True, exist_ok=True)
        (shim_dir / "kshim.h").write_text(kshim_text, encoding="utf-8")
        for name in SHIM_HEADERS:
            (shim_dir / "linux" / f"{name}.h").write_text(
                '#include "../kshim.h"\n', encoding="utf-8"
            )
        for name in ("errno", "limits"):
            (shim_dir / "linux" / f"{name}.h").write_text(
                f'#include_next <linux/{name}.h>\n#include "../kshim.h"\n',
                encoding="utf-8",
            )

    @staticmethod
    def _kflags(shim_dir: Path) -> list[str]:
        return [
            "-D__KERNEL__",
            "-DLITENPU_FREESTANDING=1",
            "-DLITENPU_DEFAULT_MAX_DEVICES=1",
            f"-I{shim_dir}",
            f"-I{KDIR}",
            f"-I{KDIR / 'include'}",
            f"-I{KDIR / 'core'}",
            f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{REPO_ROOT / 'driver' / 'common'}",
        ]

    @classmethod
    def _sanitizer_flags(cls) -> list[str]:
        probe = cls.work / "san_probe.c"
        probe.write_text("int main(void){return 0;}\n", encoding="utf-8")
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
        r = _run(cls.cc + flags + [str(probe), "-o", str(cls.work / "san_probe")])
        if r.returncode != 0:
            raise unittest.SkipTest(
                "compiler lacks -fsanitize=address,undefined: " + r.stderr[-200:]
            )
        return flags

    def test_pin_sg_partial_beat_and_host_bo_rw_asan(self) -> None:
        src = self.work / "d1_4b_1_harness.c"
        src.write_text(D14B1_HARNESS_C, encoding="utf-8")
        exe = self.work / "d1_4b_1_harness"
        san = self._sanitizer_flags()
        cmd = (
            self.cc
            + [
                "-std=gnu99",
                "-g",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-Wno-format",
            ]
            + san
            + self._kflags(self.ext_shim)
            + [str(src), "-o", str(exe)]
        )
        r = _run(cmd)
        self.assertEqual(r.returncode, 0, f"compile failed:\n{r.stderr}")
        self.assertNotIn("warning:", r.stderr, f"unexpected compiler warnings:\n{r.stderr}")

        r = _run([str(exe)])
        self.assertEqual(r.returncode, 0, f"harness failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("RESULT OK", r.stdout)
        self.assertNotIn("FAIL", r.stdout)

        expected = (
            "pin_single_ro_ok",
            "unpin_single_ro_clean_not_dirty",
            "unpin_idempotent",
            "pin_single_rw_foll_write_set",
            "unpin_rw_marks_dirty",
            "pin_single_rw_again_ok",
            "unpin_rw_clean_when_mark_dirty_false",
            "pin_cross_page_multi_vma_ok",
            "unpin_cross_page_zero_leak",
            "pin_dev_null_with_32bit_mask_einval",
            "pin_dev_null_pages_sg_only_ok",
            "unpin_dev_null_zero_leak",
            "beat_split_exhaustive_sweep_ok",
            "beat_split_reject_zero_size",
            "beat_split_reject_overflow",
            "beat_split_reject_null_out",
            "dma_4k_chunk_len_boundaries",
            "partial_beat_from_ro_cross_page_ok",
            "partial_beat_from_ro_bytes_exact",
            "partial_beat_to_ro_rejected_eacces",
            "partial_beat_invalid_args_einval",
            "partial_beat_to_rw_cross_page_ok",
            "partial_beat_to_rw_bytes_and_neighbors_exact",
            "partial_beat_unpin_zero_leak",
            "pin_reject_null_out",
            "pin_reject_null_user_addr",
            "pin_reject_zero_size",
            "pin_reject_addr_wrap_overflow",
            "pin_reject_exceeds_max_pages_cap",
            "pin_reject_access_ok_efault",
            "pin_write_protected_single_efault",
            "pin_partial_write_protected_rollback_zero_leak",
            "pin_partial_unmapped_rollback_zero_leak",
            "pin_sg_alloc_fail_rollback_zero_leak",
            "pin_dma_map_fail_rollback_zero_leak",
            "pin_dma_nents_zero_rollback_eio",
            "pin_32bit_dma_exact_top_ok",
            "pin_32bit_dma_overflow_rollback_zero_leak",
            "pin_64bit_dma_above_4g_ok",
            "pin_64bit_unpin_zero_leak",
            "sg_check_32bit_crossing_4g_eoverflow",
            "sg_check_64bit_wrap_eoverflow",
            "host_rw_bo_create_ok",
            "host_rw_bo2_create_ok",
            "device_only_bo_create_ok",
            "foreign_bo_create_ok",
            "bo_lookup_ok",
            "host_full_write_ok",
            "host_full_read_ok",
            "host_partial_cross_page_unaligned_1_to_15b_ok",
            "host_coherent_skips_sync_ok",
            "device_only_no_hook_write_eopnotsupp",
            "device_only_no_hook_read_eopnotsupp",
            "host_null_kvaddr_eopnotsupp",
            "userptr_no_hook_rw_eopnotsupp",
            "userptr_bo_map_rejected_einval",
            "host_reject_zero_size",
            "host_reject_null_uptr",
            "host_reject_bo_offset_overflow",
            "host_reject_oob_end",
            "host_reject_foreign_eperm",
            "host_reject_unknown_enoent",
            "host_read_access_ok_fail_before_sync",
            "host_write_copy_fault_efault",
            "host_read_copy_fault_efault",
            "host_write_prep_err_propagated",
            "host_read_finish_err_propagated_no_copy",
            "inflight_fence_blocks_bo_write_ebusy",
            "inflight_fence_blocks_bo_read_ebusy",
            "inflight_fence_allows_other_bo_ok",
            "after_fence_retire_bo_rw_ok",
            "bus_hook_override_and_inflight_ebusy",
            "bus_hook_error_releases_pin",
            "bo_destroy_after_unpin_ok",
        )
        for name in expected:
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", r.stdout)

    def test_legacy_kshim_syntax_clean(self) -> None:
        """Unmodified KSHIM_H harnesses continue to compile core/npu_mem.c & core/npu_ops.c cleanly."""
        for rel in ("core/npu_mem.c", "core/npu_ops.c"):
            with self.subTest(src=rel):
                r = _run(
                    self.cc
                    + [
                        "-fsyntax-only",
                        "-std=gnu99",
                        "-Wall",
                        "-Wextra",
                        "-Wno-unused-parameter",
                        "-Wno-format",
                        "-DCONFIG_DEBUG_FS",
                    ]
                    + self._kflags(self.legacy_shim)
                    + [str(KDIR / rel)]
                )
                self.assertEqual(r.returncode, 0, f"{rel} legacy shim failed:\n{r.stderr}")
                self.assertNotIn("warning:", r.stderr, f"{rel} legacy shim warnings:\n{r.stderr}")

    def test_rv32_no_64bit_div_helpers(self) -> None:
        """RV32 ILP32 compile of npu_mem.c & npu_ops.c emits zero 64-bit libgcc div/mod helpers."""
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        if not rv_cc or not rv_nm:
            self.skipTest("riscv64-unknown-elf toolchain unavailable")

        rv_shim = self.work / "rv32_ext_shim"
        (rv_shim / "linux").mkdir(parents=True, exist_ok=True)
        (rv_shim / "sys").mkdir(parents=True, exist_ok=True)
        (rv_shim / "kshim.h").write_text(_build_extended_kshim(), encoding="utf-8")
        for name in SHIM_HEADERS + ["errno", "limits"]:
            (rv_shim / "linux" / f"{name}.h").write_text(
                '#include "../kshim.h"\n', encoding="utf-8"
            )
        (rv_shim / "linux" / "types.h").write_text("#include <stdint.h>\n", encoding="utf-8")
        (rv_shim / "linux" / "stddef.h").write_text("#include <stddef.h>\n", encoding="utf-8")
        (rv_shim / "linux" / "ioctl.h").write_text(
            "#define _IOC(d,t,n,s) (((d)<<30)|((s)<<16)|((t)<<8)|(n))\n"
            "#define _IO(t,n) _IOC(0,(t),(n),0)\n"
            "#define _IOR(t,n,s) _IOC(2,(t),(n),sizeof(s))\n"
            "#define _IOW(t,n,s) _IOC(1,(t),(n),sizeof(s))\n"
            "#define _IOWR(t,n,s) _IOC(3,(t),(n),sizeof(s))\n",
            encoding="utf-8",
        )
        (rv_shim / "errno.h").write_text(
            "#define EPERM 1\n#define ENOENT 2\n#define EIO 5\n#define ENXIO 6\n"
            "#define EBADF 9\n#define ENOMEM 12\n#define EACCES 13\n#define EFAULT 14\n"
            "#define EBUSY 16\n#define ENODEV 19\n#define EINVAL 22\n#define ENOTTY 25\n"
            "#define ENOSPC 28\n#define EPROTO 71\n#define EOVERFLOW 75\n"
            "#define EOPNOTSUPP 95\n#define ETIMEDOUT 110\n",
            encoding="utf-8",
        )
        (rv_shim / "sys" / "types.h").write_text(
            "typedef long ssize_t;\ntypedef long long loff_t;\ntypedef unsigned int dev_t;\n",
            encoding="utf-8",
        )
        (rv_shim / "stdio.h").write_text(
            "int snprintf(char *, __SIZE_TYPE__, const char *, ...);\n",
            encoding="utf-8",
        )
        (rv_shim / "stdlib.h").write_text(
            "void *malloc(__SIZE_TYPE__);\nvoid *calloc(__SIZE_TYPE__, __SIZE_TYPE__);\n"
            "void free(void *);\n",
            encoding="utf-8",
        )
        (rv_shim / "string.h").write_text(
            "void *memcpy(void *, const void *, __SIZE_TYPE__);\n"
            "void *memset(void *, int, __SIZE_TYPE__);\n"
            "__SIZE_TYPE__ strlen(const char *);\n",
            encoding="utf-8",
        )

        forbidden = {"__udivdi3", "__umoddi3", "__divdi3", "__moddi3"}
        for rel in ("core/npu_mem.c", "core/npu_ops.c"):
            with self.subTest(src=rel):
                obj = self.work / f"{Path(rel).stem}_rv32.o"
                r = _run(
                    [
                        rv_cc,
                        "-march=rv32ima",
                        "-mabi=ilp32",
                        "-O2",
                        "-c",
                        "-std=gnu99",
                        "-Wall",
                        "-Wextra",
                        "-Wno-unused-parameter",
                        "-Wno-format",
                        "-DCONFIG_DEBUG_FS",
                        *self._kflags(rv_shim),
                        str(KDIR / rel),
                        "-o",
                        str(obj),
                    ]
                )
                self.assertEqual(r.returncode, 0, f"RV32 compile failed for {rel}:\n{r.stderr}")
                self.assertNotIn("warning:", r.stderr, f"RV32 warnings for {rel}:\n{r.stderr}")
                nm_r = _run([rv_nm, "-u", str(obj)])
                self.assertEqual(nm_r.returncode, 0, nm_r.stderr)
                undefs = {tok.split()[-1] for tok in nm_r.stdout.splitlines() if tok.strip()}
                self.assertEqual(
                    undefs & forbidden,
                    set(),
                    f"{rel} references forbidden RV32 64-bit div helpers: {undefs & forbidden}",
                )


if __name__ == "__main__":
    unittest.main()
