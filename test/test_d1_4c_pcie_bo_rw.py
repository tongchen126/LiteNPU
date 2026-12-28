#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.4c: Kernel PCIe ``bo_write_from_user`` / ``bo_read_to_user`` tests.

Compiles the real ``driver/kernel/bus/npu_pci.c``, ``core/npu_mem.c``,
``core/npu_ops.c``, and ``core/npu_main.c`` under ASAN+UBSAN against the
extended host kernel shim (``KSHIM_HAS_USER_PAGES_API=1``, exercising 100% of
the real Linux kernel code paths) to verify:

  * ``DEVICE_ONLY`` PCIe VRAM BO full lifecycle: ``BO_CREATE`` -> ``BO_QUERY``
    -> ``BO_MAP``/``BO_SYNC``/``BO_IMPORT_USERPTR`` rejections -> ``BO_WRITE``
    (conditional ``FOLL_WRITE == 0``) -> simulated VRAM inspection ->
    ``BO_READ`` (``FOLL_WRITE`` + ``unpin_user_pages_dirty_lock``) bit-exact
    roundtrip -> ``BO_DESTROY`` and VRAM pool reclamation.
  * ``HOST_VISIBLE`` (``HOST_RW``) PCIe VRAM BO ``BO_WRITE`` / ``BO_READ``
    roundtrip keeping host staging pages and VRAM mutually consistent,
    including unaligned interior updates and read-only page handling.
  * Unaligned ``1..15 B`` head/tail partial beats (both ``bo_offset % 16 != 0``
    and ``user_ptr % 16 != 0``, beat-straddling 2 B transfers, page-crossing
    partial beats, non-16B BO total size, same-phase direct SG vs
    different-phase coherent staging, and SWIOTLB poison verification) without
    clobbering adjacent sentinel bytes in VRAM or user memory.
  * Cross-``4 KiB`` boundary & multi-batch (``> 1 MiB``) transfers plus
    coalesced non-4K-aligned IOMMU segments obeying ``<= 256`` chunks/batch,
    strict ``4 KiB`` TLP boundaries, and ``16 B`` beat alignment on every
    emitted PCIe DMA descriptor.
  * 32-bit DMA mask enforcement (``> 4 GiB`` and 4 GiB-crossing user pages
    rejected with ``-EOVERFLOW`` and 0 leaks under ``dma_addr_bits=32``;
    exact 32-bit top succeeds; 64-bit DMA succeeds above 4 GiB under
    ``dma_addr_bits=64``).
  * DMA timeout/wedge error rollback (H2C timeout, multi-batch C2H batch-2
    timeout with dirty marking, immediate partial-beat C2H timeout without
    dirtying, stuck-engine ``hw_wedged`` bus-master fencing) with 0 leaked
    user pages, 0 leaked SG/DMA maps, and 0 leaked ``dma_pin_count``.
  * In-flight H2C/C2H DMA & in-flight HW fence ``-EBUSY`` protection against
    concurrent ``BO_DESTROY`` / ``BO_WRITE`` / ``BO_READ``.
  * Zero regression on D1.8 single ``4 KiB`` zero-page VRAM scrub
    (``<= 256`` batches for 256 MiB, all descriptors aliasing ``zero_dma``).
  * Legacy standalone ``KSHIM_H`` syntax cleanliness and RV32 ILP32 zero
    64-bit division helpers for ``bus/npu_pci.c``.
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
/* D1.4c extended kernel shim: enables 100% real pin/SG/partial-beat kernel paths. */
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
    """Extend KSHIM_H with real user-page pin/unpin API prototypes."""
    end_guard = "#endif /* KSHIM_H */"
    if end_guard not in KSHIM_H:
        raise AssertionError("KSHIM_H end guard not found")
    return KSHIM_H.replace(end_guard, _EXTRA_USER_PAGES_SHIM + "\n" + end_guard, 1)


D14C_HARNESS_C = r'''/* ASAN+UBSAN host harness: real bus/npu_pci.c linked with real core/npu_{mem,ops,main}.c. */
#include "bus/npu_pci.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Kernel boilerplate stubs needed by core/npu_main.c & core/npu_ops.c -------------------- */
static struct class g_dummy_class;
static struct device g_dummy_chrdev;
static int g_queue_init_calls;

struct class *class_create(const char *n) { (void)n; return &g_dummy_class; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return &g_dummy_chrdev; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct cdev *cdev_alloc(void) { return (struct cdev *)calloc(1, sizeof(struct cdev)); }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { free(c); }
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

/* Queue / graph stubs (core/npu_queue.c & npu_graph.c are not linked into this BO R/W harness) */
long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd)
{
	g_queue_init_calls++;
	nd->mem_total_bytes = nd->pool_size;
	nd->ldev = (litenpu_device_t *)(uintptr_t)0x1;
	return 0;
}
void npu_queue_shutdown(struct npu_dev *nd) { nd->ldev = NULL; }
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }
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
int pci_register_driver(struct pci_driver *d) { (void)d; return 0; }
void pci_unregister_driver(struct pci_driver *d) { (void)d; }
int platform_driver_register(struct platform_driver *d) { (void)d; return 0; }
void platform_driver_unregister(struct platform_driver *d) { (void)d; }

/* ---- Simulated PCIe BAR0, 4 MiB Real VRAM Window + 256 MiB Reported VRAM Capacity ----------- */
#define SIM_VRAM_REAL_BYTES (4u * 1024u * 1024u)
#define SIM_VRAM_CAP_BYTES  (256ULL * 1024ULL * 1024ULL)

static u8  *g_vram;
static u32  g_bar0_words[NPU_PCI_BAR0_MAP_SIZE / 4u];

/* ---- Simulated User Page Table (1024 pages = 4 MiB) ----------------------------------------- */
#define SIM_NUM_USER_PAGES  1024u
#define SIM_USER_VA_BASE    0x10000000UL
#define USER_DMA_BASE       0x20000000ULL
#define HOST_DMA_BASE       0x50000000ULL
#define HOST_DMA_SLOTS      2048u

struct sim_user_page {
	struct page page;
	bool        present;
	bool        writable;
	int         pin_count;
	int         dirty_count;
	u64         dma_addr;
};

static struct sim_user_page *g_user_pages;
static int g_total_pinned_pages;
static int g_gup_calls;
static unsigned int g_last_gup_flags;
static int g_unpin_calls;
static int g_unpin_dirty_calls;
static int g_sg_live;
static int g_dma_mapped_live;
static int g_kmap_live;
static int g_fail_access_ok;

/* Host BO page direct DMA slots + custom/SWIOTLB/coalesced/coherent DMA regions */
static u8  *g_host_dma_pages[HOST_DMA_SLOTS];
static u32  g_host_dma_next;

struct dma_region {
	u64   dma_base;
	u8   *cpu;
	u64   len;
	bool  swiotlb_bounce;
	bool  used;
};
#define MAX_DMA_REGIONS 2048u
static struct dma_region *g_dma_regions;
static u64 g_custom_next_dma = 0x10000000ULL;
static u64 g_swiotlb_next_dma = 0x80000000ULL;

/* Coherent allocation audit & fault injection controls */
static int    g_coherent_alloc_count;
static int    g_coherent_free_count;
static size_t g_coherent_alloc_sizes[16];
static int    g_coherent_alloc_size_n;
static int    g_pci_present = 1;
static int    g_pci_clear_master_calls;
static int    g_swiotlb_sim;
static u64    g_force_coalesced_base;
static int    g_fail_h2c_tmo;
static int    g_fail_c2h_tmo_after; /* >0: fail on the Nth C2H batch */
static int    g_idle_delay_polls;
static int    g_dma_skip_cpu_sync_unmaps;

/* In-flight callback hook invoked mid-transfer inside sim_run_h2c / sim_run_c2h */
static void (*g_inflight_h2c_cb)(void);
static void (*g_inflight_c2h_cb)(void);

/* Descriptor table capture & invariant telemetry */
struct sim_desc {
	u64 addr;
	u32 len;
	u32 irq_dis;
	u32 last_dis;
};

static struct sim_desc g_rd_tbl[NPU_PCI_DMA_MAX_CHUNKS + 4u];
static u32 g_rd_tbl_n;
static struct sim_desc g_wr_tbl[NPU_PCI_DMA_MAX_CHUNKS + 4u];
static u32 g_wr_tbl_n;

static u64 g_h2c_vram_addr, g_c2h_vram_addr;
static u32 g_h2c_len, g_c2h_len;
static irqreturn_t (*g_isr)(int, void *);
static void *g_isr_dev;

/* Per-transfer audit counters */
static u32 g_bad_desc_count;
static u32 g_h2c_batches;
static u32 g_c2h_batches;
static u32 g_max_h2c_chunks;
static u32 g_max_c2h_chunks;
static u64 g_total_h2c_descs;
static u64 g_total_c2h_descs;
static u64 g_last_h2c_first_addr;
static u64 g_last_c2h_first_addr;
static int g_verify_scrub_mode;
static u64 g_expected_zero_dma;
static u64 g_scrub_expected_vpos;
static u32 g_scrub_zero_page_mismatch;
static u32 g_scrub_nonzero_byte;
static u32 g_scrub_vpos_mismatch;

static void reset_xfer_audit(void)
{
	g_bad_desc_count = 0u;
	g_h2c_batches = 0u;
	g_c2h_batches = 0u;
	g_max_h2c_chunks = 0u;
	g_max_c2h_chunks = 0u;
	g_total_h2c_descs = 0ULL;
	g_total_c2h_descs = 0ULL;
	g_last_h2c_first_addr = 0ULL;
	g_last_c2h_first_addr = 0ULL;
	g_verify_scrub_mode = 0;
	g_expected_zero_dma = 0ULL;
	g_scrub_expected_vpos = 0ULL;
	g_scrub_zero_page_mismatch = 0u;
	g_scrub_nonzero_byte = 0u;
	g_scrub_vpos_mismatch = 0u;
}

static void dma_region_register(u64 base, void *cpu, u64 len, bool swiotlb_bounce)
{
	for (u32 i = 0u; i < MAX_DMA_REGIONS; ++i) {
		if (!g_dma_regions[i].used) {
			g_dma_regions[i].dma_base       = base;
			g_dma_regions[i].cpu            = (u8 *)cpu;
			g_dma_regions[i].len            = len;
			g_dma_regions[i].swiotlb_bounce = swiotlb_bounce;
			g_dma_regions[i].used           = true;
			return;
		}
	}
	g_fail++;
	printf("FAIL dma_region_register_full\n");
}

static struct dma_region *dma_region_find_exact(u64 base)
{
	for (u32 i = 0u; i < MAX_DMA_REGIONS; ++i) {
		if (g_dma_regions[i].used && g_dma_regions[i].dma_base == base)
			return &g_dma_regions[i];
	}
	return NULL;
}

static void dma_region_unregister(u64 base)
{
	struct dma_region *r = dma_region_find_exact(base);

	if (r)
		r->used = false;
}

static struct sim_user_page *user_meta_from_page(struct page *p)
{
	if (!g_user_pages || !p)
		return NULL;
	for (u32 i = 0u; i < SIM_NUM_USER_PAGES; ++i) {
		if (&g_user_pages[i].page == p)
			return &g_user_pages[i];
	}
	return NULL;
}

static u8 *dma_to_cpu(u64 daddr, u64 len)
{
	/* 1. Explicit custom / coherent / SWIOTLB / coalesced DMA regions. */
	for (u32 i = 0u; i < MAX_DMA_REGIONS; ++i) {
		if (!g_dma_regions[i].used)
			continue;
		if (daddr >= g_dma_regions[i].dma_base &&
		    (daddr - g_dma_regions[i].dma_base) + len <= g_dma_regions[i].len)
			return g_dma_regions[i].cpu + (daddr - g_dma_regions[i].dma_base);
	}
	/* 2. Host BO page direct slots. */
	if (daddr >= HOST_DMA_BASE &&
	    daddr < HOST_DMA_BASE + (u64)HOST_DMA_SLOTS * PAGE_SIZE) {
		u64 rel = daddr - HOST_DMA_BASE;
		u32 slot = (u32)(rel >> PAGE_SHIFT);
		u32 poff = (u32)(rel & (PAGE_SIZE - 1ULL));
		if (slot < HOST_DMA_SLOTS && g_host_dma_pages[slot] &&
		    (u64)poff + len <= PAGE_SIZE)
			return g_host_dma_pages[slot] + poff;
	}
	/* 3. Fast O(1) lookup for default user page DMA addresses. */
	if (daddr >= USER_DMA_BASE &&
	    daddr < USER_DMA_BASE + (u64)SIM_NUM_USER_PAGES * PAGE_SIZE) {
		u64 rel = daddr - USER_DMA_BASE;
		u32 idx = (u32)(rel >> PAGE_SHIFT);
		u32 poff = (u32)(rel & (PAGE_SIZE - 1ULL));
		if (idx < SIM_NUM_USER_PAGES &&
		    g_user_pages[idx].dma_addr == (USER_DMA_BASE + ((u64)idx << PAGE_SHIFT)) &&
		    (u64)poff + len <= PAGE_SIZE)
			return g_user_pages[idx].page.data + poff;
	}
	/* 4. Custom user page DMA addresses (e.g. >4 GiB or exact 32-bit top). */
	for (u32 i = 0u; i < SIM_NUM_USER_PAGES; ++i) {
		u64 base = g_user_pages[i].dma_addr;
		if (daddr >= base && (daddr - base) + len <= PAGE_SIZE)
			return g_user_pages[i].page.data + (daddr - base);
	}
	return NULL;
}

static void audit_table(const struct sim_desc *tbl, u32 n, u32 expected_total_len)
{
	u64 sum = 0ULL;

	if (n == 0u || n > NPU_PCI_DMA_MAX_CHUNKS)
		g_bad_desc_count++;
	for (u32 i = 0u; i < n; ++i) {
		u64 addr = tbl[i].addr;
		u32 len  = tbl[i].len;
		u32 exp_dis = (i + 1u < n) ? 1u : 0u;

		if (len == 0u || len > 4096u)
			g_bad_desc_count++;
		if (((addr & 4095ULL) + (u64)len) > 4096ULL)
			g_bad_desc_count++;
		if (((addr | (u64)len) & 15ULL) != 0ULL)
			g_bad_desc_count++;
		if (tbl[i].irq_dis != exp_dis || tbl[i].last_dis != exp_dis)
			g_bad_desc_count++;
		sum += len;
	}
	if (sum != (u64)expected_total_len)
		g_bad_desc_count++;
}

static void sim_run_h2c(void)
{
	u64 vpos = g_h2c_vram_addr;
	u32 rem  = g_h2c_len;

	if ((vpos & 15ULL) != 0ULL || (rem & 15u) != 0u)
		g_bad_desc_count++;

	audit_table(g_rd_tbl, g_rd_tbl_n, g_h2c_len);
	g_h2c_batches++;
	if (g_rd_tbl_n > g_max_h2c_chunks)
		g_max_h2c_chunks = g_rd_tbl_n;
	g_total_h2c_descs += g_rd_tbl_n;
	if (g_rd_tbl_n > 0u)
		g_last_h2c_first_addr = g_rd_tbl[0].addr;

	if (g_inflight_h2c_cb) {
		void (*cb)(void) = g_inflight_h2c_cb;
		g_inflight_h2c_cb = NULL;
		cb();
	}

	if (g_verify_scrub_mode) {
		if (vpos != g_scrub_expected_vpos)
			g_scrub_vpos_mismatch++;
		g_scrub_expected_vpos += g_h2c_len;
	}

	for (u32 i = 0u; i < g_rd_tbl_n && rem > 0u; ++i) {
		u32 n = min_t(u32, rem, g_rd_tbl[i].len);
		u8 *src = dma_to_cpu(g_rd_tbl[i].addr, n);

		if (g_verify_scrub_mode) {
			if (g_rd_tbl[i].addr != g_expected_zero_dma)
				g_scrub_zero_page_mismatch++;
			if (!src) {
				g_scrub_nonzero_byte++;
			} else {
				for (u32 b = 0u; b < n; ++b) {
					if (src[b] != 0u) {
						g_scrub_nonzero_byte++;
						break;
					}
				}
			}
		}
		if (src && vpos < SIM_VRAM_REAL_BYTES) {
			u32 copy_n = (u32)min_t(u64, n, SIM_VRAM_REAL_BYTES - vpos);
			memcpy(g_vram + vpos, src, copy_n);
		}
		vpos += n;
		rem  -= n;
	}

	g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
	g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 1);
	if (g_isr)
		g_isr(1, g_isr_dev);
}

static void sim_run_c2h(void)
{
	u64 vpos = g_c2h_vram_addr;
	u32 rem  = g_c2h_len;

	if ((vpos & 15ULL) != 0ULL || (rem & 15u) != 0u)
		g_bad_desc_count++;

	audit_table(g_wr_tbl, g_wr_tbl_n, g_c2h_len);
	g_c2h_batches++;
	if (g_wr_tbl_n > g_max_c2h_chunks)
		g_max_c2h_chunks = g_wr_tbl_n;
	g_total_c2h_descs += g_wr_tbl_n;
	if (g_wr_tbl_n > 0u)
		g_last_c2h_first_addr = g_wr_tbl[0].addr;

	if (g_inflight_c2h_cb) {
		void (*cb)(void) = g_inflight_c2h_cb;
		g_inflight_c2h_cb = NULL;
		cb();
	}

	if (g_fail_c2h_tmo_after > 0) {
		g_fail_c2h_tmo_after--;
		if (g_fail_c2h_tmo_after == 0)
			return;
	}

	for (u32 i = 0u; i < g_wr_tbl_n && rem > 0u; ++i) {
		u32 n = min_t(u32, rem, g_wr_tbl[i].len);
		u8 *dst = dma_to_cpu(g_wr_tbl[i].addr, n);

		if (dst && vpos < SIM_VRAM_REAL_BYTES) {
			u32 copy_n = (u32)min_t(u64, n, SIM_VRAM_REAL_BYTES - vpos);
			memcpy(dst, g_vram + vpos, copy_n);
		}
		vpos += n;
		rem  -= n;
	}

	g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
	g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 2);
	if (g_isr)
		g_isr(1, g_isr_dev);
}

/* ---- MMIO / PCI / Page / User-Pin / SG / DMA Shims ------------------------------------------ */
u32 readl(const void __iomem *a) { return *(const volatile u32 *)a; }
void writel(u32 v, void __iomem *a) { *(volatile u32 *)a = v; }

u32 ioread32(const void __iomem *a)
{
	u32 off = (u32)((const u8 *)a - (const u8 *)g_bar0_words);

	if (off == NPU_PCI_DMA0_READER_ENABLE || off == NPU_PCI_DMA0_WRITER_ENABLE) {
		u32 v = g_bar0_words[off / 4u];
		if ((v & NPU_PCI_DMA0_ENABLE_EN) == 0u) {
			if (g_idle_delay_polls > 0) {
				g_idle_delay_polls--;
				return 0u;
			}
			return NPU_PCI_DMA0_ENABLE_IDLE;
		}
		return v;
	}
	return g_bar0_words[off / 4u];
}

void iowrite32(u32 v, void __iomem *a)
{
	u32 off = (u32)((const u8 *)a - (const u8 *)g_bar0_words);

	g_bar0_words[off / 4u] = v;

	if (off == NPU_PCI_MSI_CLEAR)
		g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] &= ~v;
	else if (off == (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET) && (v & 1u))
		g_rd_tbl_n = 0u;
	else if (off == (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET) && (v & 1u))
		g_wr_tbl_n = 0u;
	else if (off == (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_WE)) {
		if (g_rd_tbl_n < ARRAY_SIZE(g_rd_tbl)) {
			u32 lo = g_bar0_words[(NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_VALUE_LO) / 4u];
			u32 hi = g_bar0_words[(NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_VALUE_HI) / 4u];
			g_rd_tbl[g_rd_tbl_n].addr     = ((u64)v << 32) | (u64)lo;
			g_rd_tbl[g_rd_tbl_n].len      = hi & 0x00FFFFFFu;
			g_rd_tbl[g_rd_tbl_n].irq_dis  = (hi >> 24) & 1u;
			g_rd_tbl[g_rd_tbl_n].last_dis = (hi >> 25) & 1u;
			g_rd_tbl_n++;
		} else {
			g_bad_desc_count++;
		}
	} else if (off == (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_WE)) {
		if (g_wr_tbl_n < ARRAY_SIZE(g_wr_tbl)) {
			u32 lo = g_bar0_words[(NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_VALUE_LO) / 4u];
			u32 hi = g_bar0_words[(NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_VALUE_HI) / 4u];
			g_wr_tbl[g_wr_tbl_n].addr     = ((u64)v << 32) | (u64)lo;
			g_wr_tbl[g_wr_tbl_n].len      = hi & 0x00FFFFFFu;
			g_wr_tbl[g_wr_tbl_n].irq_dis  = (hi >> 24) & 1u;
			g_wr_tbl[g_wr_tbl_n].last_dis = (hi >> 25) & 1u;
			g_wr_tbl_n++;
		} else {
			g_bad_desc_count++;
		}
	} else if (off == NPU_PCI_VDMA_H2C_CTRL && (v & NPU_PCI_VDMA_CTRL_START)) {
		g_h2c_vram_addr = ((u64)g_bar0_words[NPU_PCI_VDMA_H2C_BASE_HI / 4u] << 32) |
				  (u64)g_bar0_words[NPU_PCI_VDMA_H2C_BASE_LO / 4u];
		g_h2c_len = g_bar0_words[NPU_PCI_VDMA_H2C_LEN / 4u];
		g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = NPU_PCI_VDMA_ST_BUSY;
	} else if (off == NPU_PCI_VDMA_H2C_CTRL && (v & NPU_PCI_VDMA_CTRL_ABORT)) {
		g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = 0u;
	} else if (off == NPU_PCI_DMA0_READER_ENABLE && (v & NPU_PCI_DMA0_ENABLE_EN)) {
		if (!g_fail_h2c_tmo)
			sim_run_h2c();
	} else if (off == NPU_PCI_VDMA_C2H_CTRL && (v & NPU_PCI_VDMA_CTRL_START)) {
		g_c2h_vram_addr = ((u64)g_bar0_words[NPU_PCI_VDMA_C2H_BASE_HI / 4u] << 32) |
				  (u64)g_bar0_words[NPU_PCI_VDMA_C2H_BASE_LO / 4u];
		g_c2h_len = g_bar0_words[NPU_PCI_VDMA_C2H_LEN / 4u];
		g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = NPU_PCI_VDMA_ST_BUSY;
		sim_run_c2h();
	} else if (off == NPU_PCI_VDMA_C2H_CTRL && (v & NPU_PCI_VDMA_CTRL_ABORT)) {
		g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = 0u;
	}
}

unsigned long wait_for_completion_timeout(struct completion *c, unsigned long t)
{ (void)t; return c->done ? 1UL : 0UL; }

bool kshim_access_ok(const void __user *addr, unsigned long size)
{
	if (g_fail_access_ok)
		return false;
	return addr != NULL && size > 0UL;
}

int pin_user_pages_fast(unsigned long start, int nr_pages,
			unsigned int gup_flags, struct page **pages)
{
	int pinned = 0;

	g_gup_calls++;
	g_last_gup_flags = gup_flags;

	if (nr_pages <= 0 || (start & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;
	if (start < SIM_USER_VA_BASE)
		return -EFAULT;

	while (pinned < nr_pages) {
		unsigned long idx = ((start - SIM_USER_VA_BASE) >> PAGE_SHIFT) + (unsigned long)pinned;
		if (idx >= SIM_NUM_USER_PAGES)
			return pinned > 0 ? pinned : -EFAULT;
		if (!g_user_pages[idx].present)
			return pinned > 0 ? pinned : -EFAULT;
		if ((gup_flags & FOLL_WRITE) != 0u && !g_user_pages[idx].writable)
			return pinned > 0 ? pinned : -EFAULT;

		g_user_pages[idx].pin_count++;
		g_total_pinned_pages++;
		pages[pinned] = &g_user_pages[idx].page;
		pinned++;
	}
	return pinned;
}

void unpin_user_pages(struct page **pages, unsigned long npages)
{
	g_unpin_calls++;
	for (unsigned long i = 0UL; i < npages; ++i) {
		struct sim_user_page *m = user_meta_from_page(pages[i]);
		if (m && m->pin_count > 0) {
			m->pin_count--;
			g_total_pinned_pages--;
		} else {
			g_fail++;
			printf("FAIL unpin_user_pages_underflow idx=%lu\n", i);
		}
	}
}

void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages, bool make_dirty)
{
	g_unpin_dirty_calls++;
	for (unsigned long i = 0UL; i < npages; ++i) {
		struct sim_user_page *m = user_meta_from_page(pages[i]);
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

struct page *alloc_page(gfp_t gfp)
{ (void)gfp; return (struct page *)calloc(1, sizeof(struct page)); }
void __free_page(struct page *p) { free(p); }
void *kmap_local_page(struct page *p) { g_kmap_live++; return p->data; }
void kunmap_local(const void *a) { (void)a; g_kmap_live--; }
void flush_dcache_page(struct page *p) { (void)p; }
void *vmap(struct page **pages, unsigned int n, unsigned long f, unsigned long prot)
{ (void)pages; (void)n; (void)f; (void)prot; return NULL; }
void vunmap(const void *a) { (void)a; }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n)
{ (void)v; (void)p; (void)n; return 0; }

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages, unsigned int n_pages,
			      unsigned int offset, unsigned long size, gfp_t gfp)
{
	struct scatterlist *sgl;
	unsigned long rem = size;

	(void)gfp;
	if (!sgt || !pages || n_pages == 0u || offset >= PAGE_SIZE || size == 0UL)
		return -EINVAL;

	sgl = (struct scatterlist *)calloc(n_pages, sizeof(*sgl));
	if (!sgl)
		return -ENOMEM;

	for (unsigned int i = 0u; i < n_pages; ++i) {
		unsigned int pg_off = (i == 0u) ? offset : 0u;
		unsigned int avail  = (unsigned int)PAGE_SIZE - pg_off;
		unsigned int chunk  = (rem < (unsigned long)avail) ? (unsigned int)rem : avail;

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
	sgt->sgl = NULL;
	sgt->nents = 0u;
	sgt->orig_nents = 0u;
	g_sg_live--;
}

int dma_map_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)a;
	if (!sgt || !sgt->sgl || sgt->orig_nents == 0u)
		return -EINVAL;

	if (g_force_coalesced_base) {
		u64 base = g_force_coalesced_base;
		u64 total = 0ULL;
		u8 *contig;
		u64 off = 0ULL;

		for (unsigned int i = 0u; i < sgt->orig_nents; ++i)
			total += sgt->sgl[i].length;
		contig = (u8 *)calloc(1, (size_t)total);
		if (!contig)
			return -ENOMEM;
		if (dir == DMA_FROM_DEVICE) {
			memset(contig, 0xCD, (size_t)total);
		} else {
			for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
				memcpy(contig + off,
				       sgt->sgl[i].page_link->data + sgt->sgl[i].offset,
				       sgt->sgl[i].length);
				off += sgt->sgl[i].length;
			}
		}
		dma_region_register(base, contig, total, true);
		for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
			sgt->sgl[i].dma_address = (i == 0u) ? (dma_addr_t)base : 0;
			sgt->sgl[i].dma_length  = (i == 0u) ? (unsigned int)total : 0u;
		}
		sgt->nents = 1u;
		g_dma_mapped_live++;
		return 0;
	}

	if (g_swiotlb_sim) {
		for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
			unsigned int len = sgt->sgl[i].length;
			unsigned int off = sgt->sgl[i].offset;
			u64 base = g_swiotlb_next_dma + (u64)off;
			u8 *bounce = (u8 *)malloc(len ? len : 1);

			if (!bounce)
				return -ENOMEM;
			g_swiotlb_next_dma += PAGE_SIZE;
			if (dir == DMA_FROM_DEVICE)
				memset(bounce, 0xCD, len); /* poison to detect clobber */
			else
				memcpy(bounce, sgt->sgl[i].page_link->data + off, len);
			dma_region_register(base, bounce, len, true);
			sgt->sgl[i].dma_address = (dma_addr_t)base;
			sgt->sgl[i].dma_length  = len;
		}
		sgt->nents = sgt->orig_nents;
		g_dma_mapped_live++;
		return 0;
	}

	for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
		struct sim_user_page *um = user_meta_from_page(sgt->sgl[i].page_link);
		u64 base;

		if (um) {
			base = um->dma_addr + (u64)sgt->sgl[i].offset;
		} else {
			if (g_host_dma_next >= HOST_DMA_SLOTS)
				return -ENOMEM;
			g_host_dma_pages[g_host_dma_next] = sgt->sgl[i].page_link->data;
			base = HOST_DMA_BASE + (u64)g_host_dma_next * PAGE_SIZE + (u64)sgt->sgl[i].offset;
			g_host_dma_next++;
		}
		sgt->sgl[i].dma_address = (dma_addr_t)base;
		sgt->sgl[i].dma_length  = sgt->sgl[i].length;
	}
	sgt->nents = sgt->orig_nents;
	g_dma_mapped_live++;
	return 0;
}

void dma_unmap_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d;
	if (!sgt || !sgt->sgl)
		return;
	if ((a & DMA_ATTR_SKIP_CPU_SYNC) != 0UL)
		g_dma_skip_cpu_sync_unmaps++;

	if (sgt->nents == 1u && sgt->orig_nents > 1u && sgt->sgl[0].dma_address) {
		struct dma_region *r = dma_region_find_exact((u64)sgt->sgl[0].dma_address);
		if (r && r->swiotlb_bounce) {
			if (!(a & DMA_ATTR_SKIP_CPU_SYNC) && dir != DMA_TO_DEVICE) {
				u64 off = 0ULL;
				for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
					memcpy(sgt->sgl[i].page_link->data + sgt->sgl[i].offset,
					       r->cpu + off, sgt->sgl[i].length);
					off += sgt->sgl[i].length;
				}
			}
			free(r->cpu);
			r->used = false;
		}
		g_dma_mapped_live--;
		return;
	}

	for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
		u64 base = (u64)sgt->sgl[i].dma_address;
		if (!base)
			continue;
		if (base >= HOST_DMA_BASE &&
		    base < HOST_DMA_BASE + (u64)HOST_DMA_SLOTS * PAGE_SIZE) {
			u32 slot = (u32)((base - HOST_DMA_BASE) >> PAGE_SHIFT);
			if (slot < HOST_DMA_SLOTS)
				g_host_dma_pages[slot] = NULL;
		} else {
			struct dma_region *r = dma_region_find_exact(base);
			if (r && r->swiotlb_bounce) {
				if (!(a & DMA_ATTR_SKIP_CPU_SYNC) && dir != DMA_TO_DEVICE) {
					memcpy(sgt->sgl[i].page_link->data + sgt->sgl[i].offset,
					       r->cpu, sgt->sgl[i].length);
				}
				free(r->cpu);
				r->used = false;
			}
		}
	}
	g_dma_mapped_live--;
}

void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)nents; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)nents; (void)dir; }

void *dma_alloc_coherent(struct device *d, size_t sz, dma_addr_t *da, gfp_t g)
{
	void *p = calloc(1, sz ? sz : 1);
	u64 daddr;

	(void)d; (void)g;
	if (!p)
		return NULL;
	daddr = g_custom_next_dma;
	g_custom_next_dma += PAGE_ALIGN(sz);
	dma_region_register(daddr, p, sz, false);
	*da = (dma_addr_t)daddr;
	g_coherent_alloc_count++;
	if (g_coherent_alloc_size_n < 16)
		g_coherent_alloc_sizes[g_coherent_alloc_size_n++] = sz;
	return p;
}

void dma_free_coherent(struct device *d, size_t sz, void *p, dma_addr_t da)
{
	(void)d; (void)sz;
	g_coherent_free_count++;
	dma_region_unregister((u64)da);
	free(p);
}

int dma_mmap_coherent(struct device *d, struct vm_area_struct *v, void *c, dma_addr_t da, size_t s)
{ (void)d; (void)v; (void)c; (void)da; (void)s; return 0; }
void dma_sync_single_for_device(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
void dma_sync_single_for_cpu(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
int dma_set_mask_and_coherent(struct device *d, u64 m) { (void)d; (void)m; return 0; }

int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; }
unsigned long pci_resource_flags(struct pci_dev *p, int b) { (void)p; (void)b; return IORESOURCE_MEM; }
resource_size_t pci_resource_len(struct pci_dev *p, int b) { (void)p; (void)b; return NPU_PCI_BAR0_MAP_SIZE; }
int pci_request_region(struct pci_dev *p, int b, const char *n) { (void)p; (void)b; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int b) { (void)p; (void)b; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p) { (void)p; g_pci_clear_master_calls++; }
int pci_read_config_word(const struct pci_dev *p, int where, u16 *val)
{ (void)p; (void)where; *val = 0x0006u; return 0; }
void __iomem *pci_iomap(struct pci_dev *p, int b, unsigned long m)
{ (void)p; (void)b; (void)m; return (void __iomem *)g_bar0_words; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
void pci_set_drvdata(struct pci_dev *p, void *d) { p->dev.drvdata = d; }
void *pci_get_drvdata(struct pci_dev *p) { return p->dev.drvdata; }
const char *pci_name(const struct pci_dev *p) { (void)p; return "0000:1f:00.0"; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return g_pci_present; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int a, unsigned int b, unsigned int f)
{ (void)p; (void)a; (void)b; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int n) { (void)p; (void)n; return 42; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *d)
{ (void)irq; (void)f; (void)n; g_isr = h; g_isr_dev = d; return 0; }
void free_irq(unsigned int irq, void *d) { (void)irq; (void)d; g_isr = NULL; }

/* ---- Test Helpers --------------------------------------------------------------------------- */
static void reset_user_pages(void)
{
	for (u32 i = 0u; i < SIM_NUM_USER_PAGES; ++i) {
		memset(&g_user_pages[i], 0, sizeof(g_user_pages[i]));
		g_user_pages[i].present  = true;
		g_user_pages[i].writable = true;
		g_user_pages[i].dma_addr = USER_DMA_BASE + ((u64)i << PAGE_SHIFT);
	}
	g_total_pinned_pages = 0;
	g_gup_calls = 0;
	g_last_gup_flags = 0u;
	g_unpin_calls = 0;
	g_unpin_dirty_calls = 0;
	g_fail_access_ok = 0;
	g_swiotlb_sim = 0;
	g_force_coalesced_base = 0ULL;
	g_swiotlb_next_dma = 0x80000000ULL;
	g_dma_skip_cpu_sync_unmaps = 0;
}

static u8 *user_buf_ptr(u32 start_page, u32 off)
{
	u32 p = start_page + (off >> PAGE_SHIFT);
	u32 o = off & (PAGE_SIZE - 1u);
	return &g_user_pages[p].page.data[o];
}

static unsigned long user_va(u32 start_page, u32 off)
{
	return SIM_USER_VA_BASE + ((unsigned long)start_page << PAGE_SHIFT) + (unsigned long)off;
}

static void fill_user_pattern(u32 start_page, u32 off, u32 len, u8 seed)
{
	for (u32 i = 0u; i < len; ++i)
		*user_buf_ptr(start_page, off + i) = (u8)((seed + i * 37u + (i >> 8) * 13u) & 0xFFu);
}

static void fill_user_const(u32 start_page, u32 off, u32 len, u8 val)
{
	for (u32 i = 0u; i < len; ++i)
		*user_buf_ptr(start_page, off + i) = val;
}

static bool verify_user_pattern(u32 start_page, u32 off, u32 len, u8 seed)
{
	for (u32 i = 0u; i < len; ++i) {
		u8 exp = (u8)((seed + i * 37u + (i >> 8) * 13u) & 0xFFu);
		if (*user_buf_ptr(start_page, off + i) != exp)
			return false;
	}
	return true;
}

static bool verify_user_const(u32 start_page, u32 off, u32 len, u8 val)
{
	for (u32 i = 0u; i < len; ++i) {
		if (*user_buf_ptr(start_page, off + i) != val)
			return false;
	}
	return true;
}

static bool verify_vram_pattern(u64 vram_off, u32 len, u8 seed)
{
	for (u32 i = 0u; i < len; ++i) {
		u8 exp = (u8)((seed + i * 37u + (i >> 8) * 13u) & 0xFFu);
		if (g_vram[vram_off + i] != exp)
			return false;
	}
	return true;
}

static bool verify_vram_const(u64 vram_off, u32 len, u8 val)
{
	for (u32 i = 0u; i < len; ++i) {
		if (g_vram[vram_off + i] != val)
			return false;
	}
	return true;
}

static struct npu_file *open_test_file(struct npu_dev *nd)
{
	struct npu_file *nf = (struct npu_file *)calloc(1, sizeof(*nf));

	kref_init(&nf->refcount);
	nf->nd = nd;
	kref_get(&nd->refcount);
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	return nf;
}

static void close_test_file(struct npu_file *nf)
{
	npu_mem_release_file(nf);
	npu_file_put(nf);
}

static long do_bo_create(struct npu_file *nf, u64 size, u32 flags, u32 *handle_out)
{
	struct npu_ioc_bo_create ioc;
	long rc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.size       = size;
	ioc.flags      = flags;
	ioc.space_hint = LITENPU_SPACE_WEIGHTS;
	rc = npu_ioctl_bo_create_v4(nf, (unsigned long)&ioc);
	if (rc == 0 && handle_out)
		*handle_out = ioc.handle;
	return rc;
}

static long do_bo_destroy(struct npu_file *nf, u32 handle)
{
	struct npu_ioc_bo_destroy ioc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.handle = handle;
	return npu_ioctl_bo_destroy(nf, (unsigned long)&ioc);
}

static long do_bo_write(struct npu_file *nf, u32 handle, u64 bo_off,
			unsigned long uptr, u64 size)
{
	struct npu_ioc_bo_rw ioc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version = NPU_UAPI_ABI_VERSION;
	ioc.struct_size = (u32)sizeof(ioc);
	ioc.bo_handle   = handle;
	ioc.bo_offset   = bo_off;
	ioc.user_ptr    = (u64)uptr;
	ioc.size        = size;
	return npu_ioctl_bo_write(nf, (unsigned long)&ioc);
}

static long do_bo_read(struct npu_file *nf, u32 handle, u64 bo_off,
		       unsigned long uptr, u64 size)
{
	struct npu_ioc_bo_rw ioc;

	memset(&ioc, 0, sizeof(ioc));
	ioc.abi_version = NPU_UAPI_ABI_VERSION;
	ioc.struct_size = (u32)sizeof(ioc);
	ioc.bo_handle   = handle;
	ioc.bo_offset   = bo_off;
	ioc.user_ptr    = (u64)uptr;
	ioc.size        = size;
	return npu_ioctl_bo_read(nf, (unsigned long)&ioc);
}

static struct npu_bo *find_bo(struct npu_file *nf, u32 handle)
{
	int err = 0;
	struct npu_bo *bo = npu_bo_lookup_get(nf, handle, &err);

	if (bo)
		npu_bo_put(bo);
	return bo;
}

/* Globals for in-flight busy callback test */
static struct npu_file *g_cb_nf;
static u32 g_cb_handle;
static long g_cb_destroy_rc;
static long g_cb_write_rc;
static long g_cb_read_rc;
static int g_cb_ran;

static void inflight_busy_probe_cb(void)
{
	g_cb_ran++;
	g_cb_destroy_rc = do_bo_destroy(g_cb_nf, g_cb_handle);
	g_cb_write_rc   = do_bo_write(g_cb_nf, g_cb_handle, 0ULL, user_va(0u, 0u), 64ULL);
	g_cb_read_rc    = do_bo_read(g_cb_nf, g_cb_handle, 0ULL, user_va(1u, 0u), 64ULL);
}

static void init_bar0_ready(void)
{
	memset(g_bar0_words, 0, sizeof(g_bar0_words));
	g_bar0_words[NPU_PCI_CTRL_SCRATCH / 4u] = NPU_PCI_BOOT_MAGIC_READY;
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS0) / 4u] =
		(LITENPU_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
		(8u << LITENPU_CAPS0_SIMD_K_SHIFT) |
		(8u << LITENPU_CAPS0_LANES_N_SHIFT) |
		(16u << LITENPU_CAPS0_DMA_BYTES_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS1) / 4u] =
		(16u << LITENPU_CAPS1_TILE_M_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_N_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_K_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_TOPOLOGY_INFO) / 4u] =
		LITENPU_TOPOLOGY_MEM_LOCAL_BIT | (48u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_LO) / 4u] = (u32)SIM_VRAM_CAP_BYTES;
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_HI) / 4u] = (u32)(SIM_VRAM_CAP_BYTES >> 32);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CMDQ_STATUS) / 4u]   = LITENPU_CMDQ_STATUS_IDLE;
}

int main(void)
{
	struct pci_dev pdev;
	const struct pci_device_id id = { PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X4) };
	struct npu_dev *nd;
	struct npu_pci_priv *priv;
	struct npu_file *nf;
	u32 h_dev = 0u;
	u32 h_host = 0u;
	int rc;

	g_vram        = (u8 *)calloc(1, SIM_VRAM_REAL_BYTES);
	g_user_pages  = (struct sim_user_page *)calloc(SIM_NUM_USER_PAGES, sizeof(*g_user_pages));
	g_dma_regions = (struct dma_region *)calloc(MAX_DMA_REGIONS, sizeof(*g_dma_regions));
	if (!g_vram || !g_user_pages || !g_dma_regions)
		return 2;

	memset(&pdev, 0, sizeof(pdev));
	init_bar0_ready();
	reset_user_pages();
	reset_xfer_audit();
	dma_addr_bits = 64u;

	rc = npu_pci_probe(&pdev, &id);
	nd = (struct npu_dev *)pci_get_drvdata(&pdev);
	priv = nd ? (struct npu_pci_priv *)nd->bus_priv : NULL;
	CHECK("pci_probe_ok",
	      rc == 0 && nd != NULL && priv != NULL &&
	      nd->transport->bo_write_from_user != NULL &&
	      nd->transport->bo_read_to_user != NULL &&
	      nd->transport->bo_import_userptr == NULL &&
	      g_coherent_alloc_count == 2 &&
	      g_coherent_alloc_sizes[0] == PAGE_SIZE &&
	      g_coherent_alloc_sizes[1] == PAGE_SIZE);

	nf = open_test_file(nd);

	/* ---- T1: DEVICE_ONLY PCIe VRAM BO full lifecycle & UAPI v4 contracts ---------------- */
	memset(g_vram, 0xEE, 65536u);
	rc = (int)do_bo_create(nf, 16384ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev);
	{
		struct npu_bo *bo = find_bo(nf, h_dev);
		CHECK("t1_device_only_create_and_scrub_ok",
		      rc == 0 && h_dev != 0u && bo != NULL && bo->kvaddr == NULL &&
		      bo->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
		      verify_vram_const(bo->dev_addr, 16384u, 0u));

		/* BO_QUERY metadata without leaking physical/kernel addresses */
		struct npu_ioc_bo_query q;
		memset(&q, 0, sizeof(q));
		q.abi_version = NPU_UAPI_ABI_VERSION;
		q.struct_size = (u32)sizeof(q);
		q.bo_handle   = h_dev;
		CHECK("t1_device_only_query_ok",
		      npu_ioctl_bo_query(nf, (unsigned long)&q) == 0 &&
		      q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
		      q.size == 16384ULL && q.alloc_size == 16384ULL &&
		      q.can_mmap == 0u && q.can_sync == 0u &&
		      q.reserved[0] == 0u && q.reserved[1] == 0u);

		/* BO_MAP, BO_SYNC, BO_IMPORT_USERPTR rejections */
		struct npu_ioc_bo_map m = { .handle = h_dev };
		struct npu_ioc_bo_sync s = { .handle = h_dev, .dir = NPU_BO_SYNC_TO_DEVICE };
		struct npu_ioc_bo_import_userptr uimp;
		memset(&uimp, 0, sizeof(uimp));
		uimp.abi_version = NPU_UAPI_ABI_VERSION;
		uimp.struct_size = (u32)sizeof(uimp);
		uimp.user_ptr    = user_va(0u, 0u);
		uimp.size        = 4096ULL;
		uimp.usage       = LITENPU_SPACE_WEIGHTS;
		CHECK("t1_device_only_map_sync_userptr_rejected",
		      npu_ioctl_bo_map(nf, (unsigned long)&m) == -EINVAL &&
		      npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == -EOPNOTSUPP &&
		      npu_ioctl_bo_import_userptr(nf, (unsigned long)&uimp) == -EOPNOTSUPP);

		/* BO_WRITE from read-only user pages (FOLL_WRITE must be 0!) */
		reset_user_pages();
		reset_xfer_audit();
		fill_user_pattern(0u, 0u, 16384u, 0x11u);
		for (u32 p = 0u; p < 4u; ++p)
			g_user_pages[p].writable = false;
		u64 h2c_before = (u64)atomic64_read(&priv->h2c_bytes);
		rc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 16384ULL);
		u64 h2c_after = (u64)atomic64_read(&priv->h2c_bytes);
		CHECK("t1_device_only_write_ro_pages_ok",
		      rc == 0 && (g_last_gup_flags & FOLL_WRITE) == 0u &&
		      g_h2c_batches == 1u && g_max_h2c_chunks == 4u &&
		      g_bad_desc_count == 0u &&
		      (h2c_after - h2c_before) == 16384ULL &&
		      verify_vram_pattern(bo->dev_addr, 16384u, 0x11u) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && g_kmap_live == 0 &&
		      bo->dma_pin_count == 0u);

		/* BO_READ into read-only user pages must fail with -EFAULT and 0 DMA / 0 leaks */
		reset_xfer_audit();
		rc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		CHECK("t1_device_only_read_ro_rejected_efault",
		      rc == -EFAULT && (g_last_gup_flags & FOLL_WRITE) != 0u &&
		      g_c2h_batches == 0u && g_total_pinned_pages == 0 &&
		      g_sg_live == 0 && g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);

		/* BO_READ into writable user pages -> bit-exact roundtrip + dirty mark */
		reset_xfer_audit();
		fill_user_const(4u, 0u, 16384u, 0x77u);
		u64 c2h_before = (u64)atomic64_read(&priv->c2h_bytes);
		rc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(4u, 0u), 16384ULL);
		u64 c2h_after = (u64)atomic64_read(&priv->c2h_bytes);
		CHECK("t1_device_only_read_roundtrip_ok",
		      rc == 0 && (g_last_gup_flags & FOLL_WRITE) != 0u &&
		      g_c2h_batches == 1u && g_max_c2h_chunks == 4u &&
		      g_bad_desc_count == 0u &&
		      (c2h_after - c2h_before) == 16384ULL &&
		      verify_user_pattern(4u, 0u, 16384u, 0x11u) &&
		      g_user_pages[4].dirty_count == 1 && g_user_pages[7].dirty_count == 1 &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && g_kmap_live == 0 &&
		      bo->dma_pin_count == 0u);
	}
	CHECK("t1_device_only_destroy_ok",
	      do_bo_destroy(nf, h_dev) == 0 && nd->mem_free_bytes == SIM_VRAM_CAP_BYTES);
	h_dev = 0u;

	/* ---- T2: HOST_VISIBLE (HOST_RW) PCIe BO BO_WRITE / BO_READ consistency -------------- */
	rc = (int)do_bo_create(nf, 8192ULL, NPU_BO_FLAG_HOST_RW, &h_host);
	{
		struct npu_bo *hbo = find_bo(nf, h_host);
		struct npu_pci_bo_ext *ext = hbo ? (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(hbo)) : NULL;

		CHECK("t2_host_visible_create_ok",
		      rc == 0 && hbo != NULL && ext != NULL && ext->n_pages == 2u);

		reset_user_pages();
		reset_xfer_audit();
		/* Seed full 8 KiB with 0xA5 via BO_WRITE, then overwrite unaligned interior [5..18) */
		fill_user_const(0u, 0u, 8192u, 0xA5u);
		g_user_pages[0].writable = false;
		g_user_pages[1].writable = false;
		rc = (int)do_bo_write(nf, h_host, 0ULL, user_va(0u, 0u), 8192ULL);
		CHECK("t2_host_visible_write_ro_full_ok",
		      rc == 0 && (g_last_gup_flags & FOLL_WRITE) == 0u &&
		      verify_vram_const(hbo->dev_addr, 8192u, 0xA5u) &&
		      ext->pages[0]->data[0] == 0xA5u && ext->pages[1]->data[4095] == 0xA5u);

		fill_user_pattern(2u, 3u, 13u, 0x42u);
		rc = (int)do_bo_write(nf, h_host, 5ULL, user_va(2u, 3u), 13ULL);
		bool ext_match = (memcmp(ext->pages[0]->data + 5, user_buf_ptr(2u, 3u), 13u) == 0 &&
				  ext->pages[0]->data[4] == 0xA5u && ext->pages[0]->data[18] == 0xA5u);
		CHECK("t2_host_visible_partial_write_sync_ok",
		      rc == 0 && ext_match &&
		      verify_vram_const(hbo->dev_addr, 5u, 0xA5u) &&
		      verify_vram_pattern(hbo->dev_addr + 5u, 13u, 0x42u) &&
		      verify_vram_const(hbo->dev_addr + 18u, 64u, 0xA5u) &&
		      g_bad_desc_count == 0u && g_total_pinned_pages == 0);

		fill_user_const(3u, 0u, 64u, 0x5Au);
		rc = (int)do_bo_read(nf, h_host, 5ULL, user_va(3u, 7u), 13ULL);
		CHECK("t2_host_visible_partial_read_ok",
		      rc == 0 && verify_user_const(3u, 0u, 7u, 0x5Au) &&
		      verify_user_pattern(3u, 7u, 13u, 0x42u) &&
		      verify_user_const(3u, 20u, 44u, 0x5Au) &&
		      g_user_pages[3].dirty_count == 1 && g_total_pinned_pages == 0 &&
		      hbo->dma_pin_count == 0u);

		/* HOST_VISIBLE BO_READ into read-only user page rejected */
		g_user_pages[4].writable = false;
		CHECK("t2_host_visible_read_ro_rejected",
		      do_bo_read(nf, h_host, 0ULL, user_va(4u, 0u), 64ULL) == -EFAULT &&
		      g_total_pinned_pages == 0 && hbo->dma_pin_count == 0u);
	}
	CHECK("t2_host_visible_destroy_ok", do_bo_destroy(nf, h_host) == 0);
	h_host = 0u;

	/* ---- T3: Unaligned 1..15 B Partial Beats (bo_offset % 16 != 0 & user_ptr % 16 != 0) - */
	rc = (int)do_bo_create(nf, 16384ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev);
	{
		struct npu_bo *bo = find_bo(nf, h_dev);
		u64 base = bo->dev_addr;

		/* T3a: Single interior 1..15B slice (bo_offset=5, size=3; bo_offset=15, size=1) */
		reset_user_pages();
		reset_xfer_audit();
		memset(g_vram + base, 0xA5, 16384u);
		fill_user_const(0u, 0u, 64u, 0x33u);
		fill_user_pattern(0u, 9u, 3u, 0x71u);
		rc = (int)do_bo_write(nf, h_dev, 5ULL, user_va(0u, 9u), 3ULL);
		fill_user_const(1u, 0u, 64u, 0x5Au);
		int rc2 = (int)do_bo_read(nf, h_dev, 5ULL, user_va(1u, 11u), 3ULL);
		CHECK("t3a_interior_3b_partial_beat_sentinels_ok",
		      rc == 0 && rc2 == 0 && g_bad_desc_count == 0u &&
		      verify_vram_const(base, 5u, 0xA5u) &&
		      verify_vram_pattern(base + 5u, 3u, 0x71u) &&
		      verify_vram_const(base + 8u, 56u, 0xA5u) &&
		      verify_user_const(1u, 0u, 11u, 0x5Au) &&
		      verify_user_pattern(1u, 11u, 3u, 0x71u) &&
		      verify_user_const(1u, 14u, 50u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* T3b: Beat-straddling 2B transfer (bo_offset=15, size=2 -> head=1B + tail=1B) */
		reset_xfer_audit();
		memset(g_vram + base, 0xA5, 64u);
		fill_user_pattern(0u, 2u, 2u, 0x99u);
		rc = (int)do_bo_write(nf, h_dev, 15ULL, user_va(0u, 2u), 2ULL);
		fill_user_const(1u, 0u, 64u, 0x5Au);
		rc2 = (int)do_bo_read(nf, h_dev, 15ULL, user_va(1u, 13u), 2ULL);
		CHECK("t3b_beat_straddle_2b_ok",
		      rc == 0 && rc2 == 0 && g_bad_desc_count == 0u &&
		      verify_vram_const(base, 15u, 0xA5u) &&
		      verify_vram_pattern(base + 15u, 2u, 0x99u) &&
		      verify_vram_const(base + 17u, 47u, 0xA5u) &&
		      verify_user_const(1u, 0u, 13u, 0x5Au) &&
		      verify_user_pattern(1u, 13u, 2u, 0x99u) &&
		      verify_user_const(1u, 15u, 49u, 0x5Au));

		/* T3c: Same-phase misaligned head+mid+tail (bo_offset=5, user_ptr=+5, size=8192) */
		reset_xfer_audit();
		memset(g_vram + base, 0xA5, 16384u);
		fill_user_pattern(0u, 5u, 8192u, 0x23u);
		rc = (int)do_bo_write(nf, h_dev, 5ULL, user_va(0u, 5u), 8192ULL);
		/* Direct SG mid uses 1 batch of 2 chunks (4080 + 4096) + 2 partial RMW beats = 3 H2C batches */
		bool write_direct_ok = (rc == 0 && g_h2c_batches == 3u && g_max_h2c_chunks == 2u &&
					g_bad_desc_count == 0u &&
					verify_vram_const(base, 5u, 0xA5u) &&
					verify_vram_pattern(base + 5u, 8192u, 0x23u) &&
					verify_vram_const(base + 8197u, 128u, 0xA5u));
		reset_xfer_audit();
		fill_user_const(10u, 0u, 12288u, 0x5Au);
		rc2 = (int)do_bo_read(nf, h_dev, 5ULL, user_va(10u, 5u), 8192ULL);
		CHECK("t3c_same_phase_direct_sg_head_mid_tail_ok",
		      write_direct_ok && rc2 == 0 && g_c2h_batches == 3u &&
		      g_max_c2h_chunks == 2u && g_bad_desc_count == 0u &&
		      verify_user_const(10u, 0u, 5u, 0x5Au) &&
		      verify_user_pattern(10u, 5u, 8192u, 0x23u) &&
		      verify_user_const(10u, 8197u, 64u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* T3d: Different-phase misaligned (bo_offset=7, user_ptr=+2, size=5000) -> coherent staging */
		reset_xfer_audit();
		memset(g_vram + base, 0xA5, 16384u);
		fill_user_pattern(0u, 2u, 5000u, 0x67u);
		rc = (int)do_bo_write(nf, h_dev, 7ULL, user_va(0u, 2u), 5000ULL);
		fill_user_const(10u, 0u, 8192u, 0x5Au);
		rc2 = (int)do_bo_read(nf, h_dev, 7ULL, user_va(10u, 11u), 5000ULL);
		CHECK("t3d_diff_phase_staged_head_mid_tail_ok",
		      rc == 0 && rc2 == 0 && g_bad_desc_count == 0u &&
		      verify_vram_const(base, 7u, 0xA5u) &&
		      verify_vram_pattern(base + 7u, 5000u, 0x67u) &&
		      verify_vram_const(base + 5007u, 128u, 0xA5u) &&
		      verify_user_const(10u, 0u, 11u, 0x5Au) &&
		      verify_user_pattern(10u, 11u, 5000u, 0x67u) &&
		      verify_user_const(10u, 5011u, 128u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* T3e: Page-boundary-crossing partial beat (head 11B spans page0[4093..4096)+page1[0..8)) */
		reset_xfer_audit();
		memset(g_vram + base, 0xA5, 256u);
		fill_user_const(0u, 4080u, 64u, 0x33u);
		fill_user_pattern(0u, 4093u, 20u, 0xB3u);
		rc = (int)do_bo_write(nf, h_dev, 5ULL, user_va(0u, 4093u), 20ULL);
		fill_user_const(4u, 4080u, 64u, 0x5Au);
		rc2 = (int)do_bo_read(nf, h_dev, 5ULL, user_va(4u, 4093u), 20ULL);
		CHECK("t3e_page_crossing_partial_beat_ok",
		      rc == 0 && rc2 == 0 && g_bad_desc_count == 0u &&
		      verify_vram_const(base, 5u, 0xA5u) &&
		      verify_vram_pattern(base + 5u, 20u, 0xB3u) &&
		      verify_vram_const(base + 25u, 64u, 0xA5u) &&
		      verify_user_const(4u, 4080u, 13u, 0x5Au) &&
		      verify_user_pattern(4u, 4093u, 20u, 0xB3u) &&
		      verify_user_const(4u, 4113u, 31u, 0x5Au));

		/* T3f: SWIOTLB poison test — C2H direct mid + head/tail must never be clobbered by unmap */
		reset_user_pages();
		reset_xfer_audit();
		g_swiotlb_sim = 1;
		memset(g_vram + base, 0xA5, 16384u);
		fill_user_pattern(0u, 5u, 8192u, 0xC1u);
		rc = (int)do_bo_write(nf, h_dev, 5ULL, user_va(0u, 5u), 8192ULL);
		fill_user_const(10u, 0u, 12288u, 0x5Au);
		rc2 = (int)do_bo_read(nf, h_dev, 5ULL, user_va(10u, 5u), 8192ULL);
		/* Also verify misaligned SWIOTLB read skips CPU sync on unused SG unmap */
		g_dma_skip_cpu_sync_unmaps = 0;
		fill_user_const(20u, 0u, 12288u, 0x5Au);
		int rc3 = (int)do_bo_read(nf, h_dev, 5ULL, user_va(20u, 2u), 8192ULL);
		g_swiotlb_sim = 0;
		CHECK("t3f_swiotlb_c2h_no_clobber_ok",
		      rc == 0 && rc2 == 0 && rc3 == 0 && g_bad_desc_count == 0u &&
		      g_dma_skip_cpu_sync_unmaps >= 1 &&
		      verify_user_const(10u, 0u, 5u, 0x5Au) &&
		      verify_user_pattern(10u, 5u, 8192u, 0xC1u) &&
		      verify_user_const(10u, 8197u, 64u, 0x5Au) &&
		      verify_user_const(20u, 0u, 2u, 0x5Au) &&
		      verify_user_pattern(20u, 2u, 8192u, 0xC1u) &&
		      verify_user_const(20u, 8194u, 64u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);
	}
	CHECK("t3_cleanup_bo_ok", do_bo_destroy(nf, h_dev) == 0);
	h_dev = 0u;

	/* T3g: Non-16B-aligned BO total size (bo->size = 37, alloc_size = 64) */
	rc = (int)do_bo_create(nf, 37ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev);
	{
		struct npu_bo *bo = find_bo(nf, h_dev);
		reset_user_pages();
		reset_xfer_audit();
		fill_user_pattern(0u, 0u, 37u, 0x55u);
		int wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 37ULL);
		fill_user_const(1u, 0u, 64u, 0x5Au);
		int rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(1u, 0u), 37ULL);
		CHECK("t3g_non16b_bo_size_37b_ok",
		      rc == 0 && wrc == 0 && rrc == 0 && g_bad_desc_count == 0u &&
		      bo->alloc_size == 64ULL &&
		      verify_vram_pattern(bo->dev_addr, 37u, 0x55u) &&
		      verify_vram_const(bo->dev_addr + 37u, 27u, 0u) &&
		      verify_user_pattern(1u, 0u, 37u, 0x55u) &&
		      verify_user_const(1u, 37u, 27u, 0x5Au));
	}
	do_bo_destroy(nf, h_dev);
	h_dev = 0u;

	/* ---- T4: Cross-4KiB Boundary & Multi-Batch (> 1 MiB) + Coalesced IOMMU SG ----------- */
	rc = (int)do_bo_create(nf, 2621440ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev); /* 2.5 MiB */
	{
		struct npu_bo *bo = find_bo(nf, h_dev);
		u32 xfer_len = (2u * 1024u * 1024u) + (128u * 1024u); /* 544 pages = 2.125 MiB */

		reset_user_pages();
		reset_xfer_audit();
		priv->dma_max_transfer_bytes = 0ULL;
		s64 reloads_before = atomic64_read(&priv->dma_table_reloads);
		fill_user_pattern(0u, 0u, xfer_len, 0x1Du);
		int wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), (u64)xfer_len);
		s64 reloads_after = atomic64_read(&priv->dma_table_reloads);
		bool h2c_mb_ok = (wrc == 0 && g_h2c_batches == 3u && g_max_h2c_chunks == 256u &&
				  g_total_h2c_descs == 544ULL && g_bad_desc_count == 0u &&
				  (reloads_after - reloads_before) == 3 &&
				  priv->dma_max_transfer_bytes == (1024ULL * 1024ULL) &&
				  verify_vram_pattern(bo->dev_addr, xfer_len, 0x1Du));

		reset_xfer_audit();
		fill_user_const(0u, 0u, xfer_len, 0x00u);
		int rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(0u, 0u), (u64)xfer_len);
		CHECK("t4a_multibatch_gt_1mib_256chunks_4k_ok",
		      rc == 0 && h2c_mb_ok && rrc == 0 &&
		      g_c2h_batches == 3u && g_max_c2h_chunks == 256u &&
		      g_total_c2h_descs == 544ULL && g_bad_desc_count == 0u &&
		      verify_user_pattern(0u, 0u, xfer_len, 0x1Du) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* T4b: Multi-batch (>1 MiB) + unaligned head & tail (bo_offset=19, user_ptr=+19) */
		u32 unaligned_len = (1024u * 1024u) + 12345u;
		reset_xfer_audit();
		memset(g_vram + bo->dev_addr, 0xA5, 64u);
		memset(g_vram + bo->dev_addr + 19u + unaligned_len, 0xA5, 64u);
		fill_user_pattern(0u, 19u, unaligned_len, 0x8Eu);
		wrc = (int)do_bo_write(nf, h_dev, 19ULL, user_va(0u, 19u), (u64)unaligned_len);
		bool mb_unaligned_w = (wrc == 0 && g_max_h2c_chunks == 256u &&
				       g_bad_desc_count == 0u &&
				       verify_vram_const(bo->dev_addr, 19u, 0xA5u) &&
				       verify_vram_pattern(bo->dev_addr + 19u, unaligned_len, 0x8Eu) &&
				       verify_vram_const(bo->dev_addr + 19u + unaligned_len, 64u, 0xA5u));
		reset_xfer_audit();
		fill_user_const(400u, 0u, 64u, 0x5Au);
		fill_user_const(400u, 19u + unaligned_len, 64u, 0x5Au);
		rrc = (int)do_bo_read(nf, h_dev, 19ULL, user_va(400u, 19u), (u64)unaligned_len);
		CHECK("t4b_multibatch_gt_1mib_unaligned_head_tail_ok",
		      mb_unaligned_w && rrc == 0 && g_max_c2h_chunks == 256u &&
		      g_bad_desc_count == 0u &&
		      verify_user_const(400u, 0u, 19u, 0x5Au) &&
		      verify_user_pattern(400u, 19u, unaligned_len, 0x8Eu) &&
		      verify_user_const(400u, 19u + unaligned_len, 64u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* T4c: Coalesced IOMMU multi-page SG at non-4K-aligned 16B-aligned base 0x30000100 */
		reset_user_pages();
		reset_xfer_audit();
		g_force_coalesced_base = 0x30000100ULL;
		fill_user_pattern(0u, 0u, 16384u, 0xD4u);
		wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 16384ULL);
		/* 16384 B from +0x100 splits into 5 chunks: 3840 + 4096 + 4096 + 4096 + 256 */
		bool coal_w_ok = (wrc == 0 && g_h2c_batches == 1u && g_max_h2c_chunks == 5u &&
				  g_bad_desc_count == 0u &&
				  verify_vram_pattern(bo->dev_addr, 16384u, 0xD4u));
		reset_xfer_audit();
		fill_user_const(10u, 0u, 16384u, 0x00u);
		rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(10u, 0u), 16384ULL);
		g_force_coalesced_base = 0ULL;
		CHECK("t4c_coalesced_non4k_sg_split_4k_tlp_ok",
		      coal_w_ok && rrc == 0 && g_c2h_batches == 1u && g_max_c2h_chunks == 5u &&
		      g_bad_desc_count == 0u &&
		      verify_user_pattern(10u, 0u, 16384u, 0xD4u) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);
	}
	do_bo_destroy(nf, h_dev);
	h_dev = 0u;

	/* ---- T5: 32-Bit DMA Mask Enforcement (> 4 GiB, crossing 4 GiB, exact top, 64-bit) --- */
	rc = (int)do_bo_create(nf, 16384ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev);
	{
		struct npu_bo *bo = find_bo(nf, h_dev);

		reset_user_pages();
		reset_xfer_audit();
		priv->dma_addr_bits = 32u;
		g_user_pages[1].dma_addr = 0x100000000ULL; /* > 4 GiB */
		int wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 8192ULL);
		int rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(0u, 0u), 8192ULL);
		CHECK("t5a_32bit_mask_above_4g_eoverflow_zero_leak",
		      wrc == -EOVERFLOW && rrc == -EOVERFLOW &&
		      g_h2c_batches == 0u && g_c2h_batches == 0u &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);

		/* Crossing 4 GiB boundary (0xFFFFF800 + 4096) rejected with -EOVERFLOW */
		reset_user_pages();
		reset_xfer_audit();
		g_user_pages[0].dma_addr = 0xFFFFF800ULL;
		CHECK("t5b_32bit_mask_crossing_4g_eoverflow",
		      do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL) == -EOVERFLOW &&
		      g_h2c_batches == 0u && g_total_pinned_pages == 0 &&
		      g_sg_live == 0 && g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);

		/* Exact 32-bit boundary top (0xFFFFF000 + 4096) succeeds under 32-bit mask */
		reset_user_pages();
		reset_xfer_audit();
		g_user_pages[0].dma_addr = 0xFFFFF000ULL;
		g_user_pages[1].dma_addr = 0xFFFFE000ULL;
		fill_user_pattern(0u, 0u, 4096u, 0x3Au);
		wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(1u, 0u), 4096ULL);
		CHECK("t5c_32bit_mask_exact_top_ok",
		      wrc == 0 && rrc == 0 && g_bad_desc_count == 0u &&
		      verify_user_pattern(1u, 0u, 4096u, 0x3Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);

		/* Same > 4 GiB DMA address succeeds under 64-bit DMA mode with upper 32 bits intact */
		priv->dma_addr_bits = 64u;
		reset_user_pages();
		reset_xfer_audit();
		g_user_pages[0].dma_addr = 0x123450000ULL;
		g_user_pages[1].dma_addr = 0x234560000ULL;
		fill_user_pattern(0u, 0u, 4096u, 0x7Eu);
		wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(1u, 0u), 4096ULL);
		CHECK("t5d_64bit_dma_above_4g_ok",
		      wrc == 0 && rrc == 0 && g_bad_desc_count == 0u &&
		      g_last_h2c_first_addr == 0x123450000ULL &&
		      g_last_c2h_first_addr == 0x234560000ULL &&
		      verify_user_pattern(1u, 0u, 4096u, 0x7Eu) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_dma_mapped_live == 0);
	}

	/* ---- T6: DMA Timeout / Wedge Error Rollback (0 leaks) ------------------------------- */
	{
		struct npu_bo *bo = find_bo(nf, h_dev);

		/* T6a: H2C timeout with clean abort drain -> -ETIMEDOUT, not wedged, 0 leaks */
		reset_user_pages();
		reset_xfer_audit();
		g_fail_h2c_tmo = 1;
		int trc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		g_fail_h2c_tmo = 0;
		CHECK("t6a_h2c_timeout_rollback_zero_leak",
		      trc == -ETIMEDOUT && !priv->hw_wedged &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && g_kmap_live == 0 && bo->dma_pin_count == 0u);

		/* T6b: Immediate C2H partial-beat timeout -> -ETIMEDOUT, NOT marked dirty, buf untouched */
		reset_user_pages();
		reset_xfer_audit();
		fill_user_const(0u, 0u, 64u, 0x5Au);
		g_fail_c2h_tmo_after = 1;
		trc = (int)do_bo_read(nf, h_dev, 3ULL, user_va(0u, 0u), 7ULL);
		g_fail_c2h_tmo_after = 0;
		CHECK("t6b_c2h_partial_immediate_tmo_not_dirty_zero_leak",
		      trc == -ETIMEDOUT && g_user_pages[0].dirty_count == 0 &&
		      verify_user_const(0u, 0u, 64u, 0x5Au) &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);
	}
	do_bo_destroy(nf, h_dev);
	h_dev = 0u;

	/* T6c: Multi-batch C2H batch-2 timeout -> -ETIMEDOUT, batch 1 pages marked dirty, 0 leaks */
	rc = (int)do_bo_create(nf, 2097152ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev); /* 2 MiB */
	{
		struct npu_bo *bo = find_bo(nf, h_dev);

		reset_user_pages();
		reset_xfer_audit();
		g_fail_c2h_tmo_after = 2; /* Batch 1 (1 MiB) succeeds, Batch 2 times out */
		int trc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(0u, 0u), 1572864ULL);
		g_fail_c2h_tmo_after = 0;
		CHECK("t6c_c2h_batch2_timeout_dirty_and_zero_leak",
		      rc == 0 && trc == -ETIMEDOUT && g_c2h_batches == 2u &&
		      g_user_pages[0].dirty_count == 1 &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);

		/* T6d: Stuck engine wedge -> bus mastering fenced, hw_wedged=true, subsequent -> -EIO */
		reset_user_pages();
		reset_xfer_audit();
		int clear_before = g_pci_clear_master_calls;
		g_fail_h2c_tmo = 1;
		g_idle_delay_polls = (int)NPU_PCI_DMA0_IDLE_POLL_US + 10;
		trc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		g_fail_h2c_tmo = 0;
		g_idle_delay_polls = 0;
		int after_w = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		int after_r = (int)do_bo_read(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		CHECK("t6d_stuck_wedge_fenced_and_zero_leak",
		      trc == -ETIMEDOUT && priv->hw_wedged &&
		      g_pci_clear_master_calls > clear_before &&
		      after_w == -EIO && after_r == -EIO &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 &&
		      g_dma_mapped_live == 0 && bo->dma_pin_count == 0u);

		/* Clear simulated wedge for subsequent T7/T8 checks */
		WRITE_ONCE(priv->hw_wedged, false);
	}
	do_bo_destroy(nf, h_dev);
	h_dev = 0u;

	/* ---- T7: In-Flight H2C/C2H DMA & In-Flight HW Fence / BO_DESTROY -EBUSY ------------ */
	rc = (int)do_bo_create(nf, 8192ULL, NPU_BO_FLAG_DEVICE_ONLY, &h_dev);
	{
		struct npu_bo *bo = find_bo(nf, h_dev);

		reset_user_pages();
		reset_xfer_audit();
		fill_user_pattern(0u, 0u, 4096u, 0x91u);
		g_cb_nf = nf;
		g_cb_handle = h_dev;
		g_cb_ran = 0;
		g_cb_destroy_rc = g_cb_write_rc = g_cb_read_rc = 0;
		g_inflight_h2c_cb = inflight_busy_probe_cb;
		int wrc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		CHECK("t7a_inflight_h2c_blocks_destroy_and_rw_ebusy",
		      rc == 0 && wrc == 0 && g_cb_ran == 1 &&
		      g_cb_destroy_rc == -EBUSY && g_cb_write_rc == -EBUSY &&
		      g_cb_read_rc == -EBUSY && bo->dma_pin_count == 0u);

		g_cb_ran = 0;
		g_cb_destroy_rc = g_cb_write_rc = g_cb_read_rc = 0;
		g_inflight_c2h_cb = inflight_busy_probe_cb;
		int rrc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(1u, 0u), 4096ULL);
		CHECK("t7b_inflight_c2h_blocks_destroy_and_rw_ebusy",
		      rrc == 0 && g_cb_ran == 1 &&
		      g_cb_destroy_rc == -EBUSY && g_cb_write_rc == -EBUSY &&
		      g_cb_read_rc == -EBUSY &&
		      verify_user_pattern(1u, 0u, 4096u, 0x91u) &&
		      bo->dma_pin_count == 0u);

		/* Active HW fence referencing BO blocks BO_WRITE and BO_READ with -EBUSY */
		struct npu_fence_entry fe;
		memset(&fe, 0, sizeof(fe));
		INIT_LIST_HEAD(&fe.file_node);
		fe.num_bo_refs = 1u;
		fe.bo_refs = fe.inline_bo_refs;
		fe.inline_bo_refs[0].bo = bo;
		mutex_lock(&nd->obj_lock);
		list_add_tail(&fe.file_node, &nf->fence_list);
		mutex_unlock(&nd->obj_lock);

		reset_xfer_audit();
		int fw_rc = (int)do_bo_write(nf, h_dev, 0ULL, user_va(0u, 0u), 4096ULL);
		int fr_rc = (int)do_bo_read(nf, h_dev, 0ULL, user_va(1u, 0u), 4096ULL);
		CHECK("t7c_inflight_fence_blocks_bo_rw_ebusy",
		      fw_rc == -EBUSY && fr_rc == -EBUSY &&
		      g_h2c_batches == 0u && g_c2h_batches == 0u &&
		      g_total_pinned_pages == 0 && bo->dma_pin_count == 0u);

		mutex_lock(&nd->obj_lock);
		list_del_init(&fe.file_node);
		mutex_unlock(&nd->obj_lock);

		CHECK("t7d_after_fence_retire_rw_and_destroy_ok",
		      do_bo_read(nf, h_dev, 0ULL, user_va(2u, 0u), 4096ULL) == 0 &&
		      verify_user_pattern(2u, 0u, 4096u, 0x91u) &&
		      do_bo_destroy(nf, h_dev) == 0);
		h_dev = 0u;
	}

	/* ---- T8: Zero Regression on D1.8 Single 4 KiB Zero-Page Scrub (<= 256 Batches/256MiB) */
	{
		reset_xfer_audit();
		g_verify_scrub_mode   = 1;
		g_expected_zero_dma   = (u64)priv->zero_dma;
		g_scrub_expected_vpos = 0ULL;
		atomic64_set(&priv->scrub_batches, 0);
		atomic64_set(&priv->dma_table_reloads, 0);
		priv->dma_max_transfer_bytes = 0ULL;
		memset(g_vram, 0xCC, SIM_VRAM_REAL_BYTES);

		rc = npu_pci_scrub_vram(nd, priv, 0ULL, SIM_VRAM_CAP_BYTES);
		CHECK("t8_d18_single_4k_zero_page_scrub_256mib_ok",
		      rc == 0 &&
		      NPU_PCI_DMA_MAX_CHUNKS == 256u &&
		      NPU_PCI_ZERO_PAGE_SIZE == PAGE_SIZE &&
		      atomic64_read(&priv->scrub_batches) == 256 &&
		      atomic64_read(&priv->dma_table_reloads) == 256 &&
		      priv->dma_max_transfer_bytes == (1024ULL * 1024ULL) &&
		      g_max_h2c_chunks == 256u &&
		      g_total_h2c_descs == 65536ULL &&
		      g_bad_desc_count == 0u &&
		      g_scrub_zero_page_mismatch == 0u &&
		      g_scrub_nonzero_byte == 0u &&
		      g_scrub_vpos_mismatch == 0u &&
		      verify_vram_const(0ULL, SIM_VRAM_REAL_BYTES, 0u));
	}

	/* Clean teardown audit */
	close_test_file(nf);
	npu_pci_remove(&pdev);
	CHECK("teardown_zero_leaks",
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_dma_mapped_live == 0 && g_kmap_live == 0 &&
	      g_coherent_alloc_count == g_coherent_free_count);

	free(g_dma_regions);
	free(g_user_pages);
	free(g_vram);
	return g_fail ? 1 : 0;
}
'''


class TestD14cPcieBoRw(unittest.TestCase):
    """Stage 1 WP D1.4c PCIe BO_WRITE / BO_READ verification."""

    work: Path
    ext_shim: Path
    legacy_shim: Path
    cc: list[str]
    has_asan: bool

    @classmethod
    def setUpClass(cls) -> None:
        cc = _cc_argv()
        if cc is None:
            raise unittest.SkipTest("no C compiler available")
        cls.cc = cc

        base = get_build_dir() / "test_d1_4c_pcie_bo_rw"
        base.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix="run_", dir=str(base)))

        cls.ext_shim = cls.work / "ext_shim"
        cls.legacy_shim = cls.work / "legacy_shim"
        for shim_dir, kshim_text in (
            (cls.ext_shim, _build_extended_kshim()),
            (cls.legacy_shim, KSHIM_H),
        ):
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

        probe_c = cls.work / "asan_probe.c"
        probe_bin = cls.work / "asan_probe"
        probe_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        pr = _run(cls.cc + ["-fsanitize=address,undefined", str(probe_c), "-o", str(probe_bin)])
        cls.has_asan = pr.returncode == 0

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "work") and cls.work.exists():
            shutil.rmtree(cls.work, ignore_errors=True)

    @staticmethod
    def _kflags(shim_dir: Path) -> list[str]:
        return [
            "-D__KERNEL__",
            "-DLITENPU_FREESTANDING=1",
            "-DLITENPU_ENABLE_PCI_BUS=1",
            "-DCONFIG_PCI=1",
            "-DLITENPU_DEFAULT_MAX_DEVICES=1",
            "-DLITENPU_DEFAULT_BO_SLOTS=4",
            "-DLITENPU_DEFAULT_JOB_SLOTS=4",
            "-DLITENPU_DEFERRED_QUEUE_CAP=1",
            "-DLITENPU_DEFERRED_DESC_CAP=0",
            f"-I{shim_dir}",
            f"-I{KDIR / 'include'}",
            f"-I{KDIR / 'core'}",
            f"-I{KDIR}",
            f"-I{REPO_ROOT / 'driver' / 'include'}",
            f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{REPO_ROOT / 'driver' / 'common'}",
        ]

    def test_pcie_bo_rw_full_matrix(self) -> None:
        """ASAN+UBSAN execution of real npu_pci.c + npu_mem.c + npu_ops.c + npu_main.c."""
        san = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if self.has_asan else []
        harness_c = self.work / "d14c_harness.c"
        harness_c.write_text(D14C_HARNESS_C, encoding="utf-8")

        common_flags = [
            "-std=gnu99",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-format",
            *san,
            *self._kflags(self.ext_shim),
        ]

        # Compile core kernel translation units separately, plus the PCIe bus harness.
        sources = [
            ("npu_mem.o", KDIR / "core" / "npu_mem.c"),
            ("npu_ops.o", KDIR / "core" / "npu_ops.c"),
            ("npu_main.o", KDIR / "core" / "npu_main.c"),
            ("d14c_harness.o", harness_c),
        ]
        objs: list[str] = []
        for obj_name, src_path in sources:
            obj_path = self.work / obj_name
            r = _run(self.cc + common_flags + ["-c", str(src_path), "-o", str(obj_path)])
            self.assertEqual(r.returncode, 0, f"compile failed ({src_path.name}):\n{r.stderr}")
            self.assertNotIn("warning:", r.stderr, f"compile warnings ({src_path.name}):\n{r.stderr}")
            objs.append(str(obj_path))

        exe = self.work / "d14c_harness"
        lr = _run(self.cc + san + objs + ["-o", str(exe)])
        self.assertEqual(lr.returncode, 0, f"link failed:\n{lr.stderr}")

        rr = _run([str(exe)])
        self.assertEqual(rr.returncode, 0, f"harness failed:\nstdout:\n{rr.stdout}\nstderr:\n{rr.stderr}")
        self.assertNotIn("FAIL", rr.stdout)

        expected = (
            "pci_probe_ok",
            "t1_device_only_create_and_scrub_ok",
            "t1_device_only_query_ok",
            "t1_device_only_map_sync_userptr_rejected",
            "t1_device_only_write_ro_pages_ok",
            "t1_device_only_read_ro_rejected_efault",
            "t1_device_only_read_roundtrip_ok",
            "t1_device_only_destroy_ok",
            "t2_host_visible_create_ok",
            "t2_host_visible_write_ro_full_ok",
            "t2_host_visible_partial_write_sync_ok",
            "t2_host_visible_partial_read_ok",
            "t2_host_visible_read_ro_rejected",
            "t2_host_visible_destroy_ok",
            "t3a_interior_3b_partial_beat_sentinels_ok",
            "t3b_beat_straddle_2b_ok",
            "t3c_same_phase_direct_sg_head_mid_tail_ok",
            "t3d_diff_phase_staged_head_mid_tail_ok",
            "t3e_page_crossing_partial_beat_ok",
            "t3f_swiotlb_c2h_no_clobber_ok",
            "t3_cleanup_bo_ok",
            "t3g_non16b_bo_size_37b_ok",
            "t4a_multibatch_gt_1mib_256chunks_4k_ok",
            "t4b_multibatch_gt_1mib_unaligned_head_tail_ok",
            "t4c_coalesced_non4k_sg_split_4k_tlp_ok",
            "t5a_32bit_mask_above_4g_eoverflow_zero_leak",
            "t5b_32bit_mask_crossing_4g_eoverflow",
            "t5c_32bit_mask_exact_top_ok",
            "t5d_64bit_dma_above_4g_ok",
            "t6a_h2c_timeout_rollback_zero_leak",
            "t6b_c2h_partial_immediate_tmo_not_dirty_zero_leak",
            "t6c_c2h_batch2_timeout_dirty_and_zero_leak",
            "t6d_stuck_wedge_fenced_and_zero_leak",
            "t7a_inflight_h2c_blocks_destroy_and_rw_ebusy",
            "t7b_inflight_c2h_blocks_destroy_and_rw_ebusy",
            "t7c_inflight_fence_blocks_bo_rw_ebusy",
            "t7d_after_fence_retire_rw_and_destroy_ok",
            "t8_d18_single_4k_zero_page_scrub_256mib_ok",
            "teardown_zero_leaks",
        )
        for name in expected:
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", rr.stdout)

    def test_legacy_kshim_syntax_clean(self) -> None:
        """Unmodified KSHIM_H standalone harnesses continue to compile bus/npu_pci.c cleanly."""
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
            + [str(KDIR / "bus" / "npu_pci.c")]
        )
        self.assertEqual(r.returncode, 0, f"legacy shim failed:\n{r.stderr}")
        self.assertNotIn("warning:", r.stderr, f"legacy shim warnings:\n{r.stderr}")

    def test_rv32_no_64bit_div_helpers(self) -> None:
        """RV32 ILP32 compile of bus/npu_pci.c emits zero 64-bit libgcc div/mod helpers."""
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

        obj = self.work / "npu_pci_rv32.o"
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
                str(KDIR / "bus" / "npu_pci.c"),
                "-o",
                str(obj),
            ]
        )
        self.assertEqual(r.returncode, 0, f"RV32 compile failed:\n{r.stderr}")
        self.assertNotIn("warning:", r.stderr, f"RV32 warnings:\n{r.stderr}")
        nm_r = _run([rv_nm, "-u", str(obj)])
        self.assertEqual(nm_r.returncode, 0, nm_r.stderr)
        forbidden = {"__udivdi3", "__umoddi3", "__divdi3", "__moddi3"}
        undefs = {tok.split()[-1] for tok in nm_r.stdout.splitlines() if tok.strip()}
        self.assertEqual(
            undefs & forbidden,
            set(),
            f"bus/npu_pci.c references forbidden RV32 64-bit div helpers: {undefs & forbidden}",
        )


if __name__ == "__main__":
    unittest.main()
