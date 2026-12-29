#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.4b-2: Shared-memory platform ``DEVICE_ONLY`` / ``HOST_VISIBLE``
synchronous kernel-bounce ``BO_WRITE`` / ``BO_READ`` and in-flight fence /
``BO_DESTROY`` ``-EBUSY`` verification tests.

Compiles the real ``driver/kernel/bus/npu_platform.c``, ``core/npu_mem.c``,
``core/npu_ops.c``, and ``core/npu_main.c`` under ASAN+UBSAN against an
extended host kernel shim (``KSHIM_HAS_USER_PAGES_API=1`` and
``KSHIM_HAS_PLAT_PFN_API=1``) exercising 100% of the real Linux kernel code
paths to verify:

  * Platform ``DEVICE_ONLY`` BO lifecycle & trust enforcement:
      - ``BO_CREATE`` with ``NPU_BO_FLAG_DEVICE_ONLY`` (64B-aligned),
        ``BO_MAP`` / ``mmap()`` rejected (``-EINVAL``), ``BO_SYNC`` rejected
        (``-EOPNOTSUPP``), and ``BO_QUERY`` reports
        ``memory_kind=DEVICE_ONLY, can_mmap=0, can_sync=0``.
      - ``BO_CREATE`` enforces strict ``HOST_RW`` XOR ``DEVICE_ONLY`` and
        rolls back quota cleanly on rejection.
  * Platform synchronous kernel-bounce ``BO_WRITE`` / ``BO_READ``:
      - Mapped reserved pool (``has_reserved_pool=true``, ``kvaddr != NULL``,
        ``dma_coherent=false``): full, partial, cross-page, and unaligned
        1..15 B head/tail roundtrips on both ``DEVICE_ONLY`` and
        ``HOST_VISIBLE`` BOs; exact sync hook ordering and arguments
        (``prep_for_device`` / ``dma_sync_single_for_device`` AFTER write,
        ``finish_for_cpu`` / ``dma_sync_single_for_cpu`` BEFORE read).
      - Coherent platform (``dma_coherent=true``) and ``dma_alloc_coherent``
        platform (``has_reserved_pool=false``, ``litex,npu-axi``): exact
        roundtrip with zero streaming ``dma_sync_single_*`` calls.
      - Unmapped ``DEVICE_ONLY`` backing pages (``kvaddr == NULL``,
        non-page-aligned 64B ``bo->phys_addr``): bounded
        ``npu_user_pages_pin()`` + ``kmap_local_page()`` +
        ``npu_user_pages_copy_*()`` bounce across full, partial, cross-page,
        1..15 B unaligned offsets, and multi-window (>1 MiB) transfers with
        strict LIFO kmap nesting (depth <= 2), conditional ``FOLL_WRITE``,
        dirty-marking on read unpin, and zero page/kmap/SG leaks.
  * In-flight HW fence & active DMA pin ``-EBUSY`` + zero-leak teardown:
      - Re-entrant ``BO_WRITE`` / ``BO_READ`` / ``BO_DESTROY`` during active
        platform transfer return ``-EBUSY``; subsequent ops succeed with
        ``dma_pin_count == 0``.
      - In-flight HW fence causes ``BO_WRITE`` / ``BO_READ`` to return
        ``-EBUSY`` without blocking unrelated BOs; once the fence completes,
        ``BO_WRITE`` / ``BO_READ`` / ``BO_DESTROY`` succeed with zero leaked
        refs or quota; fence kref-retention through ``BO_DESTROY`` is also
        verified.
  * Error path rollback matrix (zero ``dma_pin_count``, page, kmap, or quota
    leaks; zero partial corruption): ``-EFAULT`` (``access_ok``,
    ``copy_from_user`` / ``copy_to_user``, write-protected / unmapped user
    pages, ``kmap_local_page`` failure), OOB, overflow, ABI/reserved errors,
    invalid PFN (``-EOPNOTSUPP``), ``HOST_VISIBLE`` with ``kvaddr == NULL``,
    ``IMPORTED_USERPTR`` / ``IMPORTED_DMABUF`` (``-EOPNOTSUPP``), foreign/
    unknown handles, and sync hook errors.
  * Portability:
      - Unmodified legacy ``KSHIM_H`` syntax cleanliness across arch/version
        variants (default, ``-D__riscv``, ``-DCONFIG_RISCV_DMA_NONCOHERENT``,
        Linux 6.11+ ``void remove``).
      - RV32 ILP32 compile (``riscv64-unknown-elf-gcc``) of
        ``bus/npu_platform.c`` confirming zero 64-bit libgcc division helpers
        (``__udivdi3`` / ``__umoddi3`` / ``__divdi3`` / ``__moddi3``).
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

_EXTRA_PLAT_SHIM = r'''
/* D1.4b-2 extended kernel shim: real user-page + platform PFN APIs. */
#define KSHIM_HAS_USER_PAGES_API 1
#define KSHIM_HAS_PLAT_PFN_API   1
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
extern int kshim_pfn_valid(unsigned long pfn);
extern struct page *kshim_pfn_to_page(unsigned long pfn);
#define pfn_valid(pfn)   kshim_pfn_valid((pfn))
#define pfn_to_page(pfn) kshim_pfn_to_page((pfn))
'''


def _build_extended_kshim() -> str:
    """Patch KSHIM_H with injectable uaccess hooks and real user-page + PFN prototypes."""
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
    return patched.replace(end_guard, _EXTRA_PLAT_SHIM + "\n" + end_guard, 1)


D14B2_HARNESS_C = r'''/* ASAN+UBSAN host harness for Stage 1 WP D1.4b-2 on real
 * npu_mem.c + npu_ops.c + npu_main.c + bus/npu_platform.c.
 */
#define CONFIG_OF 1
#include "npu_mem.c"
#include "npu_ops.c"
#include "npu_main.c"
#include "bus/npu_platform.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Kernel boilerplate stubs needed by npu_main.c / npu_ops.c / npu_platform.c ------------- */
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv,
			     const char *fmt, ...)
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

/* Platform / OF / IRQ / MMIO stubs */
u32 readl(const void __iomem *p) { (void)p; return 0u; }
void writel(u32 v, void __iomem *p) { (void)v; (void)p; }
void *memremap(phys_addr_t offset, size_t size, unsigned long flags)
{ (void)offset; (void)size; (void)flags; return NULL; }
void memunmap(void *addr) { (void)addr; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *), unsigned long flags,
		const char *name, void *dev)
{ (void)irq; (void)h; (void)flags; (void)name; (void)dev; return 0; }
void free_irq(unsigned int irq, void *dev) { (void)irq; (void)dev; }
int platform_driver_register(struct platform_driver *d) { (void)d; return 0; }
void platform_driver_unregister(struct platform_driver *d) { (void)d; }
void *platform_get_drvdata(const struct platform_device *p) { (void)p; return NULL; }
void platform_set_drvdata(struct platform_device *p, void *d) { (void)p; (void)d; }
struct resource *platform_get_resource(struct platform_device *p, unsigned t, unsigned n)
{ (void)p; (void)t; (void)n; return NULL; }
void *devm_ioremap_resource(struct device *d, struct resource *r) { (void)d; (void)r; return NULL; }
int platform_get_irq_optional(struct platform_device *p, unsigned n) { (void)p; (void)n; return -ENXIO; }
struct device_node *of_parse_phandle(const struct device_node *np, const char *n, int i)
{ (void)np; (void)n; (void)i; return NULL; }
struct reserved_mem *of_reserved_mem_lookup(struct device_node *np) { (void)np; return NULL; }
void of_node_put(struct device_node *np) { (void)np; }
int of_device_is_compatible(const struct device_node *np, const char *c) { (void)np; (void)c; return 0; }
bool of_dma_is_coherent(struct device_node *np) { (void)np; return false; }
int of_property_read_u64(const struct device_node *np, const char *n, u64 *v)
{ (void)np; (void)n; (void)v; return -EINVAL; }
struct device_node *of_get_parent(const struct device_node *np) { (void)np; return NULL; }
const void *of_get_property(const struct device_node *np, const char *n, int *l)
{ (void)np; (void)n; (void)l; return NULL; }
int of_n_addr_cells(struct device_node *np) { (void)np; return 1; }
int of_n_size_cells(struct device_node *np) { (void)np; return 1; }
int dma_set_mask_and_coherent(struct device *d, u64 mask) { (void)d; (void)mask; return 0; }

/* Core queue / graph stubs */
long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { (void)nd; }
void npu_core_handle_irq(struct npu_dev *nd, u32 core_id) { (void)nd; (void)core_id; }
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

/* ---- Simulated DMA / Sync / User-Page / BO-Backing-Page Audit Engine ------------------------ */

#define SIM_USER_NUM_PAGES 272u /* > 1 MiB (256 pages) to test multi-window bounded bounce */
#define SIM_BO_NUM_PAGES   272u
#define SIM_USER_VA_BASE   0x10000000UL
#define SIM_BO_PFN_BASE    0x00080000UL
#define SIM_BO_PHYS_BASE   (((u64)SIM_BO_PFN_BASE) << PAGE_SHIFT)
#define SIM_DMA_PHYS_OFF   0x40000000ULL

struct sim_user_page {
	struct page page;
	bool        present;
	bool        writable;
	int         pin_count;
	int         dirty_count;
};

struct sim_bo_page {
	struct page page;
	bool        valid;
	int         flush_count;
};

static struct sim_user_page *g_user_pages;
static struct sim_bo_page   *g_bo_pages;

/* Pin / SG / kmap / LIFO accounting */
static int g_total_pinned_pages;
static int g_peak_pinned_pages;
static int g_gup_calls;
static unsigned int g_last_gup_flags;
static int g_sg_live;
static int g_kmap_live;
static int g_kmap_peak;
static const void *g_kmap_stack[16];
static int g_kmap_lifo_errors;
static int g_flush_dcache_calls;
static int g_bo_flush_dcache_calls;

/* dma_alloc_coherent / dma_sync_single_* accounting */
static int g_dma_alloc_live;
static dma_addr_t g_dma_next_handle = 0x04000000ULL;
static int g_sync_to_dev_calls;
static int g_sync_from_dev_calls;
static dma_addr_t g_last_sync_daddr;
static size_t g_last_sync_len;
static enum dma_data_direction g_last_sync_dir;

/* Event order log */
#define EV_COPY_FROM_USER 1
#define EV_COPY_TO_USER   2
#define EV_SYNC_TO_DEV    3
#define EV_SYNC_FROM_DEV  4
#define EV_PIN_USER       5
#define EV_KMAP_BO        6
static int g_ev_log[32];
static int g_ev_n;

static void ev_push(int ev)
{
	if (g_ev_n < 32)
		g_ev_log[g_ev_n++] = ev;
}

/* Fault injectors & re-entrancy hook */
static int g_fail_access_ok;
static int g_fail_copy_from_user_countdown;
static int g_fail_copy_to_user_countdown;
static int g_fail_kmap_countdown;
static int g_fail_spy_prep_rc;
static int g_fail_spy_finish_rc;
static int g_spy_prep_calls;
static int g_spy_finish_calls;

static bool g_reenter_armed;
static bool g_reenter_on_sync;
static struct npu_file *g_reenter_nf;
static u32 g_reenter_handle;
static struct npu_bo *g_reenter_bo;
static u32 g_reenter_pin_seen;
static long g_reenter_write_rc;
static long g_reenter_read_rc;
static long g_reenter_destroy_rc;

static void trigger_reenter_probe(void)
{
	struct npu_ioc_bo_destroy d;
	struct npu_ioc_bo_rw rw;
	u8 tmp[16];

	if (!g_reenter_armed || !g_reenter_nf || !g_reenter_handle)
		return;
	g_reenter_armed = false; /* fire once */
	g_reenter_pin_seen = g_reenter_bo ? g_reenter_bo->dma_pin_count : 0u;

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

static void sim_reset(void)
{
	unsigned int i;

	for (i = 0u; i < SIM_USER_NUM_PAGES; ++i) {
		memset(&g_user_pages[i], 0, sizeof(g_user_pages[i]));
		g_user_pages[i].present  = true;
		g_user_pages[i].writable = true;
	}
	for (i = 0u; i < SIM_BO_NUM_PAGES; ++i) {
		memset(&g_bo_pages[i], 0, sizeof(g_bo_pages[i]));
		g_bo_pages[i].valid = true;
	}
	g_total_pinned_pages = 0;
	g_peak_pinned_pages  = 0;
	g_gup_calls          = 0;
	g_last_gup_flags     = 0u;
	g_sg_live            = 0;
	g_kmap_live          = 0;
	g_kmap_peak          = 0;
	g_kmap_lifo_errors   = 0;
	g_flush_dcache_calls = 0;
	g_bo_flush_dcache_calls = 0;
	g_sync_to_dev_calls  = 0;
	g_sync_from_dev_calls = 0;
	g_last_sync_daddr    = 0ULL;
	g_last_sync_len      = 0;
	g_last_sync_dir      = DMA_BIDIRECTIONAL;
	g_ev_n               = 0;
	g_fail_access_ok     = 0;
	g_fail_copy_from_user_countdown = 0;
	g_fail_copy_to_user_countdown   = 0;
	g_fail_kmap_countdown = 0;
	g_fail_spy_prep_rc   = 0;
	g_fail_spy_finish_rc = 0;
	g_spy_prep_calls     = 0;
	g_spy_finish_calls   = 0;
	g_reenter_armed      = false;
	g_reenter_on_sync    = false;
	g_reenter_nf         = NULL;
	g_reenter_handle     = 0u;
	g_reenter_bo         = NULL;
	g_reenter_pin_seen   = 0u;
	g_reenter_write_rc   = 0;
	g_reenter_read_rc    = 0;
	g_reenter_destroy_rc = 0;
}

static struct sim_user_page *user_meta_from_page(struct page *p)
{
	uintptr_t addr = (uintptr_t)p;
	uintptr_t base = (uintptr_t)&g_user_pages[0];
	uintptr_t end  = (uintptr_t)&g_user_pages[SIM_USER_NUM_PAGES];

	if (addr >= base && addr < end) {
		size_t idx = (size_t)((addr - base) / sizeof(g_user_pages[0]));
		if (&g_user_pages[idx].page == p)
			return &g_user_pages[idx];
	}
	return NULL;
}

static struct sim_bo_page *bo_meta_from_page(struct page *p)
{
	uintptr_t addr = (uintptr_t)p;
	uintptr_t base = (uintptr_t)&g_bo_pages[0];
	uintptr_t end  = (uintptr_t)&g_bo_pages[SIM_BO_NUM_PAGES];

	if (addr >= base && addr < end) {
		size_t idx = (size_t)((addr - base) / sizeof(g_bo_pages[0]));
		if (&g_bo_pages[idx].page == p)
			return &g_bo_pages[idx];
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
	/* Trigger re-entrancy probe during payload copy (when n != sizeof(ioctl)) or armed */
	if (g_reenter_armed && !g_reenter_on_sync && n != sizeof(struct npu_ioc_bo_rw))
		trigger_reenter_probe();
	ev_push(EV_COPY_FROM_USER);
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
	if (g_reenter_armed && !g_reenter_on_sync && n != sizeof(struct npu_ioc_bo_rw))
		trigger_reenter_probe();
	ev_push(EV_COPY_TO_USER);
	memcpy(to, from, n);
	return 0UL;
}

int kshim_pfn_valid(unsigned long pfn)
{
	if (pfn < SIM_BO_PFN_BASE)
		return 0;
	if ((pfn - SIM_BO_PFN_BASE) >= SIM_BO_NUM_PAGES)
		return 0;
	return g_bo_pages[pfn - SIM_BO_PFN_BASE].valid ? 1 : 0;
}

struct page *kshim_pfn_to_page(unsigned long pfn)
{
	if (!kshim_pfn_valid(pfn))
		return NULL;
	return &g_bo_pages[pfn - SIM_BO_PFN_BASE].page;
}

int pin_user_pages_fast(unsigned long start, int nr_pages,
			unsigned int gup_flags, struct page **pages)
{
	int pinned = 0;

	g_gup_calls++;
	g_last_gup_flags = gup_flags;
	ev_push(EV_PIN_USER);

	if (nr_pages <= 0 || (start & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;
	if (start < SIM_USER_VA_BASE)
		return -EFAULT;

	while (pinned < nr_pages) {
		unsigned long idx = ((start - SIM_USER_VA_BASE) >> PAGE_SHIFT) +
				    (unsigned long)pinned;
		if (idx >= SIM_USER_NUM_PAGES)
			return pinned > 0 ? pinned : -EFAULT;
		if (!g_user_pages[idx].present)
			return pinned > 0 ? pinned : -EFAULT;
		if ((gup_flags & FOLL_WRITE) != 0u && !g_user_pages[idx].writable)
			return pinned > 0 ? pinned : -EFAULT;

		g_user_pages[idx].pin_count++;
		g_total_pinned_pages++;
		if (g_total_pinned_pages > g_peak_pinned_pages)
			g_peak_pinned_pages = g_total_pinned_pages;
		pages[pinned] = &g_user_pages[idx].page;
		pinned++;
	}
	return pinned;
}

void unpin_user_pages(struct page **pages, unsigned long npages)
{
	unsigned long i;

	for (i = 0UL; i < npages; ++i) {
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

void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages,
				 bool make_dirty)
{
	unsigned long i;

	for (i = 0UL; i < npages; ++i) {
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

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp)
{
	struct scatterlist *sgl;
	unsigned int i;
	unsigned long rem = size;

	(void)gfp;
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
	(void)dev; (void)sgt; (void)dir; (void)attrs;
	return -EOPNOTSUPP; /* platform bounce passes dev==NULL and never calls dma_map_sgtable */
}

void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{ (void)dev; (void)sgt; (void)dir; (void)attrs; }

void *kmap_local_page(struct page *page)
{
	if (!page)
		return NULL;
	if (g_fail_kmap_countdown > 0) {
		g_fail_kmap_countdown--;
		if (g_fail_kmap_countdown == 0)
			return NULL;
	}
	if (bo_meta_from_page(page))
		ev_push(EV_KMAP_BO);
	if (g_kmap_live < 16)
		g_kmap_stack[g_kmap_live] = page->data;
	g_kmap_live++;
	if (g_kmap_live > g_kmap_peak)
		g_kmap_peak = g_kmap_live;
	return page->data;
}

void kunmap_local(const void *addr)
{
	if (g_kmap_live <= 0) {
		g_kmap_lifo_errors++;
		return;
	}
	g_kmap_live--;
	if (g_kmap_live < 16 && g_kmap_stack[g_kmap_live] != addr)
		g_kmap_lifo_errors++;
}

void flush_dcache_page(struct page *page)
{
	struct sim_bo_page *bm = bo_meta_from_page(page);
	g_flush_dcache_calls++;
	if (bm) {
		bm->flush_count++;
		g_bo_flush_dcache_calls++;
	}
}

void *dma_alloc_coherent(struct device *dev, size_t size, dma_addr_t *handle, gfp_t gfp)
{
	void *p;

	(void)dev; (void)gfp;
	p = calloc(1, size ? size : 1);
	if (!p)
		return NULL;
	*handle = g_dma_next_handle;
	g_dma_next_handle += ALIGN(size, PAGE_SIZE);
	g_dma_alloc_live++;
	return p;
}

void dma_free_coherent(struct device *dev, size_t size, void *cpu_addr, dma_addr_t handle)
{
	(void)dev; (void)size; (void)handle;
	if (cpu_addr) {
		free(cpu_addr);
		g_dma_alloc_live--;
	}
}

int dma_mmap_coherent(struct device *dev, struct vm_area_struct *vma, void *cpu_addr,
		      dma_addr_t dma_addr, size_t size)
{ (void)dev; (void)vma; (void)cpu_addr; (void)dma_addr; (void)size; return 0; }

void dma_sync_single_for_device(struct device *dev, dma_addr_t addr, size_t size,
				enum dma_data_direction dir)
{
	(void)dev;
	if (g_reenter_armed && g_reenter_on_sync)
		trigger_reenter_probe();
	g_sync_to_dev_calls++;
	g_last_sync_daddr = addr;
	g_last_sync_len   = size;
	g_last_sync_dir   = dir;
	ev_push(EV_SYNC_TO_DEV);
}

void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr, size_t size,
			     enum dma_data_direction dir)
{
	(void)dev;
	if (g_reenter_armed && g_reenter_on_sync)
		trigger_reenter_probe();
	g_sync_from_dev_calls++;
	g_last_sync_daddr = addr;
	g_last_sync_len   = size;
	g_last_sync_dir   = dir;
	ev_push(EV_SYNC_FROM_DEV);
}

/* Spy wrapper around real npu_plat_transport_ops for sync-error propagation tests */
static int spy_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	g_spy_prep_calls++;
	if (g_fail_spy_prep_rc != 0)
		return g_fail_spy_prep_rc;
	return npu_plat_prep_for_device(nd, bo, off, len, dir);
}

static int spy_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	g_spy_finish_calls++;
	if (g_fail_spy_finish_rc != 0)
		return g_fail_spy_finish_rc;
	return npu_plat_finish_for_cpu(nd, bo, off, len, dir);
}

/* ---- Harness Helper Functions --------------------------------------------------------------- */

static struct npu_dev *mk_plat_dev(struct device *parent, bool has_pool,
				   void *pool_vaddr, u64 pool_phys, u64 pool_sz,
				   bool coherent)
{
	struct npu_dev *nd = npu_dev_alloc(parent);

	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	nd->transport          = &npu_plat_transport_ops;
	nd->pool_phys_base     = pool_phys;
	nd->pool_size          = pool_sz;
	nd->pool_vaddr         = pool_vaddr;
	nd->dma_phys_offset    = SIM_DMA_PHYS_OFF;
	nd->dma_coherent       = coherent;
	nd->mem_is_device_local = 0u;
	npu_plat_configure_mem_backend(nd, has_pool ? NPU_MEM_KIND_CARVEOUT :
						      NPU_MEM_KIND_DMA_COHERENT);
	nd->mem_total_bytes    = pool_sz;
	nd->per_fd_quota_bytes = pool_sz;
	npu_pool_init(nd);
	nd->core_inited = true;
	return nd;
}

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

static long do_bo_rw_u64(struct npu_file *nf, unsigned int cmd, u32 handle,
			 u64 off, u64 uptr, u64 sz)
{
	struct npu_ioc_bo_rw rw;

	memset(&rw, 0, sizeof(rw));
	rw.abi_version = NPU_UAPI_ABI_VERSION;
	rw.struct_size = sizeof(rw);
	rw.bo_handle   = handle;
	rw.bo_offset   = off;
	rw.user_ptr    = uptr;
	rw.size        = sz;
	return npu_ioctl_dispatch(nf, cmd, (unsigned long)&rw);
}

static long do_bo_rw(struct npu_file *nf, unsigned int cmd, u32 handle,
		     u64 off, void *uptr, u64 sz)
{
	return do_bo_rw_u64(nf, cmd, handle, off, (u64)(uintptr_t)uptr, sz);
}

static void fill_sim_user_bytes(unsigned long uoff, const u8 *src, size_t len)
{
	size_t i;

	for (i = 0; i < len; ++i) {
		unsigned long pos = uoff + (unsigned long)i;
		g_user_pages[pos >> PAGE_SHIFT].page.data[pos & (PAGE_SIZE - 1UL)] = src[i];
	}
}

static void read_sim_user_bytes(unsigned long uoff, u8 *dst, size_t len)
{
	size_t i;

	for (i = 0; i < len; ++i) {
		unsigned long pos = uoff + (unsigned long)i;
		dst[i] = g_user_pages[pos >> PAGE_SHIFT].page.data[pos & (PAGE_SIZE - 1UL)];
	}
}

static void read_sim_bo_bytes(u64 phys_off, u8 *dst, size_t len)
{
	size_t i;

	for (i = 0; i < len; ++i) {
		u64 pos = phys_off + (u64)i;
		dst[i] = g_bo_pages[pos >> PAGE_SHIFT].page.data[pos & ((u64)PAGE_SIZE - 1ULL)];
	}
}

/* ---- Test 1: Mapped Reserved-Pool Platform DEVICE_ONLY + HOST_VISIBLE ----------------------- */

static void test_platform_reserved_pool_kvaddr(void)
{
	struct device parent_dev;
	const size_t POOL_SZ = 64u * 1024u;
	u8 *pool_mem = calloc(1, POOL_SZ);
	struct npu_dev *nd;
	struct npu_file *nf1, *nf2;
	struct npu_ioc_bo_create c;
	struct npu_ioc_bo_query q;
	struct npu_ioc_bo_map m;
	struct npu_ioc_bo_sync s;
	struct npu_ioc_bo_destroy d;
	struct npu_bo *bo_dev, *bo_host;
	struct file fake_filp;
	struct vm_area_struct fake_vma;
	u32 h_dev = 0u, h_host = 0u, h_foreign = 0u;
	const size_t DEV_SZ = 3u * PAGE_SIZE + 64u; /* 12352 B, 64B-aligned non-page-multiple */
	u8 *src_buf = malloc(DEV_SZ);
	u8 *dst_buf = malloc(DEV_SZ);
	u8 *shadow  = malloc(DEV_SZ);
	int err = 0;
	size_t i;

	sim_reset();
	memset(&parent_dev, 0, sizeof(parent_dev));
	nd = mk_plat_dev(&parent_dev, true, pool_mem, SIM_BO_PHYS_BASE, POOL_SZ, false);
	nf1 = mk_file(nd);
	nf2 = mk_file(nd);

	/* 1. Verify transport ops wiring directly */
	CHECK("plat_transport_ops_wired",
	      npu_plat_transport_ops.bo_write_from_user == npu_plat_bo_write_from_user &&
	      npu_plat_transport_ops.bo_read_to_user == npu_plat_bo_read_to_user);

	/* 2. BO_CREATE XOR enforcement + zero quota leak on failure */
	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY;
	CHECK("plat_bo_create_xor_both_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL &&
	      nf1->bo_count == 0ULL && nf1->mem_bytes == 0ULL &&
	      nd->mem_free_bytes == POOL_SZ);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = 0u;
	CHECK("plat_bo_create_xor_neither_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL &&
	      nf1->bo_count == 0ULL && nf1->mem_bytes == 0ULL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_RING_HINT;
	CHECK("plat_bo_create_ring_hint_only_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL &&
	      nf1->bo_count == 0ULL && nf1->mem_bytes == 0ULL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_DEVICE_ONLY | (1u << 15);
	CHECK("plat_bo_create_unknown_flag_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL &&
	      nf1->bo_count == 0ULL && nf1->mem_bytes == 0ULL);

	/* 3. Create platform DEVICE_ONLY BO + HOST_VISIBLE BO + foreign BO */
	memset(&c, 0, sizeof(c));
	c.size = DEV_SZ; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("plat_dev_only_bo_create_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_dev = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_INPUT;
	CHECK("plat_host_vis_bo_create_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_host = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_OUTPUT;
	CHECK("plat_foreign_dev_bo_create_ok",
	      npu_ioctl_dispatch(nf2, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_foreign = c.handle;

	bo_dev  = npu_bo_lookup_get(nf1, h_dev, &err);
	bo_host = npu_bo_lookup_get(nf1, h_host, &err);
	CHECK("plat_bo_lookup_ok",
	      bo_dev != NULL && bo_host != NULL && bo_dev->kvaddr != NULL &&
	      !bo_dev->is_dma_alloc && bo_dev->align == LITENPU_ALIGN_BYTES &&
	      bo_dev->alloc_size == DEV_SZ);

	/* 4. BO_QUERY, BO_MAP, mmap(), BO_SYNC on DEVICE_ONLY BO */
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = sizeof(q);
	q.bo_handle   = h_dev;
	CHECK("plat_dev_only_bo_query_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.bo_handle == h_dev &&
	      q.flags == NPU_BO_FLAG_DEVICE_ONLY &&
	      q.size == DEV_SZ &&
	      q.alloc_size == DEV_SZ &&
	      q.align == LITENPU_ALIGN_BYTES &&
	      q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
	      q.usage == NPU_SPACE_WEIGHTS &&
	      q.can_mmap == 0u &&
	      q.can_sync == 0u &&
	      q.reserved[0] == 0u && q.reserved[1] == 0u);

	memset(&m, 0, sizeof(m));
	m.handle = h_dev;
	CHECK("plat_dev_only_bo_map_rejected_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_MAP, (unsigned long)&m) == -EINVAL);

	memset(&fake_filp, 0, sizeof(fake_filp));
	memset(&fake_vma, 0, sizeof(fake_vma));
	fake_filp.private_data = nf1;
	fake_vma.vm_pgoff = h_dev;
	fake_vma.vm_start = 0x20000000UL;
	fake_vma.vm_end   = 0x20000000UL + PAGE_SIZE;
	CHECK("plat_dev_only_mmap_rejected_einval",
	      npu_bo_mmap(&fake_filp, &fake_vma) == -EINVAL);

	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	memset(&s, 0, sizeof(s));
	s.handle = h_dev; s.dir = NPU_BO_SYNC_TO_DEVICE;
	CHECK("plat_dev_only_bo_sync_to_dev_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EOPNOTSUPP &&
	      g_sync_to_dev_calls == 0);
	s.dir = NPU_BO_SYNC_FROM_DEVICE;
	CHECK("plat_dev_only_bo_sync_from_dev_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EOPNOTSUPP &&
	      g_sync_from_dev_calls == 0);

	/* HOST_VISIBLE BO_QUERY reports can_mmap=1, can_sync=1 */
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = sizeof(q);
	q.bo_handle   = h_host;
	CHECK("plat_host_vis_bo_query_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.memory_kind == NPU_BO_MEM_KIND_HOST_VISIBLE &&
	      q.can_mmap == 1u && q.can_sync == 1u);

	/* 5. Full BO_WRITE / BO_READ roundtrip on DEVICE_ONLY + strict sync ordering */
	for (i = 0; i < DEV_SZ; ++i)
		src_buf[i] = (u8)((i * 53u + 17u) & 0xFFu);
	memset(dst_buf, 0x00, DEV_SZ);

	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0; g_ev_n = 0;
	CHECK("plat_dev_only_full_write_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, DEV_SZ) == 0 &&
	      g_sync_to_dev_calls == 1 && g_sync_from_dev_calls == 0 &&
	      g_last_sync_daddr == (dma_addr_t)bo_dev->dev_addr &&
	      g_last_sync_len == DEV_SZ &&
	      g_last_sync_dir == DMA_TO_DEVICE &&
	      g_ev_n >= 2 && g_ev_log[g_ev_n - 2] == EV_COPY_FROM_USER &&
	      g_ev_log[g_ev_n - 1] == EV_SYNC_TO_DEV &&
	      memcmp(bo_dev->kvaddr, src_buf, DEV_SZ) == 0);

	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0; g_ev_n = 0;
	CHECK("plat_dev_only_full_read_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, DEV_SZ) == 0 &&
	      g_sync_to_dev_calls == 0 && g_sync_from_dev_calls == 1 &&
	      g_last_sync_daddr == (dma_addr_t)bo_dev->dev_addr &&
	      g_last_sync_len == DEV_SZ &&
	      g_last_sync_dir == DMA_FROM_DEVICE &&
	      g_ev_n >= 2 && g_ev_log[g_ev_n - 2] == EV_SYNC_FROM_DEV &&
	      g_ev_log[g_ev_n - 1] == EV_COPY_TO_USER &&
	      memcmp(dst_buf, src_buf, DEV_SZ) == 0);

	/* 6. Partial, cross-page, and 1..15 B unaligned head/tail offsets preserving neighbors */
	memcpy(shadow, src_buf, DEV_SZ);
	{
		static const struct { u64 off; u64 sz; u8 tag; } cases[] = {
			{ 100ULL,       300ULL,  0x21u }, /* partial interior */
			{ 4090ULL,      4110ULL, 0x32u }, /* cross-page spanning 3 pages */
			{ 1ULL,         1ULL,    0x43u }, /* 1B unaligned head */
			{ 3ULL,         5ULL,    0x54u }, /* 5B inside 16B beat */
			{ 15ULL,        2ULL,    0x65u }, /* 2B crossing 16B boundary */
			{ 1ULL,         15ULL,   0x76u }, /* 15B unaligned head */
			{ 4095ULL,      15ULL,   0x87u }, /* 15B crossing 4 KiB page boundary */
			{ DEV_SZ - 15u, 15ULL,   0x98u }, /* 15B unaligned tail */
			{ DEV_SZ - 1u,  1ULL,    0xA9u }, /* last byte of BO */
		};
		size_t ci;
		bool all_ok = true;

		for (ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
			u64 off = cases[ci].off;
			u64 sz  = cases[ci].sz;
			u8  tag = cases[ci].tag;
			size_t k;

			for (k = 0; k < (size_t)sz; ++k)
				src_buf[k] = (u8)((tag + k * 11u) & 0xFFu);
			memset(dst_buf, 0x5A, (size_t)sz);

			g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
			if (do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, off, src_buf, sz) != 0 ||
			    g_sync_to_dev_calls != 1 || g_sync_from_dev_calls != 0 ||
			    g_last_sync_daddr != (dma_addr_t)(bo_dev->dev_addr + off) ||
			    g_last_sync_len != (size_t)sz) {
				all_ok = false;
				break;
			}
			memcpy(shadow + off, src_buf, (size_t)sz);
			if (memcmp(bo_dev->kvaddr, shadow, DEV_SZ) != 0) {
				all_ok = false;
				break;
			}
			if (do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, off, dst_buf, sz) != 0 ||
			    g_sync_from_dev_calls != 1 ||
			    g_last_sync_daddr != (dma_addr_t)(bo_dev->dev_addr + off) ||
			    g_last_sync_len != (size_t)sz) {
				all_ok = false;
				break;
			}
			if (memcmp(dst_buf, src_buf, (size_t)sz) != 0) {
				all_ok = false;
				break;
			}
		}
		CHECK("plat_dev_only_partial_cross_page_1_to_15b_ok", all_ok);
	}

	/* 7. HOST_VISIBLE BO roundtrip through npu_plat_transport_ops */
	for (i = 0; i < 512u; ++i)
		src_buf[i] = (u8)(0xC0u ^ (i & 0x3Fu));
	memset(dst_buf, 0x00, 512u);
	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	CHECK("plat_host_vis_rw_roundtrip_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 13ULL, src_buf, 512ULL) == 0 &&
	      g_sync_to_dev_calls == 1 &&
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 13ULL, dst_buf, 512ULL) == 0 &&
	      g_sync_from_dev_calls == 1 &&
	      memcmp(dst_buf, src_buf, 512u) == 0);

	/* 8. Coherent platform skips streaming syncs on DEVICE_ONLY & HOST_VISIBLE */
	nd->dma_coherent = true;
	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	src_buf[0] = 0xDE; src_buf[1] = 0xAD; src_buf[2] = 0xBE; src_buf[3] = 0xEF;
	memset(dst_buf, 0, 4);
	CHECK("plat_coherent_skips_sync_ok",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 19ULL, src_buf, 4ULL) == 0 &&
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 19ULL, dst_buf, 4ULL) == 0 &&
	      g_sync_to_dev_calls == 0 && g_sync_from_dev_calls == 0 &&
	      dst_buf[0] == 0xDE && dst_buf[1] == 0xAD &&
	      dst_buf[2] == 0xBE && dst_buf[3] == 0xEF);
	nd->dma_coherent = false;

	/* 9. Error path matrix: EFAULT, OOB, overflow, foreign/unknown, mem_kind, sync error */
	{
		u64 quota_bytes_before = nf1->mem_bytes;
		u64 bo_cnt_before      = nf1->bo_count;
		u64 free_before        = nd->mem_free_bytes;

		CHECK("plat_err_zero_size_einval",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 0ULL) == -EINVAL &&
		      bo_dev->dma_pin_count == 0u);
		CHECK("plat_err_null_uptr_einval",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, NULL, 16ULL) == -EINVAL &&
		      bo_dev->dma_pin_count == 0u);
		CHECK("plat_err_bo_offset_overflow_einval",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, ~0ULL - 4ULL, src_buf, 16ULL) == -EINVAL &&
		      bo_dev->dma_pin_count == 0u);
		CHECK("plat_err_user_ptr_overflow_einval",
		      do_bo_rw_u64(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL,
				   (u64)(~(uintptr_t)0) - 4ULL, 16ULL) == -EINVAL &&
		      bo_dev->dma_pin_count == 0u);
		CHECK("plat_err_oob_einval",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, DEV_SZ - 8ULL, src_buf, 9ULL) == -EINVAL &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, DEV_SZ, dst_buf, 1ULL) == -EINVAL &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, DEV_SZ + 1ULL) == -EINVAL &&
		      bo_dev->dma_pin_count == 0u);
		CHECK("plat_err_foreign_eperm",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_foreign, 0ULL, src_buf, 16ULL) == -EPERM);
		CHECK("plat_err_unknown_enoent",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, 999u, 0ULL, dst_buf, 16ULL) == -ENOENT);

		/* access_ok failure fails -EFAULT BEFORE finish_for_cpu */
		g_sync_from_dev_calls = 0;
		g_fail_access_ok = 1;
		CHECK("plat_err_access_ok_efault_before_sync",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 16ULL) == -EFAULT &&
		      g_sync_from_dev_calls == 0 && bo_dev->dma_pin_count == 0u);
		g_fail_access_ok = 0;

		/* copy_from_user fault during payload copy skips prep_for_device */
		g_sync_to_dev_calls = 0;
		g_fail_copy_from_user_countdown = 2; /* 1st is ioctl header, 2nd is payload */
		CHECK("plat_err_copy_from_user_efault",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 64ULL) == -EFAULT &&
		      g_sync_to_dev_calls == 0 && bo_dev->dma_pin_count == 0u);

		/* copy_to_user fault during payload copy releases pin cleanly */
		g_fail_copy_to_user_countdown = 1;
		CHECK("plat_err_copy_to_user_efault",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 64ULL) == -EFAULT &&
		      bo_dev->dma_pin_count == 0u);

		/* HOST_VISIBLE without kvaddr and IMPORTED_USERPTR/DMABUF return -EOPNOTSUPP */
		{
			void *saved_kv = bo_host->kvaddr;
			bo_host->kvaddr = NULL;
			CHECK("plat_err_host_null_kvaddr_eopnotsupp",
			      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == -EOPNOTSUPP &&
			      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == -EOPNOTSUPP &&
			      bo_host->dma_pin_count == 0u);
			bo_host->kvaddr = saved_kv;

			bo_host->mem_kind = NPU_BO_MEM_KIND_IMPORTED_USERPTR;
			CHECK("plat_err_imported_userptr_eopnotsupp",
			      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == -EOPNOTSUPP &&
			      do_bo_rw(nf1, NPU_IOC_BO_READ, h_host, 0ULL, dst_buf, 16ULL) == -EOPNOTSUPP);
			bo_host->mem_kind = NPU_BO_MEM_KIND_IMPORTED_DMABUF;
			CHECK("plat_err_imported_dmabuf_eopnotsupp",
			      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 16ULL) == -EOPNOTSUPP);
			bo_host->mem_kind = NPU_BO_MEM_KIND_HOST_VISIBLE;
		}

		/* Sync hook error propagation via spy transport wrapper */
		{
			struct npu_transport_ops spy_ops = npu_plat_transport_ops;
			spy_ops.prep_for_device = spy_prep;
			spy_ops.finish_for_cpu  = spy_finish;
			nd->transport = &spy_ops;

			g_fail_spy_prep_rc = -EIO;
			CHECK("plat_err_prep_sync_propagated",
			      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 16ULL) == -EIO &&
			      bo_dev->dma_pin_count == 0u);
			g_fail_spy_prep_rc = 0;

			g_fail_spy_finish_rc = -EIO;
			memset(dst_buf, 0x77, 16);
			CHECK("plat_err_finish_sync_propagated_no_copy",
			      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 16ULL) == -EIO &&
			      dst_buf[0] == 0x77 && bo_dev->dma_pin_count == 0u);
			g_fail_spy_finish_rc = 0;

			nd->transport = &npu_plat_transport_ops;
		}

		CHECK("plat_err_quota_unchanged",
		      nf1->mem_bytes == quota_bytes_before &&
		      nf1->bo_count == bo_cnt_before &&
		      nd->mem_free_bytes == free_before);
	}

	/* 10. Active DMA pin during platform BO_WRITE/BO_READ -> -EBUSY on RW & BO_DESTROY */
	g_reenter_armed   = true;
	g_reenter_on_sync = false;
	g_reenter_nf      = nf1;
	g_reenter_handle  = h_dev;
	g_reenter_bo      = bo_dev;
	g_reenter_pin_seen = 0u;
	g_reenter_write_rc = 0;
	g_reenter_read_rc  = 0;
	g_reenter_destroy_rc = 0;
	CHECK("plat_active_dma_pin_blocks_write_read_destroy_ebusy",
	      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 64ULL) == 0 &&
	      g_reenter_pin_seen == 1u &&
	      g_reenter_write_rc == -EBUSY &&
	      g_reenter_read_rc == -EBUSY &&
	      g_reenter_destroy_rc == -EBUSY &&
	      bo_dev->dma_pin_count == 0u);

	/* Also verify during BO_READ */
	g_reenter_armed   = true;
	g_reenter_on_sync = false;
	g_reenter_pin_seen = 0u;
	g_reenter_write_rc = 0;
	g_reenter_read_rc  = 0;
	g_reenter_destroy_rc = 0;
	CHECK("plat_active_dma_pin_during_read_blocks_ebusy",
	      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 64ULL) == 0 &&
	      g_reenter_pin_seen == 1u &&
	      g_reenter_write_rc == -EBUSY &&
	      g_reenter_read_rc == -EBUSY &&
	      g_reenter_destroy_rc == -EBUSY &&
	      bo_dev->dma_pin_count == 0u);

	/* 11. In-flight HW fence -> BO_WRITE / BO_READ -EBUSY, post-fence RW & BO_DESTROY OK */
	{
		struct npu_fence_entry fake_fe;

		memset(&fake_fe, 0, sizeof(fake_fe));
		INIT_LIST_HEAD(&fake_fe.file_node);
		fake_fe.num_bo_refs = 1u;
		fake_fe.bo_refs = fake_fe.inline_bo_refs;
		npu_bo_get(bo_dev);
		fake_fe.bo_refs[0].bo = bo_dev;
		list_add_tail(&fake_fe.file_node, &nf1->fence_list);

		g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
		CHECK("plat_inflight_fence_blocks_dev_bo_write_ebusy",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 64ULL) == -EBUSY &&
		      g_sync_to_dev_calls == 0 && bo_dev->dma_pin_count == 0u);
		CHECK("plat_inflight_fence_blocks_dev_bo_read_ebusy",
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 64ULL) == -EBUSY &&
		      g_sync_from_dev_calls == 0 && bo_dev->dma_pin_count == 0u);
		/* Unrelated BO on same fd is unaffected */
		CHECK("plat_inflight_fence_allows_unrelated_bo_ok",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_host, 0ULL, src_buf, 32ULL) == 0);

		/* Fence completes */
		list_del_init(&fake_fe.file_node);
		npu_bo_put(bo_dev);

		CHECK("plat_after_fence_complete_rw_ok",
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, h_dev, 0ULL, src_buf, 64ULL) == 0 &&
		      do_bo_rw(nf1, NPU_IOC_BO_READ, h_dev, 0ULL, dst_buf, 64ULL) == 0 &&
		      memcmp(dst_buf, src_buf, 64u) == 0);
	}

	/* 12. Fence kref-retention through BO_DESTROY: backing freed only after fence puts ref */
	{
		struct npu_bo *bo_kref;
		u64 free_before_destroy;

		memset(&c, 0, sizeof(c));
		c.size = 4096u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_ARENA;
		CHECK("plat_kref_bo_create_ok",
		      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0);
		bo_kref = npu_bo_lookup_get(nf1, c.handle, &err); /* simulates fence kref */
		free_before_destroy = nd->mem_free_bytes;

		memset(&d, 0, sizeof(d));
		d.handle = c.handle;
		CHECK("plat_kref_bo_destroy_retains_backing_until_fence_put",
		      npu_ioctl_dispatch(nf1, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0 &&
		      nd->mem_free_bytes == free_before_destroy &&
		      do_bo_rw(nf1, NPU_IOC_BO_WRITE, c.handle, 0ULL, src_buf, 16ULL) == -ENOENT);

		npu_bo_put(bo_kref); /* fence completes and drops final kref */
		CHECK("plat_kref_bo_freed_after_fence_put",
		      nd->mem_free_bytes == free_before_destroy + 4096u);
	}

	/* Clean destroy of all BOs + exact zero-leak quota verification */
	npu_bo_put(bo_dev);
	npu_bo_put(bo_host);

	memset(&d, 0, sizeof(d));
	d.handle = h_dev;
	CHECK("plat_dev_only_destroy_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);
	d.handle = h_host;
	CHECK("plat_host_vis_destroy_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);
	d.handle = h_foreign;
	CHECK("plat_foreign_destroy_ok",
	      npu_ioctl_dispatch(nf2, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);

	CHECK("plat_kvaddr_zero_leaked_quota_and_pool",
	      nf1->bo_count == 0ULL && nf1->mem_bytes == 0ULL &&
	      nf2->bo_count == 0ULL && nf2->mem_bytes == 0ULL &&
	      nd->mem_free_bytes == POOL_SZ);

	npu_mem_release_file(nf2);
	npu_mem_release_file(nf1);
	npu_file_put(nf2);
	npu_file_put(nf1);
	npu_dev_put(nd);
	free(shadow);
	free(dst_buf);
	free(src_buf);
	free(pool_mem);
}

/* ---- Test 2: Non-Pool dma_alloc_coherent Platform (litex,npu-axi) --------------------------- */

static void test_platform_dma_alloc_coherent(void)
{
	struct device parent_dev;
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_ioc_bo_create c;
	struct npu_ioc_bo_query q;
	struct npu_ioc_bo_map m;
	struct npu_ioc_bo_sync s;
	struct npu_ioc_bo_destroy d;
	u8 src[5000];
	u8 dst[5000];
	size_t i;

	sim_reset();
	g_dma_alloc_live = 0;
	memset(&parent_dev, 0, sizeof(parent_dev));
	/* has_reserved_pool = false, dma_coherent = false -> dma_alloc_coherent path */
	nd = mk_plat_dev(&parent_dev, false, NULL, 0ULL, 0ULL, false);
	nd->per_fd_quota_bytes = 1024u * 1024u;
	nf = mk_file(nd);

	memset(&c, 0, sizeof(c));
	c.size = sizeof(src); c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("plat_dma_coherent_alloc_dev_only_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 &&
	      g_dma_alloc_live == 1);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = c.handle;
	CHECK("plat_dma_coherent_dev_only_query_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
	      q.can_mmap == 0u && q.can_sync == 0u);

	memset(&m, 0, sizeof(m)); m.handle = c.handle;
	memset(&s, 0, sizeof(s)); s.handle = c.handle; s.dir = NPU_BO_SYNC_TO_DEVICE;
	CHECK("plat_dma_coherent_dev_only_map_sync_rejected",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_MAP, (unsigned long)&m) == -EINVAL &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EOPNOTSUPP);

	for (i = 0; i < sizeof(src); ++i)
		src[i] = (u8)((i * 29u + 7u) & 0xFFu);
	memset(dst, 0x00, sizeof(dst));

	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	CHECK("plat_dma_coherent_dev_only_rw_zero_streaming_sync",
	      do_bo_rw(nf, NPU_IOC_BO_WRITE, c.handle, 0ULL, src, sizeof(src)) == 0 &&
	      do_bo_rw(nf, NPU_IOC_BO_READ, c.handle, 0ULL, dst, sizeof(dst)) == 0 &&
	      memcmp(dst, src, sizeof(src)) == 0 &&
	      g_sync_to_dev_calls == 0 && g_sync_from_dev_calls == 0);

	/* Unaligned 7B interior write/read */
	for (i = 0; i < 7u; ++i)
		src[i] = (u8)(0xE0u + i);
	memset(dst, 0x11, 7u);
	CHECK("plat_dma_coherent_dev_only_unaligned_7b_ok",
	      do_bo_rw(nf, NPU_IOC_BO_WRITE, c.handle, 4093ULL, src, 7ULL) == 0 &&
	      do_bo_rw(nf, NPU_IOC_BO_READ, c.handle, 4093ULL, dst, 7ULL) == 0 &&
	      memcmp(dst, src, 7u) == 0 &&
	      g_sync_to_dev_calls == 0 && g_sync_from_dev_calls == 0);

	memset(&d, 0, sizeof(d)); d.handle = c.handle;
	CHECK("plat_dma_coherent_destroy_frees_dma_alloc",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0 &&
	      g_dma_alloc_live == 0 && nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	npu_mem_release_file(nf);
	npu_file_put(nf);
	npu_dev_put(nd);
}

/* ---- Test 3: Unmapped DEVICE_ONLY Backing Pages (kvaddr == NULL -> kmap_local_page bounce) -- */

static void test_platform_unmapped_device_only_page_bounce(void)
{
	struct device parent_dev;
	const u64 POOL_SZ = (u64)SIM_BO_NUM_PAGES * (u64)PAGE_SIZE;
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_ioc_bo_create c;
	struct npu_ioc_bo_destroy d;
	struct npu_bo *bo_dev;
	u32 h_pad = 0u, h_dev = 0u, h_big = 0u;
	const size_t DEV_SZ = 3u * PAGE_SIZE + 64u; /* 12352 B */
	const size_t BIG_SZ = (1u << 20) + 17u;     /* 1 MiB + 17 B -> 2 bounded windows */
	u8 *src_buf = malloc(BIG_SZ);
	u8 *dst_buf = malloc(BIG_SZ);
	u8 *shadow  = malloc(DEV_SZ);
	u8 *bo_snap = malloc(DEV_SZ);
	int err = 0;
	size_t i;

	sim_reset();
	memset(&parent_dev, 0, sizeof(parent_dev));
	/* pool_vaddr = NULL -> npu_pool_alloc_region produces bo->kvaddr == NULL! */
	nd = mk_plat_dev(&parent_dev, true, NULL, SIM_BO_PHYS_BASE, POOL_SZ, false);
	nf = mk_file(nd);

	/* Allocate a 64B dummy BO first so bo_dev starts at SIM_BO_PHYS_BASE + 64 (non-page-aligned!) */
	memset(&c, 0, sizeof(c));
	c.size = 64u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_ARENA;
	CHECK("unmapped_pad_bo_create_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0);
	h_pad = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = DEV_SZ; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("unmapped_dev_bo_create_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0);
	h_dev = c.handle;

	bo_dev = npu_bo_lookup_get(nf, h_dev, &err);
	CHECK("unmapped_dev_bo_null_kvaddr_and_non_page_aligned_phys",
	      bo_dev != NULL && bo_dev->kvaddr == NULL &&
	      bo_dev->phys_addr == SIM_BO_PHYS_BASE + 64ULL &&
	      bo_dev->mem_kind == NPU_BO_MEM_KIND_DEVICE_ONLY);

	/* 1. Full write from READ-ONLY user pages (verifies conditional FOLL_WRITE == 0!) */
	for (i = 0; i < 6u; ++i)
		g_user_pages[i].writable = false;
	for (i = 0; i < DEV_SZ; ++i)
		src_buf[i] = (u8)((i * 41u + 5u) & 0xFFu);
	fill_sim_user_bytes(13UL, src_buf, DEV_SZ); /* unaligned user VA offset 13 */

	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	g_bo_flush_dcache_calls = 0; g_ev_n = 0;
	CHECK("unmapped_write_from_ro_user_pages_ok",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, 0ULL,
			   (u64)(SIM_USER_VA_BASE + 13UL), DEV_SZ) == 0 &&
	      (g_last_gup_flags & FOLL_WRITE) == 0u &&
	      g_user_pages[0].dirty_count == 0 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_peak <= 2 && g_kmap_lifo_errors == 0 &&
	      g_bo_flush_dcache_calls >= 4 &&
	      g_sync_to_dev_calls == 1 && g_sync_from_dev_calls == 0 &&
	      g_last_sync_daddr == (dma_addr_t)bo_dev->dev_addr &&
	      g_last_sync_len == DEV_SZ &&
	      g_ev_n >= 4 && g_ev_log[0] == EV_COPY_FROM_USER &&
	      g_ev_log[1] == EV_PIN_USER && g_ev_log[2] == EV_KMAP_BO &&
	      g_ev_log[g_ev_n - 1] == EV_SYNC_TO_DEV);

	read_sim_bo_bytes(64ULL, bo_snap, DEV_SZ);
	CHECK("unmapped_write_bo_backing_bytes_exact",
	      memcmp(bo_snap, src_buf, DEV_SZ) == 0);

	/* 2. Full read into writable user pages (verifies FOLL_WRITE set + dirty + sync before copy) */
	for (i = 0; i < 6u; ++i) {
		g_user_pages[i].writable = true;
		g_user_pages[i].dirty_count = 0;
		memset(g_user_pages[i].page.data, 0xAA, PAGE_SIZE);
	}
	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0; g_ev_n = 0;
	CHECK("unmapped_read_to_rw_user_pages_ok",
	      do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_dev, 0ULL,
			   (u64)(SIM_USER_VA_BASE + 29UL), DEV_SZ) == 0 &&
	      (g_last_gup_flags & FOLL_WRITE) != 0u &&
	      g_user_pages[0].dirty_count == 1 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_peak <= 2 && g_kmap_lifo_errors == 0 &&
	      g_sync_to_dev_calls == 0 && g_sync_from_dev_calls == 1 &&
	      g_last_sync_daddr == (dma_addr_t)bo_dev->dev_addr &&
	      g_last_sync_len == DEV_SZ &&
	      g_ev_n >= 4 && g_ev_log[0] == EV_COPY_FROM_USER &&
	      g_ev_log[1] == EV_PIN_USER &&
	      g_ev_log[2] == EV_SYNC_FROM_DEV && g_ev_log[3] == EV_KMAP_BO);

	read_sim_user_bytes(29UL, dst_buf, DEV_SZ);
	CHECK("unmapped_read_user_bytes_and_neighbors_exact",
	      memcmp(dst_buf, src_buf, DEV_SZ) == 0 &&
	      g_user_pages[0].page.data[28] == 0xAAu &&
	      g_user_pages[(29u + DEV_SZ) >> PAGE_SHIFT]
		      .page.data[(29u + DEV_SZ) & (PAGE_SIZE - 1u)] == 0xAAu);

	/* 3. Partial, cross-page (BO & user independently!), and 1..15 B unaligned head/tail */
	memcpy(shadow, src_buf, DEV_SZ);
	{
		static const struct { u64 off; unsigned long uoff; u64 sz; u8 tag; } cases[] = {
			{ 1ULL,         4095UL, 1ULL,    0x11u }, /* 1B unaligned */
			{ 3ULL,         4093UL, 5ULL,    0x22u }, /* 5B crossing user page */
			{ 4031ULL,      7UL,    15ULL,   0x33u }, /* 15B crossing BO page (64+4031=4095) */
			{ 4031ULL,      4091UL, 15ULL,   0x44u }, /* 15B crossing BOTH BO & user page! */
			{ 4090ULL,      4093UL, 4110ULL, 0x55u }, /* multi-page span */
			{ DEV_SZ - 15u, 4088UL, 15ULL,   0x66u }, /* 15B tail crossing user page */
			{ DEV_SZ - 1u,  1UL,    1ULL,    0x77u }, /* last byte of BO */
		};
		size_t ci;
		bool all_ok = true;

		for (ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
			u64 off = cases[ci].off;
			unsigned long uoff = cases[ci].uoff;
			u64 sz = cases[ci].sz;
			u8 tag = cases[ci].tag;
			size_t k;

			for (k = 0; k < (size_t)sz; ++k)
				src_buf[k] = (u8)((tag + k * 13u) & 0xFFu);
			fill_sim_user_bytes(uoff, src_buf, (size_t)sz);

			g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
			if (do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, off,
					 (u64)(SIM_USER_VA_BASE + uoff), sz) != 0 ||
			    g_sync_to_dev_calls != 1 || g_total_pinned_pages != 0 ||
			    g_kmap_live != 0 || g_kmap_lifo_errors != 0) {
				all_ok = false;
				break;
			}
			memcpy(shadow + off, src_buf, (size_t)sz);
			read_sim_bo_bytes(64ULL, bo_snap, DEV_SZ);
			if (memcmp(bo_snap, shadow, DEV_SZ) != 0) {
				all_ok = false;
				break;
			}

			memset(dst_buf, 0x3C, (size_t)sz);
			fill_sim_user_bytes(uoff + 8192UL, dst_buf, (size_t)sz);
			if (do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_dev, off,
					 (u64)(SIM_USER_VA_BASE + uoff + 8192UL), sz) != 0 ||
			    g_sync_from_dev_calls != 1 || g_total_pinned_pages != 0 ||
			    g_kmap_live != 0 || g_kmap_lifo_errors != 0) {
				all_ok = false;
				break;
			}
			read_sim_user_bytes(uoff + 8192UL, dst_buf, (size_t)sz);
			if (memcmp(dst_buf, src_buf, (size_t)sz) != 0) {
				all_ok = false;
				break;
			}
		}
		CHECK("unmapped_partial_cross_page_1_to_15b_ok", all_ok);
	}

	/* 4. Re-entrancy probe during unmapped page-bounce sync -> -EBUSY */
	g_reenter_armed   = true;
	g_reenter_on_sync = true;
	g_reenter_nf      = nf;
	g_reenter_handle  = h_dev;
	g_reenter_bo      = bo_dev;
	g_reenter_pin_seen = 0u;
	g_reenter_write_rc = 0;
	g_reenter_read_rc  = 0;
	g_reenter_destroy_rc = 0;
	CHECK("unmapped_active_dma_pin_blocks_ebusy",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, 0ULL,
			   (u64)(SIM_USER_VA_BASE), 64ULL) == 0 &&
	      g_reenter_pin_seen == 1u &&
	      g_reenter_write_rc == -EBUSY &&
	      g_reenter_read_rc == -EBUSY &&
	      g_reenter_destroy_rc == -EBUSY &&
	      bo_dev->dma_pin_count == 0u);
	g_reenter_on_sync = false;

	/* 5. Unmapped page-bounce error rollbacks (zero partial corruption & zero leaks!) */
	/* 5a. Invalid backing PFN on page 2 of 3 -> -EOPNOTSUPP before pinning or modifying bytes */
	read_sim_bo_bytes(64ULL, shadow, DEV_SZ);
	g_bo_pages[2].valid = false;
	g_gup_calls = 0; g_sync_to_dev_calls = 0;
	CHECK("unmapped_invalid_pfn_eopnotsupp_no_pin_no_corrupt",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, 0ULL,
			   (u64)SIM_USER_VA_BASE, DEV_SZ) == -EOPNOTSUPP &&
	      g_gup_calls == 0 && g_sync_to_dev_calls == 0 &&
	      g_total_pinned_pages == 0 && bo_dev->dma_pin_count == 0u);
	g_bo_pages[2].valid = true;
	read_sim_bo_bytes(64ULL, bo_snap, DEV_SZ);
	CHECK("unmapped_invalid_pfn_zero_partial_corruption",
	      memcmp(bo_snap, shadow, DEV_SZ) == 0);

	/* 5b. BO_READ into partially write-protected user pages -> -EFAULT before finish_for_cpu */
	g_user_pages[2].writable = false;
	g_sync_from_dev_calls = 0;
	memset(g_user_pages[0].page.data, 0xCC, PAGE_SIZE);
	CHECK("unmapped_read_write_protected_efault_rollback",
	      do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_dev, 0ULL,
			   (u64)SIM_USER_VA_BASE, 3ULL * PAGE_SIZE) == -EFAULT &&
	      g_sync_from_dev_calls == 0 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_kmap_live == 0 &&
	      g_user_pages[0].page.data[0] == 0xCCu &&
	      bo_dev->dma_pin_count == 0u);
	g_user_pages[2].writable = true;

	/* 5c. BO_WRITE from partially unmapped user pages -> -EFAULT, 0 partial BO corruption */
	g_user_pages[2].present = false;
	g_sync_to_dev_calls = 0;
	CHECK("unmapped_write_partial_unmapped_efault_no_corrupt",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, 0ULL,
			   (u64)SIM_USER_VA_BASE, 3ULL * PAGE_SIZE) == -EFAULT &&
	      g_sync_to_dev_calls == 0 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 && g_kmap_live == 0 &&
	      bo_dev->dma_pin_count == 0u);
	g_user_pages[2].present = true;
	read_sim_bo_bytes(64ULL, bo_snap, DEV_SZ);
	CHECK("unmapped_write_partial_unmapped_bo_unchanged",
	      memcmp(bo_snap, shadow, DEV_SZ) == 0);

	/* 5d. kmap_local_page failure injection (outer BO kmap and inner user kmap) -> 0 leaks */
	g_fail_kmap_countdown = 1; /* fails on outer BO kmap */
	CHECK("unmapped_kmap_bo_fail_efault_zero_leak",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_dev, 0ULL,
			   (u64)SIM_USER_VA_BASE, 128ULL) == -EFAULT &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_lifo_errors == 0 &&
	      bo_dev->dma_pin_count == 0u);

	g_fail_kmap_countdown = 2; /* outer BO kmap succeeds, inner user kmap fails -> outer kunmaps! */
	CHECK("unmapped_kmap_user_fail_efault_zero_leak",
	      do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_dev, 0ULL,
			   (u64)SIM_USER_VA_BASE, 128ULL) == -EFAULT &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_lifo_errors == 0 &&
	      bo_dev->dma_pin_count == 0u);

	/* 5e. finish_for_cpu failure on unmapped BO_READ unpins cleanly without marking dirty */
	{
		struct npu_transport_ops spy_ops = npu_plat_transport_ops;
		spy_ops.prep_for_device = spy_prep;
		spy_ops.finish_for_cpu  = spy_finish;
		nd->transport = &spy_ops;

		g_user_pages[0].dirty_count = 0;
		g_fail_spy_finish_rc = -EIO;
		CHECK("unmapped_finish_sync_fail_unpins_clean_not_dirty",
		      do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_dev, 0ULL,
				   (u64)SIM_USER_VA_BASE, 128ULL) == -EIO &&
		      g_user_pages[0].dirty_count == 0 &&
		      g_total_pinned_pages == 0 && g_sg_live == 0 && g_kmap_live == 0 &&
		      bo_dev->dma_pin_count == 0u);
		g_fail_spy_finish_rc = 0;
		nd->transport = &npu_plat_transport_ops;
	}

	/* 6. Multi-window bounded transfer (> 1 MiB = NPU_PLAT_BOUNCE_CHUNK_BYTES) */
	npu_bo_put(bo_dev);
	memset(&d, 0, sizeof(d));
	d.handle = h_dev;
	CHECK("unmapped_dev_bo_destroy_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);
	d.handle = h_pad;
	CHECK("unmapped_pad_bo_destroy_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0);

	memset(&c, 0, sizeof(c));
	c.size = BIG_SZ; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("unmapped_big_bo_create_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0);
	h_big = c.handle;

	for (i = 0; i < BIG_SZ; ++i)
		src_buf[i] = (u8)((i * 73u + (i >> 10)) & 0xFFu);
	fill_sim_user_bytes(7UL, src_buf, BIG_SZ);

	g_peak_pinned_pages = 0; g_gup_calls = 0;
	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	CHECK("unmapped_multi_window_write_bounded_pin_ok",
	      do_bo_rw_u64(nf, NPU_IOC_BO_WRITE, h_big, 0ULL,
			   (u64)(SIM_USER_VA_BASE + 7UL), BIG_SZ) == 0 &&
	      g_gup_calls == 2 &&
	      g_peak_pinned_pages <= 257 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_lifo_errors == 0 &&
	      g_sync_to_dev_calls == 1 && g_last_sync_len == BIG_SZ);

	g_peak_pinned_pages = 0; g_gup_calls = 0;
	g_sync_to_dev_calls = 0; g_sync_from_dev_calls = 0;
	CHECK("unmapped_multi_window_read_bounded_pin_ok",
	      do_bo_rw_u64(nf, NPU_IOC_BO_READ, h_big, 0ULL,
			   (u64)(SIM_USER_VA_BASE + 23UL), BIG_SZ) == 0 &&
	      g_gup_calls == 2 &&
	      g_peak_pinned_pages <= 257 &&
	      g_total_pinned_pages == 0 && g_sg_live == 0 &&
	      g_kmap_live == 0 && g_kmap_lifo_errors == 0 &&
	      g_sync_from_dev_calls == 1 && g_last_sync_len == BIG_SZ);

	read_sim_user_bytes(23UL, dst_buf, BIG_SZ);
	CHECK("unmapped_multi_window_bytes_exact",
	      memcmp(dst_buf, src_buf, BIG_SZ) == 0);

	d.handle = h_big;
	CHECK("unmapped_big_bo_destroy_and_zero_quota_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&d) == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL &&
	      nd->mem_free_bytes == POOL_SZ);

	npu_mem_release_file(nf);
	npu_file_put(nf);
	npu_dev_put(nd);
	free(bo_snap);
	free(shadow);
	free(dst_buf);
	free(src_buf);
}

int main(void)
{
	g_user_pages = calloc(SIM_USER_NUM_PAGES, sizeof(*g_user_pages));
	g_bo_pages   = calloc(SIM_BO_NUM_PAGES, sizeof(*g_bo_pages));
	if (!g_user_pages || !g_bo_pages)
		return 2;

	test_platform_reserved_pool_kvaddr();
	test_platform_dma_alloc_coherent();
	test_platform_unmapped_device_only_page_bounce();

	free(g_bo_pages);
	free(g_user_pages);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestD14b2PlatformBoRw(unittest.TestCase):
    """Stage 1 WP D1.4b-2 platform bounce BO_WRITE/BO_READ & fence/BUSY tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _cc_argv()
        if not cls.cc:
            raise unittest.SkipTest("no C compiler ($CC / gcc) available")
        base = get_build_dir("stage1_d1_4b_2_test")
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

    def test_platform_bo_rw_and_fence_busy_asan(self) -> None:
        src = self.work / "d1_4b_2_harness.c"
        src.write_text(D14B2_HARNESS_C, encoding="utf-8")
        exe = self.work / "d1_4b_2_harness"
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
            "plat_transport_ops_wired",
            "plat_bo_create_xor_both_einval",
            "plat_bo_create_xor_neither_einval",
            "plat_bo_create_ring_hint_only_einval",
            "plat_bo_create_unknown_flag_einval",
            "plat_dev_only_bo_create_ok",
            "plat_host_vis_bo_create_ok",
            "plat_foreign_dev_bo_create_ok",
            "plat_bo_lookup_ok",
            "plat_dev_only_bo_query_ok",
            "plat_dev_only_bo_map_rejected_einval",
            "plat_dev_only_mmap_rejected_einval",
            "plat_dev_only_bo_sync_to_dev_eopnotsupp",
            "plat_dev_only_bo_sync_from_dev_eopnotsupp",
            "plat_host_vis_bo_query_ok",
            "plat_dev_only_full_write_ok",
            "plat_dev_only_full_read_ok",
            "plat_dev_only_partial_cross_page_1_to_15b_ok",
            "plat_host_vis_rw_roundtrip_ok",
            "plat_coherent_skips_sync_ok",
            "plat_err_zero_size_einval",
            "plat_err_null_uptr_einval",
            "plat_err_bo_offset_overflow_einval",
            "plat_err_user_ptr_overflow_einval",
            "plat_err_oob_einval",
            "plat_err_foreign_eperm",
            "plat_err_unknown_enoent",
            "plat_err_access_ok_efault_before_sync",
            "plat_err_copy_from_user_efault",
            "plat_err_copy_to_user_efault",
            "plat_err_host_null_kvaddr_eopnotsupp",
            "plat_err_imported_userptr_eopnotsupp",
            "plat_err_imported_dmabuf_eopnotsupp",
            "plat_err_prep_sync_propagated",
            "plat_err_finish_sync_propagated_no_copy",
            "plat_err_quota_unchanged",
            "plat_active_dma_pin_blocks_write_read_destroy_ebusy",
            "plat_active_dma_pin_during_read_blocks_ebusy",
            "plat_inflight_fence_blocks_dev_bo_write_ebusy",
            "plat_inflight_fence_blocks_dev_bo_read_ebusy",
            "plat_inflight_fence_allows_unrelated_bo_ok",
            "plat_after_fence_complete_rw_ok",
            "plat_kref_bo_create_ok",
            "plat_kref_bo_destroy_retains_backing_until_fence_put",
            "plat_kref_bo_freed_after_fence_put",
            "plat_dev_only_destroy_ok",
            "plat_host_vis_destroy_ok",
            "plat_foreign_destroy_ok",
            "plat_kvaddr_zero_leaked_quota_and_pool",
            "plat_dma_coherent_alloc_dev_only_ok",
            "plat_dma_coherent_dev_only_query_ok",
            "plat_dma_coherent_dev_only_map_sync_rejected",
            "plat_dma_coherent_dev_only_rw_zero_streaming_sync",
            "plat_dma_coherent_dev_only_unaligned_7b_ok",
            "plat_dma_coherent_destroy_frees_dma_alloc",
            "unmapped_pad_bo_create_ok",
            "unmapped_dev_bo_create_ok",
            "unmapped_dev_bo_null_kvaddr_and_non_page_aligned_phys",
            "unmapped_write_from_ro_user_pages_ok",
            "unmapped_write_bo_backing_bytes_exact",
            "unmapped_read_to_rw_user_pages_ok",
            "unmapped_read_user_bytes_and_neighbors_exact",
            "unmapped_partial_cross_page_1_to_15b_ok",
            "unmapped_active_dma_pin_blocks_ebusy",
            "unmapped_invalid_pfn_eopnotsupp_no_pin_no_corrupt",
            "unmapped_invalid_pfn_zero_partial_corruption",
            "unmapped_read_write_protected_efault_rollback",
            "unmapped_write_partial_unmapped_efault_no_corrupt",
            "unmapped_write_partial_unmapped_bo_unchanged",
            "unmapped_kmap_bo_fail_efault_zero_leak",
            "unmapped_kmap_user_fail_efault_zero_leak",
            "unmapped_finish_sync_fail_unpins_clean_not_dirty",
            "unmapped_dev_bo_destroy_ok",
            "unmapped_pad_bo_destroy_ok",
            "unmapped_big_bo_create_ok",
            "unmapped_multi_window_write_bounded_pin_ok",
            "unmapped_multi_window_read_bounded_pin_ok",
            "unmapped_multi_window_bytes_exact",
            "unmapped_big_bo_destroy_and_zero_quota_ok",
        )
        for name in expected:
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", r.stdout)

    def test_legacy_kshim_and_arch_variants_syntax_clean(self) -> None:
        """bus/npu_platform.c compiles warning-free across unmodified KSHIM_H & arch/kernel variants."""
        variants = (
            [],
            ["-D__riscv"],
            ["-D__riscv", "-DCONFIG_RISCV_DMA_NONCOHERENT"],
            ["-DLINUX_VERSION_CODE=396032"],
        )
        for extra in variants:
            with self.subTest(extra=extra):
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
                        "-DCONFIG_OF",
                    ]
                    + extra
                    + self._kflags(self.legacy_shim)
                    + [str(KDIR / "bus" / "npu_platform.c")]
                )
                self.assertEqual(
                    r.returncode, 0, f"npu_platform.c {extra} failed:\n{r.stderr}"
                )
                self.assertNotIn(
                    "warning:", r.stderr, f"npu_platform.c {extra} warnings:\n{r.stderr}"
                )

    def test_rv32_npu_platform_no_64bit_div_helpers(self) -> None:
        """RV32 ILP32 compile of bus/npu_platform.c emits zero 64-bit libgcc div/mod helpers."""
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        if not rv_cc or not rv_nm:
            self.skipTest("riscv64-unknown-elf toolchain unavailable")

        rv_shim = self.work / "rv32_plat_shim"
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
        for tag, extra in (
            ("vexriscv", []),
            ("zicbom_noncoherent", ["-DCONFIG_RISCV_DMA_NONCOHERENT"]),
            ("linux_6_11", ["-DLINUX_VERSION_CODE=396032"]),
        ):
            with self.subTest(variant=tag):
                obj = self.work / f"npu_platform_{tag}_rv32.o"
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
                        "-DCONFIG_OF",
                        *extra,
                        *self._kflags(rv_shim),
                        str(KDIR / "bus" / "npu_platform.c"),
                        "-o",
                        str(obj),
                    ]
                )
                self.assertEqual(
                    r.returncode, 0, f"RV32 compile ({tag}) failed:\n{r.stderr}"
                )
                self.assertNotIn(
                    "warning:", r.stderr, f"RV32 warnings ({tag}):\n{r.stderr}"
                )
                nm_r = _run([rv_nm, "-u", str(obj)])
                self.assertEqual(nm_r.returncode, 0, nm_r.stderr)
                undefs = {tok.split()[-1] for tok in nm_r.stdout.splitlines() if tok.strip()}
                self.assertEqual(
                    undefs & forbidden,
                    set(),
                    f"npu_platform.c ({tag}) references forbidden RV32 64-bit div helpers: "
                    f"{undefs & forbidden}",
                )


if __name__ == "__main__":
    unittest.main()
