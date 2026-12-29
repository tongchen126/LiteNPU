#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.9 + L3.1(USERPTR): End-to-End ``USERPTR`` Zero-Copy Import Tests.

Verifies shared-memory kernel ``NPU_IOC_BO_IMPORT_USERPTR`` (``0x19``),
conditional ``FOLL_WRITE``, explicit ``VM_PFNMAP``/``VM_IO`` VMA rejection,
IOMMU-less ``> 4 KiB`` fragmentation rejection -> staging fallback error
mapping, ``BO_QUERY`` (``0x18``) metadata population, ``BO_SYNC`` cache
maintenance, teardown safety, ``backend_npu_dev.c`` + ``litenpu_bo.c``
integration, ``LITENPU_1.1`` dynamic symbol export, and RV32 ILP32
64-bit-division-free compilation:

  1. Real kernel ``npu_mem.c`` + ``npu_ops.c`` + ``npu_main.c`` +
     ``bus/npu_platform.c`` under ASAN+UBSAN with full VMA / GUP / SG / DMA
     shim (``KSHIM_HAS_USER_PAGES_API=1``, ``KSHIM_HAS_PLAT_PFN_API=1``,
     ``KSHIM_HAS_USERPTR_VMA_API=1``):
       - Positive: RO input import on RO/COW page (``FOLL_WRITE == 0``,
         ``FOLL_LONGTERM == 0``), RW output import (``FOLL_WRITE != 0``,
         dirty on unpin), multi-page physically contiguous ``> 4 KiB`` and
         cross-page 64B-aligned imports, coalesced IOMMU single-SG import,
         multi-VMA contiguous RAM import, ``BO_QUERY`` exact metadata,
         ``BO_SYNC`` TO_DEV/FROM_DEV (non-coherent pool, non-coherent
         ``litex,npu-axi``, and coherent zero-sync), plus ``BO_DESTROY``,
         in-flight fence ``kref`` retention, active ``dma_pin_count``
         ``-EBUSY``, ``fd release``, and ``device remove`` teardown
         (0 leaked pages / SG / DMA maps / quota).
       - Negative: ``VM_PFNMAP`` & ``VM_IO`` VMAs (single & multi-VMA) ->
         ``-EINVAL`` with 0 GUP calls; unmapped VMA / gap -> ``-EFAULT``;
         RO page with ``WRITE`` flag -> ``-EFAULT``; IOMMU-less ``> 4 KiB``
         non-contiguous / straddling / reversed pages -> deterministic
         ``-EOPNOTSUPP`` with 0 leaked pages; ``dma_phys_offset`` underflow
         & ``phys_addr_bits`` overflow -> ``-EOVERFLOW``; unaligned ``<64B``,
         zero size, NULL ptr, unknown flags, non-zero reserved, bad ABI /
         struct_size, invalid ``usage`` (``7``, ``8``), wrap overflow ->
         ``-EINVAL``; quota exceeded -> ``-ENOSPC``; ``copy_to_user`` fault
         rollback -> ``-EFAULT`` (not dirtied); ``BO_MAP`` / ``mmap`` ->
         ``-EINVAL``; ``BO_WRITE`` / ``BO_READ`` -> ``-EOPNOTSUPP``;
         ``mem_is_device_local == 1`` -> ``-EOPNOTSUPP``.
  2. Real kernel ``bus/npu_pci.c`` + ``npu_mem.c`` + ``npu_ops.c`` +
     ``npu_main.c`` under ASAN+UBSAN:
       - Confirms ``npu_pci_transport_ops.bo_import_userptr == NULL`` and
         discrete PCIe VRAM strictly returns ``-EOPNOTSUPP`` with 0 GUP calls.
  3. Userspace ``backend_npu_dev.c`` + ``litenpu_bo.c`` end-to-end ASAN+UBSAN
     integration:
       - ``litenpu_bo_alloc_caps`` advertises ``LITENPU_BO_CAP_IMPORT_USERPTR``,
         ``supported_import_flags == LITENPU_BO_IMPORT_FLAG_WRITE``, and
         ``userptr_align_bytes == 64`` IFF ``mem_is_device_local == 0``;
         discrete PCIe VRAM keeps all three clear.
       - ``litenpu_bo_import_userptr`` RO/RW roundtrip via ``0x19`` +
         ``0x18 BO_QUERY``, ``litenpu_bo_size``/``host_ptr``/``sync``/``rw``,
         0 ``munmap`` on ``litenpu_bo_free`` & ``litenpu_close``, and kernel
         fragmentation ``-EOPNOTSUPP`` -> ``LITENPU_ERR_UNSUPPORTED_OP``.
  4. Dynamic export check (``nm -D``) confirming
     ``litenpu_bo_import_userptr@@LITENPU_1.1`` is exported in freshly built
     ``liblitenpu.so``.
  5. RV32 ILP32 64-bit-div-free compile check & arch/version compile check on
     ``npu_platform.c``, ``npu_mem.c``, and ``npu_ops.c``.

All generated artifacts stay under ``${LITENPU_BUILD_DIR:-build}``; zero
hardcoded absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.test_v4_kernel_graph_and_uapi import (  # noqa: E402
    KDIR,
    KSHIM_H,
    REPO_ROOT,
    SHIM_HEADERS,
    _cc_argv,
    _run,
)

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_EXTRA_D19_SHIM = r'''
/* D1.9 extended kernel shim: enables 100% real user-page, PFN, VMA & SG sync paths. */
#define KSHIM_HAS_USER_PAGES_API  1
#define KSHIM_HAS_PLAT_PFN_API    1
#define KSHIM_HAS_USERPTR_VMA_API 1

#ifndef FOLL_WRITE
#define FOLL_WRITE    (1u << 0)
#endif
#ifndef FOLL_LONGTERM
#define FOLL_LONGTERM (1u << 16)
#endif
#ifndef PAGE_MASK
#define PAGE_MASK (~(PAGE_SIZE - 1UL))
#endif
#ifndef VM_PFNMAP
#define VM_PFNMAP 0x00000400UL
#endif
#ifndef VM_IO
#define VM_IO     0x00004000UL
#endif

struct mm_struct {
	int mmap_lock_depth;
	int dummy;
};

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

extern void mmap_read_lock(struct mm_struct *mm);
extern void mmap_read_unlock(struct mm_struct *mm);
extern struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr);
'''


def _build_d19_kshim() -> str:
    """Extend KSHIM_H with injectable uaccess, mm_struct/VMA flags, and real USERPTR APIs."""
    old_from = (
        "static inline unsigned long copy_from_user"
        "(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }"
    )
    old_to = (
        "static inline unsigned long copy_to_user"
        "(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }"
    )
    old_task = "struct task_struct { int tgid; int pid; char comm[16]; };"
    old_vma = (
        "struct vm_area_struct {\n"
        "\tunsigned long vm_start, vm_end, vm_pgoff;\n"
        "\tunsigned long vm_page_prot;"
    )
    for needle in (old_from, old_to, old_task, old_vma):
        if needle not in KSHIM_H:
            raise AssertionError(f"Expected KSHIM_H marker missing: {needle[:60]!r}")

    patched = (
        KSHIM_H.replace(
            old_from,
            "extern unsigned long kshim_copy_from_user(void *to, const void *from, unsigned long n);\n"
            "static inline unsigned long copy_from_user(void *to, const void *from, unsigned long n) "
            "{ return kshim_copy_from_user(to, from, n); }",
            1,
        )
        .replace(
            old_to,
            "extern unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n);\n"
            "static inline unsigned long copy_to_user(void *to, const void *from, unsigned long n) "
            "{ return kshim_copy_to_user(to, from, n); }",
            1,
        )
        .replace(
            old_task,
            "struct mm_struct;\n"
            "struct task_struct { int tgid; int pid; char comm[16]; struct mm_struct *mm; };",
            1,
        )
        .replace(
            old_vma,
            "struct vm_area_struct {\n"
            "\tunsigned long vm_start, vm_end, vm_pgoff;\n"
            "\tunsigned long vm_flags;\n"
            "\tunsigned long vm_page_prot;",
            1,
        )
    )
    end_guard = "#endif /* KSHIM_H */"
    if end_guard not in patched:
        raise AssertionError("KSHIM_H end guard missing")
    return patched.replace(end_guard, _EXTRA_D19_SHIM + "\n" + end_guard, 1)


D19_PLAT_HARNESS_C = r'''/* ASAN+UBSAN host harness for Stage 1 WP D1.9 on real
 * core/npu_mem.c + core/npu_ops.c + core/npu_main.c + bus/npu_platform.c.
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

/* ---- Kernel boilerplate stubs --------------------------------------------------------------- */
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

/* ---- Simulated VMA, Page Table, SG, DMA & Cache Sync Audit Engine --------------------------- */

#define SIM_NUM_PAGES    32u
#define SIM_USER_VA_BASE 0x20000000UL
#define SIM_DMA_PHYS_OFF 0x40000000ULL
#define SIM_PHYS_BASE    0x41000000ULL
#define SIM_MAX_VMAS     8u

struct sim_page_meta {
	struct page page;
	bool        present;
	bool        writable;
	int         pin_count;
	int         dirty_count;
	u64         dma_addr;
};

static struct sim_page_meta g_pages[SIM_NUM_PAGES];
static struct mm_struct g_mm;
static struct vm_area_struct g_vmas[SIM_MAX_VMAS];
static unsigned int g_num_vmas;

static int g_total_pinned;
static int g_gup_calls;
static unsigned int g_last_gup_flags;
static int g_unpin_calls;
static int g_unpin_dirty_calls;
static bool g_last_unpin_dirty;
static int g_sg_live;
static int g_dma_map_live;
static enum dma_data_direction g_last_dma_dir;
static bool g_coalesce_iommu_sg;
static int g_sg_sync_dev_calls;
static int g_sg_sync_cpu_calls;
static enum dma_data_direction g_last_sg_sync_dev_dir;
static enum dma_data_direction g_last_sg_sync_cpu_dir;
static int g_single_sync_dev_calls;
static int g_single_sync_cpu_calls;
static int g_mmap_lock_imbalance;
static int g_fail_copy_to_user_countdown;

static void sim_vmas_set_default(void)
{
	memset(g_vmas, 0, sizeof(g_vmas));
	g_vmas[0].vm_start = SIM_USER_VA_BASE;
	g_vmas[0].vm_end   = SIM_USER_VA_BASE + ((unsigned long)SIM_NUM_PAGES << PAGE_SHIFT);
	g_vmas[0].vm_flags = 0UL;
	g_num_vmas = 1u;
}

static void sim_reset(void)
{
	unsigned int i;

	for (i = 0u; i < SIM_NUM_PAGES; ++i) {
		memset(&g_pages[i], 0, sizeof(g_pages[i]));
		g_pages[i].present  = true;
		g_pages[i].writable = true;
		g_pages[i].dma_addr = SIM_PHYS_BASE + ((u64)i << PAGE_SHIFT);
	}
	memset(&g_mm, 0, sizeof(g_mm));
	current->mm = &g_mm;
	sim_vmas_set_default();
	g_total_pinned          = 0;
	g_gup_calls             = 0;
	g_last_gup_flags        = 0u;
	g_unpin_calls           = 0;
	g_unpin_dirty_calls     = 0;
	g_last_unpin_dirty      = false;
	g_sg_live               = 0;
	g_dma_map_live          = 0;
	g_last_dma_dir          = DMA_BIDIRECTIONAL;
	g_coalesce_iommu_sg     = false;
	g_sg_sync_dev_calls     = 0;
	g_sg_sync_cpu_calls     = 0;
	g_last_sg_sync_dev_dir  = DMA_BIDIRECTIONAL;
	g_last_sg_sync_cpu_dir  = DMA_BIDIRECTIONAL;
	g_single_sync_dev_calls = 0;
	g_single_sync_cpu_calls = 0;
	g_mmap_lock_imbalance   = 0;
	g_fail_copy_to_user_countdown = 0;
}

static struct sim_page_meta *sim_meta_from_page(struct page *p)
{
	unsigned int i;

	for (i = 0u; i < SIM_NUM_PAGES; ++i) {
		if (&g_pages[i].page == p)
			return &g_pages[i];
	}
	return NULL;
}

void mmap_read_lock(struct mm_struct *mm)
{
	if (!mm) {
		g_mmap_lock_imbalance++;
		return;
	}
	mm->mmap_lock_depth++;
}

void mmap_read_unlock(struct mm_struct *mm)
{
	if (!mm || mm->mmap_lock_depth <= 0) {
		g_mmap_lock_imbalance++;
		return;
	}
	mm->mmap_lock_depth--;
}

struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{
	unsigned int i;

	if (!mm || mm->mmap_lock_depth <= 0) {
		g_mmap_lock_imbalance++;
		return NULL;
	}
	/* Return first VMA with vm_end > addr (assumes sorted g_vmas). */
	for (i = 0u; i < g_num_vmas; ++i) {
		if (g_vmas[i].vm_end > addr)
			return &g_vmas[i];
	}
	return NULL;
}

bool kshim_access_ok(const void __user *addr, unsigned long size)
{
	return addr != NULL && size > 0UL;
}

unsigned long kshim_copy_from_user(void *to, const void *from, unsigned long n)
{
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

int kshim_pfn_valid(unsigned long pfn) { (void)pfn; return 0; }
struct page *kshim_pfn_to_page(unsigned long pfn) { (void)pfn; return NULL; }

int pin_user_pages_fast(unsigned long start, int nr_pages,
			unsigned int gup_flags, struct page **pages)
{
	int pinned = 0;

	/* Verify caller does NOT hold mmap_read_lock during pin_user_pages_fast! */
	if (g_mm.mmap_lock_depth != 0)
		g_mmap_lock_imbalance++;

	g_gup_calls++;
	g_last_gup_flags = gup_flags;

	if (nr_pages <= 0 || (start & (PAGE_SIZE - 1UL)) != 0UL)
		return -EINVAL;
	if (start < SIM_USER_VA_BASE)
		return -EFAULT;

	while (pinned < nr_pages) {
		unsigned long idx = ((start - SIM_USER_VA_BASE) >> PAGE_SHIFT) +
				    (unsigned long)pinned;
		if (idx >= SIM_NUM_PAGES)
			return pinned > 0 ? pinned : -EFAULT;
		if (!g_pages[idx].present)
			return pinned > 0 ? pinned : -EFAULT;
		if ((gup_flags & FOLL_WRITE) != 0u && !g_pages[idx].writable)
			return pinned > 0 ? pinned : -EFAULT;

		g_pages[idx].pin_count++;
		g_total_pinned++;
		pages[pinned] = &g_pages[idx].page;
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
			g_total_pinned--;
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
	g_last_unpin_dirty = make_dirty;
	for (i = 0UL; i < npages; ++i) {
		struct sim_page_meta *m = sim_meta_from_page(pages[i]);
		if (m && m->pin_count > 0) {
			if (make_dirty)
				m->dirty_count++;
			m->pin_count--;
			g_total_pinned--;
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

int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs)
{
	unsigned int i;
	unsigned long total = 0UL;

	(void)attrs;
	if (!dev || !sgt || !sgt->sgl || sgt->orig_nents == 0u)
		return -EINVAL;

	if (g_coalesce_iommu_sg) {
		struct sim_page_meta *m0 = sim_meta_from_page(sgt->sgl[0].page_link);
		if (!m0)
			return -EFAULT;
		for (i = 0u; i < sgt->orig_nents; ++i)
			total += sgt->sgl[i].length;
		sgt->sgl[0].dma_address = m0->dma_addr + (u64)sgt->sgl[0].offset;
		sgt->sgl[0].dma_length  = (unsigned int)total;
		sgt->sgl[0].end         = 1;
		sgt->nents              = 1u;
	} else {
		for (i = 0u; i < sgt->orig_nents; ++i) {
			struct sim_page_meta *m = sim_meta_from_page(sgt->sgl[i].page_link);
			if (!m)
				return -EFAULT;
			sgt->sgl[i].dma_address = m->dma_addr + (u64)sgt->sgl[i].offset;
			sgt->sgl[i].dma_length  = sgt->sgl[i].length;
		}
		sgt->nents = sgt->orig_nents;
	}
	g_last_dma_dir = dir;
	g_dma_map_live++;
	return 0;
}

void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev;
	(void)sgt;
	(void)dir;
	(void)attrs;
	if (g_dma_map_live > 0) {
		g_dma_map_live--;
	} else {
		g_fail++;
		printf("FAIL dma_unmap_sgtable_underflow\n");
	}
}

void dma_sync_sg_for_device(struct device *dev, struct scatterlist *sg, int nents,
			    enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nents;
	g_sg_sync_dev_calls++;
	g_last_sg_sync_dev_dir = dir;
}

void dma_sync_sg_for_cpu(struct device *dev, struct scatterlist *sg, int nents,
			 enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nents;
	g_sg_sync_cpu_calls++;
	g_last_sg_sync_cpu_dir = dir;
}

void dma_sync_single_for_device(struct device *dev, dma_addr_t d, size_t l,
				enum dma_data_direction dir)
{
	(void)dev; (void)d; (void)l; (void)dir;
	g_single_sync_dev_calls++;
}

void dma_sync_single_for_cpu(struct device *dev, dma_addr_t d, size_t l,
			     enum dma_data_direction dir)
{
	(void)dev; (void)d; (void)l; (void)dir;
	g_single_sync_cpu_calls++;
}

void *dma_alloc_coherent(struct device *d, size_t sz, dma_addr_t *h, gfp_t g)
{
	(void)d; (void)g;
	*h = 0x05000000ULL;
	return calloc(1, sz ? sz : 1);
}
void dma_free_coherent(struct device *d, size_t sz, void *p, dma_addr_t h)
{ (void)d; (void)sz; (void)h; free(p); }
int dma_mmap_coherent(struct device *d, struct vm_area_struct *v, void *c, dma_addr_t h, size_t s)
{ (void)d; (void)v; (void)c; (void)h; (void)s; return 0; }
void *kmap_local_page(struct page *p) { return p ? p->data : NULL; }
void kunmap_local(const void *p) { (void)p; }
void flush_dcache_page(struct page *p) { (void)p; }

/* ---- Test Fixture Helper -------------------------------------------------------------------- */

static struct device g_fake_dev = { .name = "npu-plat-sim" };
static u8 g_pool_backing[65536];

static struct npu_dev *make_plat_dev(bool has_pool, bool coherent, u8 addr_bits)
{
	struct npu_dev *nd = npu_dev_alloc(&g_fake_dev);
	if (!nd)
		return NULL;
	nd->transport           = &npu_plat_transport_ops;
	nd->mem_is_device_local = 0u;
	nd->dma_phys_offset     = SIM_DMA_PHYS_OFF;
	nd->dma_coherent        = coherent;
	nd->phys_addr_bits      = addr_bits;
	nd->pool_phys_base      = SIM_DMA_PHYS_OFF + 0x00100000ULL;
	nd->pool_size           = has_pool ? sizeof(g_pool_backing) : 0ULL;
	nd->pool_vaddr          = has_pool ? g_pool_backing : NULL;
	npu_plat_configure_mem_backend(nd, has_pool ? NPU_MEM_KIND_CARVEOUT :
						      NPU_MEM_KIND_DMA_COHERENT);
	nd->mem_total_bytes     = 65536ULL;
	nd->per_fd_quota_bytes  = 65536ULL;
	nd->ldev                = (litenpu_device_t *)(uintptr_t)0x1u;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	if (npu_pool_init(nd) != 0) {
		npu_dev_put(nd);
		return NULL;
	}
	nd->core_inited = true;
	return nd;
}

static struct npu_file *make_open_file(struct npu_dev *nd)
{
	struct npu_file *nf = kzalloc(sizeof(*nf), GFP_KERNEL);
	if (!nf)
		return NULL;
	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	mutex_lock(&nd->obj_lock);
	list_add_tail(&nf->file_node, &nd->file_list);
	mutex_unlock(&nd->obj_lock);
	return nf;
}

static void close_open_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;
	mutex_lock(&nd->obj_lock);
	nf->closing = true;
	if (!list_empty(&nf->file_node))
		list_del_init(&nf->file_node);
	mutex_unlock(&nd->obj_lock);
	npu_mem_release_file(nf);
	npu_file_put(nf);
}

static void init_imp_req(struct npu_ioc_bo_import_userptr *req,
			 unsigned long addr, u64 size, u32 usage, u32 flags)
{
	memset(req, 0, sizeof(*req));
	req->abi_version = NPU_UAPI_ABI_VERSION;
	req->struct_size = (u32)sizeof(*req);
	req->user_ptr    = (u64)addr;
	req->size        = size;
	req->usage       = usage;
	req->flags       = flags;
}

int main(void)
{
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_ioc_bo_import_userptr imp;
	struct npu_ioc_bo_query q;
	struct npu_ioc_bo_sync syn;
	struct npu_ioc_bo_map mp;
	struct npu_ioc_bo_destroy des;
	struct npu_ioc_bo_rw rw;
	struct npu_bo *bo;
	struct file fake_filp;
	struct vm_area_struct fake_vma;
	u8 bounce_buf[64];
	u64 pool_free_before;
	long rc;

	/* Verify platform transport wires bo_import_userptr. */
	CHECK("plat_transport_has_bo_import_userptr",
	      npu_plat_transport_ops.bo_import_userptr != NULL);

	/* ==== 1. Positive RO input import on RO/COW page (FOLL_WRITE == 0) ==== */
	sim_reset();
	g_pages[0].writable = false; /* Read-only / COW page! */
	nd = make_plat_dev(true, false, 32u);
	nf = make_open_file(nd);
	pool_free_before = nd->mem_free_bytes;

	init_imp_req(&imp, SIM_USER_VA_BASE + 128UL, 192ULL, NPU_SPACE_INPUT, 0u);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("ro_import_succeeds_on_cow_ro_page",
	      rc == 0 && imp.bo_handle != 0u && imp.reserved == 0u &&
	      g_gup_calls == 1 &&
	      g_last_gup_flags == 0u &&
	      (g_last_gup_flags & FOLL_WRITE) == 0u &&
	      (g_last_gup_flags & FOLL_LONGTERM) == 0u &&
	      g_last_dma_dir == DMA_TO_DEVICE &&
	      g_total_pinned == 1 && g_sg_live == 1 && g_dma_map_live == 1 &&
	      g_mmap_lock_imbalance == 0 &&
	      nd->mem_free_bytes == pool_free_before &&
	      nf->bo_count == 1ULL && nf->mem_bytes == 192ULL);

	bo = idr_find(&nd->bo_idr, imp.bo_handle);
	CHECK("ro_bo_internal_fields_exact",
	      bo != NULL && bo->is_userptr && bo->userptr_flags == 0u &&
	      bo->mem_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR &&
	      bo->kvaddr == NULL && bo->size == 192ULL && bo->alloc_size == 192ULL &&
	      bo->align == 64ULL &&
	      bo->phys_addr == (SIM_PHYS_BASE + 128ULL) &&
	      bo->dev_addr == (SIM_PHYS_BASE + 128ULL - SIM_DMA_PHYS_OFF));

	/* BO_QUERY exact metadata */
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = (u32)sizeof(q);
	q.bo_handle   = imp.bo_handle;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_QUERY, (unsigned long)&q);
	CHECK("ro_bo_query_exact_metadata",
	      rc == 0 &&
	      q.abi_version == NPU_UAPI_ABI_VERSION &&
	      q.struct_size == 64u &&
	      q.bo_handle == imp.bo_handle &&
	      q.flags == 0u &&
	      q.size == 192ULL &&
	      q.alloc_size == 192ULL &&
	      q.align == 64ULL &&
	      q.memory_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR &&
	      q.usage == NPU_SPACE_INPUT &&
	      q.can_mmap == 0u &&
	      q.can_sync == 1u &&
	      q.reserved[0] == 0u && q.reserved[1] == 0u);

	/* BO_SYNC TO_DEVICE & FROM_DEVICE on non-coherent platform uses SG sync (never single) */
	memset(&syn, 0, sizeof(syn));
	syn.handle = imp.bo_handle;
	syn.offset = 0ULL;
	syn.size   = 192ULL;
	syn.dir    = NPU_BO_SYNC_TO_DEVICE;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&syn);
	CHECK("ro_bo_sync_to_dev_sg_sync",
	      rc == 0 && g_sg_sync_dev_calls == 1 && g_last_sg_sync_dev_dir == DMA_TO_DEVICE &&
	      g_single_sync_dev_calls == 0);

	syn.dir = NPU_BO_SYNC_FROM_DEVICE;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&syn);
	CHECK("ro_bo_sync_from_dev_safe_dir",
	      rc == 0 && g_sg_sync_cpu_calls == 1 && g_last_sg_sync_cpu_dir == DMA_TO_DEVICE &&
	      g_single_sync_cpu_calls == 0);

	/* BO_MAP & mmap() strictly rejected on IMPORTED_USERPTR */
	memset(&mp, 0, sizeof(mp));
	mp.handle = imp.bo_handle;
	CHECK("userptr_bo_map_rejected",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_MAP, (unsigned long)&mp) == -EINVAL);

	memset(&fake_filp, 0, sizeof(fake_filp));
	memset(&fake_vma, 0, sizeof(fake_vma));
	fake_filp.private_data = nf;
	fake_vma.vm_pgoff = imp.bo_handle;
	fake_vma.vm_start = 0x70000000UL;
	fake_vma.vm_end   = 0x70001000UL;
	CHECK("userptr_mmap_rejected", npu_bo_mmap(&fake_filp, &fake_vma) == -EINVAL);

	/* BO_WRITE & BO_READ on IMPORTED_USERPTR return -EOPNOTSUPP */
	memset(&rw, 0, sizeof(rw));
	rw.abi_version = NPU_UAPI_ABI_VERSION;
	rw.struct_size = (u32)sizeof(rw);
	rw.bo_handle   = imp.bo_handle;
	rw.user_ptr    = (u64)(uintptr_t)bounce_buf;
	rw.size        = sizeof(bounce_buf);
	CHECK("userptr_bo_write_read_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_READ, (unsigned long)&rw) == -EOPNOTSUPP);

	/* Active dma_pin_count blocks BO_DESTROY with -EBUSY */
	CHECK("userptr_destroy_busy_when_dma_pinned",
	      npu_bo_dma_pin_try(nf, bo) == 0);
	memset(&des, 0, sizeof(des));
	des.handle = imp.bo_handle;
	CHECK("userptr_destroy_returns_ebusy",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des) == -EBUSY);
	npu_bo_dma_unpin(bo);

	/* BO_DESTROY unpins RO page cleanly with make_dirty=false */
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);
	CHECK("ro_destroy_unpins_cleanly_not_dirty",
	      rc == 0 && g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_unpin_dirty_calls == 1 && !g_last_unpin_dirty &&
	      g_pages[0].dirty_count == 0 &&
	      nd->mem_free_bytes == pool_free_before &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* ==== 2. Positive RW output import (FOLL_WRITE != 0, dirty on unpin) ==== */
	sim_reset();
	init_imp_req(&imp, SIM_USER_VA_BASE + 64UL, 100ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("rw_import_sets_foll_write_no_longterm",
	      rc == 0 && imp.bo_handle != 0u &&
	      (g_last_gup_flags & FOLL_WRITE) != 0u &&
	      (g_last_gup_flags & FOLL_LONGTERM) == 0u &&
	      g_last_dma_dir == DMA_BIDIRECTIONAL &&
	      g_total_pinned == 1 && nf->mem_bytes == 128ULL); /* ALIGN(100, 64) == 128 */

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = (u32)sizeof(q);
	q.bo_handle   = imp.bo_handle;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_QUERY, (unsigned long)&q);
	CHECK("rw_bo_query_size_and_alloc_size",
	      rc == 0 && q.flags == NPU_BO_USERPTR_FLAG_WRITE &&
	      q.size == 100ULL && q.alloc_size == 128ULL && q.align == 64ULL &&
	      q.memory_kind == NPU_BO_MEM_KIND_IMPORTED_USERPTR &&
	      q.usage == NPU_SPACE_OUTPUT && q.can_mmap == 0u && q.can_sync == 1u);

	memset(&syn, 0, sizeof(syn));
	syn.handle = imp.bo_handle;
	syn.dir    = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&syn);
	CHECK("rw_bo_sync_both_dirs",
	      rc == 0 && g_sg_sync_dev_calls == 1 && g_last_sg_sync_dev_dir == DMA_TO_DEVICE &&
	      g_sg_sync_cpu_calls == 1 && g_last_sg_sync_cpu_dir == DMA_FROM_DEVICE);

	memset(&des, 0, sizeof(des));
	des.handle = imp.bo_handle;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);
	CHECK("rw_destroy_marks_dirty_and_zero_leaks",
	      rc == 0 && g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_unpin_dirty_calls == 1 && g_last_unpin_dirty &&
	      g_pages[0].dirty_count == 1 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* ==== 3. Multi-page physically contiguous >4 KiB, cross-page, IOMMU coalesced, multi-VMA ==== */
	sim_reset();
	init_imp_req(&imp, SIM_USER_VA_BASE, 12288ULL, NPU_SPACE_ARENA, NPU_BO_USERPTR_FLAG_WRITE);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("multipage_12k_contiguous_import_ok",
	      rc == 0 && imp.bo_handle != 0u && g_total_pinned == 3 &&
	      nf->mem_bytes == 12288ULL);
	des.handle = imp.bo_handle;
	CHECK("multipage_12k_destroy_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des) == 0 &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_pages[0].dirty_count == 1 && g_pages[1].dirty_count == 1 &&
	      g_pages[2].dirty_count == 1 && nf->mem_bytes == 0ULL);

	/* Cross-page 64B-aligned span (0xFC0 + 128 across 2 contiguous pages) */
	sim_reset();
	init_imp_req(&imp, SIM_USER_VA_BASE + 0xFC0UL, 128ULL, NPU_SPACE_INPUT, 0u);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	bo = (rc == 0) ? idr_find(&nd->bo_idr, imp.bo_handle) : NULL;
	CHECK("cross_page_64b_contiguous_ok",
	      rc == 0 && bo != NULL && g_total_pinned == 2 &&
	      bo->dev_addr == (SIM_PHYS_BASE + 0xFC0ULL - SIM_DMA_PHYS_OFF));
	des.handle = imp.bo_handle;
	(void)npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);
	CHECK("cross_page_destroy_zero_leaks", g_total_pinned == 0 && g_dma_map_live == 0);

	/* Coalesced single-SG IOMMU case (>4 KiB) */
	sim_reset();
	g_coalesce_iommu_sg = true;
	init_imp_req(&imp, SIM_USER_VA_BASE, 16384ULL, NPU_SPACE_WEIGHTS, 0u);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("iommu_coalesced_single_sg_ok", rc == 0 && g_total_pinned == 4);
	des.handle = imp.bo_handle;
	(void)npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);
	CHECK("iommu_coalesced_destroy_zero_leaks", g_total_pinned == 0 && g_dma_map_live == 0);

	/* Two adjacent normal RAM VMAs spanning 8 KiB */
	sim_reset();
	g_vmas[0].vm_start = SIM_USER_VA_BASE;
	g_vmas[0].vm_end   = SIM_USER_VA_BASE + PAGE_SIZE;
	g_vmas[0].vm_flags = 0UL;
	g_vmas[1].vm_start = SIM_USER_VA_BASE + PAGE_SIZE;
	g_vmas[1].vm_end   = SIM_USER_VA_BASE + 2UL * PAGE_SIZE;
	g_vmas[1].vm_flags = 0UL;
	g_num_vmas = 2u;
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_INPUT, 0u);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("multi_vma_contiguous_ram_ok",
	      rc == 0 && g_total_pinned == 2 && g_mmap_lock_imbalance == 0);
	des.handle = imp.bo_handle;
	(void)npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);
	CHECK("multi_vma_destroy_zero_leaks", g_total_pinned == 0);

	/* ==== 4. Non-coherent litex,npu-axi (has_reserved_pool=false) & coherent BO_SYNC ==== */
	close_open_file(nf);
	npu_dev_put(nd);

	sim_reset();
	nd = make_plat_dev(false, false, 40u); /* litex,npu-axi non-coherent */
	nf = make_open_file(nd);
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	memset(&syn, 0, sizeof(syn));
	syn.handle = imp.bo_handle;
	syn.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("axi_noncoherent_no_pool_userptr_sync_works",
	      rc == 0 &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&syn) == 0 &&
	      g_sg_sync_dev_calls == 1 && g_sg_sync_cpu_calls == 1);
	close_open_file(nf);
	npu_dev_put(nd);
	CHECK("axi_close_zero_leaks", g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0);

	sim_reset();
	nd = make_plat_dev(true, true, 32u); /* dma_coherent = true */
	nf = make_open_file(nd);
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	memset(&syn, 0, sizeof(syn));
	syn.handle = imp.bo_handle;
	syn.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("coherent_userptr_sync_skips_sg_sync",
	      rc == 0 &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&syn) == 0 &&
	      g_sg_sync_dev_calls == 0 && g_sg_sync_cpu_calls == 0);
	close_open_file(nf);
	npu_dev_put(nd);
	CHECK("coherent_close_zero_leaks", g_total_pinned == 0 && g_dma_map_live == 0);

	/* ==== 5. NEGATIVE MATRIX ==== */
	nd = make_plat_dev(true, false, 32u);
	nf = make_open_file(nd);

	/* 5a. VM_PFNMAP & VM_IO single-VMA and second-VMA rejection (0 GUP calls!) */
	sim_reset();
	g_vmas[0].vm_flags = VM_PFNMAP;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_vm_pfnmap_single_zero_gup",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL &&
	      g_gup_calls == 0 && g_total_pinned == 0 && g_mmap_lock_imbalance == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	sim_reset();
	g_vmas[0].vm_flags = VM_IO;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_vm_io_single_zero_gup",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL &&
	      g_gup_calls == 0 && g_total_pinned == 0 && g_mmap_lock_imbalance == 0);

	sim_reset();
	g_vmas[0].vm_start = SIM_USER_VA_BASE;
	g_vmas[0].vm_end   = SIM_USER_VA_BASE + PAGE_SIZE;
	g_vmas[0].vm_flags = 0UL;
	g_vmas[1].vm_start = SIM_USER_VA_BASE + PAGE_SIZE;
	g_vmas[1].vm_end   = SIM_USER_VA_BASE + 2UL * PAGE_SIZE;
	g_vmas[1].vm_flags = VM_PFNMAP | VM_IO;
	g_num_vmas = 2u;
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_second_vma_pfnmap_io_zero_gup",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL &&
	      g_gup_calls == 0 && g_total_pinned == 0 && g_mmap_lock_imbalance == 0);

	/* 5b. Unmapped VMA & hole between VMAs -> -EFAULT, 0 GUP calls */
	sim_reset();
	g_vmas[0].vm_start = SIM_USER_VA_BASE;
	g_vmas[0].vm_end   = SIM_USER_VA_BASE + PAGE_SIZE;
	g_vmas[1].vm_start = SIM_USER_VA_BASE + 2UL * PAGE_SIZE; /* 1-page gap! */
	g_vmas[1].vm_end   = SIM_USER_VA_BASE + 3UL * PAGE_SIZE;
	g_num_vmas = 2u;
	init_imp_req(&imp, SIM_USER_VA_BASE, 12288ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_vma_gap_efault_zero_gup",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EFAULT &&
	      g_gup_calls == 0 && g_total_pinned == 0 && g_mmap_lock_imbalance == 0);

	/* 5c. RO page with NPU_BO_USERPTR_FLAG_WRITE -> -EFAULT, 0 leaked pages */
	sim_reset();
	g_pages[1].writable = false; /* Page 0 writable, Page 1 read-only */
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	CHECK("reject_ro_page_with_write_flag_zero_leaks",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EFAULT &&
	      (g_last_gup_flags & FOLL_WRITE) != 0u &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* 5d. IOMMU-less > 4 KiB fragmented pages -> deterministic -EOPNOTSUPP, 0 leaks */
	sim_reset();
	g_pages[0].dma_addr = SIM_PHYS_BASE;
	g_pages[1].dma_addr = SIM_PHYS_BASE + 0x00020000ULL; /* Discontiguous! */
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_fragmented_8k_eopnotsupp_zero_leaks",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* Cross-page 128B straddling discontiguous pages -> -EOPNOTSUPP, 0 leaks */
	init_imp_req(&imp, SIM_USER_VA_BASE + 0xFC0UL, 128ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_straddling_discontiguous_eopnotsupp_zero_leaks",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* Reversed physical pages -> -EOPNOTSUPP, 0 leaks */
	sim_reset();
	g_pages[0].dma_addr = SIM_PHYS_BASE + PAGE_SIZE;
	g_pages[1].dma_addr = SIM_PHYS_BASE;
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_reversed_pages_eopnotsupp_zero_leaks",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0);

	/* 5e. dma_phys_offset underflow & phys_addr_bits exact 32-bit boundary */
	sim_reset();
	g_pages[0].dma_addr = SIM_DMA_PHYS_OFF - PAGE_SIZE; /* Below dma_phys_offset! */
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_below_dma_phys_offset_eoverflow",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOVERFLOW &&
	      g_total_pinned == 0 && g_dma_map_live == 0);

	/* Exact 32-bit end (dev_addr=0xFFFFF000, size=4096 -> end=0xFFFFFFFF) PASSES */
	sim_reset();
	g_pages[0].dma_addr = SIM_DMA_PHYS_OFF + 0xFFFFF000ULL;
	g_pages[1].dma_addr = SIM_DMA_PHYS_OFF + 0x100000000ULL;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("exact_32bit_boundary_passes", rc == 0 && imp.bo_handle != 0u);
	des.handle = imp.bo_handle;
	(void)npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des);

	/* Crossing 32-bit boundary by 64B -> -EOVERFLOW, 0 leaks */
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL + 64ULL, NPU_SPACE_INPUT, 0u);
	CHECK("exceed_32bit_boundary_eoverflow_zero_leaks",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOVERFLOW &&
	      g_total_pinned == 0 && g_dma_map_live == 0);

	/* 5f. Alignment, zero size, NULL, unknown flags, reserved, ABI, usage (7/8), overflow */
	sim_reset();
	init_imp_req(&imp, SIM_USER_VA_BASE + 1UL, 64ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_unaligned_1",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE + 32UL, 64ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_unaligned_32",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE + 63UL, 64ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_unaligned_63",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, 0UL, 64ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_null_user_ptr",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 0ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_zero_size",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, NPU_SPACE_INPUT, (1u << 1));
	CHECK("reject_unknown_flag",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, NPU_SPACE_INPUT, (1u << 16));
	CHECK("reject_public_flag_passthrough",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, NPU_SPACE_INPUT, 0u);
	imp.reserved = 1u;
	CHECK("reject_nonzero_reserved",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, NPU_SPACE_INPUT, 0u);
	imp.abi_version = 3u;
	CHECK("reject_bad_abi_v3",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, NPU_SPACE_INPUT, 0u);
	imp.struct_size = 32u;
	CHECK("reject_bad_struct_size",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, 7u, 0u); /* 7 = SPACE_ONCHIP */
	CHECK("reject_usage_onchip_7",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE, 64ULL, 8u, 0u);
	CHECK("reject_usage_8",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);
	init_imp_req(&imp, (unsigned long)(~63UL), 128ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_addr_wrap_overflow",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EINVAL && g_gup_calls == 0);

	/* 5g. Quota enforcement & rollback */
	sim_reset();
	nd->per_fd_quota_bytes = 4096ULL;
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_quota_exceeded_enospc",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -ENOSPC &&
	      g_gup_calls == 0 && nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);
	nd->per_fd_quota_bytes = 65536ULL;

	/* 5h. copy_to_user fault rollback (0 leaked pages, 0 quota, not dirtied) */
	sim_reset();
	g_fail_copy_to_user_countdown = 1;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	CHECK("copy_to_user_fault_rolls_back_cleanly",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EFAULT &&
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_pages[0].dirty_count == 0 &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* 5i. mem_is_device_local == 1 on platform -> -EOPNOTSUPP, 0 GUP */
	sim_reset();
	nd->mem_is_device_local = 1u;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	CHECK("reject_device_local_platform_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_gup_calls == 0 && g_total_pinned == 0);
	nd->mem_is_device_local = 0u;

	/* ==== 6. Teardown Safety: In-Flight Fence kref, fd close, device remove ==== */
	/* 6a. Fence kref retention across BO_DESTROY */
	sim_reset();
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	bo = idr_find(&nd->bo_idr, imp.bo_handle);
	npu_bo_get(bo); /* Simulate in-flight fence holding a ref */
	des.handle = imp.bo_handle;
	CHECK("fence_kref_keeps_pages_pinned_past_destroy",
	      rc == 0 &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&des) == 0 &&
	      g_total_pinned == 1 && g_dma_map_live == 1);
	npu_bo_put(bo); /* Fence completes */
	CHECK("fence_put_unpins_and_dirties_zero_leaks",
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_pages[0].dirty_count == 1 && nf->bo_count == 0ULL && nf->mem_bytes == 0ULL);

	/* 6b. fd close releases multiple live RO + RW USERPTR BOs */
	sim_reset();
	pool_free_before = nd->mem_free_bytes;
	init_imp_req(&imp, SIM_USER_VA_BASE, 4096ULL, NPU_SPACE_INPUT, 0u);
	CHECK("fd_close_import_ro",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == 0);
	init_imp_req(&imp, SIM_USER_VA_BASE + PAGE_SIZE, 8192ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	CHECK("fd_close_import_rw",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == 0 &&
	      g_total_pinned == 3 && nf->bo_count == 2ULL);
	close_open_file(nf);
	CHECK("fd_close_tears_down_all_zero_leaks",
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_pages[0].dirty_count == 0 &&
	      g_pages[1].dirty_count == 1 && g_pages[2].dirty_count == 1 &&
	      nd->mem_free_bytes == pool_free_before);

	/* 6c. Device remove while fd still open -> immediate unpin, then late fd close safe */
	sim_reset();
	nf = make_open_file(nd);
	init_imp_req(&imp, SIM_USER_VA_BASE, 8192ULL, NPU_SPACE_OUTPUT,
		     NPU_BO_USERPTR_FLAG_WRITE);
	CHECK("dev_remove_import_rw",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == 0 &&
	      g_total_pinned == 2);
	npu_core_unregister(nd);
	npu_mem_unpin_all_userptr(nd);
	CHECK("dev_remove_immediately_unpins_all",
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      g_pages[0].dirty_count == 1 && g_pages[1].dirty_count == 1);
	/* Late fd close must NOT double-unpin or corrupt pool! */
	close_open_file(nf);
	CHECK("dev_remove_late_close_no_double_unpin",
	      g_total_pinned == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      nd->mem_free_bytes == pool_free_before && g_fail == 0);
	npu_dev_put(nd);

	printf("SUMMARY fail=%d\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


D19_PCI_HARNESS_C = r'''/* ASAN+UBSAN host harness confirming real bus/npu_pci.c rejects USERPTR (-EOPNOTSUPP). */
#define CONFIG_PCI 1
#define LITENPU_ENABLE_PCI_BUS 1
#include "npu_mem.c"
#include "npu_ops.c"
#include "npu_main.c"
#include "bus/npu_pci.c"

unsigned long jiffies;
static int g_fail;
static int g_gup_calls;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Minimal kernel stubs ---- */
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

/* PCI & page/DMA stubs */
u32 ioread32(const void __iomem *p) { (void)p; return 0u; }
void iowrite32(u32 v, void __iomem *p) { (void)v; (void)p; }
int request_irq(unsigned int i, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *d)
{ (void)i; (void)h; (void)f; (void)n; (void)d; return 0; }
void free_irq(unsigned int i, void *d) { (void)i; (void)d; }
int dma_set_mask_and_coherent(struct device *d, u64 m) { (void)d; (void)m; return 0; }
void *dma_alloc_coherent(struct device *d, size_t s, dma_addr_t *h, gfp_t g)
{ (void)d; (void)s; (void)h; (void)g; return NULL; }
void dma_free_coherent(struct device *d, size_t s, void *p, dma_addr_t h)
{ (void)d; (void)s; (void)p; (void)h; }
void dma_sync_sg_for_device(struct device *d, struct scatterlist *s, int n, enum dma_data_direction dir)
{ (void)d; (void)s; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *s, int n, enum dma_data_direction dir)
{ (void)d; (void)s; (void)n; (void)dir; }
int dma_map_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; return -EOPNOTSUPP; }
void dma_unmap_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; }
int sg_alloc_table_from_pages(struct sg_table *s, struct page **p, unsigned int n, unsigned int o, unsigned long sz, gfp_t g)
{ (void)s; (void)p; (void)n; (void)o; (void)sz; (void)g; return -EOPNOTSUPP; }
void sg_free_table(struct sg_table *s) { (void)s; }
struct page *alloc_page(gfp_t g) { (void)g; return NULL; }
void __free_page(struct page *p) { (void)p; }
void *vmap(struct page **p, unsigned int n, unsigned long f, unsigned long pr) { (void)p; (void)n; (void)f; (void)pr; return NULL; }
void vunmap(const void *p) { (void)p; }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n) { (void)v; (void)p; (void)n; return 0; }
void *kmap_local_page(struct page *p) { (void)p; return NULL; }
void kunmap_local(const void *p) { (void)p; }
void flush_dcache_page(struct page *p) { (void)p; }
unsigned long wait_for_completion_timeout(struct completion *c, unsigned long t) { (void)c; (void)t; return 1; }
int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; }
unsigned long pci_resource_flags(struct pci_dev *p, int b) { (void)p; (void)b; return 0; }
resource_size_t pci_resource_len(struct pci_dev *p, int b) { (void)p; (void)b; return 0; }
int pci_request_region(struct pci_dev *p, int b, const char *n) { (void)p; (void)b; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int b) { (void)p; (void)b; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p) { (void)p; }
int pci_read_config_word(const struct pci_dev *p, int w, u16 *v) { (void)p; (void)w; *v = 0; return 0; }
void __iomem *pci_iomap(struct pci_dev *p, int b, unsigned long m) { (void)p; (void)b; (void)m; return NULL; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
void pci_set_drvdata(struct pci_dev *p, void *d) { (void)p; (void)d; }
void *pci_get_drvdata(struct pci_dev *p) { (void)p; return NULL; }
const char *pci_name(const struct pci_dev *p) { (void)p; return "0000:00:00.0"; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return 1; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int a, unsigned int b, unsigned int f) { (void)p; (void)a; (void)b; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int n) { (void)p; (void)n; return 1; }
int pci_register_driver(struct pci_driver *d) { (void)d; return 0; }
void pci_unregister_driver(struct pci_driver *d) { (void)d; }

bool kshim_access_ok(const void __user *a, unsigned long s) { return a != NULL && s > 0UL; }
unsigned long kshim_copy_from_user(void *t, const void *f, unsigned long n) { memcpy(t, f, n); return 0UL; }
unsigned long kshim_copy_to_user(void *t, const void *f, unsigned long n) { memcpy(t, f, n); return 0UL; }
int kshim_pfn_valid(unsigned long p) { (void)p; return 0; }
struct page *kshim_pfn_to_page(unsigned long p) { (void)p; return NULL; }
void mmap_read_lock(struct mm_struct *m) { (void)m; }
void mmap_read_unlock(struct mm_struct *m) { (void)m; }
struct vm_area_struct *find_vma(struct mm_struct *m, unsigned long a) { (void)m; (void)a; return NULL; }
int pin_user_pages_fast(unsigned long s, int n, unsigned int f, struct page **p)
{ (void)s; (void)n; (void)f; (void)p; g_gup_calls++; return -EOPNOTSUPP; }
void unpin_user_pages(struct page **p, unsigned long n) { (void)p; (void)n; }
void unpin_user_pages_dirty_lock(struct page **p, unsigned long n, bool d) { (void)p; (void)n; (void)d; }

int main(void)
{
	struct device fake_dev = { .name = "npu-pci-sim" };
	struct npu_dev *nd = npu_dev_alloc(&fake_dev);
	struct npu_file *nf;
	struct npu_ioc_bo_import_userptr imp;
	u8 buf[256] __attribute__((aligned(64)));

	CHECK("pci_transport_bo_import_userptr_is_null",
	      npu_pci_transport_ops.bo_import_userptr == NULL);

	nd->transport           = &npu_pci_transport_ops;
	nd->mem_is_device_local = 1u;
	nd->phys_addr_bits      = 32u;
	nd->ldev                = (litenpu_device_t *)(uintptr_t)0x1u;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	npu_pool_init(nd);
	nd->core_inited = true;

	nf = kzalloc(sizeof(*nf), GFP_KERNEL);
	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);

	memset(&imp, 0, sizeof(imp));
	imp.abi_version = NPU_UAPI_ABI_VERSION;
	imp.struct_size = (u32)sizeof(imp);
	imp.user_ptr    = (u64)(uintptr_t)buf;
	imp.size        = sizeof(buf);
	imp.usage       = NPU_SPACE_INPUT;
	imp.flags       = 0u;
	CHECK("pci_vram_import_userptr_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_gup_calls == 0);

	/* Even if mem_is_device_local were 0, NULL hook on npu_pci_transport_ops rejects! */
	nd->mem_is_device_local = 0u;
	CHECK("pci_null_hook_import_userptr_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      g_gup_calls == 0);

	npu_file_put(nf);
	npu_dev_put(nd);
	printf("SUMMARY fail=%d\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


USERSPACE_D19_HARNESS_C = r'''/* ASAN+UBSAN userspace integration harness: real backend_npu_dev.c + real litenpu_bo.c. */
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "litenpu_driver.h"
#include "litenpu_backend.h"
#include "uapi/litenpu.h"

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) { printf("PASS %s\n", name); } \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } \
} while (0)

/* ---- Mock Kernel IOCTL Layer (simulating shared-memory platform vs discrete PCIe VRAM) ---- */
#define MOCK_FD_SHARED 801
#define MOCK_FD_PCIE   802
#define MOCK_MAX_BOS   64u

typedef struct {
	bool     live;
	uint64_t size;
	uint64_t alloc_size;
	uint32_t flags;
	uint32_t usage;
	uint32_t memory_kind;
} mock_kbo_t;

static mock_kbo_t g_kbos[MOCK_MAX_BOS + 1u];
static int g_cnt_import;
static int g_cnt_query;
static int g_cnt_sync;
static int g_cnt_destroy;
static int g_cnt_mmap;
static int g_cnt_munmap;
static int g_live_kbos;
static int g_force_import_errno;
static int g_corrupt_query_mode; /* 0=ok, 1=bad_kind, 2=can_mmap1 */
static struct npu_ioc_bo_import_userptr g_last_imp;
static struct npu_ioc_bo_sync g_last_sync;

static void mock_reset_counters(void)
{
	g_cnt_import = 0;
	g_cnt_query = 0;
	g_cnt_sync = 0;
	g_cnt_destroy = 0;
	g_cnt_mmap = 0;
	g_cnt_munmap = 0;
	g_force_import_errno = 0;
	g_corrupt_query_mode = 0;
}

static int mock_open(const char *path, int flags, ...)
{
	(void)flags;
	if (path != NULL && strstr(path, "npu1") != NULL)
		return MOCK_FD_PCIE;
	if (path != NULL && strstr(path, "npu") != NULL)
		return MOCK_FD_SHARED;
	errno = ENOENT;
	return -1;
}

static int mock_close(int fd)
{
	(void)fd;
	return 0;
}

static int mock_ioctl(int fd, unsigned long req, ...)
{
	va_list ap;
	void *arg;
	uint8_t is_local = (fd == MOCK_FD_PCIE) ? 1u : 0u;

	va_start(ap, req);
	arg = va_arg(ap, void *);
	va_end(ap);

	if (req == NPU_IOC_QUERY_DEVICE) {
		struct npu_ioc_device_info *di = (struct npu_ioc_device_info *)arg;
		memset(di, 0, sizeof(*di));
		di->abi_version         = NPU_UAPI_ABI_VERSION;
		di->drv_version         = LITENPU_DRV_VERSION;
		di->hw_abi_version      = 3u;
		di->num_cores           = 1u;
		di->tile_m              = 16u;
		di->tile_n              = 16u;
		di->tile_k              = 16u;
		di->simd_k              = 8u;
		di->lanes_n             = 8u;
		di->dma_bytes           = 16u;
		di->feature_mask        = 0xFu;
		di->feature_mask_any    = 0xFu;
		di->dtype_mask          = 0x76u;
		di->mem_is_device_local = is_local;
		di->phys_addr_bits      = 32u;
		di->mem_total_bytes     = 64ULL * 1024ULL * 1024ULL;
		di->mem_free_bytes      = 60ULL * 1024ULL * 1024ULL;
		di->onchip_total_bytes  = 64ULL * 1024ULL;
		snprintf(di->name, sizeof(di->name), "%s",
			 is_local ? "mock-pcie" : "mock-plat");
		return 0;
	}

	if (req == NPU_IOC_QUERY_HW_INFO) {
		struct npu_ioc_hw_info *hi = (struct npu_ioc_hw_info *)arg;
		memset(hi, 0, sizeof(*hi));
		hi->abi_version           = NPU_UAPI_ABI_VERSION;
		hi->struct_size           = (uint32_t)sizeof(*hi);
		hi->num_cores             = 1u;
		hi->hw_abi_version        = 3u;
		hi->drv_version           = LITENPU_DRV_VERSION;
		hi->tile_m                = 16u;
		hi->tile_n                = 16u;
		hi->tile_k                = 16u;
		hi->simd_k                = 8u;
		hi->lanes_n               = 8u;
		hi->dma_bytes             = 16u;
		hi->feature_mask          = 0xFu;
		hi->feature_mask_any      = 0xFu;
		hi->dtype_mask            = 0x76u;
		hi->cmdq_fifo_depth       = 32u;
		hi->max_ring_order        = 12u;
		hi->mem_is_device_local   = is_local;
		hi->phys_addr_bits        = 32u;
		hi->vram_bytes            = 64ULL * 1024ULL * 1024ULL;
		hi->onchip_per_core_bytes = 64ULL * 1024ULL;
		hi->onchip_total_bytes    = 64ULL * 1024ULL;
		hi->mem_total_bytes       = 64ULL * 1024ULL * 1024ULL;
		return 0;
	}

	if (req == NPU_IOC_BO_IMPORT_USERPTR) {
		struct npu_ioc_bo_import_userptr *imp = (struct npu_ioc_bo_import_userptr *)arg;
		uint32_t h;
		g_cnt_import++;
		g_last_imp = *imp;
		if (g_force_import_errno != 0) {
			errno = g_force_import_errno;
			return -1;
		}
		if (is_local != 0u) {
			errno = EOPNOTSUPP;
			return -1;
		}
		if (imp->abi_version != NPU_UAPI_ABI_VERSION ||
		    imp->struct_size != (uint32_t)sizeof(*imp) ||
		    imp->reserved != 0u ||
		    (imp->flags & ~NPU_BO_USERPTR_FLAG_MASK) != 0u ||
		    imp->user_ptr == 0ULL || imp->size == 0ULL ||
		    (imp->user_ptr & 63ULL) != 0ULL) {
			errno = EINVAL;
			return -1;
		}
		for (h = 1u; h <= MOCK_MAX_BOS; ++h) {
			if (!g_kbos[h].live) {
				g_kbos[h].live        = true;
				g_kbos[h].size        = imp->size;
				g_kbos[h].alloc_size  = (imp->size + 63ULL) & ~63ULL;
				g_kbos[h].flags       = imp->flags;
				g_kbos[h].usage       = imp->usage;
				g_kbos[h].memory_kind = NPU_BO_MEM_KIND_IMPORTED_USERPTR;
				g_live_kbos++;
				imp->bo_handle = h;
				imp->reserved  = 0u;
				return 0;
			}
		}
		errno = ENOMEM;
		return -1;
	}

	if (req == NPU_IOC_BO_QUERY) {
		struct npu_ioc_bo_query *q = (struct npu_ioc_bo_query *)arg;
		mock_kbo_t *kb;
		g_cnt_query++;
		if (q->abi_version != NPU_UAPI_ABI_VERSION ||
		    q->struct_size != (uint32_t)sizeof(*q) ||
		    q->flags != 0u || q->reserved[0] != 0u || q->reserved[1] != 0u) {
			errno = EINVAL;
			return -1;
		}
		if (q->bo_handle == 0u || q->bo_handle > MOCK_MAX_BOS || !g_kbos[q->bo_handle].live) {
			errno = ENOENT;
			return -1;
		}
		kb = &g_kbos[q->bo_handle];
		memset(q, 0, sizeof(*q));
		q->abi_version = NPU_UAPI_ABI_VERSION;
		q->struct_size = (uint32_t)sizeof(*q);
		q->bo_handle   = (uint32_t)(kb - g_kbos);
		q->flags       = kb->flags;
		q->size        = kb->size;
		q->alloc_size  = kb->alloc_size;
		q->align       = 64ULL;
		q->memory_kind = (g_corrupt_query_mode == 1)
				 ? NPU_BO_MEM_KIND_HOST_VISIBLE : kb->memory_kind;
		q->usage       = kb->usage;
		q->can_mmap    = (g_corrupt_query_mode == 2) ? 1u : 0u;
		q->can_sync    = 1u;
		return 0;
	}

	if (req == NPU_IOC_BO_SYNC) {
		struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
		g_cnt_sync++;
		g_last_sync = *s;
		if (s->handle == 0u || s->handle > MOCK_MAX_BOS || !g_kbos[s->handle].live) {
			errno = ENOENT;
			return -1;
		}
		return 0;
	}

	if (req == NPU_IOC_BO_DESTROY) {
		struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
		g_cnt_destroy++;
		if (d->handle != 0u && d->handle <= MOCK_MAX_BOS && g_kbos[d->handle].live) {
			g_kbos[d->handle].live = false;
			g_live_kbos--;
		}
		return 0;
	}

	errno = ENOTTY;
	return -1;
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
	(void)addr; (void)prot; (void)flags; (void)fd; (void)off;
	g_cnt_mmap++;
	return calloc(1u, len ? len : 1u);
}

static int mock_munmap(void *addr, size_t len)
{
	(void)len;
	g_cnt_munmap++;
	free(addr);
	return 0;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
	(void)fds; (void)nfds; (void)timeout;
	return 0;
}

#define open   mock_open
#define close  mock_close
#define ioctl  mock_ioctl
#define mmap   mock_mmap
#define munmap mock_munmap
#define poll   mock_poll

#include "backend_npu_dev.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef poll

int main(void)
{
	litenpu_device_cfg_t cfg;
	litenpu_device_t *dev_shared = NULL;
	litenpu_device_t *dev_pcie = NULL;
	litenpu_bo_alloc_caps_t caps;
	litenpu_bo_t *bo_ro = NULL;
	litenpu_bo_t *bo_rw = NULL;
	litenpu_bo_t *bo_leak = NULL;
	uint8_t user_in[4096] __attribute__((aligned(64)));
	uint8_t user_out[8192] __attribute__((aligned(64)));
	uint8_t tmp[128];
	size_t i;
	int rc;

	for (i = 0u; i < sizeof(user_in); ++i)
		user_in[i] = (uint8_t)((i * 7u + 3u) & 0xFFu);
	memset(user_out, 0, sizeof(user_out));

	litenpu_device_cfg_init_default(&cfg);
	CHECK("open_shared_npu_uri",
	      litenpu_open_uri("npu://0", &cfg, &dev_shared) == LITENPU_OK && dev_shared != NULL);
	CHECK("open_pcie_npu_uri",
	      litenpu_open_uri("npu://1", &cfg, &dev_pcie) == LITENPU_OK && dev_pcie != NULL);

	/* 1. alloc_caps advertises IMPORT_USERPTR IFF mem_is_device_local == 0 */
	memset(&caps, 0xCC, sizeof(caps));
	CHECK("alloc_caps_shared_advertises_userptr",
	      litenpu_bo_alloc_caps(dev_shared, &caps) == LITENPU_OK &&
	      caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION &&
	      caps.struct_size == 64u &&
	      caps.mem_is_device_local == 0u &&
	      (caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) != 0u &&
	      caps.supported_import_flags == LITENPU_BO_IMPORT_FLAG_WRITE &&
	      caps.userptr_align_bytes == 64u);

	memset(&caps, 0xCC, sizeof(caps));
	CHECK("alloc_caps_pcie_clears_userptr",
	      litenpu_bo_alloc_caps(dev_pcie, &caps) == LITENPU_OK &&
	      caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION &&
	      caps.struct_size == 64u &&
	      caps.mem_is_device_local == 1u &&
	      (caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) == 0u &&
	      caps.supported_import_flags == 0u &&
	      caps.userptr_align_bytes == 0u);

	/* 2. PCIe discrete VRAM rejects litenpu_bo_import_userptr with 0 ioctls */
	mock_reset_counters();
	rc = litenpu_bo_import_userptr(dev_pcie, LITENPU_BO_INPUT, user_in, sizeof(user_in),
				       0u, &bo_ro);
	CHECK("pcie_import_userptr_unsupported_zero_ioctls",
	      rc == LITENPU_ERR_UNSUPPORTED_OP && bo_ro == NULL &&
	      g_cnt_import == 0 && g_live_kbos == 0);

	/* 3. Shared-memory RO import -> BO_QUERY -> size/host_ptr/sync -> RO write reject -> free */
	mock_reset_counters();
	rc = litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 1024ULL,
				       0u, &bo_ro);
	CHECK("shared_ro_import_ok",
	      rc == LITENPU_OK && bo_ro != NULL &&
	      g_cnt_import == 1 && g_cnt_query == 1 && g_cnt_mmap == 0 &&
	      g_last_imp.flags == 0u && g_last_imp.usage == NPU_SPACE_INPUT &&
	      litenpu_bo_size(bo_ro) == 1024ULL &&
	      litenpu_bo_host_ptr(bo_ro) == (void *)user_in);

	CHECK("shared_ro_sync_to_dev_ok",
	      litenpu_bo_sync(dev_shared, bo_ro, LITENPU_SYNC_TO_DEV) == LITENPU_OK &&
	      g_cnt_sync == 1 && g_last_sync.dir == NPU_BO_SYNC_TO_DEVICE &&
	      g_last_sync.size == 1024ULL);

	memset(tmp, 0x5Au, sizeof(tmp));
	CHECK("shared_ro_write_rejected",
	      litenpu_bo_write(dev_shared, bo_ro, 0ULL, tmp, sizeof(tmp)) ==
	      LITENPU_ERR_UNSUPPORTED_OP);

	CHECK("shared_ro_free_zero_munmap",
	      litenpu_bo_free(dev_shared, bo_ro) == LITENPU_OK &&
	      g_cnt_destroy == 1 && g_cnt_munmap == 0 && g_live_kbos == 0 &&
	      user_in[0] == 3u && user_in[1023] == (uint8_t)((1023u * 7u + 3u) & 0xFFu));

	/* 4. Shared-memory RW import -> write/read/sync -> free (0 munmap) */
	mock_reset_counters();
	rc = litenpu_bo_import_userptr(dev_shared, LITENPU_BO_OUTPUT, user_out, sizeof(user_out),
				       LITENPU_BO_IMPORT_FLAG_WRITE, &bo_rw);
	CHECK("shared_rw_import_ok",
	      rc == LITENPU_OK && bo_rw != NULL &&
	      g_cnt_import == 1 && g_cnt_query == 1 &&
	      g_last_imp.flags == NPU_BO_USERPTR_FLAG_WRITE &&
	      g_last_imp.usage == NPU_SPACE_OUTPUT &&
	      litenpu_bo_size(bo_rw) == sizeof(user_out) &&
	      litenpu_bo_host_ptr(bo_rw) == (void *)user_out);

	for (i = 0u; i < sizeof(tmp); ++i)
		tmp[i] = (uint8_t)(0xA0u + i);
	CHECK("shared_rw_bo_write_and_read_roundtrip",
	      litenpu_bo_write(dev_shared, bo_rw, 64ULL, tmp, sizeof(tmp)) == LITENPU_OK &&
	      memcmp(user_out + 64u, tmp, sizeof(tmp)) == 0);
	memset(tmp, 0, sizeof(tmp));
	CHECK("shared_rw_bo_read_matches",
	      litenpu_bo_read(dev_shared, bo_rw, 64ULL, tmp, sizeof(tmp)) == LITENPU_OK &&
	      tmp[0] == 0xA0u && tmp[127] == (uint8_t)(0xA0u + 127u));

	CHECK("shared_rw_free_zero_munmap",
	      litenpu_bo_free(dev_shared, bo_rw) == LITENPU_OK &&
	      g_cnt_destroy == 1 && g_cnt_munmap == 0 && g_live_kbos == 0);

	/* 5. Kernel fragmented >4 KiB (-EOPNOTSUPP) -> LITENPU_ERR_UNSUPPORTED_OP */
	mock_reset_counters();
	g_force_import_errno = EOPNOTSUPP;
	bo_ro = NULL;
	CHECK("fragmented_eopnotsupp_maps_to_unsupported_op",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_out, sizeof(user_out),
					0u, &bo_ro) == LITENPU_ERR_UNSUPPORTED_OP &&
	      bo_ro == NULL && g_cnt_import == 1 && g_live_kbos == 0);

	/* 6. Kernel VM_PFNMAP/VM_IO (-EINVAL) -> LITENPU_ERR_INVALID_ARG; quota (-ENOSPC) -> NO_MEM */
	g_force_import_errno = EINVAL;
	CHECK("pfnmap_einval_maps_to_invalid_arg",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 4096ULL,
					0u, &bo_ro) == LITENPU_ERR_INVALID_ARG &&
	      bo_ro == NULL && g_live_kbos == 0);
	g_force_import_errno = ENOSPC;
	CHECK("quota_enospc_maps_to_no_mem",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 4096ULL,
					0u, &bo_ro) == LITENPU_ERR_NO_MEM &&
	      bo_ro == NULL && g_live_kbos == 0);

	/* 7. BO_QUERY corruption triggers BO_DESTROY rollback and LITENPU_ERR_BAD_ABI */
	mock_reset_counters();
	g_corrupt_query_mode = 1;
	CHECK("query_bad_kind_rolls_back",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 4096ULL,
					0u, &bo_ro) == LITENPU_ERR_BAD_ABI &&
	      g_cnt_destroy == 1 && g_live_kbos == 0);
	mock_reset_counters();
	g_corrupt_query_mode = 2;
	CHECK("query_can_mmap1_rolls_back",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 4096ULL,
					0u, &bo_ro) == LITENPU_ERR_BAD_ABI &&
	      g_cnt_destroy == 1 && g_live_kbos == 0);

	/* 8. litenpu_close() cleans up still-live USERPTR BO with 0 munmap */
	mock_reset_counters();
	CHECK("import_for_close_cleanup",
	      litenpu_bo_import_userptr(dev_shared, LITENPU_BO_INPUT, user_in, 512ULL,
					0u, &bo_leak) == LITENPU_OK &&
	      g_live_kbos == 1);

	litenpu_close(dev_shared);
	litenpu_close(dev_pcie);
	CHECK("close_destroys_live_userptr_zero_munmap",
	      g_live_kbos == 0 && g_cnt_destroy == 1 && g_cnt_munmap == 0);

	printf("SUMMARY fail=%d\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class D19UserptrTest(unittest.TestCase):
    """End-to-end kernel + userspace + export + RV32 tests for Stage 1 WP D1.9."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        cls.work = get_build_dir("verify", "test_d1_9_userptr")
        shutil.rmtree(cls.work, ignore_errors=True)
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.cc = _cc_argv()
        if not cls.cc:
            raise unittest.SkipTest("host C compiler unavailable")

    def _prepare_kshim_dir(self, sub: Path, *, extended: bool) -> Path:
        inc = sub / "inc"
        (inc / "linux").mkdir(parents=True, exist_ok=True)
        (inc / "kshim.h").write_text(
            _build_d19_kshim() if extended else KSHIM_H,
            encoding="utf-8",
        )
        for hdr in SHIM_HEADERS:
            (inc / "linux" / f"{hdr}.h").write_text('#include "kshim.h"\n', encoding="utf-8")
        return inc

    def _kshim_includes(self, inc: Path) -> list[str]:
        return [
            f"-I{inc}",
            f"-I{KDIR / 'include'}",
            f"-I{KDIR / 'core'}",
            f"-I{KDIR}",
            f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{REPO_ROOT / 'driver' / 'common'}",
        ]

    def test_01_kernel_platform_userptr_asan_ubsan(self) -> None:
        """Real npu_platform.c + npu_mem.c + npu_ops.c + npu_main.c USERPTR matrix under ASAN+UBSAN."""
        sub = self.work / "kern_plat"
        sub.mkdir(parents=True, exist_ok=True)
        inc = self._prepare_kshim_dir(sub, extended=True)
        src = sub / "d19_plat_harness.c"
        exe = sub / "d19_plat_harness"
        src.write_text(D19_PLAT_HARNESS_C, encoding="utf-8")

        cmd = (
            self.cc
            + [
                "-std=gnu11",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-D__KERNEL__",
                "-DLITENPU_FREESTANDING=1",
                "-DLITENPU_DEFAULT_MAX_DEVICES=1",
                "-DLITENPU_DEFAULT_BO_SLOTS=4",
                "-DLITENPU_DEFAULT_JOB_SLOTS=4",
                "-DLITENPU_DEFERRED_QUEUE_CAP=1",
                "-DLITENPU_DEFERRED_DESC_CAP=0",
            ]
            + self._kshim_includes(inc)
            + [str(src), "-o", str(exe)]
        )
        r = _run(cmd)
        self.assertEqual(r.returncode, 0, f"compile failed:\n{r.stderr}")

        rr = _run([str(exe)])
        self.assertEqual(
            rr.returncode,
            0,
            f"platform USERPTR harness failed (rc={rr.returncode}):\n{rr.stdout}\n{rr.stderr}",
        )
        self.assertNotIn("FAIL ", rr.stdout, f"Failures detected:\n{rr.stdout}")
        self.assertIn("SUMMARY fail=0", rr.stdout)
        for token in (
            "PASS ro_import_succeeds_on_cow_ro_page",
            "PASS ro_bo_query_exact_metadata",
            "PASS ro_bo_sync_to_dev_sg_sync",
            "PASS rw_import_sets_foll_write_no_longterm",
            "PASS rw_destroy_marks_dirty_and_zero_leaks",
            "PASS multipage_12k_contiguous_import_ok",
            "PASS reject_vm_pfnmap_single_zero_gup",
            "PASS reject_vm_io_single_zero_gup",
            "PASS reject_second_vma_pfnmap_io_zero_gup",
            "PASS reject_ro_page_with_write_flag_zero_leaks",
            "PASS reject_fragmented_8k_eopnotsupp_zero_leaks",
            "PASS reject_straddling_discontiguous_eopnotsupp_zero_leaks",
            "PASS exact_32bit_boundary_passes",
            "PASS exceed_32bit_boundary_eoverflow_zero_leaks",
            "PASS userptr_bo_map_rejected",
            "PASS userptr_mmap_rejected",
            "PASS fd_close_tears_down_all_zero_leaks",
            "PASS dev_remove_immediately_unpins_all",
            "PASS dev_remove_late_close_no_double_unpin",
        ):
            self.assertIn(token, rr.stdout, f"missing expected check {token}\n{rr.stdout}")

    def test_02_kernel_pcie_userptr_rejected_asan_ubsan(self) -> None:
        """Real bus/npu_pci.c keeps .bo_import_userptr == NULL and returns -EOPNOTSUPP."""
        sub = self.work / "kern_pci"
        sub.mkdir(parents=True, exist_ok=True)
        inc = self._prepare_kshim_dir(sub, extended=True)
        src = sub / "d19_pci_harness.c"
        exe = sub / "d19_pci_harness"
        src.write_text(D19_PCI_HARNESS_C, encoding="utf-8")

        cmd = (
            self.cc
            + [
                "-std=gnu11",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-D__KERNEL__",
                "-DLITENPU_FREESTANDING=1",
                "-DLITENPU_DEFAULT_MAX_DEVICES=1",
                "-DLITENPU_DEFAULT_BO_SLOTS=4",
                "-DLITENPU_DEFAULT_JOB_SLOTS=4",
                "-DLITENPU_DEFERRED_QUEUE_CAP=1",
                "-DLITENPU_DEFERRED_DESC_CAP=0",
            ]
            + self._kshim_includes(inc)
            + [str(src), "-o", str(exe)]
        )
        r = _run(cmd)
        self.assertEqual(r.returncode, 0, f"PCIe harness compile failed:\n{r.stderr}")

        rr = _run([str(exe)])
        self.assertEqual(
            rr.returncode,
            0,
            f"PCIe USERPTR rejection harness failed:\n{rr.stdout}\n{rr.stderr}",
        )
        self.assertIn("PASS pci_transport_bo_import_userptr_is_null", rr.stdout)
        self.assertIn("PASS pci_vram_import_userptr_eopnotsupp", rr.stdout)
        self.assertIn("PASS pci_null_hook_import_userptr_eopnotsupp", rr.stdout)
        self.assertIn("SUMMARY fail=0", rr.stdout)

    def test_03_userspace_backend_and_bo_integration_asan_ubsan(self) -> None:
        """Real backend_npu_dev.c + litenpu_bo.c USERPTR integration under ASAN+UBSAN."""
        sub = self.work / "userspace_int"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "d19_userspace_harness.c"
        exe = sub / "d19_userspace_harness"
        src.write_text(USERSPACE_D19_HARNESS_C, encoding="utf-8")

        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        extra_srcs = [
            str(com_dir / "litenpu_bo.c"),
            str(com_dir / "litenpu_pool.c"),
            str(com_dir / "litenpu_reloc_binding.c"),
            str(com_dir / "litenpu_scheduler.c"),
            str(com_dir / "litenpu_scheduler_wait.c"),
            str(bak_dir / "linux_platform.c"),
        ]
        cmd = (
            self.cc
            + [
                "-std=gnu11",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                f"-I{inc_dir}",
                f"-I{int_dir}",
                f"-I{com_dir}",
                f"-I{bak_dir}",
                f"-I{KDIR / 'include'}",
                str(src),
            ]
            + extra_srcs
            + ["-pthread", "-o", str(exe)]
        )
        r = _run(cmd)
        self.assertEqual(r.returncode, 0, f"userspace compile failed:\n{r.stderr}")

        rr = _run([str(exe)])
        self.assertEqual(
            rr.returncode,
            0,
            f"userspace USERPTR harness failed:\n{rr.stdout}\n{rr.stderr}",
        )
        self.assertNotIn("FAIL ", rr.stdout, f"Failures detected:\n{rr.stdout}")
        self.assertIn("SUMMARY fail=0", rr.stdout)
        for token in (
            "PASS alloc_caps_shared_advertises_userptr",
            "PASS alloc_caps_pcie_clears_userptr",
            "PASS pcie_import_userptr_unsupported_zero_ioctls",
            "PASS shared_ro_import_ok",
            "PASS shared_ro_sync_to_dev_ok",
            "PASS shared_ro_write_rejected",
            "PASS shared_ro_free_zero_munmap",
            "PASS shared_rw_import_ok",
            "PASS shared_rw_bo_write_and_read_roundtrip",
            "PASS shared_rw_free_zero_munmap",
            "PASS fragmented_eopnotsupp_maps_to_unsupported_op",
            "PASS pfnmap_einval_maps_to_invalid_arg",
            "PASS quota_enospc_maps_to_no_mem",
            "PASS query_bad_kind_rolls_back",
            "PASS close_destroys_live_userptr_zero_munmap",
        ):
            self.assertIn(token, rr.stdout, f"missing expected check {token}\n{rr.stdout}")

    def test_04_liblitenpu_so_export_and_version_check(self) -> None:
        """Freshly built liblitenpu.so exports litenpu_bo_import_userptr@@LITENPU_1.1."""
        nm = shutil.which("nm", path=self.env.get("PATH"))
        if nm is None:
            self.skipTest("nm unavailable")

        out_dir = self.work / "driver_so"
        shutil.rmtree(out_dir, ignore_errors=True)
        jobs = str(max(1, os.cpu_count() or 1))
        r = subprocess.run(
            ["make", "-j", jobs, "-C", str(REPO_ROOT / "driver"), f"OUT_DIR={out_dir}", "all"],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(r.returncode, 0, f"driver build failed:\n{r.stdout}\n{r.stderr}")

        so_path = out_dir / "liblitenpu.so"
        self.assertTrue(so_path.is_file(), f"missing {so_path}")
        nm_res = subprocess.run(
            [nm, "-D", "--defined-only", str(so_path)],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(nm_res.returncode, 0, f"nm failed:\n{nm_res.stderr}")
        exported = nm_res.stdout
        for sym in (
            " T litenpu_bo_import_userptr@@LITENPU_1.1",
            " T litenpu_bo_alloc_caps@@LITENPU_1.1",
            " T litenpu_bo_alloc_ex@@LITENPU_1.1",
            " T litenpu_bo_subview@@LITENPU_1.1",
            " T litenpu_bo_write@@LITENPU_1.1",
            " T litenpu_bo_read@@LITENPU_1.1",
            " T litenpu_bo_alloc@@LITENPU_1.0",
            " T litenpu_bo_free@@LITENPU_1.0",
            " T litenpu_bo_size@@LITENPU_1.0",
        ):
            self.assertIn(sym, exported, f"missing dynamic symbol {sym!r}")

    def test_05_rv32_ilp32_and_arch_compile_clean(self) -> None:
        """RV32 ILP32 64-bit-div-free compile + arch/version compile check on npu_platform.c & npu_mem.c."""
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=self.env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=self.env.get("PATH"))

        with tempfile.TemporaryDirectory(dir=self.work) as td:
            td_path = Path(td)
            inc_ext = self._prepare_kshim_dir(td_path / "ext", extended=True)
            inc_leg = self._prepare_kshim_dir(td_path / "leg", extended=False)

            # Host syntax/warning checks across legacy & extended shims and arch/version defines.
            variants = [
                ("ext_default", inc_ext, []),
                ("ext_v6_11", inc_ext, ["-DLINUX_VERSION_CODE=KERNEL_VERSION(6,11,0)"]),
                ("ext_vexriscv", inc_ext, ["-D__riscv"]),
                ("ext_riscv_zicbom", inc_ext, ["-D__riscv", "-DCONFIG_RISCV_DMA_NONCOHERENT=1"]),
                ("leg_default", inc_leg, []),
                ("leg_vexriscv", inc_leg, ["-D__riscv"]),
            ]
            for tag, inc, extra in variants:
                for rel in ("core/npu_mem.c", "core/npu_ops.c", "bus/npu_platform.c"):
                    cmd = (
                        self.cc
                        + [
                            "-std=gnu11",
                            "-fsyntax-only",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-Wno-unused-parameter",
                            "-D__KERNEL__",
                            "-DLITENPU_FREESTANDING=1",
                            "-DCONFIG_OF=1",
                        ]
                        + extra
                        + self._kshim_includes(inc)
                        + [str(KDIR / rel)]
                    )
                    r = _run(cmd)
                    self.assertEqual(
                        r.returncode,
                        0,
                        f"{rel} ({tag}) syntax check failed:\n{r.stderr}",
                    )

            if rv_gcc is None or rv_nm is None:
                self.skipTest("riscv64-unknown-elf-gcc/nm unavailable for RV32 ILP32 check")

            rv_shim = td_path / "rv32_shim"
            (rv_shim / "linux").mkdir(parents=True, exist_ok=True)
            (rv_shim / "sys").mkdir(parents=True, exist_ok=True)
            (rv_shim / "kshim.h").write_text(_build_d19_kshim(), encoding="utf-8")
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
                ("rv32_vexriscv", []),
                ("rv32_noncoherent", ["-DCONFIG_RISCV_DMA_NONCOHERENT=1"]),
                ("rv32_v6_11", ["-DLINUX_VERSION_CODE=396032"]),
            ):
                for rel in ("core/npu_mem.c", "core/npu_ops.c", "bus/npu_platform.c"):
                    obj = td_path / f"{tag}_{Path(rel).stem}.o"
                    cmd = (
                        [
                            rv_gcc,
                            "-std=gnu11",
                            "-march=rv32ima",
                            "-mabi=ilp32",
                            "-O2",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-Wno-unused-parameter",
                            "-Wno-format",
                            "-D__KERNEL__",
                            "-DLITENPU_FREESTANDING=1",
                            "-DCONFIG_OF=1",
                        ]
                        + extra
                        + self._kshim_includes(rv_shim)
                        + ["-c", str(KDIR / rel), "-o", str(obj)]
                    )
                    r = subprocess.run(
                        cmd,
                        env=self.env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(
                        r.returncode,
                        0,
                        f"RV32 ILP32 compile failed for {rel} ({tag}):\n{r.stderr}",
                    )
                    nm_r = subprocess.run(
                        [rv_nm, "-u", str(obj)],
                        env=self.env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(nm_r.returncode, 0, f"rv_nm failed:\n{nm_r.stderr}")
                    undefs = {
                        line.split()[-1]
                        for line in nm_r.stdout.splitlines()
                        if line.strip()
                    }
                    bad = undefs & forbidden
                    self.assertFalse(
                        bad,
                        f"{rel} ({tag}) references forbidden RV32 64-bit div helpers: {sorted(bad)}",
                    )


if __name__ == "__main__":
    unittest.main()
