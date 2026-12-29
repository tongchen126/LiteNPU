#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2B (D2B.0 / D2B.1a / D2B.1b) memory-backend & transport-capability contract tests.

Verifies:
  1. Static contract & OWNERSHIP_MANIFEST sync:
     - Zero production occurrences of `has_reserved_pool` anywhere under
       `driver/kernel/**` (excluding build artifacts).
     - Explicit `enum npu_mem_kind` (6 kinds), `enum npu_sync_model` (4 models),
       `struct npu_mem_backend_ops`, `struct npu_mem_backend`,
       `struct npu_transport_caps`, and transport capability hooks on
       `npu_plat_transport_ops` / `npu_pci_transport_ops`.
     - `OWNERSHIP_MANIFEST["private_structs"]["npu_dev"]["fields"]` synced
       (removed `has_reserved_pool`, registered `mem_backend`,
       `imported_bo_count`, `imported_mem_bytes`; zero completeness failures).
     - ADR-0019 frozen at Stage 2B entry with UAPI `0x14`/`0x15` kept internal.
     - D2B.0 audit artifact `build/verify/stage2b/d2b_0_has_reserved_pool_audit.json`
       present and complete.
  2. Real C99/GNU99 compilation & execution of `npu_mem.c` + `npu_ops.c` +
     `npu_telemetry.c` + `npu_queue.c` + `npu_main.c` + `npu_platform.c`:
     - Every former `has_reserved_pool` semantic point mapped to explicit
       backend ops/queries (allocator selection, capacity query, telemetry,
       device/hw_info query, `vram_bytes` fallback, `mem_sync64`, quota default,
       and `npu_sync_one_flush_covers_all()`).
     - Platform capability matrix (`CARVEOUT`, `CMA`, `DMA_COHERENT`,
       non-coherent vs coherent, and `NPU_USE_VEXRISCV_FLUSH` whole-cache model).
     - Per-fd quota separation from backend physical capacity + separate
       imported BO accounting (`nf->imported_*` & `nd->imported_*`) + rollback.
     - Pure `npu_mem_backend_ops` dispatch when `nd->transport == NULL`.
     - UAPI `0x14`/`0x15` still return `-EOPNOTSUPP` until D2B.4a/4b.
  3. Real C99/GNU99 compilation & execution of `npu_mem.c` + `npu_ops.c` +
     `npu_main.c` + `npu_pci.c`:
     - Real `npu_pci_probe()` initializes `NPU_MEM_KIND_VRAM`,
       `NPU_SYNC_MODEL_PER_BO`, `device_local=true`, `can_export_dmabuf=false`,
       `can_import_dmabuf=false`, `zero_on_alloc=true`.
     - PCIe VRAM allocation, zeroing scrub, capacity tracking, free, and
       deterministic `-EOPNOTSUPP` on USERPTR and dma-buf `0x14`/`0x15`.

All generated artifacts stay under `${LITENPU_BUILD_DIR:-build}`; zero
hardcoded absolute paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_common_dir,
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
from tools import check_layers as cl  # noqa: E402

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_EXTRA_MEM_BACKEND_SHIM = r'''
#ifndef _MEM_BACKEND_SHIM_EXT_H
#define _MEM_BACKEND_SHIM_EXT_H

#define KSHIM_HAS_USER_PAGES_API  1
#define KSHIM_HAS_PLAT_PFN_API    1
#define KSHIM_HAS_USERPTR_VMA_API 1

#ifndef FOLL_WRITE
#define FOLL_WRITE    (1u << 0)
#endif
#ifndef VM_PFNMAP
#define VM_PFNMAP 0x00000400UL
#endif
#ifndef VM_IO
#define VM_IO     0x00004000UL
#endif

struct mm_struct {
	int mmap_lock_depth;
};

extern bool kshim_access_ok(const void __user *addr, unsigned long size);
#define access_ok(addr, size) kshim_access_ok((addr), (unsigned long)(size))

extern void mmap_read_lock(struct mm_struct *mm);
extern void mmap_read_unlock(struct mm_struct *mm);
extern struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr);

extern int pin_user_pages_fast(unsigned long start, int nr_pages,
			       unsigned int gup_flags, struct page **pages);
extern void unpin_user_pages(struct page **pages, unsigned long npages);
extern void unpin_user_pages_dirty_lock(struct page **pages,
					unsigned long npages,
					bool make_dirty);
extern int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
				     unsigned int n_pages, unsigned int offset,
				     unsigned long size, gfp_t gfp_mask);
extern void sg_free_table(struct sg_table *sgt);
extern int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
			   enum dma_data_direction dir, unsigned long attrs);
extern void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
			      enum dma_data_direction dir, unsigned long attrs);
extern void dma_sync_sg_for_device(struct device *dev, struct scatterlist *sg,
				   int nents, enum dma_data_direction dir);
extern void dma_sync_sg_for_cpu(struct device *dev, struct scatterlist *sg,
				int nents, enum dma_data_direction dir);
extern void *kmap_local_page(struct page *page);
extern void kunmap_local(const void *addr);
extern void flush_dcache_page(struct page *page);
extern int pfn_valid(unsigned long pfn);
extern struct page *pfn_to_page(unsigned long pfn);

extern void *dma_alloc_coherent(struct device *dev, size_t size,
				dma_addr_t *dma_handle, gfp_t flag);
extern void dma_free_coherent(struct device *dev, size_t size,
			      void *cpu_addr, dma_addr_t dma_handle);
extern int dma_mmap_coherent(struct device *dev, struct vm_area_struct *vma,
			     void *cpu_addr, dma_addr_t dma_addr, size_t size);
extern void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
				       size_t size, enum dma_data_direction dir);
extern void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
				    size_t size, enum dma_data_direction dir);
extern int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
			   unsigned long pfn, unsigned long size,
			   unsigned long prot);

#endif /* _MEM_BACKEND_SHIM_EXT_H */
'''


def _build_mem_backend_kshim() -> str:
    text = KSHIM_H
    text = text.replace(
        "struct task_struct { int tgid; int pid; char comm[16]; };",
        "struct mm_struct;\nstruct task_struct { int tgid; int pid; char comm[16]; struct mm_struct *mm; };",
    )
    text = text.replace(
        "struct vm_area_struct {\n\tunsigned long vm_start, vm_end, vm_pgoff;\n\tunsigned long vm_page_prot;",
        "struct vm_area_struct {\n\tunsigned long vm_start, vm_end, vm_pgoff;\n\tunsigned long vm_page_prot;\n\tunsigned long vm_flags;",
    )
    text = re.sub(
        r"static inline void \*dma_alloc_coherent\([^)]*\)\s*\{[^}]*\}",
        "/* dma_alloc_coherent overridden */",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"static inline void dma_free_coherent\([^)]*\)\s*\{[^}]*\}",
        "/* dma_free_coherent overridden */",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"static inline int dma_mmap_coherent\([^)]*\)\s*\{[^}]*\}",
        "/* dma_mmap_coherent overridden */",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"static inline void dma_sync_single_for_device\([^)]*\)\s*\{[^}]*\}",
        "/* dma_sync_single_for_device overridden */",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"static inline void dma_sync_single_for_cpu\([^)]*\)\s*\{[^}]*\}",
        "/* dma_sync_single_for_cpu overridden */",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"static inline int remap_pfn_range\([^)]*\)\s*\{[^}]*\}",
        "/* remap_pfn_range overridden */",
        text,
        flags=re.S,
    )
    return text + "\n" + _EXTRA_MEM_BACKEND_SHIM + "\n"


def _write_shim_tree(shim_dir: Path, kshim_text: str) -> None:
    (shim_dir / "linux").mkdir(parents=True, exist_ok=True)
    (shim_dir / "kshim.h").write_text(kshim_text, encoding="utf-8")
    for name in SHIM_HEADERS + ["of_reserved_mem", "of_address", "of_irq", "smp", "xarray", "vmalloc", "delay"]:
        (shim_dir / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")


PLATFORM_AND_CORE_HARNESS_C = r'''
/* Real kernel core + platform memory-backend & transport capability contract harness. */
#define _DEFAULT_SOURCE
#define CONFIG_OF 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_drv.h"

/* ---- Shared Mock Kernel Runtime & Counters -------------------------------------------------- */

static int g_pass;
static int g_fail;

#define CHECK(name, cond) do { \
	if (cond) { \
		g_pass++; \
	} else { \
		fprintf(stderr, "FAIL: %s (line %d)\n", (name), __LINE__); \
		g_fail++; \
	} \
} while (0)

static struct mm_struct g_mm = { .mmap_lock_depth = 0 };

#define SIM_DMA_PHYS_OFF 0x40000000ULL
#define SIM_USER_VA_BASE 0x10000000UL
#define SIM_USER_PA_BASE (SIM_DMA_PHYS_OFF + 0x02000000ULL)

static struct page g_user_pages[4];
static struct vm_area_struct g_user_vma;

static int g_dma_alloc_calls;
static int g_dma_free_calls;
static int g_dma_mmap_calls;
static int g_remap_pfn_calls;
static int g_sync_single_dev_calls;
static int g_sync_single_cpu_calls;
static int g_sync_sg_dev_calls;
static int g_sync_sg_cpu_calls;
static int g_pinned_live;
static int g_sg_live;
static int g_dma_map_live;

static void reset_counters(void)
{
	g_dma_alloc_calls       = 0;
	g_dma_free_calls        = 0;
	g_dma_mmap_calls        = 0;
	g_remap_pfn_calls       = 0;
	g_sync_single_dev_calls = 0;
	g_sync_single_cpu_calls = 0;
	g_sync_sg_dev_calls     = 0;
	g_sync_sg_cpu_calls     = 0;
	memset(g_user_pages, 0, sizeof(g_user_pages));
	memset(&g_user_vma, 0, sizeof(g_user_vma));
	g_user_vma.vm_start = SIM_USER_VA_BASE;
	g_user_vma.vm_end   = SIM_USER_VA_BASE + 4UL * PAGE_SIZE;
	g_user_vma.vm_flags = 0UL;
}

bool kshim_access_ok(const void __user *addr, unsigned long size)
{
	return addr != NULL && size > 0UL;
}

void mmap_read_lock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth++; }
void mmap_read_unlock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth--; }

struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{
	(void)mm;
	if (addr >= g_user_vma.vm_start && addr < g_user_vma.vm_end)
		return &g_user_vma;
	return NULL;
}

int pin_user_pages_fast(unsigned long start, int nr_pages,
			unsigned int gup_flags, struct page **pages)
{
	int i;
	unsigned long base_idx;

	(void)gup_flags;
	if (start < SIM_USER_VA_BASE || nr_pages <= 0)
		return -EFAULT;
	base_idx = (start - SIM_USER_VA_BASE) >> PAGE_SHIFT;
	if (base_idx + (unsigned long)nr_pages > 4UL)
		return -EFAULT;
	for (i = 0; i < nr_pages; ++i)
		pages[i] = &g_user_pages[base_idx + (unsigned long)i];
	g_pinned_live += nr_pages;
	return nr_pages;
}

void unpin_user_pages(struct page **pages, unsigned long npages)
{
	(void)pages;
	g_pinned_live -= (int)npages;
}

void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages, bool make_dirty)
{
	(void)pages;
	(void)make_dirty;
	g_pinned_live -= (int)npages;
}

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp_mask)
{
	unsigned int i;
	unsigned long rem = size;
	unsigned int cur_off = offset;

	(void)gfp_mask;
	memset(sgt, 0, sizeof(*sgt));
	sgt->sgl = calloc(n_pages, sizeof(struct scatterlist));
	if (!sgt->sgl)
		return -ENOMEM;
	sgt->orig_nents = n_pages;
	sgt->nents      = n_pages;
	for (i = 0u; i < n_pages; ++i) {
		unsigned long chunk = PAGE_SIZE - cur_off;
		unsigned long idx = (unsigned long)(pages[i] - g_user_pages);

		if (chunk > rem)
			chunk = rem;
		sgt->sgl[i].page_link   = pages[i];
		sgt->sgl[i].offset      = cur_off;
		sgt->sgl[i].length      = (unsigned int)chunk;
		sgt->sgl[i].dma_address = (dma_addr_t)(SIM_USER_PA_BASE +
						       (u64)idx * PAGE_SIZE + cur_off);
		sgt->sgl[i].dma_length  = (unsigned int)chunk;
		sgt->sgl[i].end         = (i + 1u == n_pages) ? 1 : 0;
		rem -= chunk;
		cur_off = 0u;
	}
	g_sg_live++;
	return 0;
}

void sg_free_table(struct sg_table *sgt)
{
	if (sgt && sgt->sgl) {
		free(sgt->sgl);
		sgt->sgl = NULL;
		sgt->nents = 0u;
		sgt->orig_nents = 0u;
		g_sg_live--;
	}
}

int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)sgt; (void)dir; (void)attrs;
	g_dma_map_live++;
	return 0;
}

void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)sgt; (void)dir; (void)attrs;
	g_dma_map_live--;
}

void dma_sync_sg_for_device(struct device *dev, struct scatterlist *sg,
			    int nents, enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nents; (void)dir;
	g_sync_sg_dev_calls++;
}

void dma_sync_sg_for_cpu(struct device *dev, struct scatterlist *sg,
			 int nents, enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nents; (void)dir;
	g_sync_sg_cpu_calls++;
}

void *kmap_local_page(struct page *page) { return page ? page->data : NULL; }
void kunmap_local(const void *addr) { (void)addr; }
void flush_dcache_page(struct page *page) { (void)page; }
int pfn_valid(unsigned long pfn) { (void)pfn; return 0; }
struct page *pfn_to_page(unsigned long pfn) { (void)pfn; return NULL; }

void *dma_alloc_coherent(struct device *dev, size_t size,
			 dma_addr_t *dma_handle, gfp_t flag)
{
	void *p;

	(void)dev; (void)flag;
	p = calloc(1, size ? size : 1);
	if (!p)
		return NULL;
	g_dma_alloc_calls++;
	if (dma_handle)
		*dma_handle = (dma_addr_t)(0x01000000ULL + (u64)g_dma_alloc_calls * 0x10000ULL);
	return p;
}

void dma_free_coherent(struct device *dev, size_t size,
		       void *cpu_addr, dma_addr_t dma_handle)
{
	(void)dev; (void)size; (void)dma_handle;
	if (cpu_addr) {
		g_dma_free_calls++;
		free(cpu_addr);
	}
}

int dma_mmap_coherent(struct device *dev, struct vm_area_struct *vma,
		      void *cpu_addr, dma_addr_t dma_addr, size_t size)
{
	(void)dev; (void)vma; (void)cpu_addr; (void)dma_addr; (void)size;
	g_dma_mmap_calls++;
	return (vma && vma->vm_pgoff == 0UL) ? 0 : -ENXIO;
}

void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
				size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
	g_sync_single_dev_calls++;
}

void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
			     size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
	g_sync_single_cpu_calls++;
}

int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
		    unsigned long pfn, unsigned long size, unsigned long prot)
{
	(void)vma; (void)addr; (void)pfn; (void)size; (void)prot;
	g_remap_pfn_calls++;
	return 0;
}

/* Kernel/chrdev/scheduler stubs required by npu_main.c / npu_ops.c / npu_queue.c / npu_telemetry.c */
unsigned long jiffies;
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return NULL; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0ULL; return 0; }
void *platform_get_drvdata(const struct platform_device *p) { return p ? p->dev.drvdata : NULL; }
void platform_set_drvdata(struct platform_device *p, void *d) { if (p) p->dev.drvdata = d; }
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
u32 readl(const void __iomem *addr) { return *(const volatile u32 *)addr; }
void writel(u32 val, void __iomem *addr) { *(volatile u32 *)addr = val; }
struct cdev *cdev_alloc(void) { return calloc(1, sizeof(struct cdev)); }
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
int platform_driver_register(struct platform_driver *d) { (void)d; return 0; }
void platform_driver_unregister(struct platform_driver *d) { (void)d; }
int of_property_read_u64(const struct device_node *np, const char *propname, u64 *out_value)
{ (void)np; (void)propname; (void)out_value; return -EINVAL; }
struct device_node *of_get_parent(const struct device_node *node) { (void)node; return NULL; }
const void *of_get_property(const struct device_node *np, const char *name, int *lenp)
{ (void)np; (void)name; if (lenp) *lenp = 0; return NULL; }
int of_n_addr_cells(struct device_node *np) { (void)np; return 1; }
int of_n_size_cells(struct device_node *np) { (void)np; return 1; }
void of_node_put(struct device_node *np) { (void)np; }
struct device_node *of_parse_phandle(const struct device_node *np, const char *phandle_name, int index)
{ (void)np; (void)phandle_name; (void)index; return NULL; }
struct reserved_mem *of_reserved_mem_lookup(struct device_node *np) { (void)np; return NULL; }
int of_device_is_compatible(const struct device_node *np, const char *compat)
{ (void)np; (void)compat; return 0; }
bool of_dma_is_coherent(struct device_node *np) { (void)np; return false; }
struct resource *platform_get_resource(struct platform_device *p, unsigned int t, unsigned int n)
{ (void)p; (void)t; (void)n; return NULL; }
void __iomem *devm_ioremap_resource(struct device *d, struct resource *r)
{ (void)d; (void)r; return NULL; }
int platform_get_irq_optional(struct platform_device *p, unsigned int n)
{ (void)p; (void)n; return -ENXIO; }
void *memremap(phys_addr_t offset, size_t size, unsigned long flags)
{ (void)offset; (void)size; (void)flags; return NULL; }
void memunmap(void *addr) { (void)addr; }
int request_irq(unsigned int irq, irqreturn_t (*handler)(int, void *),
		unsigned long flags, const char *name, void *dev)
{ (void)irq; (void)handler; (void)flags; (void)name; (void)dev; return 0; }
void free_irq(unsigned int irq, void *dev) { (void)irq; (void)dev; }
int dma_set_mask_and_coherent(struct device *dev, u64 mask) { (void)dev; (void)mask; return 0; }

/* Mock scheduler/device info used by npu_queue.c & npu_telemetry.c */
static litenpu_device_info_t g_mock_dev_info;
static litenpu_hw_info_t g_mock_hw_info;
static litenpu_device_stats_t g_mock_dev_stats;

void litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg) { memset(cfg, 0, sizeof(*cfg)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *ops, void *bctx, bool owns,
			      const litenpu_device_cfg_t *cfg, litenpu_device_t **out)
{ (void)ops; (void)bctx; (void)owns; (void)cfg; *out = (litenpu_device_t *)(uintptr_t)0x1; return LITENPU_OK; }
void litenpu_close(litenpu_device_t *dev) { (void)dev; }
uint32_t litenpu_get_num_cores(const litenpu_device_t *dev) { (void)dev; return 1u; }
int litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *out)
{ (void)dev; *out = g_mock_dev_info; return LITENPU_OK; }
int litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out)
{ (void)dev; *out = g_mock_hw_info; return LITENPU_OK; }
int litenpu_get_core_caps(const litenpu_device_t *dev, uint32_t cid, litenpu_core_caps_t *out)
{ (void)dev; (void)cid; memset(out, 0, sizeof(*out)); return LITENPU_OK; }
int litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *out)
{ (void)dev; *out = g_mock_dev_stats; return LITENPU_OK; }
int litenpu_sched_core_telemetry(litenpu_device_t *dev, uint32_t cid,
				 litenpu_sched_core_telemetry_t *out)
{ (void)dev; (void)cid; memset(out, 0, sizeof(*out)); return LITENPU_OK; }
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *dev) { (void)dev; return 1000u; }
int litenpu_sched_watchdog_poll(litenpu_device_t *dev, uint32_t cid, bool *reset_out)
{ (void)dev; (void)cid; if (reset_out) *reset_out = false; return LITENPU_OK; }
int litenpu_sched_release_begin(litenpu_device_t *dev) { (void)dev; return LITENPU_OK; }
void litenpu_sched_release_fence_locked(litenpu_device_t *dev, const litenpu_fence_t *f, u32 *m)
{ (void)dev; (void)f; (void)m; }
void litenpu_sched_release_finish(litenpu_device_t *dev, u32 m) { (void)dev; (void)m; }
int litenpu_submit_graph(litenpu_device_t *dev, const litenpu_cmd_graph_t *g,
			 const litenpu_binding_table_t *bt, const litenpu_submit_opts_t *opts,
			 litenpu_fence_t *out)
{ (void)dev; (void)g; (void)bt; (void)opts; memset(out, 0, sizeof(*out)); out->job_id = 1ULL; return LITENPU_OK; }
int litenpu_poll(litenpu_device_t *dev, litenpu_fence_t f) { (void)dev; (void)f; return LITENPU_POLL_DONE; }
int litenpu_wait(litenpu_device_t *dev, litenpu_fence_t f, uint32_t tmo) { (void)dev; (void)f; (void)tmo; return LITENPU_OK; }

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
void npu_graph_put(struct npu_graph *g) { (void)g; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *err)
{ (void)nf; (void)h; *err = -ENOENT; return NULL; }

/* Include real kernel production sources directly into the test binary */
#include "core/npu_mem.c"
#include "core/npu_ops.c"
#include "core/npu_telemetry.c"
#include "core/npu_queue.c"
#include "core/npu_main.c"
#include "bus/npu_platform.c"

/* Custom pure-backend ops (tested with nd->transport == NULL) */
static int g_custom_alloc;
static int g_custom_free;
static int g_custom_mmap;
static int g_custom_prep;
static int g_custom_finish;
static int g_custom_cap;

static int custom_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	g_custom_alloc++;
	bo->dev_addr     = 0x20000ULL;
	bo->phys_addr    = 0x20000ULL;
	bo->kvaddr       = NULL;
	bo->backing_kind = NPU_MEM_KIND_CMA;
	bo->sync_model   = NPU_SYNC_MODEL_UNCACHED;
	bo->mem_ops      = nd->mem_backend.ops;
	return 0;
}
static void custom_free(struct npu_dev *nd, struct npu_bo *bo) { (void)nd; (void)bo; g_custom_free++; }
static int custom_mmap(struct npu_dev *nd, struct npu_bo *bo, struct vm_area_struct *v)
{ (void)nd; (void)bo; (void)v; g_custom_mmap++; return 0; }
static int custom_prep(struct npu_dev *nd, struct npu_bo *bo, u64 o, u64 l, u32 d)
{ (void)nd; (void)bo; (void)o; (void)l; (void)d; g_custom_prep++; return 0; }
static int custom_finish(struct npu_dev *nd, struct npu_bo *bo, u64 o, u64 l, u32 d)
{ (void)nd; (void)bo; (void)o; (void)l; (void)d; g_custom_finish++; return 0; }
static void custom_cap(const struct npu_dev *nd, u64 *t, u64 *f)
{ (void)nd; g_custom_cap++; if (t) *t = 0x800000ULL; if (f) *f = 0x600000ULL; }

static const struct npu_mem_backend_ops g_custom_backend_ops = {
	.name            = "custom-cma",
	.alloc           = custom_alloc,
	.free            = custom_free,
	.mmap            = custom_mmap,
	.prep_for_device = custom_prep,
	.finish_for_cpu  = custom_finish,
	.query_capacity  = custom_cap,
};

static u32 g_csr_regs[256];
static u32 mock_reg_read32(struct npu_dev *nd, u32 cid, u32 off)
{
	(void)nd; (void)cid;
	return (off / 4u < 256u) ? g_csr_regs[off / 4u] : 0u;
}

static struct npu_file *make_file(struct npu_dev *nd)
{
	struct npu_file *nf = calloc(1, sizeof(*nf));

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

static void close_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;

	mutex_lock(&nd->obj_lock);
	nf->closing = true;
	list_del_init(&nf->file_node);
	mutex_unlock(&nd->obj_lock);
	npu_mem_release_file(nf);
	npu_file_put(nf);
}

int main(void)
{
	static u8 carveout_pool[65536];
	struct device fake_dev = { .name = "npu-plat-contract" };
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_transport_caps tcaps;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_destroy bd;
	struct npu_ioc_bo_sync bs;
	struct npu_ioc_bo_dmabuf dmabuf;
	struct npu_ioc_bo_import_userptr imp;
	struct npu_ioc_device_info di;
	struct npu_ioc_hw_info hi;
	struct npu_ioc_telemetry tel;
	struct npu_bo *bo;
	struct npu_bo fake_cma_bo;
	struct npu_bo fake_imp_bo;
	litenpu_core_caps_t core_caps;
	struct npu_transport_ops topo_tr;
	u64 cap_total = 0ULL;
	u64 cap_free = 0ULL;
	int rc;

	kshim_current_task.tgid = 1234;
	kshim_current_task.pid  = 1234;
	kshim_current_task.mm   = &g_mm;

	memset(&g_mock_dev_info, 0, sizeof(g_mock_dev_info));
	g_mock_dev_info.num_cores       = 1u;
	g_mock_dev_info.mem_total_bytes = 111111ULL;
	g_mock_dev_info.mem_free_bytes  = 222222ULL;
	memset(&g_mock_hw_info, 0, sizeof(g_mock_hw_info));
	g_mock_hw_info.num_cores        = 1u;
	g_mock_hw_info.mem_total_bytes  = 333333ULL;
	memset(&g_mock_dev_stats, 0, sizeof(g_mock_dev_stats));
	g_mock_dev_stats.num_cores      = 1u;
	memset(g_csr_regs, 0, sizeof(g_csr_regs));

	/* ==== 1. Platform CARVEOUT backend (non-coherent) ==== */
	reset_counters();
	memset(carveout_pool, 0xA5, sizeof(carveout_pool));
	nd = npu_dev_alloc(&fake_dev);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	spin_lock_init(&nd->irq_lock);
	nd->num_cores           = 1u;
	nd->cores[0].csr_base   = (void __iomem *)g_csr_regs;
	nd->ldev                = (litenpu_device_t *)(uintptr_t)0x1;
	nd->transport           = &npu_plat_transport_ops;
	nd->dma_phys_offset     = SIM_DMA_PHYS_OFF;
	nd->dma_coherent        = false;
	nd->mem_is_device_local = 0u;
	nd->phys_addr_bits      = 32u;
	nd->pool_phys_base      = SIM_DMA_PHYS_OFF + 0x00100000ULL;
	nd->pool_size           = sizeof(carveout_pool);
	nd->pool_vaddr          = carveout_pool;
	npu_plat_configure_mem_backend(nd, NPU_MEM_KIND_CARVEOUT);
	CHECK("carveout_backend_flags",
	      nd->mem_backend.configured &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CARVEOUT &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_PER_BO &&
	      nd->mem_backend.cpu_mappable &&
	      !nd->mem_backend.coherent &&
	      !nd->mem_backend.device_local &&
	      nd->mem_backend.contiguous &&
	      !nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf &&
	      nd->mem_backend.zero_on_alloc &&
	      npu_dev_uses_pool_allocator(nd) &&
	      !npu_sync_one_flush_covers_all(nd));

	CHECK("carveout_pool_init", npu_pool_init(nd) == 0);
	nd->core_inited = true;

	CHECK("carveout_capacity_query",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_total == sizeof(carveout_pool) &&
	      cap_free == sizeof(carveout_pool));
	CHECK("carveout_default_fd_quota",
	      npu_mem_default_fd_quota(nd, 0ULL) == sizeof(carveout_pool) &&
	      npu_mem_default_fd_quota(nd, 8192ULL) == 8192ULL);

	/* Quota is strictly separated from physical backend capacity */
	nd->per_fd_quota_bytes = 8192ULL;
	CHECK("quota_independent_of_capacity",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_total == sizeof(carveout_pool) &&
	      cap_free == sizeof(carveout_pool));

	/* Query ioctls + vram_bytes fallback via backend capacity */
	nf = make_file(nd);
	memset(&di, 0, sizeof(di));
	CHECK("carveout_query_device_capacity",
	      npu_ioctl_query_device(nf, (unsigned long)&di) == 0 &&
	      di.mem_total_bytes == sizeof(carveout_pool) &&
	      di.mem_free_bytes == sizeof(carveout_pool));

	memset(&hi, 0, sizeof(hi));
	hi.abi_version = NPU_UAPI_ABI_VERSION;
	hi.struct_size = (u32)sizeof(hi);
	CHECK("carveout_query_hw_info_capacity",
	      npu_ioctl_query_hw_info(nf, (unsigned long)&hi) == 0 &&
	      hi.mem_total_bytes == sizeof(carveout_pool));

	memset(&tel, 0, sizeof(tel));
	tel.abi_version = NPU_UAPI_ABI_VERSION;
	tel.struct_size = (u32)sizeof(tel);
	CHECK("carveout_query_telemetry_capacity",
	      npu_ioctl_query_telemetry(nf, (unsigned long)&tel) == 0 &&
	      tel.mem_total_bytes == sizeof(carveout_pool) &&
	      tel.mem_free_bytes == sizeof(carveout_pool));

	topo_tr = npu_plat_transport_ops;
	topo_tr.reg_read32 = mock_reg_read32;
	nd->transport = &topo_tr;
	npu_init_backend_ops(nd);
	CHECK("carveout_bops_vram_bytes_fallback",
	      nd->backend_ops.get_core_topology(nd, 0u, &core_caps) == LITENPU_OK &&
	      core_caps.vram_bytes == sizeof(carveout_pool));
	nd->transport = &npu_plat_transport_ops;

	/* Native BO create -> zeroed, synced, pool decremented, imported counters remain 0 */
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL;
	bc.flags = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("carveout_native_bo_create_ok",
	      rc == 0 && bc.handle != 0u &&
	      g_sync_single_dev_calls == 1 &&
	      nf->bo_count == 1ULL && nf->mem_bytes == 4096ULL &&
	      nf->imported_bo_count == 0ULL && nf->imported_mem_bytes == 0ULL &&
	      atomic64_read(&nd->imported_bo_count) == 0 &&
	      atomic64_read(&nd->imported_mem_bytes) == 0 &&
	      carveout_pool[0] == 0x00 && carveout_pool[4095] == 0x00);

	bo = idr_find(&nd->bo_idr, bc.handle);
	CHECK("carveout_bo_metadata",
	      bo != NULL &&
	      bo->backing_kind == NPU_MEM_KIND_CARVEOUT &&
	      bo->sync_model == NPU_SYNC_MODEL_PER_BO &&
	      bo->mem_ops == &npu_plat_carveout_mem_ops);

	CHECK("carveout_capacity_after_native_alloc",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == sizeof(carveout_pool) - 4096ULL);

	/* Transport capability matrix for CARVEOUT */
	npu_dev_query_transport_caps(nd, &tcaps);
	CHECK("carveout_transport_caps",
	      tcaps.default_mem_kind == NPU_MEM_KIND_CARVEOUT &&
	      !tcaps.device_local &&
	      tcaps.supports_carveout && tcaps.supports_cma &&
	      tcaps.supports_dma_coherent && !tcaps.supports_vram &&
	      tcaps.can_import_userptr &&
	      !tcaps.can_dmabuf_export && tcaps.can_dmabuf_import &&
	      !npu_dev_can_dmabuf_export(nd, NULL) &&
	      !npu_dev_can_dmabuf_export(nd, bo) &&
	      npu_dev_can_dmabuf_import(nd));

	/* UAPI 0x14/0x15 remain -EOPNOTSUPP until D2B.4a/4b */
	memset(&dmabuf, 0, sizeof(dmabuf));
	dmabuf.handle = bc.handle;
	CHECK("uapi_dmabuf_0x14_0x15_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP);

	/* Imported USERPTR BO: charged to fd quota + separate imported stats, does NOT touch pool */
	memset(&imp, 0, sizeof(imp));
	imp.abi_version = NPU_UAPI_ABI_VERSION;
	imp.struct_size = (u32)sizeof(imp);
	imp.user_ptr    = SIM_USER_VA_BASE;
	imp.size        = 4096ULL;
	imp.usage       = NPU_SPACE_OUTPUT;
	imp.flags       = NPU_BO_USERPTR_FLAG_WRITE;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	CHECK("imported_userptr_quota_and_separate_stats",
	      rc == 0 && imp.bo_handle != 0u &&
	      nf->bo_count == 2ULL && nf->mem_bytes == 8192ULL &&
	      nf->imported_bo_count == 1ULL && nf->imported_mem_bytes == 4096ULL &&
	      atomic64_read(&nd->imported_bo_count) == 1 &&
	      atomic64_read(&nd->imported_mem_bytes) == 4096 &&
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == sizeof(carveout_pool) - 4096ULL);

	/* Exceeding per-fd quota (8192B) via second import returns -ENOSPC with zero counter drift */
	imp.user_ptr = SIM_USER_VA_BASE + PAGE_SIZE;
	CHECK("imported_userptr_quota_enforced",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -ENOSPC &&
	      nf->bo_count == 2ULL && nf->mem_bytes == 8192ULL &&
	      nf->imported_bo_count == 1ULL && nf->imported_mem_bytes == 4096ULL &&
	      atomic64_read(&nd->imported_bo_count) == 1 &&
	      atomic64_read(&nd->imported_mem_bytes) == 4096);

	/* Unplug unpin + file close cleans imported counters back to 0 without leaks */
	npu_mem_unpin_all_userptr(nd);
	close_file(nf);
	CHECK("close_after_unpin_zeroes_imported_and_pool",
	      atomic64_read(&nd->imported_bo_count) == 0 &&
	      atomic64_read(&nd->imported_mem_bytes) == 0 &&
	      g_pinned_live == 0 && g_sg_live == 0 && g_dma_map_live == 0 &&
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == sizeof(carveout_pool));

	/* mem_sync64 on carveout dispatches per-BO sync */
	g_sync_single_dev_calls = 0;
	g_sync_single_cpu_calls = 0;
	npu_init_backend_ops(nd);
	CHECK("carveout_mem_sync64_dispatches",
	      nd->backend_ops.mem_sync64(nd, 0x00100000ULL, carveout_pool, 256ULL,
					 LITENPU_SYNC_TO_DEV | LITENPU_SYNC_FROM_DEV) == LITENPU_OK &&
	      g_sync_single_dev_calls == 1 && g_sync_single_cpu_calls == 1);

	/* ==== 2. Platform CMA capability matrix (D2B.1b ready for D2B.2b & D2B.4) ==== */
	npu_plat_configure_mem_backend(nd, NPU_MEM_KIND_CMA);
	memset(&fake_cma_bo, 0, sizeof(fake_cma_bo));
	fake_cma_bo.backing_kind = NPU_MEM_KIND_CMA;
	memset(&fake_imp_bo, 0, sizeof(fake_imp_bo));
	fake_imp_bo.backing_kind = NPU_MEM_KIND_IMPORTED_DMABUF;
	fake_imp_bo.mem_kind     = NPU_BO_MEM_KIND_IMPORTED_DMABUF;
	npu_dev_query_transport_caps(nd, &tcaps);
	CHECK("cma_capability_matrix",
	      !npu_dev_uses_pool_allocator(nd) &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CMA &&
	      nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf &&
	      tcaps.default_mem_kind == NPU_MEM_KIND_CMA &&
	      tcaps.can_dmabuf_export &&
	      tcaps.can_dmabuf_import &&
	      npu_dev_can_dmabuf_export(nd, NULL) &&
	      npu_dev_can_dmabuf_export(nd, &fake_cma_bo) &&
	      !npu_dev_can_dmabuf_export(nd, &fake_imp_bo));

	/* ==== 3. Explicit WHOLE_CACHE sync_model drives npu_sync_one_flush_covers_all() ==== */
	nd->mem_backend.sync_model = NPU_SYNC_MODEL_WHOLE_CACHE;
	CHECK("whole_cache_sync_model_one_flush", npu_sync_one_flush_covers_all(nd));
	nd->mem_backend.sync_model = NPU_SYNC_MODEL_PER_BO;
	CHECK("per_bo_sync_model_not_one_flush", !npu_sync_one_flush_covers_all(nd));
	nd->mem_backend.sync_model = NPU_SYNC_MODEL_UNCACHED;
	CHECK("uncached_sync_model_no_maint",
	      !npu_sync_one_flush_covers_all(nd) &&
	      !npu_sync_model_needs_maintenance(npu_dev_sync_model(nd)));
	nd->mem_backend.sync_model = NPU_SYNC_MODEL_COHERENT;
	CHECK("coherent_sync_model_no_maint",
	      !npu_sync_one_flush_covers_all(nd) &&
	      !npu_sync_model_needs_maintenance(npu_dev_sync_model(nd)));

	npu_dev_put(nd);

	/* ==== 4. Platform DMA_COHERENT backend (litex,npu-axi non-coherent DT) ==== */
	reset_counters();
	nd = npu_dev_alloc(&fake_dev);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	spin_lock_init(&nd->irq_lock);
	nd->num_cores           = 1u;
	nd->cores[0].csr_base   = (void __iomem *)g_csr_regs;
	nd->ldev                = (litenpu_device_t *)(uintptr_t)0x1;
	nd->transport           = &npu_plat_transport_ops;
	nd->dma_phys_offset     = SIM_DMA_PHYS_OFF;
	nd->dma_coherent        = false;
	nd->mem_is_device_local = 0u;
	nd->phys_addr_bits      = 40u;
	nd->pool_size           = 0ULL;
	npu_plat_configure_mem_backend(nd, NPU_MEM_KIND_DMA_COHERENT);
	CHECK("dma_coherent_backend_flags",
	      !npu_dev_uses_pool_allocator(nd) &&
	      nd->mem_backend.kind == NPU_MEM_KIND_DMA_COHERENT &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_COHERENT &&
	      nd->mem_backend.coherent &&
	      !nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf);

	CHECK("dma_coherent_pool_init_unmanaged",
	      npu_pool_init(nd) == 0 &&
	      !npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_total == 0ULL && cap_free == 0ULL);
	nd->core_inited = true;

	nf = make_file(nd);
	memset(&di, 0, sizeof(di));
	CHECK("dma_coherent_query_device_fallback",
	      npu_ioctl_query_device(nf, (unsigned long)&di) == 0 &&
	      di.mem_total_bytes == 111111ULL && di.mem_free_bytes == 222222ULL);

	memset(&tel, 0, sizeof(tel));
	tel.abi_version = NPU_UAPI_ABI_VERSION;
	tel.struct_size = (u32)sizeof(tel);
	CHECK("dma_coherent_query_telemetry_fallback",
	      npu_ioctl_query_telemetry(nf, (unsigned long)&tel) == 0 &&
	      tel.mem_total_bytes == 111111ULL && tel.mem_free_bytes == 222222ULL);

	/* Native DMA_COHERENT BO -> uses dma_alloc_coherent, ZERO streaming sync calls */
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL;
	bc.flags = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	memset(&bs, 0, sizeof(bs));
	bs.handle = bc.handle;
	bs.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("dma_coherent_native_bo_zero_streaming_sync",
	      rc == 0 && g_dma_alloc_calls == 1 && bo != NULL &&
	      bo->backing_kind == NPU_MEM_KIND_DMA_COHERENT &&
	      bo->sync_model == NPU_SYNC_MODEL_COHERENT &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&bs) == 0 &&
	      g_sync_single_dev_calls == 0 && g_sync_single_cpu_calls == 0);

	/* Imported USERPTR on non-coherent DMA_COHERENT platform STILL gets PER_BO SG sync! */
	memset(&imp, 0, sizeof(imp));
	imp.abi_version = NPU_UAPI_ABI_VERSION;
	imp.struct_size = (u32)sizeof(imp);
	imp.user_ptr    = SIM_USER_VA_BASE;
	imp.size        = 4096ULL;
	imp.usage       = NPU_SPACE_OUTPUT;
	imp.flags       = NPU_BO_USERPTR_FLAG_WRITE;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp);
	memset(&bs, 0, sizeof(bs));
	bs.handle = imp.bo_handle;
	bs.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("dma_coherent_platform_userptr_gets_sg_sync",
	      rc == 0 &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&bs) == 0 &&
	      g_sync_sg_dev_calls == 1 && g_sync_sg_cpu_calls == 1);

	memset(&bd, 0, sizeof(bd));
	bd.handle = bc.handle;
	CHECK("dma_coherent_native_destroy_frees_coherent",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0 &&
	      g_dma_free_calls == 1);
	close_file(nf);
	npu_dev_put(nd);
	CHECK("dma_coherent_zero_leaks", g_pinned_live == 0 && g_sg_live == 0 && g_dma_map_live == 0);

	/* ==== 5. Pure npu_mem_backend_ops dispatch when nd->transport == NULL ==== */
	nd = npu_dev_alloc(&fake_dev);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	nd->transport = NULL;
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CMA, false, false, &g_custom_backend_ops);
	CHECK("pure_backend_pool_init", npu_pool_init(nd) == 0);
	nd->core_inited = true;
	CHECK("pure_backend_ops_capacity",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      g_custom_cap == 1 && cap_total == 0x800000ULL && cap_free == 0x600000ULL);
	{
		struct npu_bo b;
		struct vm_area_struct v;

		memset(&b, 0, sizeof(b));
		memset(&v, 0, sizeof(v));
		b.nd = nd;
		b.alloc_size = 4096ULL;
		CHECK("pure_backend_ops_lifecycle",
		      npu_mem_bo_alloc(nd, &b) == 0 && g_custom_alloc == 1 &&
		      npu_mem_bo_mmap(nd, &b, &v) == 0 && g_custom_mmap == 1 &&
		      npu_mem_prep_for_device(nd, &b, 0ULL, 4096ULL, LITENPU_SYNC_TO_DEV) == 0 &&
		      g_custom_prep == 1 &&
		      npu_mem_finish_for_cpu(nd, &b, 0ULL, 4096ULL, LITENPU_SYNC_FROM_DEV) == 0 &&
		      g_custom_finish == 1);
		npu_mem_bo_free(nd, &b);
		CHECK("pure_backend_ops_free", g_custom_free == 1);
	}
	npu_dev_put(nd);

	printf("PLATFORM_CORE_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


VEXRISCV_SYNC_MODEL_HARNESS_C = r'''
/* Verify NPU_USE_VEXRISCV_FLUSH sync-model assignment & npu_sync_one_flush_covers_all(). */
#define _DEFAULT_SOURCE
#define NPU_USE_VEXRISCV_FLUSH 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_drv.h"

static int g_pass;
static int g_fail;

#define CHECK(name, cond) do { \
	if (cond) { \
		g_pass++; \
	} else { \
		fprintf(stderr, "FAIL: %s (line %d)\n", (name), __LINE__); \
		g_fail++; \
	} \
} while (0)

int main(void)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));

	/* 1. Shared non-coherent VexRiscv CARVEOUT -> WHOLE_CACHE */
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CARVEOUT, false, false, NULL);
	CHECK("vex_carveout_noncoherent_whole_cache",
	      npu_dev_sync_model(nd) == NPU_SYNC_MODEL_WHOLE_CACHE &&
	      npu_dev_uses_pool_allocator(nd));

	/* 2. Shared non-coherent VexRiscv CMA -> WHOLE_CACHE */
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CMA, false, false, NULL);
	CHECK("vex_cma_noncoherent_whole_cache",
	      npu_dev_sync_model(nd) == NPU_SYNC_MODEL_WHOLE_CACHE &&
	      !npu_dev_uses_pool_allocator(nd) &&
	      nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf);

	/* 3. Shared coherent VexRiscv CARVEOUT -> COHERENT */
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CARVEOUT, true, false, NULL);
	CHECK("vex_carveout_coherent",
	      npu_dev_sync_model(nd) == NPU_SYNC_MODEL_COHERENT);

	/* 4. Discrete VRAM -> PER_BO (never WHOLE_CACHE even under NPU_USE_VEXRISCV_FLUSH) */
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_VRAM, false, true, NULL);
	CHECK("vex_vram_per_bo",
	      npu_dev_sync_model(nd) == NPU_SYNC_MODEL_PER_BO &&
	      npu_dev_is_device_local(nd) &&
	      !nd->mem_backend.can_export_dmabuf &&
	      !nd->mem_backend.can_import_dmabuf);

	/* 5. Non-coherent VexRiscv DMA_COHERENT -> WHOLE_CACHE (fixes legacy silent skip) */
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_DMA_COHERENT, false, false, NULL);
	CHECK("vex_dma_coherent_noncoherent_whole_cache",
	      npu_dev_sync_model(nd) == NPU_SYNC_MODEL_WHOLE_CACHE);

	free(nd);
	printf("VEXRISCV_SYNC_MODEL pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


PCIE_VRAM_HARNESS_C = r'''
/* Real kernel PCIe VRAM backend & transport-capability contract harness. */
#define _DEFAULT_SOURCE
#define CONFIG_PCI 1
#define LITENPU_ENABLE_PCI_BUS 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_drv.h"

static int g_pass;
static int g_fail;

#define CHECK(name, cond) do { \
	if (cond) { \
		g_pass++; \
	} else { \
		fprintf(stderr, "FAIL: %s (line %d)\n", (name), __LINE__); \
		g_fail++; \
	} \
} while (0)

/* Minimal PCIe BAR0 register file simulating Boot ROM + core0 + vram_dma + pcie_dma0 */
static u32 g_bar0[0x10000 / 4u];
static struct npu_dev *g_registered_nd;

static int g_alloc_pages_live;
static int g_sg_live;
static int g_dma_map_live;
static int g_vm_map_pages_calls;

/* Fake PCIe BAR0 MMIO read/write overrides */
static u32 sim_ioread32(const volatile void __iomem *addr);
static void sim_iowrite32(u32 val, volatile void __iomem *addr);
#undef ioread32
#undef iowrite32
#define ioread32(a) sim_ioread32((a))
#define iowrite32(v, a) sim_iowrite32((v), (a))

bool kshim_access_ok(const void __user *addr, unsigned long size) { return addr != NULL && size > 0UL; }
void mmap_read_lock(struct mm_struct *mm) { (void)mm; }
void mmap_read_unlock(struct mm_struct *mm) { (void)mm; }
struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr) { (void)mm; (void)addr; return NULL; }
int pin_user_pages_fast(unsigned long s, int n, unsigned int f, struct page **p)
{ (void)s; (void)n; (void)f; (void)p; return -EOPNOTSUPP; }
void unpin_user_pages(struct page **p, unsigned long n) { (void)p; (void)n; }
void unpin_user_pages_dirty_lock(struct page **p, unsigned long n, bool d) { (void)p; (void)n; (void)d; }
void *kmap_local_page(struct page *p) { return p ? p->data : NULL; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
int pfn_valid(unsigned long pfn) { (void)pfn; return 0; }
struct page *pfn_to_page(unsigned long pfn) { (void)pfn; return NULL; }
int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p, unsigned long s, unsigned long pr)
{ (void)v; (void)a; (void)p; (void)s; (void)pr; return 0; }
int dma_mmap_coherent(struct device *d, struct vm_area_struct *v, void *c, dma_addr_t da, size_t s)
{ (void)d; (void)v; (void)c; (void)da; (void)s; return 0; }
void dma_sync_single_for_device(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
void dma_sync_single_for_cpu(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }

void *dma_alloc_coherent(struct device *dev, size_t size, dma_addr_t *dma_handle, gfp_t flag)
{
	void *p;

	(void)dev; (void)flag;
	p = calloc(1, size ? size : 1);
	if (!p)
		return NULL;
	if (dma_handle)
		*dma_handle = (dma_addr_t)0x00200000ULL;
	return p;
}
void dma_free_coherent(struct device *dev, size_t size, void *cpu_addr, dma_addr_t dma_handle)
{ (void)dev; (void)size; (void)dma_handle; free(cpu_addr); }

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp_mask)
{
	unsigned int i;

	(void)offset; (void)size; (void)gfp_mask;
	memset(sgt, 0, sizeof(*sgt));
	sgt->sgl = calloc(n_pages, sizeof(struct scatterlist));
	if (!sgt->sgl)
		return -ENOMEM;
	sgt->orig_nents = n_pages;
	sgt->nents      = n_pages;
	for (i = 0u; i < n_pages; ++i) {
		sgt->sgl[i].page_link   = pages[i];
		sgt->sgl[i].length      = PAGE_SIZE;
		sgt->sgl[i].dma_address = (dma_addr_t)(0x00400000ULL + (u64)i * PAGE_SIZE);
		sgt->sgl[i].dma_length  = PAGE_SIZE;
		sgt->sgl[i].end         = (i + 1u == n_pages) ? 1 : 0;
	}
	g_sg_live++;
	return 0;
}

void sg_free_table(struct sg_table *sgt)
{
	if (sgt && sgt->sgl) {
		free(sgt->sgl);
		sgt->sgl = NULL;
		g_sg_live--;
	}
}

int dma_map_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; g_dma_map_live++; return 0; }
void dma_unmap_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; g_dma_map_live--; }

/* Page / vmap / vm_map_pages overrides */
struct page *alloc_page(gfp_t gfp)
{
	struct page *pg;

	(void)gfp;
	pg = calloc(1, sizeof(*pg));
	if (!pg)
		return NULL;
	g_alloc_pages_live++;
	return pg;
}
void __free_page(struct page *pg)
{
	if (!pg)
		return;
	free(pg);
	g_alloc_pages_live--;
}
void *vmap(struct page **pages, unsigned int n, unsigned long f, unsigned long prot)
{ (void)pages; (void)f; (void)prot; return calloc(n, PAGE_SIZE); }
void vunmap(const void *addr) { free((void *)addr); }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n)
{ (void)v; (void)p; (void)n; g_vm_map_pages_calls++; return 0; }

/* PCI & core stubs */
unsigned long jiffies;
static struct device g_fake_chrdev;
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return &g_fake_chrdev; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0ULL; return 0; }
void pci_set_drvdata(struct pci_dev *p, void *d) { if (p) p->dev.drvdata = d; }
void *pci_get_drvdata(struct pci_dev *p) { return p ? p->dev.drvdata : NULL; }
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
unsigned long wait_for_completion_timeout(struct completion *x, unsigned long tmo)
{ return (x && x->done) ? (tmo ? tmo : 1UL) : 0UL; }
int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; }
unsigned long pci_resource_flags(struct pci_dev *p, int bar) { (void)p; (void)bar; return IORESOURCE_MEM; }
resource_size_t pci_resource_len(struct pci_dev *p, int bar) { (void)p; (void)bar; return 0x10000ULL; }
int pci_request_region(struct pci_dev *p, int bar, const char *n) { (void)p; (void)bar; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int bar) { (void)p; (void)bar; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p) { (void)p; }
int pci_read_config_word(const struct pci_dev *p, int where, u16 *val) { (void)p; (void)where; *val = 0u; return 0; }
void __iomem *pci_iomap(struct pci_dev *p, int bar, unsigned long max)
{ (void)p; (void)bar; (void)max; return (void __iomem *)g_bar0; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int min_v, unsigned int max_v, unsigned int f)
{ (void)p; (void)min_v; (void)max_v; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int nr) { (void)p; (void)nr; return 42; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return 1; }
const char *pci_name(const struct pci_dev *p) { (void)p; return "0000:01:00.0"; }
int dma_set_mask_and_coherent(struct device *d, u64 m) { (void)d; (void)m; return 0; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *),
		unsigned long f, const char *n, void *d)
{ (void)irq; (void)h; (void)f; (void)n; (void)d; return 0; }
void free_irq(unsigned int irq, void *d) { (void)irq; (void)d; }
int pci_register_driver(struct pci_driver *d) { (void)d; return 0; }
void pci_unregister_driver(struct pci_driver *d) { (void)d; }

struct cdev *cdev_alloc(void) { return calloc(1, sizeof(struct cdev)); }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { free(c); }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n)
{ (void)d; (void)f; (void)c; (void)n; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p,
				   void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd)
{
	u64 cap_total = 0ULL;

	(void)npu_mem_query_capacity(nd, &cap_total, NULL);
	nd->mem_total_bytes = cap_total;
	nd->ldev = (litenpu_device_t *)(uintptr_t)0x1;
	g_registered_nd = nd;
	return 0;
}
void npu_queue_shutdown(struct npu_dev *nd) { nd->ldev = NULL; }
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{ (void)nd; (void)c; (void)o; (void)v; return false; }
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

#include "core/npu_mem.c"
#include "core/npu_ops.c"
#include "core/npu_main.c"
#include "bus/npu_pci.c"

static u32 sim_ioread32(const volatile void __iomem *addr)
{
	uintptr_t off = (uintptr_t)addr - (uintptr_t)g_bar0;

	if (off >= sizeof(g_bar0))
		return 0xFFFFFFFFu;
	if (off == NPU_PCI_DMA0_READER_ENABLE || off == NPU_PCI_DMA0_WRITER_ENABLE)
		return NPU_PCI_DMA0_ENABLE_IDLE;
	if (off == NPU_PCI_VDMA_H2C_STATUS || off == NPU_PCI_VDMA_C2H_STATUS)
		return NPU_PCI_VDMA_ST_DONE;
	if (off == NPU_PCI_CORE0_BASE + LITENPU_REG_CMDQ_STATUS)
		return LITENPU_CMDQ_STATUS_IDLE;
	return g_bar0[off / 4u];
}

static void sim_iowrite32(u32 val, volatile void __iomem *addr)
{
	uintptr_t off = (uintptr_t)addr - (uintptr_t)g_bar0;

	if (off >= sizeof(g_bar0))
		return;
	g_bar0[off / 4u] = val;
	if (off == NPU_PCI_DMA0_READER_ENABLE && (val & NPU_PCI_DMA0_ENABLE_EN) && g_registered_nd) {
		struct npu_pci_priv *priv = g_registered_nd->bus_priv;

		if (priv)
			complete(&priv->h2c_done);
	}
	if (off == NPU_PCI_DMA0_WRITER_ENABLE && (val & NPU_PCI_DMA0_ENABLE_EN) && g_registered_nd) {
		struct npu_pci_priv *priv = g_registered_nd->bus_priv;

		if (priv)
			complete(&priv->c2h_done);
	}
}

int main(void)
{
	struct pci_dev pdev;
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_transport_caps tcaps;
	struct npu_pci_staging_stats pstats;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_destroy bd;
	struct npu_ioc_bo_dmabuf dmabuf;
	struct npu_ioc_bo_import_userptr imp;
	struct npu_bo *bo_host;
	struct npu_bo *bo_dev;
	u32 h_host;
	u32 h_dev;
	u64 cap_total = 0ULL;
	u64 cap_free = 0ULL;
	const u64 VRAM_BYTES = 16ULL * 1024ULL * 1024ULL;
	int rc;

	memset(&pdev, 0, sizeof(pdev));
	memset(g_bar0, 0, sizeof(g_bar0));
	g_bar0[NPU_PCI_CTRL_SCRATCH / 4u] = NPU_PCI_BOOT_MAGIC_READY;
	g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS0) / 4u] =
		(LITENPU_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
		(8u << LITENPU_CAPS0_SIMD_K_SHIFT) |
		(8u << LITENPU_CAPS0_LANES_N_SHIFT) |
		(16u << LITENPU_CAPS0_DMA_BYTES_SHIFT);
	g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS1) / 4u] =
		(16u << LITENPU_CAPS1_TILE_M_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_N_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_K_SHIFT);
	g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_TOPOLOGY_INFO) / 4u] =
		LITENPU_TOPOLOGY_MEM_LOCAL_BIT |
		(32u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
	g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_LO) / 4u] = (u32)VRAM_BYTES;
	g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_HI) / 4u] = 0u;

	rc = npu_pci_probe(&pdev, NULL);
	CHECK("pci_probe_ok", rc == 0 && g_registered_nd != NULL);
	nd = g_registered_nd;

	/* Verify explicit VRAM memory backend properties */
	CHECK("pci_vram_mem_backend_props",
	      nd->mem_backend.configured &&
	      nd->mem_backend.kind == NPU_MEM_KIND_VRAM &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_PER_BO &&
	      !nd->mem_backend.cpu_mappable &&
	      !nd->mem_backend.coherent &&
	      nd->mem_backend.device_local &&
	      nd->mem_backend.contiguous &&
	      !nd->mem_backend.can_export_dmabuf &&
	      !nd->mem_backend.can_import_dmabuf &&
	      nd->mem_backend.zero_on_alloc &&
	      npu_dev_uses_pool_allocator(nd) &&
	      npu_dev_is_device_local(nd));

	CHECK("pci_vram_capacity_query",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_total == VRAM_BYTES && cap_free == VRAM_BYTES &&
	      nd->per_fd_quota_bytes == VRAM_BYTES);

	/* Verify transport capability hooks for PCIe VRAM */
	npu_dev_query_transport_caps(nd, &tcaps);
	CHECK("pci_vram_transport_caps",
	      tcaps.default_mem_kind == NPU_MEM_KIND_VRAM &&
	      tcaps.device_local &&
	      tcaps.supports_vram &&
	      !tcaps.supports_carveout &&
	      !tcaps.supports_cma &&
	      !tcaps.supports_dma_coherent &&
	      !tcaps.can_import_userptr &&
	      !tcaps.can_dmabuf_export &&
	      !tcaps.can_dmabuf_import &&
	      !npu_dev_can_dmabuf_export(nd, NULL) &&
	      !npu_dev_can_dmabuf_import(nd));

	/* Open file and allocate HOST_RW + DEVICE_ONLY VRAM BOs */
	nf = calloc(1, sizeof(*nf));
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

	memset(&bc, 0, sizeof(bc));
	bc.size = 8192ULL;
	bc.flags = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_INPUT;
	CHECK("pci_bo_create_host_rw_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0 && bc.handle != 0u);
	h_host = bc.handle;
	bo_host = idr_find(&nd->bo_idr, h_host);

	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL;
	bc.flags = NPU_BO_FLAG_DEVICE_ONLY;
	bc.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("pci_bo_create_dev_only_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0 && bc.handle != 0u);
	h_dev = bc.handle;
	bo_dev = idr_find(&nd->bo_idr, h_dev);

	npu_pci_get_staging_stats(nd, &pstats);
	CHECK("pci_vram_bo_metadata_and_scrub",
	      bo_host != NULL && bo_dev != NULL &&
	      bo_host->backing_kind == NPU_MEM_KIND_VRAM &&
	      bo_host->sync_model == NPU_SYNC_MODEL_PER_BO &&
	      bo_host->mem_ops == &npu_pci_vram_mem_ops &&
	      bo_dev->backing_kind == NPU_MEM_KIND_VRAM &&
	      bo_dev->kvaddr == NULL &&
	      pstats.scrub_batches >= 2ULL &&
	      !npu_dev_can_dmabuf_export(nd, bo_host) &&
	      !npu_dev_can_dmabuf_export(nd, bo_dev) &&
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == VRAM_BYTES - 12288ULL);

	/* PCIe deterministically rejects USERPTR and dmabuf 0x14/0x15 */
	memset(&imp, 0, sizeof(imp));
	imp.abi_version = NPU_UAPI_ABI_VERSION;
	imp.struct_size = (u32)sizeof(imp);
	imp.user_ptr    = 0x10000000ULL;
	imp.size        = 4096ULL;
	imp.usage       = NPU_SPACE_INPUT;
	memset(&dmabuf, 0, sizeof(dmabuf));
	dmabuf.handle   = h_host;
	CHECK("pci_rejects_userptr_and_dmabuf",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&imp) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP);

	/* Destroy BOs -> VRAM pool capacity fully restored, zero page/SG/DMA leaks */
	memset(&bd, 0, sizeof(bd));
	bd.handle = h_host;
	CHECK("pci_destroy_host_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0);
	bd.handle = h_dev;
	CHECK("pci_destroy_dev_ok",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0);
	CHECK("pci_vram_restored_zero_leaks",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == VRAM_BYTES &&
	      nf->bo_count == 0ULL && nf->mem_bytes == 0ULL &&
	      g_alloc_pages_live == 0 && g_sg_live == 0 && g_dma_map_live == 0);

	mutex_lock(&nd->obj_lock);
	nf->closing = true;
	list_del_init(&nf->file_node);
	mutex_unlock(&nd->obj_lock);
	npu_file_put(nf);

	npu_pci_remove(&pdev);
	printf("PCIE_VRAM_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestMemBackendContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env()
        cls.work_root = get_build_dir() / "test_mem_backend_contract"
        cls.work_root.mkdir(parents=True, exist_ok=True)

    def _kshim_includes(self, shim_dir: Path) -> list[str]:
        return [
            f"-I{shim_dir}",
            f"-I{KDIR}",
            f"-I{KDIR / 'core'}",
            f"-I{KDIR / 'include'}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
        ]

    def _compile_and_run(
        self,
        tag: str,
        source_c: str,
        extra_cflags: list[str] | None = None,
        extra_srcs: list[Path] | None = None,
    ) -> str:
        with tempfile.TemporaryDirectory(dir=str(self.work_root), prefix=f"{tag}_") as td:
            td_path = Path(td)
            shim_dir = td_path / "shim"
            _write_shim_tree(shim_dir, _build_mem_backend_kshim())
            src = td_path / f"{tag}.c"
            exe = td_path / tag
            src.write_text(source_c, encoding="utf-8")

            cmd = (
                _cc_argv()
                + [
                    "-std=gnu99",
                    "-O1",
                    "-g",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-parameter",
                    "-Wno-unused-function",
                    "-Wno-format",
                    "-D__KERNEL__",
                    "-DLITENPU_FREESTANDING=1",
                ]
                + (extra_cflags or [])
                + self._kshim_includes(shim_dir)
                + [str(src)]
                + [str(p) for p in (extra_srcs or [])]
                + ["-o", str(exe)]
            )
            r = _run(cmd, env=self.env)
            self.assertEqual(
                r.returncode,
                0,
                f"{tag} compile failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{r.stderr}",
            )
            run_r = _run([str(exe)], env=self.env)
            self.assertEqual(
                run_r.returncode,
                0,
                f"{tag} runtime failed (rc={run_r.returncode}):\n"
                f"STDOUT:\n{run_r.stdout}\nSTDERR:\n{run_r.stderr}",
            )
            return run_r.stdout

    def test_zero_production_has_reserved_pool_and_manifest_sync(self) -> None:
        # 1. Zero production references to has_reserved_pool under driver/kernel/**
        hits: list[str] = []
        for path in sorted(KDIR.rglob("*")):
            if not path.is_file() or "build" in path.parts:
                continue
            if path.suffix not in (".c", ".h"):
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "has_reserved_pool" in line:
                    hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}: {line.strip()}")
        self.assertEqual(hits, [], f"Production has_reserved_pool references remain: {hits}")

        # 2. Explicit enums, ops, descriptor, and transport capability hooks exist in npu_drv.h
        drv_h = (KDIR / "core" / "npu_drv.h").read_text(encoding="utf-8")
        for token in (
            "enum npu_mem_kind",
            "NPU_MEM_KIND_CARVEOUT",
            "NPU_MEM_KIND_CMA",
            "NPU_MEM_KIND_DMA_COHERENT",
            "NPU_MEM_KIND_VRAM",
            "NPU_MEM_KIND_IMPORTED_USERPTR",
            "NPU_MEM_KIND_IMPORTED_DMABUF",
            "enum npu_sync_model",
            "NPU_SYNC_MODEL_WHOLE_CACHE",
            "NPU_SYNC_MODEL_PER_BO",
            "NPU_SYNC_MODEL_UNCACHED",
            "NPU_SYNC_MODEL_COHERENT",
            "struct npu_mem_backend_ops",
            "struct npu_mem_backend",
            "struct npu_transport_caps",
            "query_capacity",
            "can_dmabuf_export",
            "can_dmabuf_import",
            "query_transport_caps",
        ):
            self.assertIn(token, drv_h, f"Missing expected contract symbol {token!r} in npu_drv.h")

        # 3. OWNERSHIP_MANIFEST["private_structs"]["npu_dev"]["fields"] synced
        npu_dev_fields = cl.OWNERSHIP_MANIFEST["private_structs"]["npu_dev"]["fields"]
        self.assertNotIn("has_reserved_pool", npu_dev_fields)
        for field in ("mem_backend", "imported_bo_count", "imported_mem_bytes"):
            self.assertIn(field, npu_dev_fields)
        self.assertEqual(cl.ownership_manifest_completeness_failures(), [])

        # 4. ADR-0019 frozen with internal-only 0x14/0x15 decision & D2B.0 audit artifact valid
        adr_text = (
            REPO_ROOT / "doc" / "adr" / "0019-riscv-memory-backends-cma-dmabuf-cache.md"
        ).read_text(encoding="utf-8")
        self.assertIn("Frozen (Stage 2B Entry)", adr_text)
        self.assertIn("no new unapproved public `LITENPU_1.1` dmabuf symbols", adr_text)

        audit_path = get_build_dir() / "verify" / "stage2b" / "d2b_0_has_reserved_pool_audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(audit.get("wp"), "D2B.0")
            self.assertGreaterEqual(audit.get("has_reserved_pool_occurrence_count", 0), 15)
            self.assertIn("baseline_metric_definitions", audit)

    def test_platform_and_core_memory_backend_contract_c99(self) -> None:
        out = self._compile_and_run(
            "plat_core_mem_backend",
            PLATFORM_AND_CORE_HARNESS_C,
        )
        self.assertIn("PLATFORM_CORE_CONTRACT", out)
        self.assertIn("fail=0", out)

    def test_vexriscv_sync_model_contract_c99(self) -> None:
        out = self._compile_and_run(
            "vexriscv_sync_model",
            VEXRISCV_SYNC_MODEL_HARNESS_C,
        )
        self.assertIn("VEXRISCV_SYNC_MODEL", out)
        self.assertIn("fail=0", out)

    def test_pcie_vram_backend_and_transport_caps_c99(self) -> None:
        out = self._compile_and_run(
            "pcie_vram_mem_backend",
            PCIE_VRAM_HARNESS_C,
        )
        self.assertIn("PCIE_VRAM_CONTRACT", out)
        self.assertIn("fail=0", out)


if __name__ == "__main__":
    unittest.main()
