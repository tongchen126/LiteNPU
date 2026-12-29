#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2B (D2B.2b + D2B.3) CMA exported-API kernel backend & mandatory 1 MiB zeroing tests.

Verifies:
  1. Static forbidden-symbol & exported-API audit across `driver/kernel/**`:
     - Zero occurrences of forbidden unexported/banned symbols (`dev_get_cma_area`,
       `dma_alloc_contiguous`, `dma_free_contiguous`, `cma_alloc`, `cma_release`,
       `dma_alloc_pages`, `drm_mm`, `NO_ZERO`).
     - Presence of exported CMA/DMA-attrs APIs (`of_reserved_mem_device_init`,
       `of_reserved_mem_device_release`, `dma_alloc_attrs`, `dma_free_attrs`,
       `dma_mmap_attrs`, `dma_get_sgtable_attrs`) and `NPU_ZERO_CHUNK_BYTES`.
     - UAPI `0x14`/`0x15` remain `-EOPNOTSUPP` until D2B.4a/4b.
  2. Real kernel C99 ASAN+UBSAN harness (`npu_mem.c` + `npu_ops.c` + `npu_telemetry.c` +
     `npu_queue.c` + `npu_main.c` + `bus/npu_platform.c`) for non-VexRiscv platforms:
     - CMA DT dispatch (`shared-dma-pool` + `reusable`, NO `no-map`):
       `of_reserved_mem_device_init()` -> `dma_alloc_attrs()` -> `dma_get_sgtable_attrs()`
       -> `dma_mmap_attrs()` -> `dma_free_attrs()` -> `of_reserved_mem_device_release()`,
       ZERO `memremap()`/`memunmap()` calls on CMA, clean error unwind.
     - VMA cacheability <-> `sync_model` parity: uncached/WC matches `NPU_SYNC_MODEL_UNCACHED`,
       `dma-coherent` matches `NPU_SYNC_MODEL_COHERENT`, tampered/mismatched attributes
       deterministically rejected with `-EINVAL`.
     - Physical contiguity via `dma_get_sgtable_attrs()` (multi-segment adjacent pass;
       hole, overlap, and length-mismatch fail with zero leaks), `dma_phys_offset`
       (with and without DT `dma-ranges`), 32-bit DMA mask overflow, 64 B / page /
       custom alignment validation, and misconfigured CMA DT rejections.
     - Mandatory 1 MiB chunked `cond_resched()` zeroing (`>= 4` invocations for 4 MiB)
       and cross-fd `0xA5` poison security negatives on BOTH CMA and CARVEOUT.
     - Default CARVEOUT (`litex,litenpu-dma` + `no-map`) regression (exact `memremap` path).
  3. Real kernel C99 ASAN+UBSAN harness compiled with `-DNPU_USE_VEXRISCV_FLUSH=1`:
     - Non-coherent RV32 VexRiscv CMA forces `NPU_SYNC_MODEL_WHOLE_CACHE` (cacheable VMA),
       invokes whole-cache flush on zeroing scrub & `BO_SYNC`, rejects WC/UNCACHED/COHERENT
       VMA parity tampering.
     - Coherent RV32 VexRiscv CMA uses `NPU_SYNC_MODEL_COHERENT` with zero flushes.
     - Non-coherent RV32 VexRiscv without valid pool fails probe (`-ENODEV`) with NO silent
       downgrade (`litex,npu` and `litex,npu-axi` non-coherent).
  4. D2B.3 Carveout allocator threshold benchmark (real `npu_mem.c`, 64 MiB pool):
     - 128 live BOs alloc/free p95 latency < 100 us.
     - 1000 mixed-size alloc/free churn without fragmentation failure.
     - Post-churn 4 MiB & 16 MiB contiguous allocations + mandatory 1 MiB chunked zeroing.
     - 64 MiB CMA / pool sizing headroom analysis.
  5. RV32 ILP32 64-bit-div-free compile check on `core/npu_mem.c` and `bus/npu_platform.c`.

All generated artifacts stay under `${LITENPU_BUILD_DIR:-build}`; zero hardcoded absolute paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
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

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_FORBIDDEN_KERNEL_SYMBOLS = (
    "dev_get_cma_area",
    "dma_alloc_contiguous",
    "dma_free_contiguous",
    "cma_alloc",
    "cma_release",
    "dma_alloc_pages",
    "drm_mm",
    "NO_ZERO",
)

_EXTRA_CMA_SHIM_H = r'''
#ifndef _D2B_2B_3_CMA_SHIM_EXT_H
#define _D2B_2B_3_CMA_SHIM_EXT_H

#define KSHIM_HAS_USER_PAGES_API  1
#define KSHIM_HAS_PLAT_PFN_API    1
#define KSHIM_HAS_USERPTR_VMA_API 1
#define KSHIM_HAS_CMA_DMA_API     1
#define KSHIM_HAS_SG_PHYS         1

#undef cond_resched
extern void kshim_cond_resched(void);
#define cond_resched() kshim_cond_resched()

#ifdef KSHIM_HOOK_VEXRISCV_FLUSH
extern void kshim_vexriscv_dcache_flush(void);
#endif

#ifndef FOLL_WRITE
#define FOLL_WRITE (1u << 0)
#endif
#ifndef VM_PFNMAP
#define VM_PFNMAP  0x00000400UL
#endif
#ifndef VM_IO
#define VM_IO      0x00004000UL
#endif
#ifndef DMA_ATTR_WRITE_COMBINE
#define DMA_ATTR_WRITE_COMBINE    (1UL << 2)
#endif
#ifndef DMA_ATTR_FORCE_CONTIGUOUS
#define DMA_ATTR_FORCE_CONTIGUOUS (1UL << 6)
#endif
#ifndef for_each_sgtable_sg
#define for_each_sgtable_sg(sgt, sg, i) \
	for_each_sg((sgt)->sgl, sg, (sgt)->orig_nents, i)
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
extern phys_addr_t sg_phys(struct scatterlist *sg);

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

extern bool of_property_read_bool(const struct device_node *np, const char *propname);
extern int of_reserved_mem_device_init(struct device *dev);
extern void of_reserved_mem_device_release(struct device *dev);

extern void *dma_alloc_attrs(struct device *dev, size_t size,
			     dma_addr_t *dma_handle, gfp_t flag,
			     unsigned long attrs);
extern void dma_free_attrs(struct device *dev, size_t size,
			   void *cpu_addr, dma_addr_t dma_handle,
			   unsigned long attrs);
extern int dma_mmap_attrs(struct device *dev, struct vm_area_struct *vma,
			  void *cpu_addr, dma_addr_t dma_addr,
			  size_t size, unsigned long attrs);
extern int dma_get_sgtable_attrs(struct device *dev, struct sg_table *sgt,
				 void *cpu_addr, dma_addr_t dma_addr,
				 size_t size, unsigned long attrs);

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

#endif /* _D2B_2B_3_CMA_SHIM_EXT_H */
'''


def _build_cma_kshim() -> str:
    text = KSHIM_H
    text = text.replace(
        "struct task_struct { int tgid; int pid; char comm[16]; };",
        "struct mm_struct;\nstruct task_struct { int tgid; int pid; char comm[16]; struct mm_struct *mm; };",
    )
    text = text.replace(
        "struct vm_area_struct {\n\tunsigned long vm_start, vm_end, vm_pgoff;\n\tunsigned long vm_page_prot;",
        "struct vm_area_struct {\n\tunsigned long vm_start, vm_end, vm_pgoff;\n\tunsigned long vm_page_prot;\n\tunsigned long vm_flags;",
    )
    text = text.replace(
        "struct device_node { int dummy; };",
        "struct device_node { const char *name; const char *compat; bool has_reusable; "
        "bool has_nomap; bool has_dma_coherent; bool has_dma_ranges; u64 dma_phys_offset; "
        "bool has_dma_phys_offset; struct device_node *parent; struct device_node *rmem; "
        "u32 dma_ranges_be[3]; };",
    )
    for fn in (
        "dma_alloc_coherent",
        "dma_free_coherent",
        "dma_mmap_coherent",
        "dma_sync_single_for_device",
        "dma_sync_single_for_cpu",
        "remap_pfn_range",
    ):
        text = re.sub(
            rf"static inline [^\n]*{fn}\([^)]*\)\s*\{{[^}}]*\}}",
            f"/* {fn} overridden */",
            text,
            flags=re.S,
        )
    return text + "\n" + _EXTRA_CMA_SHIM_H + "\n"


def _write_shim_tree(shim_dir: Path, kshim_text: str) -> None:
    (shim_dir / "linux").mkdir(parents=True, exist_ok=True)
    (shim_dir / "kshim.h").write_text(kshim_text, encoding="utf-8")
    for name in SHIM_HEADERS + ["of_reserved_mem", "of_address", "of_irq", "smp", "xarray", "vmalloc", "delay"]:
        (shim_dir / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")


# Common mock runtime shared by both non-VexRiscv and VexRiscv CMA harnesses.
_COMMON_CMA_MOCK_RUNTIME_C = r'''
#define _DEFAULT_SOURCE
#define CONFIG_OF 1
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

static struct mm_struct g_mm = { .mmap_lock_depth = 0 };
static struct device g_fake_chrdev = { .name = "litenpu0" };
static u32 g_csr_regs[256];
static struct resource g_fake_res = { .dummy = 1 };

/* ---- Mock DT / Reserved-Memory / CMA / DMA-Attrs State -------------------------------------- */

static struct reserved_mem g_mock_rmem;
static bool g_mock_rmem_valid = true;

static int g_cond_resched_calls;
static int g_vex_flush_calls;
static int g_rmem_init_calls;
static int g_rmem_release_calls;
static int g_rmem_init_rc;
static int g_memremap_calls;
static int g_memunmap_calls;
static int g_dma_set_mask_rc;

static int g_dma_alloc_attrs_calls;
static int g_dma_free_attrs_calls;
static int g_dma_mmap_attrs_calls;
static int g_dma_get_sgtable_calls;
static int g_sg_live;
static int g_dma_live;
static int g_remap_pfn_calls;
static int g_sync_single_dev_calls;
static int g_sync_single_cpu_calls;

static unsigned long g_last_alloc_attrs;
static unsigned long g_last_free_attrs;
static unsigned long g_last_mmap_attrs;
static unsigned long g_last_mmap_pgoff_in_call;
static unsigned long g_last_sg_attrs;
static size_t g_last_alloc_size;
static size_t g_last_free_size;

/* Recycle buffer for cross-fd 0xA5 poison security test on CMA */
static u8 *g_cma_recycle_buf;
static size_t g_cma_recycle_size;
static bool g_cma_use_recycle;
static bool g_cma_poison_on_alloc = true;

/* Configurable dma_handle & SG contiguity injection */
static bool g_override_dma_handle;
static dma_addr_t g_forced_dma_handle;
static bool g_dma_handle_is_dev_relative = true;
static u64 g_sim_dma_phys_off = 0x40000000ULL;
static u64 g_sim_cma_pool_base = 0x44000000ULL;
static u64 g_sim_next_cma_off;

enum sg_inject_mode {
	SG_MODE_SINGLE_CONTIG = 0,
	SG_MODE_MULTI_ADJACENT,
	SG_MODE_HOLE,
	SG_MODE_OVERLAP,
	SG_MODE_LEN_MISMATCH,
	SG_MODE_FAIL_ENXIO,
};
static enum sg_inject_mode g_sg_mode = SG_MODE_SINGLE_CONTIG;

/* Backing pool for carveout regression & cross-fd 0xA5 test */
static u8 *g_carveout_backing;
static size_t g_carveout_backing_size;

static void reset_mocks(void)
{
	g_cond_resched_calls      = 0;
	g_vex_flush_calls         = 0;
	g_rmem_init_calls         = 0;
	g_rmem_release_calls      = 0;
	g_rmem_init_rc            = 0;
	g_memremap_calls          = 0;
	g_memunmap_calls          = 0;
	g_dma_set_mask_rc         = 0;
	g_dma_alloc_attrs_calls   = 0;
	g_dma_free_attrs_calls    = 0;
	g_dma_mmap_attrs_calls    = 0;
	g_dma_get_sgtable_calls   = 0;
	g_remap_pfn_calls         = 0;
	g_sync_single_dev_calls   = 0;
	g_sync_single_cpu_calls   = 0;
	g_last_alloc_attrs        = 0UL;
	g_last_free_attrs         = 0UL;
	g_last_mmap_attrs         = 0UL;
	g_last_mmap_pgoff_in_call = ~0UL;
	g_last_sg_attrs           = 0UL;
	g_last_alloc_size         = 0;
	g_last_free_size          = 0;
	g_override_dma_handle     = false;
	g_forced_dma_handle       = 0;
	g_dma_handle_is_dev_relative = true;
	g_sim_next_cma_off        = 0ULL;
	g_sg_mode                 = SG_MODE_SINGLE_CONTIG;
	g_cma_use_recycle         = false;
	g_cma_poison_on_alloc     = true;
	g_mock_rmem_valid         = true;
}

void kshim_cond_resched(void)
{
	g_cond_resched_calls++;
}

#ifdef KSHIM_HOOK_VEXRISCV_FLUSH
void kshim_vexriscv_dcache_flush(void)
{
	g_vex_flush_calls++;
}
#endif

bool kshim_access_ok(const void __user *addr, unsigned long size)
{
	return addr != NULL && size > 0UL;
}

void mmap_read_lock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth++; }
void mmap_read_unlock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth--; }
struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{ (void)mm; (void)addr; return NULL; }
int pin_user_pages_fast(unsigned long s, int n, unsigned int f, struct page **p)
{ (void)s; (void)n; (void)f; (void)p; return -EOPNOTSUPP; }
void unpin_user_pages(struct page **p, unsigned long n) { (void)p; (void)n; }
void unpin_user_pages_dirty_lock(struct page **p, unsigned long n, bool d)
{ (void)p; (void)n; (void)d; }
int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **p, unsigned int n,
			      unsigned int o, unsigned long sz, gfp_t g)
{ (void)sgt; (void)p; (void)n; (void)o; (void)sz; (void)g; return -EOPNOTSUPP; }

phys_addr_t sg_phys(struct scatterlist *sg)
{
	return sg ? (phys_addr_t)sg->dma_address : (phys_addr_t)0ULL;
}

void sg_free_table(struct sg_table *sgt)
{
	if (sgt && sgt->sgl) {
		free(sgt->sgl);
		sgt->sgl        = NULL;
		sgt->nents      = 0u;
		sgt->orig_nents = 0u;
		g_sg_live--;
	}
}

int dma_map_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; return 0; }
void dma_unmap_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; }
void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void *kmap_local_page(struct page *p) { return p ? p->data : NULL; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
int pfn_valid(unsigned long pfn) { (void)pfn; return 0; }
struct page *pfn_to_page(unsigned long pfn) { (void)pfn; return NULL; }

bool of_property_read_bool(const struct device_node *np, const char *propname)
{
	if (!np || !propname)
		return false;
	if (strcmp(propname, "reusable") == 0)
		return np->has_reusable;
	if (strcmp(propname, "no-map") == 0)
		return np->has_nomap;
	return false;
}

int of_reserved_mem_device_init(struct device *dev)
{
	(void)dev;
	g_rmem_init_calls++;
	return g_rmem_init_rc;
}

void of_reserved_mem_device_release(struct device *dev)
{
	(void)dev;
	g_rmem_release_calls++;
}

void *dma_alloc_attrs(struct device *dev, size_t size,
		      dma_addr_t *dma_handle, gfp_t flag,
		      unsigned long attrs)
{
	void *p;
	u64 phys;

	(void)dev; (void)flag;
	g_dma_alloc_attrs_calls++;
	g_last_alloc_attrs = attrs;
	g_last_alloc_size  = size;

	if (g_cma_use_recycle && g_cma_recycle_buf && size <= g_cma_recycle_size) {
		p = g_cma_recycle_buf;
	} else {
		p = malloc(size ? size : 1);
		if (!p)
			return NULL;
		if (g_cma_poison_on_alloc && size > 0)
			memset(p, 0xA5, size);
	}
	g_dma_live++;

	if (g_override_dma_handle) {
		if (dma_handle)
			*dma_handle = g_forced_dma_handle;
	} else {
		phys = g_sim_cma_pool_base + g_sim_next_cma_off;
		g_sim_next_cma_off += ALIGN((u64)size, (u64)PAGE_SIZE);
		if (dma_handle) {
			*dma_handle = g_dma_handle_is_dev_relative ?
				      (dma_addr_t)(phys - g_sim_dma_phys_off) :
				      (dma_addr_t)phys;
		}
	}
	return p;
}

void dma_free_attrs(struct device *dev, size_t size,
		    void *cpu_addr, dma_addr_t dma_handle,
		    unsigned long attrs)
{
	(void)dev; (void)dma_handle;
	g_dma_free_attrs_calls++;
	g_last_free_attrs = attrs;
	g_last_free_size  = size;
	if (cpu_addr) {
		g_dma_live--;
		if (!(g_cma_use_recycle && cpu_addr == g_cma_recycle_buf))
			free(cpu_addr);
	}
}

int dma_mmap_attrs(struct device *dev, struct vm_area_struct *vma,
		   void *cpu_addr, dma_addr_t dma_addr,
		   size_t size, unsigned long attrs)
{
	(void)dev; (void)cpu_addr; (void)dma_addr; (void)size;
	g_dma_mmap_attrs_calls++;
	g_last_mmap_attrs = attrs;
	g_last_mmap_pgoff_in_call = vma ? vma->vm_pgoff : ~0UL;
	return (vma && vma->vm_pgoff == 0UL) ? 0 : -ENXIO;
}

int dma_get_sgtable_attrs(struct device *dev, struct sg_table *sgt,
			  void *cpu_addr, dma_addr_t dma_addr,
			  size_t size, unsigned long attrs)
{
	u64 base_phys;

	(void)dev; (void)cpu_addr;
	g_dma_get_sgtable_calls++;
	g_last_sg_attrs = attrs;

	if (g_sg_mode == SG_MODE_FAIL_ENXIO)
		return -ENXIO;

	base_phys = g_dma_handle_is_dev_relative ?
		    ((u64)dma_addr + g_sim_dma_phys_off) : (u64)dma_addr;

	memset(sgt, 0, sizeof(*sgt));
	if (g_sg_mode == SG_MODE_SINGLE_CONTIG) {
		sgt->sgl = calloc(1, sizeof(struct scatterlist));
		if (!sgt->sgl)
			return -ENOMEM;
		sgt->orig_nents         = 1u;
		sgt->nents              = 1u;
		sgt->sgl[0].dma_address = (dma_addr_t)base_phys;
		sgt->sgl[0].length      = (unsigned int)size;
		sgt->sgl[0].end         = 1;
		g_sg_live++;
		return 0;
	}
	if (g_sg_mode == SG_MODE_MULTI_ADJACENT && size >= 2u * PAGE_SIZE) {
		sgt->sgl = calloc(2, sizeof(struct scatterlist));
		if (!sgt->sgl)
			return -ENOMEM;
		sgt->orig_nents         = 2u;
		sgt->nents              = 2u;
		sgt->sgl[0].dma_address = (dma_addr_t)base_phys;
		sgt->sgl[0].length      = (unsigned int)PAGE_SIZE;
		sgt->sgl[0].end         = 0;
		sgt->sgl[1].dma_address = (dma_addr_t)(base_phys + PAGE_SIZE);
		sgt->sgl[1].length      = (unsigned int)(size - PAGE_SIZE);
		sgt->sgl[1].end         = 1;
		g_sg_live++;
		return 0;
	}
	if (g_sg_mode == SG_MODE_HOLE) {
		sgt->sgl = calloc(2, sizeof(struct scatterlist));
		if (!sgt->sgl)
			return -ENOMEM;
		sgt->orig_nents         = 2u;
		sgt->nents              = 2u;
		sgt->sgl[0].dma_address = (dma_addr_t)base_phys;
		sgt->sgl[0].length      = (unsigned int)PAGE_SIZE;
		sgt->sgl[0].end         = 0;
		/* 4 KiB physical hole between segment 0 and segment 1 */
		sgt->sgl[1].dma_address = (dma_addr_t)(base_phys + 2ULL * PAGE_SIZE);
		sgt->sgl[1].length      = (unsigned int)(size > PAGE_SIZE ? size - PAGE_SIZE : PAGE_SIZE);
		sgt->sgl[1].end         = 1;
		g_sg_live++;
		return 0;
	}
	if (g_sg_mode == SG_MODE_OVERLAP) {
		sgt->sgl = calloc(2, sizeof(struct scatterlist));
		if (!sgt->sgl)
			return -ENOMEM;
		sgt->orig_nents         = 2u;
		sgt->nents              = 2u;
		sgt->sgl[0].dma_address = (dma_addr_t)base_phys;
		sgt->sgl[0].length      = (unsigned int)(2u * PAGE_SIZE);
		sgt->sgl[0].end         = 0;
		sgt->sgl[1].dma_address = (dma_addr_t)(base_phys + PAGE_SIZE);
		sgt->sgl[1].length      = (unsigned int)PAGE_SIZE;
		sgt->sgl[1].end         = 1;
		g_sg_live++;
		return 0;
	}
	/* SG_MODE_LEN_MISMATCH */
	sgt->sgl = calloc(1, sizeof(struct scatterlist));
	if (!sgt->sgl)
		return -ENOMEM;
	sgt->orig_nents         = 1u;
	sgt->nents              = 1u;
	sgt->sgl[0].dma_address = (dma_addr_t)base_phys;
	sgt->sgl[0].length      = (unsigned int)(size > PAGE_SIZE ? size - PAGE_SIZE : 0u);
	sgt->sgl[0].end         = 1;
	g_sg_live++;
	return 0;
}

void *dma_alloc_coherent(struct device *dev, size_t size, dma_addr_t *dma_handle, gfp_t flag)
{
	return dma_alloc_attrs(dev, size, dma_handle, flag, 0UL);
}

void dma_free_coherent(struct device *dev, size_t size, void *cpu_addr, dma_addr_t dma_handle)
{
	dma_free_attrs(dev, size, cpu_addr, dma_handle, 0UL);
}

int dma_mmap_coherent(struct device *dev, struct vm_area_struct *vma,
		      void *cpu_addr, dma_addr_t dma_addr, size_t size)
{
	return dma_mmap_attrs(dev, vma, cpu_addr, dma_addr, size, 0UL);
}

void dma_sync_single_for_device(struct device *dev, dma_addr_t addr, size_t size, enum dma_data_direction dir)
{ (void)dev; (void)addr; (void)size; (void)dir; g_sync_single_dev_calls++; }

void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr, size_t size, enum dma_data_direction dir)
{ (void)dev; (void)addr; (void)size; (void)dir; g_sync_single_cpu_calls++; }

int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
		    unsigned long pfn, unsigned long size, unsigned long prot)
{ (void)vma; (void)addr; (void)pfn; (void)size; (void)prot; g_remap_pfn_calls++; return 0; }

/* ---- Kernel boilerplate & DT stubs ---------------------------------------------------------- */

unsigned long jiffies;
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return &g_fake_chrdev; }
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
{
	if (np && propname && strcmp(propname, "litex,dma-phys-offset") == 0 &&
	    np->has_dma_phys_offset) {
		*out_value = np->dma_phys_offset;
		return 0;
	}
	return -EINVAL;
}

struct device_node *of_get_parent(const struct device_node *node)
{
	return node ? node->parent : NULL;
}

const void *of_get_property(const struct device_node *np, const char *name, int *lenp)
{
	if (np && name && strcmp(name, "dma-ranges") == 0 && np->has_dma_ranges) {
		if (lenp)
			*lenp = (int)sizeof(np->dma_ranges_be);
		return np->dma_ranges_be;
	}
	if (lenp)
		*lenp = 0;
	return NULL;
}

int of_n_addr_cells(struct device_node *np) { (void)np; return 1; }
int of_n_size_cells(struct device_node *np) { (void)np; return 1; }
void of_node_put(struct device_node *np) { (void)np; }

struct device_node *of_parse_phandle(const struct device_node *np, const char *phandle_name, int index)
{
	if (np && phandle_name && strcmp(phandle_name, "memory-region") == 0 && index == 0)
		return np->rmem;
	return NULL;
}

struct reserved_mem *of_reserved_mem_lookup(struct device_node *np)
{
	(void)np;
	return g_mock_rmem_valid ? &g_mock_rmem : NULL;
}

int of_device_is_compatible(const struct device_node *np, const char *compat)
{
	if (!np || !np->compat || !compat)
		return 0;
	return strcmp(np->compat, compat) == 0 ? 1 : 0;
}

bool of_dma_is_coherent(struct device_node *np)
{
	return np ? np->has_dma_coherent : false;
}

struct resource *platform_get_resource(struct platform_device *p, unsigned int t, unsigned int n)
{
	(void)p; (void)t;
	return (n == 0u) ? &g_fake_res : NULL;
}

void __iomem *devm_ioremap_resource(struct device *d, struct resource *r)
{
	(void)d; (void)r;
	return (void __iomem *)g_csr_regs;
}

int platform_get_irq_optional(struct platform_device *p, unsigned int n)
{ (void)p; (void)n; return -ENXIO; }

void *memremap(phys_addr_t offset, size_t size, unsigned long flags)
{
	(void)offset; (void)flags;
	g_memremap_calls++;
	if (g_carveout_backing && size <= g_carveout_backing_size)
		return g_carveout_backing;
	return calloc(1, size ? size : 1);
}

void memunmap(void *addr)
{
	g_memunmap_calls++;
	if (addr && addr != g_carveout_backing)
		free(addr);
}

int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *),
		unsigned long f, const char *n, void *d)
{ (void)irq; (void)h; (void)f; (void)n; (void)d; return 0; }
void free_irq(unsigned int irq, void *d) { (void)irq; (void)d; }

int dma_set_mask_and_coherent(struct device *dev, u64 mask)
{ (void)dev; (void)mask; return g_dma_set_mask_rc; }

/* Scheduler / graph stubs */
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

/* Include real kernel production sources */
#include "core/npu_mem.c"
#include "core/npu_ops.c"
#include "core/npu_telemetry.c"
#include "core/npu_queue.c"
#include "core/npu_main.c"
#include "bus/npu_platform.c"

static void init_csr_defaults(u32 phys_addr_bits, bool dev_local)
{
	memset(g_csr_regs, 0, sizeof(g_csr_regs));
	g_csr_regs[LITENPU_REG_TOPOLOGY_INFO / 4u] =
		(dev_local ? LITENPU_TOPOLOGY_MEM_LOCAL_BIT : 0u) |
		((phys_addr_bits & LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK)
		 << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
}

static struct npu_file *open_mock_file(struct npu_dev *nd)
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

static void close_mock_file(struct npu_file *nf)
{
	struct npu_dev *nd = nf->nd;

	mutex_lock(&nd->obj_lock);
	nf->closing = true;
	list_del_init(&nf->file_node);
	mutex_unlock(&nd->obj_lock);
	npu_mem_release_file(nf);
	npu_file_put(nf);
}

static bool buf_is_all_zero(const u8 *p, size_t n)
{
	size_t i;

	for (i = 0; i < n; ++i) {
		if (p[i] != 0u)
			return false;
	}
	return true;
}
'''


CMA_HOST_HARNESS_C = _COMMON_CMA_MOCK_RUNTIME_C + r'''
int main(void)
{
	struct device_node soc_node;
	struct device_node rmem_node;
	struct device_node npu_node;
	struct platform_device pdev;
	struct npu_dev *nd;
	struct npu_file *nf_a;
	struct npu_file *nf_b;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_destroy bd;
	struct npu_ioc_bo_sync bs;
	struct npu_ioc_bo_dmabuf dmabuf;
	struct file fake_filp;
	struct vm_area_struct vma;
	struct sg_table sgt;
	struct npu_bo *bo;
	u64 cap_total = 0ULL;
	u64 cap_free = 0ULL;
	int rc;

	kshim_current_task.tgid = 2001;
	kshim_current_task.pid  = 2001;
	kshim_current_task.mm   = &g_mm;
	memset(&g_mock_dev_info, 0, sizeof(g_mock_dev_info));
	g_mock_dev_info.num_cores = 1u;

	/* ==== 1. CMA DT dispatch (shared-dma-pool + reusable, NO no-map, non-coherent WC) ==== */
	reset_mocks();
	init_csr_defaults(32u, false);
	memset(&soc_node, 0, sizeof(soc_node));
	memset(&rmem_node, 0, sizeof(rmem_node));
	memset(&npu_node, 0, sizeof(npu_node));
	memset(&pdev, 0, sizeof(pdev));

	soc_node.has_dma_ranges   = true;
	soc_node.dma_ranges_be[0] = 0x00000000u;
	soc_node.dma_ranges_be[1] = 0x40000000u;
	soc_node.dma_ranges_be[2] = 0x10000000u;

	rmem_node.compat       = "shared-dma-pool";
	rmem_node.has_reusable = true;
	rmem_node.has_nomap    = false;
	g_mock_rmem.base       = 0x44000000ULL;
	g_mock_rmem.size       = 64ULL * 1024ULL * 1024ULL;

	npu_node.compat              = "litex,npu";
	npu_node.parent              = &soc_node;
	npu_node.rmem                = &rmem_node;
	npu_node.has_dma_coherent    = false;
	npu_node.has_dma_phys_offset = true;
	npu_node.dma_phys_offset     = 0x40000000ULL;
	pdev.dev.name                = "npu-cma-wc";
	pdev.dev.of_node             = &npu_node;

	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("cma_probe_ok",
	      rc == 0 && nd != NULL &&
	      g_rmem_init_calls == 1 && g_rmem_release_calls == 0 &&
	      g_memremap_calls == 0 && g_memunmap_calls == 0 &&
	      nd->pool_vaddr == NULL && nd->pool_size == 0ULL &&
	      nd->mem_backend.configured &&
	      nd->mem_backend.reserved_mem_bound &&
	      nd->mem_backend.has_dt_dma_ranges &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CMA &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_UNCACHED &&
	      nd->mem_backend.dma_attrs == (DMA_ATTR_WRITE_COMBINE | DMA_ATTR_FORCE_CONTIGUOUS) &&
	      !nd->mem_backend.coherent &&
	      nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf &&
	      nd->mem_backend.zero_on_alloc &&
	      !npu_dev_uses_pool_allocator(nd));

	CHECK("cma_probe_capacity_and_quota",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_total == 64ULL * 1024ULL * 1024ULL &&
	      cap_free == 64ULL * 1024ULL * 1024ULL &&
	      nd->per_fd_quota_bytes == 64ULL * 1024ULL * 1024ULL);

	/* 4 MiB CMA BO: dma_alloc_attrs + 1 MiB chunked zeroing (>=4 cond_resched) + SG verify */
	nf_a = open_mock_file(nd);
	g_cond_resched_calls = 0;
	memset(&bc, 0, sizeof(bc));
	bc.size       = 4ULL * 1024ULL * 1024ULL;
	bc.flags      = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_WEIGHTS;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = (rc == 0) ? idr_find(&nd->bo_idr, bc.handle) : NULL;
	CHECK("cma_4mb_alloc_zero_and_sg_verified",
	      rc == 0 && bo != NULL &&
	      g_dma_alloc_attrs_calls == 1 &&
	      g_dma_get_sgtable_calls == 1 && g_sg_live == 0 &&
	      g_last_alloc_attrs == (DMA_ATTR_WRITE_COMBINE | DMA_ATTR_FORCE_CONTIGUOUS) &&
	      g_cond_resched_calls >= 4 &&
	      g_sync_single_dev_calls == 0 && g_sync_single_cpu_calls == 0 &&
	      bo->is_dma_alloc && bo->contiguous_verified &&
	      bo->backing_kind == NPU_MEM_KIND_CMA &&
	      bo->sync_model == NPU_SYNC_MODEL_UNCACHED &&
	      bo->dma_attrs == (DMA_ATTR_WRITE_COMBINE | DMA_ATTR_FORCE_CONTIGUOUS) &&
	      bo->dev_addr == 0x04000000ULL &&
	      bo->phys_addr == 0x44000000ULL &&
	      npu_dev_can_dmabuf_export(nd, bo) &&
	      buf_is_all_zero((const u8 *)bo->kvaddr, (size_t)bo->alloc_size));

	/* Export SG helper ready for D2B.4b while UAPI 0x14/0x15 remain -EOPNOTSUPP */
	memset(&sgt, 0, sizeof(sgt));
	CHECK("cma_get_sgtable_helper_ready",
	      npu_mem_get_sgtable(nd, bo, &sgt) == 0 &&
	      g_sg_live == 1 && g_last_sg_attrs == bo->dma_attrs);
	sg_free_table(&sgt);
	CHECK("cma_get_sgtable_freed", g_sg_live == 0);

	memset(&dmabuf, 0, sizeof(dmabuf));
	dmabuf.handle = bc.handle;
	CHECK("cma_uapi_0x14_0x15_still_eopnotsupp",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP);

	/* mmap uses dma_mmap_attrs with exact matching attrs & vm_pgoff=0 inside call */
	fake_filp.private_data = nf_a;
	memset(&vma, 0, sizeof(vma));
	vma.vm_start = 0x20000000UL;
	vma.vm_end   = 0x20000000UL + (unsigned long)bo->alloc_size;
	vma.vm_pgoff = (unsigned long)bc.handle;
	rc = npu_bo_mmap(&fake_filp, &vma);
	CHECK("cma_mmap_attrs_parity_ok",
	      rc == 0 && g_dma_mmap_attrs_calls == 1 && g_remap_pfn_calls == 0 &&
	      g_last_mmap_attrs == bo->dma_attrs &&
	      g_last_mmap_pgoff_in_call == 0UL &&
	      vma.vm_pgoff == (unsigned long)bc.handle);
	if (vma.vm_ops && vma.vm_ops->close)
		vma.vm_ops->close(&vma);

	/* VMA cacheability <-> sync_model parity negatives on WC/uncached CMA */
	bo->sync_model = NPU_SYNC_MODEL_PER_BO;
	CHECK("cma_wc_parity_rejects_per_bo",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL && g_dma_mmap_attrs_calls == 1);
	bo->sync_model = NPU_SYNC_MODEL_COHERENT;
	CHECK("cma_wc_parity_rejects_coherent",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL && g_dma_mmap_attrs_calls == 1);
	bo->sync_model = NPU_SYNC_MODEL_UNCACHED;
	bo->dma_attrs  = 0UL;
	CHECK("cma_wc_parity_rejects_attr_mismatch",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL && g_dma_mmap_attrs_calls == 1);
	bo->dma_attrs  = nd->mem_backend.dma_attrs;

	/* BO_SYNC on UNCACHED CMA emits 0 streaming syncs */
	memset(&bs, 0, sizeof(bs));
	bs.handle = bc.handle;
	bs.dir    = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("cma_uncached_bo_sync_zero_streaming",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_SYNC, (unsigned long)&bs) == 0 &&
	      g_sync_single_dev_calls == 0 && g_sync_single_cpu_calls == 0);

	/* Capacity reflects 4 MiB used; destroy restores 64 MiB */
	CHECK("cma_capacity_while_allocated",
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == 60ULL * 1024ULL * 1024ULL);
	memset(&bd, 0, sizeof(bd));
	bd.handle = bc.handle;
	CHECK("cma_destroy_frees_attrs_and_restores_cap",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0 &&
	      g_dma_free_attrs_calls == 1 &&
	      g_last_free_attrs == (DMA_ATTR_WRITE_COMBINE | DMA_ATTR_FORCE_CONTIGUOUS) &&
	      g_last_free_size == 4ULL * 1024ULL * 1024ULL &&
	      g_dma_live == 0 &&
	      npu_mem_query_capacity(nd, &cap_total, &cap_free) &&
	      cap_free == 64ULL * 1024ULL * 1024ULL);

	/* ==== 2. Cross-fd 0xA5 poison security negative on CMA ==== */
	g_cma_recycle_size = 2ULL * 1024ULL * 1024ULL;
	g_cma_recycle_buf  = malloc(g_cma_recycle_size);
	g_cma_use_recycle  = true;
	memset(g_cma_recycle_buf, 0x5A, g_cma_recycle_size);

	memset(&bc, 0, sizeof(bc));
	bc.size       = g_cma_recycle_size;
	bc.flags      = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	CHECK("cma_fd_a_alloc_zeroed", rc == 0 && bo != NULL && buf_is_all_zero(bo->kvaddr, g_cma_recycle_size));
	/* fd A writes 0xA5 poison across entire 2 MiB buffer and frees BO */
	memset(bo->kvaddr, 0xA5, g_cma_recycle_size);
	bd.handle = bc.handle;
	CHECK("cma_fd_a_destroy", npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0);

	/* fd B opens and receives the recycled CMA backing pages -> strictly 0x00, 0 leaked 0xA5! */
	nf_b = open_mock_file(nd);
	g_cond_resched_calls = 0;
	memset(&bc, 0, sizeof(bc));
	bc.size       = g_cma_recycle_size;
	bc.flags      = NPU_BO_FLAG_HOST_RW;
	bc.space_hint = NPU_SPACE_OUTPUT;
	rc = npu_ioctl_dispatch(nf_b, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	CHECK("cma_cross_fd_a5_poison_scrubbed_to_zero",
	      rc == 0 && bo != NULL && bo->kvaddr == g_cma_recycle_buf &&
	      g_cond_resched_calls >= 2 &&
	      buf_is_all_zero((const u8 *)bo->kvaddr, g_cma_recycle_size));
	bd.handle = bc.handle;
	CHECK("cma_fd_b_destroy", npu_ioctl_dispatch(nf_b, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0);
	g_cma_use_recycle = false;
	free(g_cma_recycle_buf);
	g_cma_recycle_buf = NULL;

	/* ==== 3. Multi-segment adjacent contiguous pass + SG/alignment/DMA-mask negatives ==== */
	g_sg_mode = SG_MODE_MULTI_ADJACENT;
	memset(&bc, 0, sizeof(bc));
	bc.size = 8192ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_multi_seg_adjacent_ok", rc == 0 && g_sg_live == 0);
	bd.handle = bc.handle;
	npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd);

	g_sg_mode = SG_MODE_HOLE;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_sg_hole_rejected_zero_leak", rc == -EOPNOTSUPP && g_dma_live == 0 && g_sg_live == 0);

	g_sg_mode = SG_MODE_OVERLAP;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_sg_overlap_rejected_zero_leak", rc == -EOPNOTSUPP && g_dma_live == 0 && g_sg_live == 0);

	g_sg_mode = SG_MODE_LEN_MISMATCH;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_sg_len_mismatch_rejected_zero_leak", rc == -EIO && g_dma_live == 0 && g_sg_live == 0);

	g_sg_mode = SG_MODE_FAIL_ENXIO;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_sg_enxio_rejected_zero_leak", rc == -ENXIO && g_dma_live == 0 && g_sg_live == 0);

	/* Alignment & 32-bit DMA mask overflow negatives */
	g_sg_mode = SG_MODE_SINGLE_CONTIG;
	g_override_dma_handle = true;

	g_forced_dma_handle = 0x04000020ULL; /* misaligned < 64B & < PAGE_SIZE */
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_misaligned_handle_rejected", rc == -EINVAL && g_dma_live == 0);

	g_forced_dma_handle = 0x04001000ULL; /* 4 KiB aligned, fails 64 KiB custom align */
	bc.align = 65536ULL;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_custom_align_mismatch_rejected", rc == -EINVAL && g_dma_live == 0);
	bc.align = 0ULL;

	g_forced_dma_handle = 0xFFFFF000ULL; /* 8 KiB spans past 32-bit DMA mask */
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_32bit_dma_mask_span_overflow_rejected", rc == -EOVERFLOW && g_dma_live == 0);

	g_forced_dma_handle = 0x100000000ULL; /* > 32-bit DMA mask */
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_32bit_dma_mask_high_rejected", rc == -EOVERFLOW && g_dma_live == 0);

	/* dma_phys_offset subtraction when DT has NO dma-ranges */
	nd->mem_backend.has_dt_dma_ranges = false;
	g_dma_handle_is_dev_relative      = false;
	g_forced_dma_handle               = 0x20000000ULL; /* below dma_phys_offset=0x40000000 */
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_below_dma_phys_offset_rejected", rc == -EOVERFLOW && g_dma_live == 0);

	g_forced_dma_handle = 0x45000000ULL; /* valid CPU phys -> dev_addr=0x05000000 */
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = (rc == 0) ? idr_find(&nd->bo_idr, bc.handle) : NULL;
	CHECK("cma_no_dma_ranges_subtracts_offset",
	      rc == 0 && bo != NULL && bo->dev_addr == 0x05000000ULL && bo->phys_addr == 0x45000000ULL);
	bd.handle = bc.handle;
	npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd);
	g_override_dma_handle = false;
	g_dma_handle_is_dev_relative = true;

	close_mock_file(nf_a);
	close_mock_file(nf_b);
	npu_plat_remove(&pdev);
	CHECK("cma_remove_releases_reserved_mem_no_memunmap",
	      g_rmem_release_calls == 1 && g_memunmap_calls == 0 && g_dma_live == 0);

	/* ==== 4. CMA probe error & DT validation negatives ==== */
	reset_mocks();
	rmem_node.compat = "shared-dma-pool"; rmem_node.has_reusable = true; rmem_node.has_nomap = true;
	CHECK("cma_probe_rejects_reusable_plus_nomap",
	      npu_plat_probe(&pdev) == -EINVAL && g_rmem_init_calls == 0 && g_memremap_calls == 0);

	reset_mocks();
	rmem_node.compat = "shared-dma-pool"; rmem_node.has_reusable = false; rmem_node.has_nomap = false;
	CHECK("cma_probe_rejects_shared_pool_without_reusable",
	      npu_plat_probe(&pdev) == -EINVAL && g_rmem_init_calls == 0 && g_memremap_calls == 0);

	reset_mocks();
	rmem_node.compat = "litex,litenpu-dma"; rmem_node.has_reusable = true; rmem_node.has_nomap = false;
	CHECK("cma_probe_rejects_reusable_without_shared_pool",
	      npu_plat_probe(&pdev) == -EINVAL && g_rmem_init_calls == 0 && g_memremap_calls == 0);

	reset_mocks();
	rmem_node.compat = "shared-dma-pool"; rmem_node.has_reusable = true; rmem_node.has_nomap = false;
	g_mock_rmem.base = 0x44000080ULL; /* not PAGE_SIZE aligned */
	CHECK("cma_probe_rejects_misaligned_pool",
	      npu_plat_probe(&pdev) == -EINVAL && g_rmem_init_calls == 0);

	reset_mocks();
	g_mock_rmem.base = 0x20000000ULL; /* below dma_phys_offset */
	CHECK("cma_probe_rejects_pool_below_offset",
	      npu_plat_probe(&pdev) == -EINVAL && g_rmem_init_calls == 0);

	reset_mocks();
	g_mock_rmem.base = 0x140000000ULL; /* exceeds 32-bit DMA mask */
	CHECK("cma_probe_rejects_pool_over_32bit_mask",
	      npu_plat_probe(&pdev) == -EOVERFLOW && g_rmem_init_calls == 0);

	reset_mocks();
	g_mock_rmem.base = 0x44000000ULL;
	g_rmem_init_rc   = -ENOMEM;
	CHECK("cma_probe_fails_if_rmem_init_fails_no_downgrade",
	      npu_plat_probe(&pdev) == -ENOMEM && g_rmem_init_calls == 1 &&
	      g_rmem_release_calls == 0 && g_memremap_calls == 0);

	reset_mocks();
	g_dma_set_mask_rc = -EIO;
	CHECK("cma_probe_error_unwind_releases_rmem",
	      npu_plat_probe(&pdev) == -EIO && g_rmem_init_calls == 1 &&
	      g_rmem_release_calls == 1 && g_memremap_calls == 0);

	/* ==== 5. Coherent CMA platform (dma-coherent property) ==== */
	reset_mocks();
	g_mock_rmem.base = 0x44000000ULL;
	g_mock_rmem.size = 64ULL * 1024ULL * 1024ULL;
	npu_node.has_dma_coherent = true;
	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("cma_coherent_probe_ok",
	      rc == 0 && nd != NULL &&
	      nd->dma_coherent &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CMA &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_COHERENT &&
	      nd->mem_backend.coherent &&
	      nd->mem_backend.dma_attrs == DMA_ATTR_FORCE_CONTIGUOUS);

	nf_a = open_mock_file(nd);
	memset(&bc, 0, sizeof(bc));
	bc.size = 8192ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	fake_filp.private_data = nf_a;
	vma.vm_start = 0x30000000UL; vma.vm_end = 0x30002000UL; vma.vm_pgoff = bc.handle;
	CHECK("cma_coherent_alloc_mmap_ok",
	      rc == 0 && bo != NULL && bo->sync_model == NPU_SYNC_MODEL_COHERENT &&
	      bo->dma_attrs == DMA_ATTR_FORCE_CONTIGUOUS &&
	      buf_is_all_zero(bo->kvaddr, 8192) &&
	      npu_bo_mmap(&fake_filp, &vma) == 0 &&
	      g_last_mmap_attrs == DMA_ATTR_FORCE_CONTIGUOUS);
	if (vma.vm_ops && vma.vm_ops->close)
		vma.vm_ops->close(&vma);
	/* Tamper WC bit onto coherent BO -> parity rejected */
	bo->dma_attrs |= DMA_ATTR_WRITE_COMBINE;
	CHECK("cma_coherent_parity_rejects_wc_attr",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL);
	bo->dma_attrs = DMA_ATTR_FORCE_CONTIGUOUS;
	close_mock_file(nf_a);
	npu_plat_remove(&pdev);
	CHECK("cma_coherent_remove_clean", g_rmem_release_calls == 1 && g_dma_live == 0);

	/* ==== 6. Default CARVEOUT regression + 1 MiB chunked zeroing + cross-fd 0xA5 negative ==== */
	reset_mocks();
	g_carveout_backing_size = 8ULL * 1024ULL * 1024ULL;
	g_carveout_backing      = malloc(g_carveout_backing_size);
	memset(g_carveout_backing, 0xCC, g_carveout_backing_size);

	rmem_node.compat          = "litex,litenpu-dma";
	rmem_node.has_reusable    = false;
	rmem_node.has_nomap       = true;
	g_mock_rmem.base          = 0x44000000ULL;
	g_mock_rmem.size          = g_carveout_backing_size;
	npu_node.has_dma_coherent = false;

	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("carveout_probe_regression_ok",
	      rc == 0 && nd != NULL &&
	      g_memremap_calls == 1 && g_rmem_init_calls == 0 &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CARVEOUT &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_PER_BO &&
	      !nd->mem_backend.can_export_dmabuf &&
	      nd->mem_backend.can_import_dmabuf &&
	      npu_dev_uses_pool_allocator(nd));

	nf_a = open_mock_file(nd);
	g_cond_resched_calls = 0;
	memset(&bc, 0, sizeof(bc));
	bc.size = 4ULL * 1024ULL * 1024ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_WEIGHTS;
	rc = npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	CHECK("carveout_4mb_chunked_zero_and_sync",
	      rc == 0 && bo != NULL &&
	      g_cond_resched_calls >= 4 && g_sync_single_dev_calls == 1 &&
	      buf_is_all_zero((const u8 *)bo->kvaddr, 4ULL * 1024ULL * 1024ULL));

	/* fd A poisons entire 4 MiB carveout region with 0xA5 and frees it */
	memset(bo->kvaddr, 0xA5, 4ULL * 1024ULL * 1024ULL);
	bd.handle = bc.handle;
	CHECK("carveout_fd_a_destroy", npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0);

	/* fd B allocates same 4 MiB region -> strictly 0x00, zero 0xA5 leaked! */
	nf_b = open_mock_file(nd);
	g_cond_resched_calls = 0;
	g_sync_single_dev_calls = 0;
	rc = npu_ioctl_dispatch(nf_b, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = idr_find(&nd->bo_idr, bc.handle);
	CHECK("carveout_cross_fd_a5_poison_scrubbed_to_zero",
	      rc == 0 && bo != NULL && bo->kvaddr == g_carveout_backing &&
	      g_cond_resched_calls >= 4 && g_sync_single_dev_calls == 1 &&
	      buf_is_all_zero((const u8 *)bo->kvaddr, 4ULL * 1024ULL * 1024ULL));

	close_mock_file(nf_a);
	close_mock_file(nf_b);
	npu_plat_remove(&pdev);
	CHECK("carveout_remove_memunmap_no_rmem_release",
	      g_memunmap_calls == 1 && g_rmem_release_calls == 0);
	free(g_carveout_backing);
	g_carveout_backing = NULL;

	printf("CMA_HOST_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


CMA_VEXRISCV_HARNESS_C = (
    "#define NPU_USE_VEXRISCV_FLUSH 1\n"
    "#define KSHIM_HOOK_VEXRISCV_FLUSH 1\n"
    + _COMMON_CMA_MOCK_RUNTIME_C
    + r'''
int main(void)
{
	struct device_node soc_node;
	struct device_node rmem_node;
	struct device_node npu_node;
	struct platform_device pdev;
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_sync bs;
	struct file fake_filp;
	struct vm_area_struct vma;
	struct npu_bo *bo;
	int rc;

	kshim_current_task.tgid = 3001;
	kshim_current_task.pid  = 3001;
	kshim_current_task.mm   = &g_mm;
	memset(&g_mock_dev_info, 0, sizeof(g_mock_dev_info));
	g_mock_dev_info.num_cores = 1u;

	memset(&soc_node, 0, sizeof(soc_node));
	memset(&rmem_node, 0, sizeof(rmem_node));
	memset(&npu_node, 0, sizeof(npu_node));
	memset(&pdev, 0, sizeof(pdev));

	soc_node.has_dma_ranges   = true;
	soc_node.dma_ranges_be[0] = 0x00000000u;
	soc_node.dma_ranges_be[1] = 0x40000000u;
	soc_node.dma_ranges_be[2] = 0x10000000u;

	rmem_node.compat       = "shared-dma-pool";
	rmem_node.has_reusable = true;
	rmem_node.has_nomap    = false;
	g_mock_rmem.base       = 0x44000000ULL;
	g_mock_rmem.size       = 64ULL * 1024ULL * 1024ULL;

	npu_node.compat              = "litex,npu";
	npu_node.parent              = &soc_node;
	npu_node.rmem                = &rmem_node;
	npu_node.has_dma_coherent    = false;
	npu_node.has_dma_phys_offset = true;
	npu_node.dma_phys_offset     = 0x40000000ULL;
	pdev.dev.name                = "npu-rv32-cma";
	pdev.dev.of_node             = &npu_node;

	/* ==== 1. Non-coherent RV32 VexRiscv CMA -> WHOLE_CACHE + cacheable VMA ==== */
	reset_mocks();
	init_csr_defaults(32u, false);
	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("rv32_cma_probe_whole_cache",
	      rc == 0 && nd != NULL &&
	      g_rmem_init_calls == 1 && g_memremap_calls == 0 &&
	      nd->mem_backend.kind == NPU_MEM_KIND_CMA &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_WHOLE_CACHE &&
	      nd->mem_backend.dma_attrs == DMA_ATTR_FORCE_CONTIGUOUS &&
	      (nd->mem_backend.dma_attrs & DMA_ATTR_WRITE_COMBINE) == 0UL &&
	      npu_sync_one_flush_covers_all(nd));

	/* 4 MiB CMA BO: 4 cond_resched() chunks + VexRiscv D-cache flush after zeroing */
	nf = open_mock_file(nd);
	g_cond_resched_calls = 0;
	g_vex_flush_calls    = 0;
	memset(&bc, 0, sizeof(bc));
	bc.size = 4ULL * 1024ULL * 1024ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	bo = (rc == 0) ? idr_find(&nd->bo_idr, bc.handle) : NULL;
	CHECK("rv32_cma_4mb_zero_triggers_vex_flush",
	      rc == 0 && bo != NULL &&
	      g_cond_resched_calls >= 4 &&
	      g_vex_flush_calls == 1 &&
	      g_sync_single_dev_calls == 0 &&
	      bo->sync_model == NPU_SYNC_MODEL_WHOLE_CACHE &&
	      buf_is_all_zero((const u8 *)bo->kvaddr, 4ULL * 1024ULL * 1024ULL));

	/* mmap succeeds with cacheable attrs matching WHOLE_CACHE; BO_SYNC flushes D-cache */
	fake_filp.private_data = nf;
	memset(&vma, 0, sizeof(vma));
	vma.vm_start = 0x10000000UL;
	vma.vm_end   = 0x10000000UL + (unsigned long)bo->alloc_size;
	vma.vm_pgoff = bc.handle;
	CHECK("rv32_cma_mmap_parity_ok",
	      npu_bo_mmap(&fake_filp, &vma) == 0 &&
	      g_last_mmap_attrs == DMA_ATTR_FORCE_CONTIGUOUS);
	if (vma.vm_ops && vma.vm_ops->close)
		vma.vm_ops->close(&vma);

	memset(&bs, 0, sizeof(bs));
	bs.handle = bc.handle;
	bs.dir    = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	g_vex_flush_calls = 0;
	CHECK("rv32_cma_bo_sync_executes_vex_flushes",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_SYNC, (unsigned long)&bs) == 0 &&
	      g_vex_flush_calls == 2 &&
	      g_sync_single_dev_calls == 0 && g_sync_single_cpu_calls == 0);

	/* VMA cacheability parity negatives on non-coherent RV32 VexRiscv */
	bo->sync_model = NPU_SYNC_MODEL_UNCACHED;
	CHECK("rv32_cma_parity_rejects_uncached_on_noncoherent_rv32",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL);
	bo->sync_model = NPU_SYNC_MODEL_COHERENT;
	CHECK("rv32_cma_parity_rejects_coherent_on_noncoherent_rv32",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL);
	bo->sync_model = NPU_SYNC_MODEL_WHOLE_CACHE;
	bo->dma_attrs |= DMA_ATTR_WRITE_COMBINE;
	CHECK("rv32_cma_parity_rejects_wc_attr_on_noncoherent_rv32",
	      npu_bo_mmap(&fake_filp, &vma) == -EINVAL);
	bo->dma_attrs = DMA_ATTR_FORCE_CONTIGUOUS;

	close_mock_file(nf);
	npu_plat_remove(&pdev);
	CHECK("rv32_cma_remove_clean", g_rmem_release_calls == 1 && g_dma_live == 0);

	/* ==== 2. Coherent RV32 CMA (dma-coherent) -> COHERENT, 0 VexRiscv flushes ==== */
	reset_mocks();
	npu_node.has_dma_coherent = true;
	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("rv32_coherent_cma_probe_ok",
	      rc == 0 && nd != NULL &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_COHERENT &&
	      !npu_sync_one_flush_covers_all(nd));
	nf = open_mock_file(nd);
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
	rc = npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("rv32_coherent_cma_zero_flushes", rc == 0 && g_vex_flush_calls == 0);
	close_mock_file(nf);
	npu_plat_remove(&pdev);

	/* ==== 3. Non-coherent VexRiscv without valid pool fails probe (NO silent downgrade) ==== */
	reset_mocks();
	npu_node.compat           = "litex,npu";
	npu_node.rmem             = NULL;
	npu_node.has_dma_coherent = false;
	CHECK("rv32_litex_npu_no_pool_fails_enodev",
	      npu_plat_probe(&pdev) == -ENODEV && g_memremap_calls == 0 && g_rmem_init_calls == 0);

	reset_mocks();
	npu_node.compat           = "litex,npu-axi";
	npu_node.rmem             = NULL;
	npu_node.has_dma_coherent = false;
	CHECK("rv32_litex_npu_axi_noncoherent_no_pool_fails_enodev",
	      npu_plat_probe(&pdev) == -ENODEV && g_memremap_calls == 0 && g_rmem_init_calls == 0);

	/* Coherent litex,npu-axi without pool still succeeds as DMA_COHERENT */
	reset_mocks();
	npu_node.compat           = "litex,npu-axi";
	npu_node.rmem             = NULL;
	npu_node.has_dma_coherent = true;
	rc = npu_plat_probe(&pdev);
	nd = platform_get_drvdata(&pdev);
	CHECK("rv32_litex_npu_axi_coherent_no_pool_ok",
	      rc == 0 && nd != NULL &&
	      nd->mem_backend.kind == NPU_MEM_KIND_DMA_COHERENT &&
	      nd->mem_backend.sync_model == NPU_SYNC_MODEL_COHERENT);
	npu_plat_remove(&pdev);

	printf("CMA_VEXRISCV_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''
)


ALLOCATOR_THRESHOLD_BENCH_C = r'''
/* Real core/npu_mem.c carveout allocator threshold benchmark (D2B.3). */
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "npu_drv.h"

static int g_pass;
static int g_fail;
static int g_cond_resched_calls;
static int g_prep_sync_calls;

#define CHECK(name, cond) do { \
	if (cond) { \
		g_pass++; \
	} else { \
		fprintf(stderr, "FAIL: %s (line %d)\n", (name), __LINE__); \
		g_fail++; \
	} \
} while (0)

void kshim_cond_resched(void) { g_cond_resched_calls++; }
bool kshim_access_ok(const void __user *a, unsigned long s) { return a != NULL && s > 0UL; }
void mmap_read_lock(struct mm_struct *m) { (void)m; }
void mmap_read_unlock(struct mm_struct *m) { (void)m; }
struct vm_area_struct *find_vma(struct mm_struct *m, unsigned long a) { (void)m; (void)a; return NULL; }
int pin_user_pages_fast(unsigned long s, int n, unsigned int f, struct page **p)
{ (void)s; (void)n; (void)f; (void)p; return -EOPNOTSUPP; }
void unpin_user_pages(struct page **p, unsigned long n) { (void)p; (void)n; }
void unpin_user_pages_dirty_lock(struct page **p, unsigned long n, bool d) { (void)p; (void)n; (void)d; }
int sg_alloc_table_from_pages(struct sg_table *s, struct page **p, unsigned int n,
			      unsigned int o, unsigned long sz, gfp_t g)
{ (void)s; (void)p; (void)n; (void)o; (void)sz; (void)g; return -EOPNOTSUPP; }
void sg_free_table(struct sg_table *s) { (void)s; }
phys_addr_t sg_phys(struct scatterlist *sg) { return sg ? (phys_addr_t)sg->dma_address : 0ULL; }
int dma_map_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; return 0; }
void dma_unmap_sgtable(struct device *d, struct sg_table *s, enum dma_data_direction dir, unsigned long a)
{ (void)d; (void)s; (void)dir; (void)a; }
void *kmap_local_page(struct page *p) { return p ? p->data : NULL; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
void npu_file_put(struct npu_file *nf) { (void)nf; }

#include "core/npu_mem.c"

static int mock_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{ (void)nd; (void)bo; (void)off; (void)len; (void)dir; g_prep_sync_calls++; return 0; }

static const struct npu_mem_backend_ops g_bench_ops = {
	.name            = "carveout-bench",
	.prep_for_device = mock_prep,
	.query_capacity  = npu_mem_pool_query_capacity,
};

static u64 now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b)
{
	u64 va = *(const u64 *)a;
	u64 vb = *(const u64 *)b;

	return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static u64 xorshift64(u64 *state)
{
	u64 x = *state;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return x;
}

static void run_128_live_latency(struct npu_dev *nd, void *backing,
				 double *p50_us, double *p95_us,
				 double *p99_us, double *max_us)
{
	const int LIVE = 128;
	const int ITERS = 2000;
	u64 live_offs[128];
	u64 gap_offs[128];
	u64 samples_ns[2000];
	u64 off, phys, dev;
	void *kv;
	int i;

	nd->pool_vaddr = backing;
	CHECK("bench_pool_init_128", npu_pool_init(nd) == 0);

	/* Interleave 128 live blocks + 128 freed gaps to force worst-case list traversal */
	for (i = 0; i < LIVE; ++i) {
		CHECK("bench_live_setup",
		      npu_pool_alloc_region(nd, 4096ULL, 4096ULL, &live_offs[i], &phys, &dev, &kv) == 0);
		CHECK("bench_gap_setup",
		      npu_pool_alloc_region(nd, 4096ULL, 4096ULL, &gap_offs[i], &phys, &dev, &kv) == 0);
	}
	for (i = 0; i < LIVE; ++i)
		npu_pool_free_region(nd, gap_offs[i]);

	for (i = 0; i < ITERS; ++i) {
		u64 t0 = now_ns();
		int rc = npu_pool_alloc_region(nd, 16384ULL, 4096ULL, &off, &phys, &dev, &kv);
		if (rc == 0)
			npu_pool_free_region(nd, off);
		samples_ns[i] = now_ns() - t0;
		CHECK("bench_iter_ok", rc == 0);
	}

	for (i = 0; i < LIVE; ++i)
		npu_pool_free_region(nd, live_offs[i]);

	CHECK("bench_128_fully_coalesced", nd->mem_free_bytes == nd->pool_size);
	npu_pool_destroy(nd);

	qsort(samples_ns, (size_t)ITERS, sizeof(samples_ns[0]), cmp_u64);
	*p50_us = (double)samples_ns[(ITERS * 50) / 100] / 1000.0;
	*p95_us = (double)samples_ns[(ITERS * 95) / 100] / 1000.0;
	*p99_us = (double)samples_ns[(ITERS * 99) / 100] / 1000.0;
	*max_us = (double)samples_ns[ITERS - 1] / 1000.0;
}

int main(void)
{
	const u64 POOL_BYTES = 64ULL * 1024ULL * 1024ULL;
	static const u64 MIXED_SIZES[] = {
		4096ULL, 16384ULL, 65536ULL, 262144ULL,
		1048576ULL, 2097152ULL, 4194304ULL
	};
	struct npu_dev *nd;
	u8 *backing;
	double meta_p50 = 0.0, meta_p95 = 0.0, meta_p99 = 0.0, meta_max = 0.0;
	double zero_p50 = 0.0, zero_p95 = 0.0, zero_p99 = 0.0, zero_max = 0.0;
	u64 rng = 0xD2B3CAFE12345678ULL;
	struct { bool active; u64 off; u64 sz; } slots[64];
	u64 active_bytes = 0ULL;
	int churn_ops = 0;
	int churn_allocs = 0;
	int churn_frees = 0;
	int churn_failures = 0;
	int i;
	u64 off4 = 0ULL, phys4 = 0ULL, dev4 = 0ULL;
	u64 off16 = 0ULL, phys16 = 0ULL, dev16 = 0ULL;
	void *kv4 = NULL, *kv16 = NULL;
	int resched_4m = 0, resched_16m = 0;
	int rc4, rc16;

	backing = malloc((size_t)POOL_BYTES);
	CHECK("backing_malloc_64mb", backing != NULL);
	if (!backing)
		return 1;
	memset(backing, 0xA5, (size_t)POOL_BYTES);

	nd = calloc(1, sizeof(*nd));
	nd->pool_phys_base  = 0x44000000ULL;
	nd->pool_size       = POOL_BYTES;
	nd->dma_phys_offset = 0x40000000ULL;
	nd->phys_addr_bits  = 32u;
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_CARVEOUT, false, false, &g_bench_ops);

	/* 1a. 128 live BOs pure allocator metadata latency (no memset) */
	run_128_live_latency(nd, NULL, &meta_p50, &meta_p95, &meta_p99, &meta_max);
#ifndef __SANITIZE_ADDRESS__
	CHECK("alloc_128_live_meta_p95_under_100us", meta_p95 < 100.0);
#endif

	/* 1b. 128 live BOs alloc+free WITH mandatory 1 MiB chunked zeroing (16 KiB BO) */
	run_128_live_latency(nd, backing, &zero_p50, &zero_p95, &zero_p99, &zero_max);
#ifndef __SANITIZE_ADDRESS__
	CHECK("alloc_128_live_with_zero_p95_under_100us", zero_p95 < 100.0);
#endif

	/* 2. 1000 mixed-size alloc/free churn without fragmentation failure */
	nd->pool_vaddr = backing;
	CHECK("churn_pool_init", npu_pool_init(nd) == 0);
	memset(slots, 0, sizeof(slots));

	for (churn_ops = 0; churn_ops < 1000; ++churn_ops) {
		int idx = (int)(xorshift64(&rng) % 64ULL);

		if (slots[idx].active) {
			npu_pool_free_region(nd, slots[idx].off);
			active_bytes -= slots[idx].sz;
			slots[idx].active = false;
			churn_frees++;
		} else {
			u64 sz = MIXED_SIZES[xorshift64(&rng) % 7ULL];
			u64 off, phys, dev;
			void *kv;

			if (active_bytes + sz > 32ULL * 1024ULL * 1024ULL) {
				/* Free an active slot first to keep working set <= 32 MiB */
				for (i = 0; i < 64; ++i) {
					if (slots[i].active) {
						npu_pool_free_region(nd, slots[i].off);
						active_bytes -= slots[i].sz;
						slots[i].active = false;
						churn_frees++;
						break;
					}
				}
				continue;
			}
			if (npu_pool_alloc_region(nd, sz, 4096ULL, &off, &phys, &dev, &kv) != 0) {
				churn_failures++;
			} else {
				/* Verify alignment & zeroed head/tail bytes, then taint for next recycle */
				CHECK("churn_align_and_zero",
				      (off & 4095ULL) == 0ULL &&
				      (dev & 63ULL) == 0ULL &&
				      ((u8 *)kv)[0] == 0u && ((u8 *)kv)[sz - 1ULL] == 0u);
				((u8 *)kv)[0] = 0xA5;
				((u8 *)kv)[sz - 1ULL] = 0xA5;
				slots[idx].active = true;
				slots[idx].off    = off;
				slots[idx].sz     = sz;
				active_bytes     += sz;
				churn_allocs++;
			}
		}
	}
	CHECK("churn_1000_zero_failures", churn_failures == 0);

	/* Keep 8 MiB of background live allocations during post-churn 4 MiB + 16 MiB test */
	for (i = 0; i < 64; ++i) {
		if (slots[i].active && active_bytes > 8ULL * 1024ULL * 1024ULL) {
			npu_pool_free_region(nd, slots[i].off);
			active_bytes -= slots[i].sz;
			slots[i].active = false;
		}
	}

	/* 3. Post-churn 4 MiB & 16 MiB contiguous allocations */
	g_cond_resched_calls = 0;
	rc4 = npu_pool_alloc_region(nd, 4ULL * 1024ULL * 1024ULL, 4096ULL,
				    &off4, &phys4, &dev4, &kv4);
	resched_4m = g_cond_resched_calls;
	CHECK("post_churn_4mb_contiguous_ok",
	      rc4 == 0 && kv4 != NULL && (off4 & 4095ULL) == 0ULL &&
	      resched_4m >= 4 && ((u8 *)kv4)[0] == 0u && ((u8 *)kv4)[4194303] == 0u);

	g_cond_resched_calls = 0;
	rc16 = npu_pool_alloc_region(nd, 16ULL * 1024ULL * 1024ULL, 4096ULL,
				     &off16, &phys16, &dev16, &kv16);
	resched_16m = g_cond_resched_calls;
	CHECK("post_churn_16mb_contiguous_ok",
	      rc16 == 0 && kv16 != NULL && (off16 & 4095ULL) == 0ULL &&
	      resched_16m >= 16 && ((u8 *)kv16)[0] == 0u && ((u8 *)kv16)[16777215] == 0u);

	if (rc4 == 0)
		npu_pool_free_region(nd, off4);
	if (rc16 == 0)
		npu_pool_free_region(nd, off16);
	for (i = 0; i < 64; ++i) {
		if (slots[i].active) {
			npu_pool_free_region(nd, slots[i].off);
			slots[i].active = false;
		}
	}

	/* Verify 100% coalesced back to single 64 MiB free block */
	{
		int blk_count = 0;
		struct npu_mem_block *b;

		list_for_each_entry(b, &nd->pool_blocks, list)
			blk_count++;
		CHECK("post_churn_100pct_coalesced_single_block",
		      blk_count == 1 && nd->mem_free_bytes == POOL_BYTES);
	}

	npu_pool_destroy(nd);
	free(nd);
	free(backing);

	printf("BENCH_JSON {\"meta_p50_us\":%.3f,\"meta_p95_us\":%.3f,\"meta_p99_us\":%.3f,"
	       "\"meta_max_us\":%.3f,\"zero_16k_p50_us\":%.3f,\"zero_16k_p95_us\":%.3f,"
	       "\"zero_16k_p99_us\":%.3f,\"zero_16k_max_us\":%.3f,"
	       "\"churn_ops\":%d,\"churn_allocs\":%d,\"churn_frees\":%d,\"churn_failures\":%d,"
	       "\"post_churn_4mb_ok\":%s,\"post_churn_4mb_cond_resched\":%d,"
	       "\"post_churn_16mb_ok\":%s,\"post_churn_16mb_cond_resched\":%d}\n",
	       meta_p50, meta_p95, meta_p99, meta_max,
	       zero_p50, zero_p95, zero_p99, zero_max,
	       churn_ops, churn_allocs, churn_frees, churn_failures,
	       rc4 == 0 ? "true" : "false", resched_4m,
	       rc16 == 0 ? "true" : "false", resched_16m);
	printf("ALLOC_THRESHOLD_BENCH pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestD2B2b3CmaAndZeroing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env()
        cls.work_root = get_build_dir() / "test_d2b_2b_3_cma_zeroing"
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
        *,
        sanitize: bool = True,
        opt_flag: str = "-O1",
        extra_cflags: list[str] | None = None,
    ) -> str:
        with tempfile.TemporaryDirectory(dir=str(self.work_root), prefix=f"{tag}_") as td:
            td_path = Path(td)
            shim_dir = td_path / "shim"
            _write_shim_tree(shim_dir, _build_cma_kshim())
            src = td_path / f"{tag}.c"
            exe = td_path / tag
            src.write_text(source_c, encoding="utf-8")

            san_flags = (
                ["-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
                if sanitize
                else []
            )
            cmd = (
                _cc_argv()
                + [
                    "-std=gnu99",
                    opt_flag,
                    *san_flags,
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
                + [str(src), "-o", str(exe)]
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

    def test_static_forbidden_symbol_and_exported_api_audit(self) -> None:
        """Zero occurrences of banned unexported CMA/DRM/NO_ZERO symbols across driver/kernel/**."""
        hits: list[str] = []
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(sym) for sym in _FORBIDDEN_KERNEL_SYMBOLS) + r")\b"
        )
        for path in sorted(KDIR.rglob("*")):
            if not path.is_file() or "build" in path.parts:
                continue
            if path.suffix not in (".c", ".h"):
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                m = pattern.search(line)
                if m:
                    hits.append(
                        f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}: "
                        f"forbidden={m.group(1)} :: {line.strip()}"
                    )
        self.assertEqual(hits, [], f"Forbidden kernel symbols found: {hits}")

        plat_c = (KDIR / "bus" / "npu_platform.c").read_text(encoding="utf-8")
        for api in (
            "of_reserved_mem_device_init",
            "of_reserved_mem_device_release",
            "dma_alloc_attrs",
            "dma_free_attrs",
            "dma_mmap_attrs",
            "dma_get_sgtable_attrs",
        ):
            self.assertIn(api, plat_c, f"Missing required exported API {api!r} in npu_platform.c")

        drv_h = (KDIR / "core" / "npu_drv.h").read_text(encoding="utf-8")
        mem_c = (KDIR / "core" / "npu_mem.c").read_text(encoding="utf-8")
        self.assertIn("NPU_ZERO_CHUNK_BYTES", drv_h)
        self.assertIn("NPU_ZERO_CHUNK_BYTES", mem_c)
        self.assertIn("npu_mem_get_sgtable", drv_h)

        # UAPI 0x14/0x15 dispatch cleanly from npu_main.c into npu_mem.c (D2B.4a/4b).
        main_c = (KDIR / "core" / "npu_main.c").read_text(encoding="utf-8")
        self.assertRegex(
            main_c,
            r"case\s+NPU_IOC_BO_IMPORT_DMABUF:\s*return\s+npu_ioctl_bo_import_dmabuf\(nf,\s*arg\);",
        )
        self.assertRegex(
            main_c,
            r"case\s+NPU_IOC_BO_EXPORT_DMABUF:\s*return\s+npu_ioctl_bo_export_dmabuf\(nf,\s*arg\);",
        )

    def test_cma_dt_dispatch_mmap_parity_sg_and_cross_fd_zeroing_c99(self) -> None:
        out = self._compile_and_run("d2b_cma_host_contract", CMA_HOST_HARNESS_C, sanitize=True)
        self.assertIn("CMA_HOST_CONTRACT", out)
        self.assertIn("fail=0", out)

    def test_cma_vexriscv_whole_cache_parity_and_no_pool_failure_c99(self) -> None:
        out = self._compile_and_run("d2b_cma_vexriscv_contract", CMA_VEXRISCV_HARNESS_C, sanitize=True)
        self.assertIn("CMA_VEXRISCV_CONTRACT", out)
        self.assertIn("fail=0", out)

    def test_carveout_allocator_thresholds_and_chunked_zeroing_c99(self) -> None:
        # 1. ASAN+UBSAN memory-safety pass
        out_asan = self._compile_and_run(
            "d2b_3_alloc_bench_asan",
            ALLOCATOR_THRESHOLD_BENCH_C,
            sanitize=True,
            opt_flag="-O1",
        )
        self.assertIn("ALLOC_THRESHOLD_BENCH", out_asan)
        self.assertIn("fail=0", out_asan)

        # 2. Release -O2 timing pass verifying p95 < 100 us threshold
        out_opt = self._compile_and_run(
            "d2b_3_alloc_bench_o2",
            ALLOCATOR_THRESHOLD_BENCH_C,
            sanitize=False,
            opt_flag="-O2",
        )
        self.assertIn("ALLOC_THRESHOLD_BENCH", out_opt)
        self.assertIn("fail=0", out_opt)
        bench_line = next(
            (ln for ln in out_opt.splitlines() if ln.startswith("BENCH_JSON ")),
            None,
        )
        self.assertIsNotNone(bench_line)
        metrics = json.loads(bench_line.split(" ", 1)[1])
        self.assertLess(metrics["meta_p95_us"], 100.0)
        self.assertLess(metrics["zero_16k_p95_us"], 100.0)
        self.assertEqual(metrics["churn_ops"], 1000)
        self.assertEqual(metrics["churn_failures"], 0)
        self.assertTrue(metrics["post_churn_4mb_ok"])
        self.assertGreaterEqual(metrics["post_churn_4mb_cond_resched"], 4)
        self.assertTrue(metrics["post_churn_16mb_ok"])
        self.assertGreaterEqual(metrics["post_churn_16mb_cond_resched"], 16)

        # Verify threshold record JSON if present has no hardcoded absolute paths
        rec_path = get_build_dir() / "verify" / "stage2b" / "d2b_3_allocator_thresholds.json"
        if rec_path.is_file():
            raw = rec_path.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r'"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', raw),
                "Hardcoded absolute path found in d2b_3_allocator_thresholds.json",
            )
            rec = json.loads(raw)
            self.assertEqual(rec.get("wp"), "D2B.3")
            self.assertEqual(rec.get("decision"), "KEEP_DEFAULT_CARVEOUT_LINKED_LIST_ALLOCATOR")
            self.assertTrue(rec.get("thresholds_passed"))
            self.assertTrue(rec.get("drm_mm_forbidden"))
            self.assertTrue(rec.get("cma_uses_exported_dma_alloc_attrs_only"))
            zpol = rec.get("zeroing_and_security_policy", {})
            self.assertFalse(zpol.get("no_zero_exposed", True))
            self.assertEqual(zpol.get("chunk_bytes"), 1048576)
            self.assertTrue(zpol.get("cond_resched_per_chunk"))

    def test_legacy_unmodified_kshim_syntax_clean(self) -> None:
        """Unmodified legacy KSHIM_H continues to compile npu_mem.c & npu_platform.c warning-free."""
        with tempfile.TemporaryDirectory(dir=str(self.work_root), prefix="legacy_kshim_") as td:
            shim_dir = Path(td) / "shim"
            _write_shim_tree(shim_dir, KSHIM_H)
            for rel in ("core/npu_mem.c", "bus/npu_platform.c"):
                for extra in (
                    [],
                    ["-D__riscv"],
                    ["-D__riscv", "-DCONFIG_RISCV_DMA_NONCOHERENT=1"],
                    ["-DLINUX_VERSION_CODE=396032"],
                ):
                    with self.subTest(rel=rel, extra=extra):
                        cmd = (
                            _cc_argv()
                            + [
                                "-std=gnu99",
                                "-fsyntax-only",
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
                            + self._kshim_includes(shim_dir)
                            + [str(KDIR / rel)]
                        )
                        r = _run(cmd, env=self.env)
                        self.assertEqual(
                            r.returncode,
                            0,
                            f"legacy KSHIM_H syntax failed for {rel} {extra}:\n{r.stderr}",
                        )

    def test_rv32_ilp32_cma_zeroing_no_64bit_div_helpers(self) -> None:
        rv_cc = shutil.which("riscv64-unknown-elf-gcc", path=self.env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=self.env.get("PATH"))
        if not rv_cc or not rv_nm:
            self.skipTest("riscv64-unknown-elf toolchain unavailable")

        with tempfile.TemporaryDirectory(dir=str(self.work_root), prefix="rv32_cma_") as td:
            td_path = Path(td)
            rv_shim = td_path / "rv32_shim"
            _write_shim_tree(rv_shim, _build_cma_kshim())
            (rv_shim / "sys").mkdir(parents=True, exist_ok=True)
            for name in ("errno", "limits"):
                (rv_shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")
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
                "int snprintf(char *, __SIZE_TYPE__, const char *, ...);\n", encoding="utf-8"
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

            forbidden_div = {"__udivdi3", "__umoddi3", "__divdi3", "__moddi3"}
            forbidden_cma = set(_FORBIDDEN_KERNEL_SYMBOLS)
            for rel in ("core/npu_mem.c", "bus/npu_platform.c"):
                for tag, extra in (
                    ("rv32_vexriscv", []),
                    ("rv32_noncoherent", ["-DCONFIG_RISCV_DMA_NONCOHERENT=1"]),
                ):
                    with self.subTest(rel=rel, variant=tag):
                        obj = td_path / f"{Path(rel).stem}_{tag}.o"
                        cmd = (
                            [
                                rv_cc,
                                "-std=gnu99",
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
                        r = _run(cmd, env=self.env)
                        self.assertEqual(r.returncode, 0, f"{rel} ({tag}) RV32 failed:\n{r.stderr}")
                        nm_r = _run([rv_nm, "-u", str(obj)], env=self.env)
                        self.assertEqual(nm_r.returncode, 0, nm_r.stderr)
                        undefs = {
                            tok.split()[-1] for tok in nm_r.stdout.splitlines() if tok.strip()
                        }
                        self.assertEqual(undefs & forbidden_div, set())
                        self.assertEqual(undefs & forbidden_cma, set())


if __name__ == "__main__":
    unittest.main()
