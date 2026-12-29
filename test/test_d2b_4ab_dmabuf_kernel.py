#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2B (D2B.4a + D2B.4b) dma-buf UAPI dispatch, CMA export, strict sg_phys() import & exporter tests.

Verifies:
  1. Static policy & ADR-0019 contract checks:
     - Zero non-production test/fixture `.c` files under `driver/`.
     - Out-of-tree test exporter lives strictly at
       `test/c_fixtures/kernel_dmabuf_exporter/npu_test_dmabuf.c` + `Makefile`.
     - Zero forbidden CMA/allocator symbols (`dev_get_cma_area`,
       `dma_alloc_contiguous`, `dma_free_contiguous`, `cma_alloc`,
       `cma_release`, `dma_alloc_pages`, `drm_mm`, `NO_ZERO`).
     - Zero DRM/V4L2/UDMABUF production dependencies in `driver/kernel/**`
       or `test/c_fixtures/kernel_dmabuf_exporter/**`.
     - Zero unapproved public `LITENPU_1.1` dmabuf symbols in
       `driver/include/litenpu.h` or `driver/liblitenpu.map` (ADR-0019 frozen).
     - `npu_main.c` dispatches UAPI `0x14`/`0x15` cleanly into `npu_mem.c`.
     - `tools/gen_contracts.py --check` passes cleanly.
  2. Real kernel C99 ASAN+UBSAN harness (`npu_mem.c` + `npu_ops.c` + `npu_graph.c` +
     `npu_queue.c` + `npu_telemetry.c` + `npu_main.c` + `bus/npu_platform.c` +
     freestanding `litenpu_bo.c` + `litenpu_reloc_binding.c` + `litenpu_scheduler.c` +
     `litenpu_scheduler_wait.c`):
     - UAPI `0x14` (import) & `0x15` (export) dispatch (no longer `-EOPNOTSUPP` on CMA/platform).
     - Contiguous CMA BO export -> cross-fd import round-trip, `O_CLOEXEC | O_RDWR`,
       initialized `dma_resv`, `BO_QUERY` metadata (`memory_kind=IMPORTED_DMABUF`,
       `can_mmap=0`, `can_sync=1`), kref retention across early exporter `BO_DESTROY`,
       `BO_DESTROY` & file-close teardown with strict reverse-order unwind (`unmap -> detach -> put`).
     - Export failure rollback (`dma_buf_export` fail, `dma_buf_fd` fail -> `dma_buf_put`,
       zero BO kref or `dma_resv` leak).
     - Import failure strict reverse-order unwind (`attach` fail, `map` fail,
       non-contiguous SG, SG hole, SG overlap, SG length mismatch, misaligned base,
       below `dma_phys_offset`, exceeding `phys_addr_bits`, zero-size dmabuf,
       invalid flags/reserved, quota exceeded, `copy_to_user` fail) with zero bounce copy.
     - Rejection matrix: carveout export (`-EOPNOTSUPP`), `DMA_COHERENT` export
       (`-EOPNOTSUPP`), unverified CMA export (`-EOPNOTSUPP`), re-export of imported
       BO (`-EOPNOTSUPP`), `BO_MAP`/`mmap()` of imported dmabuf BO (`-EOPNOTSUPP`),
       `BO_WRITE`/`BO_READ` of imported dmabuf BO (`-EOPNOTSUPP`).
     - 0-ULP mock/queue graph submit + wait using imported contiguous dmabuf BOs
       (plus early `BO_DESTROY` while fence is in-flight -> teardown only after fence retirement).
  3. Real kernel C99 ASAN+UBSAN PCIe harness (`npu_mem.c` + `npu_ops.c` + `npu_main.c` +
     `bus/npu_pci.c`):
     - PCIe `NPU_MEM_KIND_VRAM` deterministically rejects both `0x14` import and
       `0x15` export with `-EOPNOTSUPP` (zero fake contiguous address, zero `dma_buf_get`/`export`).
  4. RV32 ILP32 64-bit-div-free compile check on `core/npu_mem.c`.

All generated artifacts stay under `${LITENPU_BUILD_DIR:-build}`; zero hardcoded absolute paths.
"""

from __future__ import annotations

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

_FORBIDDEN_SYMBOLS = (
    "dev_get_cma_area",
    "dma_alloc_contiguous",
    "dma_free_contiguous",
    "cma_alloc",
    "cma_release",
    "dma_alloc_pages",
    "drm_mm",
    "NO_ZERO",
)

_FORBIDDEN_PROD_DEPS = (
    "drm/drm_",
    "linux/videodev2.h",
    "linux/udmabuf.h",
    "CONFIG_DRM",
    "CONFIG_UDMABUF",
    "CONFIG_VIDEO_DEV",
)

_EXTRA_DMABUF_SHIM_H = r'''
#ifndef _D2B_4AB_DMABUF_SHIM_EXT_H
#define _D2B_4AB_DMABUF_SHIM_EXT_H

#define KSHIM_HAS_USER_PAGES_API  1
#define KSHIM_HAS_PLAT_PFN_API    1
#define KSHIM_HAS_USERPTR_VMA_API 1
#define KSHIM_HAS_CMA_DMA_API     1
#define KSHIM_HAS_SG_PHYS         1
#define KSHIM_HAS_DMABUF_API      1

#ifndef O_RDWR
#define O_RDWR    00000002
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 02000000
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

#undef copy_to_user
extern unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n);
#define copy_to_user(to, from, n) kshim_copy_to_user((to), (from), (n))

struct mm_struct {
	int mmap_lock_depth;
};

struct dma_resv {
	int initialized;
	int magic;
};

struct dma_buf;
struct dma_buf_attachment;

struct dma_buf_ops {
	int (*attach)(struct dma_buf *, struct dma_buf_attachment *);
	void (*detach)(struct dma_buf *, struct dma_buf_attachment *);
	struct sg_table *(*map_dma_buf)(struct dma_buf_attachment *,
					enum dma_data_direction);
	void (*unmap_dma_buf)(struct dma_buf_attachment *,
			      struct sg_table *,
			      enum dma_data_direction);
	void (*release)(struct dma_buf *);
	int (*begin_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*end_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*mmap)(struct dma_buf *, struct vm_area_struct *vma);
};

struct dma_buf {
	size_t                    size;
	const struct dma_buf_ops *ops;
	const char               *exp_name;
	void                     *owner;
	void                     *priv;
	struct dma_resv          *resv;
	int                       refcount;
	int                       export_flags;
	int                       attach_count;
};

struct dma_buf_attachment {
	struct dma_buf *dmabuf;
	struct device  *dev;
	void           *priv;
	bool            mapped;
};

struct dma_buf_export_info {
	const char               *exp_name;
	void                     *owner;
	const struct dma_buf_ops *ops;
	size_t                    size;
	int                       flags;
	struct dma_resv          *resv;
	void                     *priv;
};

#ifndef KBUILD_MODNAME
#define KBUILD_MODNAME "litenpu_npu"
#endif

#define DEFINE_DMA_BUF_EXPORT_INFO(name) \
	struct dma_buf_export_info name = { .exp_name = KBUILD_MODNAME, \
					    .owner = THIS_MODULE }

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

/* dma-buf & dma-resv APIs */
extern void dma_resv_init(struct dma_resv *obj);
extern void dma_resv_fini(struct dma_resv *obj);
extern struct dma_buf *dma_buf_export(const struct dma_buf_export_info *exp_info);
extern int dma_buf_fd(struct dma_buf *dmabuf, int flags);
extern struct dma_buf *dma_buf_get(int fd);
extern void dma_buf_put(struct dma_buf *dmabuf);
extern struct dma_buf_attachment *dma_buf_attach(struct dma_buf *dmabuf,
						 struct device *dev);
extern void dma_buf_detach(struct dma_buf *dmabuf,
			   struct dma_buf_attachment *attach);
extern struct sg_table *dma_buf_map_attachment(struct dma_buf_attachment *attach,
					       enum dma_data_direction dir);
extern void dma_buf_unmap_attachment(struct dma_buf_attachment *attach,
				     struct sg_table *sgt,
				     enum dma_data_direction dir);

#endif /* _D2B_4AB_DMABUF_SHIM_EXT_H */
'''


def _build_dmabuf_kshim() -> str:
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
    return text + "\n" + _EXTRA_DMABUF_SHIM_H + "\n"


def _write_shim_tree(shim_dir: Path, kshim_text: str) -> None:
    (shim_dir / "linux").mkdir(parents=True, exist_ok=True)
    (shim_dir / "kshim.h").write_text(kshim_text, encoding="utf-8")
    for name in SHIM_HEADERS + [
        "of_reserved_mem",
        "of_address",
        "of_irq",
        "smp",
        "xarray",
        "vmalloc",
        "delay",
        "dma-buf",
        "dma-resv",
        "fcntl",
    ]:
        (shim_dir / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")


PLATFORM_DMABUF_HARNESS_C = r'''
/* Real kernel core + platform + scheduler dma-buf export/import/queue ASAN+UBSAN harness. */
#define _DEFAULT_SOURCE
#define CONFIG_OF 1
#define LITENPU_FREESTANDING 1
#define LITENPU_DEFAULT_MAX_DEVICES 4
#define LITENPU_DEFAULT_BO_SLOTS 8
#define LITENPU_DEFAULT_JOB_SLOTS 8
#define LITENPU_DEFERRED_QUEUE_CAP 4
#define LITENPU_DEFERRED_DESC_CAP 0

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
static struct device g_fake_chrdev = { .name = "npu0" };
static struct resource g_fake_res = { .dummy = 1 };

/* ---- Teardown / Event Sequence Trace -------------------------------------------------------- */

enum trace_ev {
	EV_NONE = 0,
	EV_EXPORT,
	EV_FD,
	EV_GET,
	EV_ATTACH,
	EV_MAP,
	EV_UNMAP,
	EV_DETACH,
	EV_PUT,
	EV_RELEASE,
	EV_RESV_INIT,
	EV_RESV_FINI,
	EV_CMA_FREE,
};

#define TRACE_CAP 256
static enum trace_ev g_trace[TRACE_CAP];
static int g_trace_len;

static void trace_reset(void)
{
	g_trace_len = 0;
}

static void trace_push(enum trace_ev ev)
{
	if (g_trace_len < TRACE_CAP)
		g_trace[g_trace_len++] = ev;
}

static int trace_find_after(enum trace_ev ev, int start)
{
	int i;

	for (i = start; i < g_trace_len; ++i) {
		if (g_trace[i] == ev)
			return i;
	}
	return -1;
}

/* ---- Mock DMA / CMA / Physical Memory Registry ---------------------------------------------- */

#define SIM_DMA_PHYS_OFF 0x40000000ULL
#define SIM_CMA_BASE     0x44000000ULL

struct cma_alloc_rec {
	void  *kvaddr;
	u64    phys_addr;
	u64    dev_addr;
	size_t size;
	bool   used;
};

#define MAX_CMA_RECS 32
static struct cma_alloc_rec g_cma_recs[MAX_CMA_RECS];
static u64 g_cma_bump_off;

static int g_dma_live;
static int g_sg_live;
static int g_dma_map_sg_live;
static int g_dma_mmap_attrs_calls;
static int g_remap_pfn_calls;
static int g_sync_single_dev_calls;
static int g_sync_single_cpu_calls;
static int g_rmem_init_calls;
static int g_rmem_release_calls;
static int g_memremap_calls;
static int g_memunmap_calls;

static bool g_fail_next_copy_to_user;
static struct reserved_mem g_mock_rmem;
static u8 *g_carveout_backing;
static size_t g_carveout_size;

/* ---- Mock dma_buf / dma_resv / FD Table ----------------------------------------------------- */

#define MAX_DMABUF_FDS 64
static struct dma_buf *g_fd_table[MAX_DMABUF_FDS];
static int g_fd_flags[MAX_DMABUF_FDS];

static int g_resv_live;
static int g_dmabuf_live;
static int g_attach_live;
static int g_map_live;
static int g_dmabuf_export_calls;
static int g_dmabuf_fd_calls;
static int g_dmabuf_get_calls;
static int g_last_export_flags;
static int g_last_fd_flags;

static int g_inject_export_err;
static int g_inject_fd_err;
static int g_inject_attach_err;
static int g_inject_map_err;

static void *phys_to_backing_ptr(u64 dev_addr, u64 len)
{
	int i;

	for (i = 0; i < MAX_CMA_RECS; ++i) {
		if (!g_cma_recs[i].used)
			continue;
		if (dev_addr >= g_cma_recs[i].dev_addr &&
		    (dev_addr - g_cma_recs[i].dev_addr) + len <= g_cma_recs[i].size) {
			return (u8 *)g_cma_recs[i].kvaddr +
			       (size_t)(dev_addr - g_cma_recs[i].dev_addr);
		}
	}
	return NULL;
}

unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n)
{
	if (g_fail_next_copy_to_user) {
		g_fail_next_copy_to_user = false;
		return n;
	}
	memcpy(to, from, n);
	return 0;
}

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

int dma_map_sgtable(struct device *d, struct sg_table *s,
		    enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)dir; (void)a;
	if (!s || !s->sgl || s->orig_nents == 0u)
		return -EINVAL;
	s->nents = s->orig_nents;
	g_dma_map_sg_live++;
	return 0;
}

void dma_unmap_sgtable(struct device *d, struct sg_table *s,
		       enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)s; (void)dir; (void)a;
	g_dma_map_sg_live--;
}

void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int n,
			    enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int n,
			 enum dma_data_direction dir)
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
	return 0;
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
	int i;
	void *p;
	u64 phys;
	u64 dev_addr;

	(void)dev; (void)flag; (void)attrs;
	for (i = 0; i < MAX_CMA_RECS; ++i) {
		if (!g_cma_recs[i].used)
			break;
	}
	if (i >= MAX_CMA_RECS)
		return NULL;
	p = calloc(1, size ? size : 1);
	if (!p)
		return NULL;
	phys = SIM_CMA_BASE + g_cma_bump_off;
	dev_addr = phys - SIM_DMA_PHYS_OFF;
	g_cma_bump_off += PAGE_ALIGN((u64)size);
	g_cma_recs[i].kvaddr    = p;
	g_cma_recs[i].phys_addr = phys;
	g_cma_recs[i].dev_addr  = dev_addr;
	g_cma_recs[i].size      = size;
	g_cma_recs[i].used      = true;
	*dma_handle = (dma_addr_t)dev_addr;
	g_dma_live++;
	return p;
}

void dma_free_attrs(struct device *dev, size_t size,
		    void *cpu_addr, dma_addr_t dma_handle,
		    unsigned long attrs)
{
	int i;

	(void)dev; (void)size; (void)dma_handle; (void)attrs;
	for (i = 0; i < MAX_CMA_RECS; ++i) {
		if (g_cma_recs[i].used && g_cma_recs[i].kvaddr == cpu_addr) {
			g_cma_recs[i].used = false;
			break;
		}
	}
	free(cpu_addr);
	g_dma_live--;
	trace_push(EV_CMA_FREE);
}

int dma_mmap_attrs(struct device *dev, struct vm_area_struct *vma,
		   void *cpu_addr, dma_addr_t dma_addr,
		   size_t size, unsigned long attrs)
{
	(void)dev; (void)vma; (void)cpu_addr; (void)dma_addr; (void)size; (void)attrs;
	g_dma_mmap_attrs_calls++;
	return 0;
}

int dma_get_sgtable_attrs(struct device *dev, struct sg_table *sgt,
			  void *cpu_addr, dma_addr_t dma_addr,
			  size_t size, unsigned long attrs)
{
	u64 base_phys = (u64)dma_addr + SIM_DMA_PHYS_OFF;

	(void)dev; (void)cpu_addr; (void)attrs;
	memset(sgt, 0, sizeof(*sgt));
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

void *dma_alloc_coherent(struct device *dev, size_t size,
			 dma_addr_t *dma_handle, gfp_t flag)
{
	return dma_alloc_attrs(dev, size, dma_handle, flag, 0UL);
}

void dma_free_coherent(struct device *dev, size_t size,
		       void *cpu_addr, dma_addr_t dma_handle)
{
	dma_free_attrs(dev, size, cpu_addr, dma_handle, 0UL);
}

int dma_mmap_coherent(struct device *dev, struct vm_area_struct *vma,
		      void *cpu_addr, dma_addr_t dma_addr, size_t size)
{
	return dma_mmap_attrs(dev, vma, cpu_addr, dma_addr, size, 0UL);
}

void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
				size_t size, enum dma_data_direction dir)
{ (void)dev; (void)addr; (void)size; (void)dir; g_sync_single_dev_calls++; }

void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
			     size_t size, enum dma_data_direction dir)
{ (void)dev; (void)addr; (void)size; (void)dir; g_sync_single_cpu_calls++; }

int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
		    unsigned long pfn, unsigned long size, unsigned long prot)
{ (void)vma; (void)addr; (void)pfn; (void)size; (void)prot; g_remap_pfn_calls++; return 0; }

/* ---- dma_resv & dma_buf In-Memory Implementation -------------------------------------------- */

void dma_resv_init(struct dma_resv *obj)
{
	if (!obj)
		return;
	obj->initialized = 1;
	obj->magic       = 0x52455356;
	g_resv_live++;
	trace_push(EV_RESV_INIT);
}

void dma_resv_fini(struct dma_resv *obj)
{
	if (!obj)
		return;
	CHECK("dma_resv_fini_was_initialized",
	      obj->initialized == 1 && obj->magic == 0x52455356);
	obj->initialized = 0;
	obj->magic       = 0;
	g_resv_live--;
	trace_push(EV_RESV_FINI);
}

struct dma_buf *dma_buf_export(const struct dma_buf_export_info *exp_info)
{
	struct dma_buf *dmabuf;

	g_dmabuf_export_calls++;
	trace_push(EV_EXPORT);
	if (g_inject_export_err != 0) {
		int err = g_inject_export_err;

		g_inject_export_err = 0;
		return ERR_PTR(err);
	}
	if (!exp_info || !exp_info->ops || !exp_info->ops->map_dma_buf ||
	    !exp_info->ops->unmap_dma_buf || !exp_info->ops->release)
		return ERR_PTR(-EINVAL);

	dmabuf = calloc(1, sizeof(*dmabuf));
	if (!dmabuf)
		return ERR_PTR(-ENOMEM);
	dmabuf->size         = exp_info->size;
	dmabuf->ops          = exp_info->ops;
	dmabuf->exp_name     = exp_info->exp_name;
	dmabuf->owner        = exp_info->owner;
	dmabuf->priv         = exp_info->priv;
	dmabuf->resv         = exp_info->resv;
	dmabuf->export_flags = exp_info->flags;
	dmabuf->refcount     = 1;
	g_last_export_flags  = exp_info->flags;
	g_dmabuf_live++;
	return dmabuf;
}

int dma_buf_fd(struct dma_buf *dmabuf, int flags)
{
	int fd;

	g_dmabuf_fd_calls++;
	trace_push(EV_FD);
	g_last_fd_flags = flags;
	if (g_inject_fd_err != 0) {
		int err = g_inject_fd_err;

		g_inject_fd_err = 0;
		return err;
	}
	for (fd = 3; fd < MAX_DMABUF_FDS; ++fd) {
		if (!g_fd_table[fd]) {
			g_fd_table[fd] = dmabuf;
			g_fd_flags[fd] = flags;
			return fd;
		}
	}
	return -EMFILE;
}

static void close_mock_dmabuf_fd(int fd)
{
	if (fd >= 0 && fd < MAX_DMABUF_FDS && g_fd_table[fd]) {
		struct dma_buf *dmabuf = g_fd_table[fd];

		g_fd_table[fd] = NULL;
		g_fd_flags[fd] = 0;
		dma_buf_put(dmabuf);
	}
}

struct dma_buf *dma_buf_get(int fd)
{
	struct dma_buf *dmabuf;

	g_dmabuf_get_calls++;
	trace_push(EV_GET);
	if (fd < 0 || fd >= MAX_DMABUF_FDS || !g_fd_table[fd])
		return ERR_PTR(-EBADF);
	dmabuf = g_fd_table[fd];
	dmabuf->refcount++;
	return dmabuf;
}

void dma_buf_put(struct dma_buf *dmabuf)
{
	if (!dmabuf)
		return;
	trace_push(EV_PUT);
	dmabuf->refcount--;
	if (dmabuf->refcount == 0) {
		CHECK("dmabuf_zero_attachments_on_release", dmabuf->attach_count == 0);
		trace_push(EV_RELEASE);
		if (dmabuf->ops && dmabuf->ops->release)
			dmabuf->ops->release(dmabuf);
		free(dmabuf);
		g_dmabuf_live--;
	}
}

struct dma_buf_attachment *dma_buf_attach(struct dma_buf *dmabuf,
					  struct device *dev)
{
	struct dma_buf_attachment *attach;
	int rc;

	trace_push(EV_ATTACH);
	if (g_inject_attach_err != 0) {
		int err = g_inject_attach_err;

		g_inject_attach_err = 0;
		return ERR_PTR(err);
	}
	if (!dmabuf || !dev)
		return ERR_PTR(-EINVAL);

	attach = calloc(1, sizeof(*attach));
	if (!attach)
		return ERR_PTR(-ENOMEM);
	attach->dmabuf = dmabuf;
	attach->dev    = dev;
	if (dmabuf->ops && dmabuf->ops->attach) {
		rc = dmabuf->ops->attach(dmabuf, attach);
		if (rc != 0) {
			free(attach);
			return ERR_PTR(rc);
		}
	}
	dmabuf->attach_count++;
	g_attach_live++;
	return attach;
}

void dma_buf_detach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach)
{
	if (!dmabuf || !attach)
		return;
	trace_push(EV_DETACH);
	CHECK("detach_not_mapped", !attach->mapped);
	if (dmabuf->ops && dmabuf->ops->detach)
		dmabuf->ops->detach(dmabuf, attach);
	dmabuf->attach_count--;
	g_attach_live--;
	free(attach);
}

struct sg_table *dma_buf_map_attachment(struct dma_buf_attachment *attach,
					enum dma_data_direction dir)
{
	struct sg_table *sgt;

	trace_push(EV_MAP);
	if (g_inject_map_err != 0) {
		int err = g_inject_map_err;

		g_inject_map_err = 0;
		return ERR_PTR(err);
	}
	if (!attach || !attach->dmabuf || !attach->dmabuf->ops ||
	    !attach->dmabuf->ops->map_dma_buf)
		return ERR_PTR(-EINVAL);
	sgt = attach->dmabuf->ops->map_dma_buf(attach, dir);
	if (IS_ERR_OR_NULL(sgt))
		return sgt;
	attach->mapped = true;
	g_map_live++;
	return sgt;
}

void dma_buf_unmap_attachment(struct dma_buf_attachment *attach,
			      struct sg_table *sgt,
			      enum dma_data_direction dir)
{
	if (!attach || !sgt)
		return;
	trace_push(EV_UNMAP);
	if (attach->dmabuf && attach->dmabuf->ops &&
	    attach->dmabuf->ops->unmap_dma_buf)
		attach->dmabuf->ops->unmap_dma_buf(attach, sgt, dir);
	attach->mapped = false;
	g_map_live--;
}

/* ---- External Synthetic dma_buf Exporter (Contiguous & Faulty SG Injection) ----------------- */

struct ext_sg_seg {
	u64 phys;
	u32 len;
};

struct ext_dmabuf_priv {
	struct ext_sg_seg segs[4];
	unsigned int      n_segs;
	size_t            size;
	struct dma_resv   resv;
};

static struct sg_table *ext_map_dma_buf(struct dma_buf_attachment *attach,
					enum dma_data_direction dir)
{
	struct ext_dmabuf_priv *ep = attach->dmabuf->priv;
	struct sg_table *sgt;
	unsigned int i;

	(void)dir;
	sgt = calloc(1, sizeof(*sgt));
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	sgt->sgl = calloc(ep->n_segs ? ep->n_segs : 1u, sizeof(struct scatterlist));
	if (!sgt->sgl) {
		free(sgt);
		return ERR_PTR(-ENOMEM);
	}
	sgt->orig_nents = ep->n_segs;
	sgt->nents      = ep->n_segs;
	for (i = 0u; i < ep->n_segs; ++i) {
		sgt->sgl[i].dma_address = (dma_addr_t)ep->segs[i].phys;
		sgt->sgl[i].length      = ep->segs[i].len;
		sgt->sgl[i].end         = (i + 1u == ep->n_segs) ? 1 : 0;
	}
	g_sg_live++;
	return sgt;
}

static void ext_unmap_dma_buf(struct dma_buf_attachment *attach,
			      struct sg_table *sgt,
			      enum dma_data_direction dir)
{
	(void)attach; (void)dir;
	if (!sgt)
		return;
	sg_free_table(sgt);
	free(sgt);
}

static void ext_release(struct dma_buf *dmabuf)
{
	struct ext_dmabuf_priv *ep = dmabuf->priv;

	if (!ep)
		return;
	dma_resv_fini(&ep->resv);
	free(ep);
}

static const struct dma_buf_ops g_ext_dmabuf_ops = {
	.map_dma_buf   = ext_map_dma_buf,
	.unmap_dma_buf = ext_unmap_dma_buf,
	.release       = ext_release,
};

static int make_ext_dmabuf_fd(size_t size, const struct ext_sg_seg *segs,
			      unsigned int n_segs)
{
	struct ext_dmabuf_priv *ep;
	struct dma_buf *dmabuf;
	DEFINE_DMA_BUF_EXPORT_INFO(info);
	unsigned int i;
	int fd;

	ep = calloc(1, sizeof(*ep));
	ep->size   = size;
	ep->n_segs = n_segs;
	for (i = 0u; i < n_segs && i < 4u; ++i)
		ep->segs[i] = segs[i];
	dma_resv_init(&ep->resv);
	info.ops   = &g_ext_dmabuf_ops;
	info.size  = size;
	info.flags = O_CLOEXEC | O_RDWR;
	info.resv  = &ep->resv;
	info.priv  = ep;
	dmabuf = dma_buf_export(&info);
	fd = dma_buf_fd(dmabuf, O_CLOEXEC | O_RDWR);
	return fd;
}

/* ---- Mock NPU Hardware CSR & 0-ULP Descriptor Execution Simulator --------------------------- */

static u32 g_csr_regs[256];
static bool g_hw_defer_completion;
static u32 g_hw_deferred_wptr;
static u64 g_hw_base_regs[8];
static u32 g_hw_tiles_executed;

static void init_mock_npu_csrs(void)
{
	memset(g_csr_regs, 0, sizeof(g_csr_regs));
	memset(g_hw_base_regs, 0, sizeof(g_hw_base_regs));
	g_hw_defer_completion = false;
	g_hw_deferred_wptr    = 0u;
	g_hw_tiles_executed   = 0u;

	g_csr_regs[LITENPU_REG_CAPS0 / 4] =
		((u32)LITENPU_HW_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
		(16u << LITENPU_CAPS0_SIMD_K_SHIFT) |
		(8u << LITENPU_CAPS0_LANES_N_SHIFT) |
		(16u << LITENPU_CAPS0_DMA_BYTES_SHIFT);
	g_csr_regs[LITENPU_REG_CAPS1 / 4] =
		(16u << LITENPU_CAPS1_TILE_M_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_N_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_K_SHIFT) |
		(1u << LITENPU_CAPS1_NUM_ENGINES_SHIFT);
	g_csr_regs[LITENPU_REG_DTYPE_MASK / 4] = 0x1u;
	g_csr_regs[LITENPU_REG_FEATURE_MASK / 4] =
		LITENPU_FEAT_CORE_BASE | LITENPU_FEAT_POINTWISE;
	g_csr_regs[LITENPU_REG_TOPOLOGY_INFO / 4] =
		(32u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
		(16u << LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) |
		(12u << LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT);
	g_csr_regs[LITENPU_REG_CMDQ_STATUS / 4] =
		LITENPU_CMDQ_STATUS_IDLE |
		(16u << LITENPU_CMDQ_STATUS_DEPTH_SHIFT);
	g_csr_regs[LITENPU_REG_STATUS / 4] = LITENPU_STATUS_DONE;
}

static void hw_execute_ring_entries(u32 new_wptr)
{
	u32 rptr = g_csr_regs[LITENPU_REG_CMDQ_RPTR / 4];
	u32 ring_order = g_csr_regs[LITENPU_REG_CMDQ_RING_ORDER / 4];
	u32 ring_size = (ring_order < 16u) ? (1u << ring_order) : 0u;
	u64 ring_base = ((u64)g_csr_regs[LITENPU_REG_CMDQ_RING_BASE_HI / 4] << 32) |
			(u64)g_csr_regs[LITENPU_REG_CMDQ_RING_BASE_LO / 4];
	u8 *ring_mem;

	if (ring_size == 0u)
		return;
	ring_mem = (u8 *)phys_to_backing_ptr(ring_base, (u64)ring_size * 64ULL);
	while (rptr != new_wptr && ring_mem) {
		litenpu_hw_tile_desc_t desc;
		u32 opcode;

		memcpy(&desc, ring_mem + (size_t)(rptr & (ring_size - 1u)) * 64u, sizeof(desc));
		opcode = lp_hwd_get_addr_space_cfg_opcode(desc.addr_space_cfg);

		if (opcode == (u32)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
			u32 sp = lp_hwd_get_addr_space_cfg_op_space_id(desc.addr_space_cfg);
			u64 addr = ((u64)desc.weight_base << 32) | (u64)desc.in_base;

			if (sp < 8u)
				g_hw_base_regs[sp] = addr;
		} else if (opcode == (u32)LP_HWD_DESC_OPCODE_TILE) {
			/* Deterministic 0-ULP vector transform: out[i] = (in[i] ^ 0x3C) + 7 */
			u32 nbytes = 128u;
			u8 *in_ptr;
			u8 *out_ptr;
			u32 k;

			in_ptr  = (u8 *)phys_to_backing_ptr(
				g_hw_base_regs[NPU_SPACE_INPUT] + (u64)desc.in_base, nbytes);
			out_ptr = (u8 *)phys_to_backing_ptr(
				g_hw_base_regs[NPU_SPACE_OUTPUT] + (u64)desc.out_base, nbytes);
			if (in_ptr && out_ptr) {
				for (k = 0u; k < nbytes; ++k)
					out_ptr[k] = (u8)((in_ptr[k] ^ 0x3Cu) + 7u);
				g_hw_tiles_executed++;
			}
		}
		if ((desc.addr_space_cfg & LITENPU_W15_IRQ_FENCE) != 0u)
			g_csr_regs[LITENPU_REG_CMDQ_COMPLETED_SEQ / 4] += 1u;
		rptr++;
	}
	g_csr_regs[LITENPU_REG_CMDQ_RPTR / 4] = rptr;
	g_csr_regs[LITENPU_REG_CMDQ_STATUS / 4] |= LITENPU_CMDQ_STATUS_IDLE;
	g_csr_regs[LITENPU_REG_IRQ_STATUS / 4]  |= LITENPU_IRQ_FENCE_DONE;
	g_csr_regs[LITENPU_REG_PERF_CYCLES / 4] += 100u;
}

static u32 mock_readl(const volatile void __iomem *addr)
{
	uintptr_t base = (uintptr_t)g_csr_regs;
	uintptr_t p    = (uintptr_t)addr;

	if (p >= base && p < base + sizeof(g_csr_regs))
		return g_csr_regs[(p - base) / 4u];
	return 0u;
}

static void mock_writel(u32 val, volatile void __iomem *addr)
{
	uintptr_t base = (uintptr_t)g_csr_regs;
	uintptr_t p    = (uintptr_t)addr;

	if (p >= base && p < base + sizeof(g_csr_regs)) {
		u32 off = (u32)(p - base);

		if (off == LITENPU_REG_IRQ_STATUS) {
			g_csr_regs[off / 4u] &= ~val;
			return;
		}
		g_csr_regs[off / 4u] = val;
		if (off == LITENPU_REG_CMDQ_CTRL && (val & LITENPU_CMDQ_CTRL_ABORT)) {
			g_csr_regs[LITENPU_REG_CMDQ_RPTR / 4u] = 0u;
			g_csr_regs[LITENPU_REG_CMDQ_WPTR / 4u] = 0u;
			g_csr_regs[LITENPU_REG_CMDQ_STATUS / 4u] |= LITENPU_CMDQ_STATUS_IDLE;
		} else if (off == LITENPU_REG_CMDQ_WPTR) {
			if (g_hw_defer_completion) {
				g_hw_deferred_wptr = val;
				g_csr_regs[LITENPU_REG_CMDQ_STATUS / 4u] &=
					~LITENPU_CMDQ_STATUS_IDLE;
			} else {
				hw_execute_ring_entries(val);
			}
		}
	}
}

#undef readl
#undef writel
#define readl(a)    mock_readl((a))
#define writel(v,a) mock_writel((v), (a))

/* ---- Mock Kernel Infrastructure Stubs ------------------------------------------------------- */

unsigned long jiffies = 100UL;
static int g_device_ref;
struct device *get_device(struct device *d) { g_device_ref++; return d; }
void put_device(struct device *d) { (void)d; g_device_ref--; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int dev_err_k(struct device *d, const char *f, ...)
{
	va_list ap;

	(void)d;
	va_start(ap, f);
	vfprintf(stderr, f, ap);
	va_end(ap);
	return 0;
}
int dev_warn_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct class *class_create(const char *n) { (void)n; return (struct class *)0x10; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return &g_fake_chrdev; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
struct cdev *cdev_alloc(void) { return calloc(1, sizeof(struct cdev)); }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { free(c); }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n)
{ (void)f; (void)c; (void)n; *d = 0; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p, void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }

void *platform_get_drvdata(const struct platform_device *p) { return p ? p->dev.drvdata : NULL; }
void platform_set_drvdata(struct platform_device *p, void *d) { if (p) p->dev.drvdata = d; }
struct resource *platform_get_resource(struct platform_device *p, unsigned int t, unsigned int n)
{ (void)p; (void)t; return (n == 0u) ? &g_fake_res : NULL; }
int platform_get_irq_optional(struct platform_device *p, unsigned int n)
{ (void)p; (void)n; return -ENXIO; }
void __iomem *devm_ioremap_resource(struct device *d, struct resource *r)
{ (void)d; (void)r; return (void __iomem *)g_csr_regs; }
int dma_set_mask_and_coherent(struct device *d, u64 m) { (void)d; (void)m; return 0; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *id)
{ (void)irq; (void)h; (void)f; (void)n; (void)id; return 0; }
void free_irq(unsigned int irq, void *id) { (void)irq; (void)id; }
int platform_driver_register(struct platform_driver *d) { (void)d; return 0; }
void platform_driver_unregister(struct platform_driver *d) { (void)d; }

int of_property_read_u64(const struct device_node *np, const char *name, u64 *out)
{
	if (np && name && strcmp(name, "litex,dma-phys-offset") == 0 && np->has_dma_phys_offset) {
		*out = np->dma_phys_offset;
		return 0;
	}
	return -EINVAL;
}
struct device_node *of_get_parent(const struct device_node *np)
{ return np ? np->parent : NULL; }
const void *of_get_property(const struct device_node *np, const char *name, int *len)
{
	if (np && name && strcmp(name, "dma-ranges") == 0 && np->has_dma_ranges) {
		if (len)
			*len = (int)sizeof(np->dma_ranges_be);
		return np->dma_ranges_be;
	}
	return NULL;
}
int of_n_addr_cells(struct device_node *np) { (void)np; return 1; }
int of_n_size_cells(struct device_node *np) { (void)np; return 1; }
void of_node_put(struct device_node *np) { (void)np; }
bool of_dma_is_coherent(struct device_node *np) { return np ? np->has_dma_coherent : false; }
struct device_node *of_parse_phandle(const struct device_node *np, const char *n, int idx)
{ (void)n; return (np && idx == 0) ? np->rmem : NULL; }
int of_device_is_compatible(const struct device_node *np, const char *c)
{ return (np && np->compat && c && strcmp(np->compat, c) == 0) ? 1 : 0; }
struct reserved_mem *of_reserved_mem_lookup(struct device_node *np)
{ (void)np; return &g_mock_rmem; }
void *memremap(resource_size_t off, size_t sz, unsigned long f)
{
	(void)off; (void)f;
	g_memremap_calls++;
	g_carveout_size = sz;
	g_carveout_backing = calloc(1, sz);
	return g_carveout_backing;
}
void memunmap(void *a)
{
	g_memunmap_calls++;
	free(a);
	if (a == g_carveout_backing)
		g_carveout_backing = NULL;
}

/* Include freestanding shared runtime + real kernel core + platform driver */
#include "litenpu_pool_impl.h"
#include "litenpu_bo.c"
#include "litenpu_reloc_binding.c"
#include "litenpu_scheduler.c"
#include "litenpu_scheduler_wait.c"

#include "core/npu_mem.c"
#include "core/npu_ops.c"
#include "core/npu_graph.c"
#include "core/npu_telemetry.c"
#include "core/npu_queue.c"
#include "core/npu_main.c"
#include "bus/npu_platform.c"

static struct npu_file *open_mock_file(struct npu_dev *nd, u32 tgid)
{
	struct npu_file *nf = kzalloc(sizeof(*nf), GFP_KERNEL);

	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	nf->tgid = tgid;
	nf->pid  = tgid;
	mutex_lock(&nd->obj_lock);
	list_add_tail(&nf->file_node, &nd->file_list);
	mutex_unlock(&nd->obj_lock);
	return nf;
}

static void close_mock_file(struct npu_file *nf)
{
	struct file filp;

	memset(&filp, 0, sizeof(filp));
	filp.private_data = nf;
	npu_release(NULL, &filp);
}

static struct npu_dev *probe_cma_dev(struct platform_device *pdev,
				     struct device_node *soc_np,
				     struct device_node *npu_np,
				     struct device_node *rmem_np)
{
	memset(pdev, 0, sizeof(*pdev));
	memset(soc_np, 0, sizeof(*soc_np));
	memset(npu_np, 0, sizeof(*npu_np));
	memset(rmem_np, 0, sizeof(*rmem_np));

	soc_np->name = "soc";
	soc_np->has_dma_ranges = true;
	soc_np->dma_ranges_be[0] = 0u;
	soc_np->dma_ranges_be[1] = 0x00000040u; /* be32(0x40000000) */
	soc_np->dma_ranges_be[2] = 0x00000010u;

	rmem_np->name         = "npu_cma";
	rmem_np->compat       = "shared-dma-pool";
	rmem_np->has_reusable = true;
	rmem_np->has_nomap    = false;

	npu_np->name                = "npu";
	npu_np->compat              = "litex,npu";
	npu_np->parent              = soc_np;
	npu_np->rmem                = rmem_np;
	npu_np->has_dma_phys_offset = true;
	npu_np->dma_phys_offset     = SIM_DMA_PHYS_OFF;

	g_mock_rmem.base = SIM_CMA_BASE;
	g_mock_rmem.size = 16ULL * 1024ULL * 1024ULL;

	pdev->dev.name    = "npu-cma";
	pdev->dev.of_node = npu_np;

	init_mock_npu_csrs();
	{
		int prc = npu_plat_probe(pdev);
		if (prc != 0) {
			fprintf(stderr, "probe_cma_dev failed rc=%d\n", prc);
			return NULL;
		}
	}
	return platform_get_drvdata(pdev);
}

static void build_simple_io_graph(struct npu_file *nf, u32 *graph_handle_out)
{
	litenpu_hw_tile_desc_t descs[3];
	struct npu_graph_reloc_v2 relocs[2];
	struct npu_ioc_graph_create_v2 gc;
	int rc;

	memset(descs, 0, sizeof(descs));
	memset(relocs, 0, sizeof(relocs));
	memset(&gc, 0, sizeof(gc));

	/* desc 0: OP_SET_BASE(INPUT) address-free */
	litenpu_hw_desc_make_set_base(&descs[0], NPU_SPACE_INPUT, 0ULL, false);
	/* desc 1: OP_SET_BASE(OUTPUT) address-free */
	litenpu_hw_desc_make_set_base(&descs[1], NPU_SPACE_OUTPUT, 0ULL, false);
	/* desc 2: DMA_2D_OP COPY_2D reading INPUT[0..128) and writing OUTPUT[0..128) */
	litenpu_hw_desc_zero(&descs[2]);
	descs[2].flags = litenpu_pack_flags_word(
		false, false, false, (u8)LITENPU_HW_OP_DMA_2D_OP,
		0u, 0u, 1u, 0u, false, false, false, false);
	descs[2].in_base        = 0u;
	descs[2].out_base       = 0u;
	descs[2].in_row_stride  = 64u;
	descs[2].out_row_stride = 64u;
	descs[2].k_len          = 64u;
	descs[2].spatial_cfg    = 2u;
	descs[2].window_cfg     = litenpu_pack_window_cfg_word(
		0u, 0u, 1u, 1u, 1u, 1u, (u8)LITENPU_DMA_OP_COPY_2D);
	descs[2].addr_space_cfg = litenpu_pack_addr_space_cfg(
		NPU_SPACE_INPUT, 0u, 0u, NPU_SPACE_OUTPUT, 0u, 0u,
		0u, 0u, (u8)LITENPU_DESC_OP_TILE);

	relocs[0].template_index = 0u;
	relocs[0].field_offset   = LP_HWD_FIELD_IN_BASE_OFFSET;
	relocs[0].offset         = 0ULL;
	relocs[0].width          = NPU_GRAPH_RELOC_WIDTH_64;
	relocs[0].kind           = NPU_GRAPH_RELOC_KIND_ABS_BASE;
	relocs[0].space_id       = NPU_SPACE_INPUT;

	relocs[1].template_index = 1u;
	relocs[1].field_offset   = LP_HWD_FIELD_IN_BASE_OFFSET;
	relocs[1].offset         = 0ULL;
	relocs[1].width          = NPU_GRAPH_RELOC_WIDTH_64;
	relocs[1].kind           = NPU_GRAPH_RELOC_KIND_ABS_BASE;
	relocs[1].space_id       = NPU_SPACE_OUTPUT;

	gc.abi_version       = NPU_UAPI_ABI_VERSION;
	gc.struct_size       = (u32)sizeof(gc);
	gc.descs_ptr         = (u64)(uintptr_t)descs;
	gc.relocs_ptr        = (u64)(uintptr_t)relocs;
	gc.num_descs         = 3u;
	gc.num_relocs        = 2u;
	gc.required_features = LITENPU_FEAT_CORE_BASE;

	rc = (int)npu_ioctl_dispatch(nf, NPU_IOC_GRAPH_CREATE_V2, (unsigned long)&gc);
	CHECK("graph_create_v2_ok", rc == 0 && gc.graph_handle != 0u);
	*graph_handle_out = gc.graph_handle;
}

int main(void)
{
	struct platform_device pdev;
	struct device_node soc_np, npu_np, rmem_np;
	struct npu_dev *nd;
	struct npu_file *nf_a, *nf_b;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_destroy bd;
	struct npu_ioc_bo_dmabuf db;
	struct npu_ioc_bo_query q;
	struct npu_ioc_bo_map mp;
	struct npu_ioc_bo_rw rw;
	struct npu_bo *bo1, *bo2;
	struct file fake_filp;
	struct vm_area_struct vma;
	u8 tmp_buf[64];
	int rc;
	int exp_fd;
	int dma_baseline;

	current->mm = &g_mm;
	current->tgid = 2001;
	current->pid  = 2001;

	/* =========================================================================
	 * 1. CMA Export -> Cross-FD Import Round-Trip, Metadata & Kref Retention
	 * ========================================================================= */
	nd = probe_cma_dev(&pdev, &soc_np, &npu_np, &rmem_np);
	CHECK("cma_probe_ok",
	      nd != NULL && nd->mem_backend.kind == NPU_MEM_KIND_CMA &&
	      npu_dev_can_dmabuf_export(nd, NULL) && npu_dev_can_dmabuf_import(nd));
	if (!nd)
		return 1;
	dma_baseline = g_dma_live; /* CommandRing kmem buffer */

	nf_a = open_mock_file(nd, 2001u);
	nf_b = open_mock_file(nd, 2002u);

	memset(&bc, 0, sizeof(bc));
	bc.size = 8192ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
	rc = (int)npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc);
	CHECK("cma_bo_create_ok", rc == 0 && bc.handle != 0u);
	bo1 = idr_find(&nd->bo_idr, bc.handle);
	CHECK("cma_bo1_valid", bo1 != NULL && bo1->refcount.refcount == 1 && bo1->contiguous_verified);
	memset(bo1->kvaddr, 0x5A, 8192);

	/* Strict validation on EXPORT_DMABUF & IMPORT_DMABUF */
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle; db.flags = 1u;
	CHECK("export_bad_flags_einval",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.flags = 0u; db.reserved = 1u;
	CHECK("export_bad_reserved_einval",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.reserved = 0u; db.handle = 0u;
	CHECK("export_zero_handle_einval",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.handle = 9999u;
	CHECK("export_missing_handle_enoent",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -ENOENT);
	db.handle = bc.handle;
	CHECK("export_foreign_handle_eperm",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EPERM);

	memset(&db, 0, sizeof(db));
	db.dmabuf_fd = -1;
	CHECK("import_neg_fd_einval",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.dmabuf_fd = 3; db.flags = 1u;
	CHECK("import_bad_flags_einval",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.flags = 0u; db.reserved = 7u;
	CHECK("import_bad_reserved_einval",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EINVAL);
	db.reserved = 0u; db.dmabuf_fd = 42;
	CHECK("import_bad_fd_ebadf",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EBADF);

	/* Unverified CMA BO cannot be exported */
	bo1->contiguous_verified = false;
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	CHECK("export_unverified_cma_eopnotsupp",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EOPNOTSUPP);
	bo1->contiguous_verified = true;

	/* Export failure rollback: dma_buf_export fails -> zero kref / resv leak */
	trace_reset();
	g_inject_export_err = -ENOMEM;
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	rc = (int)npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db);
	CHECK("export_fail_dma_buf_export_rollback",
	      rc == -ENOMEM && bo1->refcount.refcount == 1 &&
	      g_resv_live == 0 && g_dmabuf_live == 0);

	/* Export failure rollback: dma_buf_fd fails -> dma_buf_put -> release -> zero leak */
	trace_reset();
	g_inject_fd_err = -EMFILE;
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	rc = (int)npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db);
	CHECK("export_fail_dma_buf_fd_rollback",
	      rc == -EMFILE && bo1->refcount.refcount == 1 &&
	      g_resv_live == 0 && g_dmabuf_live == 0);

	/* Successful CMA export */
	trace_reset();
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	rc = (int)npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db);
	exp_fd = db.dmabuf_fd;
	CHECK("cma_export_dmabuf_ok",
	      rc == 0 && exp_fd >= 3 &&
	      g_last_export_flags == (O_CLOEXEC | O_RDWR) &&
	      (g_last_fd_flags & O_CLOEXEC) != 0 &&
	      (g_last_fd_flags & O_RDWR) != 0 &&
	      bo1->refcount.refcount == 2 &&
	      g_resv_live == 1 && g_dmabuf_live == 1 &&
	      g_fd_table[exp_fd] != NULL &&
	      g_fd_table[exp_fd]->resv != NULL &&
	      g_fd_table[exp_fd]->resv->initialized == 1 &&
	      g_fd_table[exp_fd]->size == 8192u);

	/* Exported dma_buf ops->mmap & cpu_access checks */
	memset(&vma, 0, sizeof(vma));
	vma.vm_start = 0x30000000UL;
	vma.vm_end   = 0x30000000UL + 8192UL;
	vma.vm_pgoff = 0UL;
	g_dma_mmap_attrs_calls = 0;
	CHECK("exported_dmabuf_mmap_ok",
	      g_fd_table[exp_fd]->ops->mmap(g_fd_table[exp_fd], &vma) == 0 &&
	      g_dma_mmap_attrs_calls == 1);
	vma.vm_pgoff = 1UL;
	CHECK("exported_dmabuf_mmap_nonzero_pgoff_einval",
	      g_fd_table[exp_fd]->ops->mmap(g_fd_table[exp_fd], &vma) == -EINVAL);
	CHECK("exported_dmabuf_cpu_access_ok",
	      g_fd_table[exp_fd]->ops->begin_cpu_access(g_fd_table[exp_fd], DMA_FROM_DEVICE) == 0 &&
	      g_fd_table[exp_fd]->ops->end_cpu_access(g_fd_table[exp_fd], DMA_TO_DEVICE) == 0);

	/* Import exported CMA dmabuf into second fd (nf_b) */
	memset(&db, 0, sizeof(db));
	db.dmabuf_fd = exp_fd;
	rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
	CHECK("cma_import_dmabuf_ok",
	      rc == 0 && db.handle != 0u &&
	      g_attach_live == 1 && g_map_live == 1 && g_sg_live == 1 &&
	      g_dma_map_sg_live == 1 &&
	      nf_b->bo_count == 1ULL && nf_b->mem_bytes == 8192ULL &&
	      nf_b->imported_bo_count == 1ULL && nf_b->imported_mem_bytes == 8192ULL &&
	      atomic64_read(&nd->imported_bo_count) == 1 &&
	      atomic64_read(&nd->imported_mem_bytes) == 8192);

	bo2 = idr_find(&nd->bo_idr, db.handle);
	CHECK("imported_bo2_phys_dev_match",
	      bo2 != NULL && bo2->is_dmabuf &&
	      bo2->phys_addr == bo1->phys_addr &&
	      bo2->dev_addr == bo1->dev_addr &&
	      bo2->kvaddr == NULL &&
	      bo2->mem_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF &&
	      bo2->backing_kind == NPU_MEM_KIND_IMPORTED_DMABUF);

	/* BO_QUERY on imported dmabuf BO */
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION;
	q.struct_size = (u32)sizeof(q);
	q.bo_handle   = db.handle;
	rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_QUERY, (unsigned long)&q);
	CHECK("imported_bo_query_exact",
	      rc == 0 &&
	      q.size == 8192ULL && q.alloc_size == 8192ULL && q.align == (u64)PAGE_SIZE &&
	      q.flags == 0u && q.memory_kind == NPU_BO_MEM_KIND_IMPORTED_DMABUF &&
	      q.can_mmap == 0u && q.can_sync == 1u);

	/* Rejection matrix on imported dmabuf BO: BO_MAP, mmap(), BO_WRITE/READ, re-export */
	memset(&mp, 0, sizeof(mp));
	mp.handle = db.handle;
	CHECK("imported_bo_map_eopnotsupp",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_MAP, (unsigned long)&mp) == -EOPNOTSUPP);

	memset(&fake_filp, 0, sizeof(fake_filp));
	memset(&vma, 0, sizeof(vma));
	fake_filp.private_data = nf_b;
	vma.vm_start = 0x40000000UL;
	vma.vm_end   = 0x40002000UL;
	vma.vm_pgoff = db.handle;
	CHECK("imported_bo_mmap_eopnotsupp",
	      npu_bo_mmap(&fake_filp, &vma) == -EOPNOTSUPP);

	memset(&rw, 0, sizeof(rw));
	rw.abi_version = NPU_UAPI_ABI_VERSION;
	rw.struct_size = (u32)sizeof(rw);
	rw.bo_handle   = db.handle;
	rw.user_ptr    = (u64)(uintptr_t)tmp_buf;
	rw.size        = sizeof(tmp_buf);
	CHECK("imported_bo_rw_eopnotsupp",
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EOPNOTSUPP &&
	      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_READ, (unsigned long)&rw) == -EOPNOTSUPP);

	{
		struct npu_ioc_bo_dmabuf reexp;

		memset(&reexp, 0, sizeof(reexp));
		reexp.handle = db.handle;
		CHECK("reexport_imported_bo_eopnotsupp",
		      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_EXPORT_DMABUF,
					 (unsigned long)&reexp) == -EOPNOTSUPP);
	}

	/* Close user dmabuf_fd & destroy exporter BO while importer BO still holds ref! */
	close_mock_dmabuf_fd(exp_fd);
	memset(&bd, 0, sizeof(bd));
	bd.handle = bc.handle;
	CHECK("exporter_destroy_while_imported_ok",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0 &&
	      g_dma_live == dma_baseline + 1 && g_dmabuf_live == 1 && g_resv_live == 1);

	/* Now destroy importer BO -> strict reverse-order teardown releases EVERYTHING */
	trace_reset();
	memset(&bd, 0, sizeof(bd));
	bd.handle = db.handle;
	rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_DESTROY, (unsigned long)&bd);
	{
		int i_unmap  = trace_find_after(EV_UNMAP, 0);
		int i_detach = trace_find_after(EV_DETACH, i_unmap + 1);
		int i_put    = trace_find_after(EV_PUT, i_detach + 1);
		int i_rel    = trace_find_after(EV_RELEASE, i_put + 1);
		int i_rfini  = trace_find_after(EV_RESV_FINI, i_rel + 1);
		int i_cma    = trace_find_after(EV_CMA_FREE, i_rfini + 1);

		CHECK("destroy_imported_reverse_order_zero_leaks",
		      rc == 0 &&
		      i_unmap >= 0 && i_detach > i_unmap && i_put > i_detach &&
		      i_rel > i_put && i_rfini > i_rel && i_cma > i_rfini &&
		      g_dma_live == dma_baseline &&
		      g_sg_live == 0 && g_dma_map_sg_live == 0 &&
		      g_attach_live == 0 && g_map_live == 0 &&
		      g_dmabuf_live == 0 && g_resv_live == 0 &&
		      nf_a->bo_count == 0ULL && nf_a->mem_bytes == 0ULL &&
		      nf_b->bo_count == 0ULL && nf_b->mem_bytes == 0ULL &&
		      nf_b->imported_bo_count == 0ULL && nf_b->imported_mem_bytes == 0ULL &&
		      atomic64_read(&nd->imported_bo_count) == 0 &&
		      atomic64_read(&nd->imported_mem_bytes) == 0);
	}

	/* =========================================================================
	 * 2. Import Failure Strict Reverse-Order Unwind & SG Validation Matrix
	 * ========================================================================= */
	{
		struct ext_sg_seg segs[2];
		int fd;

		/* 2a. Multi-segment adjacent contiguous -> PASS */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = PAGE_SIZE;
		segs[1].phys = SIM_DMA_PHYS_OFF + 0x05001000ULL;
		segs[1].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 2u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_multi_seg_adjacent_ok",
		      rc == 0 && db.handle != 0u &&
		      ((struct npu_bo *)idr_find(&nd->bo_idr, db.handle))->dev_addr == 0x05000000ULL);
		bd.handle = db.handle;
		npu_ioctl_dispatch(nf_b, NPU_IOC_BO_DESTROY, (unsigned long)&bd);
		close_mock_dmabuf_fd(fd);
		CHECK("import_multi_seg_cleanup", g_dmabuf_live == 0 && g_resv_live == 0);

		/* 2b. attach failure -> PUT + quota uncharge */
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 2u);
		trace_reset();
		g_inject_attach_err = -EBUSY;
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_attach_fail_unwind",
		      rc == -EBUSY &&
		      trace_find_after(EV_PUT, 0) >= 0 &&
		      trace_find_after(EV_DETACH, 0) < 0 &&
		      g_attach_live == 0 && g_map_live == 0 &&
		      nf_b->bo_count == 0ULL && nf_b->imported_bo_count == 0ULL &&
		      atomic64_read(&nd->imported_bo_count) == 0);
		close_mock_dmabuf_fd(fd);

		/* 2c. map_attachment failure -> DETACH -> PUT + quota uncharge */
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 2u);
		trace_reset();
		g_inject_map_err = -ENOMEM;
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		{
			int i_det = trace_find_after(EV_DETACH, 0);
			int i_put = trace_find_after(EV_PUT, i_det + 1);

			CHECK("import_map_fail_reverse_unwind",
			      rc == -ENOMEM && i_det >= 0 && i_put > i_det &&
			      g_attach_live == 0 && g_map_live == 0 &&
			      nf_b->bo_count == 0ULL && atomic64_read(&nd->imported_bo_count) == 0);
		}
		close_mock_dmabuf_fd(fd);

		/* 2d. Non-contiguous SG (hole) -> -EOPNOTSUPP, UNMAP -> DETACH -> PUT */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = PAGE_SIZE;
		segs[1].phys = SIM_DMA_PHYS_OFF + 0x05003000ULL; /* hole of 2 pages */
		segs[1].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 2u);
		trace_reset();
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		{
			int i_u = trace_find_after(EV_UNMAP, 0);
			int i_d = trace_find_after(EV_DETACH, i_u + 1);
			int i_p = trace_find_after(EV_PUT, i_d + 1);

			CHECK("import_sg_hole_rejected_reverse_unwind",
			      rc == -EOPNOTSUPP && i_u >= 0 && i_d > i_u && i_p > i_d &&
			      g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0 &&
			      nf_b->bo_count == 0ULL && atomic64_read(&nd->imported_bo_count) == 0);
		}
		close_mock_dmabuf_fd(fd);

		/* 2e. SG overlap -> -EOPNOTSUPP, UNMAP -> DETACH -> PUT */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = PAGE_SIZE;
		segs[1].phys = SIM_DMA_PHYS_OFF + 0x05000800ULL; /* overlap */
		segs[1].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 2u);
		trace_reset();
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_sg_overlap_rejected",
		      rc == -EOPNOTSUPP && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2f. SG length mismatch -> -EINVAL */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 1u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_sg_len_mismatch_einval",
		      rc == -EINVAL && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2g. Misaligned base physical address -> -EINVAL */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000040ULL; /* 64B aligned but not page aligned */
		segs[0].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(PAGE_SIZE, segs, 1u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_misaligned_base_einval",
		      rc == -EINVAL && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2h. Below dma_phys_offset -> -EOPNOTSUPP */
		segs[0].phys = 0x10000000ULL; /* < SIM_DMA_PHYS_OFF (0x40000000) */
		segs[0].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(PAGE_SIZE, segs, 1u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_below_dma_phys_offset_eopnotsupp",
		      rc == -EOPNOTSUPP && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2i. Exceeds phys_addr_bits (32-bit DMA mask) -> -EOPNOTSUPP */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0xFFFFF000ULL; /* end = 0x1_0000_0FFF > 32-bit */
		segs[0].len  = 2u * PAGE_SIZE;
		fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 1u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_exceeds_32bit_mask_eopnotsupp",
		      rc == -EOPNOTSUPP && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2j. Zero-size dmabuf -> -EINVAL */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = 0u;
		fd = make_ext_dmabuf_fd(0u, segs, 1u);
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_zero_size_einval",
		      rc == -EINVAL && g_attach_live == 0 && g_map_live == 0);
		close_mock_dmabuf_fd(fd);

		/* 2k. Quota exceeded -> -ENOSPC with zero drift */
		{
			u64 saved_quota = nd->per_fd_quota_bytes;

			nd->per_fd_quota_bytes = PAGE_SIZE;
			segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
			segs[0].len  = 2u * PAGE_SIZE;
			fd = make_ext_dmabuf_fd(2u * PAGE_SIZE, segs, 1u);
			memset(&db, 0, sizeof(db));
			db.dmabuf_fd = fd;
			rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF,
						     (unsigned long)&db);
			CHECK("import_quota_exceeded_enospc",
			      rc == -ENOSPC && g_attach_live == 0 && g_map_live == 0 &&
			      nf_b->bo_count == 0ULL && nf_b->mem_bytes == 0ULL &&
			      atomic64_read(&nd->imported_bo_count) == 0);
			close_mock_dmabuf_fd(fd);
			nd->per_fd_quota_bytes = saved_quota;
		}

		/* 2l. copy_to_user failure on import -> -EFAULT + full teardown */
		segs[0].phys = SIM_DMA_PHYS_OFF + 0x05000000ULL;
		segs[0].len  = PAGE_SIZE;
		fd = make_ext_dmabuf_fd(PAGE_SIZE, segs, 1u);
		g_fail_next_copy_to_user = true;
		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = fd;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db);
		CHECK("import_copy_to_user_fail_efault_clean",
		      rc == -EFAULT && g_sg_live == 0 && g_attach_live == 0 && g_map_live == 0 &&
		      nf_b->bo_count == 0ULL && atomic64_read(&nd->imported_bo_count) == 0);
		close_mock_dmabuf_fd(fd);
	}

	/* =========================================================================
	 * 3. 0-ULP Mock/Queue Graph Submit Using Imported Contiguous dmabuf BOs
	 *    + Early BO_DESTROY While Fence Is In-Flight
	 * ========================================================================= */
	{
		u32 h_in_cma, h_out_cma, h_in_imp, h_out_imp, h_graph = 0u;
		int fd_in, fd_out;
		struct npu_bo *bo_in_cma, *bo_out_cma;
		struct npu_space_binding binds[2];
		struct npu_ioc_submit sub;
		struct npu_ioc_wait wt;
		u32 i;
		bool exact_0ulp = true;

		memset(&bc, 0, sizeof(bc));
		bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_HOST_RW; bc.space_hint = NPU_SPACE_INPUT;
		CHECK("submit_in_cma_create",
		      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);
		h_in_cma = bc.handle;
		bo_in_cma = idr_find(&nd->bo_idr, h_in_cma);

		bc.space_hint = NPU_SPACE_OUTPUT;
		CHECK("submit_out_cma_create",
		      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);
		h_out_cma = bc.handle;
		bo_out_cma = idr_find(&nd->bo_idr, h_out_cma);

		for (i = 0u; i < 128u; ++i)
			((u8 *)bo_in_cma->kvaddr)[i] = (u8)((i * 13u + 5u) & 0xFFu);
		memset(bo_out_cma->kvaddr, 0, 128u);

		/* Export both CMA BOs and import into nf_b */
		memset(&db, 0, sizeof(db)); db.handle = h_in_cma;
		CHECK("submit_export_in",
		      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == 0);
		fd_in = db.dmabuf_fd;

		memset(&db, 0, sizeof(db)); db.handle = h_out_cma;
		CHECK("submit_export_out",
		      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == 0);
		fd_out = db.dmabuf_fd;

		memset(&db, 0, sizeof(db)); db.dmabuf_fd = fd_in;
		CHECK("submit_import_in",
		      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == 0);
		h_in_imp = db.handle;

		memset(&db, 0, sizeof(db)); db.dmabuf_fd = fd_out;
		CHECK("submit_import_out",
		      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == 0);
		h_out_imp = db.handle;

		close_mock_dmabuf_fd(fd_in);
		close_mock_dmabuf_fd(fd_out);

		build_simple_io_graph(nf_b, &h_graph);

		memset(binds, 0, sizeof(binds));
		binds[0].space_id  = NPU_SPACE_INPUT;
		binds[0].bo_handle = h_in_imp;
		binds[0].offset    = 0ULL;
		binds[0].flags     = NPU_BIND_READ;
		binds[1].space_id  = NPU_SPACE_OUTPUT;
		binds[1].bo_handle = h_out_imp;
		binds[1].offset    = 0ULL;
		binds[1].flags     = NPU_BIND_WRITE;

		memset(&sub, 0, sizeof(sub));
		sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.graph_handle = h_graph;
		sub.num_bindings = 2u;
		sub.priority     = NPU_PRIO_NORMAL;
		sub.repeat       = 1u;

		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_SUBMIT, (unsigned long)&sub);
		CHECK("submit_imported_dmabuf_ok", rc == 0 && sub.fence_id != 0u);

		memset(&wt, 0, sizeof(wt));
		wt.fence_id   = sub.fence_id;
		wt.timeout_ms = 1000u;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_WAIT, (unsigned long)&wt);
		for (i = 0u; i < 128u; ++i) {
			u8 exp = (u8)((((u8 *)bo_in_cma->kvaddr)[i] ^ 0x3Cu) + 7u);
			if (((u8 *)bo_out_cma->kvaddr)[i] != exp)
				exact_0ulp = false;
		}
		CHECK("submit_imported_dmabuf_0ulp_exact",
		      rc == 0 && wt.status == 0 && g_hw_tiles_executed == 1u && exact_0ulp);

		/* Deferred submit + early BO_DESTROY while fence is in-flight! */
		memset(bo_out_cma->kvaddr, 0, 128u);
		g_hw_defer_completion = true;
		memset(&sub, 0, sizeof(sub));
		sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.graph_handle = h_graph;
		sub.num_bindings = 2u;
		sub.priority     = NPU_PRIO_NORMAL;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_SUBMIT, (unsigned long)&sub);
		CHECK("deferred_submit_ok", rc == 0 && sub.fence_id != 0u);

		/* Destroy h_in_imp while fence still owns a BO kref -> stays mapped! */
		bd.handle = h_in_imp;
		CHECK("early_destroy_while_fence_inflight_keeps_dmabuf_mapped",
		      npu_ioctl_dispatch(nf_b, NPU_IOC_BO_DESTROY, (unsigned long)&bd) == 0 &&
		      g_map_live == 2 && g_attach_live == 2);

		/* Complete hardware execution, then WAIT -> fence drops final kref -> unmaps! */
		g_hw_defer_completion = false;
		hw_execute_ring_entries(g_hw_deferred_wptr);
		memset(&wt, 0, sizeof(wt));
		wt.fence_id   = sub.fence_id;
		wt.timeout_ms = 1000u;
		rc = (int)npu_ioctl_dispatch(nf_b, NPU_IOC_WAIT, (unsigned long)&wt);
		exact_0ulp = true;
		for (i = 0u; i < 128u; ++i) {
			u8 exp = (u8)((((u8 *)bo_in_cma->kvaddr)[i] ^ 0x3Cu) + 7u);
			if (((u8 *)bo_out_cma->kvaddr)[i] != exp)
				exact_0ulp = false;
		}
		CHECK("deferred_wait_0ulp_and_tears_down_destroyed_dmabuf",
		      rc == 0 && wt.status == 0 && exact_0ulp &&
		      g_map_live == 1 && g_attach_live == 1);

		/* Close nf_b -> automatically cleans up remaining h_out_imp + graph */
		close_mock_file(nf_b);
		CHECK("file_close_cleans_remaining_imported_dmabuf",
		      g_map_live == 0 && g_attach_live == 0 && g_dmabuf_live == 0 &&
		      g_resv_live == 0 && atomic64_read(&nd->imported_bo_count) == 0);

		/* Close nf_a -> cleans up exporter CMA BOs */
		close_mock_file(nf_a);
		CHECK("exporter_close_zero_leaks",
		      g_dma_live == dma_baseline && g_sg_live == 0 && g_dma_map_sg_live == 0);
	}

	/* =========================================================================
	 * 4. Rejection Matrix: DEVICE_ONLY CMA mmap, Carveout & DMA_COHERENT Export
	 * ========================================================================= */
	nf_a = open_mock_file(nd, 2003u);
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_DEVICE_ONLY; bc.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("cma_device_only_create_ok",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	rc = (int)npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db);
	CHECK("cma_device_only_export_ok_but_dmabuf_mmap_eopnotsupp",
	      rc == 0 && db.dmabuf_fd >= 3 &&
	      g_fd_table[db.dmabuf_fd]->ops->mmap(g_fd_table[db.dmabuf_fd], &vma) == -EOPNOTSUPP);
	close_mock_dmabuf_fd(db.dmabuf_fd);
	close_mock_file(nf_a);

	npu_plat_remove(&pdev);
	CHECK("cma_remove_zero_leaks",
	      g_dma_live == 0 && g_sg_live == 0 && g_dmabuf_live == 0 &&
	      g_attach_live == 0 && g_map_live == 0 && g_resv_live == 0);

	/* 4b. Carveout backend: export rejected (-EOPNOTSUPP), contiguous import works */
	memset(&pdev, 0, sizeof(pdev));
	memset(&soc_np, 0, sizeof(soc_np));
	memset(&npu_np, 0, sizeof(npu_np));
	memset(&rmem_np, 0, sizeof(rmem_np));
	rmem_np.name = "npu_carveout"; rmem_np.compat = "litex,litenpu-dma"; rmem_np.has_nomap = true;
	npu_np.name = "npu"; npu_np.compat = "litex,npu"; npu_np.rmem = &rmem_np;
	npu_np.has_dma_phys_offset = true; npu_np.dma_phys_offset = SIM_DMA_PHYS_OFF;
	g_mock_rmem.base = SIM_CMA_BASE; g_mock_rmem.size = 1024ULL * 1024ULL;
	pdev.dev.name = "npu-carveout"; pdev.dev.of_node = &npu_np;
	init_mock_npu_csrs();
	CHECK("carveout_probe_ok", npu_plat_probe(&pdev) == 0);
	nd = platform_get_drvdata(&pdev);
	nf_a = open_mock_file(nd, 2004u);
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_HOST_RW;
	CHECK("carveout_bo_create_ok",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	CHECK("carveout_export_eopnotsupp",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EOPNOTSUPP);
	{
		struct ext_sg_seg seg = { .phys = SIM_DMA_PHYS_OFF + 0x06000000ULL, .len = PAGE_SIZE };
		int ext_fd = make_ext_dmabuf_fd(PAGE_SIZE, &seg, 1u);

		memset(&db, 0, sizeof(db));
		db.dmabuf_fd = ext_fd;
		CHECK("carveout_contiguous_import_ok",
		      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == 0 &&
		      db.handle != 0u);
		close_mock_dmabuf_fd(ext_fd);
	}
	close_mock_file(nf_a);
	npu_plat_remove(&pdev);
	CHECK("carveout_remove_zero_leaks",
	      g_sg_live == 0 && g_dmabuf_live == 0 && g_attach_live == 0 &&
	      g_map_live == 0 && g_resv_live == 0);

	/* 4c. DMA_COHERENT backend: export deterministically rejected (-EOPNOTSUPP) */
	memset(&pdev, 0, sizeof(pdev));
	memset(&npu_np, 0, sizeof(npu_np));
	npu_np.name = "npu-axi"; npu_np.compat = "litex,npu-axi"; npu_np.has_dma_coherent = true;
	pdev.dev.name = "npu-coherent"; pdev.dev.of_node = &npu_np;
	init_mock_npu_csrs();
	CHECK("dma_coherent_probe_ok", npu_plat_probe(&pdev) == 0);
	nd = platform_get_drvdata(&pdev);
	nf_a = open_mock_file(nd, 2005u);
	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_HOST_RW;
	CHECK("dma_coherent_bo_create_ok",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	CHECK("dma_coherent_export_eopnotsupp",
	      npu_ioctl_dispatch(nf_a, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EOPNOTSUPP);
	close_mock_file(nf_a);
	npu_plat_remove(&pdev);
	CHECK("dma_coherent_remove_zero_leaks",
	      g_dma_live == 0 && g_sg_live == 0 && g_dmabuf_live == 0 && g_resv_live == 0);

	printf("DMABUF_PLATFORM_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


PCIE_DMABUF_REJECT_HARNESS_C = r'''
/* Real kernel core + bus/npu_pci.c PCIe VRAM dma-buf rejection ASAN+UBSAN harness. */
#define _DEFAULT_SOURCE
#define CONFIG_PCI 1
#define LITENPU_ENABLE_PCI_BUS 1
#define LITENPU_FREESTANDING 1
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
static int g_dmabuf_get_calls;
static int g_dmabuf_export_calls;
static int g_alloc_pages_live;
static int g_sg_live;
static int g_dma_map_live;

unsigned long kshim_copy_to_user(void *to, const void *from, unsigned long n)
{ memcpy(to, from, n); return 0; }
bool kshim_access_ok(const void __user *addr, unsigned long size)
{ return addr != NULL && size > 0UL; }
void mmap_read_lock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth++; }
void mmap_read_unlock(struct mm_struct *mm) { if (mm) mm->mmap_lock_depth--; }
struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr)
{ (void)mm; (void)addr; return NULL; }
int pin_user_pages_fast(unsigned long s, int n, unsigned int f, struct page **p)
{ (void)s; (void)n; (void)f; (void)p; return -EOPNOTSUPP; }
void unpin_user_pages(struct page **p, unsigned long n) { (void)p; (void)n; }
void unpin_user_pages_dirty_lock(struct page **p, unsigned long n, bool d)
{ (void)p; (void)n; (void)d; }
phys_addr_t sg_phys(struct scatterlist *sg)
{ return sg ? (phys_addr_t)sg->dma_address : (phys_addr_t)0ULL; }
int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp_mask)
{
	unsigned int i;

	(void)offset; (void)size; (void)gfp_mask;
	sgt->sgl = calloc(n_pages, sizeof(struct scatterlist));
	if (!sgt->sgl)
		return -ENOMEM;
	sgt->orig_nents = n_pages;
	sgt->nents      = n_pages;
	for (i = 0u; i < n_pages; ++i) {
		sgt->sgl[i].dma_address = (dma_addr_t)(uintptr_t)pages[i]->data;
		sgt->sgl[i].length      = PAGE_SIZE;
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
void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)d; (void)sg; (void)n; (void)dir; }
void *kmap_local_page(struct page *p) { return p ? p->data : NULL; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
int pfn_valid(unsigned long pfn) { (void)pfn; return 0; }
struct page *pfn_to_page(unsigned long pfn) { (void)pfn; return NULL; }
bool of_property_read_bool(const struct device_node *np, const char *p) { (void)np; (void)p; return false; }
int of_reserved_mem_device_init(struct device *d) { (void)d; return -ENOSYS; }
void of_reserved_mem_device_release(struct device *d) { (void)d; }
void *dma_alloc_attrs(struct device *d, size_t s, dma_addr_t *h, gfp_t f, unsigned long a)
{ (void)d; (void)f; (void)a; *h = 0x10000000ULL; return calloc(1, s ? s : 1); }
void dma_free_attrs(struct device *d, size_t s, void *p, dma_addr_t h, unsigned long a)
{ (void)d; (void)s; (void)h; (void)a; free(p); }
int dma_mmap_attrs(struct device *d, struct vm_area_struct *v, void *p, dma_addr_t h, size_t s, unsigned long a)
{ (void)d; (void)v; (void)p; (void)h; (void)s; (void)a; return 0; }
int dma_get_sgtable_attrs(struct device *d, struct sg_table *sgt, void *p, dma_addr_t h, size_t s, unsigned long a)
{ (void)d; (void)sgt; (void)p; (void)h; (void)s; (void)a; return -EOPNOTSUPP; }
void *dma_alloc_coherent(struct device *d, size_t s, dma_addr_t *h, gfp_t f)
{ return dma_alloc_attrs(d, s, h, f, 0UL); }
void dma_free_coherent(struct device *d, size_t s, void *p, dma_addr_t h)
{ dma_free_attrs(d, s, p, h, 0UL); }
int dma_mmap_coherent(struct device *d, struct vm_area_struct *v, void *p, dma_addr_t h, size_t s)
{ return dma_mmap_attrs(d, v, p, h, s, 0UL); }
void dma_sync_single_for_device(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
void dma_sync_single_for_cpu(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p, unsigned long s, unsigned long pr)
{ (void)v; (void)a; (void)p; (void)s; (void)pr; return 0; }

void dma_resv_init(struct dma_resv *o) { if (o) o->initialized = 1; }
void dma_resv_fini(struct dma_resv *o) { if (o) o->initialized = 0; }
struct dma_buf *dma_buf_export(const struct dma_buf_export_info *e)
{ (void)e; g_dmabuf_export_calls++; return ERR_PTR(-EOPNOTSUPP); }
int dma_buf_fd(struct dma_buf *d, int f) { (void)d; (void)f; return -EOPNOTSUPP; }
struct dma_buf *dma_buf_get(int fd) { (void)fd; g_dmabuf_get_calls++; return ERR_PTR(-EBADF); }
void dma_buf_put(struct dma_buf *d) { (void)d; }
struct dma_buf_attachment *dma_buf_attach(struct dma_buf *d, struct device *dev)
{ (void)d; (void)dev; return ERR_PTR(-EOPNOTSUPP); }
void dma_buf_detach(struct dma_buf *d, struct dma_buf_attachment *a) { (void)d; (void)a; }
struct sg_table *dma_buf_map_attachment(struct dma_buf_attachment *a, enum dma_data_direction dir)
{ (void)a; (void)dir; return ERR_PTR(-EOPNOTSUPP); }
void dma_buf_unmap_attachment(struct dma_buf_attachment *a, struct sg_table *s, enum dma_data_direction dir)
{ (void)a; (void)s; (void)dir; }

/* PCIe mock BAR0 + page allocator */
static u8 g_bar0[0x10000];
static irqreturn_t (*g_pci_irq_fn)(int, void *);
static void *g_pci_irq_ctx;

static u32 pci_mock_rd32(const void __iomem *p)
{
	u32 v = 0u;
	memcpy(&v, (const void *)p, 4);
	return v;
}
static void pci_mock_wr32(u32 v, void __iomem *p)
{
	uintptr_t off = (uintptr_t)p - (uintptr_t)g_bar0;
	memcpy((void *)p, &v, 4);
	if (off == 0x2800u || off == 0x2820u) {
		u32 en = (v & 1u) ? (v | 2u) : 2u;
		memcpy((void *)p, &en, 4);
	}
	if (off == 0x580Cu && (v & 1u)) {
		u32 st = 2u;
		memcpy(g_bar0 + 0x5810u, &st, 4);
		if (g_pci_irq_fn) {
			u32 vec = (1u << 1);
			memcpy(g_bar0 + 0x3008u, &vec, 4);
			g_pci_irq_fn(7, g_pci_irq_ctx);
		}
	}
	if (off == 0x5820u && (v & 1u)) {
		u32 st = 2u;
		memcpy(g_bar0 + 0x5824u, &st, 4);
		if (g_pci_irq_fn) {
			u32 vec = (1u << 2);
			memcpy(g_bar0 + 0x3008u, &vec, 4);
			g_pci_irq_fn(7, g_pci_irq_ctx);
		}
	}
	if (off == 0x3004u) {
		u32 vec = 0u;
		memcpy(g_bar0 + 0x3008u, &vec, 4);
	}
}
#undef ioread32
#undef iowrite32
#define ioread32(p)     pci_mock_rd32((p))
#define iowrite32(v, p) pci_mock_wr32((v), (p))

#undef alloc_page
#undef __free_page
static struct page *pci_alloc_page(gfp_t g)
{
	struct page *pg = calloc(1, sizeof(*pg));
	(void)g;
	if (!pg)
		return NULL;
	g_alloc_pages_live++;
	return pg;
}
static void pci_free_page(struct page *pg)
{
	if (!pg)
		return;
	free(pg);
	g_alloc_pages_live--;
}
#define alloc_page(g)   pci_alloc_page((g))
#define __free_page(p)  pci_free_page((p))

unsigned long jiffies = 100UL;
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int dev_err_k(struct device *d, const char *f, ...)
{
	va_list ap;

	(void)d;
	va_start(ap, f);
	vfprintf(stderr, f, ap);
	va_end(ap);
	return 0;
}
int dev_warn_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct class *class_create(const char *n) { (void)n; return (struct class *)0x10; }
void class_destroy(struct class *c) { (void)c; }
static struct device g_pci_chrdev = { .name = "npu0" };
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return &g_pci_chrdev; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
struct cdev *cdev_alloc(void) { return calloc(1, sizeof(struct cdev)); }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { free(c); }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n)
{ (void)f; (void)c; (void)n; *d = 0; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p, void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }

int vm_map_pages(struct vm_area_struct *vma, struct page **pages, unsigned long num)
{ (void)vma; (void)pages; (void)num; return 0; }
void *vmap(struct page **pages, unsigned int count, unsigned long flags, unsigned long prot)
{ (void)pages; (void)flags; (void)prot; return calloc(count ? count : 1u, PAGE_SIZE); }
void vunmap(const void *addr) { free((void *)addr); }

unsigned long wait_for_completion_timeout(struct completion *x, unsigned long tmo)
{ return (x && x->done) ? (tmo ? tmo : 1UL) : 0UL; }
int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; }
unsigned long pci_resource_flags(struct pci_dev *p, int b) { (void)p; (void)b; return IORESOURCE_MEM; }
resource_size_t pci_resource_len(struct pci_dev *p, int b) { (void)p; (void)b; return 0x10000ULL; }
int pci_request_region(struct pci_dev *p, int b, const char *n) { (void)p; (void)b; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int b) { (void)p; (void)b; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p) { (void)p; }
int pci_read_config_word(const struct pci_dev *p, int w, u16 *v) { (void)p; (void)w; *v = 0; return 0; }
void __iomem *pci_iomap(struct pci_dev *p, int b, unsigned long l) { (void)p; (void)b; (void)l; return g_bar0; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
void pci_set_drvdata(struct pci_dev *p, void *d) { if (p) p->dev.drvdata = d; }
void *pci_get_drvdata(struct pci_dev *p) { return p ? p->dev.drvdata : NULL; }
const char *pci_name(const struct pci_dev *p) { return (p && p->dev.name) ? p->dev.name : "pci0"; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return 1; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int a, unsigned int b, unsigned int f)
{ (void)p; (void)a; (void)b; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int n) { (void)p; (void)n; return 7; }
int pci_register_driver(struct pci_driver *d) { (void)d; return 0; }
void pci_unregister_driver(struct pci_driver *d) { (void)d; }
int dma_set_mask_and_coherent(struct device *d, u64 m) { (void)d; (void)m; return 0; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *id)
{ (void)irq; (void)f; (void)n; g_pci_irq_fn = h; g_pci_irq_ctx = id; return 0; }
void free_irq(unsigned int irq, void *id) { (void)irq; (void)id; g_pci_irq_fn = NULL; }

/* Minimal sibling queue/graph stubs */
int npu_queue_init(struct npu_dev *nd) { nd->ldev = (litenpu_device_t *)0x1; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { nd->ldev = NULL; }
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{ (void)nd; (void)c; (void)o; (void)v; return false; }
long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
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
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s) { (void)d; (void)s; return LITENPU_ERR_BACKEND; }

#include "core/npu_mem.c"
#include "core/npu_ops.c"
#include "core/npu_main.c"
#include "bus/npu_pci.c"

int main(void)
{
	struct pci_dev pdev;
	struct pci_device_id ent;
	struct npu_dev *nd;
	struct npu_file *nf;
	struct npu_ioc_bo_create bc;
	struct npu_ioc_bo_dmabuf db;
	struct file filp;
	u32 v;

	current->mm = &g_mm;
	memset(&pdev, 0, sizeof(pdev));
	memset(&ent, 0, sizeof(ent));
	memset(g_bar0, 0, sizeof(g_bar0));

	pdev.dev.name       = "0000:01:00.0";

	/* Boot ROM ready + core0 VRAM topology */
	v = NPU_PCI_BOOT_MAGIC_READY;
	memcpy(g_bar0 + NPU_PCI_CTRL_SCRATCH, &v, 4);
	v = ((u32)LITENPU_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
	    (16u << LITENPU_CAPS0_SIMD_K_SHIFT) |
	    (8u << LITENPU_CAPS0_LANES_N_SHIFT) |
	    (16u << LITENPU_CAPS0_DMA_BYTES_SHIFT);
	memcpy(g_bar0 + NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS0, &v, 4);
	v = (16u << LITENPU_CAPS1_TILE_M_SHIFT) |
	    (16u << LITENPU_CAPS1_TILE_N_SHIFT) |
	    (16u << LITENPU_CAPS1_TILE_K_SHIFT);
	memcpy(g_bar0 + NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS1, &v, 4);
	v = LITENPU_TOPOLOGY_MEM_LOCAL_BIT | (32u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
	memcpy(g_bar0 + NPU_PCI_CORE0_BASE + LITENPU_REG_TOPOLOGY_INFO, &v, 4);
	v = 16u * 1024u * 1024u;
	memcpy(g_bar0 + NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_LO, &v, 4);
	v = NPU_PCI_DMA0_ENABLE_IDLE;
	memcpy(g_bar0 + NPU_PCI_DMA0_WRITER_ENABLE, &v, 4);
	memcpy(g_bar0 + NPU_PCI_DMA0_READER_ENABLE, &v, 4);

	CHECK("pci_probe_ok", npu_pci_probe(&pdev, &ent) == 0);
	nd = pci_get_drvdata(&pdev);
	CHECK("pci_vram_caps_no_dmabuf",
	      nd != NULL && nd->mem_backend.kind == NPU_MEM_KIND_VRAM &&
	      !npu_dev_can_dmabuf_export(nd, NULL) &&
	      !npu_dev_can_dmabuf_import(nd));

	nf = kzalloc(sizeof(*nf), GFP_KERNEL);
	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);

	memset(&bc, 0, sizeof(bc));
	bc.size = 4096ULL; bc.flags = NPU_BO_FLAG_HOST_RW;
	CHECK("pci_host_bo_create",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_CREATE, (unsigned long)&bc) == 0);

	/* PCIe export & import deterministically return -EOPNOTSUPP without touching dma_buf */
	memset(&db, 0, sizeof(db));
	db.handle = bc.handle;
	CHECK("pci_export_dmabuf_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EOPNOTSUPP &&
	      g_dmabuf_export_calls == 0);

	memset(&db, 0, sizeof(db));
	db.dmabuf_fd = 5;
	CHECK("pci_import_dmabuf_eopnotsupp",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EOPNOTSUPP &&
	      g_dmabuf_get_calls == 0);

	/* Bad flags / reserved still deterministically return -EINVAL */
	db.flags = 1u;
	CHECK("pci_bad_flags_einval",
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&db) == -EINVAL &&
	      npu_ioctl_dispatch(nf, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&db) == -EINVAL);

	memset(&filp, 0, sizeof(filp));
	filp.private_data = nf;
	npu_release(NULL, &filp);
	npu_pci_remove(&pdev);
	CHECK("pci_cleanup_zero_leaks",
	      g_alloc_pages_live == 0 && g_sg_live == 0 && g_dma_map_live == 0);

	printf("DMABUF_PCIE_CONTRACT pass=%d fail=%d\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestD2B4abDmabufKernel(unittest.TestCase):
    """Stage 2B D2B.4a + D2B.4b dma-buf UAPI dispatch, CMA export, strict import & exporter tests."""

    def _compile_and_run(
        self,
        name: str,
        src: str,
        *,
        sanitize: bool = True,
        extra_cflags: list[str] | None = None,
    ) -> str:
        work_root = get_build_dir() / "test_d2b_4ab_dmabuf"
        work_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work_root, prefix=f"{name}_") as td:
            td_path = Path(td)
            shim_dir = td_path / "shim"
            _write_shim_tree(shim_dir, _build_dmabuf_kshim())
            c_path = td_path / f"{name}.c"
            exe_path = td_path / name
            c_path.write_text(src, encoding="utf-8")

            cmd = _cc_argv() + [
                "-std=gnu99",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-Wno-unused-function",
                "-Wno-address",
                "-Wno-format",
                f"-I{shim_dir}",
                f"-I{KDIR / 'include'}",
                f"-I{KDIR / 'core'}",
                f"-I{KDIR}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{get_driver_common_dir()}",
            ]
            if sanitize:
                cmd += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
            if extra_cflags:
                cmd += extra_cflags
            cmd += [str(c_path), "-o", str(exe_path)]

            comp = _run(cmd)
            self.assertEqual(
                comp.returncode,
                0,
                f"Compile failed for {name}:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            res = _run([str(exe_path)], env=os.environ.copy())
            self.assertEqual(
                res.returncode,
                0,
                f"Harness {name} failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            return res.stdout

    def test_static_policy_no_driver_tests_no_forbidden_symbols_and_contracts(self) -> None:
        # 1. No non-production test/fixture .c files anywhere under driver/
        bad_driver_tests: list[str] = []
        for path in (REPO_ROOT / "driver").rglob("*.c"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if "build/" in rel or "_stage/" in rel:
                continue
            if "test" in path.name.lower() or "fixture" in rel.lower():
                bad_driver_tests.append(rel)
        self.assertEqual(bad_driver_tests, [], f"Non-production test .c under driver/: {bad_driver_tests}")

        # 2. Out-of-tree test exporter strictly under test/c_fixtures/kernel_dmabuf_exporter/
        exp_dir = REPO_ROOT / "test" / "c_fixtures" / "kernel_dmabuf_exporter"
        exp_c = exp_dir / "npu_test_dmabuf.c"
        exp_mk = exp_dir / "Makefile"
        self.assertTrue(exp_c.is_file(), f"Missing out-of-tree test exporter: {exp_c}")
        self.assertTrue(exp_mk.is_file(), f"Missing test exporter Makefile: {exp_mk}")
        exp_c_text = exp_c.read_text(encoding="utf-8")
        exp_mk_text = exp_mk.read_text(encoding="utf-8")
        self.assertIn("NPU_TEST_DMABUF_IOC_ALLOC_CONTIG", exp_c_text)
        self.assertIn("NPU_TEST_DMABUF_IOC_ALLOC_NONCONTIG", exp_c_text)
        self.assertIn("dma_buf_export", exp_c_text)
        self.assertIn("dma_resv_init", exp_c_text)
        self.assertIn("KDIR", exp_mk_text)

        # 3. Zero forbidden CMA/allocator symbols & zero DRM/V4L2/UDMABUF production deps
        scan_roots = [KDIR / "core", KDIR / "bus", exp_dir]
        sym_hits: list[str] = []
        dep_hits: list[str] = []
        for root in scan_roots:
            for path in sorted(root.rglob("*")):
                if path.suffix not in (".c", ".h"):
                    continue
                text = path.read_text(encoding="utf-8")
                rel = path.relative_to(REPO_ROOT).as_posix()
                for sym in _FORBIDDEN_SYMBOLS:
                    if re.search(rf"\b{re.escape(sym)}\b", text):
                        sym_hits.append(f"{rel}:{sym}")
                for dep in _FORBIDDEN_PROD_DEPS:
                    if dep in text:
                        dep_hits.append(f"{rel}:{dep}")
        self.assertEqual(sym_hits, [], f"Forbidden symbols found: {sym_hits}")
        self.assertEqual(dep_hits, [], f"Forbidden DRM/V4L2/UDMABUF deps found: {dep_hits}")

        # 4. Frozen ADR-0019 public ABI: zero unapproved public LITENPU_1.1 dmabuf symbols
        pub_h = (REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        sym_map = (REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        self.assertNotIn("litenpu_bo_import_dmabuf", pub_h)
        self.assertNotIn("litenpu_bo_export_dmabuf", pub_h)
        self.assertNotIn("litenpu_bo_import_dmabuf", sym_map)
        self.assertNotIn("litenpu_bo_export_dmabuf", sym_map)

        # 5. npu_main.c dispatches 0x14/0x15 cleanly into npu_mem.c (no lifecycle logic in main)
        main_c = (KDIR / "core" / "npu_main.c").read_text(encoding="utf-8")
        self.assertRegex(
            main_c,
            r"case\s+NPU_IOC_BO_IMPORT_DMABUF:\s*return\s+npu_ioctl_bo_import_dmabuf\(nf,\s*arg\);",
        )
        self.assertRegex(
            main_c,
            r"case\s+NPU_IOC_BO_EXPORT_DMABUF:\s*return\s+npu_ioctl_bo_export_dmabuf\(nf,\s*arg\);",
        )
        self.assertNotIn("dma_buf_export", main_c)
        self.assertNotIn("dma_buf_get", main_c)

        # 6. gen_contracts.py --check stays clean
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "gen_contracts.py"), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=get_tool_env(),
            check=False,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"gen_contracts --check failed:\n{res.stdout}\n{res.stderr}",
        )

    def test_platform_dmabuf_export_import_rollback_rejection_and_0ulp_submit_asan(self) -> None:
        out = self._compile_and_run(
            "d2b_4ab_platform_dmabuf", PLATFORM_DMABUF_HARNESS_C, sanitize=True
        )
        self.assertIn("DMABUF_PLATFORM_CONTRACT", out)
        self.assertIn("fail=0", out)

    def test_pcie_vram_dmabuf_rejection_asan(self) -> None:
        out = self._compile_and_run(
            "d2b_4ab_pcie_dmabuf_reject", PCIE_DMABUF_REJECT_HARNESS_C, sanitize=True
        )
        self.assertIn("DMABUF_PCIE_CONTRACT", out)
        self.assertIn("fail=0", out)

    def test_rv32_ilp32_no_64bit_div_helpers_in_npu_mem(self) -> None:
        rv_cc = shutil.which("riscv64-unknown-elf-gcc") or shutil.which("riscv32-unknown-elf-gcc")
        if not rv_cc:
            self.skipTest("RISC-V cross compiler not installed on PATH")
        work_root = get_build_dir() / "test_d2b_4ab_dmabuf"
        work_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work_root, prefix="rv32_mem_") as td:
            td_path = Path(td)
            shim_dir = td_path / "shim"
            _write_shim_tree(shim_dir, _build_dmabuf_kshim())
            for name in ("errno", "limits"):
                (shim_dir / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n', encoding="utf-8")
            (shim_dir / "sys").mkdir(parents=True, exist_ok=True)
            (shim_dir / "linux" / "types.h").write_text("#include <stdint.h>\n", encoding="utf-8")
            (shim_dir / "linux" / "stddef.h").write_text("#include <stddef.h>\n", encoding="utf-8")
            (shim_dir / "linux" / "ioctl.h").write_text(
                "#define _IOC(d,t,n,s) (((d)<<30)|((s)<<16)|((t)<<8)|(n))\n"
                "#define _IO(t,n) _IOC(0,(t),(n),0)\n"
                "#define _IOR(t,n,s) _IOC(2,(t),(n),sizeof(s))\n"
                "#define _IOW(t,n,s) _IOC(1,(t),(n),sizeof(s))\n"
                "#define _IOWR(t,n,s) _IOC(3,(t),(n),sizeof(s))\n",
                encoding="utf-8",
            )
            (shim_dir / "errno.h").write_text(
                "#define EPERM 1\n#define ENOENT 2\n#define EIO 5\n#define ENXIO 6\n"
                "#define EBADF 9\n#define ENOMEM 12\n#define EACCES 13\n#define EFAULT 14\n"
                "#define EBUSY 16\n#define ENODEV 19\n#define EINVAL 22\n#define EMFILE 24\n"
                "#define ENOTTY 25\n#define ENOSPC 28\n#define ENOSYS 38\n#define EPROTO 71\n"
                "#define EOVERFLOW 75\n#define EOPNOTSUPP 95\n#define ETIMEDOUT 110\n",
                encoding="utf-8",
            )
            (shim_dir / "sys" / "types.h").write_text(
                "typedef long ssize_t;\ntypedef long long loff_t;\ntypedef unsigned int dev_t;\n",
                encoding="utf-8",
            )
            (shim_dir / "stdio.h").write_text(
                "int snprintf(char *, __SIZE_TYPE__, const char *, ...);\n",
                encoding="utf-8",
            )
            (shim_dir / "stdlib.h").write_text(
                "void *malloc(__SIZE_TYPE__);\nvoid *calloc(__SIZE_TYPE__, __SIZE_TYPE__);\nvoid free(void *);\n",
                encoding="utf-8",
            )
            (shim_dir / "string.h").write_text(
                "void *memcpy(void *, const void *, __SIZE_TYPE__);\n"
                "void *memset(void *, int, __SIZE_TYPE__);\n"
                "__SIZE_TYPE__ strlen(const char *);\n",
                encoding="utf-8",
            )
            asm_path = td_path / "npu_mem.s"
            cmd = [
                rv_cc,
                "-march=rv32im",
                "-mabi=ilp32",
                "-std=gnu99",
                "-O2",
                "-S",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-format",
                "-D__KERNEL__=1",
                "-DLITENPU_FREESTANDING=1",
                f"-I{shim_dir}",
                f"-I{KDIR / 'include'}",
                f"-I{KDIR / 'core'}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{get_driver_common_dir()}",
                str(KDIR / "core" / "npu_mem.c"),
                "-o",
                str(asm_path),
            ]
            res = _run(cmd)
            self.assertEqual(
                res.returncode,
                0,
                f"RV32 compile of npu_mem.c failed:\n{res.stdout}\n{res.stderr}",
            )
            asm_text = asm_path.read_text(encoding="utf-8")
            for helper in ("__divdi3", "__udivdi3", "__moddi3", "__umoddi3"):
                self.assertNotIn(
                    helper,
                    asm_text,
                    f"RV32 ILP32 npu_mem.c emitted forbidden 64-bit libgcc helper {helper}",
                )


if __name__ == "__main__":
    unittest.main()
