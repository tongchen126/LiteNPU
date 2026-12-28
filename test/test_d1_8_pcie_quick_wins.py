#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.8: PCIe Zero-RTL Quick Wins verification tests.

Verifies structurally and via an ASAN+UBSAN host kernel-shim compilation of the
real ``driver/kernel/bus/npu_pci.c`` that:

  * ``NPU_PCI_DMA_MAX_CHUNKS == 256`` (1 MiB per batch matching LitePCIeDMA
    ``table_depth=256``).
  * Coherent zero-buffer allocation is strictly a single ``PAGE_SIZE`` (4 KiB)
    page (no order-8 1 MiB contiguous coherent allocation), freed cleanly on
    both ``remove()`` and probe error paths.
  * ``npu_pci_scrub_vram()`` repeats ``priv->zero_dma`` across up to 256 H2C SG
    entries per batch, scrubbing 256 MiB in ``<= 256`` batches (vs ~4096) while
    honoring 4 KiB TLP boundaries, 16 B alignment, and zero-length/overflow
    guards.
  * Large 16 MiB aligned SG transfers halve ``dma_table_reloads`` (16 vs 32 at
    ``MAX_CHUNKS=128``) and reach ``dma_max_transfer_bytes == 1 MiB`` in
    internal ``npu_pci_priv`` counters without modifying public UAPI layouts.
  * Safety invariants remain intact: 4 KiB crossing splits, non-16B-aligned
    head/tail partial beats (including page-crossing spans), 32-bit DMA mask
    rejection, timeout/wedge fencing, and clean teardown.
  * The ``test_targets_contract`` gateware ``table_depth`` parser accepts valid
    >=256 depths and rejects <256 or mismatched FIFO/memory depths.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from litenpu.common import get_build_dir
from test.test_targets_contract import (
    _parse_c_int_defines,
    _parse_gateware_pcie_dma_table_depths,
    _parse_verilog_int,
)
from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NPU_PCI_C = _REPO_ROOT / "driver" / "kernel" / "bus" / "npu_pci.c"
_UAPI_H    = _REPO_ROOT / "driver" / "kernel" / "include" / "uapi" / "litenpu.h"


D18_PCI_HARNESS_C = r'''/* Host harness: Stage 1 D1.8 PCIe quick-wins verification on real bus/npu_pci.c. */
#include "bus/npu_pci.c"

bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
				       u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } } while (0)

/* ---- Simulated BAR0, 2 MiB real VRAM window + 256 MiB address space -------------------------- */
#define SIM_VRAM_REAL_BYTES (2u * 1024u * 1024u)
#define SIM_VRAM_CAP_BYTES  (256ULL * 1024ULL * 1024ULL)

static u8  *g_vram;
static u32  g_bar0_words[NPU_PCI_BAR0_MAP_SIZE / 4u];
static u64  g_pool_next_off;

/* Coherent allocation audit */
static int    g_coherent_alloc_count;
static int    g_coherent_free_count;
static size_t g_coherent_alloc_sizes[16];
static int    g_coherent_alloc_size_n;
static size_t g_coherent_free_sizes[16];
static int    g_coherent_free_size_n;

/* Fault injection & mode controls */
static u64 g_force_coherent_dma_hi;
static int g_force_coherent_on_idx; /* 0 = all, 1 = first alloc only, 2 = second alloc only */
static int g_coherent_alloc_seq;
static u64 g_force_sg_dma_hi;
static u64 g_force_coalesced_base;
static int g_fail_core_register;
static int g_fail_h2c_tmo;
static int g_idle_delay_polls;
static int g_pci_present = 1;
static int g_pci_clear_master_calls;

/* Direct-mapped DMA page pool (supports 16 MiB = 4096-page SG BOs in O(1)) + custom regions */
#define DIRECT_DMA_BASE   0x20000000ULL
#define DIRECT_DMA_SLOTS  8192u
static u8  *g_direct_pages[DIRECT_DMA_SLOTS];
static u32  g_direct_next_slot;

struct custom_dma_map {
	u64   dma_base;
	u8   *cpu;
	u64   len;
	bool  used;
};
static struct custom_dma_map g_custom_maps[64];
static u64 g_custom_next_dma = 0x10000000ULL;

static void dma_custom_register(u64 base, void *cpu, u64 len)
{
	for (int i = 0; i < 64; ++i) {
		if (!g_custom_maps[i].used) {
			g_custom_maps[i].dma_base = base;
			g_custom_maps[i].cpu      = (u8 *)cpu;
			g_custom_maps[i].len      = len;
			g_custom_maps[i].used     = true;
			return;
		}
	}
}

static void dma_custom_unregister(u64 base)
{
	for (int i = 0; i < 64; ++i) {
		if (g_custom_maps[i].used && g_custom_maps[i].dma_base == base) {
			g_custom_maps[i].used = false;
			return;
		}
	}
}

static u8 *dma_to_cpu(u64 daddr, u64 len)
{
	if (daddr >= DIRECT_DMA_BASE &&
	    daddr < DIRECT_DMA_BASE + (u64)DIRECT_DMA_SLOTS * PAGE_SIZE) {
		u64 rel = daddr - DIRECT_DMA_BASE;
		u32 slot = (u32)(rel >> PAGE_SHIFT);
		u32 poff = (u32)(rel & (PAGE_SIZE - 1ULL));
		if (slot < DIRECT_DMA_SLOTS && g_direct_pages[slot] &&
		    (u64)poff + len <= PAGE_SIZE)
			return g_direct_pages[slot] + poff;
	}
	for (int i = 0; i < 64; ++i) {
		if (!g_custom_maps[i].used)
			continue;
		if (daddr >= g_custom_maps[i].dma_base &&
		    (daddr - g_custom_maps[i].dma_base) + len <= g_custom_maps[i].len)
			return g_custom_maps[i].cpu + (daddr - g_custom_maps[i].dma_base);
	}
	return NULL;
}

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
static struct sim_desc g_last_rd_tbl[NPU_PCI_DMA_MAX_CHUNKS + 4u];
static u32 g_last_rd_tbl_n;
static struct sim_desc g_last_wr_tbl[NPU_PCI_DMA_MAX_CHUNKS + 4u];
static u32 g_last_wr_tbl_n;

static u64 g_h2c_vram_addr, g_c2h_vram_addr;
static u32 g_h2c_len, g_c2h_len;
static irqreturn_t (*g_isr)(int, void *);
static void *g_isr_dev;
static struct npu_dev *g_probe_nd;

/* Per-transfer invariant counters */
static u32 g_bad_desc_count;
static u32 g_max_h2c_chunks;
static u32 g_min_h2c_chunks;
static u32 g_max_c2h_chunks;
static u64 g_total_h2c_descs;
static u64 g_total_c2h_descs;
static int g_verify_scrub_mode;
static u64 g_expected_zero_dma;
static u64 g_scrub_expected_vpos;
static u32 g_scrub_zero_page_mismatch;
static u32 g_scrub_nonzero_byte;
static u32 g_scrub_vpos_mismatch;

static void reset_xfer_audit(void)
{
	g_bad_desc_count = 0u;
	g_max_h2c_chunks = 0u;
	g_min_h2c_chunks = UINT32_MAX;
	g_max_c2h_chunks = 0u;
	g_total_h2c_descs = 0ULL;
	g_total_c2h_descs = 0ULL;
	g_verify_scrub_mode = 0;
	g_expected_zero_dma = 0ULL;
	g_scrub_expected_vpos = 0ULL;
	g_scrub_zero_page_mismatch = 0u;
	g_scrub_nonzero_byte = 0u;
	g_scrub_vpos_mismatch = 0u;
	g_last_rd_tbl_n = 0u;
	g_last_wr_tbl_n = 0u;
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

	audit_table(g_rd_tbl, g_rd_tbl_n, g_h2c_len);
	if (g_rd_tbl_n > g_max_h2c_chunks)
		g_max_h2c_chunks = g_rd_tbl_n;
	if (g_rd_tbl_n < g_min_h2c_chunks)
		g_min_h2c_chunks = g_rd_tbl_n;
	g_total_h2c_descs += g_rd_tbl_n;
	g_last_rd_tbl_n = g_rd_tbl_n;
	memcpy(g_last_rd_tbl, g_rd_tbl, g_rd_tbl_n * sizeof(g_rd_tbl[0]));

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

	audit_table(g_wr_tbl, g_wr_tbl_n, g_c2h_len);
	if (g_wr_tbl_n > g_max_c2h_chunks)
		g_max_c2h_chunks = g_wr_tbl_n;
	g_total_c2h_descs += g_wr_tbl_n;
	g_last_wr_tbl_n = g_wr_tbl_n;
	memcpy(g_last_wr_tbl, g_wr_tbl, g_wr_tbl_n * sizeof(g_wr_tbl[0]));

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

/* Kernel / PCI / DMA shim functions */
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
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
{
	(void)t;
	return c->done ? 1UL : 0UL;
}

struct page *alloc_page(gfp_t gfp)
{
	(void)gfp;
	return (struct page *)calloc(1, sizeof(struct page));
}
void __free_page(struct page *p) { free(p); }
void *kmap_local_page(struct page *p) { return p->data; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
void *vmap(struct page **pages, unsigned int n, unsigned long f, unsigned long prot)
{ (void)pages; (void)n; (void)f; (void)prot; return NULL; }
void vunmap(const void *a) { (void)a; }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n)
{ (void)v; (void)p; (void)n; return 0; }

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages, unsigned int n,
			      unsigned int off, unsigned long size, gfp_t gfp)
{
	struct scatterlist *sgl;
	(void)off; (void)size; (void)gfp;
	sgl = (struct scatterlist *)calloc(n, sizeof(*sgl));
	if (!sgl)
		return -ENOMEM;
	for (unsigned int i = 0u; i < n; ++i) {
		sgl[i].page_link = pages[i];
		sgl[i].offset    = 0u;
		sgl[i].length    = PAGE_SIZE;
		sgl[i].end       = (i + 1u == n) ? 1 : 0;
	}
	sgt->sgl        = sgl;
	sgt->orig_nents = n;
	sgt->nents      = n;
	return 0;
}
void sg_free_table(struct sg_table *sgt) { free(sgt->sgl); sgt->sgl = NULL; }

int dma_map_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)dir; (void)a;
	if (g_force_coalesced_base) {
		/* Coalesce into one contiguous DMA segment at a caller-chosen base (e.g. non-4K aligned). */
		u64 base = g_force_coalesced_base;
		u32 total = sgt->orig_nents * (u32)PAGE_SIZE;
		u8 *contig = (u8 *)calloc(1, total);
		if (!contig)
			return -ENOMEM;
		for (unsigned int i = 0u; i < sgt->orig_nents; ++i)
			memcpy(contig + (size_t)i * PAGE_SIZE, sgt->sgl[i].page_link->data, PAGE_SIZE);
		dma_custom_register(base, contig, total);
		for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
			sgt->sgl[i].dma_address = (i == 0u) ? (dma_addr_t)base : 0;
			sgt->sgl[i].dma_length  = (i == 0u) ? total : 0u;
		}
		sgt->nents = 1u;
		return 0;
	}
	for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
		u64 base;
		if (g_force_sg_dma_hi) {
			base = g_force_sg_dma_hi + (u64)i * PAGE_SIZE;
		} else {
			if (g_direct_next_slot >= DIRECT_DMA_SLOTS)
				return -ENOMEM;
			g_direct_pages[g_direct_next_slot] = sgt->sgl[i].page_link->data;
			base = DIRECT_DMA_BASE + (u64)g_direct_next_slot * PAGE_SIZE;
			g_direct_next_slot++;
		}
		sgt->sgl[i].dma_address = (dma_addr_t)base;
		sgt->sgl[i].dma_length  = PAGE_SIZE;
	}
	sgt->nents = sgt->orig_nents;
	return 0;
}

void dma_unmap_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)dir; (void)a;
	for (unsigned int i = 0u; i < sgt->orig_nents; ++i) {
		u64 base = (u64)sgt->sgl[i].dma_address;
		if (!base)
			continue;
		if (base >= DIRECT_DMA_BASE &&
		    base < DIRECT_DMA_BASE + (u64)DIRECT_DMA_SLOTS * PAGE_SIZE) {
			u32 slot = (u32)((base - DIRECT_DMA_BASE) >> PAGE_SHIFT);
			if (slot < DIRECT_DMA_SLOTS)
				g_direct_pages[slot] = NULL;
		} else {
			for (int k = 0; k < 64; ++k) {
				if (g_custom_maps[k].used && g_custom_maps[k].dma_base == base) {
					free(g_custom_maps[k].cpu);
					g_custom_maps[k].used = false;
					break;
				}
			}
		}
	}
}

/* Keep coalesced custom buffer synchronized with pages when sync hooks run. */
static void sync_coalesced(struct scatterlist *sg, int nents, bool to_dev)
{
	(void)nents;
	if (!sg || !sg->dma_address)
		return;
	for (int k = 0; k < 64; ++k) {
		if (g_custom_maps[k].used && g_custom_maps[k].dma_base == (u64)sg->dma_address) {
			unsigned int npages = (unsigned int)(g_custom_maps[k].len / PAGE_SIZE);
			for (unsigned int i = 0u; i < npages; ++i) {
				if (to_dev)
					memcpy(g_custom_maps[k].cpu + (size_t)i * PAGE_SIZE,
					       sg[i].page_link->data, PAGE_SIZE);
				else
					memcpy(sg[i].page_link->data,
					       g_custom_maps[k].cpu + (size_t)i * PAGE_SIZE, PAGE_SIZE);
			}
			return;
		}
	}
}

void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{
	(void)d;
	if (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL)
		sync_coalesced(sg, nents, true);
}

void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{
	(void)d;
	if (dir == DMA_FROM_DEVICE || dir == DMA_BIDIRECTIONAL)
		sync_coalesced(sg, nents, false);
}

void *dma_alloc_coherent(struct device *d, size_t sz, dma_addr_t *da, gfp_t g)
{
	void *p;
	u64 daddr;
	int idx;
	(void)d; (void)g;

	p = calloc(1, sz ? sz : 1);
	if (!p)
		return NULL;
	idx = ++g_coherent_alloc_seq;
	if (g_force_coherent_dma_hi &&
	    (g_force_coherent_on_idx == 0 || g_force_coherent_on_idx == idx)) {
		daddr = g_force_coherent_dma_hi;
	} else {
		daddr = g_custom_next_dma;
		g_custom_next_dma += PAGE_ALIGN(sz);
	}
	dma_custom_register(daddr, p, sz);
	*da = (dma_addr_t)daddr;
	g_coherent_alloc_count++;
	if (g_coherent_alloc_size_n < 16)
		g_coherent_alloc_sizes[g_coherent_alloc_size_n++] = sz;
	return p;
}

void dma_free_coherent(struct device *d, size_t sz, void *p, dma_addr_t da)
{
	(void)d;
	g_coherent_free_count++;
	if (g_coherent_free_size_n < 16)
		g_coherent_free_sizes[g_coherent_free_size_n++] = sz;
	dma_custom_unregister((u64)da);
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

struct npu_dev *npu_dev_alloc(struct device *dev)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	nd->dev = dev;
	kref_init(&nd->refcount);
	return nd;
}
void npu_dev_put(struct npu_dev *nd)
{
	if (!nd)
		return;
	if (--nd->refcount.refcount == 0) {
		if (nd->transport && nd->transport->dev_release)
			nd->transport->dev_release(nd);
		free(nd);
	}
}
int npu_core_register(struct npu_dev *nd)
{
	if (g_fail_core_register)
		return -EIO;
	nd->core_inited = true;
	g_probe_nd = nd;
	return 0;
}
void npu_core_unregister(struct npu_dev *nd) { WRITE_ONCE(nd->unregistered, true); }
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }

int npu_pool_alloc_region(struct npu_dev *nd, u64 size, u64 align,
			  u64 *off_out, u64 *phys_out, u64 *dev_out, void **kvaddr_out)
{
	u64 eff_align = max_t(u64, align, LITENPU_ALIGN_BYTES);
	u64 eff_size  = ALIGN(size, LITENPU_ALIGN_BYTES);
	u64 off       = ALIGN(g_pool_next_off, eff_align);

	if (off + eff_size > nd->pool_size)
		return -ENOMEM;
	g_pool_next_off = off + eff_size;
	*off_out    = off;
	*phys_out   = off;
	*dev_out    = off;
	*kvaddr_out = NULL;
	return 0;
}
void npu_pool_free_region(struct npu_dev *nd, u64 off) { (void)nd; (void)off; }

static void reset_sim(void)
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

	g_pool_next_off = 0ULL;
	g_coherent_alloc_count = 0;
	g_coherent_free_count = 0;
	g_coherent_alloc_size_n = 0;
	g_coherent_free_size_n = 0;
	g_coherent_alloc_seq = 0;
	g_force_coherent_dma_hi = 0ULL;
	g_force_coherent_on_idx = 0;
	g_force_sg_dma_hi = 0ULL;
	g_force_coalesced_base = 0ULL;
	g_fail_core_register = 0;
	g_fail_h2c_tmo = 0;
	g_idle_delay_polls = 0;
	g_pci_present = 1;
	g_pci_clear_master_calls = 0;
	g_probe_nd = NULL;
	g_rd_tbl_n = 0u;
	g_wr_tbl_n = 0u;
	g_direct_next_slot = 0u;
	g_custom_next_dma = 0x10000000ULL;
	memset(g_direct_pages, 0, sizeof(g_direct_pages));
	memset(g_custom_maps, 0, sizeof(g_custom_maps));
	reset_xfer_audit();
}

int main(void)
{
	struct pci_dev pdev;
	const struct pci_device_id id = { PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X4) };
	struct npu_dev *nd;
	struct npu_pci_priv *priv;
	int rc;

	/* Compile-time contract checks */
	BUILD_BUG_ON(NPU_PCI_DMA_MAX_CHUNKS != 256u);
	BUILD_BUG_ON(NPU_PCI_DMA_4K_BOUNDARY != 4096u);
	BUILD_BUG_ON(NPU_PCI_ZERO_PAGE_SIZE != PAGE_SIZE);
	BUILD_BUG_ON(ARRAY_SIZE(((struct npu_pci_priv *)0)->h2c_chunks) != 256u);
	BUILD_BUG_ON(ARRAY_SIZE(((struct npu_pci_priv *)0)->c2h_chunks) != 256u);

	g_vram = (u8 *)malloc(SIM_VRAM_REAL_BYTES);
	if (!g_vram)
		return 1;
	memset(&pdev, 0, sizeof(pdev));

	/* 1. Single PAGE_SIZE (4 KiB) coherent zero page + probe error cleanup */
	reset_sim();
	dma_addr_bits = 64u;
	g_fail_core_register = 1;
	rc = npu_pci_probe(&pdev, &id);
	CHECK("probe_err_rc", rc == -EIO);
	CHECK("probe_err_allocs_exact_two_4k_pages",
	      g_coherent_alloc_count == 2 && g_coherent_alloc_size_n == 2 &&
	      g_coherent_alloc_sizes[0] == PAGE_SIZE && g_coherent_alloc_sizes[1] == PAGE_SIZE);
	CHECK("probe_err_frees_exact_two_4k_pages",
	      g_coherent_free_count == 2 && g_coherent_free_size_n == 2 &&
	      g_coherent_free_sizes[0] == PAGE_SIZE && g_coherent_free_sizes[1] == PAGE_SIZE);

	/* 2. 32-bit DMA mask rejection on zero page (>=4GiB and straddling 4GiB) */
	reset_sim();
	dma_addr_bits = 32u;
	g_force_coherent_on_idx = 2; /* zero page only */
	g_force_coherent_dma_hi = 0x100000000ULL;
	rc = npu_pci_probe(&pdev, &id);
	CHECK("mask32_zero_page_above_4g_rejected",
	      rc == -EOVERFLOW && g_coherent_alloc_count == 2 && g_coherent_free_count == 2);

	reset_sim();
	dma_addr_bits = 32u;
	g_force_coherent_on_idx = 2;
	g_force_coherent_dma_hi = 0xFFFFF800ULL; /* end = 0x1000007FF crosses 4 GiB */
	rc = npu_pci_probe(&pdev, &id);
	CHECK("mask32_zero_page_straddle_4g_rejected",
	      rc == -EOVERFLOW && g_coherent_alloc_count == 2 && g_coherent_free_count == 2);

	/* 3. Valid 64-bit probe + 256 MiB scrub using single 4 KiB zero page repeated across 256 SG slots */
	reset_sim();
	dma_addr_bits = 64u;
	memset(g_vram, 0xA5, SIM_VRAM_REAL_BYTES);
	rc = npu_pci_probe(&pdev, &id);
	nd = g_probe_nd;
	priv = nd ? (struct npu_pci_priv *)nd->bus_priv : NULL;
	CHECK("probe_64_ok", rc == 0 && nd != NULL && priv != NULL);
	CHECK("probe_coherent_zero_page_is_4k",
	      g_coherent_alloc_count == 2 &&
	      g_coherent_alloc_sizes[0] == 4096u && g_coherent_alloc_sizes[1] == 4096u);
	if (!priv) { free(g_vram); return 1; }

	/* 3a. Zero-length & overflow edge cases on scrub */
	reset_xfer_audit();
	CHECK("scrub_zero_len_noop",
	      npu_pci_scrub_vram(nd, priv, 0ULL, 0ULL) == 0 &&
	      atomic64_read(&priv->scrub_batches) == 0 &&
	      atomic64_read(&priv->dma_table_reloads) == 0);
	CHECK("scrub_align_overflow_rejected",
	      npu_pci_scrub_vram(nd, priv, 0ULL, UINT64_MAX - 3ULL) == -EINVAL &&
	      atomic64_read(&priv->dma_table_reloads) == 0);

	/* 3b. Full 256 MiB VRAM scrub -> exactly 256 batches (<=256, ~16x vs 4096) */
	reset_xfer_audit();
	g_verify_scrub_mode = 1;
	g_expected_zero_dma = (u64)priv->zero_dma;
	g_scrub_expected_vpos = 0ULL;
	rc = npu_pci_scrub_vram(nd, priv, 0ULL, SIM_VRAM_CAP_BYTES);
	{
		u32 nonzero_first_2m = 0u;
		for (u32 i = 0u; i < SIM_VRAM_REAL_BYTES; ++i) {
			if (g_vram[i] != 0u)
				nonzero_first_2m++;
		}
		CHECK("scrub_256m_rc_ok", rc == 0);
		CHECK("scrub_256m_batches_le_256",
		      atomic64_read(&priv->scrub_batches) == 256 &&
		      atomic64_read(&priv->dma_table_reloads) == 256);
		CHECK("scrub_256m_max_xfer_1mib",
		      priv->dma_max_transfer_bytes == (256ULL * 4096ULL));
		CHECK("scrub_256m_h2c_bytes_exact",
		      (u64)atomic64_read(&priv->h2c_bytes) == SIM_VRAM_CAP_BYTES);
		CHECK("scrub_256m_all_65536_descs_alias_single_zero_page",
		      g_bad_desc_count == 0u &&
		      g_scrub_zero_page_mismatch == 0u &&
		      g_scrub_nonzero_byte == 0u &&
		      g_scrub_vpos_mismatch == 0u &&
		      g_scrub_expected_vpos == SIM_VRAM_CAP_BYTES &&
		      g_max_h2c_chunks == 256u &&
		      g_min_h2c_chunks == 256u &&
		      g_total_h2c_descs == 65536ULL);
		CHECK("scrub_256m_first_2m_bytes_zeroed", nonzero_first_2m == 0u);
	}

	/* 3c. Non-1MiB / non-4KiB scrub: 1 MiB + 4096 + 32 -> 2 batches (256 + 2 chunks), plus 10B -> 16B */
	memset(g_vram, 0x5A, SIM_VRAM_REAL_BYTES);
	atomic64_set(&priv->scrub_batches, 0);
	atomic64_set(&priv->dma_table_reloads, 0);
	reset_xfer_audit();
	g_verify_scrub_mode = 1;
	g_expected_zero_dma = (u64)priv->zero_dma;
	g_scrub_expected_vpos = 0ULL;
	{
		const u64 sz = (256ULL * 4096ULL) + 4096ULL + 32ULL;
		u32 bad_zero = 0u, bad_tail = 0u;
		rc = npu_pci_scrub_vram(nd, priv, 0ULL, sz);
		for (u64 i = 0ULL; i < sz; ++i)
			if (g_vram[i] != 0u) bad_zero++;
		for (u64 i = sz; i < sz + 64ULL; ++i)
			if (g_vram[i] != 0x5Au) bad_tail++;
		CHECK("scrub_1m_plus_4128_two_batches",
		      rc == 0 &&
		      atomic64_read(&priv->scrub_batches) == 2 &&
		      atomic64_read(&priv->dma_table_reloads) == 2 &&
		      g_last_rd_tbl_n == 2u &&
		      g_last_rd_tbl[0].len == 4096u &&
		      g_last_rd_tbl[1].len == 32u &&
		      g_bad_desc_count == 0u &&
		      g_scrub_zero_page_mismatch == 0u &&
		      bad_zero == 0u && bad_tail == 0u);
	}
	/* 10B scrub rounds up to 16B and leaves byte 16..31 intact */
	memset(g_vram, 0x7E, 64u);
	reset_xfer_audit();
	g_verify_scrub_mode = 1;
	g_expected_zero_dma = (u64)priv->zero_dma;
	g_scrub_expected_vpos = 0ULL;
	rc = npu_pci_scrub_vram(nd, priv, 0ULL, 10ULL);
	{
		int ok16 = 1;
		for (u32 i = 0u; i < 16u; ++i) if (g_vram[i] != 0u) ok16 = 0;
		for (u32 i = 16u; i < 32u; ++i) if (g_vram[i] != 0x7Eu) ok16 = 0;
		CHECK("scrub_10b_rounds_to_16b_preserves_rest",
		      rc == 0 && g_last_rd_tbl_n == 1u && g_last_rd_tbl[0].len == 16u &&
		      g_last_rd_tbl[0].addr == (u64)priv->zero_dma && ok16);
	}
	g_verify_scrub_mode = 0;

	/* 4. 16 MiB SG transfer: table reloads == 16 (half of 32 at MAX_CHUNKS=128) for both H2C & C2H */
	{
		const u64 sz16m = 16ULL * 1024ULL * 1024ULL;
		struct npu_bo bo16m;
		struct npu_pci_bo_ext *ext;

		memset(&bo16m, 0, sizeof(bo16m));
		bo16m.nd = nd;
		bo16m.size = sz16m;
		bo16m.alloc_size = sz16m;
		bo16m.flags = NPU_BO_FLAG_HOST_RW;

		atomic64_set(&priv->scrub_batches, 0);
		atomic64_set(&priv->dma_table_reloads, 0);
		reset_xfer_audit();
		rc = npu_pci_bo_alloc(nd, &bo16m);
		CHECK("bo16m_alloc_scrubs_in_16_batches",
		      rc == 0 &&
		      atomic64_read(&priv->scrub_batches) == 16 &&
		      atomic64_read(&priv->dma_table_reloads) == 16 &&
		      g_bad_desc_count == 0u);

		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&bo16m));
		CHECK("bo16m_ext_present", ext != NULL && ext->n_pages == 4096u);
		if (!ext) { npu_pci_bo_free(nd, &bo16m); npu_pci_remove(&pdev); free(g_vram); return 1; }

		/* Zero-length run_dma edge cases */
		atomic64_set(&priv->dma_table_reloads, 0);
		CHECK("run_dma_zero_len_h2c_c2h_noop",
		      npu_pci_run_dma(nd, &bo16m, 0ULL, 0ULL, true) == 0 &&
		      npu_pci_run_dma(nd, &bo16m, 0ULL, 0ULL, false) == 0 &&
		      atomic64_read(&priv->dma_table_reloads) == 0);

		/* Populate first 2 MiB (512 pages) with deterministic pattern */
		for (u32 p = 0u; p < 512u; ++p) {
			for (u32 b = 0u; b < PAGE_SIZE; ++b)
				ext->pages[p]->data[b] = (u8)((p * 17u + b * 3u) ^ 0x5Au);
		}
		memset(g_vram, 0xCC, SIM_VRAM_REAL_BYTES);

		/* 16 MiB H2C */
		atomic64_set(&priv->dma_table_reloads, 0);
		priv->dma_max_transfer_bytes = 0ULL;
		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &bo16m, 0ULL, sz16m, true);
		{
			u32 mismatch = 0u;
			for (u32 p = 0u; p < 512u; ++p) {
				if (memcmp(g_vram + bo16m.dev_addr + (size_t)p * PAGE_SIZE,
					   ext->pages[p]->data, PAGE_SIZE) != 0)
					mismatch++;
			}
			CHECK("xfer_16m_h2c_reloads_16_halved_vs_128",
			      rc == 0 &&
			      atomic64_read(&priv->dma_table_reloads) == 16 &&
			      priv->dma_max_transfer_bytes == (256ULL * 4096ULL) &&
			      g_max_h2c_chunks == 256u &&
			      g_total_h2c_descs == 4096ULL &&
			      g_bad_desc_count == 0u &&
			      mismatch == 0u);
		}

		/* Flip VRAM first 2 MiB and run 16 MiB C2H */
		for (u32 i = 0u; i < SIM_VRAM_REAL_BYTES; ++i)
			g_vram[i] = (u8)(i * 7u + 0x33u);
		for (u32 p = 0u; p < 512u; ++p)
			memset(ext->pages[p]->data, 0x00, PAGE_SIZE);

		atomic64_set(&priv->dma_table_reloads, 0);
		priv->dma_max_transfer_bytes = 0ULL;
		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &bo16m, 0ULL, sz16m, false);
		{
			u32 mismatch = 0u;
			for (u32 p = 0u; p < 512u; ++p) {
				if (memcmp(ext->pages[p]->data,
					   g_vram + bo16m.dev_addr + (size_t)p * PAGE_SIZE,
					   PAGE_SIZE) != 0)
					mismatch++;
			}
			CHECK("xfer_16m_c2h_reloads_16_halved_vs_128",
			      rc == 0 &&
			      atomic64_read(&priv->dma_table_reloads) == 16 &&
			      priv->dma_max_transfer_bytes == (256ULL * 4096ULL) &&
			      g_max_c2h_chunks == 256u &&
			      g_total_c2h_descs == 4096ULL &&
			      g_bad_desc_count == 0u &&
			      mismatch == 0u);
		}

		npu_pci_bo_free(nd, &bo16m);
		g_pool_next_off = 0ULL; /* keep subsequent small BOs within 2 MiB real VRAM window */
	}

	/* 5. 4 KiB TLP boundary crossing split on non-4K-aligned coalesced SG segment */
	{
		struct npu_bo cbo;
		struct npu_pci_bo_ext *ext;

		memset(&cbo, 0, sizeof(cbo));
		cbo.nd = nd;
		cbo.size = 2u * PAGE_SIZE;
		cbo.alloc_size = 2u * PAGE_SIZE;
		cbo.flags = NPU_BO_FLAG_HOST_RW;

		g_force_coalesced_base = 0x30000800ULL; /* +2048 inside 4 KiB page -> splits 2048 + 4096 + 2048 */
		rc = npu_pci_bo_alloc(nd, &cbo);
		g_force_coalesced_base = 0ULL;
		CHECK("cross4k_bo_alloc_ok", rc == 0);
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&cbo));
		if (!ext) { npu_pci_bo_free(nd, &cbo); npu_pci_remove(&pdev); free(g_vram); return 1; }

		for (u32 p = 0u; p < 2u; ++p)
			for (u32 b = 0u; b < PAGE_SIZE; ++b)
				ext->pages[p]->data[b] = (u8)((p << 4) ^ (b & 0xFFu) ^ 0x91u);

		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &cbo, 0ULL, 2u * PAGE_SIZE, true);
		CHECK("cross4k_h2c_splits_2048_4096_2048",
		      rc == 0 && g_bad_desc_count == 0u && g_last_rd_tbl_n == 3u &&
		      g_last_rd_tbl[0].addr == 0x30000800ULL && g_last_rd_tbl[0].len == 2048u &&
		      g_last_rd_tbl[1].addr == 0x30001000ULL && g_last_rd_tbl[1].len == 4096u &&
		      g_last_rd_tbl[2].addr == 0x30002000ULL && g_last_rd_tbl[2].len == 2048u &&
		      memcmp(g_vram + cbo.dev_addr, ext->pages[0]->data, PAGE_SIZE) == 0 &&
		      memcmp(g_vram + cbo.dev_addr + PAGE_SIZE, ext->pages[1]->data, PAGE_SIZE) == 0);

		for (u32 i = 0u; i < 2u * PAGE_SIZE; ++i)
			g_vram[cbo.dev_addr + i] = (u8)(0xE1u ^ (i & 0xFFu));
		memset(ext->pages[0]->data, 0, PAGE_SIZE);
		memset(ext->pages[1]->data, 0, PAGE_SIZE);

		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &cbo, 0ULL, 2u * PAGE_SIZE, false);
		CHECK("cross4k_c2h_splits_2048_4096_2048",
		      rc == 0 && g_bad_desc_count == 0u && g_last_wr_tbl_n == 3u &&
		      g_last_wr_tbl[0].addr == 0x30000800ULL && g_last_wr_tbl[0].len == 2048u &&
		      g_last_wr_tbl[1].addr == 0x30001000ULL && g_last_wr_tbl[1].len == 4096u &&
		      g_last_wr_tbl[2].addr == 0x30002000ULL && g_last_wr_tbl[2].len == 2048u &&
		      memcmp(ext->pages[0]->data, g_vram + cbo.dev_addr, PAGE_SIZE) == 0 &&
		      memcmp(ext->pages[1]->data, g_vram + cbo.dev_addr + PAGE_SIZE, PAGE_SIZE) == 0);

		npu_pci_bo_free(nd, &cbo);
	}

	/* 6. Non-16B-aligned head + page-crossing middle + tail partial-beat handling */
	{
		struct npu_bo pbo;
		struct npu_pci_bo_ext *ext;
		const u64 off = 7ULL;
		const u64 len = PAGE_SIZE + 19ULL; /* [7, 4122): 9B head + 4096B middle + 10B tail */

		memset(&pbo, 0, sizeof(pbo));
		pbo.nd = nd;
		pbo.size = 2u * PAGE_SIZE;
		pbo.alloc_size = 2u * PAGE_SIZE;
		pbo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("partial_bo_alloc_ok", npu_pci_bo_alloc(nd, &pbo) == 0);
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&pbo));
		if (!ext) { npu_pci_bo_free(nd, &pbo); npu_pci_remove(&pdev); free(g_vram); return 1; }

		for (u32 i = 0u; i < 2u * PAGE_SIZE; ++i) {
			g_vram[pbo.dev_addr + i] = (u8)(0x80u ^ (i & 0x7Fu));
			ext->pages[i >> PAGE_SHIFT]->data[i & (PAGE_SIZE - 1u)] = (u8)(0x21u + (i & 0x3Fu));
		}

		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &pbo, off, len, true);
		{
			u32 bad = 0u;
			for (u32 i = 0u; i < 2u * PAGE_SIZE; ++i) {
				u8 exp = (i >= off && i < off + len) ?
					 (u8)(0x21u + (i & 0x3Fu)) : (u8)(0x80u ^ (i & 0x7Fu));
				if (g_vram[pbo.dev_addr + i] != exp)
					bad++;
			}
			CHECK("partial_head_mid_tail_h2c_exact",
			      rc == 0 && g_bad_desc_count == 0u && bad == 0u);
		}

		/* Poison host slice, update VRAM slice, run C2H */
		for (u32 i = (u32)off; i < (u32)(off + len); ++i) {
			ext->pages[i >> PAGE_SHIFT]->data[i & (PAGE_SIZE - 1u)] = 0x5Au;
			g_vram[pbo.dev_addr + i] = (u8)(0xD0u ^ (i & 0x1Fu));
		}
		reset_xfer_audit();
		rc = npu_pci_run_dma(nd, &pbo, off, len, false);
		{
			u32 bad = 0u;
			for (u32 i = 0u; i < 2u * PAGE_SIZE; ++i) {
				u8 exp = (i >= off && i < off + len) ?
					 (u8)(0xD0u ^ (i & 0x1Fu)) : (u8)(0x21u + (i & 0x3Fu));
				if (ext->pages[i >> PAGE_SHIFT]->data[i & (PAGE_SIZE - 1u)] != exp)
					bad++;
			}
			CHECK("partial_head_mid_tail_c2h_exact",
			      rc == 0 && g_bad_desc_count == 0u && bad == 0u);
		}

		/* Cross-16B-beat small partial [13, 19) and 1-byte [3, 4) */
		for (u32 i = 0u; i < 32u; ++i) {
			g_vram[pbo.dev_addr + i] = (u8)(0xA0u + i);
			ext->pages[0]->data[i]   = (u8)(0x10u + i);
		}
		CHECK("partial_cross_beat_13_6_h2c_ok", npu_pci_run_dma(nd, &pbo, 13ULL, 6ULL, true) == 0);
		{
			u32 bad = 0u;
			for (u32 i = 0u; i < 32u; ++i) {
				u8 exp = (i >= 13u && i < 19u) ? (u8)(0x10u + i) : (u8)(0xA0u + i);
				if (g_vram[pbo.dev_addr + i] != exp) bad++;
			}
			CHECK("partial_cross_beat_13_6_h2c_exact", bad == 0u);
		}
		ext->pages[0]->data[3] = 0xFEu;
		CHECK("partial_1byte_h2c_ok", npu_pci_run_dma(nd, &pbo, 3ULL, 1ULL, true) == 0);
		CHECK("partial_1byte_h2c_exact",
		      g_vram[pbo.dev_addr + 2u] == 0xA2u &&
		      g_vram[pbo.dev_addr + 3u] == 0xFEu &&
		      g_vram[pbo.dev_addr + 4u] == 0xA4u);

		npu_pci_bo_free(nd, &pbo);
	}

	/* 7. Scrub timeout and never-idle wedge recovery */
	{
		s64 before_batches = atomic64_read(&priv->scrub_batches);

		g_fail_h2c_tmo = 1;
		g_idle_delay_polls = 2;
		rc = npu_pci_scrub_vram(nd, priv, 0ULL, 4096ULL);
		g_fail_h2c_tmo = 0;
		CHECK("scrub_timeout_does_not_count_batch",
		      rc == -ETIMEDOUT && g_idle_delay_polls == 0 &&
		      atomic64_read(&priv->scrub_batches) == before_batches &&
		      !priv->hw_wedged);

		g_idle_delay_polls = 0x7fffffff;
		int cm0 = g_pci_clear_master_calls;
		rc = npu_pci_scrub_vram(nd, priv, 0ULL, 4096ULL);
		CHECK("scrub_never_idle_wedges_and_fences",
		      rc == -ETIMEDOUT && priv->hw_wedged &&
		      g_pci_clear_master_calls == cm0 + 1);

		g_idle_delay_polls = 0;
		atomic64_set(&priv->dma_table_reloads, 0);
		CHECK("scrub_after_wedge_returns_eio_no_reload",
		      npu_pci_scrub_vram(nd, priv, 0ULL, 4096ULL) == -EIO &&
		      atomic64_read(&priv->dma_table_reloads) == 0);
		priv->hw_wedged = false;
	}

	/* 8. 32-bit DMA mask rejection inside scrub_vram and run_dma */
	{
		dma_addr_t saved_zero = priv->zero_dma;
		priv->dma_addr_bits = 32u;
		priv->zero_dma = (dma_addr_t)0x100000000ULL;
		atomic64_set(&priv->dma_table_reloads, 0);
		CHECK("mask32_scrub_vram_runtime_rejects_above_4g",
		      npu_pci_scrub_vram(nd, priv, 0ULL, 4096ULL) == -EOVERFLOW &&
		      atomic64_read(&priv->dma_table_reloads) == 0);
		priv->zero_dma = saved_zero;

		struct npu_bo hi_bo;
		memset(&hi_bo, 0, sizeof(hi_bo));
		hi_bo.nd = nd; hi_bo.size = PAGE_SIZE; hi_bo.alloc_size = PAGE_SIZE;
		hi_bo.flags = NPU_BO_FLAG_HOST_RW;
		g_force_sg_dma_hi = 0x100000000ULL;
		CHECK("mask32_hi_bo_alloc_ok", npu_pci_bo_alloc(nd, &hi_bo) == 0);
		g_force_sg_dma_hi = 0ULL;
		CHECK("mask32_sg_above_4g_rejected",
		      npu_pci_run_dma(nd, &hi_bo, 0ULL, PAGE_SIZE, true) == -EOVERFLOW);
		npu_pci_bo_free(nd, &hi_bo);
		priv->dma_addr_bits = 64u;
	}

	/* 9. Clean remove() frees both 4 KiB coherent buffers with zero leaks */
	npu_pci_remove(&pdev);
	CHECK("remove_frees_both_4k_coherent_pages",
	      g_coherent_alloc_count == 2 && g_coherent_free_count == 2 &&
	      g_coherent_free_sizes[0] == PAGE_SIZE && g_coherent_free_sizes[1] == PAGE_SIZE);

	free(g_vram);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


class TestD18PCIeQuickWins(KernelHostTestBase):
    """D1.8 PCIe zero-RTL quick-win structural, parser, and kernel-shim tests."""

    def test_01_source_constants_and_uapi_untouched(self) -> None:
        defines = _parse_c_int_defines(_NPU_PCI_C)
        self.assertEqual(defines.get("NPU_PCI_DMA_MAX_CHUNKS"), 256)
        self.assertEqual(defines.get("NPU_PCI_DMA_4K_BOUNDARY"), 4096)

        pci_src = _NPU_PCI_C.read_text(encoding="utf-8")
        self.assertRegex(pci_src, r"#\s*define\s+NPU_PCI_ZERO_PAGE_SIZE\s+PAGE_SIZE\b")
        self.assertNotIn("NPU_PCI_ZERO_BUF_SIZE", pci_src)
        for counter in ("scrub_batches", "dma_table_reloads", "dma_max_transfer_bytes"):
            self.assertIn(counter, pci_src)

        uapi_src = _UAPI_H.read_text(encoding="utf-8")
        for internal_field in ("scrub_batches", "dma_table_reloads", "dma_max_transfer_bytes"):
            self.assertNotIn(internal_field, uapi_src)

    def test_02_gateware_table_depth_parser_positive_and_negative(self) -> None:
        self.assertEqual(_parse_verilog_int("9'h100"), 256)
        self.assertEqual(_parse_verilog_int("10'd512"), 512)
        self.assertEqual(_parse_verilog_int("9'b1_0000_0000"), 256)
        self.assertEqual(_parse_verilog_int("256"), 256)

        base = get_build_dir("test_d1_8_pcie_quick_wins")
        base.mkdir(parents=True, exist_ok=True)

        def _make_vlog(writer_fifo: str, writer_hi: int, reader_fifo: str, reader_hi: int) -> str:
            return (
                f"assign soc_dma_writer_table_self_syncfifo_writable = "
                f"(soc_dma_writer_table_self_level != {writer_fifo});\n"
                f"assign soc_dma_reader_table_self_syncfifo_writable = "
                f"(soc_dma_reader_table_self_level != {reader_fifo});\n"
                f"reg [91:0] storage_w[0:{writer_hi}];\n"
                f"reg [91:0] storage_r[0:{reader_hi}];\n"
                f"always @(posedge sys_clk) begin\n"
                f"    storage_w[soc_dma_writer_table_self_wrport_adr] <= din_w;\n"
                f"    storage_r[soc_dma_reader_table_self_wrport_adr] <= din_r;\n"
                f"end\n"
            )

        with tempfile.TemporaryDirectory(dir=str(base)) as tmp:
            gw = Path(tmp)
            (gw / "top.v").write_text(_make_vlog("9'h100", 255, "9'h100", 255), encoding="utf-8")
            self.assertEqual(
                _parse_gateware_pcie_dma_table_depths(gw),
                {"writer": 256, "reader": 256},
            )

            # Deeper table (512) is also parsed accurately.
            (gw / "top.v").write_text(_make_vlog("10'd512", 511, "10'h200", 511), encoding="utf-8")
            self.assertEqual(
                _parse_gateware_pcie_dma_table_depths(gw),
                {"writer": 512, "reader": 512},
            )

            # Shallow table (128) is parsed accurately so contract test catches <256.
            (gw / "top.v").write_text(_make_vlog("8'h80", 127, "8'h80", 127), encoding="utf-8")
            depths_128 = _parse_gateware_pcie_dma_table_depths(gw)
            self.assertEqual(depths_128, {"writer": 128, "reader": 128})
            self.assertLess(depths_128["writer"], 256)

            # Mismatched FIFO threshold vs backing memory depth fails loudly.
            (gw / "top.v").write_text(_make_vlog("9'h100", 127, "9'h100", 255), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "SyncFIFO depth"):
                _parse_gateware_pcie_dma_table_depths(gw)

            # Missing reader table fails loudly.
            (gw / "top.v").write_text(
                "assign soc_dma_writer_table_self_syncfifo_writable = "
                "(soc_dma_writer_table_self_level != 9'h100);\n"
                "reg [91:0] storage_w[0:255];\n"
                "storage_w[soc_dma_writer_table_self_wrport_adr] <= din_w;\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "reader"):
                _parse_gateware_pcie_dma_table_depths(gw)

    def test_03_npu_pci_quick_wins_asan_ubsan(self) -> None:
        out = self._build_run("d1_8_pci_quick_wins", D18_PCI_HARNESS_C)
        for expected in (
            "PASS probe_err_allocs_exact_two_4k_pages",
            "PASS probe_err_frees_exact_two_4k_pages",
            "PASS mask32_zero_page_above_4g_rejected",
            "PASS mask32_zero_page_straddle_4g_rejected",
            "PASS scrub_256m_batches_le_256",
            "PASS scrub_256m_max_xfer_1mib",
            "PASS scrub_256m_all_65536_descs_alias_single_zero_page",
            "PASS scrub_256m_first_2m_bytes_zeroed",
            "PASS bo16m_alloc_scrubs_in_16_batches",
            "PASS xfer_16m_h2c_reloads_16_halved_vs_128",
            "PASS xfer_16m_c2h_reloads_16_halved_vs_128",
            "PASS cross4k_h2c_splits_2048_4096_2048",
            "PASS cross4k_c2h_splits_2048_4096_2048",
            "PASS partial_head_mid_tail_h2c_exact",
            "PASS partial_head_mid_tail_c2h_exact",
            "PASS scrub_never_idle_wedges_and_fences",
            "PASS mask32_scrub_vram_runtime_rejects_above_4g",
            "PASS remove_frees_both_4k_coherent_pages",
        ):
            self.assertIn(expected, out)


if __name__ == "__main__":
    unittest.main()
