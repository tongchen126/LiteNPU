#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.11 + L1.5 tests: CommandRing v2 descriptor reuse, prebake cache key,
host staging instrumentation, and D1.10 async DMA gate record.

Host-only ASAN+UBSAN verification harnesses (no board or live PCIe device access):
  1. Real ``driver/common/litenpu_scheduler.c`` against a deterministic fake hardware
     backend controlling ``hw_rptr``, ``hw_completed_seq``, ``mem_sync64``, and
     ``REG_CMDQ_WPTR`` doorbell ordering:
       * Positive: repeated identical submits reuse prebaked descriptors once the
         prior ring slot is consumed (``ring_desc_reused`` increments,
         ``ring_rebuilds`` does not, output bytes bit-exact to full rebuild,
         ``mem_sync64`` strictly precedes ``REG_CMDQ_WPTR`` doorbell, wrap-around
         in-place reuse and ``KEEP_BASES`` steady-state reuse verified).
       * Negative (all 7 rejection axes force full rebuild):
           (1) unconsumed ring slot still in flight (never overwrites in-flight slots),
           (2) changed bindings base address / BO handle / BO generation,
           (3) changed ``graph_id`` / ``plan_generation``,
           (4) changed ``KEEP_BASES`` / submit ``flags``,
           (5) incremented ``reset_epoch`` (watchdog / soft reset),
           (6) changed ``ring_order``,
           (7) changed ``payload_hash`` (in-place desc or reloc mutation),
         plus sync failure aborting before doorbell.
  2. Real ``driver/kernel/core/npu_queue.c`` and ``driver/kernel/bus/npu_pci.c``
     compiled against the kernel API shim verifying kernel-level 6-field key
     validation (incl. ``(bo_handle, offset)`` changes, in-flight rejection,
     reset-epoch invalidation) and PCIe ``ring_h2c_bytes`` / ``staging_bytes`` /
     ``staging_reuse_hits`` counters with zero public UAPI layout changes.
  3. Formal ``D1.10`` async DMA gate record schema and path hygiene check.
  4. Freestanding ``rv32im`` compilation check for ``driver/common/litenpu_scheduler.c``
     confirming zero warnings and zero 64-bit software division symbols.

All artifacts stay under ``${LITENPU_BUILD_DIR:-build}``; zero hardcoded absolute paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

from litenpu.common import get_build_dir, get_tool_env
from litenpu.driver import (
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = Path(get_build_dir("verify", "stage1", "test_d1_11_ring_reuse"))


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    if cc:
        return shlex.split(cc)
    for cand in ("gcc", "cc", "clang"):
        found = shutil.which(cand)
        if found:
            return [found]
    raise RuntimeError("No C compiler found on PATH")


def _manifest_sources(var_name: str) -> list[Path]:
    var_re = re.compile(rf"^{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$")
    raw_entries: list[str] = []
    collecting = False
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not collecting:
            m = var_re.match(line)
            if m is None:
                continue
            collecting = True
            body = m.group(1)
        else:
            body = line
        continued = body.endswith("\\")
        if continued:
            body = body[:-1]
        raw_entries.extend(body.split())
        if not continued:
            break
    out: list[Path] = []
    for tok in raw_entries:
        p = Path(tok.replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR)))
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if p not in out:
            out.append(p)
    return out


SCHEDULER_REUSE_HARNESS_C = r'''/* Host ASAN+UBSAN harness: real driver/common/litenpu_scheduler.c ring reuse & safety. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_scheduler.c"

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) { printf("PASS %s\n", name); } \
    else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } \
} while (0)

/* ---- Controlled Fake Hardware CommandRing v2 Backend ---------------------------------------- */

#define FAKE_RING_MAX_SLOTS 1024u
#define FAKE_RING_MAX_BYTES (FAKE_RING_MAX_SLOTS * LP_HWD_BYTES)

typedef struct {
    uint32_t wptr;
    uint32_t rptr;
    uint32_t completed_seq;
    uint32_t ring_order;
    uint64_t ring_base;
    uint32_t perf_cycles;
    uint64_t now_us;
    uint32_t event_seq;
    uint32_t last_sync_seq;
    uint32_t last_doorbell_seq;
    uint32_t sync_calls;
    uint32_t doorbell_calls;
    uint32_t sync_order_violations;
    uint64_t total_synced_bytes;
    int      fail_next_sync;
    bool     auto_consume;
    uint8_t *ring_host_buf;
    uint8_t *ring_dev_buf;
    uint64_t ring_dev_addr;
    uint64_t ring_alloc_bytes;
} fake_hw_ctx_t;

static fake_hw_ctx_t g_hw;

static uint32_t fake_get_num_cores(void *bctx)
{
    (void)bctx;
    return 1u;
}

static int fake_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    (void)bctx;
    if (out == NULL || core_id != 0u) {
        return LITENPU_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->core_id             = 0u;
    out->abi_version         = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k              = 8u;
    out->lanes_n             = 8u;
    out->dma_bytes           = 16u;
    out->tile_m              = 16u;
    out->tile_n              = 16u;
    out->tile_k              = 16u;
    out->cmdq_fifo_depth     = 32u;
    out->max_ring_order      = (uint8_t)LITENPU_CMDQ_MAX_RING_ORDER;
    out->mem_is_device_local = 1u;
    out->phys_addr_bits      = 48u;
    out->feature_mask        = LITENPU_FEAT_FULL;
    out->dtype_mask          = 0x76u;
    out->vram_bytes          = 256ULL * 1024ULL * 1024ULL;
    out->onchip_bytes        = 65536ULL;
    return LITENPU_OK;
}

static uint32_t fake_reg_read32(void *bctx, uint32_t core_id, uint32_t off)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    (void)core_id;
    switch (off) {
    case LITENPU_REG_STATUS:
        return 0u;
    case LITENPU_REG_IRQ_STATUS:
        return 0u;
    case LITENPU_REG_CMDQ_STATUS:
        return (hw->rptr == hw->wptr) ? LITENPU_CMDQ_STATUS_IDLE : LITENPU_CMDQ_STATUS_BUSY;
    case LITENPU_REG_CMDQ_RPTR:
        return hw->rptr;
    case LITENPU_REG_CMDQ_COMPLETED_SEQ:
        return hw->completed_seq;
    case LITENPU_REG_PERF_CYCLES:
        return hw->perf_cycles;
    default:
        return 0u;
    }
}

static void fake_consume_all(fake_hw_ctx_t *hw)
{
    uint32_t ring_size = (1u << hw->ring_order);
    uint32_t ring_mask = ring_size - 1u;
    while (hw->rptr != hw->wptr) {
        uint32_t slot = hw->rptr & ring_mask;
        const litenpu_hw_tile_desc_t *d =
            (const litenpu_hw_tile_desc_t *)(const void *)(hw->ring_dev_buf + slot * LP_HWD_BYTES);
        if (lp_hwd_get_addr_space_cfg_irq_fence(d->addr_space_cfg) != 0u) {
            hw->completed_seq += 1u;
        }
        hw->rptr += 1u;
        hw->perf_cycles += 10u;
    }
}

static void fake_reg_write32(void *bctx, uint32_t core_id, uint32_t off, uint32_t val)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    (void)core_id;
    switch (off) {
    case LITENPU_REG_CMDQ_CTRL:
        if ((val & LITENPU_CMDQ_CTRL_ABORT) != 0u) {
            hw->wptr = 0u;
            hw->rptr = 0u;
        }
        break;
    case LITENPU_REG_CTRL:
        if ((val & LITENPU_CTRL_SOFT_RESET) != 0u) {
            hw->wptr = 0u;
            hw->rptr = 0u;
        }
        break;
    case LITENPU_REG_CMDQ_RING_BASE_LO:
        hw->ring_base = (hw->ring_base & 0xFFFFFFFF00000000ULL) | (uint64_t)val;
        break;
    case LITENPU_REG_CMDQ_RING_BASE_HI:
        hw->ring_base = (hw->ring_base & 0x00000000FFFFFFFFULL) | (((uint64_t)val) << 32);
        break;
    case LITENPU_REG_CMDQ_RING_ORDER:
        hw->ring_order = val;
        break;
    case LITENPU_REG_CMDQ_WPTR:
        if (val != 0u) {
            hw->event_seq += 1u;
            hw->last_doorbell_seq = hw->event_seq;
            hw->doorbell_calls += 1u;
            /* Sync MUST strictly precede every non-zero doorbell write! */
            if (hw->last_sync_seq == 0u || hw->last_sync_seq >= hw->last_doorbell_seq) {
                hw->sync_order_violations += 1u;
            }
        }
        hw->wptr = val;
        if (hw->auto_consume && val != 0u) {
            fake_consume_all(hw);
        }
        break;
    default:
        break;
    }
}

static int fake_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                            litenpu_dev_addr_t *dev_out, void **host_out)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    void *h = NULL;
    void *d = NULL;
    size_t eff_align = (align < 64u) ? 64u : (size_t)align;

    if (posix_memalign(&h, eff_align, (size_t)size) != 0) {
        return LITENPU_ERR_NO_MEM;
    }
    if (posix_memalign(&d, eff_align, (size_t)size) != 0) {
        free(h);
        return LITENPU_ERR_NO_MEM;
    }
    memset(h, 0, (size_t)size);
    memset(d, 0, (size_t)size);
    hw->ring_host_buf    = (uint8_t *)h;
    hw->ring_dev_buf     = (uint8_t *)d;
    hw->ring_dev_addr    = 0x10000000ULL;
    hw->ring_alloc_bytes = size;
    *dev_out  = hw->ring_dev_addr;
    *host_out = h;
    return LITENPU_OK;
}

static void fake_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
                            void *host_ptr, uint64_t size)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    (void)dev_addr;
    (void)size;
    if (host_ptr == hw->ring_host_buf) {
        free(hw->ring_host_buf);
        free(hw->ring_dev_buf);
        hw->ring_host_buf = NULL;
        hw->ring_dev_buf  = NULL;
    } else {
        free(host_ptr);
    }
}

static int fake_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                           void *host_ptr, uint64_t size, uint32_t dir)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    if (hw->fail_next_sync) {
        hw->fail_next_sync = 0;
        return LITENPU_ERR_IO;
    }
    hw->event_seq += 1u;
    hw->last_sync_seq = hw->event_seq;
    hw->sync_calls += 1u;
    hw->total_synced_bytes += size;
    if (dir == LITENPU_SYNC_TO_DEV && hw->ring_dev_buf != NULL &&
        dev_addr >= hw->ring_dev_addr &&
        (dev_addr - hw->ring_dev_addr) + size <= hw->ring_alloc_bytes) {
        uint64_t off = dev_addr - hw->ring_dev_addr;
        memcpy(hw->ring_dev_buf + off, host_ptr, (size_t)size);
    }
    return LITENPU_OK;
}

static uint64_t fake_now_us(void *bctx)
{
    fake_hw_ctx_t *hw = (fake_hw_ctx_t *)bctx;
    hw->now_us += 100ULL;
    return hw->now_us;
}

static const litenpu_backend_ops_t g_fake_ops = {
    "fake-d1-11",
    NULL,
    NULL,
    fake_get_num_cores,
    fake_get_core_topology,
    fake_reg_read32,
    fake_reg_write32,
    fake_mem_alloc64,
    fake_mem_free64,
    fake_mem_sync64,
    NULL,
    fake_now_us
};

static void make_tile_desc(litenpu_hw_tile_desc_t *d, uint32_t tag, uint32_t in_off, uint32_t out_off)
{
    memset(d, 0, sizeof(*d));
    d->in_base     = in_off;
    d->weight_base = 0x400u + tag * 0x40u;
    d->epi_base    = 0x800u + tag * 0x40u;
    d->out_base    = out_off;
    d->k_len       = 16u;
    d->tile_coord  = 16u | (tag << 16);
    /* TILE opcode = 0, space_in = 3 (INPUT), space_out = 4 (OUTPUT) */
    d->addr_space_cfg = lp_hwd_set_addr_space_cfg_opcode(0u, LP_HWD_DESC_OPCODE_TILE);
}

static void init_graph_3descs_1reloc(litenpu_cmd_graph_t *g,
                                     litenpu_hw_tile_desc_t descs[3],
                                     litenpu_graph_reloc_t relocs[1])
{
    memset(g, 0, sizeof(*g));
    make_tile_desc(&descs[0], 1u, 0x000u, 0x100u);
    memset(&descs[1], 0, sizeof(descs[1]));
    lp_reloc_binding_emit_set_base((uint32_t *)(void *)&descs[1], LP_HWD_SPACE_WEIGHTS, 0ULL, 0u);
    make_tile_desc(&descs[2], 2u, 0x200u, 0x300u);

    memset(&relocs[0], 0, sizeof(relocs[0]));
    relocs[0].desc_index = 1u;
    relocs[0].space_id   = LP_HWD_SPACE_WEIGHTS;
    relocs[0].irq_fence  = 0u;
    relocs[0].base_delta = 0x100000000ULL; /* >4 GiB sliding window delta */

    g->descs             = descs;
    g->num_descs         = 3u;
    g->max_descs         = 3u;
    g->relocs            = relocs;
    g->num_relocs        = 1u;
    g->max_relocs        = 1u;
    g->required_features = 0u;
    g->used_space_mask   = (1u << LP_HWD_SPACE_WEIGHTS) | (1u << LP_HWD_SPACE_OUTPUT);
    g->finalized         = true;
}

static void copy_dev_ring_slice(const fake_hw_ctx_t *hw, uint32_t start_wptr,
                                uint32_t count, litenpu_hw_tile_desc_t *out)
{
    uint32_t mask = (1u << hw->ring_order) - 1u;
    uint32_t i;
    for (i = 0u; i < count; ++i) {
        uint32_t slot = (start_wptr + i) & mask;
        memcpy(&out[i], hw->ring_dev_buf + slot * LP_HWD_BYTES, LP_HWD_BYTES);
    }
}

int main(void)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_t *dev = NULL;
    litenpu_cmd_graph_t g;
    litenpu_hw_tile_desc_t descs[3];
    litenpu_graph_reloc_t relocs[1];
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_fence_t f1, f2, f3;
    sched_ring_reuse_counters_t c;
    litenpu_hw_tile_desc_t snap1[8];
    litenpu_hw_tile_desc_t snap2[8];
    uint32_t emit_cnt;
    uint32_t prev_rebuilds;
    uint64_t prev_reused;
    int rc;

    /* 1. Default ring_order preserved (10 -> 1024 slots) & 64B descriptor wire size unchanged. */
    memset(&g_hw, 0, sizeof(g_hw));
    g_hw.auto_consume = false;
    litenpu_device_cfg_init_default(&cfg);
    rc = litenpu_open_with_backend(&g_fake_ops, &g_hw, false, &cfg, &dev);
    CHECK("open_default_ring_ok", rc == LITENPU_OK && dev != NULL);
    CHECK("default_ring_order_unchanged",
          dev->cores[0].ring_order == (uint8_t)LITENPU_CMDQ_DEFAULT_RING_ORDER &&
          dev->cores[0].ring_size == (1u << LITENPU_CMDQ_DEFAULT_RING_ORDER) &&
          sizeof(litenpu_hw_tile_desc_t) == 64u);
    litenpu_close(dev);
    dev = NULL;

    /* 2. Open with ring_order=5 (32 slots) to exercise both normal & wrap-around reuse. */
    memset(&g_hw, 0, sizeof(g_hw));
    g_hw.auto_consume = false;
    litenpu_device_cfg_init_default(&cfg);
    cfg.cmdq_ring_order = 5u;
    rc = litenpu_open_with_backend(&g_fake_ops, &g_hw, false, &cfg, &dev);
    CHECK("open_ring_order5_ok", rc == LITENPU_OK && dev != NULL && dev->cores[0].ring_order == 5u);

    init_graph_3descs_1reloc(&g, descs, relocs);
    litenpu_binding_init(&bt);
    litenpu_binding_set_addr(&bt, LP_HWD_SPACE_WEIGHTS, 0x20000000ULL);
    litenpu_binding_set_addr(&bt, LP_HWD_SPACE_OUTPUT,  0x30000000ULL);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    opts.flags = LITENPU_SUBMIT_FLAG_NONE;

    /* Positive 1: Submit 1 rebuilds (2 OP_SET_BASE + 3 descs = 5 descriptors, 1 reloc). */
    rc = litenpu_submit_graph(dev, &g, &bt, &opts, &f1);
    CHECK("pos_submit1_ok", rc == LITENPU_OK);
    emit_cnt = dev->cores[0].sw_wptr; /* 5 */
    CHECK("pos_submit1_emit_count", emit_cnt == 5u);
    CHECK("pos_submit1_sync_before_doorbell",
          g_hw.sync_order_violations == 0u &&
          g_hw.last_sync_seq < g_hw.last_doorbell_seq);
    CHECK("pos_submit1_counters",
          sched_ring_reuse_get_counters(dev, &c) &&
          c.ring_rebuilds == 1ULL &&
          c.ring_desc_reused == 0ULL &&
          c.ring_relocs_applied == 1ULL &&
          c.ring_h2c_bytes == (uint64_t)emit_cnt * 64ULL &&
          c.staging_reuse_hits == 0ULL &&
          c.staging_bytes == (uint64_t)emit_cnt * 64ULL);
    copy_dev_ring_slice(&g_hw, 0u, emit_cnt, snap1);

    /* Consume Submit 1 so ring slots [0..4] are fully consumed and fence retired. */
    fake_consume_all(&g_hw);
    CHECK("pos_submit1_poll_done", litenpu_poll(dev, f1) == LITENPU_POLL_DONE);

    /* Positive 2: Repeated identical Submit 2 hits reuse cache & emits bit-exact bytes! */
    {
        uint32_t s2_start = dev->cores[0].sw_wptr;
        uint32_t prev_sync_calls = g_hw.sync_calls;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &f2);
        CHECK("pos_submit2_reuse_ok", rc == LITENPU_OK);
        CHECK("pos_submit2_sync_before_doorbell",
              g_hw.sync_order_violations == 0u &&
              g_hw.sync_calls > prev_sync_calls &&
              g_hw.last_sync_seq < g_hw.last_doorbell_seq);
        CHECK("pos_submit2_counters_reused",
              sched_ring_reuse_get_counters(dev, &c) &&
              c.ring_rebuilds == 1ULL &&
              c.ring_desc_reused == (uint64_t)emit_cnt &&
              c.ring_relocs_applied == 1ULL &&
              c.ring_h2c_bytes == 2ULL * (uint64_t)emit_cnt * 64ULL &&
              c.staging_reuse_hits == 1ULL &&
              c.staging_bytes == 2ULL * (uint64_t)emit_cnt * 64ULL);
        copy_dev_ring_slice(&g_hw, s2_start, emit_cnt, snap2);
        CHECK("pos_submit2_bit_exact",
              memcmp(snap1, snap2, (size_t)emit_cnt * LP_HWD_BYTES) == 0);
    }

    /* Negative 1: UNCONSUMED ring slot still in flight (Submit 2 NOT consumed yet!). */
    {
        litenpu_hw_tile_desc_t inflight_before[8];
        litenpu_hw_tile_desc_t inflight_after[8];
        uint32_t b_start = dev->cores[0].sw_wptr - emit_cnt;
        uint32_t s3_start = dev->cores[0].sw_wptr;

        copy_dev_ring_slice(&g_hw, b_start, emit_cnt, inflight_before);
        CHECK("neg1_precondition_inflight", g_hw.rptr < dev->cores[0].sw_wptr);

        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &f3);
        CHECK("neg1_inflight_submit_ok", rc == LITENPU_OK);
        CHECK("neg1_inflight_rejected_reuse_forced_rebuild",
              sched_ring_reuse_get_counters(dev, &c) &&
              c.ring_rebuilds == 2ULL &&
              c.ring_desc_reused == (uint64_t)emit_cnt &&
              c.ring_relocs_applied == 2ULL &&
              c.staging_reuse_hits == 1ULL);
        /* Unconsumed slots of Submit 2 MUST NOT be overwritten! */
        copy_dev_ring_slice(&g_hw, b_start, emit_cnt, inflight_after);
        CHECK("neg1_inflight_slots_untouched",
              memcmp(inflight_before, inflight_after, (size_t)emit_cnt * LP_HWD_BYTES) == 0);
        copy_dev_ring_slice(&g_hw, s3_start, emit_cnt, snap2);
        CHECK("neg1_rebuilt_bytes_bit_exact",
              memcmp(snap1, snap2, (size_t)emit_cnt * LP_HWD_BYTES) == 0);
        CHECK("neg1_sync_before_doorbell", g_hw.sync_order_violations == 0u);

        fake_consume_all(&g_hw);
        CHECK("neg1_drain_f2_f3",
              litenpu_poll(dev, f2) == LITENPU_POLL_DONE &&
              litenpu_poll(dev, f3) == LITENPU_POLL_DONE);
    }

    /* Positive 3: Full wrap-around reuse across ring_size=32 (multiple wraps, bit-exact). */
    {
        uint32_t iter;
        uint64_t base_rebuilds;
        uint64_t base_reused;
        bool all_exact = true;

        sched_ring_reuse_get_counters(dev, &c);
        base_rebuilds = c.ring_rebuilds;
        base_reused   = c.ring_desc_reused;
        for (iter = 0u; iter < 10u; ++iter) {
            uint32_t w0 = dev->cores[0].sw_wptr;
            litenpu_fence_t fw;
            rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fw);
            if (rc != LITENPU_OK) {
                all_exact = false;
                break;
            }
            copy_dev_ring_slice(&g_hw, w0, emit_cnt, snap2);
            if (memcmp(snap1, snap2, (size_t)emit_cnt * LP_HWD_BYTES) != 0) {
                all_exact = false;
                break;
            }
            fake_consume_all(&g_hw);
            if (litenpu_poll(dev, fw) != LITENPU_POLL_DONE) {
                all_exact = false;
                break;
            }
        }
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("pos_wrap_around_10x_reuse_bit_exact",
              all_exact &&
              c.ring_rebuilds == base_rebuilds &&
              c.ring_desc_reused == base_reused + 10ULL * (uint64_t)emit_cnt &&
              g_hw.sync_order_violations == 0u);
    }

    /* Negative 2: Changed bindings base_addr / offset MUST reject reuse & rebuild. */
    {
        litenpu_binding_table_t bt2 = bt;
        litenpu_fence_t fb;
        uint32_t w0;

        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        litenpu_binding_set_addr(&bt2, LP_HWD_SPACE_OUTPUT, 0x30000040ULL); /* +64B offset */
        w0 = dev->cores[0].sw_wptr;
        rc = litenpu_submit_graph(dev, &g, &bt2, &opts, &fb);
        sched_ring_reuse_get_counters(dev, &c);
        copy_dev_ring_slice(&g_hw, w0, emit_cnt, snap2);
        CHECK("neg2_changed_bindings_offset_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused &&
              memcmp(snap1, snap2, (size_t)emit_cnt * LP_HWD_BYTES) != 0);
        fake_consume_all(&g_hw);
        CHECK("neg2_poll_done", litenpu_poll(dev, fb) == LITENPU_POLL_DONE);

        /* Also verify changing BO generation / BO handle on same dev_addr forces rebuild. */
        {
            litenpu_bo_t fake_bo1, fake_bo2;
            litenpu_binding_table_t bt_bo1, bt_bo2;
            sched_ring_reuse_key_t k1, k2, k3;

            memset(&fake_bo1, 0, sizeof(fake_bo1));
            memset(&fake_bo2, 0, sizeof(fake_bo2));
            fake_bo1.dev_addr = 0x30000040ULL; fake_bo1.size_bytes = 4096u; fake_bo1.generation = 1u;
            fake_bo2.dev_addr = 0x30000040ULL; fake_bo2.size_bytes = 4096u; fake_bo2.generation = 1u;
            litenpu_binding_init(&bt_bo1);
            litenpu_binding_set_addr(&bt_bo1, LP_HWD_SPACE_OUTPUT, fake_bo1.dev_addr);
            bt_bo1.bo_refs[LP_HWD_SPACE_OUTPUT] = &fake_bo1;
            bt_bo2 = bt_bo1;
            bt_bo2.bo_refs[LP_HWD_SPACE_OUTPUT] = &fake_bo2;

            sched_ring_reuse_build_key(&dev->cores[0], descs, 3u, &g, &bt_bo1, 0u, 0ULL, &k1);
            sched_ring_reuse_build_key(&dev->cores[0], descs, 3u, &g, &bt_bo2, 0u, 0ULL, &k2);
            fake_bo1.generation = 2u;
            sched_ring_reuse_build_key(&dev->cores[0], descs, 3u, &g, &bt_bo1, 0u, 0ULL, &k3);
            CHECK("neg2_bo_handle_and_generation_change_key",
                  !sched_ring_reuse_keys_equal(&k1, &k2) &&
                  !sched_ring_reuse_keys_equal(&k1, &k3) &&
                  k1.bindings_hash != k2.bindings_hash &&
                  k1.bindings_hash != k3.bindings_hash);
        }
    }

    /* Restore bt and prime cache before Negative 3..7. */
    {
        litenpu_fence_t fp;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fp);
        CHECK("reprime_bt_ok", rc == LITENPU_OK);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fp);
    }

    /* Negative 3: Changed plan_generation / graph_id MUST reject reuse & rebuild. */
    {
        litenpu_cmd_graph_t g_clone = g;
        litenpu_bo_t desc_bo;
        litenpu_fence_t fg1, fg2;

        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        /* 3a. Different graph handle (kernel_graph_handle / graph_id) with identical bytes. */
        g.kernel_graph_handle = 77u;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fg1);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg3a_changed_graph_id_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fg1);

        /* 3b. Changed desc_bo->generation (plan_generation) with identical bytes. */
        memset(&desc_bo, 0, sizeof(desc_bo));
        desc_bo.generation = 1u;
        g.desc_bo = &desc_bo;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fg1);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fg1);

        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        desc_bo.generation = 2u;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fg2);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg3b_changed_plan_generation_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fg2);

        /* 3c. Distinct graph object with identical bytes also changes graph_id. */
        g.desc_bo = NULL;
        g.kernel_graph_handle = 0u;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fg1);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fg1);
        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;
        rc = litenpu_submit_graph(dev, &g_clone, &bt, &opts, &fg2);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg3c_distinct_graph_obj_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fg2);
    }

    /* Negative 4 + Positive 4: Changed KEEP_BASES / flags MUST reject reuse; steady KEEP_BASES reuses! */
    {
        litenpu_submit_opts_t opts_kb = opts;
        litenpu_submit_opts_t opts_st = opts;
        litenpu_fence_t fk1, fk2, fk3, fk4;

        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fk1);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fk1);
        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        /* Toggle KEEP_BASES on -> elides OP_SET_BASE (3 descs instead of 5) -> MUST rebuild! */
        opts_kb.flags = LITENPU_SUBMIT_FLAG_KEEP_BASES;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts_kb, &fk2);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg4a_keep_bases_toggle_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fk2);

        /* Repeat with KEEP_BASES=1 -> steady-state reuse of 4-desc sequence
         * (`OUTPUT` OP_SET_BASE elided; `WEIGHTS` restored after >4GB inline reloc + 3 payload). */
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts_kb, &fk3);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("pos4_keep_bases_steady_state_reuses",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds &&
              c.ring_desc_reused == prev_reused + 4ULL);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fk3);

        /* Toggle SINGLE_TILE flag -> MUST rebuild! */
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;
        opts_st.flags = LITENPU_SUBMIT_FLAG_KEEP_BASES | LITENPU_SUBMIT_FLAG_SINGLE_TILE;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts_st, &fk4);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg4b_single_tile_flag_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fk4);
    }

    /* Negative 5: Incremented reset_epoch (watchdog / soft reset) MUST reject reuse & rebuild! */
    {
        litenpu_fence_t fr1, fr2;
        sched_ring_reuse_key_t k_before, k_after;

        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fr1);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fr1);
        CHECK("neg5_cached_key_present_before_reset",
              sched_ring_reuse_get_cached_key(dev, 0u, &k_before) &&
              k_before.reset_epoch == 0u);

        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        litenpu_dev_lock(dev);
        rc = litenpu_sched_reset_core_locked(dev, 0u, true, LITENPU_ERR_HAL_TIMEOUT, 0u, false);
        litenpu_dev_unlock(dev);
        CHECK("neg5_watchdog_reset_ok", rc == LITENPU_OK && dev->cores[0].reset_epoch == 1u);
        CHECK("neg5_cache_invalidated_on_reset",
              !sched_ring_reuse_get_cached_key(dev, 0u, &k_after));

        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fr2);
        sched_ring_reuse_get_counters(dev, &c);
        CHECK("neg5_post_reset_forces_rebuild",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused &&
              sched_ring_reuse_get_cached_key(dev, 0u, &k_after) &&
              k_after.reset_epoch == 1u);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fr2);

        /* Direct validator check: mismatched reset_epoch rejected even if entry->valid == 1. */
        {
            sched_ring_reuse_core_entry_t fake_ent;
            sched_ring_reuse_key_t k_mod = k_after;
            memset(&fake_ent, 0, sizeof(fake_ent));
            fake_ent.key                  = k_after;
            fake_ent.cached_ring_host     = dev->cores[0].ring_host;
            fake_ent.cached_ring_dev_addr = dev->cores[0].ring_dev_addr;
            fake_ent.cached_start_wptr    = 0u;
            fake_ent.cached_end_wptr      = emit_cnt;
            fake_ent.cached_emit_count    = emit_cnt;
            fake_ent.cached_target_seq    = dev->cores[0].hw_completed_seq;
            fake_ent.valid                = 1u;

            CHECK("neg5_validator_accepts_matching_epoch",
                  sched_ring_reuse_can_reuse(&dev->cores[0], &fake_ent, &k_after, emit_cnt));
            k_mod.reset_epoch += 1u;
            CHECK("neg5_validator_rejects_mismatched_epoch",
                  !sched_ring_reuse_can_reuse(&dev->cores[0], &fake_ent, &k_mod, emit_cnt));
        }
    }

    /* Negative 6: Changed ring_order MUST reject reuse & rebuild! */
    {
        sched_ring_reuse_key_t k_cur, k_ord;
        sched_ring_reuse_core_entry_t fake_ent;

        CHECK("neg6_get_cached_key", sched_ring_reuse_get_cached_key(dev, 0u, &k_cur));
        memset(&fake_ent, 0, sizeof(fake_ent));
        fake_ent.key                  = k_cur;
        fake_ent.cached_ring_host     = dev->cores[0].ring_host;
        fake_ent.cached_ring_dev_addr = dev->cores[0].ring_dev_addr;
        fake_ent.cached_start_wptr    = 0u;
        fake_ent.cached_end_wptr      = emit_cnt;
        fake_ent.cached_emit_count    = emit_cnt;
        fake_ent.cached_target_seq    = dev->cores[0].hw_completed_seq;
        fake_ent.valid                = 1u;

        k_ord = k_cur;
        k_ord.ring_order = (uint8_t)(k_cur.ring_order + 1u);
        CHECK("neg6_validator_rejects_changed_ring_order",
              !sched_ring_reuse_keys_equal(&k_cur, &k_ord) &&
              !sched_ring_reuse_can_reuse(&dev->cores[0], &fake_ent, &k_ord, emit_cnt));

        /* Also verify live submit rejects reuse if cached entry has a different ring_order. */
        {
            sched_ring_reuse_dev_slot_t *rslot = sched_ring_reuse_slot_get(dev, false, false);
            litenpu_fence_t fo;
            sched_ring_reuse_get_counters(dev, &c);
            prev_rebuilds = (uint32_t)c.ring_rebuilds;
            prev_reused   = c.ring_desc_reused;

            rslot->cores[0].key.ring_order = (uint8_t)(dev->cores[0].ring_order + 1u);
            rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fo);
            sched_ring_reuse_get_counters(dev, &c);
            CHECK("neg6_live_changed_ring_order_rebuilds",
                  rc == LITENPU_OK &&
                  c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
                  c.ring_desc_reused == prev_reused);
            fake_consume_all(&g_hw);
            (void)litenpu_poll(dev, fo);
        }
    }

    /* Negative 7: Changed payload_hash (in-place desc & reloc mutation) MUST reject reuse & rebuild! */
    {
        litenpu_fence_t fp1, fp2;
        uint32_t w0;

        sched_ring_reuse_get_counters(dev, &c);
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;

        /* 7a. Flip 1 bit in descs[2].out_base in place (same graph ptr, bindings, flags, epoch, order). */
        descs[2].out_base ^= 0x40u;
        w0 = dev->cores[0].sw_wptr;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fp1);
        sched_ring_reuse_get_counters(dev, &c);
        copy_dev_ring_slice(&g_hw, w0, emit_cnt, snap2);
        CHECK("neg7a_payload_desc_mutation_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused &&
              snap2[emit_cnt - 1u].out_base == descs[2].out_base);
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fp1);

        /* 7b. Mutate relocs[0].base_delta in place -> payload_hash changes -> rebuilds! */
        prev_rebuilds = (uint32_t)c.ring_rebuilds;
        prev_reused   = c.ring_desc_reused;
        relocs[0].base_delta += 0x1000ULL;
        w0 = dev->cores[0].sw_wptr;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &fp2);
        sched_ring_reuse_get_counters(dev, &c);
        copy_dev_ring_slice(&g_hw, w0, emit_cnt, snap2);
        CHECK("neg7b_payload_reloc_mutation_rebuilds",
              rc == LITENPU_OK &&
              c.ring_rebuilds == (uint64_t)prev_rebuilds + 1ULL &&
              c.ring_desc_reused == prev_reused &&
              snap2[3].in_base == (uint32_t)((0x20000000ULL + relocs[0].base_delta) & 0xFFFFFFFFULL));
        fake_consume_all(&g_hw);
        (void)litenpu_poll(dev, fp2);
    }

    /* Negative 8: Sync failure on reuse hit MUST abort BEFORE ringing hardware doorbell! */
    {
        uint32_t db_before = g_hw.doorbell_calls;
        uint32_t wptr_before = g_hw.wptr;
        litenpu_fence_t ffail;
        sched_ring_reuse_key_t k_tmp;

        g_hw.fail_next_sync = 1;
        rc = litenpu_submit_graph(dev, &g, &bt, &opts, &ffail);
        CHECK("neg8_sync_failure_no_doorbell",
              rc == LITENPU_ERR_IO &&
              g_hw.doorbell_calls == db_before &&
              g_hw.wptr == wptr_before &&
              !sched_ring_reuse_get_cached_key(dev, 0u, &k_tmp));
    }

    litenpu_close(dev);
    CHECK("cleanup_slot_released", !sched_ring_reuse_get_counters(dev, &c));
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
'''


KERNEL_QUEUE_REUSE_HARNESS_C = r'''/* Host ASAN+UBSAN harness: real driver/kernel/core/npu_queue.c reuse key & staging stats. */
#include "npu_queue.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } \
} while (0)

static u64 g_next_job_id = 1ULL;
static u32 g_submit_reset_epoch = 0u;
static int g_poll_result = LITENPU_POLL_DONE;
static u32 g_reg_writes;
static int g_prep_syncs;
static int g_finish_syncs;
static bool g_force_watchdog_reset;

static u32 kq_reg_read32(struct npu_dev *nd, u32 core_id, u32 off)
{ (void)nd; (void)core_id; (void)off; return 0u; }
static void kq_reg_write32(struct npu_dev *nd, u32 core_id, u32 off, u32 val)
{ (void)nd; (void)core_id; (void)off; (void)val; g_reg_writes++; }
static int kq_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{ (void)nd; (void)bo; (void)off; (void)len; (void)dir; g_prep_syncs++; return 0; }
static int kq_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{ (void)nd; (void)bo; (void)off; (void)len; (void)dir; g_finish_syncs++; return 0; }

static const struct npu_transport_ops g_kq_tr = {
    .name            = "kq-d1-11",
    .reg_read32      = kq_reg_read32,
    .reg_write32     = kq_reg_write32,
    .prep_for_device = kq_prep,
    .finish_for_cpu  = kq_finish,
};

static struct npu_dev g_nd;
static struct npu_file g_nf;
static struct npu_graph g_graph_a;
static struct npu_graph g_graph_b;
static struct npu_bo g_bo1;
static struct npu_bo g_bo2;
static litenpu_hw_tile_desc_t g_descs_a[4];
static litenpu_hw_tile_desc_t g_descs_b[4];
static litenpu_graph_reloc_t g_relocs_a[1];

void npu_file_put(struct npu_file *nf) { if (nf) nf->refcount.refcount--; }
void npu_bo_get(struct npu_bo *bo) { if (bo) bo->refcount.refcount++; }
void npu_bo_put(struct npu_bo *bo) { if (bo) bo->refcount.refcount--; }
struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 h, int *err_out)
{
    (void)nf;
    if (h == g_bo1.handle) { npu_bo_get(&g_bo1); *err_out = 0; return &g_bo1; }
    if (h == g_bo2.handle) { npu_bo_get(&g_bo2); *err_out = 0; return &g_bo2; }
    *err_out = -ENOENT;
    return NULL;
}
void npu_graph_put(struct npu_graph *g) { if (g) g->refcount.refcount--; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *err_out)
{
    (void)nf;
    if (h == g_graph_a.handle) { g_graph_a.refcount.refcount++; *err_out = 0; return &g_graph_a; }
    if (h == g_graph_b.handle) { g_graph_b.refcount.refcount++; *err_out = 0; return &g_graph_b; }
    *err_out = -ENOENT;
    return NULL;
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
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s)
{ (void)d; (void)s; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *h)
{ (void)d; (void)h; return LITENPU_ERR_BACKEND; }
uint32_t litenpu_get_num_cores(const litenpu_device_t *d) { (void)d; return 1u; }
int litenpu_get_core_caps(const litenpu_device_t *d, uint32_t c, litenpu_core_caps_t *o)
{ (void)d; (void)c; (void)o; return LITENPU_ERR_INVALID_ARG; }
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *d) { (void)d; return 5000u; }
int litenpu_sched_watchdog_poll(litenpu_device_t *d, uint32_t cid, bool *reset_out)
{
    (void)d; (void)cid;
    if (reset_out) *reset_out = g_force_watchdog_reset;
    if (g_force_watchdog_reset) {
        g_submit_reset_epoch++;
        g_force_watchdog_reset = false;
    }
    return LITENPU_OK;
}
int litenpu_sched_release_begin(litenpu_device_t *d) { (void)d; return LITENPU_OK; }
void litenpu_sched_release_fence_locked(litenpu_device_t *d, const litenpu_fence_t *f, u32 *m)
{ (void)d; (void)f; (void)m; }
void litenpu_sched_release_finish(litenpu_device_t *d, u32 m) { (void)d; (void)m; }

int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g,
                         const litenpu_binding_table_t *bt,
                         const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
    (void)d; (void)g; (void)bt; (void)o;
    memset(out, 0, sizeof(*out));
    out->core_id     = 0u;
    out->job_id      = g_next_job_id++;
    out->target_seq  = (u32)out->job_id;
    out->reset_epoch = g_submit_reset_epoch;
    return LITENPU_OK;
}

int litenpu_poll(litenpu_device_t *d, litenpu_fence_t fence)
{ (void)d; (void)fence; return g_poll_result; }
int litenpu_wait(litenpu_device_t *d, litenpu_fence_t fence, u32 tmo)
{ (void)d; (void)fence; (void)tmo; return LITENPU_OK; }

static int do_submit_and_opt_wait(u32 graph_h, u32 bo_h, u64 off, u32 flags, bool do_wait, u32 *fid_out)
{
    struct npu_space_binding b;
    struct npu_ioc_submit sub;
    int rc;

    memset(&b, 0, sizeof(b));
    b.space_id  = NPU_SPACE_OUTPUT;
    b.bo_handle = bo_h;
    b.offset    = off;
    b.flags     = NPU_BIND_READ | NPU_BIND_WRITE;

    memset(&sub, 0, sizeof(sub));
    sub.graph_handle = graph_h;
    sub.bindings_ptr = (u64)(uintptr_t)&b;
    sub.num_bindings = 1u;
    sub.flags        = flags;
    sub.repeat       = 1u;

    rc = (int)npu_ioctl_submit(&g_nf, (unsigned long)&sub);
    if (rc != 0)
        return rc;
    if (fid_out)
        *fid_out = sub.fence_id;
    if (do_wait) {
        struct npu_ioc_wait w;
        memset(&w, 0, sizeof(w));
        w.fence_id = sub.fence_id;
        w.timeout_ms = 100u;
        rc = (int)npu_ioctl_wait(&g_nf, (unsigned long)&w);
    }
    return rc;
}

int main(void)
{
    struct npu_queue_ring_reuse_stats st;
    u32 fid1 = 0u, fid2 = 0u;
    int rc;
    static int fake_ldev_sentinel;

    memset(&g_nd, 0, sizeof(g_nd));
    memset(&g_nf, 0, sizeof(g_nf));
    g_nd.transport = &g_kq_tr;
    g_nd.num_cores = 1u;
    g_nd.ldev = (litenpu_device_t *)(void *)&fake_ldev_sentinel;
    mutex_init(&g_nd.obj_lock);
    idr_init(&g_nd.fence_idr);
    spin_lock_init(&g_nd.irq_lock);
    init_waitqueue_head(&g_nd.irq_wq);
    INIT_LIST_HEAD(&g_nd.file_list);

    kref_init(&g_nf.refcount);
    g_nf.nd = &g_nd;
    INIT_LIST_HEAD(&g_nf.file_node);
    INIT_LIST_HEAD(&g_nf.bo_list);
    INIT_LIST_HEAD(&g_nf.graph_list);
    INIT_LIST_HEAD(&g_nf.fence_list);

    memset(&g_bo1, 0, sizeof(g_bo1));
    kref_init(&g_bo1.refcount);
    g_bo1.handle   = 11u;
    g_bo1.dev_addr = 0x40000000ULL;
    g_bo1.size     = 8192ULL;

    /* Distinct bo_handle=12 with SAME dev_addr tests handle-sensitivity! */
    memset(&g_bo2, 0, sizeof(g_bo2));
    kref_init(&g_bo2.refcount);
    g_bo2.handle   = 12u;
    g_bo2.dev_addr = 0x40000000ULL;
    g_bo2.size     = 8192ULL;

    memset(g_descs_a, 0x11, sizeof(g_descs_a));
    memcpy(g_descs_b, g_descs_a, sizeof(g_descs_b));
    memset(&g_relocs_a[0], 0, sizeof(g_relocs_a[0]));
    g_relocs_a[0].desc_index = 1u;
    g_relocs_a[0].space_id   = NPU_SPACE_OUTPUT;
    g_relocs_a[0].base_delta = 0x100ULL;

    memset(&g_graph_a, 0, sizeof(g_graph_a));
    kref_init(&g_graph_a.refcount);
    g_graph_a.handle = 1u;
    g_graph_a.num_descs = 4u;
    g_graph_a.num_relocs = 1u;
    g_graph_a.descs = g_descs_a;
    g_graph_a.relocs = g_relocs_a;
    g_graph_a.used_space_mask = (1u << NPU_SPACE_OUTPUT);
    g_graph_a.min_space_bytes[NPU_SPACE_OUTPUT] = 256ULL;

    memset(&g_graph_b, 0, sizeof(g_graph_b));
    kref_init(&g_graph_b.refcount);
    g_graph_b.handle = 2u;
    g_graph_b.num_descs = 4u;
    g_graph_b.num_relocs = 1u;
    g_graph_b.descs = g_descs_b;
    g_graph_b.relocs = g_relocs_a;
    g_graph_b.used_space_mask = (1u << NPU_SPACE_OUTPUT);
    g_graph_b.min_space_bytes[NPU_SPACE_OUTPUT] = 256ULL;

    npu_queue_reuse_reset_device(&g_nd, false);

    /* Positive: Submit 1 (miss) + wait + Submit 2 identical (HIT). */
    rc = do_submit_and_opt_wait(1u, 11u, 0ULL, 0u, true, &fid1);
    CHECK("kq_submit1_ok", rc == 0);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_submit1_rebuild_and_staging",
          st.ring_rebuilds == 1ULL && st.ring_desc_reused == 0ULL &&
          st.ring_relocs_applied == 1ULL && st.ring_h2c_bytes == 256ULL &&
          st.staging_bytes == 512ULL);

    rc = do_submit_and_opt_wait(1u, 11u, 0ULL, 0u, true, &fid2);
    CHECK("kq_submit2_identical_hits_reuse", rc == 0);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_submit2_counters",
          st.ring_rebuilds == 1ULL && st.ring_desc_reused == 4ULL &&
          st.ring_relocs_applied == 1ULL && st.ring_h2c_bytes == 512ULL &&
          st.staging_reuse_hits >= 1ULL);

    /* Negative 1: In-flight submit (without wait) MUST reject reuse. */
    rc = do_submit_and_opt_wait(1u, 11u, 0ULL, 0u, false, &fid1);
    CHECK("kq_neg1_first_inflight_ok", rc == 0);
    rc = do_submit_and_opt_wait(1u, 11u, 0ULL, 0u, false, &fid2);
    CHECK("kq_neg1_second_while_inflight_ok", rc == 0);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg1_inflight_rejected_reuse",
          st.ring_rebuilds == 2ULL && st.ring_desc_reused == 8ULL);
    /* Wait both fences to clear in-flight state. */
    {
        struct npu_ioc_wait w;
        memset(&w, 0, sizeof(w)); w.fence_id = fid1; w.timeout_ms = 100u;
        CHECK("kq_neg1_wait1", npu_ioctl_wait(&g_nf, (unsigned long)&w) == 0);
        memset(&w, 0, sizeof(w)); w.fence_id = fid2; w.timeout_ms = 100u;
        CHECK("kq_neg1_wait2", npu_ioctl_wait(&g_nf, (unsigned long)&w) == 0);
    }

    /* Negative 2a: Different bo_handle with SAME dev_addr MUST reject reuse! */
    rc = do_submit_and_opt_wait(1u, 12u, 0ULL, 0u, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg2a_diff_bo_handle_rebuilds", rc == 0 && st.ring_rebuilds == 3ULL);

    /* Negative 2b: Different binding offset on same bo_handle MUST reject reuse! */
    rc = do_submit_and_opt_wait(1u, 12u, 64ULL, 0u, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg2b_diff_offset_rebuilds", rc == 0 && st.ring_rebuilds == 4ULL);

    /* Negative 3: Different graph_handle (graph_id) with identical desc bytes MUST rebuild! */
    rc = do_submit_and_opt_wait(2u, 12u, 64ULL, 0u, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg3_diff_graph_id_rebuilds", rc == 0 && st.ring_rebuilds == 5ULL);

    /* Negative 4: Changed KEEP_BASES flag MUST reject reuse! */
    rc = do_submit_and_opt_wait(2u, 12u, 64ULL, NPU_SUBMIT_FLAG_KEEP_BASES, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg4_diff_keep_bases_rebuilds", rc == 0 && st.ring_rebuilds == 6ULL);

    /* Negative 5: Soft reset & watchdog reset increment reset_epoch -> MUST rebuild! */
    CHECK("kq_neg5_soft_reset_guarded",
          npu_core_cycles_guarded_reg_write(&g_nd, 0u, LITENPU_REG_CTRL, LITENPU_CTRL_SOFT_RESET));
    rc = do_submit_and_opt_wait(2u, 12u, 64ULL, NPU_SUBMIT_FLAG_KEEP_BASES, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg5a_soft_reset_forces_rebuild", rc == 0 && st.ring_rebuilds == 7ULL);

    g_force_watchdog_reset = true;
    npu_check_progress_watchdog(&g_nd, 0u);
    rc = do_submit_and_opt_wait(2u, 12u, 64ULL, NPU_SUBMIT_FLAG_KEEP_BASES, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg5b_watchdog_reset_forces_rebuild", rc == 0 && st.ring_rebuilds == 8ULL);

    /* Negative 6: Changed ring_order rejects reuse in key validator. */
    {
        struct npu_queue_ring_reuse_key k1, k2;
        struct npu_queue_ring_reuse_core_state cs;

        npu_queue_ring_reuse_build_key(&g_graph_b, NULL, 0u, NULL, 0u, 1u, 10u, 7ULL, &k1);
        npu_queue_ring_reuse_build_key(&g_graph_b, NULL, 0u, NULL, 0u, 1u, 11u, 7ULL, &k2);
        memset(&cs, 0, sizeof(cs));
        cs.key = k1; cs.valid = true; cs.inflight = false;
        CHECK("kq_neg6_ring_order_rejects",
              npu_queue_ring_reuse_can_reuse(&cs, &k1) &&
              !npu_queue_ring_reuse_can_reuse(&cs, &k2));

        /* Also verify explicit plan_generation change rejects reuse. */
        npu_queue_ring_reuse_build_key(&g_graph_b, NULL, 0u, NULL, 0u, 1u, 10u, 8ULL, &k2);
        CHECK("kq_neg3b_plan_gen_rejects", !npu_queue_ring_reuse_can_reuse(&cs, &k2));
    }

    /* Negative 7: Changed payload_hash (in-place desc mutation) MUST rebuild! */
    g_descs_b[0].out_base ^= 0x80u;
    rc = do_submit_and_opt_wait(2u, 12u, 64ULL, NPU_SUBMIT_FLAG_KEEP_BASES, true, &fid1);
    npu_queue_get_ring_reuse_stats(&g_nd, &st);
    CHECK("kq_neg7_payload_hash_mutation_rebuilds", rc == 0 && st.ring_rebuilds == 9ULL);

    npu_queue_reuse_reset_device(&g_nd, true);
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
'''


PCI_STAGING_STATS_HARNESS_C = r'''/* Host ASAN+UBSAN harness: real driver/kernel/bus/npu_pci.c staging & ring_h2c counters. */
#include "bus/npu_pci.c"

bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
                                       u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s (line %d)\n", name, __LINE__); g_fail++; } \
} while (0)

static u32 g_bar0[NPU_PCI_BAR0_MAP_SIZE / 4u];
static u64 g_pool_off;
static irqreturn_t (*g_isr)(int, void *);
static void *g_isr_dev;
static struct npu_dev *g_nd;

int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; }
unsigned long pci_resource_flags(struct pci_dev *p, int b) { (void)p; (void)b; return IORESOURCE_MEM; }
resource_size_t pci_resource_len(struct pci_dev *p, int b) { (void)p; (void)b; return NPU_PCI_BAR0_MAP_SIZE; }
int pci_request_region(struct pci_dev *p, int b, const char *n) { (void)p; (void)b; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int b) { (void)p; (void)b; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p) { (void)p; }
int pci_read_config_word(const struct pci_dev *p, int w, u16 *v) { (void)p; (void)w; *v = 0x0006u; return 0; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return 1; }
void __iomem *pci_iomap(struct pci_dev *p, int b, unsigned long l) { (void)p; (void)b; (void)l; return g_bar0; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
void pci_set_drvdata(struct pci_dev *p, void *d) { p->dev.drvdata = d; }
void *pci_get_drvdata(struct pci_dev *p) { return p->dev.drvdata; }
const char *pci_name(const struct pci_dev *p) { (void)p; return "0000:1f:00.0"; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int a, unsigned int b, unsigned int f)
{ (void)p; (void)a; (void)b; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int n) { (void)p; (void)n; return 1; }
int request_irq(unsigned int i, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *d)
{ (void)i; (void)f; (void)n; g_isr = h; g_isr_dev = d; return 0; }
void free_irq(unsigned int i, void *d) { (void)i; (void)d; g_isr = NULL; g_isr_dev = NULL; }
unsigned long wait_for_completion_timeout(struct completion *c, unsigned long t)
{ (void)t; return c->done ? 1UL : 0UL; }
struct page *alloc_page(gfp_t gfp) { (void)gfp; return (struct page *)calloc(1, sizeof(struct page)); }
void __free_page(struct page *p) { free(p); }
void *kmap_local_page(struct page *p) { return p->data; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }
void *vmap(struct page **pages, unsigned int n, unsigned long f, unsigned long prot)
{ (void)f; (void)prot; return (pages && n > 0u) ? calloc(n, PAGE_SIZE) : NULL; }
void vunmap(const void *a) { free((void *)a); }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n)
{ (void)v; (void)p; (void)n; return 0; }
int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages, unsigned int n,
                              unsigned int off, unsigned long size, gfp_t gfp)
{
    struct scatterlist *sgl;
    unsigned int i;
    (void)off; (void)size; (void)gfp;
    sgl = (struct scatterlist *)calloc(n, sizeof(*sgl));
    if (!sgl)
        return -ENOMEM;
    for (i = 0u; i < n; ++i) {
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

u32 ioread32(const void __iomem *addr)
{
    uintptr_t off = (uintptr_t)addr - (uintptr_t)g_bar0;
    if (off >= NPU_PCI_BAR0_MAP_SIZE)
        return 0xFFFFFFFFu;
    if (off == NPU_PCI_DMA0_READER_ENABLE || off == NPU_PCI_DMA0_WRITER_ENABLE)
        return NPU_PCI_DMA0_ENABLE_IDLE;
    return g_bar0[off / 4u];
}

void iowrite32(u32 val, void __iomem *addr)
{
    uintptr_t off = (uintptr_t)addr - (uintptr_t)g_bar0;
    if (off >= NPU_PCI_BAR0_MAP_SIZE)
        return;
    g_bar0[off / 4u] = val;
    if (off == NPU_PCI_MSI_CLEAR)
        g_bar0[NPU_PCI_MSI_VECTOR / 4u] &= ~val;
    if (off == NPU_PCI_DMA0_READER_ENABLE && (val & NPU_PCI_DMA0_ENABLE_EN)) {
        g_bar0[NPU_PCI_VDMA_H2C_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
        g_bar0[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 1);
        if (g_isr) g_isr(1, g_isr_dev);
    }
    if (off == NPU_PCI_VDMA_C2H_CTRL && (val & NPU_PCI_VDMA_CTRL_START)) {
        g_bar0[NPU_PCI_VDMA_C2H_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
        g_bar0[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 2);
        if (g_isr) g_isr(1, g_isr_dev);
    }
}

void *dma_alloc_coherent(struct device *dev, size_t sz, dma_addr_t *h, gfp_t g)
{
    void *p = NULL;
    (void)dev; (void)g;
    if (posix_memalign(&p, PAGE_SIZE, sz) != 0)
        return NULL;
    memset(p, 0, sz);
    *h = (dma_addr_t)0x10000000ULL;
    return p;
}
void dma_free_coherent(struct device *dev, size_t sz, void *p, dma_addr_t h)
{ (void)dev; (void)sz; (void)h; free(p); }
int dma_set_mask_and_coherent(struct device *dev, u64 m) { (void)dev; (void)m; return 0; }
int dma_map_sgtable(struct device *dev, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
    unsigned int i;
    u64 addr = 0x20000000ULL;
    (void)dev; (void)dir; (void)a;
    for (i = 0u; i < sgt->orig_nents; ++i) {
        sgt->sgl[i].dma_address = (dma_addr_t)addr;
        sgt->sgl[i].dma_length  = sgt->sgl[i].length;
        addr += PAGE_SIZE;
    }
    sgt->nents = sgt->orig_nents;
    return 0;
}
void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{ (void)dev; (void)sgt; (void)dir; (void)a; }
void dma_sync_sg_for_device(struct device *dev, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)dev; (void)sg; (void)n; (void)dir; }
void dma_sync_sg_for_cpu(struct device *dev, struct scatterlist *sg, int n, enum dma_data_direction dir)
{ (void)dev; (void)sg; (void)n; (void)dir; }

struct npu_dev *npu_dev_alloc(struct device *dev)
{
    struct npu_dev *nd = kzalloc(sizeof(*nd), GFP_KERNEL);
    if (nd) { kref_init(&nd->refcount); nd->dev = dev; }
    return nd;
}
void npu_dev_put(struct npu_dev *nd)
{
    if (!nd) return;
    if (nd->transport && nd->transport->dev_release)
        nd->transport->dev_release(nd);
    kfree(nd);
}
int npu_core_register(struct npu_dev *nd) { g_nd = nd; return 0; }
void npu_core_unregister(struct npu_dev *nd) { WRITE_ONCE(nd->unregistered, true); }
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }

int npu_pool_alloc_region(struct npu_dev *nd, u64 size, u64 align,
                          u64 *off_out, u64 *phys_out, u64 *dev_out, void **kv_out)
{
    u64 off = ALIGN(g_pool_off, align ? align : 64ULL);
    (void)nd;
    g_pool_off = off + ALIGN(size, 64ULL);
    *off_out  = off;
    *phys_out = off;
    *dev_out  = off;
    if (kv_out) *kv_out = NULL;
    return 0;
}
void npu_pool_free_region(struct npu_dev *nd, u64 off) { (void)nd; (void)off; }

int main(void)
{
    struct pci_dev pdev;
    struct pci_device_id id;
    struct npu_bo bo_ring;
    struct npu_bo bo_data;
    struct npu_pci_staging_stats st;
    int rc;

    memset(&pdev, 0, sizeof(pdev));
    memset(&id, 0, sizeof(id));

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
        LITENPU_TOPOLOGY_MEM_LOCAL_BIT | (48u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
    g_bar0[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_LO) / 4u] = 64u * 1024u * 1024u;

    rc = npu_pci_probe(&pdev, &id);
    CHECK("pci_probe_ok", rc == 0 && g_nd != NULL);

    /* Allocate 1 RING_HINT BO and 1 normal host-visible staging BO. */
    memset(&bo_ring, 0, sizeof(bo_ring));
    bo_ring.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT;
    bo_ring.size = 4096ULL;
    bo_ring.alloc_size = 4096ULL;
    CHECK("pci_alloc_ring_bo", npu_pci_bo_alloc(g_nd, &bo_ring) == 0);

    memset(&bo_data, 0, sizeof(bo_data));
    bo_data.flags = NPU_BO_FLAG_HOST_RW;
    bo_data.size = 4096ULL;
    bo_data.alloc_size = 4096ULL;
    CHECK("pci_alloc_data_bo", npu_pci_bo_alloc(g_nd, &bo_data) == 0);

    /* Initial counters are 0 before any staging/ring sync (scrub does not count as ring H2C). */
    npu_pci_get_staging_stats(g_nd, &st);
    CHECK("pci_initial_stats_zero",
          st.ring_h2c_bytes == 0ULL &&
          st.staging_reuse_hits == 0ULL &&
          st.staging_bytes == 0ULL &&
          st.scrub_batches == 2ULL);

    /* First ring H2C sync (320B = 5 descs): ring_h2c_bytes=320, staging_bytes=320, reuse_hits=0. */
    CHECK("pci_ring_sync1", npu_pci_prep_for_device(g_nd, &bo_ring, 0ULL, 320ULL, LITENPU_SYNC_TO_DEV) == 0);
    npu_pci_get_staging_stats(g_nd, &st);
    CHECK("pci_ring_sync1_stats",
          st.ring_h2c_bytes == 320ULL &&
          st.staging_bytes == 320ULL &&
          st.staging_reuse_hits == 0ULL);

    /* Second ring H2C sync reusing same mapped ring BO: reuse_hits increments to 1! */
    CHECK("pci_ring_sync2", npu_pci_prep_for_device(g_nd, &bo_ring, 320ULL, 320ULL, LITENPU_SYNC_TO_DEV) == 0);
    npu_pci_get_staging_stats(g_nd, &st);
    CHECK("pci_ring_sync2_stats",
          st.ring_h2c_bytes == 640ULL &&
          st.staging_bytes == 640ULL &&
          st.staging_reuse_hits == 1ULL);

    /* Normal data BO H2C + C2H: staging_bytes advances, ring_h2c_bytes unchanged, reuse_hits increments! */
    CHECK("pci_data_sync1", npu_pci_prep_for_device(g_nd, &bo_data, 0ULL, 1024ULL, LITENPU_SYNC_TO_DEV) == 0);
    CHECK("pci_data_sync2", npu_pci_finish_for_cpu(g_nd, &bo_data, 0ULL, 1024ULL, LITENPU_SYNC_FROM_DEV) == 0);
    npu_pci_get_staging_stats(g_nd, &st);
    CHECK("pci_data_sync_stats",
          st.ring_h2c_bytes == 640ULL &&
          st.staging_bytes == 2688ULL &&
          st.staging_reuse_hits == 2ULL);

    npu_pci_bo_free(g_nd, &bo_data);
    npu_pci_bo_free(g_nd, &bo_ring);
    npu_pci_remove(&pdev);
    printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
    return g_fail ? 1 : 0;
}
'''


class TestD111RingReuse(KernelHostTestBase):
    def test_01_scheduler_ring_reuse_positive_and_negative_asan(self) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        src = _WORK_DIR / "sched_ring_reuse_harness.c"
        exe = _WORK_DIR / "sched_ring_reuse_harness"
        src.write_text(SCHEDULER_REUSE_HARNESS_C, encoding="utf-8")

        shared = [
            p for p in _manifest_sources("LITENPU_DRIVER_KERNEL_SHARED_SRCS")
            if p.name != "litenpu_scheduler.c"
        ]
        shared.append(Path(get_driver_common_dir()) / "litenpu_pool.c")

        cmd = [
            *_find_cc(),
            "-std=c99",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-DLITENPU_FREESTANDING=1",
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
            str(src),
            *[str(p) for p in shared],
            "-o",
            str(exe),
        ]
        comp = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=60, check=False
        )
        self.assertEqual(
            comp.returncode, 0,
            f"scheduler reuse harness compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(exe)], cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=60, check=False
        )
        self.assertEqual(
            run.returncode, 0,
            f"scheduler reuse harness failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("RESULT OK", run.stdout)
        for name in (
            "open_default_ring_ok",
            "default_ring_order_unchanged",
            "open_ring_order5_ok",
            "pos_submit1_ok",
            "pos_submit1_emit_count",
            "pos_submit1_sync_before_doorbell",
            "pos_submit1_counters",
            "pos_submit1_poll_done",
            "pos_submit2_reuse_ok",
            "pos_submit2_sync_before_doorbell",
            "pos_submit2_counters_reused",
            "pos_submit2_bit_exact",
            "neg1_inflight_rejected_reuse_forced_rebuild",
            "neg1_inflight_slots_untouched",
            "neg1_rebuilt_bytes_bit_exact",
            "neg1_sync_before_doorbell",
            "pos_wrap_around_10x_reuse_bit_exact",
            "neg2_changed_bindings_offset_rebuilds",
            "neg2_bo_handle_and_generation_change_key",
            "neg3a_changed_graph_id_rebuilds",
            "neg3b_changed_plan_generation_rebuilds",
            "neg3c_distinct_graph_obj_rebuilds",
            "neg4a_keep_bases_toggle_rebuilds",
            "pos4_keep_bases_steady_state_reuses",
            "neg4b_single_tile_flag_rebuilds",
            "neg5_watchdog_reset_ok",
            "neg5_cache_invalidated_on_reset",
            "neg5_post_reset_forces_rebuild",
            "neg5_validator_accepts_matching_epoch",
            "neg5_validator_rejects_mismatched_epoch",
            "neg6_validator_rejects_changed_ring_order",
            "neg6_live_changed_ring_order_rebuilds",
            "neg7a_payload_desc_mutation_rebuilds",
            "neg7b_payload_reloc_mutation_rebuilds",
            "neg8_sync_failure_no_doorbell",
            "cleanup_slot_released",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", run.stdout)

    def test_02_kernel_queue_reuse_key_and_staging_asan(self) -> None:
        out = self._build_run("d1_11_kernel_queue_reuse", KERNEL_QUEUE_REUSE_HARNESS_C)
        for name in (
            "kq_submit1_ok",
            "kq_submit1_rebuild_and_staging",
            "kq_submit2_identical_hits_reuse",
            "kq_submit2_counters",
            "kq_neg1_inflight_rejected_reuse",
            "kq_neg2a_diff_bo_handle_rebuilds",
            "kq_neg2b_diff_offset_rebuilds",
            "kq_neg3_diff_graph_id_rebuilds",
            "kq_neg3b_plan_gen_rejects",
            "kq_neg4_diff_keep_bases_rebuilds",
            "kq_neg5a_soft_reset_forces_rebuild",
            "kq_neg5b_watchdog_reset_forces_rebuild",
            "kq_neg6_ring_order_rejects",
            "kq_neg7_payload_hash_mutation_rebuilds",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)

    def test_03_pci_ring_h2c_and_staging_reuse_stats_asan(self) -> None:
        out = self._build_run("d1_11_pci_staging_stats", PCI_STAGING_STATS_HARNESS_C)
        for name in (
            "pci_probe_ok",
            "pci_alloc_ring_bo",
            "pci_alloc_data_bo",
            "pci_initial_stats_zero",
            "pci_ring_sync1_stats",
            "pci_ring_sync2_stats",
            "pci_data_sync_stats",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)

    def test_04_d1_10_async_dma_gate_record(self) -> None:
        gate_path = Path(get_build_dir("verify", "stage1", "d1_10_async_dma_gate.json"))
        self.assertTrue(gate_path.is_file(), f"Missing D1.10 gate record: {gate_path}")
        raw = gate_path.read_text(encoding="utf-8")
        data = json.loads(raw)

        def _assert_no_abs_paths(obj: object) -> None:
            if isinstance(obj, str):
                self.assertFalse(
                    obj.startswith("/"),
                    f"Hardcoded absolute path found in gate record: {obj!r}",
                )
            elif isinstance(obj, list):
                for item in obj:
                    _assert_no_abs_paths(item)
            elif isinstance(obj, dict):
                for val in obj.values():
                    _assert_no_abs_paths(val)

        _assert_no_abs_paths(data)
        self.assertEqual(data.get("stage"), "stage1")
        self.assertEqual(data.get("wp"), "D1.10")
        self.assertEqual(data.get("decision"), "NOT_TRIGGERED")
        self.assertEqual(data.get("gate_status"), "DEFERRED")
        self.assertIs(data.get("required_for_g1_exit"), False)
        trig = data.get("trigger_criteria", {})
        self.assertEqual(trig.get("min_overlap_gain_pct"), 10.0)
        self.assertIs(trig.get("dual_context_microbench_triggered"), False)
        ret = data.get("retained_production_path", {})
        self.assertIn("h2c_lock", ret.get("lock_ordering_preserved", ""))
        self.assertIn("c2h_lock", ret.get("lock_ordering_preserved", ""))

    def test_05_scheduler_rv32_freestanding_clean(self) -> None:
        env = get_tool_env()
        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        if not rv_gcc or not rv_nm:
            self.skipTest("riscv64-unknown-elf-gcc/nm not available on PATH")
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        obj = _WORK_DIR / "litenpu_scheduler_rv32.o"
        cmd = [
            rv_gcc,
            "-march=rv32im",
            "-mabi=ilp32",
            "-std=c99",
            "-Os",
            "-ffreestanding",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DLITENPU_FREESTANDING=1",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
            "-c",
            str(Path(get_driver_common_dir()) / "litenpu_scheduler.c"),
            "-o",
            str(obj),
        ]
        comp = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=60, check=False
        )
        self.assertEqual(
            comp.returncode, 0,
            f"RV32 freestanding compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        nm = subprocess.run(
            [rv_nm, "-u", str(obj)],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(nm.returncode, 0, nm.stderr)
        for forbidden in ("__udivdi3", "__umoddi3", "__divdi3", "__moddi3"):
            self.assertNotIn(forbidden, nm.stdout, f"RV32 libgcc 64-bit div helper leaked: {forbidden}")


if __name__ == "__main__":
    unittest.main()
