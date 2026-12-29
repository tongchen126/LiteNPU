#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 5 B-11 kernel-profile consistency and kernel UAPI host regression tests.

Two focused host harnesses are compiled under ``build/refactor/P5/FIX_B11_KERNEL/``:

1. ``kernel_shared_policy_probe.c`` is compiled twice from the *same* probe source:
   * ``policy_host``: the canonical ``driver/sources.mk`` kernel-shared scheduler/BO
     subset in hosted user/mock mode;
   * ``policy_kernel``: the same sources with ``__KERNEL__`` + the exact kernel
     Kbuild profile defines, using the kernel API shim and the mock CSR backend as
     the fake kernel hardware backend.
   Identical deterministic cases must produce identical named PASS results:
   submit/wait/poll/fence outcome, in-flight BO pin/free ``BUSY``, timeout and
   deferred-cancel behavior, stale/recycled fence errors, priority + bounded aging,
   ``max_inflight_dma_cores`` cap edges, ``CORE_RESET`` propagation, and close cleanup.

2. ``kernel_uapi_probe.c`` compiles the real kernel core sources
   (``npu_graph.c``, ``npu_queue.c``, ``npu_mem.c``, ``npu_ops.c``) together with
   the kernel-profile shared scheduler/BO subset against the host kernel shim:
   ``GRAPH_CREATE``/destroy validation and reject rules (current zero-reloc and
   ``OP_SET_BASE``/``OP_NOP_FENCE``/unknown-opcode rejection), BO range/binding
   negatives, group-fence BO ref release, wait-timeout pin retention, co-resident
   ``CORE_RESET`` propagation on file release, and shutdown allocation cleanup.

Host compiler C sources are resolved from ``driver/sources.mk`` / the canonical
kernel core file list. Missing host compiler or headers fail loudly; only optional
environment-conditional kernel-build toolchain checks elsewhere keep their skips.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

from litenpu.common import get_build_dir, get_tool_env
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.test_v4_kernel_graph_and_uapi import KDIR, KSHIM_H, REPO_ROOT, SHIM_HEADERS

_DRIVER_DIR = REPO_ROOT / "driver"
_COMMON_DIR = Path(get_driver_common_dir())
_BACKENDS_DIR = Path(get_driver_backends_dir())
_INCLUDE_DIR = Path(get_driver_include_dir())
_INTERNAL_INCLUDE_DIR = Path(get_driver_internal_include_dir())
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_B11_KERNEL"))

_KERNEL_CORE_SOURCES = ("npu_graph.c", "npu_queue.c", "npu_mem.c", "npu_ops.c")


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a make variable from the canonical ``driver/sources.mk`` manifest."""
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    var_re = re.compile(rf"^{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$")
    raw_entries: list[str] = []
    found = False
    collecting = False
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not collecting:
            match = var_re.match(line)
            if match is None:
                continue
            collecting = True
            found = True
            body = match.group(1)
        else:
            body = line
        continued = body.endswith("\\")
        if continued:
            body = body[:-1]
        raw_entries.extend(body.split())
        if not continued:
            break
    if not found or not raw_entries:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    sources: list[Path] = []
    for token in raw_entries:
        resolved = token.replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))
        path = Path(resolved)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if path in sources:
            continue
        if not path.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {path}")
        sources.append(path)
    return sources


_KERNEL_SHARED_SOURCES = _manifest_sources("LITENPU_DRIVER_KERNEL_SHARED_SRCS")
_MOCK_BACKEND_SOURCES = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
_KERNEL_CORE_PATHS = [KDIR / "core" / name for name in _KERNEL_CORE_SOURCES]
_C_SUFFIX = "." + "c"
_POOL_SOURCE = _COMMON_DIR / ("litenpu_pool" + _C_SUFFIX)


def _require_manifest_stem(sources: list[Path], stem: str) -> None:
    if not any(path.stem == stem for path in sources):
        raise AssertionError(f"canonical driver/sources.mk missing required source stem {stem}")


for _required_stem in (
    "litenpu_bo", "litenpu_reloc_binding", "litenpu_scheduler",
    "litenpu_scheduler_wait",
):
    _require_manifest_stem(_KERNEL_SHARED_SOURCES, _required_stem)
for _required_stem in ("backend_mock", "mock_tile_exec"):
    _require_manifest_stem(_MOCK_BACKEND_SOURCES, _required_stem)
for _path in (*_KERNEL_CORE_PATHS, _POOL_SOURCE):
    if not _path.is_file():
        raise AssertionError(f"required C source missing: {_path}")


def _require_cc() -> list[str]:
    """Host C compiler argv; fail loudly when unavailable (never silently skip)."""
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError(
                "host C compiler is required for kernel-profile regression tests "
                "(set CC or install gcc; no silent skip)"
            )
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _run(cmd: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = get_tool_env(include_vivado=False)
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _write_kernel_shim(shim_dir: Path) -> None:
    """Write the kernel API shim, advancing ``jiffies`` on wait timeout slices."""
    linux_dir = shim_dir / "linux"
    linux_dir.mkdir(parents=True, exist_ok=True)
    patched, count = re.subn(
        r"#define wait_event_interruptible_timeout\(wq, cond, to\) .*",
        "#define wait_event_interruptible_timeout(wq, cond, to) ({ "
        "(void)&(wq); unsigned long _kshim_to = (to); "
        "long _kshim_r = (cond) ? 1 : 0; "
        "if (!_kshim_r) jiffies += _kshim_to; _kshim_r; })",
        KSHIM_H,
        count=1,
    )
    if count != 1:
        raise AssertionError("kernel shim wait_event_interruptible_timeout macro missing")
    (shim_dir / "kshim.h").write_text(patched, encoding="utf-8")
    for name in sorted(set(SHIM_HEADERS) | {"stddef"}):
        target = linux_dir / f"{name}.h"
        if name in ("errno", "limits"):
            target.write_text(f'#include_next <linux/{name}.h>\n#include "../kshim.h"\n', encoding="utf-8")
        elif name == "ioctl":
            target.write_text(
                '#include "../kshim.h"\n#include <asm/ioctl.h>\n'
                "#ifndef _IOC_TYPECHECK\n#define _IOC_TYPECHECK(t) (sizeof(t))\n#endif\n",
                encoding="utf-8",
            )
        else:
            target.write_text('#include "../kshim.h"\n', encoding="utf-8")


KERNEL_SHARED_POLICY_PROBE_C = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_sched_job_slot_t) == 48u, kp_job_slot_size);
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == 64u, kp_desc_size);

#if LITENPU_CFG_KERNEL_BUILD
#define KP_MODE_NAME "kernel_shared"
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_MAX_DEVICES == 1u, kp_kernel_max_devices);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_BO_SLOTS == 4u, kp_kernel_bo_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_JOB_SLOTS == 4u, kp_kernel_job_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_QUEUE_CAP == 1u, kp_kernel_deferred_queue);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_DESC_CAP == 0u, kp_kernel_deferred_desc);
#else
#define KP_MODE_NAME "user_mock"
#endif

#define KP_CORES_ONE              1u
#define KP_CORES_TWO              2u
#define KP_CORES_THREE            3u
#define KP_RING_ORDER             5u
#define KP_RING_SIZE              (1u << KP_RING_ORDER)
#define KP_RING_USABLE            (KP_RING_SIZE - 1u)
#define KP_ONCHIP_KB              64u
#define KP_BO_SIZE_BYTES          4096u
#define KP_SUB_OFFSET_BYTES       64u
#define KP_SUB_SIZE_BYTES         1024u
#define KP_MAX_INFLIGHT_CAP       1u
#define KP_FAKE_TIME_STEP_US      1000ULL
#define KP_FAKE_PERF_STEP         10u
#define KP_WAIT_TIMEOUT_MS        5u
#define KP_WAIT_LONG_MS           50u
#define KP_UNKNOWN_JOB_OFFSET     1000ULL
#define KP_PRIORITY_JOB_COUNT     6u
#define KP_AGING_HIGH_COUNT       (LITENPU_SCHED_DEFERRED_AGING_THRESHOLD + 2u)
#define KP_AGING_TOTAL_JOBS       (KP_AGING_HIGH_COUNT + 1u)

#define KP_MARKER_FILLER_BASE     1u
#define KP_MARKER_PRIO_LOW_0      201u
#define KP_MARKER_PRIO_NORMAL_0   202u
#define KP_MARKER_PRIO_HIGH_0     203u
#define KP_MARKER_PRIO_NORMAL_1   204u
#define KP_MARKER_PRIO_HIGH_1     205u
#define KP_MARKER_PRIO_LOW_1      206u
#define KP_MARKER_AGING_LOW       301u
#define KP_MARKER_AGING_HIGH_0    302u
#define KP_MARKER_JOB_REPLACEMENT 401u
#define KP_MARKER_POLICY_JOB_0    501u
#define KP_MARKER_POLICY_JOB_1    502u
#define KP_MARKER_POLICY_JOB_2    503u
#define KP_MARKER_RESET_JOB_0     601u
#define KP_MARKER_RESET_JOB_1     602u
#define KP_MARKER_CLOSE_JOB       701u

#define KP_CHECK(name, cond) \
    do { \
        if (cond) { \
            printf("PASS %s\n", (name)); \
        } else { \
            printf("FAIL %s line %d\n", (name), __LINE__); \
            return 1; \
        } \
    } while (0)

/* Host Platform Hooks (stand-in for npu_ops.c's kvzalloc/mutex hooks) -------------------------- */

struct kp_mtx {
    int dummy;
};

static void *kp_host_alloc(void *ctx, size_t size, size_t align)
{
    void *raw;
    uintptr_t base;
    uintptr_t aligned;
    size_t eff_align;
    (void)ctx;
    if (size == 0u) {
        size = 1u;
    }
    eff_align = (align < sizeof(void *)) ? sizeof(void *) : align;
    if ((eff_align & (eff_align - 1u)) != 0u) {
        eff_align = (size_t)LITENPU_ALIGN_BYTES;
    }
    raw = malloc(size + eff_align + sizeof(void *));
    if (raw == NULL) {
        return NULL;
    }
    memset(raw, 0, size);
    base = (uintptr_t)raw + sizeof(void *);
    aligned = (base + eff_align - 1u) & ~(uintptr_t)(eff_align - 1u);
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static void kp_host_free(void *ctx, void *ptr)
{
    (void)ctx;
    if (ptr != NULL) {
        free(((void **)ptr)[-1]);
    }
}

static int kp_mutex_init(void *ctx, void **out)
{
    struct kp_mtx *m;
    (void)ctx;
    m = (struct kp_mtx *)calloc(1u, sizeof(*m));
    if (m == NULL) {
        return LITENPU_ERR_NO_MEM;
    }
    *out = m;
    return LITENPU_OK;
}

static void kp_mutex_lock(void *ctx, void *mtx) { (void)ctx; (void)mtx; }
static void kp_mutex_unlock(void *ctx, void *mtx) { (void)ctx; (void)mtx; }
static void kp_mutex_destroy(void *ctx, void *mtx) { (void)ctx; free(mtx); }

static int kp_fill_hooks(litenpu_platform_hooks_t *hooks)
{
    memset(hooks, 0, sizeof(*hooks));
    hooks->user_ctx = NULL;
    hooks->host_alloc = kp_host_alloc;
    hooks->host_free = kp_host_free;
    hooks->mutex_init = kp_mutex_init;
    hooks->mutex_lock = kp_mutex_lock;
    hooks->mutex_unlock = kp_mutex_unlock;
    hooks->mutex_destroy = kp_mutex_destroy;
    return LITENPU_OK;
}

int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out)
{
    if (out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    return kp_fill_hooks(out);
}

/* Descriptor / Fence Helpers ------------------------------------------------------------------- */

static void kp_make_marker_nop(litenpu_hw_tile_desc_t *d, uint32_t marker)
{
    litenpu_hw_desc_make_nop_fence(d, false);
    d->in_base = marker;
}

static bool kp_fence_is_zero(const litenpu_fence_t *f)
{
    litenpu_fence_t zero;
    memset(&zero, 0, sizeof(zero));
    return memcmp(f, &zero, sizeof(zero)) == 0;
}

static uint32_t kp_count_in_use_job_slots(const litenpu_device_t *dev)
{
    uint32_t i;
    uint32_t count = 0u;
    if (dev->job_slots == NULL) {
        return 0u;
    }
    for (i = 0u; i < dev->job_slot_cap; ++i) {
        if (dev->job_slots[i].in_use != 0u) {
            count += 1u;
        }
    }
    return count;
}

/* Thin CSR-Holding Wrapper Backend Over Mock --------------------------------------------------- */

typedef struct {
    void     *inner_bctx;
    uint64_t  fake_now_us;
    uint32_t  hold_mask;
    uint32_t  progressing_mask;
    uint32_t  hold_rptr[LITENPU_MAX_CORES];
    uint32_t  hold_seq[LITENPU_MAX_CORES];
    uint32_t  fake_perf[LITENPU_MAX_CORES];
    uint32_t  held_wptr[LITENPU_MAX_CORES];
    uint8_t   has_held_wptr[LITENPU_MAX_CORES];
} kp_wrap_t;

static const litenpu_backend_ops_t *g_kp_inner_ops = NULL;

static uint32_t kp_wrap_get_num_cores(void *bctx)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    return g_kp_inner_ops->get_num_cores(w->inner_bctx);
}

static int kp_wrap_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    return g_kp_inner_ops->get_core_topology(w->inner_bctx, core_id, out);
}

static uint32_t kp_wrap_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    if (core_id < LITENPU_MAX_CORES && (w->hold_mask & (1u << core_id)) != 0u) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            return w->hold_rptr[core_id];
        }
        if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            return w->hold_seq[core_id];
        }
        if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->progressing_mask & (1u << core_id)) != 0u) {
                w->fake_perf[core_id] += KP_FAKE_PERF_STEP;
            }
            return w->fake_perf[core_id];
        }
        if (reg_offset == LITENPU_REG_STATUS) {
            return LITENPU_STATUS_BUSY;
        }
        if (reg_offset == LITENPU_REG_CMDQ_STATUS) {
            return LITENPU_CMDQ_STATUS_BUSY;
        }
    }
    return g_kp_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void kp_wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    if (core_id < LITENPU_MAX_CORES) {
        uint32_t bit = 1u << core_id;
        if ((reg_offset == LITENPU_REG_CTRL && (val & LITENPU_CTRL_SOFT_RESET) != 0u) ||
            (reg_offset == LITENPU_REG_CMDQ_CTRL && val != 0u)) {
            w->hold_mask &= ~bit;
            w->progressing_mask &= ~bit;
            w->has_held_wptr[core_id] = 0u;
            w->held_wptr[core_id] = 0u;
        }
        if ((w->hold_mask & bit) != 0u && reg_offset == LITENPU_REG_CMDQ_WPTR) {
            w->held_wptr[core_id] = val;
            w->has_held_wptr[core_id] = 1u;
            return;
        }
    }
    g_kp_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int kp_wrap_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                               litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    return g_kp_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void kp_wrap_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    g_kp_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int kp_wrap_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr,
                              uint64_t size, uint32_t dir)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    return g_kp_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static uint64_t kp_wrap_now_us(void *bctx)
{
    kp_wrap_t *w = (kp_wrap_t *)bctx;
    w->fake_now_us += KP_FAKE_TIME_STEP_US;
    return w->fake_now_us;
}

static const litenpu_backend_ops_t g_kp_wrap_ops = {
    "wrap_mock",
    NULL,
    NULL,
    kp_wrap_get_num_cores,
    kp_wrap_get_core_topology,
    kp_wrap_reg_read32,
    kp_wrap_reg_write32,
    kp_wrap_mem_alloc64,
    kp_wrap_mem_free64,
    kp_wrap_mem_sync64,
    NULL,
    kp_wrap_now_us
};

static void kp_wrap_hold_core(kp_wrap_t *w, uint32_t core_id, bool progressing)
{
    uint32_t bit = 1u << core_id;
    w->hold_rptr[core_id] = g_kp_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    w->hold_seq[core_id] = g_kp_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    w->fake_perf[core_id] = g_kp_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_PERF_CYCLES);
    w->held_wptr[core_id] = 0u;
    w->has_held_wptr[core_id] = 0u;
    w->hold_mask |= bit;
    if (progressing) {
        w->progressing_mask |= bit;
    } else {
        w->progressing_mask &= ~bit;
    }
}

static void kp_wrap_release_core(kp_wrap_t *w, uint32_t core_id)
{
    uint32_t bit = 1u << core_id;
    uint32_t held = w->held_wptr[core_id];
    bool had = (w->has_held_wptr[core_id] != 0u);
    w->hold_mask &= ~bit;
    w->progressing_mask &= ~bit;
    w->has_held_wptr[core_id] = 0u;
    w->held_wptr[core_id] = 0u;
    if (had) {
        g_kp_inner_ops->reg_write32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_WPTR, held);
    }
}

static int kp_open_wrapped(
    litenpu_device_t          **dev_out,
    kp_wrap_t                  *w,
    void                      **inner_out,
    uint32_t                    num_cores,
    const litenpu_device_cfg_t *cfg_override)
{
    char uri[128];
    litenpu_device_cfg_t cfg;
    int rc;

    memset(w, 0, sizeof(*w));
    *dev_out = NULL;
    *inner_out = NULL;
    g_kp_inner_ops = litenpu_backend_mock_ops();
    if (g_kp_inner_ops == NULL) {
        return LITENPU_ERR_BACKEND;
    }
    (void)snprintf(uri, sizeof(uri), "mock://?cores=%u&features=0x%x&onchip_kb=%u",
                   (unsigned)num_cores, (unsigned)LITENPU_FEAT_FULL, (unsigned)KP_ONCHIP_KB);
    rc = g_kp_inner_ops->open(uri, NULL, inner_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    w->inner_bctx = *inner_out;
    if (cfg_override != NULL) {
        memcpy(&cfg, cfg_override, sizeof(cfg));
    } else {
        litenpu_device_cfg_init_default(&cfg);
    }
    cfg.cmdq_ring_order = (uint8_t)KP_RING_ORDER;
    (void)kp_fill_hooks(&cfg.platform_hooks);
    rc = litenpu_open_with_backend(&g_kp_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_kp_inner_ops->close(*inner_out);
        *inner_out = NULL;
    }
    return rc;
}

static void kp_close_wrapped(litenpu_device_t *dev, void *inner_bctx)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (inner_bctx != NULL && g_kp_inner_ops != NULL) {
        g_kp_inner_ops->close(inner_bctx);
    }
}

static int kp_fill_ring_held(
    litenpu_device_t *dev,
    kp_wrap_t        *w,
    uint32_t          core_id,
    litenpu_fence_t  *first_fence_out,
    uint32_t          marker_base)
{
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    uint32_t i;
    int rc;

    kp_wrap_hold_core(w, core_id, true);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = core_id;
    for (i = 0u; i < KP_RING_USABLE; ++i) {
        kp_make_marker_nop(&desc, marker_base + i);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
        if (rc != LITENPU_OK) {
            return rc;
        }
        if (i == 0u && first_fence_out != NULL) {
            *first_fence_out = fence;
        }
    }
    return (dev->cores[core_id].sw_wptr == KP_RING_USABLE) ? LITENPU_OK : LITENPU_ERR_BACKEND;
}

static int kp_drain_one_deferred_step(
    litenpu_device_t *dev,
    litenpu_fence_t   filler_fence,
    kp_wrap_t        *w,
    uint32_t          core_id,
    uint32_t          new_rptr,
    uint32_t          expected_marker)
{
    litenpu_core_state_t *core = &dev->cores[core_id];
    uint32_t old_swptr = core->sw_wptr;
    uint32_t emitted_marker;
    int prc;

    w->hold_rptr[core_id] = new_rptr;
    prc = litenpu_poll(dev, filler_fence);
    KP_CHECK("deferred_drain_poll_pending", prc == LITENPU_POLL_PENDING);
    KP_CHECK("deferred_drain_emits_one", core->sw_wptr == old_swptr + 1u);
    emitted_marker = core->ring_host[old_swptr & core->ring_mask].in_base;
    KP_CHECK("deferred_drain_marker_order", emitted_marker == expected_marker);
    KP_CHECK("deferred_drain_fence_bit",
             (core->ring_host[old_swptr & core->ring_mask].addr_space_cfg &
              LITENPU_W15_IRQ_FENCE) != 0u);
    return 0;
}

/* Case 1: BO Pin/Free BUSY, Submit/Wait/Poll/Fence Outcome ------------------------------------ */

static int kp_case_bo_fence_pin(void)
{
    litenpu_device_t *dev = NULL;
    kp_wrap_t w;
    void *inner = NULL;
    litenpu_bo_t *root = NULL;
    litenpu_bo_t *sub = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_hw_tile_desc_t desc;
    litenpu_submit_opts_t opts;
    litenpu_fence_t fence;
    litenpu_fence_t fence2;
    litenpu_sched_stats_t ss;
    int rc;

    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_ONE, NULL);
    KP_CHECK("bo_fence_open_ok", rc == LITENPU_OK && dev != NULL);
    KP_CHECK("bo_fence_pools_present", dev->job_slots != NULL && dev->bo_slots != NULL);

    /* Direct root + subview pin/free BUSY lifecycle. */
    KP_CHECK("bo_alloc_root", litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &root) == LITENPU_OK && root != NULL);
    KP_CHECK("bo_pin_root", litenpu_bo_pin(dev, root) == LITENPU_OK && root->pin_count == 1u);
    KP_CHECK("bo_pin_free_busy", litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY);
    KP_CHECK("bo_unpin_root", litenpu_bo_unpin(dev, root) == LITENPU_OK && root->pin_count == 0u);
    KP_CHECK("bo_subview_create",
             litenpu_bo_subview(dev, root, KP_SUB_OFFSET_BYTES, KP_SUB_SIZE_BYTES, &sub) == LITENPU_OK &&
             sub != NULL && root->ref_count == 2u);
    KP_CHECK("bo_subview_pin",
             litenpu_bo_pin(dev, sub) == LITENPU_OK && sub->pin_count == 1u && root->pin_count == 1u);
    KP_CHECK("bo_subview_pin_free_busy", litenpu_bo_free(dev, sub) == LITENPU_ERR_BUSY);
    KP_CHECK("bo_root_pinned_subview_free_busy", litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY);
    KP_CHECK("bo_subview_unpin",
             litenpu_bo_unpin(dev, sub) == LITENPU_OK && sub->pin_count == 0u && root->pin_count == 0u);
    KP_CHECK("bo_root_live_subview_free_busy", litenpu_bo_free(dev, root) == LITENPU_ERR_BUSY);
    KP_CHECK("bo_subview_free_ok", litenpu_bo_free(dev, sub) == LITENPU_OK && root->ref_count == 1u);
    KP_CHECK("bo_free_root_ok", litenpu_bo_free(dev, root) == LITENPU_OK);

    /* In-flight submit pins BO; timeout/cancel keep pin; completion releases. */
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo);
    KP_CHECK("held_bo_alloc", rc == LITENPU_OK && bo != NULL);
    litenpu_binding_init(&bt);
    KP_CHECK("held_bind_bo", litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK);
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_0);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    kp_wrap_hold_core(&w, 0u, true);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    KP_CHECK("held_submit_ok", rc == LITENPU_OK && fence.job_id != 0ULL);
    KP_CHECK("held_submit_pins_bo", bo->pin_count == 1u);
    KP_CHECK("held_bo_free_busy", litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY);
    KP_CHECK("held_poll_pending", litenpu_poll(dev, fence) == LITENPU_POLL_PENDING);
    KP_CHECK("timeout_returns_hal_timeout",
             litenpu_wait(dev, fence, KP_WAIT_TIMEOUT_MS) == LITENPU_ERR_HAL_TIMEOUT);
    KP_CHECK("timeout_retains_pin", bo->pin_count == 1u &&
             litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY);
    KP_CHECK("inflight_cancel_busy", litenpu_sched_cancel(dev, fence) == LITENPU_ERR_BUSY);
    KP_CHECK("inflight_cancel_keeps_pin", bo->pin_count == 1u);
    kp_wrap_release_core(&w, 0u);
    KP_CHECK("completion_wait_ok", litenpu_wait(dev, fence, KP_WAIT_LONG_MS) == LITENPU_OK);
    KP_CHECK("completion_unpins_bo", bo->pin_count == 0u);
    KP_CHECK("completion_free_ok", litenpu_bo_free(dev, bo) == LITENPU_OK);

    /* Synchronous fence outcome: poll DONE and wait OK. */
    KP_CHECK("direct_bo_alloc2",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo) == LITENPU_OK && bo != NULL);
    litenpu_binding_init(&bt);
    KP_CHECK("direct_bind_bo2", litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK);
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_1);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence2);
    KP_CHECK("direct_submit_ok", rc == LITENPU_OK);
    KP_CHECK("direct_poll_done", litenpu_poll(dev, fence2) == LITENPU_POLL_DONE);
    KP_CHECK("direct_wait_ok", litenpu_wait(dev, fence2, KP_WAIT_LONG_MS) == LITENPU_OK);
    KP_CHECK("direct_unpins_bo", bo->pin_count == 0u && litenpu_bo_free(dev, bo) == LITENPU_OK);
    KP_CHECK("direct_sched_stats", litenpu_get_sched_stats(dev, &ss) == LITENPU_OK &&
             ss.total_completed_jobs == 2ULL && ss.total_failed_jobs == 0ULL);

    kp_close_wrapped(dev, inner);
    return 0;
}

/* Case 2: Deferred Cancel, Outcome Retention & Recycled Fence Errors --------------------------- */

static litenpu_sched_job_slot_t g_kp_job_slots[KP_RING_USABLE + 1u];

static int kp_case_deferred_cancel_stale(void)
{
    litenpu_device_t *dev = NULL;
    kp_wrap_t w;
    void *inner = NULL;
    litenpu_device_cfg_t cfg;
    litenpu_fence_t filler_fence;
    litenpu_fence_t f_cancel;
    litenpu_fence_t f_new;
    litenpu_fence_t f_bad;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_sched_job_slot_t *old_slot;
    uint32_t old_idx;
    uint32_t i;
    int rc;

    memset(g_kp_job_slots, 0, sizeof(g_kp_job_slots));
    litenpu_device_cfg_init_default(&cfg);
    cfg.pools.job_slots = g_kp_job_slots;
    cfg.pools.job_slot_cap = KP_RING_USABLE + 1u;
    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_ONE, &cfg);
    KP_CHECK("deferred_stale_open_ok", rc == LITENPU_OK && dev != NULL);
    KP_CHECK("deferred_stale_static_job_pool",
             dev->job_slots == g_kp_job_slots && dev->job_slot_cap == KP_RING_USABLE + 1u);

    rc = kp_fill_ring_held(dev, &w, 0u, &filler_fence, KP_MARKER_FILLER_BASE);
    KP_CHECK("deferred_stale_fill_ring", rc == LITENPU_OK);
    KP_CHECK("deferred_stale_ring_full_slots",
             kp_count_in_use_job_slots(dev) == KP_RING_USABLE);

    KP_CHECK("deferred_bo_alloc",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo) == LITENPU_OK && bo != NULL);
    litenpu_binding_init(&bt);
    KP_CHECK("deferred_bind_bo", litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_2);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &f_cancel);
    KP_CHECK("deferred_submit_target", rc == LITENPU_OK);
    KP_CHECK("deferred_target_queued",
             dev->deferred_job_count == 1u && dev->cores[0].queued_descs == 1u &&
             dev->cores[0].sw_wptr == KP_RING_USABLE);
    KP_CHECK("deferred_target_pins_bo", bo->pin_count == 1u &&
             litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY);
    KP_CHECK("deferred_slot_hint_valid",
             f_cancel.reserved > 0u && f_cancel.reserved <= KP_RING_USABLE + 1u);
    old_idx = f_cancel.reserved - 1u;
    old_slot = &dev->job_slots[old_idx];
    KP_CHECK("deferred_slot_maps_target",
             old_slot->in_use == 1u && old_slot->job_id == f_cancel.job_id);

    KP_CHECK("deferred_cancel_ok", litenpu_sched_cancel(dev, f_cancel) == LITENPU_OK);
    KP_CHECK("deferred_cancel_clears_queue",
             dev->deferred_job_count == 0u && dev->cores[0].queued_descs == 0u &&
             dev->cores[0].sw_wptr == KP_RING_USABLE);
    KP_CHECK("deferred_cancel_unpins_bo",
             bo->pin_count == 0u && litenpu_bo_free(dev, bo) == LITENPU_OK);
    KP_CHECK("deferred_double_cancel_not_found",
             litenpu_sched_cancel(dev, f_cancel) == LITENPU_ERR_JOB_NOT_FOUND);
    KP_CHECK("deferred_cancel_outcome_retained",
             old_slot->in_use == 1u && old_slot->job_id == f_cancel.job_id &&
             old_slot->status_rc == (int32_t)LITENPU_ERR_BUSY);
    KP_CHECK("cancelled_poll_busy", litenpu_poll(dev, f_cancel) == LITENPU_ERR_BUSY);
    KP_CHECK("cancelled_wait_busy", litenpu_wait(dev, f_cancel, KP_WAIT_TIMEOUT_MS) == LITENPU_ERR_BUSY);
    KP_CHECK("cancelled_poll_repeat_busy", litenpu_poll(dev, f_cancel) == LITENPU_ERR_BUSY);
    f_bad = f_cancel;
    f_bad.job_id += KP_UNKNOWN_JOB_OFFSET;
    KP_CHECK("unknown_fence_poll_not_found", litenpu_poll(dev, f_bad) == LITENPU_ERR_JOB_NOT_FOUND);
    KP_CHECK("unknown_fence_wait_not_found",
             litenpu_wait(dev, f_bad, KP_WAIT_TIMEOUT_MS) == LITENPU_ERR_JOB_NOT_FOUND);

    /* Force exact job-slot reuse (only observed retired target slot is reusable). */
    kp_make_marker_nop(&desc, KP_MARKER_JOB_REPLACEMENT);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f_new);
    KP_CHECK("deferred_replacement_submit_ok", rc == LITENPU_OK);
    KP_CHECK("deferred_replacement_reuses_slot", f_new.reserved == f_cancel.reserved);
    KP_CHECK("recycled_slot_new_job_id",
             dev->job_slots[old_idx].job_id == f_new.job_id &&
             dev->job_slots[old_idx].job_id != f_cancel.job_id);
    KP_CHECK("recycled_fence_job_not_found",
             litenpu_poll(dev, f_cancel) == LITENPU_ERR_JOB_NOT_FOUND &&
             litenpu_wait(dev, f_cancel, KP_WAIT_TIMEOUT_MS) == LITENPU_ERR_JOB_NOT_FOUND &&
             litenpu_sched_cancel(dev, f_cancel) == LITENPU_ERR_JOB_NOT_FOUND);
    KP_CHECK("replacement_pending_then_cancel",
             litenpu_poll(dev, f_new) == LITENPU_POLL_PENDING &&
             litenpu_sched_cancel(dev, f_new) == LITENPU_OK);
    KP_CHECK("replacement_cancelled_busy", litenpu_poll(dev, f_new) == LITENPU_ERR_BUSY);
    (void)i;
    KP_CHECK("deferred_reset_cleanup", litenpu_device_reset(dev) == LITENPU_OK);
    kp_close_wrapped(dev, inner);
    return 0;
}

/* Case 3: Deferred Priority Ordering + Bounded Aging ------------------------------------------- */

static int kp_case_priority_aging(void)
{
    typedef struct {
        uint32_t             marker;
        litenpu_sched_prio_t prio;
    } kp_prio_job_t;
    static const kp_prio_job_t jobs[KP_PRIORITY_JOB_COUNT] = {
        { KP_MARKER_PRIO_LOW_0,    LITENPU_PRIO_LOW },
        { KP_MARKER_PRIO_NORMAL_0, LITENPU_PRIO_NORMAL },
        { KP_MARKER_PRIO_HIGH_0,   LITENPU_PRIO_HIGH },
        { KP_MARKER_PRIO_NORMAL_1, LITENPU_PRIO_NORMAL },
        { KP_MARKER_PRIO_HIGH_1,   LITENPU_PRIO_HIGH },
        { KP_MARKER_PRIO_LOW_1,    LITENPU_PRIO_LOW }
    };
    static const uint32_t expected[KP_PRIORITY_JOB_COUNT] = {
        KP_MARKER_PRIO_HIGH_0,
        KP_MARKER_PRIO_HIGH_1,
        KP_MARKER_PRIO_NORMAL_0,
        KP_MARKER_PRIO_NORMAL_1,
        KP_MARKER_PRIO_LOW_0,
        KP_MARKER_PRIO_LOW_1
    };
    litenpu_device_t *dev = NULL;
    kp_wrap_t w;
    void *inner = NULL;
    litenpu_fence_t filler_fence;
    litenpu_fence_t fence;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    uint32_t i;
    int rc;

    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_ONE, NULL);
    KP_CHECK("priority_open_ok", rc == LITENPU_OK && dev != NULL);
    rc = kp_fill_ring_held(dev, &w, 0u, &filler_fence, KP_MARKER_FILLER_BASE);
    KP_CHECK("priority_fill_ring_ok", rc == LITENPU_OK);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    for (i = 0u; i < KP_PRIORITY_JOB_COUNT; ++i) {
        kp_make_marker_nop(&desc, jobs[i].marker);
        opts.priority = jobs[i].prio;
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
        KP_CHECK("priority_queue_submit_ok", rc == LITENPU_OK);
        KP_CHECK("priority_queue_counts",
                 dev->deferred_job_count == i + 1u &&
                 dev->cores[0].queued_descs == i + 1u &&
                 dev->cores[0].sw_wptr == KP_RING_USABLE);
    }
    for (i = 0u; i < KP_PRIORITY_JOB_COUNT; ++i) {
        rc = kp_drain_one_deferred_step(dev, filler_fence, &w, 0u, i + 1u, expected[i]);
        KP_CHECK("priority_drain_step_ok", rc == 0);
        KP_CHECK("priority_drain_counts",
                 dev->deferred_job_count == KP_PRIORITY_JOB_COUNT - i - 1u);
    }
    KP_CHECK("priority_queue_drained", dev->deferred_job_count == 0u);
    KP_CHECK("priority_reset_cleanup", litenpu_device_reset(dev) == LITENPU_OK);
    kp_close_wrapped(dev, inner);

    /* Aging: oldest LOW must be promoted once HIGH skips reach threshold. */
    dev = NULL;
    inner = NULL;
    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_ONE, NULL);
    KP_CHECK("aging_open_ok", rc == LITENPU_OK && dev != NULL);
    rc = kp_fill_ring_held(dev, &w, 0u, &filler_fence, KP_MARKER_FILLER_BASE);
    KP_CHECK("aging_fill_ring_ok", rc == LITENPU_OK);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    opts.priority = LITENPU_PRIO_LOW;
    kp_make_marker_nop(&desc, KP_MARKER_AGING_LOW);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
    KP_CHECK("aging_submit_low_ok", rc == LITENPU_OK);
    opts.priority = LITENPU_PRIO_HIGH;
    for (i = 0u; i < KP_AGING_HIGH_COUNT; ++i) {
        kp_make_marker_nop(&desc, KP_MARKER_AGING_HIGH_0 + i);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
        KP_CHECK("aging_submit_high_ok", rc == LITENPU_OK);
    }
    KP_CHECK("aging_total_queued", dev->deferred_job_count == KP_AGING_TOTAL_JOBS);
    for (i = 0u; i < KP_AGING_TOTAL_JOBS; ++i) {
        uint32_t expected_marker;
        if (i < LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
            expected_marker = KP_MARKER_AGING_HIGH_0 + i;
        } else if (i == LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
            expected_marker = KP_MARKER_AGING_LOW;
        } else {
            expected_marker = KP_MARKER_AGING_HIGH_0 + (i - 1u);
        }
        if (i == LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
            uint32_t qi;
            uint32_t low_seen = 0u;
            uint32_t skip_count = 0u;
            for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
                const litenpu_deferred_job_t *dj = &dev->deferred_queue[qi];
                if (dj->in_use == 1u && dj->priority == (uint8_t)LITENPU_PRIO_LOW) {
                    low_seen += 1u;
                    skip_count = dj->aging_skips;
                }
            }
            KP_CHECK("aging_low_skip_threshold",
                     low_seen == 1u &&
                     skip_count == LITENPU_SCHED_DEFERRED_AGING_THRESHOLD);
        }
        rc = kp_drain_one_deferred_step(dev, filler_fence, &w, 0u, i + 1u, expected_marker);
        KP_CHECK("aging_drain_step_ok", rc == 0);
    }
    KP_CHECK("aging_queue_drained", dev->deferred_job_count == 0u);
    KP_CHECK("aging_reset_cleanup", litenpu_device_reset(dev) == LITENPU_OK);
    kp_close_wrapped(dev, inner);
    return 0;
}

/* Case 4: Cap Edge, CORE_RESET Propagation, Close Cleanup ------------------------------------- */

static litenpu_bo_t g_kp_static_bos[4u];

static int kp_case_cap_reset_close(void)
{
    litenpu_device_t *dev = NULL;
    kp_wrap_t w;
    void *inner = NULL;
    litenpu_device_cfg_t cfg;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t f0;
    litenpu_fence_t f1;
    litenpu_fence_t f2;
    litenpu_fence_t fail_fence;
    litenpu_bo_t *bo = NULL;
    litenpu_bo_t *bo0 = NULL;
    litenpu_bo_t *bo1 = NULL;
    litenpu_binding_table_t bt0;
    litenpu_binding_table_t bt1;
    uint32_t i;
    int rc;

    /* A. max_inflight_dma_cores caps inactive preferred core activation. */
    litenpu_device_cfg_init_default(&cfg);
    cfg.max_inflight_dma_cores = KP_MAX_INFLIGHT_CAP;
    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_THREE, &cfg);
    KP_CHECK("cap_open_ok", rc == LITENPU_OK && dev != NULL);
    for (i = 0u; i < KP_CORES_THREE; ++i) {
        kp_wrap_hold_core(&w, i, true);
    }
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_0);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f0);
    KP_CHECK("cap_activate_core0_ok", rc == LITENPU_OK && f0.core_id == 0u);
    KP_CHECK("cap_core0_active", dev->cores[0].active_jobs == 1u);

    KP_CHECK("cap_bo_alloc",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo) == LITENPU_OK && bo != NULL);
    litenpu_binding_init(&bt0);
    KP_CHECK("cap_bind_bo", litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK);
    opts.preferred_core = 1u;
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_1);
    memset(&fail_fence, 0, sizeof(fail_fence));
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt0, &opts, &fail_fence);
    KP_CHECK("cap_preferred_inactive_busy", rc == LITENPU_ERR_BUSY);
    KP_CHECK("cap_preferred_failure_clean",
             kp_fence_is_zero(&fail_fence) && bo->pin_count == 0u &&
             litenpu_bo_free(dev, bo) == LITENPU_OK &&
             dev->cores[1].sw_wptr == 0u && dev->cores[1].active_jobs == 0u);
    opts.preferred_core = 0u;
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_1);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f1);
    KP_CHECK("cap_active_core0_admits", rc == LITENPU_OK && f1.core_id == 0u);
    opts.preferred_core = LITENPU_CORE_ANY;
    kp_make_marker_nop(&desc, KP_MARKER_POLICY_JOB_2);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f2);
    KP_CHECK("cap_core_any_routes_active", rc == LITENPU_OK && f2.core_id == 0u);
    kp_wrap_release_core(&w, 0u);
    KP_CHECK("cap_wait_f0", litenpu_wait(dev, f0, KP_WAIT_LONG_MS) == LITENPU_OK);
    KP_CHECK("cap_wait_f1", litenpu_wait(dev, f1, KP_WAIT_LONG_MS) == LITENPU_OK);
    KP_CHECK("cap_wait_f2", litenpu_wait(dev, f2, KP_WAIT_LONG_MS) == LITENPU_OK);
    kp_close_wrapped(dev, inner);

    /* B. Per-core reset releases only its pins and propagates CORE_RESET. */
    dev = NULL;
    inner = NULL;
    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_TWO, NULL);
    KP_CHECK("reset_open_ok", rc == LITENPU_OK && dev != NULL);
    kp_wrap_hold_core(&w, 0u, true);
    kp_wrap_hold_core(&w, 1u, true);
    KP_CHECK("reset_bo0_alloc",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo0) == LITENPU_OK && bo0 != NULL);
    KP_CHECK("reset_bo1_alloc",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo1) == LITENPU_OK && bo1 != NULL);
    litenpu_binding_init(&bt0);
    litenpu_binding_init(&bt1);
    KP_CHECK("reset_bind_bo0", litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo0) == LITENPU_OK);
    KP_CHECK("reset_bind_bo1", litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK);
    kp_make_marker_nop(&desc, KP_MARKER_RESET_JOB_0);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt0, &opts, &f0);
    KP_CHECK("reset_submit_core0", rc == LITENPU_OK && bo0->pin_count == 1u);
    opts.preferred_core = 1u;
    kp_make_marker_nop(&desc, KP_MARKER_RESET_JOB_1);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt1, &opts, &f1);
    KP_CHECK("reset_submit_core1", rc == LITENPU_OK && bo1->pin_count == 1u);
    KP_CHECK("reset_core0_ok", litenpu_soft_reset_core(dev, 0u) == LITENPU_OK);
    KP_CHECK("core_reset_releases_only_owner_pin",
             bo0->pin_count == 0u && bo1->pin_count == 1u);
    KP_CHECK("core_reset_free_bo0", litenpu_bo_free(dev, bo0) == LITENPU_OK);
    KP_CHECK("core_reset_keeps_bo1_busy", litenpu_bo_free(dev, bo1) == LITENPU_ERR_BUSY);
    KP_CHECK("core_reset_poll_owner_reset", litenpu_poll(dev, f0) == LITENPU_ERR_CORE_RESET);
    KP_CHECK("core_reset_poll_other_pending", litenpu_poll(dev, f1) == LITENPU_POLL_PENDING);
    KP_CHECK("reset_core1_ok", litenpu_soft_reset_core(dev, 1u) == LITENPU_OK);
    KP_CHECK("core1_reset_releases_pin",
             bo1->pin_count == 0u && litenpu_bo_free(dev, bo1) == LITENPU_OK);
    KP_CHECK("core1_reset_poll_reset", litenpu_poll(dev, f1) == LITENPU_ERR_CORE_RESET);
    kp_close_wrapped(dev, inner);

    /* C. Close cleanup releases scheduler pins and BO slots (static BO storage observable). */
    memset(g_kp_static_bos, 0, sizeof(g_kp_static_bos));
    litenpu_device_cfg_init_default(&cfg);
    cfg.pools.bo_slots = g_kp_static_bos;
    cfg.pools.bo_slot_cap = 4u;
    dev = NULL;
    inner = NULL;
    rc = kp_open_wrapped(&dev, &w, &inner, KP_CORES_ONE, &cfg);
    KP_CHECK("close_open_static_bo_pool", rc == LITENPU_OK && dev != NULL &&
             dev->bo_slots == g_kp_static_bos);
    kp_wrap_hold_core(&w, 0u, true);
    KP_CHECK("close_bo_alloc",
             litenpu_bo_alloc(dev, LITENPU_BO_ARENA, KP_BO_SIZE_BYTES, &bo) == LITENPU_OK && bo != NULL);
    litenpu_binding_init(&bt0);
    KP_CHECK("close_bind_bo", litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK);
    kp_make_marker_nop(&desc, KP_MARKER_CLOSE_JOB);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt0, &opts, &f0);
    KP_CHECK("close_submit_pins_bo", rc == LITENPU_OK && bo->pin_count == 1u);
    litenpu_close(dev);
    KP_CHECK("close_cleanup_unpins_bo", bo->pin_count == 0u && bo->in_use == 0u);
    if (inner != NULL && g_kp_inner_ops != NULL) {
        g_kp_inner_ops->close(inner);
    }
    return 0;
}

typedef struct {
    const char *name;
    int (*fn)(void);
} kp_case_t;

static const kp_case_t g_kp_cases[] = {
    { "bo_fence_pin",             kp_case_bo_fence_pin },
    { "deferred_cancel_stale",    kp_case_deferred_cancel_stale },
    { "priority_aging",           kp_case_priority_aging },
    { "cap_reset_close",          kp_case_cap_reset_close }
};

int main(int argc, char **argv)
{
    size_t i;
    printf("PROFILE mode=%s kernel_build=%u default_job_slots=%u\n",
           KP_MODE_NAME, (unsigned)LITENPU_CFG_KERNEL_BUILD,
           (unsigned)LITENPU_DEFAULT_JOB_SLOTS);
    if (argc != 2) {
        fprintf(stderr, "usage: %s <case>\n", (argc > 0) ? argv[0] : "probe");
        return 2;
    }
    for (i = 0u; i < sizeof(g_kp_cases) / sizeof(g_kp_cases[0]); ++i) {
        if (strcmp(g_kp_cases[i].name, argv[1]) == 0) {
            int rc = g_kp_cases[i].fn();
            if (rc != 0) {
                printf("CASE %s FAIL\n", argv[1]);
                return 1;
            }
            printf("CASE %s OK\n", argv[1]);
            return 0;
        }
    }
    fprintf(stderr, "unknown case: %s\n", argv[1]);
    return 2;
}
'''


KERNEL_UAPI_PROBE_C = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_drv.h"
#include "litenpu_internal.h"

unsigned long jiffies;

#define KU_NUM_CORES_ONE          1u
#define KU_NUM_CORES_TWO          2u
#define KU_SIMD_K                 8u
#define KU_LANES_N                8u
#define KU_DMA_BYTES              16u
#define KU_TILE_M                 16u
#define KU_TILE_N                 16u
#define KU_TILE_K                 16u
#define KU_ONCHIP_KB              64u
#define KU_VRAM_BYTES             0x10000000ULL
#define KU_BO_SIZE_BYTES          4096u
#define KU_SMALL_BO_BYTES         32u
#define KU_FILL_ROW_BYTES         64u
#define KU_MAX_ALLOCS             128u
#define KU_WAIT_TIMEOUT_MS        1u
#define KU_WAIT_LONG_MS           100u
#define KU_FAULT_FEATURE_BIT      (1u << 31)
#define KU_BIND_FLAGS_INVALID     (1u << 3)
#define KU_SUBMIT_FLAGS_INVALID   (1u << 2)
#define KU_REPEAT_INVALID         (NPU_UAPI_MAX_REPEAT + 1u)
#define KU_BINDINGS_INVALID       (NPU_UAPI_MAX_BINDINGS + 1u)
#define KU_DESCS_INVALID          (NPU_UAPI_MAX_DESCS + 1u)
#define KU_RELOCS_INVALID         (NPU_UAPI_MAX_RELOCS + 1u)
#define KU_FOREIGN_HANDLE         900u
#define KU_SPACE_RAW_DPU          0u
#define KU_SPACE_ONCHIP_DPU       7u

#define KU_CHECK(name, cond) \
    do { \
        if (cond) { \
            printf("PASS %s\n", (name)); \
        } else { \
            printf("FAIL %s line %d\n", (name), __LINE__); \
            return 1; \
        } \
    } while (0)

/* Fake Kernel Transport & CSR State ------------------------------------------------------------ */

typedef struct {
    u32 wptr;
    u32 rptr;
    u32 completed_seq;
    u32 status;
    u32 irq_status;
    u32 irq_enable;
    u32 perf;
    u32 stall;
    u64 ring_base;
    u32 ring_order;
    u64 base_regs[8];
    bool held;
    u32 held_wptr;
    u32 held_jobs;
    bool fault_next;
    u32 fault_mask;
    bool cyc_script_en;
    bool cyc_hold_first;
    bool cyc_busy;
    u32 cyc_script_n;
    u32 cyc_script_idx;
    u32 cyc_script_perf[8];
    u32 cyc_script_stall[8];
    u32 info_hw_info;
    u32 npu_clk_hz;
    u32 sys_clk_hz;
    u32 hw_config_id;
    u64 total_busy;
    u64 total_stall;
} ku_core_t;

typedef struct {
    u64  dev_addr;
    void *ptr;
    u64  size;
    bool freed;
} ku_alloc_t;

static ku_core_t g_cores[LITENPU_MAX_CORES];
/* Optional pre-probe CSR values copied into `g_cores` by `ku_reset_transport()` (monotonic tests). */
static u32 g_init_info_hw_info[LITENPU_MAX_CORES];
static u32 g_init_npu_clk_hz[LITENPU_MAX_CORES];
static u32 g_init_sys_clk_hz[LITENPU_MAX_CORES];
static u32 g_init_hw_config_id[LITENPU_MAX_CORES];
static u64 g_init_total_busy[LITENPU_MAX_CORES];
static u64 g_init_total_stall[LITENPU_MAX_CORES];
static ku_alloc_t g_allocs[KU_MAX_ALLOCS];
static int g_nallocs;
static u64 g_next_dev_addr = 0x10000000ULL;
static int g_bo_alloc_calls;
static int g_bo_free_calls;
static int g_prep_calls;
static int g_finish_calls;
static int g_file_frees;

static int ku_any_alloc_freed(void)
{
    int i;
    for (i = 0; i < KU_MAX_ALLOCS; ++i) {
        if (g_allocs[i].ptr != NULL && g_allocs[i].freed) {
            return 1;
        }
    }
    return 0;
}

static bool ku_bo_freed(u64 dev_addr)
{
    int i;
    for (i = 0; i < KU_MAX_ALLOCS; ++i) {
        if (g_allocs[i].dev_addr == dev_addr && g_allocs[i].ptr != NULL) {
            return g_allocs[i].freed;
        }
    }
    return true;
}

static bool ku_all_allocs_freed(void)
{
    int i;
    for (i = 0; i < KU_MAX_ALLOCS; ++i) {
        if (g_allocs[i].ptr != NULL && !g_allocs[i].freed) {
            return false;
        }
    }
    return true;
}

static int ku_count_unfreed_allocs(void)
{
    int i;
    int n = 0;
    for (i = 0; i < KU_MAX_ALLOCS; ++i) {
        if (g_allocs[i].ptr != NULL && !g_allocs[i].freed) {
            n++;
        }
    }
    return n;
}

static void ku_reset_transport(void)
{
    u32 c;

    memset(g_cores, 0, sizeof(g_cores));
    for (c = 0u; c < LITENPU_MAX_CORES; ++c) {
        g_cores[c].info_hw_info = g_init_info_hw_info[c];
        g_cores[c].npu_clk_hz = g_init_npu_clk_hz[c];
        g_cores[c].sys_clk_hz = g_init_sys_clk_hz[c];
        g_cores[c].hw_config_id = g_init_hw_config_id[c];
        g_cores[c].total_busy = g_init_total_busy[c];
        g_cores[c].total_stall = g_init_total_stall[c];
    }
    memset(g_allocs, 0, sizeof(g_allocs));
    g_nallocs = 0;
    g_next_dev_addr = 0x10000000ULL;
    g_bo_alloc_calls = 0;
    g_bo_free_calls = 0;
    g_prep_calls = 0;
    g_finish_calls = 0;
    jiffies = 0UL;
}

static u32 ku_caps0(void)
{
    return ((u32)LITENPU_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
           ((u32)KU_SIMD_K << LITENPU_CAPS0_SIMD_K_SHIFT) |
           ((u32)KU_LANES_N << LITENPU_CAPS0_LANES_N_SHIFT) |
           ((u32)KU_DMA_BYTES << LITENPU_CAPS0_DMA_BYTES_SHIFT);
}

static u32 ku_caps1(void)
{
    return ((u32)KU_TILE_M << LITENPU_CAPS1_TILE_M_SHIFT) |
           ((u32)KU_TILE_N << LITENPU_CAPS1_TILE_N_SHIFT) |
           ((u32)KU_TILE_K << LITENPU_CAPS1_TILE_K_SHIFT) |
           (1u << LITENPU_CAPS1_NUM_ENGINES_SHIFT);
}

static u32 ku_topology(void)
{
    return (48u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
           ((u32)KU_ONCHIP_KB << LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT);
}

static u32 ku_dtype_mask(void)
{
    return (1u << LITENPU_DTYPE_INT8) | (1u << LITENPU_DTYPE_UINT8) |
           (1u << LITENPU_DTYPE_INT4) | (1u << LITENPU_DTYPE_UINT4);
}

static u32 ku_cmdq_status(const ku_core_t *kc)
{
    if (kc->held || kc->cyc_busy) {
        return LITENPU_CMDQ_STATUS_BUSY;
    }
    if ((kc->status & LITENPU_STATUS_ERR_MASK) != 0u) {
        u32 st = LITENPU_CMDQ_STATUS_ERR;
        if ((kc->status & LITENPU_STATUS_DMA_ERR) != 0u) st |= LITENPU_CMDQ_STATUS_DMA_ERR;
        if ((kc->status & LITENPU_STATUS_CFG_ERR) != 0u) st |= LITENPU_CMDQ_STATUS_CFG_ERR;
        if ((kc->status & LITENPU_STATUS_DMA_TIMEOUT) != 0u) st |= LITENPU_CMDQ_STATUS_DMA_TIMEOUT;
        return st;
    }
    return (kc->wptr == kc->rptr) ? (u32)LITENPU_CMDQ_STATUS_IDLE : (u32)LITENPU_CMDQ_STATUS_BUSY;
}

static u32 ku_reg_read32(struct npu_dev *nd, u32 core_id, u32 offset)
{
    ku_core_t *kc;
    (void)nd;
    if (core_id >= LITENPU_MAX_CORES || core_id >= KU_NUM_CORES_TWO + 1u) {
        return 0u;
    }
    kc = &g_cores[core_id];
    if (offset >= LITENPU_REG_BASE_REG0_LO && offset <= LITENPU_REG_BASE_REG7_HI &&
        (offset & 3u) == 0u) {
        u32 idx = (offset - LITENPU_REG_BASE_REG0_LO) >> 3;
        return (offset & 4u) ? (u32)(kc->base_regs[idx] >> 32)
                             : (u32)(kc->base_regs[idx] & 0xFFFFFFFFULL);
    }
    switch (offset) {
    case LITENPU_REG_CAPS0:              return ku_caps0();
    case LITENPU_REG_CAPS1:              return ku_caps1();
    case LITENPU_REG_DTYPE_MASK:         return ku_dtype_mask();
    case LITENPU_REG_FEATURE_MASK:       return LITENPU_FEAT_FULL;
    case LITENPU_REG_TOPOLOGY_INFO:      return ku_topology();
    case LITENPU_REG_VRAM_BYTES_LO:      return (u32)(KU_VRAM_BYTES & 0xFFFFFFFFULL);
    case LITENPU_REG_VRAM_BYTES_HI:      return (u32)(KU_VRAM_BYTES >> 32);
    case LITENPU_REG_STATUS:             return (kc->held || kc->cyc_busy) ?
                                                      (u32)LITENPU_STATUS_BUSY : kc->status;
    case LITENPU_REG_CMDQ_STATUS:        return ku_cmdq_status(kc);
    case LITENPU_REG_CMDQ_RPTR:          return kc->rptr;
    case LITENPU_REG_CMDQ_COMPLETED_SEQ: return kc->completed_seq;
    case LITENPU_REG_CMDQ_WPTR:          return kc->held ? kc->held_wptr : kc->wptr;
    case LITENPU_REG_CMDQ_ERR_IDX:       return 0u;
    case LITENPU_REG_IRQ_STATUS:         return kc->irq_status;
    case LITENPU_REG_IRQ_ENABLE:         return kc->irq_enable;
    case LITENPU_REG_PERF_CYCLES:        return kc->perf;
    case LITENPU_REG_PERF_STALL_CYCLES:  return kc->stall;
    case LITENPU_REG_INFO_HW_INFO:       return kc->info_hw_info;
    case LITENPU_REG_INFO_NPU_CLK_HZ:    return kc->npu_clk_hz;
    case LITENPU_REG_INFO_SYS_CLK_HZ:    return kc->sys_clk_hz;
    case LITENPU_REG_INFO_HW_CONFIG_ID:  return kc->hw_config_id;
    case LITENPU_REG_TOTAL_BUSY_CYCLES_LO:
        return (u32)(kc->total_busy & 0xFFFFFFFFULL);
    case LITENPU_REG_TOTAL_BUSY_CYCLES_HI:
        return (u32)(kc->total_busy >> 32);
    case LITENPU_REG_TOTAL_STALL_CYCLES_LO:
        return (u32)(kc->total_stall & 0xFFFFFFFFULL);
    case LITENPU_REG_TOTAL_STALL_CYCLES_HI:
        return (u32)(kc->total_stall >> 32);
    default:                             return 0u;
    }
}

static void ku_reg_write32(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{
    ku_core_t *kc;
    (void)nd;
    if (core_id >= LITENPU_MAX_CORES || core_id >= KU_NUM_CORES_TWO + 1u) {
        return;
    }
    kc = &g_cores[core_id];
    if (offset >= LITENPU_REG_BASE_REG0_LO && offset <= LITENPU_REG_BASE_REG7_HI &&
        (offset & 3u) == 0u) {
        u32 idx = (offset - LITENPU_REG_BASE_REG0_LO) >> 3;
        if ((offset & 4u) != 0u) {
            kc->base_regs[idx] = (kc->base_regs[idx] & 0xFFFFFFFFULL) | (((u64)val) << 32);
        } else {
            kc->base_regs[idx] = (kc->base_regs[idx] & 0xFFFFFFFF00000000ULL) | (u64)val;
        }
        return;
    }
    switch (offset) {
    case LITENPU_REG_CTRL:
        if ((val & LITENPU_CTRL_SOFT_RESET) != 0u) {
            kc->wptr = 0u;
            kc->rptr = 0u;
            kc->completed_seq = 0u;
            kc->status = 0u;
            kc->irq_status = 0u;
            kc->perf = 0u;
            kc->stall = 0u;
            kc->held = false;
            kc->held_wptr = 0u;
            kc->held_jobs = 0u;
            kc->fault_next = false;
            kc->fault_mask = 0u;
        }
        break;
    case LITENPU_REG_CMDQ_CTRL:
        if (val != 0u) {
            kc->wptr = 0u;
            kc->rptr = 0u;
            kc->status &= ~LITENPU_STATUS_ERR_MASK;
            kc->irq_status = 0u;
            if (kc->cyc_script_en) {
                kc->perf = 0u;
                kc->stall = 0u;
            }
            kc->held = false;
            kc->held_wptr = 0u;
            kc->held_jobs = 0u;
            kc->fault_next = false;
            kc->fault_mask = 0u;
        }
        break;
    case LITENPU_REG_IRQ_STATUS:
        kc->irq_status &= ~val;
        break;
    case LITENPU_REG_IRQ_ENABLE:
        kc->irq_enable = val & LITENPU_IRQ_ALL_MASK;
        break;
    case LITENPU_REG_CMDQ_RING_BASE_LO:
        kc->ring_base = (kc->ring_base & 0xFFFFFFFF00000000ULL) | (u64)val;
        break;
    case LITENPU_REG_CMDQ_RING_BASE_HI:
        kc->ring_base = (kc->ring_base & 0xFFFFFFFFULL) | (((u64)val) << 32);
        break;
    case LITENPU_REG_CMDQ_RING_ORDER:
        kc->ring_order = val;
        break;
    case LITENPU_REG_CMDQ_WPTR:
        if (kc->held) {
            kc->held_wptr = val;
            kc->held_jobs += 1u;
            return;
        }
        if (kc->cyc_script_en && kc->cyc_hold_first) {
            /* Start the first activation and keep it busy until the test releases it. */
            kc->cyc_hold_first = false;
            kc->cyc_busy = true;
            kc->wptr = val;
            kc->perf = 0u;
            kc->stall = 0u;
            return;
        }
        if (val == kc->rptr) {
            /* No new work pending (e.g. pointer reset to 0): no activation/completion. */
            kc->wptr = val;
            return;
        }
        kc->wptr = val;
        if (kc->fault_next) {
            kc->status = kc->fault_mask & LITENPU_STATUS_ERR_MASK;
            kc->irq_status |= LITENPU_IRQ_ERR_HALT;
            kc->fault_next = false;
            return;
        }
        kc->rptr = val;
        kc->completed_seq += 1u;
        kc->status = LITENPU_STATUS_DONE;
        kc->irq_status |= LITENPU_IRQ_FENCE_DONE;
        if (kc->cyc_script_en) {
            u32 idx = kc->cyc_script_idx;
            u32 n = kc->cyc_script_n;
            /* Model a fresh activation: PERF_* reset to 0 then run to this job's count. */
            kc->perf  = (idx < n) ? kc->cyc_script_perf[idx] : 0u;
            kc->stall = (idx < n) ? kc->cyc_script_stall[idx] : 0u;
            kc->total_busy  += (u64)kc->perf;
            kc->total_stall += (u64)kc->stall;
            if (idx < n) {
                kc->cyc_script_idx = idx + 1u;
            }
        } else {
            kc->perf += 1u;
            kc->total_busy += 1u;
        }
        break;
    default:
        break;
    }
}

static void ku_hold_core(u32 core_id)
{
    ku_core_t *kc = &g_cores[core_id];
    kc->held = true;
    kc->held_wptr = kc->wptr;
    kc->held_jobs = 0u;
}

/* Complete the currently held scripted activation using the next scripted cycle counts. */
static void ku_cyc_complete_held(u32 core_id)
{
    ku_core_t *kc = &g_cores[core_id];
    u32 idx = kc->cyc_script_idx;
    u32 n = kc->cyc_script_n;

    if (idx < n) {
        kc->perf  = kc->cyc_script_perf[idx];
        kc->stall = kc->cyc_script_stall[idx];
        kc->total_busy  += (u64)kc->perf;
        kc->total_stall += (u64)kc->stall;
        kc->cyc_script_idx = idx + 1u;
    } else {
        kc->perf = 0u;
        kc->stall = 0u;
    }
    kc->rptr = kc->wptr;
    kc->completed_seq += 1u;
    kc->status = LITENPU_STATUS_DONE;
    kc->irq_status |= LITENPU_IRQ_FENCE_DONE;
    kc->cyc_busy = false;
}

static void ku_release_core(u32 core_id)
{
    ku_core_t *kc = &g_cores[core_id];
    if (!kc->held) {
        return;
    }
    kc->held = false;
    kc->wptr = kc->held_wptr;
    kc->rptr = kc->held_wptr;
    kc->completed_seq += kc->held_jobs;
    kc->held_jobs = 0u;
    kc->status = LITENPU_STATUS_DONE;
    kc->irq_status |= LITENPU_IRQ_FENCE_DONE;
    kc->perf += 1u;
}

static void ku_fault_next(u32 core_id, u32 status_mask)
{
    g_cores[core_id].fault_next = true;
    g_cores[core_id].fault_mask = status_mask;
}

static int ku_transport_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
    u64 align;
    u64 eff;
    u64 addr;
    size_t nbytes;
    void *buf;
    (void)nd;
    if (bo == NULL || bo->alloc_size == 0ULL) {
        return -EINVAL;
    }
    eff = bo->alloc_size;
    nbytes = (eff > (u64)(~(size_t)0u)) ? 0u : (size_t)eff;
    if (nbytes == 0u) {
        return -EINVAL;
    }
    align = (bo->pool_off != 0ULL) ? bo->pool_off : (u64)LITENPU_ALIGN_BYTES;
    if (align < (u64)LITENPU_ALIGN_BYTES) {
        align = (u64)LITENPU_ALIGN_BYTES;
    }
    addr = (g_next_dev_addr + align - 1ULL) & ~(align - 1ULL);
    g_next_dev_addr = addr + eff + (u64)LITENPU_ALIGN_BYTES;
    buf = calloc(1u, nbytes);
    if (buf == NULL) {
        return -ENOMEM;
    }
    bo->dev_addr = addr;
    bo->phys_addr = addr;
    bo->kvaddr = buf;
    bo->dma_handle = (dma_addr_t)addr;
    bo->is_dma_alloc = true;
    if (g_nallocs < KU_MAX_ALLOCS) {
        g_allocs[g_nallocs].dev_addr = addr;
        g_allocs[g_nallocs].ptr = buf;
        g_allocs[g_nallocs].size = eff;
        g_allocs[g_nallocs].freed = false;
        g_nallocs++;
    }
    g_bo_alloc_calls++;
    return 0;
}

static void ku_transport_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
    int i;
    (void)nd;
    if (bo == NULL) {
        return;
    }
    for (i = 0; i < KU_MAX_ALLOCS; ++i) {
        if (g_allocs[i].ptr != NULL && g_allocs[i].dev_addr == bo->dev_addr) {
            g_allocs[i].freed = true;
            break;
        }
    }
    if (bo->kvaddr != NULL) {
        free(bo->kvaddr);
        bo->kvaddr = NULL;
    }
    g_bo_free_calls++;
}

static int ku_transport_bo_mmap(struct npu_dev *nd, struct npu_bo *bo, struct vm_area_struct *vma)
{
    (void)nd; (void)bo; (void)vma;
    return -EOPNOTSUPP;
}

static int ku_transport_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
    (void)nd; (void)bo; (void)off; (void)len; (void)dir;
    g_prep_calls++;
    return 0;
}

static int ku_transport_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
    (void)nd; (void)bo; (void)off; (void)len; (void)dir;
    g_finish_calls++;
    return 0;
}

static u64 ku_transport_dma_phys_offset(struct npu_dev *nd, u32 core_id)
{
    (void)nd; (void)core_id;
    return 0ULL;
}

static void ku_transport_dev_release(struct npu_dev *nd)
{
    (void)nd;
}

static const struct npu_transport_ops g_ku_transport = {
    .name                 = "fake-kernel",
    .reg_read32           = ku_reg_read32,
    .reg_write32          = ku_reg_write32,
    .bo_alloc             = ku_transport_bo_alloc,
    .bo_free              = ku_transport_bo_free,
    .bo_mmap              = ku_transport_bo_mmap,
    .prep_for_device      = ku_transport_prep,
    .finish_for_cpu       = ku_transport_finish,
    .async_h2c            = NULL,
    .async_c2h            = NULL,
    .wait_dma             = NULL,
    .get_dma_phys_offset  = ku_transport_dma_phys_offset,
    .dev_release          = ku_transport_dev_release
};

/* File & Device Helpers ------------------------------------------------------------------------ */

static void ku_file_release(struct kref *ref)
{
    struct npu_file *nf = container_of(ref, struct npu_file, refcount);
    g_file_frees++;
    free(nf);
}

void npu_file_put(struct npu_file *nf)
{
    if (nf != NULL) {
        kref_put(&nf->refcount, ku_file_release);
    }
}

int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr, unsigned long pfn,
                    unsigned long size, unsigned long prot)
{
    (void)vma; (void)addr; (void)pfn; (void)size; (void)prot;
    return -EOPNOTSUPP;
}

static struct npu_file *ku_new_file(struct npu_dev *nd)
{
    struct npu_file *nf = (struct npu_file *)calloc(1u, sizeof(*nf));
    if (nf == NULL) {
        return NULL;
    }
    kref_init(&nf->refcount);
    nf->nd = nd;
    INIT_LIST_HEAD(&nf->bo_list);
    INIT_LIST_HEAD(&nf->graph_list);
    INIT_LIST_HEAD(&nf->fence_list);
    return nf;
}

static int ku_setup(struct npu_dev **nd_out, struct npu_file **nf_out, u32 num_cores)
{
    struct npu_dev *nd;
    struct npu_file *nf;
    int rc;

    ku_reset_transport();
    nd = (struct npu_dev *)calloc(1u, sizeof(*nd));
    if (nd == NULL) {
        return -ENOMEM;
    }
    nd->transport = &g_ku_transport;
    nd->num_cores = num_cores;
    nd->num_irqs = 0u;
    nd->pool_size = 0ULL;
    npu_mem_backend_init_kind(nd, NPU_MEM_KIND_VRAM, false, true, NULL);
    kref_init(&nd->refcount);
    mutex_init(&nd->obj_lock);
    idr_init(&nd->bo_idr);
    idr_init(&nd->graph_idr);
    idr_init(&nd->fence_idr);
    spin_lock_init(&nd->irq_lock);
    init_waitqueue_head(&nd->irq_wq);
    atomic_set(&nd->irq_seq, 0);
    atomic_set(&nd->irq_pending_mask, 0);

    rc = npu_pool_init(nd);
    if (rc != 0) {
        free(nd);
        return rc;
    }
    rc = npu_queue_init(nd);
    if (rc != 0) {
        npu_pool_destroy(nd);
        free(nd);
        return rc;
    }
    nf = ku_new_file(nd);
    if (nf == NULL) {
        npu_queue_shutdown(nd);
        npu_pool_destroy(nd);
        free(nd);
        return -ENOMEM;
    }
    *nd_out = nd;
    *nf_out = nf;
    return 0;
}

static void ku_release_file_full(struct npu_file *nf)
{
    struct npu_dev *nd = nf->nd;
    mutex_lock(&nd->obj_lock);
    nf->closing = true;
    mutex_unlock(&nd->obj_lock);
    npu_queue_release_file(nf);
    npu_graph_release_file(nf);
    npu_mem_release_file(nf);
    npu_file_put(nf);
}

static void ku_teardown(struct npu_dev *nd)
{
    if (nd == NULL) {
        return;
    }
    npu_queue_shutdown(nd);
    npu_pool_destroy(nd);
    idr_destroy(&nd->bo_idr);
    idr_destroy(&nd->graph_idr);
    idr_destroy(&nd->fence_idr);
    mutex_destroy(&nd->obj_lock);
    free(nd);
}

/* Graph Descriptor / IOCTL Helpers -------------------------------------------------------------- */

static u32 ku_w15(u32 in, u32 w, u32 epi, u32 out, u32 in2, u32 lut)
{
    return (in << LITENPU_W15_IN_SPACE_SHIFT) |
           (w << LITENPU_W15_WEIGHT_SPACE_SHIFT) |
           (epi << LITENPU_W15_EPI_SPACE_SHIFT) |
           (out << LITENPU_W15_OUT_SPACE_SHIFT) |
           (in2 << LITENPU_W15_IN2_SPACE_SHIFT) |
           (lut << LITENPU_W15_LUT_SPACE_SHIFT);
}

static void ku_make_fill_desc(litenpu_hw_tile_desc_t *d)
{
    memset(d, 0, sizeof(*d));
    d->flags = ((u32)LITENPU_HW_OP_DMA_2D_OP << LITENPU_FLAG_OP_MODE_SHIFT) |
               ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_IN_DTYPE_SHIFT) |
               ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_W_DTYPE_SHIFT) |
               ((u32)LITENPU_DTYPE_INT8 << LITENPU_FLAG_OUT_DTYPE_SHIFT);
    d->addr_space_cfg = ku_w15(LITENPU_SPACE_INPUT, LITENPU_SPACE_WEIGHTS,
                               LITENPU_SPACE_AUX_KV, LITENPU_SPACE_OUTPUT,
                               LITENPU_SPACE_LUT, LITENPU_SPACE_LUT);
    d->window_cfg = (u32)LITENPU_DMA_OP_FILL_CONST;
    d->spatial_cfg = 1u; /* r_chunk = 1 -> out span = k_len bytes */
    d->k_len = KU_FILL_ROW_BYTES;
    d->out_row_stride = KU_FILL_ROW_BYTES;
    d->out_base = 0u;
}

static int ku_graph_create_raw(
    struct npu_file *nf, const struct npu_ioc_graph_create *in, struct npu_ioc_graph_create *out)
{
    struct npu_ioc_graph_create ioc = *in;
    long rc = npu_ioctl_graph_create(nf, (unsigned long)&ioc);
    if (out != NULL) {
        *out = ioc;
    }
    return (int)rc;
}

static int ku_graph_create(
    struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
    u32 required_features, u32 flags, u32 num_relocs, u64 relocs_ptr,
    u32 *handle_out, u32 *used_mask_out)
{
    struct npu_ioc_graph_create ioc;
    int rc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.descs_ptr = (u64)(uintptr_t)descs;
    ioc.relocs_ptr = relocs_ptr;
    ioc.num_descs = num_descs;
    ioc.num_relocs = num_relocs;
    ioc.required_features = required_features;
    ioc.flags = flags;
    rc = ku_graph_create_raw(nf, &ioc, &ioc);
    if (rc == 0) {
        if (handle_out != NULL) {
            *handle_out = ioc.graph_handle;
        }
        if (used_mask_out != NULL) {
            *used_mask_out = ioc.used_space_mask;
        }
    }
    return rc;
}

/* Graph Create v2 Helpers ---------------------------------------------------------------------- */

static int ku_graph_create_v2_raw(
    struct npu_file *nf, const struct npu_ioc_graph_create_v2 *in,
    struct npu_ioc_graph_create_v2 *out)
{
    struct npu_ioc_graph_create_v2 ioc = *in;
    long rc = npu_ioctl_graph_create_v2(nf, (unsigned long)&ioc);
    if (out != NULL) {
        *out = ioc;
    }
    return (int)rc;
}

static int ku_graph_create_v2_ex(
    struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
    const struct npu_graph_reloc_v2 *relocs, u32 num_relocs,
    u32 required_features, u32 flags, u32 abi_version, u32 struct_size,
    u32 reserved0, u32 reserved1, u32 *handle_out, u32 *used_mask_out)
{
    struct npu_ioc_graph_create_v2 ioc;
    int rc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.descs_ptr = (descs != NULL) ? (u64)(uintptr_t)descs : 0ULL;
    ioc.relocs_ptr = (relocs != NULL && num_relocs > 0u)
        ? (u64)(uintptr_t)relocs : 0ULL;
    ioc.num_descs = num_descs;
    ioc.num_relocs = num_relocs;
    ioc.required_features = required_features;
    ioc.flags = flags;
    ioc.abi_version = abi_version;
    ioc.struct_size = struct_size;
    ioc.reserved0 = reserved0;
    ioc.reserved1 = reserved1;
    rc = ku_graph_create_v2_raw(nf, &ioc, &ioc);
    if (rc == 0) {
        if (handle_out != NULL) {
            *handle_out = ioc.graph_handle;
        }
        if (used_mask_out != NULL) {
            *used_mask_out = ioc.used_space_mask;
        }
    }
    return rc;
}

static int ku_graph_create_v2(
    struct npu_file *nf, const litenpu_hw_tile_desc_t *descs, u32 num_descs,
    const struct npu_graph_reloc_v2 *relocs, u32 num_relocs,
    u32 required_features, u32 flags, u32 *handle_out, u32 *used_mask_out)
{
    return ku_graph_create_v2_ex(
        nf, descs, num_descs, relocs, num_relocs, required_features, flags,
        NPU_UAPI_ABI_VERSION, (u32)sizeof(struct npu_ioc_graph_create_v2),
        0u, 0u, handle_out, used_mask_out);
}

static void ku_make_set_base_desc(litenpu_hw_tile_desc_t *d, u32 space_id, u8 irq_fence)
{
    uint32_t w[16];
    lp_hwd_desc_make_set_base(w, (u8)space_id, 0ULL, irq_fence);
    memcpy(d, w, sizeof(*d));
}

static void ku_make_nop_desc(litenpu_hw_tile_desc_t *d, u8 irq_fence)
{
    uint32_t w[16];
    lp_hwd_desc_make_nop_fence(w, irq_fence);
    memcpy(d, w, sizeof(*d));
}

static u32 ku_desc_opcode(const litenpu_hw_tile_desc_t *d)
{
    uint32_t w[16];
    lp_hwd_desc_unpack((const uint8_t *)d, w);
    return lp_hwd_get_addr_space_cfg_opcode(
        lp_hwd_get_field_word(w, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD));
}

static u32 ku_desc_op_space(const litenpu_hw_tile_desc_t *d)
{
    uint32_t w[16];
    lp_hwd_desc_unpack((const uint8_t *)d, w);
    return lp_hwd_get_addr_space_cfg_op_space_id(
        lp_hwd_get_field_word(w, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD));
}

static u32 ku_desc_irq_fence(const litenpu_hw_tile_desc_t *d)
{
    uint32_t w[16];
    lp_hwd_desc_unpack((const uint8_t *)d, w);
    return lp_hwd_get_addr_space_cfg_irq_fence(
        lp_hwd_get_field_word(w, LP_HWD_FIELD_ADDR_SPACE_CFG_WORD));
}

static u32 ku_desc_word_field(const litenpu_hw_tile_desc_t *d, u32 word_idx)
{
    uint32_t w[16];
    lp_hwd_desc_unpack((const uint8_t *)d, w);
    return lp_hwd_get_field_word(w, word_idx);
}

static u64 ku_desc_set_base_payload(const litenpu_hw_tile_desc_t *d)
{
    uint32_t w[16];
    u64 lo;
    u64 hi;
    lp_hwd_desc_unpack((const uint8_t *)d, w);
    lo = (u64)lp_hwd_get_field_word(w, LP_HWD_FIELD_IN_BASE_WORD);
    hi = (u64)lp_hwd_get_field_word(w, LP_HWD_FIELD_WEIGHT_BASE_WORD);
    return (hi << 32) | lo;
}

static const litenpu_hw_tile_desc_t *ku_ring_desc(const struct npu_dev *nd, u32 pos)
{
    const litenpu_core_state_t *core = &nd->ldev->cores[0];
    return &core->ring_host[pos & core->ring_mask];
}

static int ku_bo_create(struct npu_file *nf, u64 size, u32 flags, u32 *handle_out)
{
    struct npu_ioc_bo_create ioc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.size = size;
    ioc.flags = flags;
    ioc.align = 0u;
    ioc.space_hint = NPU_SPACE_ARENA;
    {
        long rc = npu_ioctl_bo_create(nf, (unsigned long)&ioc);
        if (rc == 0 && handle_out != NULL) {
            *handle_out = ioc.handle;
        }
        return (int)rc;
    }
}

static int ku_bo_destroy(struct npu_file *nf, u32 handle)
{
    struct npu_ioc_bo_destroy ioc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.handle = handle;
    return (int)npu_ioctl_bo_destroy(nf, (unsigned long)&ioc);
}

static u64 ku_bo_dev_addr(struct npu_file *nf, u32 handle)
{
    int err = 0;
    struct npu_bo *bo = npu_bo_lookup_get(nf, handle, &err);
    u64 addr = 0ULL;
    if (bo != NULL) {
        addr = bo->dev_addr;
        npu_bo_put(bo);
    }
    return addr;
}

static void ku_fill_binding(struct npu_space_binding *b, u32 space_id, u32 handle, u64 offset)
{
    memset(b, 0, sizeof(*b));
    b->space_id = space_id;
    b->bo_handle = handle;
    b->offset = offset;
    b->flags = NPU_BIND_READ | NPU_BIND_WRITE;
}

static int ku_submit(
    struct npu_file *nf, u32 graph_handle, const struct npu_space_binding *binds,
    u32 num_bindings, u32 priority, u32 flags, u32 repeat, u32 *fence_out)
{
    struct npu_ioc_submit ioc;
    long rc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.bindings_ptr = (binds != NULL) ? (u64)(uintptr_t)binds : 0ULL;
    ioc.graph_handle = graph_handle;
    ioc.num_bindings = num_bindings;
    ioc.priority = priority;
    ioc.flags = flags;
    ioc.repeat = repeat;
    rc = npu_ioctl_submit(nf, (unsigned long)&ioc);
    if (rc == 0 && fence_out != NULL) {
        *fence_out = ioc.fence_id;
    }
    return (int)rc;
}

static int ku_wait(
    struct npu_file *nf, u32 fence_id, u32 timeout_ms, struct npu_ioc_wait *out)
{
    struct npu_ioc_wait ioc;
    long rc;
    memset(&ioc, 0, sizeof(ioc));
    ioc.fence_id = fence_id;
    ioc.timeout_ms = timeout_ms;
    rc = npu_ioctl_wait(nf, (unsigned long)&ioc);
    if (out != NULL) {
        *out = ioc;
    }
    return (int)rc;
}

static int ku_idr_count(const struct idr *idr)
{
    int i;
    int n = 0;
    for (i = 0; i < 64; ++i) {
        if (idr->slots[i] != NULL) {
            n++;
        }
    }
    return n;
}

/* Case 1: Actual npu_graph.c GRAPH_CREATE / Reject / Destroy Rules ----------------------------- */

static int ku_case_graph_validation(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    struct npu_file *nf2 = NULL;
    litenpu_hw_tile_desc_t d;
    litenpu_hw_tile_desc_t bad;
    u32 h = 0u;
    u32 mask = 0u;
    int rc;

    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("graph_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    ku_make_fill_desc(&d);

    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &h, &mask);
    KU_CHECK("graph_create_valid_tile",
             rc == 0 && h != 0u && (mask & (1u << (u32)LITENPU_SPACE_OUTPUT)) != 0u);
    {
        struct npu_ioc_graph_destroy dioc;
        memset(&dioc, 0, sizeof(dioc));
        KU_CHECK("graph_destroy_zero_einval",
                 npu_ioctl_graph_destroy(nf, (unsigned long)&dioc) == -EINVAL);
        dioc.graph_handle = h;
        KU_CHECK("graph_destroy_valid_ok",
                 npu_ioctl_graph_destroy(nf, (unsigned long)&dioc) == 0);
        KU_CHECK("graph_destroy_again_enoent",
                 npu_ioctl_graph_destroy(nf, (unsigned long)&dioc) == -ENOENT);
        KU_CHECK("graph_destroy_unknown_enoent",
                 npu_ioctl_graph_destroy(nf, (unsigned long)&(struct npu_ioc_graph_destroy){
                     .graph_handle = KU_FOREIGN_HANDLE }) == -ENOENT);
    }

    nf2 = ku_new_file(nd);
    KU_CHECK("graph_second_file_ok", nf2 != NULL);
    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &h, &mask);
    KU_CHECK("graph_create_second_ok", rc == 0 && h != 0u);
    {
        struct npu_ioc_graph_destroy dioc;
        memset(&dioc, 0, sizeof(dioc));
        dioc.graph_handle = h;
        KU_CHECK("graph_destroy_foreign_eperm",
                 npu_ioctl_graph_destroy(nf2, (unsigned long)&dioc) == -EPERM);
        KU_CHECK("graph_owner_destroy_ok",
                 npu_ioctl_graph_destroy(nf, (unsigned long)&dioc) == 0);
    }

    KU_CHECK("graph_reject_flags",
             ku_graph_create(nf, &d, 1u, 0u, 1u, 0u, 0ULL, &h, &mask) == -EINVAL);
    KU_CHECK("graph_reject_zero_descs",
             ku_graph_create(nf, &d, 0u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);
    KU_CHECK("graph_reject_too_many_descs",
             ku_graph_create(nf, &d, KU_DESCS_INVALID, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);
    {
        struct npu_ioc_graph_create ioc;
        memset(&ioc, 0, sizeof(ioc));
        ioc.num_descs = 1u;
        ioc.descs_ptr = 0ULL;
        KU_CHECK("graph_reject_null_descs_ptr",
                 npu_ioctl_graph_create(nf, (unsigned long)&ioc) == -EINVAL);
    }
    KU_CHECK("graph_reject_reloc_nonzero",
             ku_graph_create(nf, &d, 1u, 0u, 0u, 1u, 0x1000ULL, &h, &mask) == -EINVAL);
    KU_CHECK("graph_reject_reloc_too_many",
             ku_graph_create(nf, &d, 1u, 0u, 0u, KU_RELOCS_INVALID, 0x1000ULL, &h, &mask) == -EINVAL);
    KU_CHECK("graph_reject_required_features",
             ku_graph_create(nf, &d, 1u, KU_FAULT_FEATURE_BIT, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);

    bad = d;
    bad.addr_space_cfg = (bad.addr_space_cfg & ~(0xFu << LITENPU_W15_DESC_OPCODE_SHIFT)) |
                         (7u << LITENPU_W15_DESC_OPCODE_SHIFT);
    KU_CHECK("graph_reject_unknown_opcode",
             ku_graph_create(nf, &bad, 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);

    litenpu_hw_desc_make_set_base(&bad, (u8)LITENPU_SPACE_ARENA, 0x1000ULL, false);
    KU_CHECK("graph_reject_op_set_base",
             ku_graph_create(nf, &bad, 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);

    litenpu_hw_desc_make_nop_fence(&bad, false);
    KU_CHECK("graph_reject_nop_fence",
             ku_graph_create(nf, &bad, 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);

    nd->feature_mask_any = 0u;
    KU_CHECK("graph_reject_desc_feature_missing",
             ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);
    nd->feature_mask_any = LITENPU_FEAT_FULL;

    nf->closing = true;
    KU_CHECK("graph_reject_closing_file",
             ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EBADF);
    nf->closing = false;

    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &h, &mask);
    KU_CHECK("graph_create_for_release_ok", rc == 0 && h != 0u);
    npu_graph_release_file(nf);
    KU_CHECK("graph_release_file_cleanup", ku_idr_count(&nd->graph_idr) == 0);

    ku_release_file_full(nf2);
    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("graph_shutdown_frees_allocations", ku_all_allocs_freed());
    return 0;
}

/* Case 2: Submit Binding/Range Negatives, Fence Outcome & BO Pin Release ----------------------- */

static int ku_case_submit_bo_pins(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    struct npu_file *nf2 = NULL;
    litenpu_hw_tile_desc_t d;
    struct npu_space_binding bind;
    struct npu_space_binding binds2[2];
    struct npu_ioc_wait wioc;
    u32 g = 0u;
    u32 good_bo = 0u;
    u32 small_bo = 0u;
    u32 foreign_bo = 0u;
    u32 fence = 0u;
    u64 good_addr;
    int rc;

    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("submit_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    nf2 = ku_new_file(nd);
    KU_CHECK("submit_second_file_ok", nf2 != NULL);
    ku_make_fill_desc(&d);
    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &g, NULL);
    KU_CHECK("submit_graph_create_ok", rc == 0 && g != 0u);
    KU_CHECK("submit_bo_good_create",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &good_bo) == 0 && good_bo != 0u);
    KU_CHECK("submit_bo_small_create",
             ku_bo_create(nf, KU_SMALL_BO_BYTES, NPU_BO_FLAG_HOST_RW, &small_bo) == 0 && small_bo != 0u);
    KU_CHECK("submit_bo_foreign_create",
             ku_bo_create(nf2, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &foreign_bo) == 0 &&
             foreign_bo != 0u);
    good_addr = ku_bo_dev_addr(nf, good_bo);
    KU_CHECK("submit_good_bo_addr", good_addr != 0ULL);

    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, good_bo, 0ULL);
    KU_CHECK("submit_reject_graph_zero",
             ku_submit(nf, 0u, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    KU_CHECK("submit_reject_graph_unknown",
             ku_submit(nf, KU_FOREIGN_HANDLE, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -ENOENT);
    KU_CHECK("submit_reject_priority",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_HIGH + 1u, 0u, 1u, &fence) == -EINVAL);
    KU_CHECK("submit_reject_flags",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, KU_SUBMIT_FLAGS_INVALID, 1u, &fence) == -EINVAL);
    KU_CHECK("submit_reject_repeat",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, KU_REPEAT_INVALID, &fence) == -EINVAL);
    KU_CHECK("submit_reject_too_many_bindings",
             ku_submit(nf, g, &bind, KU_BINDINGS_INVALID, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    KU_CHECK("submit_reject_null_bindings_ptr",
             ku_submit(nf, g, NULL, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);

    bind.space_id = KU_SPACE_RAW_DPU;
    KU_CHECK("submit_reject_space_raw",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    bind.space_id = KU_SPACE_ONCHIP_DPU;
    KU_CHECK("submit_reject_space_onchip",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, good_bo, 0ULL);
    bind.flags = KU_BIND_FLAGS_INVALID;
    KU_CHECK("submit_reject_bind_flags",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, good_bo, 32ULL);
    KU_CHECK("submit_reject_unaligned_offset",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);

    ku_fill_binding(&binds2[0], NPU_SPACE_OUTPUT, good_bo, 0ULL);
    ku_fill_binding(&binds2[1], NPU_SPACE_OUTPUT, good_bo, 0ULL);
    KU_CHECK("submit_reject_duplicate_space",
             ku_submit(nf, g, binds2, 2u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);

    ku_fill_binding(&bind, NPU_SPACE_ARENA, good_bo, 0ULL);
    KU_CHECK("submit_reject_missing_space",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);

    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, KU_FOREIGN_HANDLE, 0ULL);
    KU_CHECK("submit_reject_unknown_bo",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -ENOENT);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, foreign_bo, 0ULL);
    KU_CHECK("submit_reject_foreign_bo",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EPERM);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, small_bo, 0ULL);
    KU_CHECK("submit_reject_small_bo_eacces",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EACCES);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, good_bo, KU_BO_SIZE_BYTES);
    KU_CHECK("submit_reject_offset_oob_eacces",
             ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EACCES);

    /* Valid submit + BO pin retained through BO_DESTROY until wait completes. */
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, good_bo, 0ULL);
    fence = 0u;
    rc = ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("valid_submit_ok", rc == 0 && fence != 0u);
    KU_CHECK("valid_submit_bo_not_freed", !ku_bo_freed(good_addr));
    KU_CHECK("valid_bo_destroy_ok", ku_bo_destroy(nf, good_bo) == 0);
    KU_CHECK("valid_bo_pinned_after_destroy", !ku_bo_freed(good_addr));
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("valid_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("valid_submit_wait_releases_bo", ku_bo_freed(good_addr));
    KU_CHECK("wait_again_enoent", ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc) == -ENOENT);
    KU_CHECK("bo_destroy_unknown_enoent", ku_bo_destroy(nf, KU_FOREIGN_HANDLE) == -ENOENT);
    KU_CHECK("bo_destroy_foreign_eperm", ku_bo_destroy(nf2, small_bo) == -EPERM);

    ku_release_file_full(nf2);
    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("submit_shutdown_frees_allocations", ku_all_allocs_freed());
    return 0;
}

/* Case 3: Group Fence BO Refs, Timeout Retention, Release Reset Propagation, Shutdown ---------- */

static int ku_case_group_timeout_release(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    struct npu_file *nf2 = NULL;
    litenpu_hw_tile_desc_t d;
    struct npu_space_binding bind;
    struct npu_ioc_submit subs[2];
    struct npu_ioc_submit_batch batch;
    struct npu_ioc_wait wioc;
    u32 g = 0u;
    u32 bo = 0u;
    u64 bo_addr;
    u32 sub_fences[2] = { 0u, 0u };
    u32 group_fence = 0u;
    u32 fence = 0u;
    int rc;
    int i;

    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("group_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    ku_make_fill_desc(&d);
    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &g, NULL);
    KU_CHECK("group_graph_create_ok", rc == 0 && g != 0u);

    /* A. Group fence keeps its own BO refs until group wait. */
    KU_CHECK("group_bo_create",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo) == 0 && bo != 0u);
    bo_addr = ku_bo_dev_addr(nf, bo);
    KU_CHECK("group_bo_addr", bo_addr != 0ULL);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, bo, 0ULL);
    memset(subs, 0, sizeof(subs));
    for (i = 0; i < 2; ++i) {
        subs[i].bindings_ptr = (u64)(uintptr_t)&bind;
        subs[i].graph_handle = g;
        subs[i].num_bindings = 1u;
        subs[i].priority = NPU_PRIO_NORMAL;
        subs[i].repeat = 1u;
    }
    memset(&batch, 0, sizeof(batch));
    batch.submits_ptr = (u64)(uintptr_t)subs;
    batch.fences_out_ptr = (u64)(uintptr_t)sub_fences;
    batch.num_submits = 2u;
    batch.flags = NPU_BATCH_GROUP_FENCE;
    ku_hold_core(0u);
    rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&batch);
    KU_CHECK("group_batch_submit_ok",
             rc == 0 && batch.group_fence != 0u &&
             sub_fences[0] != 0u && sub_fences[1] != 0u &&
             sub_fences[0] != sub_fences[1]);
    group_fence = batch.group_fence;
    KU_CHECK("group_bo_destroy_ok", ku_bo_destroy(nf, bo) == 0);
    KU_CHECK("group_bo_pinned_before_wait", !ku_bo_freed(bo_addr));
    ku_release_core(0u);
    rc = ku_wait(nf, sub_fences[0], KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("group_wait_sub0_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("group_fence_holds_bo_after_sub0", !ku_bo_freed(bo_addr));
    rc = ku_wait(nf, sub_fences[1], KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("group_wait_sub1_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("group_fence_holds_bo_until_group_wait",
             !ku_bo_freed(bo_addr) && ku_idr_count(&nd->fence_idr) == 1);
    rc = ku_wait(nf, group_fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("group_fence_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("group_fence_releases_bo", ku_bo_freed(bo_addr) &&
             ku_idr_count(&nd->fence_idr) == 0);

    /* A2. UAPI v3 batch flags: removed SPREAD -> -EOPNOTSUPP; unknown -> -EINVAL
     *     (unknown precedence); rejected before any fence/BO side effects. */
    {
        struct npu_ioc_submit_batch bad;

        memset(&bad, 0, sizeof(bad));
        bad.submits_ptr = (u64)(uintptr_t)subs;
        bad.num_submits = 2u;
        bad.flags = NPU_BATCH_SPREAD_REMOVED;
        rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&bad);
        KU_CHECK("group_batch_reject_spread_removed",
                 rc == -EOPNOTSUPP && bad.group_fence == 0u &&
                 ku_idr_count(&nd->fence_idr) == 0u && ku_bo_freed(bo_addr));
        bad.flags = NPU_BATCH_GROUP_FENCE | NPU_BATCH_SPREAD_REMOVED;
        rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&bad);
        KU_CHECK("group_batch_reject_group_spread_removed",
                 rc == -EOPNOTSUPP && bad.group_fence == 0u);
        bad.flags = (1u << 5);
        rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&bad);
        KU_CHECK("group_batch_reject_unknown_flag",
                 rc == -EINVAL && bad.group_fence == 0u);
        bad.flags = (1u << 5) | NPU_BATCH_SPREAD_REMOVED;
        rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&bad);
        KU_CHECK("group_batch_reject_unknown_precedence",
                 rc == -EINVAL && bad.group_fence == 0u);
    }

    /* B. Timeout returns without releasing pending fence/BO pin; later wait completes. */
    KU_CHECK("timeout_bo_create",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo) == 0 && bo != 0u);
    bo_addr = ku_bo_dev_addr(nf, bo);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, bo, 0ULL);
    ku_hold_core(0u);
    fence = 0u;
    rc = ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("timeout_submit_ok", rc == 0 && fence != 0u);
    KU_CHECK("timeout_bo_destroy_ok", ku_bo_destroy(nf, bo) == 0);
    KU_CHECK("timeout_bo_pinned", !ku_bo_freed(bo_addr));
    memset(&wioc, 0, sizeof(wioc));
    rc = ku_wait(nf, fence, KU_WAIT_TIMEOUT_MS, &wioc);
    KU_CHECK("timeout_returns_etimedout", rc == -ETIMEDOUT && wioc.status == -ETIMEDOUT);
    KU_CHECK("timeout_retains_bo_and_fence",
             !ku_bo_freed(bo_addr) && ku_idr_count(&nd->fence_idr) == 1);
    ku_release_core(0u);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("timeout_retry_wait_ok", rc == 0 && wioc.status == 0 && ku_bo_freed(bo_addr));

    /* C. Co-resident kernel clients get CORE_RESET when one fd releases in-flight work. */
    nf2 = ku_new_file(nd);
    KU_CHECK("reset_second_file_ok", nf2 != NULL);
    {
        litenpu_hw_tile_desc_t d2;
        u32 g2 = 0u;
        u32 bo1 = 0u;
        u32 bo2 = 0u;
        u32 f1 = 0u;
        u32 f2 = 0u;
        u64 addr1;
        u64 addr2;
        struct npu_space_binding b1;
        struct npu_space_binding b2;

        ku_make_fill_desc(&d2);
        rc = ku_graph_create(nf2, &d2, 1u, 0u, 0u, 0u, 0ULL, &g2, NULL);
        KU_CHECK("reset_graph2_create_ok", rc == 0 && g2 != 0u);
        KU_CHECK("reset_bo1_create",
                 ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo1) == 0 && bo1 != 0u);
        KU_CHECK("reset_bo2_create",
                 ku_bo_create(nf2, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo2) == 0 && bo2 != 0u);
        addr1 = ku_bo_dev_addr(nf, bo1);
        addr2 = ku_bo_dev_addr(nf2, bo2);
        ku_fill_binding(&b1, NPU_SPACE_OUTPUT, bo1, 0ULL);
        ku_fill_binding(&b2, NPU_SPACE_OUTPUT, bo2, 0ULL);
        ku_hold_core(0u);
        rc = ku_submit(nf, g, &b1, 1u, NPU_PRIO_NORMAL, 0u, 1u, &f1);
        KU_CHECK("reset_submit_fd1_ok", rc == 0 && f1 != 0u);
        rc = ku_submit(nf2, g2, &b2, 1u, NPU_PRIO_NORMAL, 0u, 1u, &f2);
        KU_CHECK("reset_submit_fd2_ok", rc == 0 && f2 != 0u);
        KU_CHECK("reset_bo_destroy_both",
                 ku_bo_destroy(nf, bo1) == 0 && ku_bo_destroy(nf2, bo2) == 0);
        KU_CHECK("reset_both_pinned", !ku_bo_freed(addr1) && !ku_bo_freed(addr2));

        /* fd1 close: in-flight job requires core reset -> propagates CORE_RESET to fd2. */
        ku_release_file_full(nf);
        nf = NULL;
        KU_CHECK("release_resets_cores_and_propagates_core_reset",
                 ku_bo_freed(addr1) && !ku_bo_freed(addr2));
        memset(&wioc, 0, sizeof(wioc));
        rc = ku_wait(nf2, f2, KU_WAIT_LONG_MS, &wioc);
        KU_CHECK("reset_coresident_wait_eio", rc == -EIO && wioc.status == -EIO);
        KU_CHECK("reset_coresident_releases_pin", ku_bo_freed(addr2));
        KU_CHECK("reset_coresident_old_fence_gone",
                 ku_wait(nf2, f1, KU_WAIT_LONG_MS, &wioc) == -ENOENT);
    }

    ku_release_file_full(nf2);
    KU_CHECK("release_file_refcounts_balanced", g_file_frees >= 2);
    ku_teardown(nd);
    KU_CHECK("shutdown_frees_allocations", ku_all_allocs_freed() && ku_count_unfreed_allocs() == 0);
    return 0;
}

static int ku_graph_destroy_handle(struct npu_file *nf, u32 handle)
{
    struct npu_ioc_graph_destroy d;
    memset(&d, 0, sizeof(d));
    d.graph_handle = handle;
    return (int)npu_ioctl_graph_destroy(nf, (unsigned long)&d);
}

/* Case 4: Graph Create v2 Reloc/OP_SET_BASE/NOP Binding Through Kernel + Shared Scheduler ----- */

static int ku_case_graph_reloc_binding(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    struct npu_file *nf2 = NULL;
    litenpu_hw_tile_desc_t descs[4];
    litenpu_hw_tile_desc_t descs_b[4];
    litenpu_hw_tile_desc_t descs_c[4];
    struct npu_graph_reloc_v2 rel[4];
    struct npu_graph_reloc_v2 rel_b[4];
    struct npu_graph_reloc_v2 rel_c[4];
    struct npu_space_binding binds[4];
    struct npu_ioc_wait wioc;
    struct npu_ioc_graph_create_v2 ioc_v2;
    struct npu_graph *g;
    u32 good_bo = 0u;
    u32 good2_bo = 0u;
    u32 small_bo = 0u;
    u32 foreign_bo = 0u;
    u32 temp_bo = 0u;
    u32 delta_bo = 0u;
    u32 near_bo = 0u;
    u64 good_addr;
    u64 good2_addr;
    u64 near_addr;
    u64 saved_next_dev_addr;
    u32 saved_phys_bits;
    u32 h = 0u;
    u32 mask = 0u;
    u32 h2 = 0u;
    u32 mask2 = 0u;
    u32 h3 = 0u;
    u32 mask3 = 0u;
    u32 s0;
    u32 s1;
    u32 fence = 0u;
    int rc;

    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("reloc_v2_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    nf2 = ku_new_file(nd);
    KU_CHECK("reloc_v2_second_file_ok", nf2 != NULL);
    KU_CHECK("reloc_v2_bo_good",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &good_bo) == 0 &&
             good_bo != 0u);
    KU_CHECK("reloc_v2_bo_good2",
             ku_bo_create(nf, 256u, NPU_BO_FLAG_HOST_RW, &good2_bo) == 0 &&
             good2_bo != 0u);
    KU_CHECK("reloc_v2_bo_small",
             ku_bo_create(nf, 64u, NPU_BO_FLAG_HOST_RW, &small_bo) == 0 &&
             small_bo != 0u);
    KU_CHECK("reloc_v2_bo_foreign",
             ku_bo_create(nf2, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &foreign_bo) == 0 &&
             foreign_bo != 0u);
    good_addr = ku_bo_dev_addr(nf, good_bo);
    good2_addr = ku_bo_dev_addr(nf, good2_bo);
    KU_CHECK("reloc_v2_bo_addrs", good_addr != 0ULL && good2_addr != 0ULL);

    /* Graph A: OP_SET_BASE (width64 reloc) + TILE (width32 out_base reloc) + NOP_FENCE. */
    ku_make_set_base_desc(&descs[0], NPU_SPACE_OUTPUT, 0u);
    ku_make_fill_desc(&descs[1]); /* r_chunk=1, k_len=64 -> out span 64 */
    ku_make_nop_desc(&descs[2], 0u);
    memset(rel, 0, sizeof(rel));
    rel[0].template_index = 1u;
    rel[0].field_offset = LP_HWD_FIELD_OUT_BASE_OFFSET;
    rel[0].offset = 64ULL;
    rel[0].width = NPU_GRAPH_RELOC_WIDTH_32;
    rel[0].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
    rel[0].space_id = NPU_SPACE_OUTPUT;
    rel[1].template_index = 0u;
    rel[1].field_offset = LP_HWD_FIELD_IN_BASE_OFFSET;
    rel[1].offset = 0ULL;
    rel[1].width = NPU_GRAPH_RELOC_WIDTH_64;
    rel[1].kind = NPU_GRAPH_RELOC_KIND_ABS_BASE;
    rel[1].space_id = NPU_SPACE_OUTPUT;

    rc = ku_graph_create_v2(nf, descs, 3u, rel, 2u, 0u, 0u, &h, &mask);
    KU_CHECK("reloc_v2_create_tile_setbase_nop_ok",
             rc == 0 && h != 0u &&
             mask == (1u << NPU_SPACE_OUTPUT));
    g = (struct npu_graph *)idr_find(&nd->graph_idr, h);
    KU_CHECK("reloc_v2_graph_fields",
             g != NULL && g->num_descs == 3u && g->num_relocs == 1u &&
             g->relocs != NULL && g->cmd_graph.relocs == g->relocs &&
             g->cmd_graph.num_relocs == 1u);
    KU_CHECK("reloc_v2_graph_reloc_entry",
             g->relocs[0].desc_index == 0u &&
             g->relocs[0].space_id == NPU_SPACE_OUTPUT &&
             g->relocs[0].irq_fence == 0u &&
             g->relocs[0].base_delta == 0ULL);
    KU_CHECK("reloc_v2_graph_width32_patched",
             ku_desc_word_field(&g->descs[1], LP_HWD_FIELD_OUT_BASE_WORD) == 64u);
    KU_CHECK("reloc_v2_graph_setbase_payload_zero",
             ku_desc_opcode(&g->descs[0]) == LITENPU_DESC_OP_SET_BASE &&
             ku_desc_set_base_payload(&g->descs[0]) == 0ULL);
    KU_CHECK("reloc_v2_graph_min_span",
             g->min_space_bytes[NPU_SPACE_OUTPUT] == 128ULL);
    KU_CHECK("reloc_v2_user_template_unchanged",
             descs[1].out_base == 0u);

    /* Zero-TOCTOU: mutate user descriptors/relocs after create; kernel copy is immutable. */
    descs[1].out_base = 999u;
    descs[0].in_base = 0xDEADBEEFu;
    rel[0].offset = 888ULL;
    rel[1].offset = 777ULL;

    /* Submit with good BO, inspect kernel scheduler ring (binding SET_BASE + payload 3). */
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, good_bo, 0ULL);
    s0 = nd->ldev->cores[0].sw_wptr;
    rc = ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("reloc_v2_submit_ok", rc == 0 && fence != 0u);
    s1 = nd->ldev->cores[0].sw_wptr;
    KU_CHECK("reloc_v2_ring_count_4", (s1 - s0) == 4u);
    KU_CHECK("reloc_v2_ring_binding_setbase",
             ku_desc_opcode(ku_ring_desc(nd, s0)) == LITENPU_DESC_OP_SET_BASE &&
             ku_desc_op_space(ku_ring_desc(nd, s0)) == NPU_SPACE_OUTPUT &&
             ku_desc_set_base_payload(ku_ring_desc(nd, s0)) == good_addr);
    KU_CHECK("reloc_v2_ring_payload_setbase",
             ku_desc_opcode(ku_ring_desc(nd, s0 + 1u)) == LITENPU_DESC_OP_SET_BASE &&
             ku_desc_op_space(ku_ring_desc(nd, s0 + 1u)) == NPU_SPACE_OUTPUT &&
             ku_desc_set_base_payload(ku_ring_desc(nd, s0 + 1u)) == good_addr &&
             ku_desc_irq_fence(ku_ring_desc(nd, s0 + 1u)) == 0u);
    KU_CHECK("reloc_v2_ring_tile_patched",
             ku_desc_opcode(ku_ring_desc(nd, s0 + 2u)) == LITENPU_DESC_OP_TILE &&
             ku_desc_word_field(ku_ring_desc(nd, s0 + 2u),
                                LP_HWD_FIELD_OUT_BASE_WORD) == 64u);
    KU_CHECK("reloc_v2_ring_nop_fence",
             ku_desc_opcode(ku_ring_desc(nd, s0 + 3u)) == LITENPU_DESC_OP_NOP_FENCE &&
             ku_desc_irq_fence(ku_ring_desc(nd, s0 + 3u)) == 1u);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("reloc_v2_wait_ok", rc == 0 && wioc.status == 0);

    /* Reuse same graph handle with different BO size/offset binding. */
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, good2_bo, 64ULL);
    s0 = nd->ldev->cores[0].sw_wptr;
    fence = 0u;
    rc = ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("reloc_v2_submit_second_binding_ok", rc == 0 && fence != 0u);
    s1 = nd->ldev->cores[0].sw_wptr;
    KU_CHECK("reloc_v2_ring_second_count",
             (s1 - s0) == 4u &&
             ku_desc_set_base_payload(ku_ring_desc(nd, s0)) == good2_addr + 64ULL &&
             ku_desc_set_base_payload(ku_ring_desc(nd, s0 + 1u)) == good2_addr + 64ULL &&
             ku_desc_word_field(ku_ring_desc(nd, s0 + 2u),
                                LP_HWD_FIELD_OUT_BASE_WORD) == 64u);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("reloc_v2_wait_second_ok", rc == 0 && wioc.status == 0);

    /* Submit range / binding negatives for the v2 graph. */
    ku_fill_binding(&binds[0], NPU_SPACE_ARENA, good_bo, 0ULL);
    KU_CHECK("reloc_v2_reject_missing_reloc_space",
             ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, small_bo, 0ULL);
    KU_CHECK("reloc_v2_reject_small_bo",
             ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EACCES);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, good_bo, KU_BO_SIZE_BYTES);
    KU_CHECK("reloc_v2_reject_offset_oob",
             ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EACCES);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, foreign_bo, 0ULL);
    KU_CHECK("reloc_v2_reject_foreign_bo",
             ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EPERM);
    KU_CHECK("reloc_v2_temp_bo_create",
             ku_bo_create(nf, 128u, NPU_BO_FLAG_HOST_RW, &temp_bo) == 0 && temp_bo != 0u);
    KU_CHECK("reloc_v2_temp_bo_destroy", ku_bo_destroy(nf, temp_bo) == 0);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, temp_bo, 0ULL);
    KU_CHECK("reloc_v2_reject_freed_bo",
             ku_submit(nf, h, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -ENOENT);

    KU_CHECK("reloc_v2_graph_destroy_ok", ku_graph_destroy_handle(nf, h) == 0);
    KU_CHECK("reloc_v2_graph_destroy_idr_empty", ku_idr_count(&nd->graph_idr) == 0);

    /* Graph B: reloc spaces extend used_space_mask beyond TILE operand accounting. */
    ku_make_fill_desc(&descs_b[0]);
    memset(rel_b, 0, sizeof(rel_b));
    rel_b[0].template_index = 0u;
    rel_b[0].field_offset = LP_HWD_FIELD_IN_BASE_OFFSET;
    rel_b[0].offset = 0ULL;
    rel_b[0].width = NPU_GRAPH_RELOC_WIDTH_32;
    rel_b[0].kind = NPU_GRAPH_RELOC_KIND_ABS_BASE;
    rel_b[0].space_id = NPU_SPACE_INPUT;
    rel_b[1].template_index = 0u;
    rel_b[1].field_offset = LP_HWD_FIELD_IN2_STRIDE_OFFSET;
    rel_b[1].offset = 32ULL;
    rel_b[1].width = NPU_GRAPH_RELOC_WIDTH_32;
    rel_b[1].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
    rel_b[1].space_id = NPU_SPACE_LUT;
    rc = ku_graph_create_v2(nf, descs_b, 1u, rel_b, 2u, 0u, 0u, &h2, &mask2);
    KU_CHECK("reloc_v2_reloc_space_mask_ok",
             rc == 0 && h2 != 0u &&
             (mask2 & (1u << NPU_SPACE_INPUT)) != 0u &&
             (mask2 & (1u << NPU_SPACE_OUTPUT)) != 0u &&
             (mask2 & (1u << NPU_SPACE_LUT)) != 0u);
    g = (struct npu_graph *)idr_find(&nd->graph_idr, h2);
    KU_CHECK("reloc_v2_reloc_field_patch",
             g != NULL &&
             ku_desc_word_field(&g->descs[0], LP_HWD_FIELD_IN_BASE_WORD) == 0u &&
             ku_desc_word_field(&g->descs[0], LP_HWD_FIELD_IN2_STRIDE_WORD) == 32u);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, good_bo, 0ULL);
    KU_CHECK("reloc_v2_submit_reject_unbound_reloc_only_space",
             ku_submit(nf, h2, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EINVAL);
    KU_CHECK("reloc_v2_graph_b_destroy", ku_graph_destroy_handle(nf, h2) == 0);

    /* Graph C: width64 BASE_PLUS_OFFSET delta maps to kernel base_delta and BO bounds. */
    ku_make_set_base_desc(&descs_c[0], NPU_SPACE_OUTPUT, 0u);
    ku_make_fill_desc(&descs_c[1]);
    memset(rel_c, 0, sizeof(rel_c));
    rel_c[0] = rel[0];
    rel_c[0].offset = 64ULL;
    rel_c[1] = rel[1];
    rel_c[1].offset = 0x1000ULL;
    rel_c[1].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
    rc = ku_graph_create_v2(nf, descs_c, 2u, rel_c, 2u, 0u, 0u, &h3, &mask3);
    KU_CHECK("reloc_v2_delta_graph_create_ok", rc == 0 && h3 != 0u);
    g = (struct npu_graph *)idr_find(&nd->graph_idr, h3);
    KU_CHECK("reloc_v2_delta_graph_fields",
             g != NULL && g->num_relocs == 1u &&
             g->relocs[0].base_delta == 0x1000ULL &&
             g->max_reloc_delta[NPU_SPACE_OUTPUT] == 0x1000ULL &&
             g->min_space_bytes[NPU_SPACE_OUTPUT] == 128ULL);
    /* BO too small for delta+span (128 + 128 < 0x1000 + 128) -> EACCES. */
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, good2_bo, 0ULL);
    KU_CHECK("reloc_v2_reject_delta_bo_bounds",
             ku_submit(nf, h3, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence) == -EACCES);
    /* BO large enough for delta+span (0x4000 >= 0x1000 + 128) -> success and ring base+delta. */
    KU_CHECK("reloc_v2_delta_bo_create",
             ku_bo_create(nf, 0x4000u, NPU_BO_FLAG_HOST_RW, &delta_bo) == 0 &&
             delta_bo != 0u);
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, delta_bo, 0ULL);
    s0 = nd->ldev->cores[0].sw_wptr;
    fence = 0u;
    rc = ku_submit(nf, h3, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("reloc_v2_delta_submit_ok", rc == 0 && fence != 0u);
    KU_CHECK("reloc_v2_delta_ring_payload",
             ku_desc_set_base_payload(ku_ring_desc(nd, s0 + 1u)) ==
             ku_bo_dev_addr(nf, delta_bo) + 0x1000ULL);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("reloc_v2_delta_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("reloc_v2_delta_graph_destroy", ku_graph_destroy_handle(nf, h3) == 0);

    /* Core address range: binding base fits but relocated base+delta exceeds phys bits. */
    ku_make_set_base_desc(&descs_c[0], NPU_SPACE_OUTPUT, 0u);
    ku_make_fill_desc(&descs_c[1]);
    rel_c[0] = rel[0];
    rel_c[0].offset = 64ULL;
    rel_c[1] = rel[1];
    rel_c[1].offset = 0x1000ULL;
    rel_c[1].kind = NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET;
    rc = ku_graph_create_v2(nf, descs_c, 2u, rel_c, 2u, 0u, 0u, &h3, &mask3);
    KU_CHECK("reloc_v2_core_bounds_graph_ok", rc == 0 && h3 != 0u);
    saved_next_dev_addr = g_next_dev_addr;
    g_next_dev_addr = 0x1FFFF000ULL;
    KU_CHECK("reloc_v2_core_bounds_bo_create",
             ku_bo_create(nf, 0x4000u, NPU_BO_FLAG_HOST_RW, &near_bo) == 0 &&
             near_bo != 0u);
    g_next_dev_addr = saved_next_dev_addr;
    near_addr = ku_bo_dev_addr(nf, near_bo);
    saved_phys_bits = nd->ldev->cores[0].caps.phys_addr_bits;
    nd->ldev->cores[0].caps.phys_addr_bits = 29u; /* limit 0x20000000; base fits, base+0x1000 >= limit */
    ku_fill_binding(&binds[0], NPU_SPACE_OUTPUT, near_bo, 0ULL);
    rc = ku_submit(nf, h3, binds, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    nd->ldev->cores[0].caps.phys_addr_bits = saved_phys_bits;
    KU_CHECK("reloc_v2_reject_core_bounds_delta",
             near_addr == 0x1FFFF000ULL && rc == -EINVAL);
    KU_CHECK("reloc_v2_core_bounds_graph_destroy", ku_graph_destroy_handle(nf, h3) == 0);
    KU_CHECK("reloc_v2_near_bo_destroy", ku_bo_destroy(nf, near_bo) == 0);

    /* v1 remains deterministic: rejects relocs / OP_SET_BASE / OP_NOP_FENCE. */
    ku_make_set_base_desc(&descs[0], NPU_SPACE_OUTPUT, 0u);
    ku_make_fill_desc(&descs[1]);
    ku_make_nop_desc(&descs[2], 0u);
    KU_CHECK("reloc_v1_reject_op_set_base",
             ku_graph_create(nf, &descs[0], 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);
    KU_CHECK("reloc_v1_reject_nop_fence",
             ku_graph_create(nf, &descs[2], 1u, 0u, 0u, 0u, 0ULL, &h, &mask) == -EINVAL);
    KU_CHECK("reloc_v1_reject_relocs",
             ku_graph_create(nf, &descs[1], 1u, 0u, 0u, 1u, 0x1000ULL, &h, &mask) == -EINVAL);

    /* v2 header/relocs_ptr validation. */
    memset(&ioc_v2, 0, sizeof(ioc_v2));
    ioc_v2.descs_ptr = (u64)(uintptr_t)&descs[0];
    ioc_v2.relocs_ptr = 0x1234ULL;
    ioc_v2.num_descs = 1u;
    ioc_v2.num_relocs = 0u;
    ioc_v2.abi_version = NPU_UAPI_ABI_VERSION;
    ioc_v2.struct_size = sizeof(ioc_v2);
    KU_CHECK("reloc_v2_reject_relocs_ptr_nonzero_zero_relocs",
             ku_graph_create_v2_raw(nf, &ioc_v2, &ioc_v2) == -EINVAL);
    ioc_v2.relocs_ptr = 0ULL;
    ioc_v2.abi_version = 1u;
    KU_CHECK("reloc_v2_reject_bad_abi",
             ku_graph_create_v2_raw(nf, &ioc_v2, &ioc_v2) == -EINVAL);
    ioc_v2.abi_version = 2u;
    KU_CHECK("reloc_v2_reject_prev_v2_abi",
             ku_graph_create_v2_raw(nf, &ioc_v2, &ioc_v2) == -EINVAL);
    ioc_v2.abi_version = 3u;
    KU_CHECK("reloc_v2_reject_prev_v3_abi",
             ku_graph_create_v2_raw(nf, &ioc_v2, &ioc_v2) == -EINVAL);
    ioc_v2.abi_version = NPU_UAPI_ABI_VERSION;
    ioc_v2.struct_size = 55u;
    KU_CHECK("reloc_v2_reject_bad_size",
             ku_graph_create_v2_raw(nf, &ioc_v2, &ioc_v2) == -EINVAL);

    ku_release_file_full(nf2);
    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("reloc_v2_shutdown_frees_allocations", ku_all_allocs_freed());
    (void)saved_next_dev_addr;
    return 0;
}

/* Case 5: Kernel Cycle Accounting Across Per-Activation PERF_CYCLES Resets -------------------- */

static int ku_case_cycle_accounting(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    litenpu_hw_tile_desc_t d;
    litenpu_hw_tile_desc_t descs[20];
    struct npu_space_binding bind;
    struct npu_ioc_submit subs[4];
    struct npu_ioc_submit_batch batch;
    struct npu_ioc_wait wioc;
    struct npu_ioc_device_stats dstats;
    ku_core_t *kc;
    u32 g = 0u;
    u32 bo = 0u;
    u32 fence = 0u;
    u32 i;
    int rc;

    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("cyc_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    ku_make_fill_desc(&d);
    for (i = 0u; i < 20u; ++i) {
        descs[i] = d;
    }
    rc = ku_graph_create(nf, descs, 20u, 0u, 0u, 0u, 0ULL, &g, NULL);
    KU_CHECK("cyc_graph_create_ok", rc == 0 && g != 0u);
    KU_CHECK("cyc_bo_create_ok",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo) == 0 &&
             bo != 0u);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, bo, 0ULL);

    /* Small ring (32 slots) holds one 21-slot job -> batch items 2..4 are software-deferred and
     * start one per wait poll, each on a fresh hardware activation (PERF_CYCLES reset to 0). */
    nd->ldev->cores[0].ring_order = 5u;
    nd->ldev->cores[0].ring_size  = 32u;
    nd->ldev->cores[0].ring_mask  = 31u;

    kc = &g_cores[0];
    kc->cyc_script_en = true;
    kc->cyc_hold_first = true;
    kc->cyc_busy = false;
    kc->cyc_script_n = 4u;
    kc->cyc_script_idx = 0u;
    kc->cyc_script_perf[0] = 1000u;
    kc->cyc_script_perf[1] = 2000u;
    kc->cyc_script_perf[2] = 3000u;
    kc->cyc_script_perf[3] = 4000u;
    kc->cyc_script_stall[0] = 10u;
    kc->cyc_script_stall[1] = 20u;
    kc->cyc_script_stall[2] = 30u;
    kc->cyc_script_stall[3] = 40u;

    memset(subs, 0, sizeof(subs));
    for (i = 0u; i < 4u; ++i) {
        subs[i].bindings_ptr = (u64)(uintptr_t)&bind;
        subs[i].graph_handle = g;
        subs[i].num_bindings = 1u;
        subs[i].priority = NPU_PRIO_NORMAL;
        subs[i].repeat = 1u;
    }
    memset(&batch, 0, sizeof(batch));
    batch.submits_ptr = (u64)(uintptr_t)subs;
    batch.fences_out_ptr = 0ULL;
    batch.num_submits = 4u;
    batch.flags = NPU_BATCH_GROUP_FENCE;
    rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&batch);
    KU_CHECK("cyc_batch_submit_ok",
             rc == 0 && batch.group_fence != 0u && kc->cyc_busy &&
             kc->cyc_script_idx == 0u && kc->perf == 0u);
    ku_cyc_complete_held(0u);
    KU_CHECK("cyc_batch_first_activation_complete",
             kc->perf == 1000u && kc->stall == 10u &&
             kc->completed_seq == 1u && !kc->cyc_busy);

    rc = ku_wait(nf, batch.group_fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("cyc_batch_group_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("cyc_batch_group_hw_sum", wioc.hw_cycles == 10000ULL);
    KU_CHECK("cyc_batch_group_stall_sum", wioc.stall_cycles == 100ULL);
    KU_CHECK("cyc_batch_all_activations_consumed", kc->cyc_script_idx == 4u);

    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("cyc_query_stats_batch_ok",
             rc == 0 && dstats.total_hw_cycles == 10000ULL &&
             dstats.total_stall_cycles == 100ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("cyc_query_stats_idle_no_double_count",
             rc == 0 && dstats.total_hw_cycles == 10000ULL &&
             dstats.total_stall_cycles == 100ULL);

    /* Batch=1 sync activation with exactly the same cycle count as the prior activation final
     * (4000) must still count a fresh 4000 cycles, not 0 due to an unreset software baseline. */
    kc->cyc_script_n = 1u;
    kc->cyc_script_idx = 0u;
    kc->cyc_script_perf[0] = 4000u;
    kc->cyc_script_stall[0] = 40u;
    kc->cyc_hold_first = false;
    kc->cyc_busy = false;
    fence = 0u;
    rc = ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("cyc_sync_submit_ok", rc == 0 && fence != 0u && kc->perf == 4000u);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("cyc_sync_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("cyc_sync_equal_count_hw", wioc.hw_cycles == 4000ULL);
    KU_CHECK("cyc_sync_equal_count_stall", wioc.stall_cycles == 40ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("cyc_query_stats_sync_total",
             rc == 0 && dstats.total_hw_cycles == 14000ULL &&
             dstats.total_stall_cycles == 140ULL);

    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("cyc_sync_shutdown_frees_allocations", ku_all_allocs_freed());

    /* Two cores: per-core cumulative snapshots/union must sum both cores' activations. */
    rc = ku_setup(&nd, &nf, KU_NUM_CORES_TWO);
    KU_CHECK("cyc_mc_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    rc = ku_graph_create(nf, &d, 1u, 0u, 0u, 0u, 0ULL, &g, NULL);
    KU_CHECK("cyc_mc_graph_create_ok", rc == 0 && g != 0u);
    KU_CHECK("cyc_mc_bo_create_ok",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo) == 0 &&
             bo != 0u);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, bo, 0ULL);

    g_cores[0].cyc_script_en = true;
    g_cores[0].cyc_script_n = 1u;
    g_cores[0].cyc_script_idx = 0u;
    g_cores[0].cyc_script_perf[0] = 500u;
    g_cores[0].cyc_script_stall[0] = 5u;
    g_cores[1].cyc_script_en = true;
    g_cores[1].cyc_script_n = 1u;
    g_cores[1].cyc_script_idx = 0u;
    g_cores[1].cyc_script_perf[0] = 900u;
    g_cores[1].cyc_script_stall[0] = 9u;

    memset(subs, 0, sizeof(subs));
    for (i = 0u; i < 2u; ++i) {
        subs[i].bindings_ptr = (u64)(uintptr_t)&bind;
        subs[i].graph_handle = g;
        subs[i].num_bindings = 1u;
        subs[i].priority = NPU_PRIO_NORMAL;
        subs[i].repeat = 1u;
    }
    memset(&batch, 0, sizeof(batch));
    batch.submits_ptr = (u64)(uintptr_t)subs;
    batch.fences_out_ptr = 0ULL;
    batch.num_submits = 2u;
    batch.flags = NPU_BATCH_GROUP_FENCE;
    rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&batch);
    KU_CHECK("cyc_mc_batch_submit_ok",
             rc == 0 && batch.group_fence != 0u &&
             g_cores[0].cyc_script_idx == 1u && g_cores[1].cyc_script_idx == 1u);
    rc = ku_wait(nf, batch.group_fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("cyc_mc_group_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("cyc_mc_group_hw_sum",
             wioc.hw_cycles == 1400ULL && wioc.stall_cycles == 14ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("cyc_mc_query_stats",
             rc == 0 && dstats.total_hw_cycles == 1400ULL &&
             dstats.total_stall_cycles == 14ULL);

    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("cyc_shutdown_frees_allocations", ku_all_allocs_freed());
    return 0;
}

/* Case 6: Monotonic INFO/TOTAL Telemetry + Hardware Info UAPI -------------------------------- */

static int ku_case_cycle_accounting_monotonic(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    litenpu_hw_tile_desc_t d;
    litenpu_hw_tile_desc_t descs[20];
    struct npu_space_binding bind;
    struct npu_ioc_submit subs[4];
    struct npu_ioc_submit_batch batch;
    struct npu_ioc_wait wioc;
    struct npu_ioc_device_stats dstats;
    struct npu_ioc_hw_info hi;
    ku_core_t *kc;
    u32 g = 0u;
    u32 bo = 0u;
    u32 fence = 0u;
    u32 i;
    int rc;

    memset(g_init_info_hw_info, 0, sizeof(g_init_info_hw_info));
    memset(g_init_npu_clk_hz, 0, sizeof(g_init_npu_clk_hz));
    memset(g_init_sys_clk_hz, 0, sizeof(g_init_sys_clk_hz));
    memset(g_init_hw_config_id, 0, sizeof(g_init_hw_config_id));
    memset(g_init_total_busy, 0, sizeof(g_init_total_busy));
    memset(g_init_total_stall, 0, sizeof(g_init_total_stall));

    /* Partial INFO (core0 valid, core1 missing) must fail closed. */
    g_init_info_hw_info[0] = (1u << LITENPU_INFO_ABI_VERSION_SHIFT) |
                             LITENPU_INFO_CLOCKS_VALID |
                             LITENPU_INFO_MONOTONIC_TELEMETRY;
    g_init_npu_clk_hz[0] = 100000000u;
    g_init_sys_clk_hz[0] = 200000000u;
    g_init_hw_config_id[0] = 0xCAFEBABEu;
    rc = ku_setup(&nd, &nf, KU_NUM_CORES_TWO);
    KU_CHECK("mono_partial_info_rejected", rc == -EINVAL);

    /* All-valid but inconsistent per-core clocks/config must fail closed. */
    g_init_info_hw_info[1] = g_init_info_hw_info[0];
    g_init_npu_clk_hz[1] = 100000000u;
    g_init_sys_clk_hz[1] = 200000000u;
    g_init_hw_config_id[1] = 0xDEADBEEFu;
    nd = NULL;
    nf = NULL;
    rc = ku_setup(&nd, &nf, KU_NUM_CORES_TWO);
    KU_CHECK("mono_mismatch_info_rejected", rc == -EINVAL);

    /* Valid single-core INFO + non-zero hardware totals at probe. */
    memset(g_init_info_hw_info, 0, sizeof(g_init_info_hw_info));
    memset(g_init_npu_clk_hz, 0, sizeof(g_init_npu_clk_hz));
    memset(g_init_sys_clk_hz, 0, sizeof(g_init_sys_clk_hz));
    memset(g_init_hw_config_id, 0, sizeof(g_init_hw_config_id));
    g_init_info_hw_info[0] = (1u << LITENPU_INFO_ABI_VERSION_SHIFT) |
                             LITENPU_INFO_CLOCKS_VALID |
                             LITENPU_INFO_MONOTONIC_TELEMETRY |
                             LITENPU_INFO_CONFIG_ID_VALID;
    g_init_npu_clk_hz[0] = 100000000u;
    g_init_sys_clk_hz[0] = 200000000u;
    g_init_hw_config_id[0] = 0xCAFEBABEu;
    g_init_total_busy[0] = 5000ULL;
    g_init_total_stall[0] = 500ULL;
    nd = NULL;
    nf = NULL;
    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("mono_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    kc = &g_cores[0];
    KU_CHECK("mono_info_flags",
             nd->cores[0].monotonic_telemetry &&
             nd->cores[0].last_total_hw_cycles == 5000ULL &&
             nd->cores[0].last_total_stall_cycles == 500ULL);
    KU_CHECK("mono_baseline_start_zero",
             nd->cores[0].total_hw_cycles == 0ULL &&
             nd->cores[0].total_stall_cycles == 0ULL);

    memset(&hi, 0, sizeof(hi));
    hi.abi_version = NPU_UAPI_ABI_VERSION;
    hi.struct_size = (u32)sizeof(hi);
    rc = (int)npu_ioctl_query_hw_info(nf, (unsigned long)&hi);
    KU_CHECK("mono_hw_info_query_ok", rc == 0);
    KU_CHECK("mono_hw_info_fields",
             hi.abi_version == NPU_UAPI_ABI_VERSION &&
             hi.struct_size == (u32)sizeof(hi) &&
             hi.info_flags == (LITENPU_INFO_CLOCKS_VALID |
                               LITENPU_INFO_MONOTONIC_TELEMETRY |
                               LITENPU_INFO_CONFIG_ID_VALID) &&
             hi.sys_clk_hz == 200000000ULL &&
             hi.npu_clk_hz == 100000000ULL &&
             hi.hw_config_id == 0xCAFEBABEu &&
             hi.vram_bytes == KU_VRAM_BYTES &&
             hi.num_cores == 1u);
    hi.abi_version = 2u;
    KU_CHECK("mono_hw_info_reject_bad_abi",
             (int)npu_ioctl_query_hw_info(nf, (unsigned long)&hi) == -EINVAL);
    hi.abi_version = 3u;
    KU_CHECK("mono_hw_info_reject_prev_v3_abi",
             (int)npu_ioctl_query_hw_info(nf, (unsigned long)&hi) == -EINVAL);
    hi.abi_version = NPU_UAPI_ABI_VERSION;
    hi.struct_size = (u32)sizeof(hi) - 1u;
    KU_CHECK("mono_hw_info_reject_bad_size",
             (int)npu_ioctl_query_hw_info(nf, (unsigned long)&hi) == -EINVAL);

    ku_make_fill_desc(&d);
    for (i = 0u; i < 20u; ++i) {
        descs[i] = d;
    }
    rc = ku_graph_create(nf, descs, 20u, 0u, 0u, 0u, 0ULL, &g, NULL);
    KU_CHECK("mono_graph_create_ok", rc == 0 && g != 0u);
    KU_CHECK("mono_bo_create_ok",
             ku_bo_create(nf, KU_BO_SIZE_BYTES, NPU_BO_FLAG_HOST_RW, &bo) == 0 &&
             bo != 0u);
    ku_fill_binding(&bind, NPU_SPACE_OUTPUT, bo, 0ULL);

    nd->ldev->cores[0].ring_order = 5u;
    nd->ldev->cores[0].ring_size  = 32u;
    nd->ldev->cores[0].ring_mask  = 31u;

    kc->cyc_script_en = true;
    kc->cyc_hold_first = true;
    kc->cyc_busy = false;
    kc->cyc_script_n = 4u;
    kc->cyc_script_idx = 0u;
    for (i = 0u; i < 4u; ++i) {
        kc->cyc_script_perf[i] = 1000u;
        kc->cyc_script_stall[i] = 10u;
    }

    memset(subs, 0, sizeof(subs));
    for (i = 0u; i < 4u; ++i) {
        subs[i].bindings_ptr = (u64)(uintptr_t)&bind;
        subs[i].graph_handle = g;
        subs[i].num_bindings = 1u;
        subs[i].priority = NPU_PRIO_NORMAL;
        subs[i].repeat = 1u;
    }
    memset(&batch, 0, sizeof(batch));
    batch.submits_ptr = (u64)(uintptr_t)subs;
    batch.fences_out_ptr = 0ULL;
    batch.num_submits = 4u;
    batch.flags = NPU_BATCH_GROUP_FENCE;
    rc = (int)npu_ioctl_submit_batch(nf, (unsigned long)&batch);
    KU_CHECK("mono_batch_submit_ok",
             rc == 0 && batch.group_fence != 0u && kc->cyc_busy);
    ku_cyc_complete_held(0u);
    KU_CHECK("mono_batch_first_activation",
             kc->perf == 1000u && kc->stall == 10u &&
             kc->total_busy == 6000ULL && kc->total_stall == 510ULL);
    rc = ku_wait(nf, batch.group_fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("mono_batch_group_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("mono_batch_group_hw_sum", wioc.hw_cycles == 4000ULL);
    KU_CHECK("mono_batch_group_stall_sum", wioc.stall_cycles == 40ULL);
    KU_CHECK("mono_batch_all_consumed",
             kc->cyc_script_idx == 4u &&
             kc->total_busy == 9000ULL && kc->total_stall == 540ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("mono_query_stats_after_batch",
             rc == 0 && dstats.total_hw_cycles == 4000ULL &&
             dstats.total_stall_cycles == 40ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("mono_query_stats_idle_same",
             rc == 0 && dstats.total_hw_cycles == 4000ULL &&
             dstats.total_stall_cycles == 40ULL);

    /* Equal-cycle activation still accumulates a fresh 1000 cycles via hardware totals. */
    kc->cyc_script_n = 1u;
    kc->cyc_script_idx = 0u;
    kc->cyc_script_perf[0] = 1000u;
    kc->cyc_script_stall[0] = 10u;
    kc->cyc_hold_first = false;
    kc->cyc_busy = false;
    fence = 0u;
    rc = ku_submit(nf, g, &bind, 1u, NPU_PRIO_NORMAL, 0u, 1u, &fence);
    KU_CHECK("mono_sync_equal_count_submit",
             rc == 0 && fence != 0u && kc->perf == 1000u &&
             kc->total_busy == 10000ULL);
    rc = ku_wait(nf, fence, KU_WAIT_LONG_MS, &wioc);
    KU_CHECK("mono_sync_wait_ok", rc == 0 && wioc.status == 0);
    KU_CHECK("mono_sync_equal_count_hw", wioc.hw_cycles == 1000ULL);
    KU_CHECK("mono_sync_equal_count_stall", wioc.stall_cycles == 10ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("mono_query_stats_after_sync",
             rc == 0 && dstats.total_hw_cycles == 5000ULL &&
             dstats.total_stall_cycles == 50ULL);

    /* Soft reset clears per-act PERF_* but preserves monotonic TOTAL_* + kernel totals. */
    KU_CHECK("mono_soft_reset_guarded_write",
             npu_core_cycles_guarded_reg_write(nd, 0u,
                                               LITENPU_REG_CTRL,
                                               LITENPU_CTRL_SOFT_RESET));
    KU_CHECK("mono_soft_reset_preserves_total",
             kc->perf == 0u && kc->stall == 0u &&
             kc->total_busy == 10000ULL && kc->total_stall == 550ULL);
    memset(&dstats, 0, sizeof(dstats));
    rc = (int)npu_ioctl_query_stats(nf, (unsigned long)&dstats);
    KU_CHECK("mono_query_stats_after_soft_reset",
             rc == 0 && dstats.total_hw_cycles == 5000ULL &&
             dstats.total_stall_cycles == 50ULL);

    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("mono_shutdown_frees_allocations", ku_all_allocs_freed());

    memset(g_init_info_hw_info, 0, sizeof(g_init_info_hw_info));
    memset(g_init_npu_clk_hz, 0, sizeof(g_init_npu_clk_hz));
    memset(g_init_sys_clk_hz, 0, sizeof(g_init_sys_clk_hz));
    memset(g_init_hw_config_id, 0, sizeof(g_init_hw_config_id));
    memset(g_init_total_busy, 0, sizeof(g_init_total_busy));
    memset(g_init_total_stall, 0, sizeof(g_init_total_stall));
    return 0;
}

/* Case 7: UAPI v4 BO_CREATE XOR, BO_SYNC -EOPNOTSUPP, BO_QUERY, BO_RW & USERPTR ---------------- */

static int ku_case_uapi_v4_bo_ops(void)
{
    struct npu_dev *nd = NULL;
    struct npu_file *nf = NULL;
    struct npu_file *nf2 = NULL;
    struct npu_ioc_bo_create c;
    struct npu_ioc_bo_sync s;
    struct npu_ioc_bo_query q;
    struct npu_ioc_bo_rw rw;
    struct npu_ioc_bo_import_userptr up;
    u8 buf[256] __attribute__((aligned(64)));
    u32 h_host = 0u;
    u32 h_dev = 0u;
    u32 h_foreign = 0u;
    int rc;

    memset(buf, 0x3C, sizeof(buf));
    KU_CHECK("v4_abi_is_4", NPU_UAPI_ABI_VERSION == 4u);
    rc = ku_setup(&nd, &nf, KU_NUM_CORES_ONE);
    KU_CHECK("v4_bo_setup_ok", rc == 0 && nd != NULL && nf != NULL);
    nf2 = ku_new_file(nd);
    KU_CHECK("v4_bo_second_file_ok", nf2 != NULL);

    /* BO_CREATE strict mutual exclusion HOST_RW XOR DEVICE_ONLY */
    memset(&c, 0, sizeof(c));
    c.size = 2048u;
    c.flags = NPU_BO_FLAG_HOST_RW;
    c.space_hint = NPU_SPACE_INPUT;
    KU_CHECK("v4_bo_create_host_rw_ok",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == 0 && c.handle != 0u);
    h_host = c.handle;

    memset(&c, 0, sizeof(c));
    c.size = 192u;
    c.align = 128u;
    c.flags = NPU_BO_FLAG_DEVICE_ONLY;
    c.space_hint = NPU_SPACE_WEIGHTS;
    KU_CHECK("v4_bo_create_device_only_ok",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == 0 && c.handle != 0u);
    h_dev = c.handle;

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = NPU_BO_FLAG_HOST_RW;
    c.space_hint = NPU_SPACE_ARENA;
    KU_CHECK("v4_bo_create_foreign_ok",
             npu_ioctl_bo_create_v4(nf2, (unsigned long)&c) == 0 && c.handle != 0u);
    h_foreign = c.handle;

    memset(&c, 0, sizeof(c));
    c.size = 4096u;
    c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY;
    KU_CHECK("v4_bo_create_reject_both_flags",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    c.flags = 0u;
    KU_CHECK("v4_bo_create_reject_no_access_flag",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    c.flags = NPU_BO_FLAG_HOST_RW | (1u << 4);
    KU_CHECK("v4_bo_create_reject_unknown_flag",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    c.flags = NPU_BO_FLAG_HOST_RW;
    c.reserved = 1u;
    KU_CHECK("v4_bo_create_reject_reserved",
             npu_ioctl_bo_create_v4(nf, (unsigned long)&c) == -EINVAL);

    /* BO_SYNC on DEVICE_ONLY returns explicit -EOPNOTSUPP */
    memset(&s, 0, sizeof(s));
    s.handle = h_host;
    s.dir = NPU_BO_SYNC_TO_DEVICE;
    KU_CHECK("v4_bo_sync_host_rw_ok",
             npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == 0);

    memset(&s, 0, sizeof(s));
    s.handle = h_dev;
    s.dir = NPU_BO_SYNC_TO_DEVICE;
    KU_CHECK("v4_bo_sync_device_only_eopnotsupp",
             npu_ioctl_bo_sync_v4(nf, (unsigned long)&s) == -EOPNOTSUPP);

    /* BO_QUERY metadata & negative checks */
    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (u32)sizeof(q);
    q.bo_handle = h_host;
    KU_CHECK("v4_bo_query_host_rw_ok",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == 0 &&
             q.abi_version == 4u && q.struct_size == 64u &&
             q.bo_handle == h_host && q.flags == NPU_BO_FLAG_HOST_RW &&
             q.size == 2048u && q.alloc_size == PAGE_SIZE &&
             q.align == PAGE_SIZE && q.memory_kind == NPU_BO_MEM_KIND_HOST_VISIBLE &&
             q.usage == NPU_SPACE_INPUT && q.can_mmap == 1u && q.can_sync == 1u &&
             q.reserved[0] == 0u && q.reserved[1] == 0u);

    memset(&q, 0, sizeof(q));
    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.struct_size = (u32)sizeof(q);
    q.bo_handle = h_dev;
    KU_CHECK("v4_bo_query_device_only_ok",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == 0 &&
             q.flags == NPU_BO_FLAG_DEVICE_ONLY && q.size == 192u &&
             q.alloc_size == 192u && q.align == 128u &&
             q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
             q.usage == NPU_SPACE_WEIGHTS && q.can_mmap == 0u && q.can_sync == 0u);

    memset(&q, 0, sizeof(q));
    q.abi_version = 3u;
    q.struct_size = (u32)sizeof(q);
    q.bo_handle = h_host;
    KU_CHECK("v4_bo_query_reject_abi_v3",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == -EINVAL);

    q.abi_version = NPU_UAPI_ABI_VERSION;
    q.reserved[0] = 1u;
    KU_CHECK("v4_bo_query_reject_reserved",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == -EINVAL);

    q.reserved[0] = 0u;
    q.flags = 1u;
    KU_CHECK("v4_bo_query_reject_nonzero_flags",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == -EINVAL);

    q.flags = 0u;
    q.bo_handle = 999u;
    KU_CHECK("v4_bo_query_unknown_enoent",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == -ENOENT);

    q.bo_handle = h_foreign;
    KU_CHECK("v4_bo_query_foreign_eperm",
             npu_ioctl_bo_query(nf, (unsigned long)&q) == -EPERM);

    /* BO_WRITE / BO_READ: validation + -EOPNOTSUPP when transport hooks are NULL */
    memset(&rw, 0, sizeof(rw));
    rw.abi_version = NPU_UAPI_ABI_VERSION;
    rw.struct_size = (u32)sizeof(rw);
    rw.bo_handle = h_dev;
    rw.bo_offset = 0u;
    rw.user_ptr = (u64)(uintptr_t)buf;
    rw.size = 64u;
    KU_CHECK("v4_bo_write_null_hook_eopnotsupp",
             npu_ioctl_bo_write(nf, (unsigned long)&rw) == -EOPNOTSUPP);
    KU_CHECK("v4_bo_read_null_hook_eopnotsupp",
             npu_ioctl_bo_read(nf, (unsigned long)&rw) == -EOPNOTSUPP);

    rw.reserved[1] = 1u;
    KU_CHECK("v4_bo_rw_reject_reserved",
             npu_ioctl_bo_write(nf, (unsigned long)&rw) == -EINVAL);
    rw.reserved[1] = 0u;
    rw.size = 0u;
    KU_CHECK("v4_bo_rw_reject_zero_size",
             npu_ioctl_bo_read(nf, (unsigned long)&rw) == -EINVAL);
    rw.bo_offset = ~0ULL - 16ULL;
    rw.size = 64u;
    KU_CHECK("v4_bo_rw_reject_overflow",
             npu_ioctl_bo_write(nf, (unsigned long)&rw) == -EINVAL);

    /* BO_IMPORT_USERPTR: validation + -EOPNOTSUPP when hook NULL or device-local */
    memset(&up, 0, sizeof(up));
    up.abi_version = NPU_UAPI_ABI_VERSION;
    up.struct_size = (u32)sizeof(up);
    up.user_ptr = (u64)(uintptr_t)buf;
    up.size = 128u;
    up.usage = NPU_SPACE_INPUT;
    up.flags = 0u;
    KU_CHECK("v4_bo_userptr_null_hook_eopnotsupp",
             npu_ioctl_bo_import_userptr(nf, (unsigned long)&up) == -EOPNOTSUPP);
    up.reserved = 1u;
    KU_CHECK("v4_bo_userptr_reject_reserved",
             npu_ioctl_bo_import_userptr(nf, (unsigned long)&up) == -EINVAL);
    up.reserved = 0u;
    up.user_ptr = (u64)(uintptr_t)(buf + 16);
    KU_CHECK("v4_bo_userptr_reject_unaligned",
             npu_ioctl_bo_import_userptr(nf, (unsigned long)&up) == -EINVAL);

    ku_release_file_full(nf2);
    ku_release_file_full(nf);
    ku_teardown(nd);
    KU_CHECK("v4_bo_shutdown_frees_allocations", ku_all_allocs_freed());
    return 0;
}

typedef struct {
    const char *name;
    int (*fn)(void);
} ku_case_t;

static const ku_case_t g_ku_cases[] = {
    { "graph_validation",        ku_case_graph_validation },
    { "submit_bo_pins",          ku_case_submit_bo_pins },
    { "group_timeout_release",   ku_case_group_timeout_release },
    { "graph_reloc_binding",     ku_case_graph_reloc_binding },
    { "cycle_accounting",        ku_case_cycle_accounting },
    { "cycle_accounting_monotonic", ku_case_cycle_accounting_monotonic },
    { "uapi_v4_bo_ops",          ku_case_uapi_v4_bo_ops }
};

int main(int argc, char **argv)
{
    size_t i;
    if (argc != 2) {
        fprintf(stderr, "usage: %s <case>\n", (argc > 0) ? argv[0] : "probe");
        return 2;
    }
    for (i = 0u; i < sizeof(g_ku_cases) / sizeof(g_ku_cases[0]); ++i) {
        if (strcmp(g_ku_cases[i].name, argv[1]) == 0) {
            int rc = g_ku_cases[i].fn();
            if (rc != 0) {
                printf("CASE %s FAIL\n", argv[1]);
                return 1;
            }
            printf("CASE %s OK\n", argv[1]);
            return 0;
        }
    }
    fprintf(stderr, "unknown case: %s\n", argv[1]);
    return 2;
}
'''


_BINARIES: dict[str, Path] = {}
_BUILD_DONE = False


def _common_cflags() -> list[str]:
    return [
        "-O1", "-g", "-fno-omit-frame-pointer", "-Wall", "-Wextra",
        f"-I{_INCLUDE_DIR}", f"-I{_INTERNAL_INCLUDE_DIR}",
        f"-I{_COMMON_DIR}", f"-I{_BACKENDS_DIR}",
    ]


def _kernel_cflags(shim_dir: Path) -> list[str]:
    return [
        "-std=gnu99", "-O1", "-g", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-format", "-Wno-unused-function",
        "-D__KERNEL__", "-DLITENPU_FREESTANDING=1",
        "-DLITENPU_DEFAULT_MAX_DEVICES=1", "-DLITENPU_DEFAULT_BO_SLOTS=4",
        "-DLITENPU_DEFAULT_JOB_SLOTS=4", "-DLITENPU_DEFERRED_QUEUE_CAP=1",
        "-DLITENPU_DEFERRED_DESC_CAP=0",
        f"-I{shim_dir}", f"-I{KDIR}", f"-I{KDIR / 'include'}", f"-I{KDIR / 'core'}",
        f"-I{_INCLUDE_DIR}", f"-I{_INTERNAL_INCLUDE_DIR}", f"-I{_COMMON_DIR}",
    ]


def _build_binaries() -> dict[str, Path]:
    global _BUILD_DONE
    if _BUILD_DONE and _BINARIES:
        return _BINARIES
    cc = _require_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    shim_dir = _WORK_DIR / "kshim"
    _write_kernel_shim(shim_dir)
    policy_src = _WORK_DIR / "kernel_shared_policy_probe.c"
    uapi_src = _WORK_DIR / "kernel_uapi_probe.c"
    policy_src.write_text(KERNEL_SHARED_POLICY_PROBE_C, encoding="utf-8")
    uapi_src.write_text(KERNEL_UAPI_PROBE_C, encoding="utf-8")

    host_common_flags = [*_common_cflags(), "-std=c99", "-Werror", "-pthread"]
    host_mock_flags = [
        *_common_cflags(), "-std=gnu99", "-Werror", "-pthread",
        "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
    ]
    kernel_flags = _kernel_cflags(shim_dir)
    obj_root = _WORK_DIR / "obj"
    obj_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[Path, Path, list[str]]] = []
    host_common_objs: list[Path] = []
    host_mock_objs: list[Path] = []
    kernel_common_objs: list[Path] = []
    kernel_core_objs: list[Path] = []

    for src in [*_KERNEL_SHARED_SOURCES, _POOL_SOURCE]:
        obj = obj_root / f"host_common_{src.stem}.o"
        jobs.append((src, obj, host_common_flags))
        host_common_objs.append(obj)
        if src != _POOL_SOURCE:
            kobj = obj_root / f"kernel_common_{src.stem}.o"
            jobs.append((src, kobj, kernel_flags))
            kernel_common_objs.append(kobj)
    for src in _MOCK_BACKEND_SOURCES:
        obj = obj_root / f"host_mock_{src.stem}.o"
        jobs.append((src, obj, host_mock_flags))
        host_mock_objs.append(obj)
    for src in _KERNEL_CORE_PATHS:
        obj = obj_root / f"kernel_core_{src.stem}.o"
        jobs.append((src, obj, kernel_flags))
        kernel_core_objs.append(obj)

    policy_host_obj = obj_root / "policy_host.o"
    policy_kernel_obj = obj_root / "policy_kernel.o"
    uapi_obj = obj_root / "uapi_probe.o"
    jobs.append((policy_src, policy_host_obj, [*_common_cflags(), "-std=c99", "-Werror", "-pthread"]))
    jobs.append((policy_src, policy_kernel_obj, kernel_flags))
    jobs.append((uapi_src, uapi_obj, kernel_flags))

    def _compile_one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            cwd=str(REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return obj, proc

    compile_objs = [obj for _, obj, _ in jobs]
    failures: list[str] = []
    for attempt in range(2):
        failures = []
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            for src, (obj, proc) in zip([j[0] for j in jobs], pool.map(_compile_one, jobs)):
                if proc.returncode != 0:
                    failures.append(
                        f"compile failed for {src.name} ({obj.name}):\n"
                        f"{proc.stdout}{proc.stderr}"
                    )
        if not failures:
            break
    if failures:
        raise AssertionError("\n".join(failures))

    bins = {
        "policy_host": _WORK_DIR / "policy_host",
        "policy_kernel": _WORK_DIR / "policy_kernel",
        "kernel_uapi": _WORK_DIR / "kernel_uapi_probe",
    }
    links = [
        ("policy_host", [*cc, "-pthread", str(policy_host_obj), *map(str, host_common_objs),
                         *map(str, host_mock_objs), "-lm", "-o", str(bins["policy_host"])]),
        ("policy_kernel", [*cc, "-pthread", str(policy_kernel_obj), *map(str, kernel_common_objs),
                           *map(str, host_mock_objs), "-lm", "-o", str(bins["policy_kernel"])]),
        ("kernel_uapi", [*cc, str(uapi_obj), *map(str, kernel_core_objs),
                         *map(str, kernel_common_objs), "-lm", "-o", str(bins["kernel_uapi"])]),
    ]
    link_failures: list[str] = []
    for name, cmd in links:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=get_tool_env(include_vivado=False),
                              capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            link_failures.append(f"link failed for {name}:\n{proc.stdout}{proc.stderr}")
    if link_failures:
        raise AssertionError("\n".join(link_failures))
    _BINARIES.update(bins)
    _BUILD_DONE = True
    return _BINARIES


def _pass_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith("PASS ")]


class TestKernelProfileConsistency(unittest.TestCase):
    """Kernel-profile shared scheduler/BO consistency and real kernel UAPI validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bins = _build_binaries()

    def _run_policy_case(self, case: str, expected: tuple[str, ...]) -> None:
        host = _run([str(self.bins["policy_host"]), case], timeout=30)
        kern = _run([str(self.bins["policy_kernel"]), case], timeout=30)
        self.assertEqual(
            host.returncode, 0,
            f"host policy probe {case!r} failed:\nSTDOUT:\n{host.stdout}\nSTDERR:\n{host.stderr}",
        )
        self.assertEqual(
            kern.returncode, 0,
            f"kernel policy probe {case!r} failed:\nSTDOUT:\n{kern.stdout}\nSTDERR:\n{kern.stderr}",
        )
        self.assertIn("mode=user_mock", host.stdout)
        self.assertIn("mode=kernel_shared kernel_build=1", kern.stdout)
        self.assertIn(f"CASE {case} OK", host.stdout)
        self.assertIn(f"CASE {case} OK", kern.stdout)
        host_pass = _pass_lines(host.stdout)
        kern_pass = _pass_lines(kern.stdout)
        self.assertEqual(
            kern_pass, host_pass,
            f"kernel-profile/user mock policy mismatch in {case!r}:\n"
            f"host={host_pass}\nkernel={kern_pass}",
        )
        self.assertTrue(host_pass, f"policy case {case!r} emitted no PASS checks")
        for name in expected:
            self.assertIn(f"PASS {name}", host.stdout)
            self.assertIn(f"PASS {name}", kern.stdout)

    def _run_uapi_case(self, case: str, expected: tuple[str, ...]) -> None:
        proc = _run([str(self.bins["kernel_uapi"]), case], timeout=30)
        self.assertEqual(
            proc.returncode, 0,
            f"kernel UAPI probe {case!r} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"CASE {case} OK", proc.stdout)
        self.assertNotIn("FAIL ", proc.stdout)
        for name in expected:
            self.assertIn(f"PASS {name}", proc.stdout)

    def test_01_kernel_shared_bo_pin_fence_and_timeout(self) -> None:
        self._run_policy_case(
            "bo_fence_pin",
            ("bo_pin_free_busy", "held_submit_pins_bo", "timeout_retains_pin",
             "completion_unpins_bo", "direct_poll_done", "direct_wait_ok"),
        )

    def test_02_kernel_shared_deferred_cancel_and_recycled_fence(self) -> None:
        self._run_policy_case(
            "deferred_cancel_stale",
            ("deferred_submit_target", "deferred_cancel_ok", "cancelled_poll_busy",
             "recycled_fence_job_not_found", "deferred_replacement_reuses_slot"),
        )

    def test_03_kernel_shared_priority_aging_consistency(self) -> None:
        self._run_policy_case(
            "priority_aging",
            ("priority_drain_step_ok", "aging_low_skip_threshold",
             "aging_drain_step_ok", "aging_queue_drained"),
        )

    def test_04_kernel_shared_cap_reset_and_close_consistency(self) -> None:
        self._run_policy_case(
            "cap_reset_close",
            ("cap_preferred_inactive_busy", "core_reset_releases_only_owner_pin",
             "core_reset_poll_owner_reset", "close_cleanup_unpins_bo"),
        )

    def test_05_kernel_uapi_graph_create_validation(self) -> None:
        self._run_uapi_case(
            "graph_validation",
            ("graph_create_valid_tile", "graph_reject_reloc_nonzero",
             "graph_reject_op_set_base", "graph_reject_nop_fence",
             "graph_reject_unknown_opcode", "graph_reject_desc_feature_missing",
             "graph_reject_null_descs_ptr", "graph_destroy_foreign_eperm",
             "graph_reject_closing_file", "graph_release_file_cleanup",
             "graph_shutdown_frees_allocations"),
        )

    def test_06_kernel_uapi_submit_bo_range_and_pin_release(self) -> None:
        self._run_uapi_case(
            "submit_bo_pins",
            ("submit_reject_space_raw", "submit_reject_space_onchip",
             "submit_reject_small_bo_eacces", "submit_reject_unaligned_offset",
             "submit_reject_foreign_bo", "submit_reject_missing_space",
             "valid_submit_ok", "valid_bo_pinned_after_destroy",
             "valid_submit_wait_releases_bo", "submit_shutdown_frees_allocations"),
        )

    def test_07_kernel_uapi_group_timeout_and_release_reset(self) -> None:
        self._run_uapi_case(
            "group_timeout_release",
            ("group_batch_submit_ok", "group_fence_holds_bo_until_group_wait",
             "group_fence_releases_bo",
             "group_batch_reject_spread_removed",
             "group_batch_reject_group_spread_removed",
             "group_batch_reject_unknown_flag",
             "group_batch_reject_unknown_precedence",
             "timeout_returns_etimedout",
             "timeout_retains_bo_and_fence", "timeout_retry_wait_ok",
             "release_resets_cores_and_propagates_core_reset",
             "reset_coresident_wait_eio", "shutdown_frees_allocations"),
        )

    def test_08_kernel_uapi_graph_reloc_binding_v2(self) -> None:
        self._run_uapi_case(
            "graph_reloc_binding",
            ("reloc_v2_create_tile_setbase_nop_ok",
             "reloc_v2_graph_fields", "reloc_v2_graph_reloc_entry",
             "reloc_v2_graph_width32_patched", "reloc_v2_graph_setbase_payload_zero",
             "reloc_v2_user_template_unchanged", "reloc_v2_submit_ok",
             "reloc_v2_ring_count_4", "reloc_v2_ring_binding_setbase",
             "reloc_v2_ring_payload_setbase", "reloc_v2_ring_tile_patched",
             "reloc_v2_ring_nop_fence",
             "reloc_v2_submit_second_binding_ok", "reloc_v2_ring_second_count",
             "reloc_v2_reject_missing_reloc_space", "reloc_v2_reject_small_bo",
             "reloc_v2_reject_offset_oob", "reloc_v2_reject_foreign_bo",
             "reloc_v2_reject_freed_bo", "reloc_v2_graph_destroy_ok",
             "reloc_v2_reloc_space_mask_ok", "reloc_v2_reloc_field_patch",
             "reloc_v2_submit_reject_unbound_reloc_only_space",
             "reloc_v2_delta_graph_create_ok", "reloc_v2_delta_graph_fields",
             "reloc_v2_reject_delta_bo_bounds", "reloc_v2_delta_submit_ok",
             "reloc_v2_delta_ring_payload",
             "reloc_v2_reject_core_bounds_delta",
             "reloc_v1_reject_op_set_base", "reloc_v1_reject_nop_fence",
             "reloc_v1_reject_relocs", "reloc_v2_reject_relocs_ptr_nonzero_zero_relocs",
             "reloc_v2_reject_bad_abi", "reloc_v2_reject_prev_v2_abi",
             "reloc_v2_reject_prev_v3_abi",
             "reloc_v2_reject_bad_size",
             "reloc_v2_shutdown_frees_allocations"),
        )

    def test_09_kernel_uapi_cycle_accounting_across_activation_resets(self) -> None:
        self._run_uapi_case(
            "cycle_accounting",
            ("cyc_batch_submit_ok", "cyc_batch_first_activation_complete",
             "cyc_batch_group_wait_ok", "cyc_batch_group_hw_sum",
             "cyc_batch_group_stall_sum", "cyc_batch_all_activations_consumed",
             "cyc_query_stats_batch_ok", "cyc_query_stats_idle_no_double_count",
             "cyc_sync_submit_ok", "cyc_sync_wait_ok",
             "cyc_sync_equal_count_hw", "cyc_sync_equal_count_stall",
             "cyc_query_stats_sync_total", "cyc_sync_shutdown_frees_allocations",
             "cyc_mc_batch_submit_ok", "cyc_mc_group_wait_ok",
             "cyc_mc_group_hw_sum", "cyc_mc_query_stats",
             "cyc_shutdown_frees_allocations"),
        )

    def test_10_kernel_uapi_monotonic_cycle_accounting_and_hw_info(self) -> None:
        self._run_uapi_case(
            "cycle_accounting_monotonic",
            ("mono_partial_info_rejected", "mono_mismatch_info_rejected",
             "mono_setup_ok", "mono_info_flags", "mono_baseline_start_zero",
             "mono_hw_info_query_ok", "mono_hw_info_fields",
             "mono_hw_info_reject_bad_abi", "mono_hw_info_reject_prev_v3_abi",
             "mono_hw_info_reject_bad_size",
             "mono_batch_submit_ok", "mono_batch_first_activation",
             "mono_batch_group_wait_ok", "mono_batch_group_hw_sum",
             "mono_batch_group_stall_sum", "mono_batch_all_consumed",
             "mono_query_stats_after_batch", "mono_query_stats_idle_same",
             "mono_sync_equal_count_submit", "mono_sync_wait_ok",
             "mono_sync_equal_count_hw", "mono_sync_equal_count_stall",
             "mono_query_stats_after_sync", "mono_soft_reset_guarded_write",
             "mono_soft_reset_preserves_total",
             "mono_query_stats_after_soft_reset",
             "mono_shutdown_frees_allocations"),
        )

    def test_11_kernel_uapi_v4_bo_ops(self) -> None:
        self._run_uapi_case(
            "uapi_v4_bo_ops",
            ("v4_abi_is_4", "v4_bo_setup_ok", "v4_bo_second_file_ok",
             "v4_bo_create_host_rw_ok", "v4_bo_create_device_only_ok",
             "v4_bo_create_foreign_ok", "v4_bo_create_reject_both_flags",
             "v4_bo_create_reject_no_access_flag", "v4_bo_create_reject_unknown_flag",
             "v4_bo_create_reject_reserved", "v4_bo_sync_host_rw_ok",
             "v4_bo_sync_device_only_eopnotsupp", "v4_bo_query_host_rw_ok",
             "v4_bo_query_device_only_ok", "v4_bo_query_reject_abi_v3",
             "v4_bo_query_reject_reserved", "v4_bo_query_reject_nonzero_flags",
             "v4_bo_query_unknown_enoent", "v4_bo_query_foreign_eperm",
             "v4_bo_write_null_hook_eopnotsupp", "v4_bo_read_null_hook_eopnotsupp",
             "v4_bo_rw_reject_reserved", "v4_bo_rw_reject_zero_size",
             "v4_bo_rw_reject_overflow", "v4_bo_userptr_null_hook_eopnotsupp",
             "v4_bo_userptr_reject_reserved", "v4_bo_userptr_reject_unaligned",
             "v4_bo_shutdown_frees_allocations"),
        )


if __name__ == "__main__":
    unittest.main()
